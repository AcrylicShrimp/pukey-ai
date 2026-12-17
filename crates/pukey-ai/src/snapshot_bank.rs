use anyhow::{Result, bail};
use pukey_sim::data::SoulAppearOn;
use pukey_sim::{ChallengeState, GameData, MAX_SNAPSHOT_JSON_BYTES, NUM_ACTIONS, Phase, Rng};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Cap for the short-horizon recent crisis replay ring.
pub const RECENT_CRISIS_CAP: usize = 2048;
/// Cap per round-stratified milestone bucket (`4 * 512 = 2048` total).
pub const MILESTONE_BUCKET_CAP: usize = 512;
/// Number of round-stratified milestone buckets (`1..=9`, `10..=25`, `26..=55`, `56..=99`).
pub const NUM_MILESTONE_BUCKETS: usize = 4;
/// Cap for legal random-play exploration snapshots.
pub const EXPLORE_RANDOM_CAP: usize = 512;
/// Maximum JSONL file size accepted when loading a snapshot bank or cliff bench.
pub const MAX_BANK_JSONL_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of entries written when persisting a snapshot bank JSONL.
pub const MAX_BANK_ENTRIES_SAVED: usize = 4608;

const SNAPSHOT_RNG_MIX: u64 = 0xa5a5_5a5a_1122_3344;
const BASELINE_CRISIS_MIN_POOL: usize = 16;
const BASELINE_CRISIS_FRAC: f32 = 0.25;
const BASELINE_PREFIX_THRESHOLD: f32 = 0.55;
const BANK_LINE_OVERHEAD_BYTES: usize = 4096;
const EXPLORE_MIN_ROUND: usize = 5;
const EXPLORE_MAX_ROUND: usize = 80;
const EXPLORE_MAX_STEPS_PER_EPISODE: usize = 4096;

/// Snapshot replay scheduling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum SnapshotMode {
    Baseline,
    #[default]
    V9,
}

/// Origin stratum for a stored snapshot entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SnapshotSource {
    RecentCrisis,
    MilestoneRewind,
    MilestoneSurvival,
    ExploreRandom,
}

/// Non-terminal `ChallengeState` snapshot stored in `SnapshotBank`.
#[derive(Debug, Clone)]
pub struct SnapshotEntry {
    pub source: SnapshotSource,
    pub state: ChallengeState,
    pub round: usize,
    pub inserted_update: usize,
}

/// Reset decision emitted by [`SnapshotBank::sample_reset`].
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum ResetPlan {
    Fresh,
    Prefix(usize),
    Snapshot(ChallengeState),
    TwinPair {
        base: ChallengeState,
        twin: ChallengeState,
        shared_seed: u64,
    },
}

/// Stratified 3-layer snapshot bank for PPO resets, counterfactual twins, and PVI distillation.
#[derive(Debug, Clone)]
pub struct SnapshotBank {
    recent_crisis: Vec<SnapshotEntry>,
    recent_crisis_cursor: usize,
    milestone: [Vec<SnapshotEntry>; NUM_MILESTONE_BUCKETS],
    milestone_cursors: [usize; NUM_MILESTONE_BUCKETS],
    explore_random: Vec<SnapshotEntry>,
    explore_cursor: usize,
}

impl Default for SnapshotBank {
    fn default() -> Self {
        Self::new()
    }
}

/// Maps a Challenge round (`1..=99`) to one of 4 stratified milestone buckets.
#[inline]
pub const fn milestone_bucket(round: usize) -> usize {
    match round {
        0..=9 => 0,
        10..=25 => 1,
        26..=55 => 2,
        _ => 3,
    }
}

#[derive(Clone, Copy)]
enum PoolKind {
    Crisis,
    Milestone,
    Explore,
}

impl SnapshotBank {
    /// Creates an empty 3-layer snapshot bank.
    pub fn new() -> Self {
        Self {
            recent_crisis: Vec::new(),
            recent_crisis_cursor: 0,
            milestone: std::array::from_fn(|_| Vec::new()),
            milestone_cursors: [0; NUM_MILESTONE_BUCKETS],
            explore_random: Vec::new(),
            explore_cursor: 0,
        }
    }

    /// Inserts a short-horizon crisis snapshot into the recent ring, ignoring terminal or invalid rounds.
    pub fn push_crisis(&mut self, state: ChallengeState, update: usize) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let entry = SnapshotEntry {
            source: SnapshotSource::RecentCrisis,
            state,
            round,
            inserted_update: update,
        };
        push_ring(
            &mut self.recent_crisis,
            &mut self.recent_crisis_cursor,
            RECENT_CRISIS_CAP,
            entry,
        );
    }

    /// Inserts a long-lived milestone snapshot into its round-stratified bucket ring.
    pub fn push_milestone(&mut self, state: ChallengeState, source: SnapshotSource, update: usize) {
        if !is_valid_non_terminal(&state)
            || !matches!(
                source,
                SnapshotSource::MilestoneRewind | SnapshotSource::MilestoneSurvival
            )
        {
            return;
        }
        let round = state.round;
        let bucket = milestone_bucket(round);
        let entry = SnapshotEntry {
            source,
            state,
            round,
            inserted_update: update,
        };
        push_ring(
            &mut self.milestone[bucket],
            &mut self.milestone_cursors[bucket],
            MILESTONE_BUCKET_CAP,
            entry,
        );
    }

    /// Inserts a random-shop exploration snapshot into the exploration ring.
    pub fn push_explore(&mut self, state: ChallengeState, update: usize) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let entry = SnapshotEntry {
            source: SnapshotSource::ExploreRandom,
            state,
            round,
            inserted_update: update,
        };
        push_ring(
            &mut self.explore_random,
            &mut self.explore_cursor,
            EXPLORE_RANDOM_CAP,
            entry,
        );
    }

    /// Evicts recent crisis entries older than `ttl` updates relative to `current_update`.
    pub fn expire_crisis(&mut self, current_update: usize, ttl: usize) {
        self.recent_crisis
            .retain(|e| current_update.saturating_sub(e.inserted_update) <= ttl);
        if self.recent_crisis_cursor >= self.recent_crisis.len() {
            self.recent_crisis_cursor = 0;
        }
    }

    pub fn recent_crisis_len(&self) -> usize {
        self.recent_crisis.len()
    }

    pub fn milestone_len(&self) -> usize {
        self.milestone.iter().map(Vec::len).sum()
    }

    pub fn milestone_bucket_len(&self, bucket: usize) -> usize {
        self.milestone.get(bucket).map_or(0, Vec::len)
    }

    pub fn explore_random_len(&self) -> usize {
        self.explore_random.len()
    }

    pub fn total_len(&self) -> usize {
        self.recent_crisis_len() + self.milestone_len() + self.explore_random_len()
    }

    pub fn is_empty(&self) -> bool {
        self.total_len() == 0
    }

    /// Samples a reset plan according to `mode`, refreshing RNG seeds on any returned snapshot(s).
    pub fn sample_reset(
        &self,
        data: &GameData,
        mode: SnapshotMode,
        rng: &mut Rng,
        next_seed: u64,
        cliff_target: Option<usize>,
    ) -> ResetPlan {
        let refreshed_rng = Rng::new(next_seed ^ SNAPSHOT_RNG_MIX);
        let u = rng.next_f32();
        match mode {
            SnapshotMode::Baseline => {
                if self.recent_crisis.len() >= BASELINE_CRISIS_MIN_POOL && u < BASELINE_CRISIS_FRAC
                {
                    let mut snap = self.sample_crisis(rng);
                    snap.rng = refreshed_rng;
                    ResetPlan::Snapshot(snap)
                } else if let Some(target) = cliff_target
                    && u < BASELINE_PREFIX_THRESHOLD
                {
                    ResetPlan::Prefix(target)
                } else {
                    ResetPlan::Fresh
                }
            }
            SnapshotMode::V9 => {
                if u < 0.15 {
                    if !self.recent_crisis.is_empty() {
                        let mut snap = self.sample_crisis(rng);
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.30 {
                    if let Some(mut snap) = self.sample_milestone(rng) {
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.35 {
                    if !self.explore_random.is_empty() {
                        let mut snap = self.sample_explore(rng);
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.45 {
                    if let Some(mut base) = self.sample_any_base(rng) {
                        if let Some(mut twin) = make_counterfactual_twin(data, &base, rng) {
                            base.rng = refreshed_rng;
                            twin.rng = refreshed_rng;
                            ResetPlan::TwinPair {
                                base,
                                twin,
                                shared_seed: next_seed,
                            }
                        } else {
                            base.rng = refreshed_rng;
                            ResetPlan::Snapshot(base)
                        }
                    } else {
                        ResetPlan::Fresh
                    }
                } else {
                    ResetPlan::Fresh
                }
            }
        }
    }

    /// Samples up to `count` `(state, seed)` items across populated pools for PVI search/distillation.
    ///
    /// With probability `twin_frac` (when at least 2 slots remain), pairs `(base, s)` with a
    /// counterfactual `(twin, s)` sharing the exact same seed `s` and RNG state (CRN).
    pub fn sample_bank_states(
        &self,
        data: &GameData,
        count: usize,
        twin_frac: f32,
        rng: &mut Rng,
        seed_base: u64,
    ) -> Vec<(ChallengeState, u64)> {
        if count == 0 || self.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mut seed_cursor = 0u64;
        while out.len() < count {
            let Some(mut base) = self.sample_any_base(rng) else {
                break;
            };
            let s = seed_base.wrapping_add(seed_cursor);
            seed_cursor = seed_cursor.wrapping_add(1);
            let shared_rng = Rng::new(s ^ SNAPSHOT_RNG_MIX);

            if out.len() + 2 <= count
                && rng.chance_f32(twin_frac)
                && let Some(mut twin) = make_counterfactual_twin(data, &base, rng)
            {
                base.rng = shared_rng;
                twin.rng = shared_rng;
                out.push((base, s));
                out.push((twin, s));
            } else {
                base.rng = shared_rng;
                out.push((base, s));
            }
        }
        out
    }

    /// Atomically persists the bank as compact JSONL (`{ source, round, update, state }` per line).
    pub fn save_jsonl(&self, path: &Path) -> Result<()> {
        #[derive(serde::Serialize)]
        struct BankRecordOut<'a> {
            source: SnapshotSource,
            round: usize,
            update: usize,
            state: &'a ChallengeState,
        }

        ensure_parent_dir(path)?;
        let tmp_path = tmp_path_for(path);
        let write_result = (|| -> Result<()> {
            let file = File::create(&tmp_path)?;
            let mut writer = BufWriter::new(file);
            let entries = self
                .recent_crisis
                .iter()
                .chain(self.milestone.iter().flat_map(|b| b.iter()))
                .chain(self.explore_random.iter())
                .filter(|e| is_valid_non_terminal(&e.state))
                .take(MAX_BANK_ENTRIES_SAVED);
            for entry in entries {
                let rec = BankRecordOut {
                    source: entry.source,
                    round: entry.round,
                    update: entry.inserted_update,
                    state: &entry.state,
                };
                serde_json::to_writer(&mut writer, &rec)?;
                writer.write_all(b"\n")?;
            }
            writer.flush()?;
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = std::fs::remove_file(&tmp_path);
            return Err(err);
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Loads and validates a snapshot bank JSONL using a single file handle and strict size caps.
    pub fn load_jsonl(path: &Path, data: &GameData) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct BankRecordIn {
            source: SnapshotSource,
            round: usize,
            update: usize,
            state: serde_json::Value,
        }

        let mut reader = open_bounded_jsonl_reader(path)?;
        let mut bank = Self::new();
        let mut line = Vec::new();
        let max_line_bytes = MAX_SNAPSHOT_JSON_BYTES + BANK_LINE_OVERHEAD_BYTES;
        while read_bounded_line(&mut reader, max_line_bytes, &mut line)? {
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let rec: BankRecordIn = serde_json::from_slice(&line)?;
            let state_bytes = serde_json::to_vec(&rec.state)?;
            let state = ChallengeState::from_json_bounded(&state_bytes, data)?;
            if state.is_terminal() {
                bail!("snapshot bank JSONL cannot contain terminal state");
            }
            if rec.round != state.round {
                bail!(
                    "snapshot bank JSONL record round {} mismatches state round {}",
                    rec.round,
                    state.round
                );
            }
            match rec.source {
                SnapshotSource::RecentCrisis => bank.push_crisis(state, rec.update),
                SnapshotSource::MilestoneRewind | SnapshotSource::MilestoneSurvival => {
                    bank.push_milestone(state, rec.source, rec.update);
                }
                SnapshotSource::ExploreRandom => bank.push_explore(state, rec.update),
            }
        }
        Ok(bank)
    }

    fn sample_crisis(&self, rng: &mut Rng) -> ChallengeState {
        let idx = rng.gen_range(self.recent_crisis.len());
        self.recent_crisis[idx].state.clone()
    }

    fn sample_milestone(&self, rng: &mut Rng) -> Option<ChallengeState> {
        let mut non_empty = [0usize; NUM_MILESTONE_BUCKETS];
        let mut count = 0usize;
        for (idx, bucket) in self.milestone.iter().enumerate() {
            if !bucket.is_empty() {
                non_empty[count] = idx;
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let bucket_idx = non_empty[rng.gen_range(count)];
        let bucket = &self.milestone[bucket_idx];
        Some(bucket[rng.gen_range(bucket.len())].state.clone())
    }

    fn sample_explore(&self, rng: &mut Rng) -> ChallengeState {
        let idx = rng.gen_range(self.explore_random.len());
        self.explore_random[idx].state.clone()
    }

    fn sample_any_base(&self, rng: &mut Rng) -> Option<ChallengeState> {
        let mut pools = [PoolKind::Crisis; 3];
        let mut count = 0usize;
        if !self.recent_crisis.is_empty() {
            pools[count] = PoolKind::Crisis;
            count += 1;
        }
        if self.milestone.iter().any(|b| !b.is_empty()) {
            pools[count] = PoolKind::Milestone;
            count += 1;
        }
        if !self.explore_random.is_empty() {
            pools[count] = PoolKind::Explore;
            count += 1;
        }
        if count == 0 {
            return None;
        }
        match pools[rng.gen_range(count)] {
            PoolKind::Crisis => Some(self.sample_crisis(rng)),
            PoolKind::Milestone => self.sample_milestone(rng),
            PoolKind::Explore => Some(self.sample_explore(rng)),
        }
    }
}

/// Generates diverse non-terminal snapshots by stepping purely with uniform random legal actions.
pub fn generate_explore_random(data: &GameData, count: usize, seed: u64) -> Vec<ChallengeState> {
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    let max_episodes = count.saturating_mul(64).max(128);
    let mut mask = [false; NUM_ACTIONS];
    let mut legal = [0usize; NUM_ACTIONS];

    for ep_idx in 0..max_episodes {
        if out.len() >= count {
            break;
        }
        let ep_seed = seed
            .wrapping_add((ep_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(1);
        let mut act_rng = Rng::new(ep_seed ^ 0x517c_c1b7_2722_0a95);
        let target_round =
            EXPLORE_MIN_ROUND + act_rng.gen_range(EXPLORE_MAX_ROUND - EXPLORE_MIN_ROUND + 1);

        let mut st = ChallengeState::new(data, ep_seed);
        let mut mid_sample: Option<ChallengeState> = None;
        let mut mid_candidates = 0usize;

        for _ in 0..EXPLORE_MAX_STEPS_PER_EPISODE {
            if st.is_terminal() || st.round >= target_round {
                break;
            }
            if st.round >= EXPLORE_MIN_ROUND
                && (st.phase == Phase::SoulShop
                    || (st.phase == Phase::BoardReroll && st.turn_in_round == 1))
            {
                mid_candidates += 1;
                if act_rng.gen_range(mid_candidates) == 0 {
                    mid_sample = Some(st.clone());
                }
            }
            st.legal_action_mask(data, &mut mask);
            let mut legal_len = 0usize;
            for (idx, &ok) in mask.iter().enumerate() {
                if ok {
                    legal[legal_len] = idx;
                    legal_len += 1;
                }
            }
            if legal_len == 0 {
                break;
            }
            let act = legal[act_rng.gen_range(legal_len)];
            st.step(data, act);
        }

        if is_valid_non_terminal(&st) && st.round >= target_round && st.validate(data).is_ok() {
            out.push(st);
        } else if let Some(mid) = mid_sample
            && is_valid_non_terminal(&mid)
            && mid.validate(data).is_ok()
        {
            out.push(mid);
        }
    }
    out
}

/// Builds a legal counterfactual twin of `base` by advancing one eligible `SoulTechTree` prefix.
///
/// Never mutates `base`; returns `None` when `base` is terminal or no tree can legally advance.
pub fn make_counterfactual_twin(
    data: &GameData,
    base: &ChallengeState,
    rng: &mut Rng,
) -> Option<ChallengeState> {
    if base.is_terminal() {
        return None;
    }

    let loss_budget = (base.max_lp - base.lp).max(0) as usize;
    let mut candidates: Vec<(usize, usize, usize)> = Vec::with_capacity(data.soul_tech_trees.len());

    for (tree_idx, tree) in data.soul_tech_trees.iter().enumerate() {
        if tree.is_empty() {
            continue;
        }
        let owned_prefix = tree
            .souls()
            .iter()
            .take_while(|&&s_idx| base.owns_soul(s_idx))
            .count();
        // Skip trees whose unowned suffix contains a gap violating chain prerequisites.
        if tree.souls()[owned_prefix..]
            .iter()
            .any(|&s_idx| base.owns_soul(s_idx))
        {
            continue;
        }
        let max_allowed = match tree.appearance() {
            SoulAppearOn::Lose => tree.len().min(loss_budget),
            SoulAppearOn::Win | SoulAppearOn::Always => tree.len(),
        };
        if owned_prefix < max_allowed {
            candidates.push((tree_idx, owned_prefix, max_allowed));
        }
    }

    if candidates.is_empty() {
        return None;
    }

    let (tree_idx, owned_prefix, max_allowed) = candidates[rng.gen_range(candidates.len())];
    let target_depth = owned_prefix + 1 + rng.gen_range(max_allowed - owned_prefix);

    let mut twin = base.clone();
    let applied = twin.apply_tech_tree_prefix(data, &data.soul_tech_trees[tree_idx], target_depth);
    if applied > 0 && !twin.is_terminal() && twin.validate(data).is_ok() {
        Some(twin)
    } else {
        None
    }
}

/// Atomically writes a non-empty slice of non-terminal cliff-bench states to JSONL.
pub fn save_cliff_bench_jsonl(states: &[ChallengeState], path: &Path) -> Result<()> {
    if states.is_empty() {
        bail!("cannot save empty cliff bench");
    }
    for (idx, st) in states.iter().enumerate() {
        if !is_valid_non_terminal(st) {
            bail!(
                "cliff bench state at index {idx} is terminal or has invalid round {}",
                st.round
            );
        }
    }

    ensure_parent_dir(path)?;
    let tmp_path = tmp_path_for(path);
    let write_result = (|| -> Result<()> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        for st in states {
            serde_json::to_writer(&mut writer, st)?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

/// Loads and validates a cliff-bench JSONL using a single bounded file handle.
pub fn load_cliff_bench_jsonl(path: &Path, data: &GameData) -> Result<Vec<ChallengeState>> {
    let mut reader = open_bounded_jsonl_reader(path)?;
    let mut states = Vec::new();
    let mut line = Vec::new();
    while read_bounded_line(&mut reader, MAX_SNAPSHOT_JSON_BYTES, &mut line)? {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let st = ChallengeState::from_json_bounded(&line, data)?;
        if st.is_terminal() {
            bail!("cliff bench JSONL cannot contain terminal state");
        }
        states.push(st);
    }
    Ok(states)
}

#[inline]
fn is_valid_non_terminal(state: &ChallengeState) -> bool {
    !state.is_terminal() && (1..=99).contains(&state.round)
}

fn push_ring<T>(buf: &mut Vec<T>, cursor: &mut usize, cap: usize, item: T) {
    if buf.len() < cap {
        buf.push(item);
    } else {
        buf[*cursor] = item;
        *cursor = (*cursor + 1) % cap;
    }
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(os)
}

struct BoundedJsonlReader {
    inner: BufReader<std::io::Take<File>>,
    bytes_read: u64,
}

fn open_bounded_jsonl_reader(path: &Path) -> Result<BoundedJsonlReader> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        bail!("JSONL path is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_BANK_JSONL_BYTES {
        bail!(
            "JSONL file exceeds maximum size ({} > {} bytes): {}",
            meta.len(),
            MAX_BANK_JSONL_BYTES,
            path.display()
        );
    }
    Ok(BoundedJsonlReader {
        inner: BufReader::new(file.take(MAX_BANK_JSONL_BYTES + 1)),
        bytes_read: 0,
    })
}

fn read_bounded_line(
    reader: &mut BoundedJsonlReader,
    max_bytes: usize,
    buf: &mut Vec<u8>,
) -> Result<bool> {
    buf.clear();
    loop {
        let available = reader.inner.fill_buf()?;
        if available.is_empty() {
            return Ok(!buf.is_empty());
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk_len = nl_pos + 1;
            reader.bytes_read += chunk_len as u64;
            if reader.bytes_read > MAX_BANK_JSONL_BYTES {
                bail!("JSONL file exceeds maximum size ({MAX_BANK_JSONL_BYTES} bytes)");
            }
            if buf.len() + nl_pos > max_bytes {
                bail!(
                    "JSONL line exceeds maximum size ({} > {} bytes)",
                    buf.len() + nl_pos,
                    max_bytes
                );
            }
            buf.extend_from_slice(&available[..nl_pos]);
            reader.inner.consume(chunk_len);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(true);
        }
        let len = available.len();
        reader.bytes_read += len as u64;
        if reader.bytes_read > MAX_BANK_JSONL_BYTES {
            bail!("JSONL file exceeds maximum size ({MAX_BANK_JSONL_BYTES} bytes)");
        }
        if buf.len() + len > max_bytes {
            bail!("JSONL line exceeds maximum size (> {max_bytes} bytes)");
        }
        buf.extend_from_slice(available);
        reader.inner.consume(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn test_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pukey_ai_snapshot_bank_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn state_at_round(data: &GameData, seed: u64, round: usize) -> ChallengeState {
        let mut st = ChallengeState::new(data, seed);
        st.round = round;
        st
    }

    fn make_lv3_busted_state(data: &GameData, seed: u64) -> ChallengeState {
        let mut st = ChallengeState::new(data, seed);
        let lvl3 = data.player_level(3);
        st.player_level = 3;
        st.total_battle_xp = data.challenge_xp_bounds(3).0;
        st.base_player_alcohol_max = lvl3.alcohol_max;
        st.player_alcohol_max = lvl3.alcohol_max;
        st.hand_limit = lvl3.hand_limit;
        st.max_lp = lvl3.lp.clamp(0, 5);
        st.lp = 0;
        assert_eq!(st.max_lp, 1);
        assert!(!st.is_terminal());
        st.validate(data).unwrap();
        st
    }

    #[test]
    fn stratified_milestone_buckets_cap_and_expire_crisis() {
        let data = GameData::load_embedded().unwrap();
        assert_eq!(milestone_bucket(1), 0);
        assert_eq!(milestone_bucket(9), 0);
        assert_eq!(milestone_bucket(10), 1);
        assert_eq!(milestone_bucket(25), 1);
        assert_eq!(milestone_bucket(26), 2);
        assert_eq!(milestone_bucket(55), 2);
        assert_eq!(milestone_bucket(56), 3);
        assert_eq!(milestone_bucket(98), 3);
        assert_eq!(milestone_bucket(99), 3);

        let mut bank = SnapshotBank::new();
        for i in 0..600usize {
            bank.push_milestone(
                state_at_round(&data, i as u64, 5),
                SnapshotSource::MilestoneRewind,
                i,
            );
            bank.push_milestone(
                state_at_round(&data, (i + 1000) as u64, 15),
                SnapshotSource::MilestoneSurvival,
                i,
            );
            bank.push_milestone(
                state_at_round(&data, (i + 2000) as u64, 40),
                SnapshotSource::MilestoneRewind,
                i,
            );
            bank.push_milestone(
                state_at_round(&data, (i + 3000) as u64, 75),
                SnapshotSource::MilestoneSurvival,
                i,
            );
        }
        for b in 0..NUM_MILESTONE_BUCKETS {
            assert_eq!(bank.milestone_bucket_len(b), MILESTONE_BUCKET_CAP);
        }
        assert_eq!(bank.milestone_len(), 4 * MILESTONE_BUCKET_CAP);

        // Terminal states must be silently ignored across all push methods.
        let mut terminal = ChallengeState::new(&data, 999);
        terminal.phase = Phase::Terminal { cleared: false };
        bank.push_crisis(terminal.clone(), 1);
        bank.push_milestone(terminal.clone(), SnapshotSource::MilestoneRewind, 1);
        bank.push_explore(terminal, 1);
        assert_eq!(bank.recent_crisis_len(), 0);
        assert_eq!(bank.explore_random_len(), 0);

        // Crisis expiry keeps entries within TTL and evicts older ones.
        bank.push_crisis(state_at_round(&data, 1, 10), 10);
        bank.push_crisis(state_at_round(&data, 2, 12), 20);
        bank.push_crisis(state_at_round(&data, 3, 14), 35);
        assert_eq!(bank.recent_crisis_len(), 3);
        bank.expire_crisis(40, 20);
        assert_eq!(bank.recent_crisis_len(), 2);
        assert!(bank.recent_crisis.iter().all(|e| e.inserted_update >= 20));
    }

    #[test]
    fn generate_explore_random_produces_valid_diverse_states() {
        let data = GameData::load_embedded().unwrap();
        let snaps = generate_explore_random(&data, 24, 12345);
        assert!(!snaps.is_empty());
        assert!(snaps.len() <= 24);
        for st in &snaps {
            assert!(!st.is_terminal());
            assert!(st.round >= EXPLORE_MIN_ROUND);
            st.validate(&data).unwrap();
        }
        let distinct_rounds: std::collections::BTreeSet<usize> =
            snaps.iter().map(|s| s.round).collect();
        let distinct_coins: std::collections::BTreeSet<i32> =
            snaps.iter().map(|s| s.coins).collect();
        assert!(distinct_rounds.len() > 1 || distinct_coins.len() > 1);
    }

    #[test]
    fn counterfactual_twin_handles_win_lose_and_exhausted_states() {
        let data = GameData::load_embedded().unwrap();
        let mut rng = Rng::new(777);

        // 1. Fresh Lv.1 state (`max_lp == lp == 0`) can legally receive Win trees, never Lose trees,
        // and never mutates `base`.
        let base_fresh = ChallengeState::new(&data, 101);
        let base_fresh_copy = base_fresh.clone();
        let ice01 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE01").unwrap();
        for _ in 0..16 {
            let twin = make_counterfactual_twin(&data, &base_fresh, &mut rng)
                .expect("fresh state has 8 eligible Win trees");
            assert_eq!(base_fresh, base_fresh_copy);
            assert!(!twin.is_terminal());
            assert!(!twin.owns_soul(ice01));
            assert!(twin.owned_unique_souls != base_fresh.owned_unique_souls);
            twin.validate(&data).unwrap();
        }

        // 2. Lv.3 busted state (`max_lp = 1, lp = 0`) with all Win trees owned only has ICE eligible,
        // clamped strictly to loss budget `1`.
        let mut only_ice_left = make_lv3_busted_state(&data, 202);
        for tree in &data.soul_tech_trees {
            if tree.appearance() != SoulAppearOn::Lose {
                only_ice_left.apply_tech_tree_prefix(&data, tree, tree.len());
            }
        }
        only_ice_left.validate(&data).unwrap();

        let ice02 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE02").unwrap();
        let twin_ice = make_counterfactual_twin(&data, &only_ice_left, &mut rng)
            .expect("ICE01 should be eligible with loss budget 1");
        assert!(twin_ice.owns_soul(ice01));
        assert!(!twin_ice.owns_soul(ice02));
        twin_ice.validate(&data).unwrap();

        // 3. Exhausted state (all Win trees + ICE01 at loss budget 1) returns None cleanly.
        assert!(make_counterfactual_twin(&data, &twin_ice, &mut rng).is_none());

        // 4. Fresh Lv.1 state with all Win trees owned (`lp == max_lp == 0`) must NEVER apply ICE.
        let mut fresh_all_win = base_fresh.clone();
        for tree in &data.soul_tech_trees {
            if tree.appearance() != SoulAppearOn::Lose {
                fresh_all_win.apply_tech_tree_prefix(&data, tree, tree.len());
            }
        }
        assert!(make_counterfactual_twin(&data, &fresh_all_win, &mut rng).is_none());
    }

    #[test]
    fn sample_reset_and_pvi_batch_preserve_crn_twin_invariants() {
        let data = GameData::load_embedded().unwrap();
        let mut bank = SnapshotBank::new();

        for i in 0..40u64 {
            bank.push_crisis(state_at_round(&data, i + 1, 12), i as usize);
        }
        bank.push_milestone(
            state_at_round(&data, 500, 30),
            SnapshotSource::MilestoneSurvival,
            5,
        );
        for st in generate_explore_random(&data, 8, 999) {
            bank.push_explore(st, 5);
        }

        let mut rng = Rng::new(4242);
        let mut saw_baseline_snap = false;
        let mut saw_baseline_prefix = false;
        let mut saw_baseline_fresh = false;
        for step in 0..400u64 {
            match bank.sample_reset(
                &data,
                SnapshotMode::Baseline,
                &mut rng,
                10_000 + step,
                Some(22),
            ) {
                ResetPlan::Fresh => saw_baseline_fresh = true,
                ResetPlan::Prefix(t) => {
                    assert_eq!(t, 22);
                    saw_baseline_prefix = true;
                }
                ResetPlan::Snapshot(s) => {
                    assert!(!s.is_terminal());
                    saw_baseline_snap = true;
                }
                ResetPlan::TwinPair { .. } => panic!("Baseline mode must not emit TwinPair"),
            }
        }
        assert!(saw_baseline_snap && saw_baseline_prefix && saw_baseline_fresh);

        let mut saw_v9_fresh = false;
        let mut saw_v9_snap = false;
        let mut saw_v9_twin = false;
        for step in 0..600u64 {
            let next_seed = 20_000 + step;
            match bank.sample_reset(&data, SnapshotMode::V9, &mut rng, next_seed, Some(22)) {
                ResetPlan::Fresh => saw_v9_fresh = true,
                ResetPlan::Prefix(_) => panic!("V9 mode must not emit Prefix"),
                ResetPlan::Snapshot(s) => {
                    assert!(!s.is_terminal());
                    assert_eq!(s.rng, Rng::new(next_seed ^ SNAPSHOT_RNG_MIX));
                    saw_v9_snap = true;
                }
                ResetPlan::TwinPair {
                    base,
                    twin,
                    shared_seed,
                } => {
                    assert_eq!(shared_seed, next_seed);
                    assert_eq!(base.rng, twin.rng);
                    assert_eq!(base.rng, Rng::new(shared_seed ^ SNAPSHOT_RNG_MIX));
                    assert_ne!(base.owned_unique_souls, twin.owned_unique_souls);
                    twin.validate(&data).unwrap();
                    saw_v9_twin = true;
                }
            }
        }
        assert!(saw_v9_fresh && saw_v9_snap && saw_v9_twin);

        // PVI batch sampler with twin_frac = 1.0 pairs twins with identical seed & RNG state.
        let batch = bank.sample_bank_states(&data, 10, 1.0, &mut rng, 80_000);
        assert_eq!(batch.len(), 10);
        for pair in batch.as_chunks::<2>().0 {
            let (ref base, s0) = pair[0];
            let (ref twin, s1) = pair[1];
            assert_eq!(s0, s1);
            assert_eq!(base.rng, twin.rng);
            assert_ne!(base.owned_unique_souls, twin.owned_unique_souls);
        }
    }

    #[test]
    fn jsonl_roundtrip_and_bounded_validation_rejects_bad_inputs() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("jsonl");

        // 1. SnapshotBank atomic save + load round-trip.
        let mut bank = SnapshotBank::new();
        let s_crisis = state_at_round(&data, 11, 8);
        let s_rewind = state_at_round(&data, 22, 18);
        let s_surv = state_at_round(&data, 33, 42);
        let s_exp = state_at_round(&data, 44, 61);
        bank.push_crisis(s_crisis.clone(), 7);
        bank.push_milestone(s_rewind.clone(), SnapshotSource::MilestoneRewind, 8);
        bank.push_milestone(s_surv.clone(), SnapshotSource::MilestoneSurvival, 9);
        bank.push_explore(s_exp.clone(), 10);

        let bank_path = dir.join("nested").join("bank.jsonl");
        bank.save_jsonl(&bank_path).unwrap();
        let loaded = SnapshotBank::load_jsonl(&bank_path, &data).unwrap();
        assert_eq!(loaded.recent_crisis_len(), 1);
        assert_eq!(loaded.milestone_len(), 2);
        assert_eq!(loaded.explore_random_len(), 1);
        assert_eq!(loaded.recent_crisis[0].state, s_crisis);
        assert_eq!(loaded.explore_random[0].state, s_exp);

        // Reject directory (non-regular file), terminal state, corrupt JSON, and oversized line.
        assert!(SnapshotBank::load_jsonl(&dir, &data).is_err());

        let mut term = s_crisis.clone();
        term.phase = Phase::Terminal { cleared: false };
        let term_line = format!(
            "{{\"source\":\"RecentCrisis\",\"round\":{},\"update\":1,\"state\":{}}}\n",
            term.round,
            serde_json::to_string(&term).unwrap()
        );
        let bad_term_path = dir.join("bad_term_bank.jsonl");
        std::fs::write(&bad_term_path, term_line).unwrap();
        assert!(SnapshotBank::load_jsonl(&bad_term_path, &data).is_err());

        let corrupt_bank_path = dir.join("corrupt_bank.jsonl");
        std::fs::write(&corrupt_bank_path, "{not json}\n").unwrap();
        assert!(SnapshotBank::load_jsonl(&corrupt_bank_path, &data).is_err());

        let oversized_bank_path = dir.join("oversized_bank.jsonl");
        let big_line = vec![b' '; MAX_SNAPSHOT_JSON_BYTES + BANK_LINE_OVERHEAD_BYTES + 8];
        std::fs::write(&oversized_bank_path, big_line).unwrap();
        assert!(SnapshotBank::load_jsonl(&oversized_bank_path, &data).is_err());

        // 2. Cliff bench save + load round-trip and rejections.
        let bench_path = dir.join("cliff_bench.jsonl");
        let bench = vec![s_crisis.clone(), s_rewind.clone(), s_surv.clone()];
        save_cliff_bench_jsonl(&bench, &bench_path).unwrap();
        let loaded_bench = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert_eq!(loaded_bench, bench);

        assert!(save_cliff_bench_jsonl(&[], &bench_path).is_err());
        assert!(save_cliff_bench_jsonl(&[term.clone()], &bench_path).is_err());

        let bad_term_bench = dir.join("bad_term_bench.jsonl");
        std::fs::write(
            &bad_term_bench,
            format!("{}\n", serde_json::to_string(&term).unwrap()),
        )
        .unwrap();
        assert!(load_cliff_bench_jsonl(&bad_term_bench, &data).is_err());

        let oversized_bench = dir.join("oversized_bench.jsonl");
        let big_bench_line = vec![b' '; MAX_SNAPSHOT_JSON_BYTES + 1];
        std::fs::write(&oversized_bench, big_bench_line).unwrap();
        assert!(load_cliff_bench_jsonl(&oversized_bench, &data).is_err());

        let corrupt_bench = dir.join("corrupt_bench.jsonl");
        std::fs::write(&corrupt_bench, "{\"round\":0}\n").unwrap();
        assert!(load_cliff_bench_jsonl(&corrupt_bench, &data).is_err());

        assert!(load_cliff_bench_jsonl(&dir, &data).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
