use anyhow::{Result, bail};
use pukey_sim::data::SoulAppearOn;
use pukey_sim::{ChallengeState, GameData, MAX_SNAPSHOT_JSON_BYTES, NUM_ACTIONS, Phase, Rng};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Cap for the short-horizon recent crisis replay ring.
pub const RECENT_CRISIS_CAP: usize = 2048;
/// Cap per round-stratified milestone sub-bucket (`2 * 256 = 512` per round bucket, `4 * 512 = 2048` total).
pub const MILESTONE_SUB_BUCKET_CAP: usize = 256;
/// Number of round-stratified milestone buckets (`1..=9`, `10..=25`, `26..=55`, `56..=99`).
pub const NUM_MILESTONE_BUCKETS: usize = 4;
/// Cap for legal random-play exploration snapshots.
pub const EXPLORE_RANDOM_CAP: usize = 512;
/// Maximum JSONL file size accepted when loading a snapshot bank or cliff bench.
pub const MAX_BANK_JSONL_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of entries written when persisting a snapshot bank JSONL.
pub const MAX_BANK_ENTRIES_SAVED: usize = 4608;
/// Default TTL (in updates / iterations) for short-horizon recent crisis snapshots.
pub const RECENT_CRISIS_TTL: usize = 20;
/// Minimum round required for a rewind snapshot to be harvested into the milestone bank.
pub const MIN_MILESTONE_REWIND_ROUND: usize = 5;
/// Maximum `age` accepted when reloading a snapshot bank JSONL, guaranteeing massive clock headroom.
pub const MAX_LOADED_SNAPSHOT_AGE: usize = 1_000_000;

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
    pub inserted_clock: usize,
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
    clock: usize,
    recent_crisis: Vec<SnapshotEntry>,
    recent_crisis_cursor: usize,
    milestone_rewind: [Vec<SnapshotEntry>; NUM_MILESTONE_BUCKETS],
    milestone_rewind_cursors: [usize; NUM_MILESTONE_BUCKETS],
    milestone_survival: [Vec<SnapshotEntry>; NUM_MILESTONE_BUCKETS],
    milestone_survival_cursors: [usize; NUM_MILESTONE_BUCKETS],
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
            clock: 0,
            recent_crisis: Vec::new(),
            recent_crisis_cursor: 0,
            milestone_rewind: std::array::from_fn(|_| Vec::new()),
            milestone_rewind_cursors: [0; NUM_MILESTONE_BUCKETS],
            milestone_survival: std::array::from_fn(|_| Vec::new()),
            milestone_survival_cursors: [0; NUM_MILESTONE_BUCKETS],
            explore_random: Vec::new(),
            explore_cursor: 0,
        }
    }

    /// Inserts a short-horizon crisis snapshot into the recent ring, ignoring terminal or invalid rounds.
    pub fn push_crisis(&mut self, state: ChallengeState) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let entry = SnapshotEntry {
            source: SnapshotSource::RecentCrisis,
            state,
            round,
            inserted_clock: self.clock,
        };
        push_ring(
            &mut self.recent_crisis,
            &mut self.recent_crisis_cursor,
            RECENT_CRISIS_CAP,
            entry,
        );
    }

    /// Inserts a long-lived milestone snapshot into its stage-separated round-stratified ring.
    pub fn push_milestone(&mut self, state: ChallengeState, source: SnapshotSource) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let bucket = milestone_bucket(round);
        let entry = SnapshotEntry {
            source,
            state,
            round,
            inserted_clock: self.clock,
        };
        match source {
            SnapshotSource::MilestoneRewind => push_ring(
                &mut self.milestone_rewind[bucket],
                &mut self.milestone_rewind_cursors[bucket],
                MILESTONE_SUB_BUCKET_CAP,
                entry,
            ),
            SnapshotSource::MilestoneSurvival => push_ring(
                &mut self.milestone_survival[bucket],
                &mut self.milestone_survival_cursors[bucket],
                MILESTONE_SUB_BUCKET_CAP,
                entry,
            ),
            _ => {}
        }
    }

    /// Inserts a random-shop exploration snapshot into the exploration ring.
    pub fn push_explore(&mut self, state: ChallengeState) {
        if !is_valid_non_terminal(&state) {
            return;
        }
        let round = state.round;
        let entry = SnapshotEntry {
            source: SnapshotSource::ExploreRandom,
            state,
            round,
            inserted_clock: self.clock,
        };
        push_ring(
            &mut self.explore_random,
            &mut self.explore_cursor,
            EXPLORE_RANDOM_CAP,
            entry,
        );
    }

    /// Advances the internal monotonic clock by 1 and evicts recent crisis entries older than `ttl`.
    pub fn advance_clock_and_expire(&mut self, ttl: usize) {
        self.clock = self.clock.saturating_add(1);
        if self
            .recent_crisis
            .iter()
            .any(|e| self.clock.saturating_sub(e.inserted_clock) > ttl)
        {
            // Restore chronological oldest-first order before `retain` shrinks below cap so
            // subsequent appends keep `cursor == 0` invariant intact.
            if self.recent_crisis_cursor > 0 && self.recent_crisis_cursor < self.recent_crisis.len()
            {
                self.recent_crisis.rotate_left(self.recent_crisis_cursor);
            }
            self.recent_crisis_cursor = 0;
            self.recent_crisis
                .retain(|e| self.clock.saturating_sub(e.inserted_clock) <= ttl);
        }
    }

    pub fn recent_crisis_len(&self) -> usize {
        self.recent_crisis.len()
    }

    pub fn milestone_rewind_len(&self) -> usize {
        self.milestone_rewind.iter().map(Vec::len).sum()
    }

    pub fn milestone_survival_len(&self) -> usize {
        self.milestone_survival.iter().map(Vec::len).sum()
    }

    pub fn milestone_len(&self) -> usize {
        self.milestone_rewind_len() + self.milestone_survival_len()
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
                if u < 0.12 {
                    if !self.recent_crisis.is_empty() {
                        let mut snap = self.sample_crisis(rng);
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.22 {
                    if let Some(mut snap) = self.sample_milestone(rng) {
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.25 {
                    if !self.explore_random.is_empty() {
                        let mut snap = self.sample_explore(rng);
                        snap.rng = refreshed_rng;
                        ResetPlan::Snapshot(snap)
                    } else {
                        ResetPlan::Fresh
                    }
                } else if u < 0.30 {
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
                } else if u < 0.50 {
                    if let Some(target) = cliff_target {
                        ResetPlan::Prefix(target)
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

    /// Atomically persists the bank as compact JSONL (`{ source, round, age, state }` per line).
    pub fn save_jsonl(&self, path: &Path) -> Result<()> {
        #[derive(serde::Serialize)]
        struct BankRecordOut<'a> {
            source: SnapshotSource,
            round: usize,
            age: usize,
            state: &'a ChallengeState,
        }

        let max_line_bytes = MAX_SNAPSHOT_JSON_BYTES + BANK_LINE_OVERHEAD_BYTES;
        write_atomic_bounded_jsonl(path, |writer, line_buf, total_bytes| {
            let entries = iter_ring_oldest_first(&self.recent_crisis, self.recent_crisis_cursor)
                .chain(
                    self.milestone_rewind
                        .iter()
                        .zip(self.milestone_rewind_cursors.iter())
                        .flat_map(|(b, &c)| iter_ring_oldest_first(b, c)),
                )
                .chain(
                    self.milestone_survival
                        .iter()
                        .zip(self.milestone_survival_cursors.iter())
                        .flat_map(|(b, &c)| iter_ring_oldest_first(b, c)),
                )
                .chain(iter_ring_oldest_first(
                    &self.explore_random,
                    self.explore_cursor,
                ))
                .filter(|e| is_valid_non_terminal(&e.state))
                .take(MAX_BANK_ENTRIES_SAVED);
            for entry in entries {
                let rec = BankRecordOut {
                    source: entry.source,
                    round: entry.round,
                    age: self.clock.saturating_sub(entry.inserted_clock),
                    state: &entry.state,
                };
                write_bounded_json_line(writer, line_buf, total_bytes, max_line_bytes, &rec)?;
                if line_buf.len() > MAX_SNAPSHOT_JSON_BYTES {
                    let state_bytes = serde_json::to_vec(&entry.state)?;
                    if state_bytes.len() > MAX_SNAPSHOT_JSON_BYTES {
                        bail!(
                            "snapshot JSON exceeds maximum size ({} > {} bytes)",
                            state_bytes.len(),
                            MAX_SNAPSHOT_JSON_BYTES
                        );
                    }
                }
            }
            Ok(())
        })
    }

    /// Loads and validates a snapshot bank JSONL using a single file handle and strict size caps.
    pub fn load_jsonl(path: &Path, data: &GameData) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct BankRecordIn {
            source: SnapshotSource,
            round: usize,
            age: usize,
            state: serde_json::Value,
        }

        struct LoadedEntry {
            source: SnapshotSource,
            state: ChallengeState,
            age: usize,
        }

        let mut reader = open_bounded_jsonl_reader(path)?;
        let mut loaded = Vec::new();
        let mut line = Vec::new();
        let max_line_bytes = MAX_SNAPSHOT_JSON_BYTES + BANK_LINE_OVERHEAD_BYTES;
        while read_bounded_line(&mut reader, max_line_bytes, &mut line)? {
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let rec: BankRecordIn = serde_json::from_slice(&line)?;
            if rec.age > MAX_LOADED_SNAPSHOT_AGE {
                bail!(
                    "snapshot bank JSONL record age {} exceeds maximum {}",
                    rec.age,
                    MAX_LOADED_SNAPSHOT_AGE
                );
            }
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
            loaded.push(LoadedEntry {
                source: rec.source,
                state,
                age: rec.age,
            });
        }

        let mut bank = Self::new();
        bank.clock = loaded.iter().map(|e| e.age).max().unwrap_or(0);
        for item in loaded {
            if !is_valid_non_terminal(&item.state) {
                continue;
            }
            let round = item.state.round;
            let entry = SnapshotEntry {
                source: item.source,
                state: item.state,
                round,
                inserted_clock: bank.clock.saturating_sub(item.age),
            };
            match item.source {
                SnapshotSource::RecentCrisis => push_ring(
                    &mut bank.recent_crisis,
                    &mut bank.recent_crisis_cursor,
                    RECENT_CRISIS_CAP,
                    entry,
                ),
                SnapshotSource::MilestoneRewind => {
                    let bucket = milestone_bucket(round);
                    push_ring(
                        &mut bank.milestone_rewind[bucket],
                        &mut bank.milestone_rewind_cursors[bucket],
                        MILESTONE_SUB_BUCKET_CAP,
                        entry,
                    );
                }
                SnapshotSource::MilestoneSurvival => {
                    let bucket = milestone_bucket(round);
                    push_ring(
                        &mut bank.milestone_survival[bucket],
                        &mut bank.milestone_survival_cursors[bucket],
                        MILESTONE_SUB_BUCKET_CAP,
                        entry,
                    );
                }
                SnapshotSource::ExploreRandom => push_ring(
                    &mut bank.explore_random,
                    &mut bank.explore_cursor,
                    EXPLORE_RANDOM_CAP,
                    entry,
                ),
            }
        }
        Ok(bank)
    }

    fn sample_crisis(&self, rng: &mut Rng) -> ChallengeState {
        let idx = rng.gen_range(self.recent_crisis.len());
        self.recent_crisis[idx].state.clone()
    }

    fn sample_milestone(&self, rng: &mut Rng) -> Option<ChallengeState> {
        let mut non_empty: [&[SnapshotEntry]; 2 * NUM_MILESTONE_BUCKETS] =
            [&[]; 2 * NUM_MILESTONE_BUCKETS];
        let mut count = 0usize;
        for bucket in self
            .milestone_rewind
            .iter()
            .chain(self.milestone_survival.iter())
        {
            if !bucket.is_empty() {
                non_empty[count] = bucket.as_slice();
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let bucket = non_empty[rng.gen_range(count)];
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
        if self.milestone_len() > 0 {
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

    write_atomic_bounded_jsonl(path, |writer, line_buf, total_bytes| {
        for st in states {
            write_bounded_json_line(writer, line_buf, total_bytes, MAX_SNAPSHOT_JSON_BYTES, st)?;
        }
        Ok(())
    })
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

fn iter_ring_oldest_first(
    ring: &[SnapshotEntry],
    cursor: usize,
) -> impl Iterator<Item = &SnapshotEntry> {
    let split = if ring.is_empty() {
        0
    } else {
        cursor % ring.len()
    };
    ring[split..].iter().chain(ring[..split].iter())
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

fn create_unique_tmp_file(path: &Path) -> Result<(PathBuf, File)> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    const TMP_CREATE_MAX_RETRIES: usize = 64;

    let pid = std::process::id();
    for _ in 0..TMP_CREATE_MAX_RETRIES {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut os = path.as_os_str().to_os_string();
        os.push(format!(".tmp.{pid}.{seq}"));
        let tmp_path = PathBuf::from(os);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    bail!(
        "failed to create unique temporary file for {} after {} attempts",
        path.display(),
        TMP_CREATE_MAX_RETRIES
    )
}

fn write_bounded_json_line<T: serde::Serialize>(
    writer: &mut BufWriter<File>,
    line_buf: &mut Vec<u8>,
    total_bytes: &mut usize,
    max_line_bytes: usize,
    value: &T,
) -> Result<()> {
    line_buf.clear();
    serde_json::to_writer(&mut *line_buf, value)?;
    if line_buf.len() > max_line_bytes {
        bail!(
            "JSONL line exceeds maximum size ({} > {} bytes)",
            line_buf.len(),
            max_line_bytes
        );
    }
    let next_total = total_bytes
        .checked_add(line_buf.len() + 1)
        .ok_or_else(|| anyhow::anyhow!("JSONL file size overflow"))?;
    if next_total > MAX_BANK_JSONL_BYTES as usize {
        bail!(
            "JSONL file exceeds maximum size ({} > {} bytes)",
            next_total,
            MAX_BANK_JSONL_BYTES
        );
    }
    writer.write_all(line_buf)?;
    writer.write_all(b"\n")?;
    *total_bytes = next_total;
    Ok(())
}

fn write_atomic_bounded_jsonl<F>(path: &Path, mut write_lines: F) -> Result<()>
where
    F: FnMut(&mut BufWriter<File>, &mut Vec<u8>, &mut usize) -> Result<()>,
{
    ensure_parent_dir(path)?;
    let (tmp_path, file) = create_unique_tmp_file(path)?;
    let mut writer = BufWriter::new(file);
    let mut line_buf = Vec::with_capacity(4096);
    let mut total_bytes = 0usize;
    let write_res = (|| -> Result<()> {
        write_lines(&mut writer, &mut line_buf, &mut total_bytes)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        drop(writer);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(writer);
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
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

    fn test_temp_dir(label: &str) -> PathBuf {
        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("pukey_ai_snapshot_bank_{label}_{pid}_{seq}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return dir,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create test dir {}: {e}", dir.display()),
            }
        }
        panic!("failed to create unique test temp dir for {label}");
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
            );
            bank.push_milestone(
                state_at_round(&data, (i + 1000) as u64, 15),
                SnapshotSource::MilestoneSurvival,
            );
            bank.push_milestone(
                state_at_round(&data, (i + 2000) as u64, 40),
                SnapshotSource::MilestoneRewind,
            );
            bank.push_milestone(
                state_at_round(&data, (i + 3000) as u64, 75),
                SnapshotSource::MilestoneSurvival,
            );
        }
        for bucket_idx in [0usize, 2] {
            assert_eq!(
                bank.milestone_rewind[bucket_idx].len(),
                MILESTONE_SUB_BUCKET_CAP
            );
            assert!(bank.milestone_survival[bucket_idx].is_empty());
        }
        for bucket_idx in [1usize, 3] {
            assert_eq!(
                bank.milestone_survival[bucket_idx].len(),
                MILESTONE_SUB_BUCKET_CAP
            );
            assert!(bank.milestone_rewind[bucket_idx].is_empty());
        }
        assert_eq!(bank.milestone_len(), 4 * MILESTONE_SUB_BUCKET_CAP);

        // Terminal states must be silently ignored across all push methods.
        let mut terminal = ChallengeState::new(&data, 999);
        terminal.phase = Phase::Terminal { cleared: false };
        bank.push_crisis(terminal.clone());
        bank.push_milestone(terminal.clone(), SnapshotSource::MilestoneRewind);
        bank.push_explore(terminal);
        assert_eq!(bank.recent_crisis_len(), 0);
        assert_eq!(bank.explore_random_len(), 0);

        // Crisis expiry keeps entries within TTL and evicts older ones.
        bank.clock = 10;
        bank.push_crisis(state_at_round(&data, 1, 10));
        bank.clock = 20;
        bank.push_crisis(state_at_round(&data, 2, 12));
        bank.clock = 35;
        bank.push_crisis(state_at_round(&data, 3, 14));
        assert_eq!(bank.recent_crisis_len(), 3);
        bank.clock = 39;
        bank.advance_clock_and_expire(RECENT_CRISIS_TTL);
        assert_eq!(bank.clock, 40);
        assert_eq!(bank.recent_crisis_len(), 2);
        assert!(bank.recent_crisis.iter().all(|e| e.inserted_clock >= 20));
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
            bank.push_crisis(state_at_round(&data, i + 1, 12));
        }
        bank.push_milestone(
            state_at_round(&data, 500, 30),
            SnapshotSource::MilestoneSurvival,
        );
        for st in generate_explore_random(&data, 8, 999) {
            bank.push_explore(st);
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
        let mut saw_v9_prefix = false;
        let mut saw_v9_snap = false;
        let mut saw_v9_twin = false;
        for step in 0..600u64 {
            let next_seed = 20_000 + step;
            match bank.sample_reset(&data, SnapshotMode::V9, &mut rng, next_seed, Some(22)) {
                ResetPlan::Fresh => saw_v9_fresh = true,
                ResetPlan::Prefix(t) => {
                    assert_eq!(t, 22);
                    saw_v9_prefix = true;
                }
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
        assert!(saw_v9_fresh && saw_v9_prefix && saw_v9_snap && saw_v9_twin);

        for step in 0..200u64 {
            let next_seed = 30_000 + step;
            if let ResetPlan::Prefix(_) =
                bank.sample_reset(&data, SnapshotMode::V9, &mut rng, next_seed, None)
            {
                panic!("V9 mode must not emit Prefix when cliff_target is None");
            }
        }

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
        bank.push_crisis(s_crisis.clone());
        bank.push_milestone(s_rewind.clone(), SnapshotSource::MilestoneRewind);
        bank.push_milestone(s_surv.clone(), SnapshotSource::MilestoneSurvival);
        bank.push_explore(s_exp.clone());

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
            "{{\"source\":\"RecentCrisis\",\"round\":{},\"age\":1,\"state\":{}}}\n",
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

    #[test]
    fn crisis_relative_age_survives_large_clock_reload_and_sparse_inserts() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("age_reload");
        let bank_path = dir.join("bank.jsonl");

        let mut bank = SnapshotBank::new();
        let old_crisis = state_at_round(&data, 101, 15);
        let new_crisis = state_at_round(&data, 202, 22);
        let milestone = state_at_round(&data, 303, 40);

        bank.clock = 980;
        bank.push_milestone(milestone.clone(), SnapshotSource::MilestoneSurvival);
        bank.clock = 981; // age at save (clock=1000) will be 19
        bank.push_crisis(old_crisis.clone());
        bank.clock = 995; // age at save (clock=1000) will be 5
        bank.push_crisis(new_crisis.clone());
        bank.clock = 1000;
        bank.save_jsonl(&bank_path).unwrap();

        let mut reloaded = SnapshotBank::load_jsonl(&bank_path, &data).unwrap();
        assert_eq!(reloaded.recent_crisis_len(), 2);
        assert_eq!(reloaded.milestone_len(), 1);

        // Insert a sparse fresh crisis after reload; it must not reset clock or rejuvenate old entries.
        let fresh_crisis = state_at_round(&data, 404, 28);
        reloaded.push_crisis(fresh_crisis.clone());
        assert_eq!(reloaded.recent_crisis_len(), 3);

        // Step 1: old crisis reaches age 20 (still <= RECENT_CRISIS_TTL=20).
        reloaded.advance_clock_and_expire(RECENT_CRISIS_TTL);
        assert_eq!(reloaded.recent_crisis_len(), 3);

        // Step 2: old crisis reaches age 21 (> 20) and expires; newer reloaded & fresh crises stay.
        reloaded.advance_clock_and_expire(RECENT_CRISIS_TTL);
        assert_eq!(reloaded.recent_crisis_len(), 2);
        assert!(!reloaded.recent_crisis.iter().any(|e| e.state == old_crisis));
        assert!(reloaded.recent_crisis.iter().any(|e| e.state == new_crisis));
        assert!(
            reloaded
                .recent_crisis
                .iter()
                .any(|e| e.state == fresh_crisis)
        );
        assert_eq!(reloaded.milestone_len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_save_fails_before_rename_and_preserves_existing_file() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("oversized_save");
        let bench_path = dir.join("cliff_bench.jsonl");

        let original = vec![state_at_round(&data, 11, 12), state_at_round(&data, 22, 24)];
        save_cliff_bench_jsonl(&original, &bench_path).unwrap();

        let big_state = state_at_round(&data, 33, 36);
        let line_len = serde_json::to_vec(&big_state).unwrap().len() + 1;
        let needed = (MAX_BANK_JSONL_BYTES as usize / line_len) + 4;
        let oversized = vec![big_state; needed];

        assert!(save_cliff_bench_jsonl(&oversized, &bench_path).is_err());

        // Destination must remain readable with original contents, and no temp files may linger.
        let reloaded = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert_eq!(reloaded, original);
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_publish_complete_valid_files() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("concurrent_saves");
        let bench_path = dir.join("shared_cliff_bench.jsonl");

        let payloads: Vec<Vec<ChallengeState>> = [1usize, 5, 17, 43]
            .into_iter()
            .enumerate()
            .map(|(t, n)| {
                (0..n)
                    .map(|i| state_at_round(&data, (t * 100 + i + 1) as u64, 10 + (i % 40)))
                    .collect()
            })
            .collect();
        let valid_lens: std::collections::BTreeSet<usize> = payloads.iter().map(Vec::len).collect();

        // Seed an initial valid file before concurrent hammering.
        save_cliff_bench_jsonl(&payloads[0], &bench_path).unwrap();

        let counts = [13usize, 13, 12, 12];
        assert_eq!(counts.iter().sum::<usize>(), 50);

        std::thread::scope(|s| {
            for (tid, (&saves, payload)) in counts.iter().zip(payloads.iter()).enumerate() {
                let p = &bench_path;
                let d = &data;
                let lens = &valid_lens;
                s.spawn(move || {
                    for iter in 0..saves {
                        save_cliff_bench_jsonl(payload, p).unwrap();
                        if iter % 3 == tid % 3 {
                            let loaded = load_cliff_bench_jsonl(p, d).unwrap();
                            assert!(
                                lens.contains(&loaded.len()),
                                "unexpected concurrent length {}",
                                loaded.len()
                            );
                        }
                    }
                });
            }
        });

        let final_loaded = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert!(valid_lens.contains(&final_loaded.len()));
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ring_serialization_preserves_fifo_eviction_order_across_roundtrip() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("ring_fifo");
        let bank_path = dir.join("bank.jsonl");

        let mut mem_bank = SnapshotBank::new();

        // Fill all three pool types past wraparound so every cursor != 0.
        for i in 0..(RECENT_CRISIS_CAP + 7) {
            mem_bank.push_crisis(state_at_round(&data, 10_000 + i as u64, 15));
        }
        for i in 0..(MILESTONE_SUB_BUCKET_CAP + 5) {
            mem_bank.push_milestone(
                state_at_round(&data, 20_000 + i as u64, 12),
                SnapshotSource::MilestoneRewind,
            );
            mem_bank.push_milestone(
                state_at_round(&data, 40_000 + i as u64, 12),
                SnapshotSource::MilestoneSurvival,
            );
        }
        for i in 0..(EXPLORE_RANDOM_CAP + 9) {
            mem_bank.push_explore(state_at_round(&data, 30_000 + i as u64, 30));
        }

        mem_bank.save_jsonl(&bank_path).unwrap();
        let mut disk_bank = SnapshotBank::load_jsonl(&bank_path, &data).unwrap();

        // Next insert into each pool must evict the exact same oldest entry in both banks.
        let extra_crisis = state_at_round(&data, 99_001, 16);
        let extra_rewind = state_at_round(&data, 99_002, 13);
        let extra_survival = state_at_round(&data, 99_004, 14);
        let extra_explore = state_at_round(&data, 99_003, 31);

        mem_bank.push_crisis(extra_crisis.clone());
        disk_bank.push_crisis(extra_crisis);
        mem_bank.push_milestone(extra_rewind.clone(), SnapshotSource::MilestoneRewind);
        disk_bank.push_milestone(extra_rewind, SnapshotSource::MilestoneRewind);
        mem_bank.push_milestone(extra_survival.clone(), SnapshotSource::MilestoneSurvival);
        disk_bank.push_milestone(extra_survival, SnapshotSource::MilestoneSurvival);
        mem_bank.push_explore(extra_explore.clone());
        disk_bank.push_explore(extra_explore);

        let mem_crisis: Vec<_> =
            iter_ring_oldest_first(&mem_bank.recent_crisis, mem_bank.recent_crisis_cursor)
                .map(|e| &e.state)
                .collect();
        let disk_crisis: Vec<_> =
            iter_ring_oldest_first(&disk_bank.recent_crisis, disk_bank.recent_crisis_cursor)
                .map(|e| &e.state)
                .collect();
        assert_eq!(mem_crisis, disk_crisis);

        let b = milestone_bucket(12);
        let mem_rw: Vec<_> = iter_ring_oldest_first(
            &mem_bank.milestone_rewind[b],
            mem_bank.milestone_rewind_cursors[b],
        )
        .map(|e| &e.state)
        .collect();
        let disk_rw: Vec<_> = iter_ring_oldest_first(
            &disk_bank.milestone_rewind[b],
            disk_bank.milestone_rewind_cursors[b],
        )
        .map(|e| &e.state)
        .collect();
        assert_eq!(mem_rw, disk_rw);

        let mem_sv: Vec<_> = iter_ring_oldest_first(
            &mem_bank.milestone_survival[b],
            mem_bank.milestone_survival_cursors[b],
        )
        .map(|e| &e.state)
        .collect();
        let disk_sv: Vec<_> = iter_ring_oldest_first(
            &disk_bank.milestone_survival[b],
            disk_bank.milestone_survival_cursors[b],
        )
        .map(|e| &e.state)
        .collect();
        assert_eq!(mem_sv, disk_sv);

        let mem_exp: Vec<_> =
            iter_ring_oldest_first(&mem_bank.explore_random, mem_bank.explore_cursor)
                .map(|e| &e.state)
                .collect();
        let disk_exp: Vec<_> =
            iter_ring_oldest_first(&disk_bank.explore_random, disk_bank.explore_cursor)
                .map(|e| &e.state)
                .collect();
        assert_eq!(mem_exp, disk_exp);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_jsonl_rejects_extreme_age_and_preserves_headroom_at_max() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("extreme_age");
        let bank_path = dir.join("bank.jsonl");

        let mut bank = SnapshotBank::new();
        bank.push_milestone(
            state_at_round(&data, 12, 15),
            SnapshotSource::MilestoneSurvival,
        );
        bank.save_jsonl(&bank_path).unwrap();

        let original_line = std::fs::read_to_string(&bank_path).unwrap();
        assert!(original_line.contains("\"age\":0"));

        let usize_max_path = dir.join("usize_max.jsonl");
        std::fs::write(
            &usize_max_path,
            original_line.replacen("\"age\":0", &format!("\"age\":{}", usize::MAX), 1),
        )
        .unwrap();
        let err_usize_max = SnapshotBank::load_jsonl(&usize_max_path, &data).unwrap_err();
        assert!(err_usize_max.to_string().contains("age"));

        let over_max_path = dir.join("over_max.jsonl");
        std::fs::write(
            &over_max_path,
            original_line.replacen(
                "\"age\":0",
                &format!("\"age\":{}", MAX_LOADED_SNAPSHOT_AGE + 1),
                1,
            ),
        )
        .unwrap();
        let err_over_max = SnapshotBank::load_jsonl(&over_max_path, &data).unwrap_err();
        assert!(err_over_max.to_string().contains("age"));

        let max_path = dir.join("at_max.jsonl");
        std::fs::write(
            &max_path,
            original_line.replacen(
                "\"age\":0",
                &format!("\"age\":{MAX_LOADED_SNAPSHOT_AGE}"),
                1,
            ),
        )
        .unwrap();
        let mut reloaded = SnapshotBank::load_jsonl(&max_path, &data).unwrap();

        reloaded.push_crisis(state_at_round(&data, 99, 20));
        assert_eq!(reloaded.recent_crisis_len(), 1);
        for _ in 0..20 {
            reloaded.advance_clock_and_expire(RECENT_CRISIS_TTL);
        }
        assert_eq!(reloaded.recent_crisis_len(), 1);
        reloaded.advance_clock_and_expire(RECENT_CRISIS_TTL);
        assert_eq!(reloaded.recent_crisis_len(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn milestone_rewind_and_survival_are_physically_separated() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("ms_sep");
        let bank_path = dir.join("bank.jsonl");

        let mut bank = SnapshotBank::new();
        for i in 0..300u64 {
            bank.push_milestone(
                state_at_round(&data, 1000 + i, 15),
                SnapshotSource::MilestoneRewind,
            );
        }
        assert_eq!(bank.milestone_rewind_len(), MILESTONE_SUB_BUCKET_CAP);

        for i in 0..5000u64 {
            let r = 10 + (i as usize % 81);
            bank.push_milestone(
                state_at_round(&data, 50_000 + i, r),
                SnapshotSource::MilestoneSurvival,
            );
        }

        assert_eq!(bank.milestone_rewind_len(), MILESTONE_SUB_BUCKET_CAP);
        for bucket in &bank.milestone_rewind {
            for entry in bucket {
                assert_eq!(entry.source, SnapshotSource::MilestoneRewind);
            }
        }
        for bucket in &bank.milestone_survival {
            for entry in bucket {
                assert_eq!(entry.source, SnapshotSource::MilestoneSurvival);
            }
        }

        bank.save_jsonl(&bank_path).unwrap();
        let loaded = SnapshotBank::load_jsonl(&bank_path, &data).unwrap();
        assert_eq!(loaded.milestone_rewind_len(), bank.milestone_rewind_len());
        assert_eq!(
            loaded.milestone_survival_len(),
            bank.milestone_survival_len()
        );
        assert_eq!(loaded.milestone_len(), bank.milestone_len());
        for b in 0..NUM_MILESTONE_BUCKETS {
            let orig_rw: Vec<_> =
                iter_ring_oldest_first(&bank.milestone_rewind[b], bank.milestone_rewind_cursors[b])
                    .map(|e| (&e.state, e.source))
                    .collect();
            let load_rw: Vec<_> = iter_ring_oldest_first(
                &loaded.milestone_rewind[b],
                loaded.milestone_rewind_cursors[b],
            )
            .map(|e| (&e.state, e.source))
            .collect();
            assert_eq!(orig_rw, load_rw);

            let orig_sv: Vec<_> = iter_ring_oldest_first(
                &bank.milestone_survival[b],
                bank.milestone_survival_cursors[b],
            )
            .map(|e| (&e.state, e.source))
            .collect();
            let load_sv: Vec<_> = iter_ring_oldest_first(
                &loaded.milestone_survival[b],
                loaded.milestone_survival_cursors[b],
            )
            .map(|e| (&e.state, e.source))
            .collect();
            assert_eq!(orig_sv, load_sv);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
