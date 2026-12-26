use anyhow::Result;
use pukey_cuda::{AutocastBf16Guard, CudaGraph, GraphPool, PinnedF32Buf};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{
    Action, ChallengeState, CrnClock, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA, Rng,
};
use rayon::prelude::*;
use std::collections::{BinaryHeap, VecDeque};
use std::f64::consts::SQRT_2;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::eval::{
    AgentMode, eval_cliff_snapshots, eval_cliff_snapshots_gpu, eval_greedy_policy,
    eval_greedy_policy_gpu, format_cliff_summary, is_better_eval, write_metrics_json,
};
use crate::gpu_eval::{CRITIC_OUT_STRIDE, CaptureMode, EvalBackend, GpuEvalServer, MAX_GPU_BATCH};
use crate::model::{
    PolicyValueNet, bce_with_logits_mean, bce_with_logits_unreduced, cond_nd_bce_mean,
    cond_nd_bce_unreduced, cpu_net_from_model, hl_gauss_targets, make_value_bin_edges,
    select_greedy_action,
};
use crate::optim::{EmaSwapGuard, FlatAdamW};
use crate::perturb::{perturb_bank_states_batched, perturb_bank_states_gpu};
use crate::snapshot_bank::{
    MIN_MILESTONE_REWIND_ROUND, RECENT_CRISIS_TTL, SnapshotBank, SnapshotSource,
    generate_explore_random,
};
use pukey_engine::search::{
    LeafCache, board_bust_risk, select_action_for_distill_cached,
    select_action_for_distill_precomputed, symmetric_class_prob, symmetric_equiv_actions,
};

const MAX_DAGGER_POOL: usize = 120_000;
const MAX_HARVESTED_PER_ITER: usize = 12_000;
const ROUND_CRISIS_TAIL: usize = 128;
const DAGGER_POOL_DECAY: f32 = 0.70;
const DISTILL_VAL_SEED: u64 = 9_200_000;
const CRITIC_REFIT_EPOCHS: usize = 1;
const CRITIC_REFIT_BATCH: usize = 2048;
const CRITIC_REFIT_BATCH_CUDA: usize = 4096;
const DAGGER_TASK_CHUNK: usize = 64;
const MC_UPLOAD_CHUNK: usize = 65_536;
/// Heuristic anchor pre-search confidence gate: on safe, non-strategic, post-cliff, LP>=1 states
/// not selected for the 20% random anchor sample, skip full search when symmetry-class policy
/// mass is >= 0.99.
const ANCHOR_CONF_GATE: f32 = 0.99;
const EARLY_ROUND_MAX: usize = 26;
const MAX_REFIT_BASE_CAP: usize = 12_000;
const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
const CLIFF_ROUND_BUDGET: usize = 320;
const MAX_CLIFF_ANCHOR_EPISODES: usize = 32;
const ACTOR_MAX_ROUND_REPEAT: usize = 12;
const ACTOR_WEIGHT_DECAY: f64 = 1.0e-4;
const CRITIC_WEIGHT_DECAY: f64 = 1.0e-2;
const NUM_CRN_DEPTH_BUCKETS: usize = 8;
const CRN_CANDS_PER_EP_BUCKET: usize = 4;
const CRN_ROOT_BATCH: usize = 32;
const CRN_INTERLEAVE_STRIDE: usize = 16;

#[inline]
const fn critic_round_weight(round: usize) -> f64 {
    match round {
        0..=10 => 3.0,
        11..=26 => 2.0,
        _ => 1.0,
    }
}

#[inline]
const fn actor_round_weight(round: usize) -> f64 {
    match round {
        0..=10 => 3.0,
        11..=26 => 2.0,
        _ => 1.0,
    }
}

fn compute_critic_refit_round_targets(
    active_rounds: &[(usize, Vec<usize>)],
    fail_round_counts: &[usize; 100],
    bust_round_counts: &[usize; 100],
) -> Vec<usize> {
    if active_rounds.is_empty() {
        return Vec::new();
    }
    let mut late_sizes: Vec<usize> = active_rounds
        .iter()
        .filter(|(r, _)| *r > EARLY_ROUND_MAX)
        .map(|(_, v)| v.len())
        .collect();
    let base_cap = if !late_sizes.is_empty() {
        late_sizes.sort_unstable();
        late_sizes[late_sizes.len() / 4].clamp(1, MAX_REFIT_BASE_CAP)
    } else {
        let mut all_sizes: Vec<usize> = active_rounds.iter().map(|(_, v)| v.len()).collect();
        all_sizes.sort_unstable();
        all_sizes[all_sizes.len() / 4].clamp(1, MAX_REFIT_BASE_CAP)
    };
    let total_fails: usize = active_rounds
        .iter()
        .map(|&(r, _)| fail_round_counts[r])
        .sum();
    let total_busts: usize = active_rounds
        .iter()
        .map(|&(r, _)| bust_round_counts[r])
        .sum();
    active_rounds
        .iter()
        .map(|(r, bucket)| {
            let base_target = ((base_cap as f64) * critic_round_weight(*r)).round() as usize;
            let fail_boost = if total_fails > 0 {
                (base_cap as f64) * ((fail_round_counts[*r] as f64) / (total_fails as f64)) * 3.0
            } else {
                0.0
            };
            let bust_boost = if total_busts > 0 {
                (base_cap as f64) * ((bust_round_counts[*r] as f64) / (total_busts as f64)) * 1.0
            } else {
                0.0
            };
            let boost = (fail_boost + bust_boost).round() as usize;
            base_target.saturating_add(boost).max(1).min(bucket.len())
        })
        .collect()
}

fn build_critic_refit_epoch_indices(
    active_rounds: &mut [(usize, Vec<usize>)],
    round_targets: &[usize],
    rng: &mut Rng,
) -> Vec<usize> {
    let mut ep_idx = Vec::with_capacity(round_targets.iter().sum());
    for ((_, bucket), &target) in active_rounds.iter_mut().zip(round_targets) {
        rng.shuffle(bucket);
        ep_idx.extend_from_slice(&bucket[..target]);
    }
    rng.shuffle(&mut ep_idx);
    ep_idx
}

pub struct DistillConfig {
    pub iters: usize,
    pub policy_episodes: usize,
    pub anchor_episodes: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub device: Device,
    pub lr: f64,
    pub eval_episodes: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub crn_roots: usize,
    pub crn_seeds: usize,
    pub snapshot_bank_path: Option<PathBuf>,
    pub cliff_states: Vec<ChallengeState>,
}

pub(crate) fn validate_crn_config(crn_roots: usize, crn_seeds: usize) -> Result<()> {
    if crn_roots == 0 {
        return Ok(());
    }
    if crn_seeds == 0 {
        anyhow::bail!("--crn-seeds must be >= 1 when --crn-roots > 0");
    }
    let per_root_twins = 2usize.checked_mul(crn_seeds).ok_or_else(|| {
        anyhow::anyhow!("CRN twin stride overflows usize for crn_seeds={crn_seeds}")
    })?;
    let total_twins = crn_roots.checked_mul(per_root_twins).ok_or_else(|| {
        anyhow::anyhow!(
            "CRN twin count overflows usize for crn_roots={crn_roots}, crn_seeds={crn_seeds}"
        )
    })?;
    let obs_floats = total_twins.checked_mul(OBS_DIM).ok_or_else(|| {
        anyhow::anyhow!(
            "CRN observation buffer size overflows usize for crn_roots={crn_roots}, crn_seeds={crn_seeds}"
        )
    })?;
    let mask_bools = total_twins.checked_mul(NUM_ACTIONS).ok_or_else(|| {
        anyhow::anyhow!(
            "CRN action mask buffer size overflows usize for crn_roots={crn_roots}, crn_seeds={crn_seeds}"
        )
    })?;
    if std::alloc::Layout::array::<f32>(obs_floats).is_err() {
        anyhow::bail!(
            "CRN observation buffer exceeds allocatable layout for crn_roots={crn_roots}, crn_seeds={crn_seeds}"
        );
    }
    if std::alloc::Layout::array::<bool>(mask_bools).is_err() {
        anyhow::bail!(
            "CRN action mask buffer exceeds allocatable layout for crn_roots={crn_roots}, crn_seeds={crn_seeds}"
        );
    }
    if std::alloc::Layout::array::<CrnTwinEpState>(total_twins).is_err() {
        anyhow::bail!(
            "CRN twin episode state buffer exceeds allocatable layout for crn_roots={crn_roots}, crn_seeds={crn_seeds}"
        );
    }
    i64::try_from(crn_roots)
        .map_err(|_| anyhow::anyhow!("crn_roots={crn_roots} exceeds i64 tensor dimension limit"))?;
    i64::try_from(crn_seeds)
        .map_err(|_| anyhow::anyhow!("crn_seeds={crn_seeds} exceeds i64 tensor dimension limit"))?;
    i64::try_from(total_twins).map_err(|_| {
        anyhow::anyhow!("CRN total_twins={total_twins} exceeds i64 tensor dimension limit")
    })?;
    i64::try_from(obs_floats).map_err(|_| {
        anyhow::anyhow!("CRN obs_floats={obs_floats} exceeds i64 tensor dimension limit")
    })?;
    Ok(())
}

#[derive(Default, Clone)]
struct PhaseStats {
    tot: [usize; 6],
    dis: [usize; 6],
    lp0_tot: usize,
    lp0_dis: usize,
    lp_pos_tot: usize,
    lp_pos_dis: usize,
}

impl PhaseStats {
    fn phase_index(phase: Phase) -> Option<usize> {
        match phase {
            Phase::BoardReroll => Some(0),
            Phase::TrickPhase => Some(1),
            Phase::SelectGlass => Some(2),
            Phase::DiscardExcess => Some(3),
            Phase::FamRuleSuggest => Some(4),
            Phase::SoulShop => Some(5),
            Phase::Terminal { .. } => None,
        }
    }

    fn record(&mut self, phase: Phase, lp: i32, disagreed: bool) {
        if let Some(i) = Self::phase_index(phase) {
            self.tot[i] += 1;
            if disagreed {
                self.dis[i] += 1;
            }
        }
        if lp == 0 {
            self.lp0_tot += 1;
            if disagreed {
                self.lp0_dis += 1;
            }
        } else {
            self.lp_pos_tot += 1;
            if disagreed {
                self.lp_pos_dis += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        for i in 0..6 {
            self.tot[i] += other.tot[i];
            self.dis[i] += other.dis[i];
        }
        self.lp0_tot += other.lp0_tot;
        self.lp0_dis += other.lp0_dis;
        self.lp_pos_tot += other.lp_pos_tot;
        self.lp_pos_dis += other.lp_pos_dis;
    }

    fn fmt_line(&self, label: &str) -> String {
        let names = ["BR", "Tr", "SG", "DE", "FR", "SS"];
        let mut parts = Vec::with_capacity(8);
        for (i, nm) in names.iter().enumerate() {
            let t = self.tot[i];
            let pct = if t > 0 {
                (self.dis[i] as f64) * 100.0 / (t as f64)
            } else {
                0.0
            };
            parts.push(format!("{nm}={pct:4.1}%({})", t));
        }
        let lp0_pct = if self.lp0_tot > 0 {
            (self.lp0_dis as f64) * 100.0 / (self.lp0_tot as f64)
        } else {
            0.0
        };
        let lpp_pct = if self.lp_pos_tot > 0 {
            (self.lp_pos_dis as f64) * 100.0 / (self.lp_pos_tot as f64)
        } else {
            0.0
        };
        format!(
            "  {label:6} dis%: {} | lp0={lp0_pct:4.1}%({}) lp+={lpp_pct:4.1}%({})",
            parts.join(" "),
            self.lp0_tot,
            self.lp_pos_tot,
        )
    }
}

#[derive(Default)]
struct SampleBatch {
    obs: Vec<f32>,
    mask: Vec<bool>,
    pi: Vec<f32>,
    pw: Vec<f32>,
    round: Vec<u8>,
    is_shop: Vec<bool>,
}

impl SampleBatch {
    fn len(&self) -> usize {
        self.pw.len()
    }

    fn push(&mut self, obs: &[f32], mask: &[bool], pi: &[f32], pw: f32, round: u8, is_shop: bool) {
        self.obs.extend_from_slice(obs);
        self.mask.extend_from_slice(mask);
        self.pi.extend_from_slice(pi);
        self.pw.push(pw);
        self.round.push(round);
        self.is_shop.push(is_shop);
    }

    fn extend(&mut self, other: &SampleBatch) {
        self.obs.extend_from_slice(&other.obs);
        self.mask.extend_from_slice(&other.mask);
        self.pi.extend_from_slice(&other.pi);
        self.pw.extend_from_slice(&other.pw);
        self.round.extend_from_slice(&other.round);
        self.is_shop.extend_from_slice(&other.is_shop);
    }

    fn trim_oldest_to(&mut self, cap: usize) {
        let cur = self.len();
        if cur > cap {
            let drop = cur - cap;
            self.obs.drain(..drop * OBS_DIM);
            self.mask.drain(..drop * NUM_ACTIONS);
            self.pi.drain(..drop * NUM_ACTIONS);
            self.pw.drain(..drop);
            self.round.drain(..drop);
            self.is_shop.drain(..drop);
        }
    }

    fn to_device_tensors(&self, device: Device) -> (Tensor, Tensor, Tensor, Tensor) {
        let n = self.len() as i64;
        (
            Tensor::from_slice(&self.obs)
                .view([n, OBS_DIM as i64])
                .to_device(device),
            Tensor::from_slice(&self.mask)
                .view([n, NUM_ACTIONS as i64])
                .to_device(device),
            Tensor::from_slice(&self.pi)
                .view([n, NUM_ACTIONS as i64])
                .to_device(device),
            Tensor::from_slice(&self.pw).to_device(device),
        )
    }
}

#[derive(Clone, Copy)]
struct McTraceStep {
    obs_slot: Option<usize>,
    round: u8,
    eff_turn: u16,
    win_turn: u16,
    rounds_cleared: u8,
    busts_so_far: u16,
    round_cleared: bool,
    player_busted: bool,
    done: bool,
    cleared: bool,
}

/// Uniform single-perturbation Exploring Start plan: injects ONE uniformly random non-greedy
/// legal action at a random target round (half on `SoulShop`, half on any multi-choice state),
/// then follows pure greedy `pi` to terminal. Only the post-perturbation suffix (`t >= t* + 1`)
/// enters `McDataset`, giving 100% unbiased causal counterfactual value targets across R1..R99.
#[derive(Clone, Copy)]
struct ExplorePlan {
    target_round: usize,
    shop_only: bool,
    skip_choices: usize,
    perturbed: bool,
    post_steps: usize,
    rng_seed: u64,
}

struct CrnCandidate {
    hash_key: u64,
    ep_idx: usize,
    step_count: usize,
    state: ChallengeState,
    obs: [f32; OBS_DIM],
    a_greedy: usize,
    a_alt: usize,
    h_norm: f32,
}

impl CrnCandidate {
    #[inline]
    fn order_key(&self) -> (u64, usize, usize) {
        (self.hash_key, self.ep_idx, self.step_count)
    }
}

struct CandHeapEntry(CrnCandidate);

impl PartialEq for CandHeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.0.order_key() == other.0.order_key()
    }
}

impl Eq for CandHeapEntry {}

impl PartialOrd for CandHeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CandHeapEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.order_key().cmp(&other.0.order_key())
    }
}

#[inline]
fn crn_depth_bucket(step_count: usize) -> usize {
    ((step_count / 16).saturating_add(1))
        .ilog2()
        .min((NUM_CRN_DEPTH_BUCKETS - 1) as u32) as usize
}

struct BoundedCandHeap {
    cap: usize,
    buckets: [BinaryHeap<CandHeapEntry>; NUM_CRN_DEPTH_BUCKETS],
}

impl BoundedCandHeap {
    #[inline]
    fn bucket_cap(cap: usize, bucket: usize) -> usize {
        if cap == 0 {
            0
        } else {
            (cap / NUM_CRN_DEPTH_BUCKETS) + usize::from(bucket < (cap % NUM_CRN_DEPTH_BUCKETS))
        }
    }

    fn new(cap: usize) -> Self {
        Self {
            cap,
            buckets: std::array::from_fn(|b| BinaryHeap::with_capacity(Self::bucket_cap(cap, b))),
        }
    }

    fn push(&mut self, cand: CrnCandidate) {
        let b = crn_depth_bucket(cand.step_count);
        let b_cap = Self::bucket_cap(self.cap, b);
        if b_cap == 0 {
            return;
        }
        let heap = &mut self.buckets[b];
        if heap.len() < b_cap {
            heap.push(CandHeapEntry(cand));
        } else if let Some(top) = heap.peek()
            && cand.order_key() < top.0.order_key()
        {
            heap.pop();
            heap.push(CandHeapEntry(cand));
        }
    }

    fn drain_ep(&mut self, cands: &mut Vec<CrnCandidate>) {
        for c in std::mem::take(cands) {
            self.push(c);
        }
    }

    fn merge(&mut self, other: Self) {
        for heap in other.buckets {
            for entry in heap {
                self.push(entry.0);
            }
        }
    }

    fn into_sorted_vec(self) -> Vec<CrnCandidate> {
        let mut out: Vec<CrnCandidate> = self
            .buckets
            .into_iter()
            .flat_map(|heap| heap.into_iter().map(|e| e.0))
            .collect();
        out.sort_unstable_by_key(CrnCandidate::order_key);
        out
    }
}

#[inline]
fn splitmix64_cand(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn build_crn_candidate(
    st: &ChallengeState,
    obs: &[f32; OBS_DIM],
    mask: &[bool; NUM_ACTIONS],
    lp: &[f32],
    hash_key: u64,
    ep_idx: usize,
    step_count: usize,
) -> Option<CrnCandidate> {
    let legal_cnt = mask.iter().filter(|&&ok| ok).count();
    if legal_cnt <= 1 {
        return None;
    }
    let a_greedy = select_greedy_action(st, lp, mask);
    let equiv = symmetric_equiv_actions(st, mask, a_greedy);
    let alts: Vec<usize> = (0..NUM_ACTIONS)
        .filter(|&a| mask[a] && !equiv.contains(&a))
        .collect();
    if alts.is_empty() {
        return None;
    }
    let mut h = 0.0f32;
    for (a, &ok) in mask.iter().enumerate() {
        if ok {
            let p_a = lp[a].exp().clamp(0.0, 1.0);
            if p_a > 1.0e-12 {
                h -= p_a * p_a.ln();
            }
        }
    }
    let raw_h_norm = h / (legal_cnt as f32).ln();
    let h_norm = if raw_h_norm.is_finite() {
        raw_h_norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pick_bits = splitmix64_cand(hash_key ^ 0xa5a5_5a5a_1234_5678);
    let a_alt = if pick_bits & 3 != 0 {
        alts.iter()
            .copied()
            .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
            .unwrap()
    } else {
        let r_idx = (splitmix64_cand(hash_key ^ 0x55aa_aa55_8765_4321) as usize) % alts.len();
        alts[r_idx]
    };
    Some(CrnCandidate {
        hash_key,
        ep_idx,
        step_count,
        state: st.clone(),
        obs: *obs,
        a_greedy,
        a_alt,
        h_norm,
    })
}

fn maybe_record_crn_candidate(ep: &mut PolEpState, ep_idx: usize, lp: &[f32]) {
    if matches!(ep.origin, EpOrigin::ExploreFresh(_)) || ep.legal_count <= 1 {
        return;
    }
    let hash_key = splitmix64_cand(ep.base_ep_hash_seed ^ (ep.step_count as u64).wrapping_add(1));
    let cand_key = (hash_key, ep_idx, ep.step_count);
    let bucket = crn_depth_bucket(ep.step_count);
    let mut bucket_count = 0usize;
    let mut max_in_bucket: Option<(usize, (u64, usize, usize))> = None;
    for (idx, c) in ep.crn_cands.iter().enumerate() {
        if crn_depth_bucket(c.step_count) == bucket {
            bucket_count += 1;
            let key = c.order_key();
            if max_in_bucket.is_none_or(|(_, max_key)| key > max_key) {
                max_in_bucket = Some((idx, key));
            }
        }
    }
    let replace_idx = if bucket_count >= CRN_CANDS_PER_EP_BUCKET {
        let (max_idx, max_key) = max_in_bucket.expect("non-empty bucket");
        if cand_key >= max_key {
            return;
        }
        Some(max_idx)
    } else {
        None
    };
    if let Some(cand) = build_crn_candidate(
        &ep.st,
        &ep.step_obs,
        &ep.step_mask,
        lp,
        hash_key,
        ep_idx,
        ep.step_count,
    ) {
        if let Some(idx) = replace_idx {
            ep.crn_cands[idx] = cand;
        } else {
            ep.crn_cands.push(cand);
        }
    }
}

#[derive(Clone, Copy)]
enum EpOrigin {
    CleanFresh,
    ExploreFresh(ExplorePlan),
    PerturbedBank,
}

impl EpOrigin {
    #[inline]
    fn is_clean_fresh(self) -> bool {
        matches!(self, Self::CleanFresh)
    }

    #[inline]
    fn is_perturbed_explore(self) -> bool {
        matches!(self, Self::ExploreFresh(p) if p.perturbed)
    }

    #[inline]
    fn tracks_harvest(self) -> bool {
        matches!(self, Self::CleanFresh | Self::PerturbedBank)
            || matches!(self, Self::ExploreFresh(p) if p.perturbed)
    }
}

struct PolEpState {
    st: ChallengeState,
    round_start_snap: ChallengeState,
    round_history: VecDeque<ChallengeState>,
    round_actions: Vec<usize>,
    prev_win_shops: Vec<ChallengeState>,
    cur_win_shops: Vec<ChallengeState>,
    bust_rounds: Vec<usize>,
    harvested: Vec<ChallengeState>,
    bank_crisis: Vec<ChallengeState>,
    bank_rewinds: Vec<ChallengeState>,
    bank_survivals: Vec<ChallengeState>,
    mc_obs: Vec<f32>,
    mc_trace: Vec<McTraceStep>,
    crn_cands: Vec<CrnCandidate>,
    base_ep_hash_seed: u64,
    origin: EpOrigin,
    step_count: usize,
    round_step_count: usize,
    cleared: bool,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
}

impl PolEpState {
    fn new_fresh(data: &GameData, seed: u64, explore: Option<ExplorePlan>) -> Self {
        let st = ChallengeState::new(data, seed);
        let origin = match explore {
            Some(plan) => EpOrigin::ExploreFresh(plan),
            None => EpOrigin::CleanFresh,
        };
        let mut round_history = VecDeque::with_capacity(16);
        if origin.is_clean_fresh() {
            round_history.push_back(st.clone());
        }
        Self {
            round_start_snap: st.clone(),
            st,
            round_history,
            round_actions: Vec::with_capacity(64),
            prev_win_shops: Vec::new(),
            cur_win_shops: Vec::new(),
            bust_rounds: Vec::with_capacity(4),
            harvested: Vec::new(),
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
            mc_obs: Vec::new(),
            mc_trace: Vec::with_capacity(256),
            crn_cands: Vec::new(),
            base_ep_hash_seed: splitmix64_cand(seed ^ 0x243f_6a88_85a3_08d3),
            origin,
            step_count: 0,
            round_step_count: 0,
            cleared: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }

    fn new_bank(st: ChallengeState, seed: u64) -> Self {
        Self {
            round_start_snap: st.clone(),
            st,
            round_history: VecDeque::new(),
            round_actions: Vec::with_capacity(64),
            prev_win_shops: Vec::new(),
            cur_win_shops: Vec::new(),
            bust_rounds: Vec::with_capacity(4),
            harvested: Vec::new(),
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
            mc_obs: Vec::new(),
            mc_trace: Vec::with_capacity(256),
            crn_cands: Vec::new(),
            base_ep_hash_seed: splitmix64_cand(seed ^ 0x243f_6a88_85a3_08d3),
            origin: EpOrigin::PerturbedBank,
            step_count: 0,
            round_step_count: 0,
            cleared: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }
}

fn make_explore_plan(idx: usize, n_clean: usize, base_seed: u64) -> Option<ExplorePlan> {
    if idx < n_clean {
        return None;
    }
    let e_idx = idx - n_clean;
    let mut r = Rng::new(
        base_seed
            ^ ((idx as u64)
                .wrapping_add(1)
                .wrapping_mul(0xd6e8_feb8_6659_fd93)),
    );
    let shop_only = e_idx.is_multiple_of(2);
    let target_round = 1 + r.gen_range(if shop_only { 98 } else { 99 });
    let skip_choices = if shop_only { 0 } else { r.gen_range(12) };
    Some(ExplorePlan {
        target_round,
        shop_only,
        skip_choices,
        perturbed: false,
        post_steps: 0,
        rng_seed: r.next_u64(),
    })
}

#[inline]
fn choose_pol_action(ep: &mut PolEpState, lp: &[f32]) -> (usize, bool) {
    let greedy = select_greedy_action(&ep.st, lp, &ep.step_mask);
    if let EpOrigin::ExploreFresh(plan) = &mut ep.origin
        && !plan.perturbed
        && ep.legal_count > 1
        && ep.st.round >= plan.target_round
        && (!plan.shop_only || ep.st.phase == Phase::SoulShop)
    {
        if plan.skip_choices > 0 {
            plan.skip_choices -= 1;
            return (greedy, false);
        }
        let mut alt = [0usize; NUM_ACTIONS];
        let mut n_alt = 0usize;
        for (a, &ok) in ep.step_mask.iter().enumerate() {
            if ok && a != greedy {
                alt[n_alt] = a;
                n_alt += 1;
            }
        }
        if n_alt > 0 {
            let mut r = Rng::new(plan.rng_seed);
            let chosen = alt[r.gen_range(n_alt)];
            plan.perturbed = true;
            plan.post_steps = 0;
            return (chosen, true);
        }
    }
    (greedy, false)
}

fn replay_round_tail_on_bust(
    data: &GameData,
    round_start: &ChallengeState,
    round_actions: &[usize],
    cool_act: usize,
    out_harvested: &mut Vec<ChallengeState>,
) {
    let mut rep = round_start.clone();
    let mut mask = [false; NUM_ACTIONS];
    let mut candidates: Vec<ChallengeState> = Vec::with_capacity(round_actions.len());
    for &act in round_actions {
        rep.legal_action_mask(data, &mut mask);
        let legal_count = mask.iter().filter(|&&ok| ok).count();
        if legal_count > 1 {
            let fatal_cool = rep.phase == Phase::TrickPhase
                && rep.cool_off_would_self_destruct(data)
                && mask[cool_act];
            if !fatal_cool {
                candidates.push(rep.clone());
            }
        }
        rep.step(data, act);
    }
    let start = candidates.len().saturating_sub(ROUND_CRISIS_TAIL);
    out_harvested.extend(candidates.drain(start..));
}

struct McDataset {
    obs_chunks: Vec<Vec<f32>>,
    obs_loc: Vec<(u32, u32)>,
    ret: Vec<f32>,
    round_win: Vec<f32>,
    run_clear: Vec<f32>,
    run_nd: Vec<f32>,
    round: Vec<u8>,
    bust_round_counts: [usize; 100],
    fail_rounds: Vec<usize>,
}

impl Default for McDataset {
    fn default() -> Self {
        Self {
            obs_chunks: Vec::new(),
            obs_loc: Vec::new(),
            ret: Vec::new(),
            round_win: Vec::new(),
            run_clear: Vec::new(),
            run_nd: Vec::new(),
            round: Vec::new(),
            bust_round_counts: [0; 100],
            fail_rounds: Vec::new(),
        }
    }
}

impl McDataset {
    fn len(&self) -> usize {
        self.ret.len()
    }

    /// Empirical 75th-percentile Game-Over failure round (`None` if zero failures occurred),
    /// keeping cliff anchors laser-focused on actual death rounds rather than late non-fatal busts.
    fn p75_fail_round(&self) -> Option<usize> {
        if self.fail_rounds.is_empty() {
            return None;
        }
        let mut sorted = self.fail_rounds.clone();
        sorted.sort_unstable();
        let idx = ((sorted.len() * 3) / 4).min(sorted.len() - 1);
        Some(sorted[idx])
    }
}

fn collect_rewind_snapshots(
    history: &VecDeque<ChallengeState>,
    cur_round: usize,
    out: &mut Vec<ChallengeState>,
) {
    let mut near: Option<&ChallengeState> = None;
    let mut far: Option<&ChallengeState> = None;
    for snap in history {
        let delta = cur_round.saturating_sub(snap.round);
        if !snap.is_terminal()
            && snap.round >= MIN_MILESTONE_REWIND_ROUND
            && (3..=15).contains(&delta)
        {
            if far.is_none() {
                far = Some(snap);
            }
            near = Some(snap);
        }
    }
    if let Some(s) = near {
        out.push(s.clone());
    }
    if let Some(s) = far
        && near.is_none_or(|n| n.round != s.round)
    {
        out.push(s.clone());
    }
}

#[inline]
fn should_capture_mc(ep: &PolEpState, mc_stride: usize, is_perturb_step: bool) -> bool {
    if is_perturb_step {
        return false;
    }
    let late_stride = if mc_stride <= 1 { 1 } else { mc_stride * 2 };
    let common = ep.st.round <= EARLY_ROUND_MAX
        || ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
        || ep.st.lp == 0
        || ep.st.phase == Phase::SoulShop
        || ep.step_count.is_multiple_of(late_stride);
    match ep.origin {
        EpOrigin::CleanFresh | EpOrigin::PerturbedBank => common,
        EpOrigin::ExploreFresh(plan) => {
            plan.perturbed && (plan.post_steps < ROUND_HEAD_STRIDE1_STEPS || common)
        }
    }
}

#[inline]
fn step_pol_ep(
    data: &GameData,
    ep: &mut PolEpState,
    act: usize,
    is_perturb_step: bool,
    cool_act: usize,
    mc_stride: usize,
) {
    let cur_round = ep.st.round;
    let eff_turn = ep.st.effective_turn_in_round();
    let win_turn = eff_turn;
    let rounds_cleared = ep.st.rounds_cleared() as u8;
    let busts_so_far = ep.st.total_busts;
    let is_clean_fresh = ep.origin.is_clean_fresh();
    let track_harvest = ep.origin.tracks_harvest() && !is_perturb_step;

    let capture_mc = should_capture_mc(ep, mc_stride, is_perturb_step);
    let obs_slot = if capture_mc {
        let s = ep.mc_obs.len() / OBS_DIM;
        ep.mc_obs.extend_from_slice(&ep.step_obs);
        Some(s)
    } else {
        None
    };

    if track_harvest {
        if ep.legal_count > 1
            && ep.st.phase == Phase::TrickPhase
            && ep.st.cool_off_would_self_destruct(data)
            && ep.step_mask[cool_act]
        {
            ep.harvested.push(ep.st.clone());
        }
        if ep.legal_count > 1 && ep.st.phase == Phase::SoulShop && !ep.st.shop_is_lose {
            ep.cur_win_shops.push(ep.st.clone());
        }
        ep.round_actions.push(act);
    }

    let res = ep.st.step(data, act);
    ep.cleared = res.cleared;
    ep.step_count += 1;
    ep.round_step_count += 1;
    if let EpOrigin::ExploreFresh(plan) = &mut ep.origin
        && plan.perturbed
        && !is_perturb_step
    {
        plan.post_steps += 1;
    }

    // Re-anchor bust replay at the post-perturbation state so post-perturb busts replay cleanly.
    if is_perturb_step {
        ep.round_start_snap = ep.st.clone();
        ep.round_actions.clear();
        ep.cur_win_shops.clear();
        ep.prev_win_shops.clear();
    }

    if track_harvest {
        ep.mc_trace.push(McTraceStep {
            obs_slot,
            round: cur_round.min(99) as u8,
            eff_turn,
            win_turn,
            rounds_cleared,
            busts_so_far,
            round_cleared: res.round_cleared,
            player_busted: res.player_busted,
            done: res.done,
            cleared: res.cleared,
        });
    }

    if res.player_busted {
        if is_clean_fresh {
            ep.bust_rounds.push(cur_round.min(99));
            if !ep.round_start_snap.is_terminal() {
                ep.bank_crisis.push(ep.round_start_snap.clone());
            }
            if let Some(shop_st) = ep.prev_win_shops.last()
                && !shop_st.is_terminal()
            {
                ep.bank_crisis.push(shop_st.clone());
            }
            collect_rewind_snapshots(&ep.round_history, cur_round, &mut ep.bank_rewinds);
        }
        if track_harvest {
            ep.harvested.append(&mut ep.prev_win_shops);
            replay_round_tail_on_bust(
                data,
                &ep.round_start_snap,
                &ep.round_actions,
                cool_act,
                &mut ep.harvested,
            );
            ep.round_start_snap = ep.st.clone();
            ep.round_actions.clear();
        }
        ep.round_step_count = 0;
    } else if res.round_advanced {
        if track_harvest {
            std::mem::swap(&mut ep.prev_win_shops, &mut ep.cur_win_shops);
            ep.cur_win_shops.clear();
            ep.round_start_snap = ep.st.clone();
            ep.round_actions.clear();
        }
        if is_clean_fresh && !ep.st.is_terminal() {
            if ep.round_history.len() >= 16 {
                ep.round_history.pop_front();
            }
            ep.round_history.push_back(ep.st.clone());
            if ep.st.round >= 5 && (ep.st.round.is_multiple_of(10) || ep.st.lp == 0) {
                ep.bank_survivals.push(ep.st.clone());
            }
        }
        ep.round_step_count = 0;
    }
}

#[inline]
fn ep_stopped(st: &ChallengeState) -> bool {
    crate::eval::is_rollout_stopped(st)
}

/// Fast-forwards forced (`legal_count <= 1`) steps on a policy episode until either a real choice
/// (`legal_count > 1`) is reached (with `ep.step_obs` and `ep.step_mask` populated) or terminal.
#[inline]
fn fast_forward_pol_ep(data: &GameData, ep: &mut PolEpState, cool_act: usize, mc_stride: usize) {
    while !ep_stopped(&ep.st) {
        ep.st.legal_action_mask(data, &mut ep.step_mask);
        let mut cnt = 0usize;
        let mut first = 0usize;
        for (i, &ok) in ep.step_mask.iter().enumerate() {
            if ok {
                if cnt == 0 {
                    first = i;
                }
                cnt += 1;
                if cnt > 1 {
                    break;
                }
            }
        }
        ep.legal_count = cnt;
        if cnt > 1 {
            ep.st.write_obs(data, &mut ep.step_obs);
            return;
        }
        if should_capture_mc(ep, mc_stride, false) {
            ep.st.write_obs(data, &mut ep.step_obs);
        }
        step_pol_ep(data, ep, first, false, cool_act, mc_stride);
    }
}

struct CollectedPolData {
    harvested: Vec<ChallengeState>,
    mc: McDataset,
    pol_col_clr: f64,
    pol_col_nd: f64,
    pol_col_done: usize,
    pol_col_stalled: usize,
    explore_eps: usize,
    bank_crisis: Vec<ChallengeState>,
    bank_rewinds: Vec<ChallengeState>,
    bank_survivals: Vec<ChallengeState>,
    crn_cands: Vec<CrnCandidate>,
}

fn finalize_pol_episodes(
    mut indexed_eps: Vec<(usize, PolEpState)>,
    crn_cands: Vec<CrnCandidate>,
) -> CollectedPolData {
    indexed_eps.sort_unstable_by_key(|(idx, _)| *idx);
    let eps: Vec<PolEpState> = indexed_eps.into_iter().map(|(_, ep)| ep).collect();

    let pol_col_done = eps
        .iter()
        .filter(|ep| ep.origin.is_clean_fresh() && ep.st.is_terminal())
        .count();
    let pol_col_stalled = eps
        .iter()
        .filter(|ep| ep.origin.is_clean_fresh() && !ep.st.is_terminal())
        .count();
    let explore_eps = eps
        .iter()
        .filter(|ep| ep.origin.is_perturbed_explore())
        .count();
    let cleared_cnt = eps
        .iter()
        .filter(|ep| ep.origin.is_clean_fresh() && ep.st.is_terminal() && ep.cleared)
        .count();
    let zero_deaths = eps
        .iter()
        .filter(|ep| {
            ep.origin.is_clean_fresh()
                && ep.st.is_terminal()
                && ep.cleared
                && ep.st.total_busts == 0
        })
        .count();
    let pol_col_clr = if pol_col_done == 0 {
        0.0
    } else {
        (cleared_cnt as f64) * 100.0 / (pol_col_done as f64)
    };
    let pol_col_nd = if pol_col_done == 0 {
        0.0
    } else {
        (zero_deaths as f64) * 100.0 / (pol_col_done as f64)
    };

    // Compute per-episode MC labels in parallel while keeping each episode's `mc_obs` chunk
    // in place (zero 4 GB host zero-fill / double-memcpy).
    struct EpMcPart {
        obs_chunk: Vec<f32>,
        obs_slots: Vec<u32>,
        ret: Vec<f32>,
        round_win: Vec<f32>,
        run_clear: Vec<f32>,
        run_nd: Vec<f32>,
        round: Vec<u8>,
        harvested: Vec<ChallengeState>,
        bank_crisis: Vec<ChallengeState>,
        bank_rewinds: Vec<ChallengeState>,
        bank_survivals: Vec<ChallengeState>,
        bust_rounds: Vec<usize>,
        fail_round: Option<usize>,
    }
    let parts: Vec<EpMcPart> = eps
        .into_par_iter()
        .map(|ep| {
            // Drop stalled rollouts truncated by the outer anti-stall guard so no false loss labels
            // enter MC critic training.
            if !ep.st.is_terminal() {
                return EpMcPart {
                    obs_chunk: Vec::new(),
                    obs_slots: Vec::new(),
                    ret: Vec::new(),
                    round_win: Vec::new(),
                    run_clear: Vec::new(),
                    run_nd: Vec::new(),
                    round: Vec::new(),
                    harvested: Vec::new(),
                    bank_crisis: Vec::new(),
                    bank_rewinds: Vec::new(),
                    bank_survivals: Vec::new(),
                    bust_rounds: Vec::new(),
                    fail_round: None,
                };
            }
            let is_clean_fresh = ep.origin.is_clean_fresh();
            let n = ep.mc_obs.len() / OBS_DIM;
            let mut obs_slots = Vec::with_capacity(n);
            let mut ret = Vec::with_capacity(n);
            let mut round_win = Vec::with_capacity(n);
            let mut run_clear = Vec::with_capacity(n);
            let mut run_nd = Vec::with_capacity(n);
            let mut round = Vec::with_capacity(n);

            let final_rc = ep.st.rounds_cleared();
            let final_busts = ep.st.total_busts;
            let run_clear_y = if ep.cleared { 1.0f32 } else { 0.0f32 };
            let mut round_win_turn: Option<u16> = None;
            for step in ep.mc_trace.iter().rev() {
                if step.cleared || step.round_cleared {
                    round_win_turn = Some(step.win_turn);
                } else if step.player_busted || step.done {
                    round_win_turn = None;
                }

                if let Some(slot) = step.obs_slot {
                    let yr = match round_win_turn {
                        Some(wt) => ROUND_TURN_GAMMA.powi(wt.saturating_sub(step.eff_turn) as i32),
                        None => 0.0,
                    };
                    let ynd = if ep.cleared && final_busts == step.busts_so_far {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let rem_rounds = final_rc.saturating_sub(step.rounds_cleared as usize) as f32;
                    obs_slots.push(slot as u32);
                    ret.push(rem_rounds);
                    round_win.push(yr);
                    run_clear.push(run_clear_y);
                    run_nd.push(ynd);
                    round.push(step.round);
                }
            }
            EpMcPart {
                obs_chunk: ep.mc_obs,
                obs_slots,
                ret,
                round_win,
                run_clear,
                run_nd,
                round,
                harvested: ep.harvested,
                bank_crisis: ep.bank_crisis,
                bank_rewinds: ep.bank_rewinds,
                bank_survivals: ep.bank_survivals,
                bust_rounds: ep.bust_rounds,
                fail_round: (is_clean_fresh && !ep.cleared).then(|| ep.st.round.min(99)),
            }
        })
        .collect();

    let total_mc: usize = parts.iter().map(|p| p.ret.len()).sum();
    let total_harv: usize = parts.iter().map(|p| p.harvested.len()).sum();
    let mut all_harvested = Vec::with_capacity(total_harv);
    let mut bank_crisis = Vec::new();
    let mut bank_rewinds = Vec::new();
    let mut bank_survivals = Vec::new();
    let mut mc = McDataset::default();
    mc.obs_chunks.reserve_exact(parts.len());
    mc.obs_loc.reserve_exact(total_mc);
    mc.ret.reserve_exact(total_mc);
    mc.round_win.reserve_exact(total_mc);
    mc.run_clear.reserve_exact(total_mc);
    mc.run_nd.reserve_exact(total_mc);
    mc.round.reserve_exact(total_mc);

    for p in parts {
        if !p.obs_slots.is_empty() {
            let chunk_idx = mc.obs_chunks.len() as u32;
            mc.obs_chunks.push(p.obs_chunk);
            for slot in p.obs_slots {
                mc.obs_loc.push((chunk_idx, slot));
            }
            mc.ret.extend_from_slice(&p.ret);
            mc.round_win.extend_from_slice(&p.round_win);
            mc.run_clear.extend_from_slice(&p.run_clear);
            mc.run_nd.extend_from_slice(&p.run_nd);
            mc.round.extend_from_slice(&p.round);
        }
        all_harvested.extend(p.harvested);
        bank_crisis.extend(p.bank_crisis);
        bank_rewinds.extend(p.bank_rewinds);
        bank_survivals.extend(p.bank_survivals);
        for br in p.bust_rounds {
            if br < mc.bust_round_counts.len() {
                mc.bust_round_counts[br] += 1;
            }
        }
        if let Some(fr) = p.fail_round {
            mc.fail_rounds.push(fr);
        }
    }

    CollectedPolData {
        harvested: all_harvested,
        mc,
        pol_col_clr,
        pol_col_nd,
        pol_col_done,
        pol_col_stalled,
        explore_eps,
        bank_crisis,
        bank_rewinds,
        bank_survivals,
        crn_cands,
    }
}

#[inline]
fn make_pol_ep(
    data: &GameData,
    fresh_episodes: usize,
    bank_starts: &[ChallengeState],
    base_seed: u64,
    idx: usize,
) -> PolEpState {
    if idx < fresh_episodes {
        let n_explore = if fresh_episodes >= 10 {
            fresh_episodes / 5
        } else {
            0
        };
        let n_clean = fresh_episodes - n_explore;
        let plan = make_explore_plan(idx, n_clean, base_seed);
        PolEpState::new_fresh(data, base_seed + idx as u64, plan)
    } else {
        PolEpState::new_bank(
            bank_starts[idx - fresh_episodes].clone(),
            base_seed.wrapping_add(idx as u64),
        )
    }
}

/// Synchronous main-thread lockstep GPU policy rollout collector writing observations directly
/// into `GpuEvalServer` pinned buffers with forced-step fast-forwarding and parallel MC assembly.
fn collect_policy_episodes_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    fresh_episodes: usize,
    bank_starts: &[ChallengeState],
    base_seed: u64,
    max_cand_pool: usize,
) -> CollectedPolData {
    let episodes = fresh_episodes + bank_starts.len();
    if episodes == 0 {
        return CollectedPolData {
            harvested: Vec::new(),
            mc: McDataset::default(),
            pol_col_clr: 0.0,
            pol_col_nd: 0.0,
            pol_col_done: 0,
            pol_col_stalled: 0,
            explore_eps: 0,
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
            crn_cands: Vec::new(),
        };
    }
    let collect_crn_cands = max_cand_pool > 0;
    let cool_act = Action::UseCoolOff.to_index();
    let mc_stride = if episodes <= 64 { 1 } else { 8 };

    let slot_cap = episodes.min(MAX_GPU_BATCH);
    let mut active: Vec<(usize, PolEpState)> = Vec::with_capacity(slot_cap);
    let mut finished: Vec<(usize, PolEpState)> = Vec::with_capacity(episodes);
    let mut cand_heap = BoundedCandHeap::new(max_cand_pool);
    let mut next_ep = 0usize;

    let refill_and_prep = |act: &mut Vec<(usize, PolEpState)>,
                           fin: &mut Vec<(usize, PolEpState)>,
                           heap: &mut BoundedCandHeap,
                           next: &mut usize| {
        while act.len() < slot_cap && *next < episodes {
            let idx = *next;
            *next += 1;
            let mut ep = make_pol_ep(data, fresh_episodes, bank_starts, base_seed, idx);
            fast_forward_pol_ep(data, &mut ep, cool_act, mc_stride);
            if ep_stopped(&ep.st) {
                if ep.st.is_terminal() {
                    heap.drain_ep(&mut ep.crn_cands);
                }
                fin.push((idx, ep));
            } else {
                act.push((idx, ep));
            }
        }
    };
    let sweep_done = |act: &mut Vec<(usize, PolEpState)>,
                      fin: &mut Vec<(usize, PolEpState)>,
                      heap: &mut BoundedCandHeap|
     -> bool {
        let mut any = false;
        let mut i = 0usize;
        while i < act.len() {
            if ep_stopped(&act[i].1.st) {
                any = true;
                let mut done_ep = act.swap_remove(i);
                if done_ep.1.st.is_terminal() {
                    heap.drain_ep(&mut done_ep.1.crn_cands);
                }
                fin.push(done_ep);
            } else {
                i += 1;
            }
        }
        any
    };

    // Initial refill + parallel fast-forward.
    while active.len() < slot_cap && next_ep < episodes {
        let idx = next_ep;
        next_ep += 1;
        active.push((
            idx,
            make_pol_ep(data, fresh_episodes, bank_starts, base_seed, idx),
        ));
    }
    active.par_iter_mut().with_min_len(128).for_each(|(_, ep)| {
        fast_forward_pol_ep(data, ep, cool_act, mc_stride);
    });
    if sweep_done(&mut active, &mut finished, &mut cand_heap) {
        refill_and_prep(&mut active, &mut finished, &mut cand_heap, &mut next_ep);
    }

    // Main lockstep loop: 1 single-CCD Rayon pass per round (step + fast-forward + write_obs).
    while !active.is_empty() {
        let n = active.len();
        {
            let (obs_dst, mask_dst) = server.stage_inputs_mut(n);
            if n >= 64 {
                active
                    .par_iter()
                    .zip(obs_dst.par_chunks_mut(OBS_DIM))
                    .zip(mask_dst.par_chunks_mut(NUM_ACTIONS))
                    .with_min_len(64)
                    .for_each(|(((_, ep), o), m)| {
                        o.copy_from_slice(&ep.step_obs);
                        m.copy_from_slice(&ep.step_mask);
                    });
            } else {
                for (row, (_, ep)) in active.iter().enumerate() {
                    obs_dst[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.step_obs);
                    mask_dst[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .copy_from_slice(&ep.step_mask);
                }
            }
        }
        let lp_src = server.run_actor_staged(n);
        if n >= 64 {
            active
                .par_iter_mut()
                .zip(lp_src.par_chunks(NUM_ACTIONS))
                .with_min_len(64)
                .for_each(|((idx, ep), lp)| {
                    if collect_crn_cands {
                        maybe_record_crn_candidate(ep, *idx, lp);
                    }
                    let (act, is_p) = choose_pol_action(ep, lp);
                    step_pol_ep(data, ep, act, is_p, cool_act, mc_stride);
                    fast_forward_pol_ep(data, ep, cool_act, mc_stride);
                });
        } else {
            for (row, (idx, ep)) in active.iter_mut().enumerate() {
                let lp = &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                if collect_crn_cands {
                    maybe_record_crn_candidate(ep, *idx, lp);
                }
                let (act, is_p) = choose_pol_action(ep, lp);
                step_pol_ep(data, ep, act, is_p, cool_act, mc_stride);
                fast_forward_pol_ep(data, ep, cool_act, mc_stride);
            }
        }
        if sweep_done(&mut active, &mut finished, &mut cand_heap) {
            refill_and_prep(&mut active, &mut finished, &mut cand_heap, &mut next_ep);
        }
    }

    finalize_pol_episodes(finished, cand_heap.into_sorted_vec())
}

fn collect_policy_episodes_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    fresh_episodes: usize,
    bank_starts: &[ChallengeState],
    base_seed: u64,
    max_cand_pool: usize,
) -> CollectedPolData {
    let episodes = fresh_episodes + bank_starts.len();
    if episodes == 0 {
        return CollectedPolData {
            harvested: Vec::new(),
            mc: McDataset::default(),
            pol_col_clr: 0.0,
            pol_col_nd: 0.0,
            pol_col_done: 0,
            pol_col_stalled: 0,
            explore_eps: 0,
            bank_crisis: Vec::new(),
            bank_rewinds: Vec::new(),
            bank_survivals: Vec::new(),
            crn_cands: Vec::new(),
        };
    }
    let collect_crn_cands = max_cand_pool > 0;
    let cool_act = Action::UseCoolOff.to_index();
    let mc_stride = if episodes <= 64 { 1 } else { 8 };

    // Dynamic-refill outer-parallel batching for CPU/MPS policy rollouts.
    let n_workers = rayon::current_num_threads()
        .min(episodes.div_ceil(8))
        .max(1);
    let slot_cap = episodes.div_ceil(n_workers).clamp(8, 32);
    let next_ep = AtomicUsize::new(0);

    let run_worker = || -> (Vec<(usize, PolEpState)>, BoundedCandHeap) {
        let mut active: Vec<(usize, PolEpState)> = Vec::with_capacity(slot_cap);
        let mut finished: Vec<(usize, PolEpState)> = Vec::new();
        let mut cand_heap = BoundedCandHeap::new(max_cand_pool);
        let mut batch_obs: Vec<f32> = Vec::with_capacity(slot_cap * OBS_DIM);
        let mut batch_mask: Vec<bool> = Vec::with_capacity(slot_cap * NUM_ACTIONS);
        let mut batch_lp: Vec<f32> = vec![0.0; slot_cap * NUM_ACTIONS];

        let refill = |act: &mut Vec<(usize, PolEpState)>| {
            while act.len() < slot_cap {
                let idx = next_ep.fetch_add(1, Ordering::Relaxed);
                if idx >= episodes {
                    break;
                }
                act.push((
                    idx,
                    make_pol_ep(data, fresh_episodes, bank_starts, base_seed, idx),
                ));
            }
        };

        refill(&mut active);
        while !active.is_empty() {
            loop {
                let mut any_done = false;
                for (_, ep) in &mut active {
                    fast_forward_pol_ep(data, ep, cool_act, mc_stride);
                    if ep_stopped(&ep.st) {
                        any_done = true;
                    }
                }
                if any_done {
                    let mut i = 0usize;
                    while i < active.len() {
                        if ep_stopped(&active[i].1.st) {
                            let mut done_ep = active.swap_remove(i);
                            if done_ep.1.st.is_terminal() {
                                cand_heap.drain_ep(&mut done_ep.1.crn_cands);
                            }
                            finished.push(done_ep);
                        } else {
                            i += 1;
                        }
                    }
                    refill(&mut active);
                    if active.is_empty() {
                        break;
                    }
                } else {
                    break;
                }
            }
            if active.is_empty() {
                break;
            }

            let nn_n = active.len();
            batch_obs.clear();
            batch_mask.clear();
            for (_, ep) in &active {
                batch_obs.extend_from_slice(&ep.step_obs);
                batch_mask.extend_from_slice(&ep.step_mask);
            }
            backend.infer_batch_actor_seq(&batch_obs, &batch_mask, nn_n, &mut batch_lp);

            for (row, (idx, ep)) in active.iter_mut().enumerate() {
                let lp_row = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                if collect_crn_cands {
                    maybe_record_crn_candidate(ep, *idx, lp_row);
                }
                let (act, is_p) = choose_pol_action(ep, lp_row);
                step_pol_ep(data, ep, act, is_p, cool_act, mc_stride);
            }
            let mut slot = 0usize;
            while slot < active.len() {
                if ep_stopped(&active[slot].1.st) {
                    let mut done_ep = active.swap_remove(slot);
                    if done_ep.1.st.is_terminal() {
                        cand_heap.drain_ep(&mut done_ep.1.crn_cands);
                    }
                    finished.push(done_ep);
                } else {
                    slot += 1;
                }
            }
            refill(&mut active);
        }
        (finished, cand_heap)
    };

    let worker_outs: Vec<(Vec<(usize, PolEpState)>, BoundedCandHeap)> = (0..n_workers)
        .into_par_iter()
        .map(|_| run_worker())
        .collect();
    let mut indexed_eps = Vec::with_capacity(episodes);
    let mut global_heap = BoundedCandHeap::new(max_cand_pool);
    for (eps, heap) in worker_outs {
        indexed_eps.extend(eps);
        global_heap.merge(heap);
    }
    finalize_pol_episodes(indexed_eps, global_heap.into_sorted_vec())
}

#[inline]
fn crn_uncertainty_weight(pc: f32, pnd: f32, h_norm: f32) -> f32 {
    let pc = pc.clamp(0.0, 1.0);
    let pnd = pnd.clamp(0.0, 1.0);
    let h = if h_norm.is_finite() {
        h_norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (pc * (1.0 - pc) + 0.05 * pnd * (1.0 - pnd)).max(1.0e-5) * (0.10 + h)
}

#[inline]
fn crn_gumbel_key(u_weight: f32, rng: &mut Rng) -> f64 {
    let u01 = (((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)))
        .clamp(1.0e-7, 1.0 - 1.0e-7);
    let g = -(-u01.ln()).ln();
    let w = if u_weight.is_finite() {
        u_weight.max(f32::MIN_POSITIVE)
    } else {
        f32::MIN_POSITIVE
    };
    2.0 * (w as f64).ln() + g
}

fn select_crn_roots(
    cands: Vec<CrnCandidate>,
    crn_roots: usize,
    gpu_eval: &mut Option<GpuEvalServer>,
    pol_cpu_net: Option<&CpuNet>,
    rng: &mut Rng,
) -> Vec<CrnCandidate> {
    let m = cands.len();
    if crn_roots == 0 || m == 0 {
        return Vec::new();
    }
    let mut cand_obs = vec![0.0f32; m * OBS_DIM];
    for (i, c) in cands.iter().enumerate() {
        cand_obs[i * OBS_DIM..(i + 1) * OBS_DIM].copy_from_slice(&c.obs);
    }

    let mut pc_out = vec![0.0f32; m];
    let mut pnd_out = vec![0.0f32; m];
    if let Some(srv) = gpu_eval.as_mut() {
        let mut off = 0usize;
        while off < m {
            let chunk_n = MAX_GPU_BATCH.min(m - off);
            srv.stage_obs_mut(chunk_n)
                .copy_from_slice(&cand_obs[off * OBS_DIM..(off + chunk_n) * OBS_DIM]);
            let crit_out = srv.run_critic_staged(chunk_n);
            for row in 0..chunk_n {
                pc_out[off + row] = crit_out[row * CRITIC_OUT_STRIDE + 2];
                pnd_out[off + row] = crit_out[row * CRITIC_OUT_STRIDE + 3];
            }
            off += chunk_n;
        }
    } else {
        let mut v_out = vec![0.0f32; m];
        let mut pr_out = vec![0.0f32; m];
        pol_cpu_net
            .expect("CPU net required when GpuEvalServer is absent")
            .infer_batch_critic_seq(
                &cand_obs,
                m,
                &mut v_out,
                &mut pr_out,
                &mut pc_out,
                &mut pnd_out,
            );
    }

    let n_roots = crn_roots.min(m);
    let mut scored: Vec<(f64, CrnCandidate)> = cands
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let w = crn_uncertainty_weight(pc_out[i], pnd_out[i], c.h_norm);
            (crn_gumbel_key(w, rng), c)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(n_roots);
    scored.into_iter().map(|(_, c)| c).collect()
}

struct CrnTwinEpState {
    twin_idx: usize,
    st: ChallengeState,
    clock: CrnClock,
    root_rc: usize,
    root_busts: u16,
    rc_gain: f32,
    busted_in_step: bool,
    non_terminal: bool,
    post_obs: [f32; OBS_DIM],
    post_rc: usize,
    post_busts: u16,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
}

#[cfg(test)]
pub(crate) const CRN_TWIN_EP_STATE_SIZE: usize = std::mem::size_of::<CrnTwinEpState>();

#[inline]
fn fast_forward_crn_ep(
    data: &GameData,
    st: &mut ChallengeState,
    clock: &mut CrnClock,
    step_obs: &mut [f32; OBS_DIM],
    step_mask: &mut [bool; NUM_ACTIONS],
) {
    while !ep_stopped(st) {
        st.legal_action_mask(data, step_mask);
        let mut cnt = 0usize;
        let mut first = 0usize;
        for (i, &ok) in step_mask.iter().enumerate() {
            if ok {
                if cnt == 0 {
                    first = i;
                }
                cnt += 1;
                if cnt > 1 {
                    break;
                }
            }
        }
        if cnt > 1 {
            st.write_obs(data, step_obs);
            return;
        }
        st.step_crn(data, first, clock);
    }
}

fn make_crn_twin_ep(
    data: &GameData,
    roots: &[CrnCandidate],
    crn_seeds: usize,
    base_seed: u64,
    iter: usize,
    twin_idx: usize,
) -> CrnTwinEpState {
    let stride = 2usize
        .checked_mul(crn_seeds)
        .expect("CRN twin stride overflows usize");
    let root_idx = twin_idx / stride;
    let rem = twin_idx % stride;
    let branch = rem / crn_seeds;
    let k = rem % crn_seeds;
    let root = &roots[root_idx];
    let seed_ik = splitmix64_cand(
        base_seed
            ^ ((iter as u64)
                .wrapping_add(1)
                .wrapping_mul(0x517c_c1b7_2722_0a95))
            ^ ((root_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ (k as u64),
    );
    let root_rc = root.state.rounds_cleared();
    let root_busts = root.state.total_busts;
    let first_act = if branch == 0 {
        root.a_greedy
    } else {
        root.a_alt
    };

    let mut st = root.state.clone();
    st.rng = Rng::new(seed_ik);
    let mut clock = CrnClock::new(seed_ik);
    st.step_crn(data, first_act, &mut clock);

    let mut step_obs = [0.0f32; OBS_DIM];
    let mut step_mask = [false; NUM_ACTIONS];
    fast_forward_crn_ep(data, &mut st, &mut clock, &mut step_obs, &mut step_mask);

    let non_terminal = !st.is_terminal();
    let rc_gain = st.rounds_cleared().saturating_sub(root_rc) as f32;
    let busted_in_step = st.total_busts > root_busts;
    let post_obs = if non_terminal {
        step_obs
    } else {
        [0.0f32; OBS_DIM]
    };
    let post_rc = st.rounds_cleared();
    let post_busts = st.total_busts;

    CrnTwinEpState {
        twin_idx,
        st,
        clock,
        root_rc,
        root_busts,
        rc_gain,
        busted_in_step,
        non_terminal,
        post_obs,
        post_rc,
        post_busts,
        step_obs,
        step_mask,
    }
}

struct CrnBatch {
    n_roots: usize,
    crn_seeds: usize,
    post_obs: Vec<f32>,
    post_ret: Vec<f32>,
    post_clr: Vec<f32>,
    post_nd: Vec<f32>,
    rc_gain: Vec<f32>,
    alive: Vec<f32>,
    nd_alive: Vec<f32>,
    term_clr: Vec<f32>,
    term_nd: Vec<f32>,
    bar_ret_a: Vec<f32>,
    bar_ret_b: Vec<f32>,
    bar_clr_a: Vec<f32>,
    bar_clr_b: Vec<f32>,
    bar_nd_a: Vec<f32>,
    bar_nd_b: Vec<f32>,
    mean_abs_dg: f64,
}

impl CrnBatch {
    fn to_device(&self, device: Device) -> CrnDeviceTensors {
        let nr = i64::try_from(self.n_roots).expect("CRN n_roots overflows i64");
        let k = i64::try_from(self.crn_seeds).expect("CRN crn_seeds overflows i64");
        let stride = 2i64.checked_mul(k).expect("CRN twin stride overflows i64");
        CrnDeviceTensors {
            n_roots: self.n_roots,
            k,
            post_obs: Tensor::from_slice(&self.post_obs)
                .view([nr, stride, OBS_DIM as i64])
                .to_device(device),
            post_ret: Tensor::from_slice(&self.post_ret)
                .view([nr, stride])
                .to_device(device),
            post_clr: Tensor::from_slice(&self.post_clr)
                .view([nr, stride])
                .to_device(device),
            post_nd: Tensor::from_slice(&self.post_nd)
                .view([nr, stride])
                .to_device(device),
            rc_gain: Tensor::from_slice(&self.rc_gain)
                .view([nr, stride])
                .to_device(device),
            alive: Tensor::from_slice(&self.alive)
                .view([nr, stride])
                .to_device(device),
            nd_alive: Tensor::from_slice(&self.nd_alive)
                .view([nr, stride])
                .to_device(device),
            term_clr: Tensor::from_slice(&self.term_clr)
                .view([nr, stride])
                .to_device(device),
            term_nd: Tensor::from_slice(&self.term_nd)
                .view([nr, stride])
                .to_device(device),
            bar_ret_a: Tensor::from_slice(&self.bar_ret_a).to_device(device),
            bar_ret_b: Tensor::from_slice(&self.bar_ret_b).to_device(device),
            bar_clr_a: Tensor::from_slice(&self.bar_clr_a).to_device(device),
            bar_clr_b: Tensor::from_slice(&self.bar_clr_b).to_device(device),
            bar_nd_a: Tensor::from_slice(&self.bar_nd_a).to_device(device),
            bar_nd_b: Tensor::from_slice(&self.bar_nd_b).to_device(device),
        }
    }
}

struct CrnDeviceTensors {
    n_roots: usize,
    k: i64,
    post_obs: Tensor,
    post_ret: Tensor,
    post_clr: Tensor,
    post_nd: Tensor,
    rc_gain: Tensor,
    alive: Tensor,
    nd_alive: Tensor,
    term_clr: Tensor,
    term_nd: Tensor,
    bar_ret_a: Tensor,
    bar_ret_b: Tensor,
    bar_clr_a: Tensor,
    bar_clr_b: Tensor,
    bar_nd_a: Tensor,
    bar_nd_b: Tensor,
}

impl CrnDeviceTensors {
    fn slice_roots(&self, root_idx_t: &Tensor) -> CrnChunkTensors {
        let m_r = root_idx_t.size()[0];
        let m = m_r
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.k))
            .expect("CRN chunk twin count overflows i64");
        CrnChunkTensors {
            m_r,
            k: self.k,
            post_obs: self
                .post_obs
                .index_select(0, root_idx_t)
                .view([m, OBS_DIM as i64]),
            post_ret: self.post_ret.index_select(0, root_idx_t).view([m]),
            post_clr: self.post_clr.index_select(0, root_idx_t).view([m]),
            post_nd: self.post_nd.index_select(0, root_idx_t).view([m]),
            rc_gain: self.rc_gain.index_select(0, root_idx_t).view([m]),
            alive: self.alive.index_select(0, root_idx_t).view([m]),
            nd_alive: self.nd_alive.index_select(0, root_idx_t).view([m]),
            term_clr: self.term_clr.index_select(0, root_idx_t).view([m]),
            term_nd: self.term_nd.index_select(0, root_idx_t).view([m]),
            bar_ret_a: self.bar_ret_a.index_select(0, root_idx_t),
            bar_ret_b: self.bar_ret_b.index_select(0, root_idx_t),
            bar_clr_a: self.bar_clr_a.index_select(0, root_idx_t),
            bar_clr_b: self.bar_clr_b.index_select(0, root_idx_t),
            bar_nd_a: self.bar_nd_a.index_select(0, root_idx_t),
            bar_nd_b: self.bar_nd_b.index_select(0, root_idx_t),
        }
    }
}

struct CrnChunkTensors {
    m_r: i64,
    k: i64,
    post_obs: Tensor,
    post_ret: Tensor,
    post_clr: Tensor,
    post_nd: Tensor,
    rc_gain: Tensor,
    alive: Tensor,
    nd_alive: Tensor,
    term_clr: Tensor,
    term_nd: Tensor,
    bar_ret_a: Tensor,
    bar_ret_b: Tensor,
    bar_clr_a: Tensor,
    bar_clr_b: Tensor,
    bar_nd_a: Tensor,
    bar_nd_b: Tensor,
}

fn finalize_crn_twins(
    mut finished: Vec<CrnTwinEpState>,
    n_roots: usize,
    crn_seeds: usize,
) -> CrnBatch {
    finished.sort_unstable_by_key(|ep| ep.twin_idx);
    let stride = 2usize
        .checked_mul(crn_seeds)
        .expect("CRN twin stride overflows usize");
    let total = n_roots
        .checked_mul(stride)
        .expect("CRN total twins overflows usize");
    assert_eq!(finished.len(), total);

    let obs_len = total
        .checked_mul(OBS_DIM)
        .expect("CRN post_obs length overflows usize");
    let mut post_obs = Vec::with_capacity(obs_len);
    let mut post_ret = Vec::with_capacity(total);
    let mut post_clr = Vec::with_capacity(total);
    let mut post_nd = Vec::with_capacity(total);
    let mut rc_gain = Vec::with_capacity(total);
    let mut alive = Vec::with_capacity(total);
    let mut nd_alive = Vec::with_capacity(total);
    let mut term_clr = Vec::with_capacity(total);
    let mut term_nd = Vec::with_capacity(total);

    let mut bar_ret_a = Vec::with_capacity(n_roots);
    let mut bar_ret_b = Vec::with_capacity(n_roots);
    let mut bar_clr_a = Vec::with_capacity(n_roots);
    let mut bar_clr_b = Vec::with_capacity(n_roots);
    let mut bar_nd_a = Vec::with_capacity(n_roots);
    let mut bar_nd_b = Vec::with_capacity(n_roots);

    let k_f = crn_seeds.max(1) as f32;
    let mut abs_dg_sum = 0.0f64;
    let mut kept_roots = 0usize;

    for root_idx in 0..n_roots {
        let base = root_idx * stride;
        if finished[base..base + stride]
            .iter()
            .any(|ep| !ep.st.is_terminal())
        {
            continue;
        }
        kept_roots += 1;
        let mut branch_sums = [(0.0f32, 0.0f32, 0.0f32); 2];
        for (branch, b_sum) in branch_sums.iter_mut().enumerate() {
            let b_off = base + branch * crn_seeds;
            for ep in &finished[b_off..b_off + crn_seeds] {
                let final_cleared = matches!(ep.st.phase, Phase::Terminal { cleared: true });
                let final_rc = ep.st.rounds_cleared();
                let p_ret = if ep.non_terminal {
                    (final_rc.saturating_sub(ep.post_rc) as f32).clamp(0.0, 99.0)
                } else {
                    0.0
                };
                let total_ret = (final_rc.saturating_sub(ep.root_rc) as f32).clamp(0.0, 99.0);
                let clear_y = if final_cleared { 1.0f32 } else { 0.0f32 };
                let post_nd_y =
                    if ep.non_terminal && final_cleared && ep.st.total_busts == ep.post_busts {
                        1.0f32
                    } else {
                        0.0f32
                    };
                let root_nd_y = if final_cleared && ep.st.total_busts == ep.root_busts {
                    1.0f32
                } else {
                    0.0f32
                };
                let t_clr = if !ep.non_terminal && final_cleared {
                    1.0f32
                } else {
                    0.0f32
                };
                let t_nd = if !ep.non_terminal && final_cleared && !ep.busted_in_step {
                    1.0f32
                } else {
                    0.0f32
                };
                let alive_f = if ep.non_terminal { 1.0f32 } else { 0.0f32 };
                let nd_alive_f = if ep.non_terminal && !ep.busted_in_step {
                    1.0f32
                } else {
                    0.0f32
                };

                post_obs.extend_from_slice(&ep.post_obs);
                post_ret.push(p_ret);
                post_clr.push(clear_y);
                post_nd.push(post_nd_y);
                rc_gain.push(ep.rc_gain);
                alive.push(alive_f);
                nd_alive.push(nd_alive_f);
                term_clr.push(t_clr);
                term_nd.push(t_nd);

                b_sum.0 += total_ret;
                b_sum.1 += clear_y;
                b_sum.2 += root_nd_y;
            }
        }
        let ra = branch_sums[0].0 / k_f;
        let rb = branch_sums[1].0 / k_f;
        abs_dg_sum += (ra - rb).abs() as f64;
        bar_ret_a.push(ra);
        bar_ret_b.push(rb);
        bar_clr_a.push(branch_sums[0].1 / k_f);
        bar_clr_b.push(branch_sums[1].1 / k_f);
        bar_nd_a.push(branch_sums[0].2 / k_f);
        bar_nd_b.push(branch_sums[1].2 / k_f);
    }

    CrnBatch {
        n_roots: kept_roots,
        crn_seeds,
        post_obs,
        post_ret,
        post_clr,
        post_nd,
        rc_gain,
        alive,
        nd_alive,
        term_clr,
        term_nd,
        bar_ret_a,
        bar_ret_b,
        bar_clr_a,
        bar_clr_b,
        bar_nd_a,
        bar_nd_b,
        mean_abs_dg: if kept_roots > 0 {
            abs_dg_sum / (kept_roots as f64)
        } else {
            0.0
        },
    }
}

fn collect_crn_twins_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    roots: &[CrnCandidate],
    crn_seeds: usize,
    base_seed: u64,
    iter: usize,
) -> CrnBatch {
    let n_roots = roots.len();
    let stride = 2usize
        .checked_mul(crn_seeds)
        .expect("CRN twin stride overflows usize");
    let total = n_roots
        .checked_mul(stride)
        .expect("CRN total twins overflows usize");
    if total == 0 {
        return finalize_crn_twins(Vec::new(), 0, crn_seeds);
    }
    let init_eps: Vec<CrnTwinEpState> = (0..total)
        .into_par_iter()
        .map(|twin_idx| make_crn_twin_ep(data, roots, crn_seeds, base_seed, iter, twin_idx))
        .collect();

    let mut finished = Vec::with_capacity(total);
    let mut pending = Vec::with_capacity(total);
    for ep in init_eps {
        if ep_stopped(&ep.st) {
            finished.push(ep);
        } else {
            pending.push(ep);
        }
    }

    let slot_cap = total.min(MAX_GPU_BATCH);
    let mut active: Vec<CrnTwinEpState> = Vec::with_capacity(slot_cap);
    let refill = |act: &mut Vec<CrnTwinEpState>, pend: &mut Vec<CrnTwinEpState>| {
        while act.len() < slot_cap {
            let Some(ep) = pend.pop() else {
                break;
            };
            act.push(ep);
        }
    };
    refill(&mut active, &mut pending);

    while !active.is_empty() {
        let n = active.len();
        {
            let (obs_dst, mask_dst) = server.stage_inputs_mut(n);
            if n >= 64 {
                active
                    .par_iter()
                    .zip(obs_dst.par_chunks_mut(OBS_DIM))
                    .zip(mask_dst.par_chunks_mut(NUM_ACTIONS))
                    .with_min_len(64)
                    .for_each(|((ep, o), m)| {
                        o.copy_from_slice(&ep.step_obs);
                        m.copy_from_slice(&ep.step_mask);
                    });
            } else {
                for (row, ep) in active.iter().enumerate() {
                    obs_dst[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.step_obs);
                    mask_dst[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .copy_from_slice(&ep.step_mask);
                }
            }
        }
        let lp_src = server.run_actor_staged(n);
        if n >= 64 {
            active
                .par_iter_mut()
                .zip(lp_src.par_chunks(NUM_ACTIONS))
                .with_min_len(64)
                .for_each(|(ep, lp)| {
                    let act = select_greedy_action(&ep.st, lp, &ep.step_mask);
                    ep.st.step_crn(data, act, &mut ep.clock);
                    fast_forward_crn_ep(
                        data,
                        &mut ep.st,
                        &mut ep.clock,
                        &mut ep.step_obs,
                        &mut ep.step_mask,
                    );
                });
        } else {
            for (row, ep) in active.iter_mut().enumerate() {
                let lp = &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(&ep.st, lp, &ep.step_mask);
                ep.st.step_crn(data, act, &mut ep.clock);
                fast_forward_crn_ep(
                    data,
                    &mut ep.st,
                    &mut ep.clock,
                    &mut ep.step_obs,
                    &mut ep.step_mask,
                );
            }
        }
        let mut i = 0usize;
        while i < active.len() {
            if ep_stopped(&active[i].st) {
                finished.push(active.swap_remove(i));
            } else {
                i += 1;
            }
        }
        refill(&mut active, &mut pending);
    }

    finalize_crn_twins(finished, n_roots, crn_seeds)
}

fn collect_crn_twins_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    roots: &[CrnCandidate],
    crn_seeds: usize,
    base_seed: u64,
    iter: usize,
) -> CrnBatch {
    let n_roots = roots.len();
    let stride = 2usize
        .checked_mul(crn_seeds)
        .expect("CRN twin stride overflows usize");
    let total = n_roots
        .checked_mul(stride)
        .expect("CRN total twins overflows usize");
    if total == 0 {
        return finalize_crn_twins(Vec::new(), 0, crn_seeds);
    }

    let n_workers = rayon::current_num_threads().min(total.div_ceil(8)).max(1);
    let slot_cap = total.div_ceil(n_workers).clamp(8, 32);
    let next_twin = AtomicUsize::new(0);

    let run_worker = || -> Vec<CrnTwinEpState> {
        let mut active: Vec<CrnTwinEpState> = Vec::with_capacity(slot_cap);
        let mut finished: Vec<CrnTwinEpState> = Vec::new();
        let mut batch_obs: Vec<f32> = Vec::with_capacity(slot_cap * OBS_DIM);
        let mut batch_mask: Vec<bool> = Vec::with_capacity(slot_cap * NUM_ACTIONS);
        let mut batch_lp: Vec<f32> = vec![0.0; slot_cap * NUM_ACTIONS];

        let refill = |act: &mut Vec<CrnTwinEpState>, fin: &mut Vec<CrnTwinEpState>| {
            while act.len() < slot_cap {
                let idx = next_twin.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let ep = make_crn_twin_ep(data, roots, crn_seeds, base_seed, iter, idx);
                if ep_stopped(&ep.st) {
                    fin.push(ep);
                } else {
                    act.push(ep);
                }
            }
        };

        refill(&mut active, &mut finished);
        while !active.is_empty() {
            let nn_n = active.len();
            batch_obs.clear();
            batch_mask.clear();
            for ep in &active {
                batch_obs.extend_from_slice(&ep.step_obs);
                batch_mask.extend_from_slice(&ep.step_mask);
            }
            backend.infer_batch_actor_seq(&batch_obs, &batch_mask, nn_n, &mut batch_lp);

            for (row, ep) in active.iter_mut().enumerate() {
                let lp_row = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(&ep.st, lp_row, &ep.step_mask);
                ep.st.step_crn(data, act, &mut ep.clock);
                fast_forward_crn_ep(
                    data,
                    &mut ep.st,
                    &mut ep.clock,
                    &mut ep.step_obs,
                    &mut ep.step_mask,
                );
            }
            let mut slot = 0usize;
            while slot < active.len() {
                if ep_stopped(&active[slot].st) {
                    finished.push(active.swap_remove(slot));
                } else {
                    slot += 1;
                }
            }
            refill(&mut active, &mut finished);
        }
        finished
    };

    let finished: Vec<CrnTwinEpState> = (0..n_workers)
        .into_par_iter()
        .flat_map(|_| run_worker())
        .collect();
    finalize_crn_twins(finished, n_roots, crn_seeds)
}

struct AnchorEpisodeOut {
    completed: bool,
    survived_clear: bool,
    survived_zero_death: bool,
    stats: PhaseStats,
    batch: SampleBatch,
    cache_hits: usize,
    cache_total: usize,
    skipped_searches: usize,
    gate_rk_checked: usize,
    gate_rk_disagreed: usize,
}

fn collect_anchor_search_episode_from(
    data: &GameData,
    backend: EvalBackend<'_>,
    mut st: ChallengeState,
    ep_seed: u64,
    max_round: Option<usize>,
    cliff_round: Option<usize>,
    leaf_cache: &mut LeafCache,
) -> AnchorEpisodeOut {
    let start_busts = st.total_busts;
    let mut obs_tmp = [0.0f32; OBS_DIM];
    let mut mask_tmp = [false; NUM_ACTIONS];
    let mut lp_tmp = [0.0f32; NUM_ACTIONS];
    let hits_before = leaf_cache.hits;
    let total_before = leaf_cache.total;
    let mut keep_rng = Rng::new(ep_seed ^ 0x517c_c1b7_2722_0a95);
    let mut batch = SampleBatch::default();
    let mut stats = PhaseStats::default();
    let mut cleared = false;
    let mut skipped_searches = 0usize;
    let mut gate_rk_checked = 0usize;
    let mut gate_rk_disagreed = 0usize;

    while !ep_stopped(&st) && max_round.is_none_or(|mr| st.round <= mr) {
        st.legal_action_mask(data, &mut mask_tmp);
        let legal_count = mask_tmp.iter().filter(|&&ok| ok).count();
        if legal_count <= 1 {
            let act = mask_tmp.iter().position(|&ok| ok).unwrap_or(0);
            let res = st.step(data, act);
            cleared = res.cleared;
            continue;
        }

        let is_strategic = matches!(st.phase, Phase::FamRuleSuggest | Phase::SoulShop);
        let is_cliff_or_zero_lp =
            st.lp == 0 || cliff_round.is_some_and(|cr| st.round + 3 >= cr && st.round <= cr);
        let random_keep = keep_rng.chance_f32(0.20);

        let mut precomputed_root = false;
        let mut obs_ready = false;
        if !is_strategic && !is_cliff_or_zero_lp && !random_keep {
            st.write_obs(data, &mut obs_tmp);
            obs_ready = true;
            let has_bust_risk = st.is_board_phase() && board_bust_risk(&obs_tmp).1 > 0.0;
            if !has_bust_risk {
                backend.infer_actor_one_tls(&obs_tmp, &mask_tmp, &mut lp_tmp);
                let pol_act = select_greedy_action(&st, &lp_tmp, &mask_tmp);
                if symmetric_class_prob(&st, &mask_tmp, &lp_tmp, pol_act) >= ANCHOR_CONF_GATE {
                    skipped_searches += 1;
                    let res = st.step(data, pol_act);
                    cleared = res.cleared;
                    continue;
                }
                precomputed_root = true;
            }
        }

        let dec = if precomputed_root {
            select_action_for_distill_precomputed(
                data, backend, &st, &obs_tmp, &mask_tmp, &lp_tmp, leaf_cache,
            )
        } else {
            select_action_for_distill_cached(data, backend, &st, leaf_cache)
        };
        if !is_strategic && !is_cliff_or_zero_lp && random_keep && !dec.has_bust_risk {
            let pol_act = select_greedy_action(&st, &dec.root_lp, &mask_tmp);
            if symmetric_class_prob(&st, &mask_tmp, &dec.root_lp, pol_act) >= ANCHOR_CONF_GATE {
                gate_rk_checked += 1;
                if dec.disagreed {
                    gate_rk_disagreed += 1;
                }
            }
        }
        stats.record(st.phase, st.lp, dec.disagreed);
        let is_critical = dec.disagreed
            || dec.low_conf
            || dec.has_bust_risk
            || is_strategic
            || is_cliff_or_zero_lp;
        let pw = if is_critical {
            Some(if dec.disagreed && is_cliff_or_zero_lp {
                4.0
            } else if dec.disagreed {
                3.0
            } else if is_cliff_or_zero_lp {
                2.5
            } else if dec.has_bust_risk {
                2.0
            } else {
                1.5
            })
        } else if random_keep {
            Some(1.0)
        } else {
            None
        };
        if let Some(w) = pw {
            if !obs_ready {
                st.write_obs(data, &mut obs_tmp);
            }
            batch.push(
                &obs_tmp,
                &mask_tmp,
                &dec.pi,
                w,
                st.round.min(99) as u8,
                st.phase == Phase::SoulShop,
            );
        }

        let res = st.step(data, dec.action);
        cleared = res.cleared;
    }

    let reached_target = max_round.is_some_and(|mr| st.round > mr);
    let completed = st.is_terminal() || reached_target;
    let survived_clear = match max_round {
        Some(_) => (st.is_terminal() && cleared) || reached_target,
        None => st.is_terminal() && cleared,
    };
    let survived_zero_death = survived_clear && st.total_busts == start_busts;
    AnchorEpisodeOut {
        completed,
        survived_clear,
        survived_zero_death,
        stats,
        batch,
        cache_hits: leaf_cache.hits - hits_before,
        cache_total: leaf_cache.total - total_before,
        skipped_searches,
        gate_rk_checked,
        gate_rk_disagreed,
    }
}

fn fill_cyclic_indices(out: &mut Vec<i64>, perm: &[i64], cursor: &mut usize, count: usize) {
    out.clear();
    let len = perm.len();
    for _ in 0..count {
        out.push(perm[*cursor]);
        *cursor += 1;
        if *cursor >= len {
            *cursor = 0;
        }
    }
}

/// Builds an early-round prioritized stratified index permutation across all active rounds
/// (`1..=99`), giving scarce `R1..=26` crisis rounds higher actor training weight than late rounds.
fn build_round_stratified_indices(pairs: &[(i64, u8)], rng: &mut Rng) -> Vec<i64> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut buckets: [Vec<i64>; 100] = std::array::from_fn(|_| Vec::new());
    for &(global_idx, r) in pairs {
        buckets[(r as usize).min(99)].push(global_idx);
    }
    let mut active: Vec<(usize, Vec<i64>)> = buckets
        .into_iter()
        .enumerate()
        .filter(|(_, b)| !b.is_empty())
        .collect();
    let mut late_sizes: Vec<usize> = active
        .iter()
        .filter(|(r, _)| *r > EARLY_ROUND_MAX)
        .map(|(_, b)| b.len())
        .collect();
    let base_cap = if !late_sizes.is_empty() {
        late_sizes.sort_unstable();
        late_sizes[(late_sizes.len() * 3) / 4].max(1)
    } else {
        let mut all_sizes: Vec<usize> = active.iter().map(|(_, b)| b.len()).collect();
        all_sizes.sort_unstable();
        all_sizes[(all_sizes.len() * 3) / 4].max(1)
    };
    let mut out = Vec::new();
    for (r, bucket) in &mut active {
        rng.shuffle(bucket);
        let target = ((base_cap as f64) * actor_round_weight(*r))
            .round()
            .max(1.0) as usize;
        let target = target.min(bucket.len() * ACTOR_MAX_ROUND_REPEAT);
        let full = target / bucket.len();
        let rem = target % bucket.len();
        for _ in 0..full {
            out.extend_from_slice(bucket);
        }
        out.extend_from_slice(&bucket[..rem]);
    }
    rng.shuffle(&mut out);
    out
}

struct DistillCudaGraphs {
    ref_mb: i64,
    c_obs: Tensor,
    c_ret: Tensor,
    c_yr: Tensor,
    c_yc: Tensor,
    c_ynd: Tensor,
    c_vf_acc: Tensor,
    c_rbce_acc: Tensor,
    c_cbce_acc: Tensor,
    c_ndbce_acc: Tensor,
    critic_graph: CudaGraph,
    act_mb: i64,
    a_obs: Tensor,
    a_mask: Tensor,
    a_pi: Tensor,
    a_pw: Tensor,
    a_ce_acc: Tensor,
    a_ent_acc: Tensor,
    actor_graph: CudaGraph,
}

impl DistillCudaGraphs {
    fn capture(
        dev_idx: usize,
        ref_mb: i64,
        act_mb: i64,
        net: &PolicyValueNet,
        bin_edges_t: &Tensor,
        actor_opt: &mut FlatAdamW,
        critic_opt: &mut FlatAdamW,
    ) -> Self {
        let dev = Device::Cuda(dev_idx);
        let pool = GraphPool::new();

        let c_obs = Tensor::zeros([ref_mb, OBS_DIM as i64], (Kind::Float, dev));
        let c_ret = Tensor::zeros([ref_mb], (Kind::Float, dev));
        let c_yr = Tensor::zeros([ref_mb], (Kind::Float, dev));
        let c_yc = Tensor::zeros([ref_mb], (Kind::Float, dev));
        let c_ynd = Tensor::zeros([ref_mb], (Kind::Float, dev));
        let c_vf_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_rbce_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_cbce_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_ndbce_acc = Tensor::zeros([], (Kind::Float, dev));

        let c_snap = critic_opt.snapshot_state();
        let run_critic = || {
            let (critic_loss, value_loss, rnd_loss, clr_loss, nd_loss) = {
                let _ac = AutocastBf16Guard::enter();
                let (value_logits, round_logits, clear_logits, nd_logits) =
                    net.forward_critic_logits(&c_obs);
                let target_probs = hl_gauss_targets(&c_ret, bin_edges_t);
                let value_loss = -(target_probs * value_logits.log_softmax(-1, Kind::Float))
                    .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                    .mean(Kind::Float);
                let rnd_loss = bce_with_logits_mean(&round_logits, &c_yr);
                let clr_loss = bce_with_logits_mean(&clear_logits, &c_yc);
                let nd_loss = cond_nd_bce_mean(&nd_logits, &c_yc, &c_ynd);
                let critic_loss = &value_loss + &rnd_loss + &clr_loss + &nd_loss;
                (critic_loss, value_loss, rnd_loss, clr_loss, nd_loss)
            };
            critic_opt.backward_step_graphed(&critic_loss, 0.5);

            tch::no_grad(|| {
                let _ = c_vf_acc.shallow_clone().g_add_(&value_loss.detach());
                let _ = c_rbce_acc.shallow_clone().g_add_(&rnd_loss.detach());
                let _ = c_cbce_acc.shallow_clone().g_add_(&clr_loss.detach());
                let _ = c_ndbce_acc.shallow_clone().g_add_(&nd_loss.detach());
            });
        };
        let critic_graph = CudaGraph::capture(dev_idx, pool, 3, run_critic, run_critic);
        critic_opt.restore_state_inplace(&c_snap);

        let a_obs = Tensor::zeros([act_mb, OBS_DIM as i64], (Kind::Float, dev));
        let a_mask = Tensor::ones([act_mb, NUM_ACTIONS as i64], (Kind::Bool, dev));
        let a_pi = Tensor::full(
            [act_mb, NUM_ACTIONS as i64],
            1.0 / (NUM_ACTIONS as f64),
            (Kind::Float, dev),
        );
        let a_pw = Tensor::ones([act_mb], (Kind::Float, dev));
        let a_ce_acc = Tensor::zeros([], (Kind::Float, dev));
        let a_ent_acc = Tensor::zeros([], (Kind::Float, dev));

        let a_snap = actor_opt.snapshot_state();
        let run_actor = || {
            // Actor distillation stays FP32/TF32 (~0.8s/iter) for exact CE/entropy gradients.
            let log_probs = net.forward_actor(&a_obs, &a_mask);
            let ce_elem = -(&a_pi * &log_probs)
                .where_scalarother(&a_mask, 0.0)
                .sum_dim_intlist([-1].as_slice(), false, Kind::Float);
            let pw_sum = a_pw.sum(Kind::Float).clamp_min(1.0e-6);
            let ce_loss = (&ce_elem * &a_pw).sum(Kind::Float) / &pw_sum;

            let probs = log_probs.exp();
            let entropy = -(&probs * &log_probs)
                .where_scalarother(&a_mask, 0.0)
                .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                .mean(Kind::Float);

            actor_opt.backward_step_graphed(&ce_loss, 0.5);

            tch::no_grad(|| {
                let _ = a_ce_acc.shallow_clone().g_add_(&ce_loss.detach());
                let _ = a_ent_acc.shallow_clone().g_add_(&entropy.detach());
            });
        };
        let actor_graph = CudaGraph::capture(dev_idx, pool, 3, run_actor, run_actor);
        actor_opt.restore_state_inplace(&a_snap);

        tch::no_grad(|| {
            let _ = c_vf_acc.shallow_clone().zero_();
            let _ = c_rbce_acc.shallow_clone().zero_();
            let _ = c_cbce_acc.shallow_clone().zero_();
            let _ = c_ndbce_acc.shallow_clone().zero_();
            let _ = a_ce_acc.shallow_clone().zero_();
            let _ = a_ent_acc.shallow_clone().zero_();
        });

        Self {
            ref_mb,
            c_obs,
            c_ret,
            c_yr,
            c_yc,
            c_ynd,
            c_vf_acc,
            c_rbce_acc,
            c_cbce_acc,
            c_ndbce_acc,
            critic_graph,
            act_mb,
            a_obs,
            a_mask,
            a_pi,
            a_pw,
            a_ce_acc,
            a_ent_acc,
            actor_graph,
        }
    }
}

fn eval_and_record_cliff(
    data: &GameData,
    gpu_eval: &mut Option<GpuEvalServer>,
    net: &PolicyValueNet,
    cliff_states: &[ChallengeState],
    out_dir: &Path,
) -> Result<()> {
    if cliff_states.is_empty() {
        return Ok(());
    }
    let cliff_sum = if let Some(srv) = gpu_eval.as_mut() {
        srv.serve_while(|client| {
            eval_cliff_snapshots_gpu(
                data,
                EvalBackend::Gpu(client),
                cliff_states,
                AgentMode::Policy,
                DISTILL_VAL_SEED,
            )
        })
    } else {
        eval_cliff_snapshots(
            data,
            Some(net),
            cliff_states,
            AgentMode::Policy,
            DISTILL_VAL_SEED,
        )
    };
    println!("  {}", format_cliff_summary(&cliff_sum));
    std::fs::write(
        out_dir.join("cliff_metrics.json"),
        serde_json::to_string_pretty(&cliff_sum)?,
    )?;
    Ok(())
}

#[inline]
fn weighted_crn_report_means(dv_loss_sum: f64, dv_abs_sum: f64, total_roots: usize) -> (f64, f64) {
    let denom = total_roots.max(1) as f64;
    (dv_loss_sum / denom, dv_abs_sum / denom)
}

fn compute_mc_critic_loss(
    net: &PolicyValueNet,
    b_obs: &Tensor,
    b_ret: &Tensor,
    b_yr: &Tensor,
    b_yc: &Tensor,
    b_ynd: &Tensor,
    bin_edges_t: &Tensor,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let (value_logits, round_logits, clear_logits, nd_logits) = net.forward_critic_logits(b_obs);
    let target_probs = hl_gauss_targets(b_ret, bin_edges_t);
    let value_loss = -(target_probs * value_logits.log_softmax(-1, Kind::Float))
        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
        .mean(Kind::Float);
    let rnd_loss = bce_with_logits_mean(&round_logits, b_yr);
    let clr_loss = bce_with_logits_mean(&clear_logits, b_yc);
    let nd_loss = cond_nd_bce_mean(&nd_logits, b_yc, b_ynd);
    let critic_loss = &value_loss + &rnd_loss + &clr_loss + &nd_loss;
    (critic_loss, value_loss, rnd_loss, clr_loss, nd_loss)
}

#[allow(clippy::too_many_arguments)]
fn crn_joint_step(
    net: &PolicyValueNet,
    critic_opt: &mut FlatAdamW,
    bin_edges_t: &Tensor,
    c_lr: f64,
    mc_obs: &Tensor,
    mc_ret: &Tensor,
    mc_yr: &Tensor,
    mc_yc: &Tensor,
    mc_ynd: &Tensor,
    crn: &CrnChunkTensors,
) -> (Tensor, Tensor) {
    let (mc_anchor_loss, _, _, _, _) =
        compute_mc_critic_loss(net, mc_obs, mc_ret, mc_yr, mc_yc, mc_ynd, bin_edges_t);

    let (value_logits, v_rounds, _, clear_logits, nd_logits) = net.forward_critic(&crn.post_obs);
    let alive_denom = crn.alive.sum(Kind::Float).clamp_min(1.0);
    let target_probs = hl_gauss_targets(&crn.post_ret, bin_edges_t);
    let crn_vf_loss = (-(target_probs * value_logits.log_softmax(-1, Kind::Float))
        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
        * &crn.alive)
        .sum(Kind::Float)
        / &alive_denom;
    let crn_clr_loss = (bce_with_logits_unreduced(&clear_logits, &crn.post_clr) * &crn.alive)
        .sum(Kind::Float)
        / &alive_denom;
    let crn_nd_loss = (cond_nd_bce_unreduced(&nd_logits, &crn.post_clr, &crn.post_nd) * &crn.alive)
        .sum(Kind::Float)
        / &alive_denom;

    let pred_v = (&crn.rc_gain + &crn.alive * &v_rounds)
        .view([crn.m_r, 2, crn.k])
        .mean_dim([-1].as_slice(), false, Kind::Float);
    let dv_pred = pred_v.select(1, 0) - pred_v.select(1, 1);
    let dv_err = &dv_pred - (&crn.bar_ret_a - &crn.bar_ret_b);
    let abs_err = dv_err.abs();
    let quad: Tensor = abs_err.le(2.0).to_kind(Kind::Float) * (0.25 * dv_err.square());
    let lin: Tensor = abs_err.gt(2.0).to_kind(Kind::Float) * (&abs_err - 1.0);
    let loss_per_root = quad + lin;
    let loss_dv = loss_per_root.mean(Kind::Float);

    let pc_alive: Tensor = &crn.alive * clear_logits.sigmoid();
    let pc_term: Tensor = (1.0 - &crn.alive) * &crn.term_clr;
    let pred_pc = (pc_alive + pc_term).view([crn.m_r, 2, crn.k]).mean_dim(
        [-1].as_slice(),
        false,
        Kind::Float,
    );
    let dpc_pred = pred_pc.select(1, 0) - pred_pc.select(1, 1);
    let loss_dpc = (&dpc_pred - (&crn.bar_clr_a - &crn.bar_clr_b))
        .square()
        .mean(Kind::Float);

    let pred_pnd = (&crn.nd_alive * (clear_logits.sigmoid() * nd_logits.sigmoid()) + &crn.term_nd)
        .view([crn.m_r, 2, crn.k])
        .mean_dim([-1].as_slice(), false, Kind::Float);
    let dpnd_pred = pred_pnd.select(1, 0) - pred_pnd.select(1, 1);
    let loss_dpnd = (&dpnd_pred - (&crn.bar_nd_a - &crn.bar_nd_b))
        .square()
        .mean(Kind::Float);

    let crn_post_loss = &crn_vf_loss + &crn_clr_loss + &crn_nd_loss;
    let crn_delta_loss = &loss_dv * 0.25 + &loss_dpc * 15.0 + &loss_dpnd * 8.0;
    let joint_loss = &mc_anchor_loss + (&crn_post_loss + &crn_delta_loss) * 0.5;
    critic_opt.backward_step(&joint_loss, c_lr, 0.5);

    (
        loss_per_root.sum(Kind::Float).detach(),
        abs_err.sum(Kind::Float).detach(),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_crn_root_chunk(
    net: &PolicyValueNet,
    critic_opt: &mut FlatAdamW,
    bin_edges_t: &Tensor,
    c_lr: f64,
    device: Device,
    mc_obs_t: &Tensor,
    mc_ret_t: &Tensor,
    mc_yr_t: &Tensor,
    mc_yc_t: &Tensor,
    mc_ynd_t: &Tensor,
    n_used: usize,
    crn_seeds: usize,
    crn: &CrnDeviceTensors,
    root_ids: &[i64],
    mc_perm: &[i64],
    mc_idx_buf: &mut Vec<i64>,
    mc_cursor: &mut usize,
) -> (Tensor, Tensor) {
    let mc_anchor_n = root_ids
        .len()
        .saturating_mul(2)
        .saturating_mul(crn_seeds)
        .clamp(256, 2048)
        .min(n_used);
    fill_cyclic_indices(mc_idx_buf, mc_perm, mc_cursor, mc_anchor_n);
    let mc_idx_t = Tensor::from_slice(mc_idx_buf).to_device(device);
    let mc_obs = mc_obs_t.index_select(0, &mc_idx_t);
    let mc_ret = mc_ret_t.index_select(0, &mc_idx_t);
    let mc_yr = mc_yr_t.index_select(0, &mc_idx_t);
    let mc_yc = mc_yc_t.index_select(0, &mc_idx_t);
    let mc_ynd = mc_ynd_t.index_select(0, &mc_idx_t);

    let root_idx_t = Tensor::from_slice(root_ids).to_device(device);
    let crn_chunk = crn.slice_roots(&root_idx_t);

    crn_joint_step(
        net,
        critic_opt,
        bin_edges_t,
        c_lr,
        &mc_obs,
        &mc_ret,
        &mc_yr,
        &mc_yc,
        &mc_ynd,
        &crn_chunk,
    )
}

/// Runs AlphaZero Policy+Value Iteration (PVI):
/// batched GPU/CPU episode collection + bust action-replay DAgger + Greedy/ES MC & CRN Critic refit,
/// stratified 3-pool actor updates with decayed DAgger weights and grouped `AdamW`.
fn maybe_update_distill_best(
    net: &PolicyValueNet,
    out_dir: &Path,
    summary: &crate::eval::EvalSummary,
    best_summary: &mut Option<crate::eval::EvalSummary>,
) -> Result<bool> {
    let better = summary.episodes > 0
        && best_summary
            .as_ref()
            .is_none_or(|b| is_better_eval(summary, b));
    if better {
        *best_summary = Some(summary.clone());
        net.save(&out_dir.join("best.ot"))?;
        write_metrics_json(&out_dir.join("best_metrics.json"), summary)?;
    }
    Ok(better)
}

pub fn run_distillation(data: &GameData, cfg: &DistillConfig, resume_path: &Path) -> Result<()> {
    validate_crn_config(cfg.crn_roots, cfg.crn_seeds)?;
    std::fs::create_dir_all(&cfg.out_dir)?;
    tch::manual_seed(cfg.seed as i64);
    let net = PolicyValueNet::load_from_path(resume_path, cfg.device, None)?;
    println!(
        "Loaded distillation checkpoint {} ({:?})",
        resume_path.display(),
        net.arch()
    );

    let mut bank = if let Some(ref p) = cfg.snapshot_bank_path {
        SnapshotBank::load_jsonl(p, data)?
    } else {
        SnapshotBank::new()
    };
    if bank.explore_random_len() < 128 {
        let seeded = generate_explore_random(
            data,
            128 - bank.explore_random_len(),
            cfg.seed ^ 0x61a9_7700,
        );
        for st in seeded {
            bank.push_explore(st);
        }
    }

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, ACTOR_WEIGHT_DECAY);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WEIGHT_DECAY);

    let mut rng = Rng::new(cfg.seed ^ 0x9e37_79b9_7f4a_7c15);
    let start = Instant::now();
    let total_epochs = (cfg.iters * cfg.epochs).max(1);
    let bin_edges_t = make_value_bin_edges(cfg.device);
    let mut global_epoch = 0usize;
    let mut dagger_pool = SampleBatch::default();

    let use_cuda_graphs = matches!(cfg.device, Device::Cuda(_)) && pukey_cuda::is_available();
    let refit_batch_target = if use_cuda_graphs {
        CRITIC_REFIT_BATCH_CUDA
    } else {
        CRITIC_REFIT_BATCH
    };
    let mut distill_graphs = match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => Some(DistillCudaGraphs::capture(
            dev_idx,
            refit_batch_target as i64,
            cfg.batch_size.max(2) as i64,
            &net,
            &bin_edges_t,
            &mut actor_opt,
            &mut critic_opt,
        )),
        _ => None,
    };
    let mut mc_pin_bufs = if use_cuda_graphs {
        Some([
            PinnedF32Buf::new(MC_UPLOAD_CHUNK * OBS_DIM),
            PinnedF32Buf::new(MC_UPLOAD_CHUNK * OBS_DIM),
        ])
    } else {
        None
    };
    let mut gpu_eval = match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => Some(GpuEvalServer::capture(
            dev_idx,
            &net,
            CaptureMode::ActorCritic,
        )),
        _ => None,
    };

    let (base_sum, _) = if let Some(ref mut srv) = gpu_eval {
        eval_greedy_policy_gpu(data, srv, cfg.eval_episodes, DISTILL_VAL_SEED, None)
    } else {
        eval_greedy_policy(
            data,
            EvalBackend::Cpu(&cpu_net_from_model(&net)),
            cfg.eval_episodes,
            DISTILL_VAL_SEED,
            None,
        )
    };
    let mut best_summary: Option<crate::eval::EvalSummary> = None;
    maybe_update_distill_best(&net, &cfg.out_dir, &base_sum, &mut best_summary)?;
    println!(
        "iter=0/{} baseline pol_clr={:5.1}% pol_nd={:5.1}%({}ok/{}st) pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} ev_r={:.2}",
        cfg.iters,
        base_sum.clear_rate * 100.0,
        base_sum.zero_death_rate * 100.0,
        base_sum.episodes,
        base_sum.stalled,
        base_sum.mean_lp_remaining,
        base_sum.mean_turns_per_round,
        base_sum.mean_final_level,
        base_sum.mean_round,
    );
    eval_and_record_cliff(data, &mut gpu_eval, &net, &cfg.cliff_states, &cfg.out_dir)?;

    for iter in 0..cfg.iters {
        bank.advance_clock_and_expire(RECENT_CRISIS_TTL);
        let t_pol = Instant::now();
        let pol_seed = cfg.seed + (iter as u64) * 100_000;
        let sample_ordered_cap =
            |items: Vec<ChallengeState>, cap: usize, rng: &mut Rng| -> Vec<ChallengeState> {
                if items.len() <= cap {
                    return items;
                }
                let mut keep_idx: Vec<usize> = (0..items.len()).collect();
                for i in 0..cap {
                    let j = i + rng.gen_range(items.len() - i);
                    keep_idx.swap(i, j);
                }
                keep_idx.truncate(cap);
                keep_idx.sort_unstable();
                let mut kept = Vec::with_capacity(cap);
                let mut src_iter = items.into_iter().enumerate();
                for target in keep_idx {
                    for (idx, st) in src_iter.by_ref() {
                        if idx == target {
                            kept.push(st);
                            break;
                        }
                    }
                }
                kept
            };

        let pol_cpu_net = gpu_eval.is_none().then(|| cpu_net_from_model(&net));
        let bank_pol_eps = if !bank.is_empty() && cfg.policy_episodes >= 10 {
            cfg.policy_episodes / 5
        } else {
            0
        };
        let fresh_pol_eps = cfg.policy_episodes - bank_pol_eps;
        let bank_anchor_eps = if !bank.is_empty() && cfg.anchor_episodes >= 4 {
            cfg.anchor_episodes / 4
        } else {
            0
        };
        let bank_dagger_cap = if !bank.is_empty() && cfg.policy_episodes >= 10 {
            (cfg.policy_episodes / 2).min(MAX_HARVESTED_PER_ITER / 6)
        } else {
            0
        };
        let n_bank_needed = if bank.is_empty() {
            0
        } else {
            bank_pol_eps + bank_anchor_eps + bank_dagger_cap.saturating_sub(bank_pol_eps)
        };
        let perturbed_starts = if n_bank_needed > 0 {
            let base_states = bank.sample_bank_states(
                data,
                n_bank_needed,
                0.35,
                &mut rng,
                pol_seed ^ 0x4444_8888,
            );
            let perturb_seed = pol_seed ^ 0x61c8_8646_80b5_83eb;
            if let Some(ref mut srv) = gpu_eval {
                perturb_bank_states_gpu(data, srv, &base_states, perturb_seed)
            } else {
                perturb_bank_states_batched(
                    data,
                    EvalBackend::Cpu(pol_cpu_net.as_ref().unwrap()),
                    &base_states,
                    perturb_seed,
                )
            }
        } else {
            Vec::new()
        };
        let bank_pol_end = bank_pol_eps.min(perturbed_starts.len());
        let bank_anchor_end = (bank_pol_end + bank_anchor_eps).min(perturbed_starts.len());
        let bank_pol_states: Vec<ChallengeState> = perturbed_starts[..bank_pol_end]
            .iter()
            .map(|p| p.state.clone())
            .collect();
        let bank_anchor_starts: Vec<(ChallengeState, u64)> = perturbed_starts
            [bank_pol_end..bank_anchor_end]
            .iter()
            .map(|p| (p.state.clone(), p.seed))
            .collect();
        let bank_dagger_roots: Vec<ChallengeState> = perturbed_starts[..bank_pol_end]
            .iter()
            .chain(perturbed_starts[bank_anchor_end..].iter())
            .filter(|p| p.has_choice && !crate::eval::is_rollout_stopped(&p.state))
            .map(|p| p.state.clone())
            .collect();

        let max_cand_pool = if cfg.crn_roots > 0 {
            cfg.crn_roots.saturating_mul(24).clamp(1024, 4096)
        } else {
            0
        };
        let collected = if let Some(ref mut srv) = gpu_eval {
            collect_policy_episodes_gpu(
                data,
                srv,
                fresh_pol_eps,
                &bank_pol_states,
                pol_seed,
                max_cand_pool,
            )
        } else {
            collect_policy_episodes_batched(
                data,
                EvalBackend::Cpu(pol_cpu_net.as_ref().unwrap()),
                fresh_pol_eps,
                &bank_pol_states,
                pol_seed,
                max_cand_pool,
            )
        };
        let mc_data = collected.mc;
        let pol_col_clr = collected.pol_col_clr;
        let pol_col_nd = collected.pol_col_nd;
        let pol_col_done = collected.pol_col_done;
        let pol_col_stalled = collected.pol_col_stalled;
        let explore_eps = collected.explore_eps;
        let mut shop_harvested = Vec::new();
        let mut combat_harvested = Vec::new();
        for st in collected.harvested {
            if st.phase == Phase::SoulShop {
                shop_harvested.push(st);
            } else {
                combat_harvested.push(st);
            }
        }
        let bank_dagger = sample_ordered_cap(bank_dagger_roots, bank_dagger_cap, &mut rng);
        let rem_cap = MAX_HARVESTED_PER_ITER.saturating_sub(bank_dagger.len());
        let shop_harvested = sample_ordered_cap(shop_harvested, rem_cap, &mut rng);
        let combat_cap = rem_cap.saturating_sub(shop_harvested.len());
        let mut harvested = sample_ordered_cap(combat_harvested, combat_cap, &mut rng);
        harvested.extend(shop_harvested);
        harvested.extend(bank_dagger);

        for st in collected.bank_crisis {
            bank.push_crisis(st);
        }
        for st in collected.bank_rewinds {
            bank.push_milestone(st, SnapshotSource::MilestoneRewind);
        }
        for st in collected.bank_survivals {
            bank.push_milestone(st, SnapshotSource::MilestoneSurvival);
        }
        let dt_pol = t_pol.elapsed().as_secs_f64();

        let mut dt_crn = 0.0f64;
        let (crn_dev, crn_mean_abs_dg) = if cfg.crn_roots > 0 && !collected.crn_cands.is_empty() {
            let t_crn_roll = Instant::now();
            let roots = select_crn_roots(
                collected.crn_cands,
                cfg.crn_roots,
                &mut gpu_eval,
                pol_cpu_net.as_ref(),
                &mut rng,
            );
            let crn_batch = if let Some(ref mut srv) = gpu_eval {
                collect_crn_twins_gpu(data, srv, &roots, cfg.crn_seeds, cfg.seed, iter)
            } else {
                collect_crn_twins_batched(
                    data,
                    EvalBackend::Cpu(pol_cpu_net.as_ref().unwrap()),
                    &roots,
                    cfg.crn_seeds,
                    cfg.seed,
                    iter,
                )
            };
            let dg = crn_batch.mean_abs_dg;
            let dev_t = (crn_batch.n_roots > 0).then(|| crn_batch.to_device(cfg.device));
            dt_crn += t_crn_roll.elapsed().as_secs_f64();
            (dev_t, dg)
        } else {
            (None, 0.0)
        };

        let cliff_round = mc_data.p75_fail_round();

        // Policy Evaluation BEFORE Policy Improvement: refit the separate critic VarStore on
        // fresh Greedy + Exploring-Start MC targets (`v_rounds`, `v_round`, `p_clear`, `p_nd`),
        // followed by anchored CRN sibling contrast (`ΔV`) updates per epoch.
        let t_ref = Instant::now();
        let mut last_vf = 0.0f64;
        let mut last_rbce = 0.0f64;
        let mut last_cbce = 0.0f64;
        let mut last_ndbce = 0.0f64;
        let mut last_dv_err = 0.0f64;
        let mut last_dv_loss = 0.0f64;
        let n_crn_roots = crn_dev.as_ref().map_or(0, |d| d.n_roots);
        let n_mc = mc_data.len();
        if n_mc > 0 {
            let c_prog = (iter as f64) / (cfg.iters.max(1) as f64);
            let c_cos = 0.5 * (1.0 + (std::f64::consts::PI * c_prog.clamp(0.0, 1.0)).cos());
            // Base LR assumes batch 2048 (`2x` vs original 512); scale by `sqrt(2)` at batch 4096.
            let lr_scale = if refit_batch_target == CRITIC_REFIT_BATCH_CUDA {
                SQRT_2
            } else {
                1.0
            };
            let c_lr = (cfg.lr * 0.1 + (cfg.lr - cfg.lr * 0.1) * c_cos) * lr_scale;

            let McDataset {
                obs_chunks: mc_obs_chunks,
                obs_loc: mc_obs_loc,
                ret: mc_ret,
                round_win: mc_yr,
                run_clear: mc_yc,
                run_nd: mc_ynd,
                round: mc_round,
                bust_round_counts,
                fail_rounds,
            } = mc_data;

            let mut fail_round_counts = [0usize; 100];
            for fr in fail_rounds {
                if fr < fail_round_counts.len() {
                    fail_round_counts[fr] += 1;
                }
            }

            let mut round_slots: Vec<Vec<usize>> = vec![Vec::new(); 100];
            for (idx, &r) in mc_round.iter().enumerate() {
                round_slots[(r as usize).min(99)].push(idx);
            }
            let mut active_rounds: Vec<(usize, Vec<usize>)> = round_slots
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .collect();
            let round_targets = compute_critic_refit_round_targets(
                &active_rounds,
                &fail_round_counts,
                &bust_round_counts,
            );

            // Build all early-prioritized epoch index schedules on CPU first, then upload ONLY
            // the unique referenced rows to GPU (cuts PCIe H2D transfer and avoids OOM spikes).
            let mut all_epoch_raw: Vec<Vec<usize>> = Vec::with_capacity(CRITIC_REFIT_EPOCHS);
            let mut remap = vec![u32::MAX; n_mc];
            let mut unique_rows: Vec<usize> = Vec::new();
            for _ in 0..CRITIC_REFIT_EPOCHS {
                let ep_idx =
                    build_critic_refit_epoch_indices(&mut active_rounds, &round_targets, &mut rng);
                for &orig in &ep_idx {
                    if remap[orig] == u32::MAX {
                        remap[orig] = unique_rows.len() as u32;
                        unique_rows.push(orig);
                    }
                }
                all_epoch_raw.push(ep_idx);
            }

            let n_used = unique_rows.len();
            let used_ret: Vec<f32> = unique_rows.par_iter().map(|&orig| mc_ret[orig]).collect();
            let used_yr: Vec<f32> = unique_rows.par_iter().map(|&orig| mc_yr[orig]).collect();
            let used_yc: Vec<f32> = unique_rows.par_iter().map(|&orig| mc_yc[orig]).collect();
            let used_ynd: Vec<f32> = unique_rows.par_iter().map(|&orig| mc_ynd[orig]).collect();
            let mc_ret_t = Tensor::from_slice(&used_ret).to_device(cfg.device);
            let mc_yr_t = Tensor::from_slice(&used_yr).to_device(cfg.device);
            let mc_yc_t = Tensor::from_slice(&used_yc).to_device(cfg.device);
            let mc_ynd_t = Tensor::from_slice(&used_ynd).to_device(cfg.device);
            drop(used_ret);
            drop(used_yr);
            drop(used_yc);
            drop(used_ynd);
            drop(mc_ret);
            drop(mc_yr);
            drop(mc_yc);
            drop(mc_ynd);
            drop(mc_round);

            // Parallel Rayon gather directly into persistent double-buffered pinned DMA chunks
            // (eliminates ~4 GB host copy, skips per-iter cudaHostAlloc, overlaps gather + H2D).
            let mc_obs_t =
                Tensor::empty([n_used as i64, OBS_DIM as i64], (Kind::Float, cfg.device));
            if let Some(ref mut pin_bufs) = mc_pin_bufs {
                let mut cur = 0usize;
                let mut up_off = 0usize;
                while up_off < n_used {
                    let len = MC_UPLOAD_CHUNK.min(n_used - up_off);
                    let slice = &unique_rows[up_off..up_off + len];
                    // `as_mut_slice()` automatically synchronizes any in-flight DMA on `pin_bufs[cur]`.
                    pin_bufs[cur].as_mut_slice()[..len * OBS_DIM]
                        .par_chunks_mut(OBS_DIM)
                        .zip(slice.par_iter())
                        .for_each(|(dst, &orig)| {
                            let (ci, si) = mc_obs_loc[orig];
                            let s = si as usize;
                            dst.copy_from_slice(
                                &mc_obs_chunks[ci as usize][s * OBS_DIM..(s + 1) * OBS_DIM],
                            );
                        });
                    let dst_view = mc_obs_t.narrow(0, up_off as i64, len as i64);
                    pin_bufs[cur].copy_to_tensor_async(&dst_view, len * OBS_DIM);
                    cur ^= 1;
                    up_off += len;
                }
            } else {
                let mut chunk_obs = vec![0.0f32; MC_UPLOAD_CHUNK * OBS_DIM];
                let mut up_off = 0usize;
                while up_off < n_used {
                    let len = MC_UPLOAD_CHUNK.min(n_used - up_off);
                    let slice = &unique_rows[up_off..up_off + len];
                    chunk_obs[..len * OBS_DIM]
                        .par_chunks_mut(OBS_DIM)
                        .zip(slice.par_iter())
                        .for_each(|(dst, &orig)| {
                            let (ci, si) = mc_obs_loc[orig];
                            let s = si as usize;
                            dst.copy_from_slice(
                                &mc_obs_chunks[ci as usize][s * OBS_DIM..(s + 1) * OBS_DIM],
                            );
                        });
                    let chunk = Tensor::from_slice(&chunk_obs[..len * OBS_DIM])
                        .view([len as i64, OBS_DIM as i64]);
                    mc_obs_t.narrow(0, up_off as i64, len as i64).copy_(&chunk);
                    up_off += len;
                }
            }
            drop(mc_obs_chunks);
            drop(mc_obs_loc);

            let mb = refit_batch_target.min(n_used).max(1);
            let mut vf_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut rbce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut cbce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut ndbce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            if let Some(ref mut g) = distill_graphs {
                tch::no_grad(|| {
                    let _ = g.c_vf_acc.zero_();
                    let _ = g.c_rbce_acc.zero_();
                    let _ = g.c_cbce_acc.zero_();
                    let _ = g.c_ndbce_acc.zero_();
                });
            }
            let mut c_batches = 0usize;
            let total_refit_epochs = all_epoch_raw.len();
            let mut mc_perm: Vec<i64> = (0..n_used as i64).collect();
            let mut mc_idx_buf = Vec::new();
            let mut root_perm: Vec<usize> = (0..n_crn_roots).collect();
            let mut root_chunk_buf: Vec<i64> = Vec::with_capacity(CRN_ROOT_BATCH);
            let mut dv_loss_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut dv_err_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut crn_roots_reported = 0usize;

            for (ep_idx, ep_raw) in all_epoch_raw.into_iter().enumerate() {
                let epoch_indices: Vec<i64> =
                    ep_raw.par_iter().map(|&orig| remap[orig] as i64).collect();
                let perm_t = Tensor::from_slice(&epoch_indices).to_device(cfg.device);
                let n_ep = epoch_indices.len() as i64;
                let graph_ref_mb = distill_graphs
                    .as_ref()
                    .filter(|g| (mb as i64) == g.ref_mb)
                    .map(|g| g.ref_mb);

                if crn_dev.is_some() {
                    rng.shuffle(&mut root_perm);
                    rng.shuffle(&mut mc_perm);
                }
                let mut crn_cursor = 0usize;
                let mut mc_cursor = 0usize;
                let block_rows = if crn_dev.is_some() {
                    (CRN_INTERLEAVE_STRIDE as i64)
                        .saturating_mul(mb as i64)
                        .max(mb as i64)
                } else {
                    n_ep.max(1)
                };

                let mut block_start = 0i64;
                while block_start < n_ep {
                    let block_end = (block_start + block_rows).min(n_ep);
                    let block_full_steps = match graph_ref_mb {
                        Some(g_mb) => ((block_end - block_start) / g_mb) as usize,
                        None => 0,
                    };
                    let critic_sched = (block_full_steps > 0)
                        .then(|| critic_opt.build_step_schedule(&vec![c_lr; block_full_steps]));

                    let mut start_idx = block_start;
                    let mut step_idx = 0usize;
                    while start_idx < block_end {
                        let len = (mb as i64).min(block_end - start_idx);
                        let idx = perm_t.narrow(0, start_idx, len);
                        let b_obs = mc_obs_t.index_select(0, &idx);
                        let b_ret = mc_ret_t.index_select(0, &idx);
                        let b_yr = mc_yr_t.index_select(0, &idx);
                        let b_yc = mc_yc_t.index_select(0, &idx);
                        let b_ynd = mc_ynd_t.index_select(0, &idx);

                        if let Some(ref mut g) = distill_graphs
                            && len == g.ref_mb
                        {
                            let sched = critic_sched.as_ref().unwrap();
                            tch::no_grad(|| {
                                g.c_obs.copy_(&b_obs);
                                g.c_ret.copy_(&b_ret);
                                g.c_yr.copy_(&b_yr);
                                g.c_yc.copy_(&b_yc);
                                g.c_ynd.copy_(&b_ynd);
                            });
                            critic_opt.load_scheduled_step(sched, step_idx);
                            g.critic_graph.replay();
                            step_idx += 1;
                        } else {
                            let (critic_loss, value_loss, rnd_loss, clr_loss, nd_loss) =
                                compute_mc_critic_loss(
                                    &net,
                                    &b_obs,
                                    &b_ret,
                                    &b_yr,
                                    &b_yc,
                                    &b_ynd,
                                    &bin_edges_t,
                                );

                            critic_opt.backward_step(&critic_loss, c_lr, 0.5);

                            vf_acc += value_loss.detach();
                            rbce_acc += rnd_loss.detach();
                            cbce_acc += clr_loss.detach();
                            ndbce_acc += nd_loss.detach();
                        }
                        c_batches += 1;
                        start_idx += len;
                    }

                    if let Some(ref crn) = crn_dev {
                        let t_crn_step = Instant::now();
                        let take_r = CRN_ROOT_BATCH.min(n_crn_roots);
                        if take_r > 0 {
                            root_chunk_buf.clear();
                            for _ in 0..take_r {
                                if crn_cursor >= root_perm.len() {
                                    rng.shuffle(&mut root_perm);
                                    crn_cursor = 0;
                                }
                                root_chunk_buf.push(root_perm[crn_cursor] as i64);
                                crn_cursor += 1;
                            }
                            if mc_cursor + take_r * 2 * cfg.crn_seeds > mc_perm.len() {
                                rng.shuffle(&mut mc_perm);
                                mc_cursor = 0;
                            }
                            let _ = run_crn_root_chunk(
                                &net,
                                &mut critic_opt,
                                &bin_edges_t,
                                c_lr,
                                cfg.device,
                                &mc_obs_t,
                                &mc_ret_t,
                                &mc_yr_t,
                                &mc_yc_t,
                                &mc_ynd_t,
                                n_used,
                                cfg.crn_seeds,
                                crn,
                                &root_chunk_buf,
                                &mc_perm,
                                &mut mc_idx_buf,
                                &mut mc_cursor,
                            );
                        }
                        dt_crn += t_crn_step.elapsed().as_secs_f64();
                    }

                    block_start = block_end;
                }

                if let Some(ref crn) = crn_dev
                    && ep_idx + 1 == total_refit_epochs
                {
                    let t_crn_ep = Instant::now();
                    rng.shuffle(&mut root_perm);
                    rng.shuffle(&mut mc_perm);
                    mc_cursor = 0;

                    for chunk_roots in root_perm.chunks(CRN_ROOT_BATCH) {
                        root_chunk_buf.clear();
                        root_chunk_buf.extend(chunk_roots.iter().map(|&r| r as i64));
                        let (dv_loss_sum_t, dv_err_sum_t) = run_crn_root_chunk(
                            &net,
                            &mut critic_opt,
                            &bin_edges_t,
                            c_lr,
                            cfg.device,
                            &mc_obs_t,
                            &mc_ret_t,
                            &mc_yr_t,
                            &mc_yc_t,
                            &mc_ynd_t,
                            n_used,
                            cfg.crn_seeds,
                            crn,
                            &root_chunk_buf,
                            &mc_perm,
                            &mut mc_idx_buf,
                            &mut mc_cursor,
                        );
                        dv_loss_acc += dv_loss_sum_t;
                        dv_err_acc += dv_err_sum_t;
                        crn_roots_reported += chunk_roots.len();
                    }
                    dt_crn += t_crn_ep.elapsed().as_secs_f64();
                }
            }

            if let Some(ref g) = distill_graphs {
                vf_acc += &g.c_vf_acc;
                rbce_acc += &g.c_rbce_acc;
                cbce_acc += &g.c_cbce_acc;
                ndbce_acc += &g.c_ndbce_acc;
            }
            let cbf = c_batches.max(1) as f64;
            last_vf = f64::try_from(&vf_acc).unwrap_or(0.0) / cbf;
            last_rbce = f64::try_from(&rbce_acc).unwrap_or(0.0) / cbf;
            last_cbce = f64::try_from(&cbce_acc).unwrap_or(0.0) / cbf;
            last_ndbce = f64::try_from(&ndbce_acc).unwrap_or(0.0) / cbf;
            if crn_roots_reported > 0 {
                let dv_loss_sum = f64::try_from(&dv_loss_acc).unwrap_or(0.0);
                let dv_err_sum = f64::try_from(&dv_err_acc).unwrap_or(0.0);
                (last_dv_loss, last_dv_err) =
                    weighted_crn_report_means(dv_loss_sum, dv_err_sum, crn_roots_reported);
            }
        }
        let dt_ref = t_ref.elapsed().as_secs_f64();

        // Run Search Oracle backed by `GpuEvalServer` (80 oversubscribed CPU workers coalescing
        // into CUDA-Graph buckets on RTX 4090) or local `CpuNet` on macOS/CPU.
        let t_srch = Instant::now();

        struct LabeledCrisis {
            stats: PhaseStats,
            obs: [f32; OBS_DIM],
            mask: [bool; NUM_ACTIONS],
            pi: [f32; NUM_ACTIONS],
            pw: f32,
            round: u8,
            is_shop: bool,
            disagreed: bool,
        }

        let cliff_eps = match cliff_round {
            Some(cr) if cr < 99 && cfg.anchor_episodes > 0 => {
                (CLIFF_ROUND_BUDGET / cr.max(1)).min(MAX_CLIFF_ANCHOR_EPISODES)
            }
            _ => 0,
        };

        enum SearchTask<'a> {
            Anchor(u64),
            Cliff(u64),
            BankAnchor(&'a ChallengeState, u64),
            Dagger(&'a [ChallengeState]),
        }
        enum SearchOut {
            Anchor(AnchorEpisodeOut),
            Cliff(AnchorEpisodeOut),
            BankAnchor(AnchorEpisodeOut),
            Dagger(Vec<LabeledCrisis>, usize, usize),
        }

        let mut tasks: Vec<SearchTask<'_>> = Vec::with_capacity(
            cfg.anchor_episodes
                + cliff_eps
                + bank_anchor_starts.len()
                + harvested.len().div_ceil(DAGGER_TASK_CHUNK),
        );
        for ep in 0..cfg.anchor_episodes {
            tasks.push(SearchTask::Anchor(
                cfg.seed + 50_000 + (iter as u64) * 100_000 + ep as u64,
            ));
        }
        for ep in 0..cliff_eps {
            tasks.push(SearchTask::Cliff(
                cfg.seed + 75_000 + (iter as u64) * 100_000 + ep as u64,
            ));
        }
        for (st, seed) in &bank_anchor_starts {
            tasks.push(SearchTask::BankAnchor(st, *seed));
        }
        for chunk in harvested.chunks(DAGGER_TASK_CHUNK) {
            tasks.push(SearchTask::Dagger(chunk));
        }

        let run_search_phase = |backend: EvalBackend<'_>| -> Vec<(usize, SearchOut)> {
            let next_task = AtomicUsize::new(0);
            let n_workers = if backend.is_gpu() {
                80usize.min(tasks.len()).max(1)
            } else {
                rayon::current_num_threads().max(1).min(tasks.len().max(1))
            };
            let run_worker = || -> Vec<(usize, SearchOut)> {
                let _wg = backend.register_worker();
                let mut local = Vec::new();
                let mut leaf_cache = LeafCache::new();
                loop {
                    let t_idx = next_task.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= tasks.len() {
                        break;
                    }
                    let out = match tasks[t_idx] {
                        SearchTask::Anchor(ep_seed) => {
                            SearchOut::Anchor(collect_anchor_search_episode_from(
                                data,
                                backend,
                                ChallengeState::new(data, ep_seed),
                                ep_seed,
                                None,
                                cliff_round,
                                &mut leaf_cache,
                            ))
                        }
                        SearchTask::Cliff(ep_seed) => {
                            SearchOut::Cliff(collect_anchor_search_episode_from(
                                data,
                                backend,
                                ChallengeState::new(data, ep_seed),
                                ep_seed,
                                cliff_round,
                                cliff_round,
                                &mut leaf_cache,
                            ))
                        }
                        SearchTask::BankAnchor(st, ep_seed) => {
                            SearchOut::BankAnchor(collect_anchor_search_episode_from(
                                data,
                                backend,
                                st.clone(),
                                ep_seed,
                                None,
                                cliff_round,
                                &mut leaf_cache,
                            ))
                        }
                        SearchTask::Dagger(chunk) => {
                            let hits_before = leaf_cache.hits;
                            let total_before = leaf_cache.total;
                            let cn = chunk.len();
                            let mut chunk_obs = vec![0.0f32; cn * OBS_DIM];
                            let mut chunk_mask = vec![false; cn * NUM_ACTIONS];
                            let mut chunk_lp = vec![0.0f32; cn * NUM_ACTIONS];
                            for (i, hst) in chunk.iter().enumerate() {
                                hst.write_obs(data, &mut chunk_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                                hst.legal_action_mask(
                                    data,
                                    &mut chunk_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                                );
                            }
                            backend.infer_batch_actor_seq(
                                &chunk_obs,
                                &chunk_mask,
                                cn,
                                &mut chunk_lp,
                            );
                            let mut out = Vec::with_capacity(cn);
                            for (i, hst) in chunk.iter().enumerate() {
                                let mut o = [0.0f32; OBS_DIM];
                                let mut m = [false; NUM_ACTIONS];
                                let mut lp = [0.0f32; NUM_ACTIONS];
                                o.copy_from_slice(&chunk_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
                                m.copy_from_slice(
                                    &chunk_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                                );
                                lp.copy_from_slice(
                                    &chunk_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                                );
                                let dec = select_action_for_distill_precomputed(
                                    data,
                                    backend,
                                    hst,
                                    &o,
                                    &m,
                                    &lp,
                                    &mut leaf_cache,
                                );
                                let mut st = PhaseStats::default();
                                st.record(hst.phase, hst.lp, dec.disagreed);
                                let pw = if dec.disagreed { 6.0 } else { 1.5 };
                                out.push(LabeledCrisis {
                                    stats: st,
                                    obs: o,
                                    mask: m,
                                    pi: dec.pi,
                                    pw,
                                    round: hst.round.min(99) as u8,
                                    is_shop: hst.phase == Phase::SoulShop,
                                    disagreed: dec.disagreed,
                                });
                            }
                            SearchOut::Dagger(
                                out,
                                leaf_cache.hits - hits_before,
                                leaf_cache.total - total_before,
                            )
                        }
                    };
                    local.push((t_idx, out));
                }
                local
            };

            if backend.is_gpu() {
                std::thread::scope(|s| {
                    let handles: Vec<_> = (0..n_workers).map(|_| s.spawn(run_worker)).collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                })
            } else {
                (0..n_workers)
                    .into_par_iter()
                    .flat_map(|_| run_worker())
                    .collect()
            }
        };

        let mut indexed_outputs = if let Some(ref mut srv) = gpu_eval {
            srv.serve_while(|client| run_search_phase(EvalBackend::Gpu(client)))
        } else {
            let cpu_net = cpu_net_from_model(&net);
            run_search_phase(EvalBackend::Cpu(&cpu_net))
        };
        indexed_outputs.sort_unstable_by_key(|(idx, _)| *idx);
        let outputs: Vec<SearchOut> = indexed_outputs.into_iter().map(|(_, o)| o).collect();
        let dt_srch = t_srch.elapsed().as_secs_f64();

        let mut labeled = Vec::with_capacity(harvested.len());
        let mut anchor_res = Vec::with_capacity(cfg.anchor_episodes);
        let mut cliff_res = Vec::with_capacity(cliff_eps);
        let mut bank_anchor_res = Vec::with_capacity(bank_anchor_starts.len());
        let mut cache_hits = 0usize;
        let mut cache_total = 0usize;
        for out in outputs {
            match out {
                SearchOut::Anchor(a) => anchor_res.push(a),
                SearchOut::Cliff(c) => cliff_res.push(c),
                SearchOut::BankAnchor(b) => bank_anchor_res.push(b),
                SearchOut::Dagger(mut items, hits, tot) => {
                    labeled.append(&mut items);
                    cache_hits += hits;
                    cache_total += tot;
                }
            }
        }

        // Decay previous DAgger pool weights before merging fresh crisis states.
        for w in &mut dagger_pool.pw {
            *w *= DAGGER_POOL_DECAY;
        }
        let dagger_new = labeled.len();
        let mut dagger_dis = 0usize;
        let mut dag_stats = PhaseStats::default();
        for item in labeled {
            dag_stats.merge(&item.stats);
            if item.disagreed {
                dagger_dis += 1;
            }
            dagger_pool.push(
                &item.obs,
                &item.mask,
                &item.pi,
                item.pw,
                item.round,
                item.is_shop,
            );
        }
        dagger_pool.trim_oldest_to(MAX_DAGGER_POOL);
        let dag_dis_pct = (dagger_dis as f64) * 100.0 / (dagger_new.max(1) as f64);

        let anch_done = anchor_res.iter().filter(|r| r.completed).count();
        let anch_stalled = anchor_res.len() - anch_done;
        let (srch_clr, srch_nd) = if anch_done == 0 {
            (0.0, 0.0)
        } else {
            let d = anch_done as f64;
            (
                (anchor_res
                    .iter()
                    .filter(|r| r.completed && r.survived_clear)
                    .count() as f64)
                    * 100.0
                    / d,
                (anchor_res
                    .iter()
                    .filter(|r| r.completed && r.survived_zero_death)
                    .count() as f64)
                    * 100.0
                    / d,
            )
        };
        let cliff_done = cliff_res.iter().filter(|r| r.completed).count();
        let cliff_stalled = cliff_res.len() - cliff_done;
        let cliff_clr = if cliff_done == 0 {
            0.0
        } else {
            (cliff_res
                .iter()
                .filter(|r| r.completed && r.survived_clear)
                .count() as f64)
                * 100.0
                / (cliff_done as f64)
        };
        let bank_done = bank_anchor_res.iter().filter(|r| r.completed).count();
        let bank_stalled = bank_anchor_res.len() - bank_done;
        let (bank_srch_clr, bank_srch_nd) = if bank_done == 0 {
            (0.0, 0.0)
        } else {
            let d = bank_done as f64;
            (
                (bank_anchor_res
                    .iter()
                    .filter(|r| r.completed && r.survived_clear)
                    .count() as f64)
                    * 100.0
                    / d,
                (bank_anchor_res
                    .iter()
                    .filter(|r| r.completed && r.survived_zero_death)
                    .count() as f64)
                    * 100.0
                    / d,
            )
        };
        let bank_srch_n = bank_done;
        let mut anch_stats = PhaseStats::default();
        let mut anchor_batch = SampleBatch::default();
        let mut gate_skips = 0usize;
        let mut gate_rk_checked = 0usize;
        let mut gate_rk_disagreed = 0usize;
        for ep in anchor_res
            .into_iter()
            .chain(cliff_res)
            .chain(bank_anchor_res)
        {
            anch_stats.merge(&ep.stats);
            anchor_batch.extend(&ep.batch);
            cache_hits += ep.cache_hits;
            cache_total += ep.cache_total;
            gate_skips += ep.skipped_searches;
            gate_rk_checked += ep.gate_rk_checked;
            gate_rk_disagreed += ep.gate_rk_disagreed;
        }
        let cache_hit_pct = (cache_hits as f64) * 100.0 / (cache_total.max(1) as f64);

        // Stratified 3-pool actor updates (45% DAgger combat / 45% Round-Uniform Anchor combat /
        // 10% Round-Uniform Shop across DAgger+Anchor) on &net.actor_vs.
        let t_act = Instant::now();
        let n_dag = dagger_pool.len();
        let n_anc = anchor_batch.len();
        let mut last_ce = 0.0f64;
        let mut last_ent = 0.0f64;

        if n_dag + n_anc > 0 {
            let (all_obs, all_mask, all_pi, all_pw) = match (n_dag > 0, n_anc > 0) {
                (true, true) => {
                    let (do_, dm, dp, dw) = dagger_pool.to_device_tensors(cfg.device);
                    let (ao, am, ap, aw) = anchor_batch.to_device_tensors(cfg.device);
                    (
                        Tensor::cat(&[&do_, &ao], 0),
                        Tensor::cat(&[&dm, &am], 0),
                        Tensor::cat(&[&dp, &ap], 0),
                        Tensor::cat(&[&dw, &aw], 0),
                    )
                }
                (true, false) => dagger_pool.to_device_tensors(cfg.device),
                (false, true) => anchor_batch.to_device_tensors(cfg.device),
                (false, false) => unreachable!(),
            };
            let mut dag_combat_perm: Vec<i64> = Vec::with_capacity(n_dag);
            let mut anc_combat_pairs: Vec<(i64, u8)> = Vec::with_capacity(n_anc);
            let mut shop_pairs: Vec<(i64, u8)> = Vec::new();
            for i in 0..n_dag {
                if dagger_pool.is_shop[i] {
                    shop_pairs.push((i as i64, dagger_pool.round[i]));
                } else {
                    dag_combat_perm.push(i as i64);
                }
            }
            for i in 0..n_anc {
                let gidx = (n_dag + i) as i64;
                if anchor_batch.is_shop[i] {
                    shop_pairs.push((gidx, anchor_batch.round[i]));
                } else {
                    anc_combat_pairs.push((gidx, anchor_batch.round[i]));
                }
            }
            let n_dc = dag_combat_perm.len();
            let n_ac = anc_combat_pairs.len();
            let n_s = shop_pairs.len();

            let mb = cfg.batch_size.max(2);
            let steps_per_epoch = (n_dag + n_anc).div_ceil(mb).max(1);
            let (d_take, ac_take, s_take) = match (n_dc > 0, n_ac > 0, n_s > 0) {
                (true, true, true) => {
                    if mb >= 3 {
                        let st = (mb * 10 / 100).max(1).min(mb.saturating_sub(2));
                        let dt = (mb * 45 / 100).max(1).min(mb - st - 1);
                        let ct = mb - dt - st;
                        (dt, ct, st)
                    } else {
                        (1, 1, 0)
                    }
                }
                (true, true, false) => {
                    let dt = (mb / 2).max(1);
                    (dt, mb.saturating_sub(dt).max(1), 0)
                }
                (true, false, true) => {
                    let dt = (mb / 2).max(1);
                    (dt, 0, mb.saturating_sub(dt).max(1))
                }
                (false, true, true) => {
                    let st = (mb * 15 / 100).max(1).min(mb.saturating_sub(1));
                    (0, mb - st, st)
                }
                (true, false, false) => (mb.min(n_dc), 0, 0),
                (false, true, false) => (0, mb.min(n_ac), 0),
                (false, false, true) => (0, 0, mb.min(n_s)),
                (false, false, false) => unreachable!(),
            };
            let step_len = (d_take + ac_take + s_take) as i64;
            let mut d_step_buf = Vec::with_capacity(d_take);
            let mut ac_step_buf = Vec::with_capacity(ac_take);
            let mut s_step_buf = Vec::with_capacity(s_take);
            let mut step_idx_buf =
                Vec::with_capacity(steps_per_epoch * (d_take + ac_take + s_take));

            for _epoch in 0..cfg.epochs {
                let progress = (global_epoch as f64) / (total_epochs as f64);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress.clamp(0.0, 1.0)).cos());
                let cur_lr = cfg.lr * 0.1 + (cfg.lr - cfg.lr * 0.1) * cosine;
                global_epoch += 1;

                rng.shuffle(&mut dag_combat_perm);
                let ac_perm = build_round_stratified_indices(&anc_combat_pairs, &mut rng);
                let s_perm = if s_take > 0 {
                    build_round_stratified_indices(&shop_pairs, &mut rng)
                } else {
                    Vec::new()
                };
                let mut d_cur = 0usize;
                let mut ac_cur = 0usize;
                let mut s_cur = 0usize;

                step_idx_buf.clear();
                for _ in 0..steps_per_epoch {
                    if d_take > 0 {
                        fill_cyclic_indices(&mut d_step_buf, &dag_combat_perm, &mut d_cur, d_take);
                        step_idx_buf.extend_from_slice(&d_step_buf);
                    }
                    if ac_take > 0 {
                        fill_cyclic_indices(&mut ac_step_buf, &ac_perm, &mut ac_cur, ac_take);
                        step_idx_buf.extend_from_slice(&ac_step_buf);
                    }
                    if s_take > 0 {
                        fill_cyclic_indices(&mut s_step_buf, &s_perm, &mut s_cur, s_take);
                        step_idx_buf.extend_from_slice(&s_step_buf);
                    }
                }
                let epoch_idx_t = Tensor::from_slice(&step_idx_buf).to_device(cfg.device);

                let mut ce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
                let mut ent_acc = Tensor::zeros([], (Kind::Float, cfg.device));
                if let Some(ref mut g) = distill_graphs {
                    tch::no_grad(|| {
                        let _ = g.a_ce_acc.zero_();
                        let _ = g.a_ent_acc.zero_();
                    });
                }
                let mut batches = 0usize;

                let actor_sched = if let Some(ref g) = distill_graphs
                    && step_len == g.act_mb
                {
                    Some(actor_opt.build_step_schedule(&vec![cur_lr; steps_per_epoch]))
                } else {
                    None
                };

                for step in 0..steps_per_epoch {
                    let s_idx = epoch_idx_t.narrow(0, (step as i64) * step_len, step_len);
                    let b_obs = all_obs.index_select(0, &s_idx);
                    let b_mask = all_mask.index_select(0, &s_idx);
                    let b_pi = all_pi.index_select(0, &s_idx);
                    let b_pw = all_pw.index_select(0, &s_idx);

                    if let Some(ref mut g) = distill_graphs
                        && step_len == g.act_mb
                    {
                        let sched = actor_sched.as_ref().unwrap();
                        tch::no_grad(|| {
                            g.a_obs.copy_(&b_obs);
                            g.a_mask.copy_(&b_mask);
                            g.a_pi.copy_(&b_pi);
                            g.a_pw.copy_(&b_pw);
                        });
                        actor_opt.load_scheduled_step(sched, step);
                        g.actor_graph.replay();
                    } else {
                        let log_probs = net.forward_actor(&b_obs, &b_mask);
                        let ce_elem = -(&b_pi * &log_probs)
                            .where_scalarother(&b_mask, 0.0)
                            .sum_dim_intlist([-1].as_slice(), false, Kind::Float);
                        let pw_sum = b_pw.sum(Kind::Float).clamp_min(1.0e-6);
                        let ce_loss = (&ce_elem * &b_pw).sum(Kind::Float) / &pw_sum;

                        let probs = log_probs.exp();
                        let entropy = -(&probs * &log_probs)
                            .where_scalarother(&b_mask, 0.0)
                            .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                            .mean(Kind::Float);

                        actor_opt.backward_step(&ce_loss, cur_lr, 0.5);

                        ce_acc += ce_loss.detach();
                        ent_acc += entropy.detach();
                    }
                    batches += 1;
                }

                if let Some(ref g) = distill_graphs {
                    ce_acc += &g.a_ce_acc;
                    ent_acc += &g.a_ent_acc;
                }
                let bf = batches.max(1) as f64;
                last_ce = f64::try_from(&ce_acc).unwrap_or(0.0) / bf;
                last_ent = f64::try_from(&ent_acc).unwrap_or(0.0) / bf;
            }
        }
        let dt_act = t_act.elapsed().as_secs_f64();

        {
            let _ema = EmaSwapGuard::enter(&mut actor_opt, &mut critic_opt);
            let t_ev = Instant::now();
            let (summary, _) = if let Some(ref mut srv) = gpu_eval {
                eval_greedy_policy_gpu(data, srv, cfg.eval_episodes, DISTILL_VAL_SEED, None)
            } else {
                eval_greedy_policy(
                    data,
                    EvalBackend::Cpu(&cpu_net_from_model(&net)),
                    cfg.eval_episodes,
                    DISTILL_VAL_SEED,
                    None,
                )
            };
            let dt_ev = t_ev.elapsed().as_secs_f64();
            let crn_str = if n_crn_roots > 0 {
                format!(
                    "crn={n_crn_roots}(dG={crn_mean_abs_dg:.2} dV_err={last_dv_err:.2} dV_l={last_dv_loss:.3} t={dt_crn:.1}s)"
                )
            } else {
                "crn=0".to_string()
            };
            println!(
                "iter={}/{} col={:5.1}%/{:5.1}%({}ok/{}st) es={} bank_pol={} dag_new={:5} dag_pool={:6} dag_dis={:4.1}% srch={:5.1}%/{:5.1}%({}ok/{}st) bank_srch={:5.1}%/{:5.1}%({}ok/{}st) cliff=R{:2}({:5.1}%/{}ok/{}st) mc={:6} {} | pol_clr={:5.1}% pol_nd={:5.1}%({}ok/{}st) pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} | ce={:.4} ent={:.3} vf={:.3} r_bce={:.3} c_bce={:.3} nd_bce={:.3} elapsed={:.1}s [pol={:.1}s ref={:.1}s srch={:.1}s act={:.1}s ev={:.1}s cache={:.1}% skip={} gate_dis={}/{}]",
                iter + 1,
                cfg.iters,
                pol_col_clr,
                pol_col_nd,
                pol_col_done,
                pol_col_stalled,
                explore_eps,
                bank_pol_states.len(),
                dagger_new,
                dagger_pool.len(),
                dag_dis_pct,
                srch_clr,
                srch_nd,
                anch_done,
                anch_stalled,
                bank_srch_clr,
                bank_srch_nd,
                bank_srch_n,
                bank_stalled,
                cliff_round.unwrap_or(0),
                cliff_clr,
                cliff_done,
                cliff_stalled,
                n_mc,
                crn_str,
                summary.clear_rate * 100.0,
                summary.zero_death_rate * 100.0,
                summary.episodes,
                summary.stalled,
                summary.mean_lp_remaining,
                summary.mean_turns_per_round,
                summary.mean_final_level,
                last_ce,
                last_ent,
                last_vf,
                last_rbce,
                last_cbce,
                last_ndbce,
                start.elapsed().as_secs_f64(),
                dt_pol,
                dt_ref,
                dt_srch,
                dt_act,
                dt_ev,
                cache_hit_pct,
                gate_skips,
                gate_rk_disagreed,
                gate_rk_checked,
            );
            println!("{}", dag_stats.fmt_line("DAgger"));
            println!("{}", anch_stats.fmt_line("Anchor"));

            net.save(&cfg.out_dir.join("latest.ot"))?;
            maybe_update_distill_best(&net, &cfg.out_dir, &summary, &mut best_summary)?;
            eval_and_record_cliff(data, &mut gpu_eval, &net, &cfg.cliff_states, &cfg.out_dir)?;
        }

        if !bank.is_empty() {
            bank.save_jsonl(&cfg.out_dir.join("snapshot_bank.jsonl"))?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::belief::BoardBelief;

    #[test]
    fn crn_candidate_filter_skips_purely_symmetric_actions() {
        let data = GameData::load_default().unwrap();

        // (a) SelectGlass with 3 identical unopened glasses: all legal actions are symmetric.
        let mut sym_st = ChallengeState::new(&data, 101);
        sym_st.phase = Phase::SelectGlass;
        sym_st.glass_intact = [true; 3];
        sym_st.glass_opened = [false; 3];
        sym_st.glass_mult = [1; 3];
        sym_st.first_player_pick = None;
        let water = data.water_idx as u8;
        sym_st.glass_drinks = [water, water, water];
        sym_st.belief = BoardBelief::from_dealt([water, water, water]);

        let mut sym_obs = [0.0f32; OBS_DIM];
        let mut sym_mask = [false; NUM_ACTIONS];
        sym_st.write_obs(&data, &mut sym_obs);
        sym_st.legal_action_mask(&data, &mut sym_mask);
        let mut sym_lp = [-1.0e9f32; NUM_ACTIONS];
        let uniform_p = (1.0f32 / 3.0).ln();
        for slot in 24..=26 {
            assert!(sym_mask[slot]);
            sym_lp[slot] = uniform_p;
        }
        assert!(build_crn_candidate(&sym_st, &sym_obs, &sym_mask, &sym_lp, 12345, 0, 0).is_none());

        // (b) BoardReroll (Accept vs Reroll) has two non-symmetric legal actions.
        let asym_st = ChallengeState::new(&data, 202);
        assert_eq!(asym_st.phase, Phase::BoardReroll);
        let mut asym_obs = [0.0f32; OBS_DIM];
        let mut asym_mask = [false; NUM_ACTIONS];
        asym_st.write_obs(&data, &mut asym_obs);
        asym_st.legal_action_mask(&data, &mut asym_mask);
        let mut asym_lp = [-1.0e9f32; NUM_ACTIONS];
        let accept = Action::AcceptBoard.to_index();
        let reroll = Action::RerollBoard.to_index();
        assert!(asym_mask[accept] && asym_mask[reroll]);
        asym_lp[accept] = 0.7f32.ln();
        asym_lp[reroll] = 0.3f32.ln();

        let cand = build_crn_candidate(&asym_st, &asym_obs, &asym_mask, &asym_lp, 99_991, 0, 0)
            .expect("BoardReroll has non-symmetric alternatives");
        assert_eq!(cand.a_greedy, accept);
        assert_ne!(cand.a_alt, cand.a_greedy);
        let equiv = symmetric_equiv_actions(&asym_st, &asym_mask, cand.a_greedy);
        assert!(!equiv.contains(&cand.a_alt));

        let w = crn_uncertainty_weight(0.4, 0.2, cand.h_norm);
        let mut rng = Rng::new(777);
        let g = crn_gumbel_key(w, &mut rng);
        assert!(w.is_finite() && w > 0.0);
        assert!(g.is_finite());
    }

    #[test]
    fn crn_contrast_step_produces_finite_grads_and_reduces_dv_error() {
        let data = GameData::load_default().unwrap();
        tch::manual_seed(123);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WEIGHT_DECAY);
        let bin_edges_t = make_value_bin_edges(Device::Cpu);

        let m_r = 4usize;
        let k = 4usize;
        let total = m_r * 2 * k;
        let mc_anchor_n = 16usize;

        let mut post_obs = vec![0.0f32; total * OBS_DIM];
        let mut post_ret = vec![0.0f32; total];
        let mut post_clr = vec![0.0f32; total];
        let mut post_nd = vec![0.0f32; total];
        let rc_gain = vec![0.0f32; total];
        let alive = vec![1.0f32; total];
        let nd_alive = vec![1.0f32; total];
        let term_clr = vec![0.0f32; total];
        let term_nd = vec![0.0f32; total];
        let bar_ret_a = vec![12.0f32, 3.0, 15.0, 1.0];
        let bar_ret_b = vec![2.0f32, 9.0, 4.0, 7.0];
        let bar_clr_a = vec![0.8f32, 0.2, 0.9, 0.1];
        let bar_clr_b = vec![0.2f32, 0.7, 0.3, 0.6];
        let bar_nd_a = vec![0.6f32, 0.1, 0.7, 0.05];
        let bar_nd_b = vec![0.1f32, 0.5, 0.2, 0.4];

        for r in 0..m_r {
            let mut st_a = ChallengeState::new(&data, 1000 + r as u64);
            st_a.step(&data, Action::AcceptBoard.to_index());
            let mut st_b = ChallengeState::new(&data, 2000 + r as u64);
            st_b.step(&data, Action::RerollBoard.to_index());
            for branch in 0..2 {
                let st = if branch == 0 { &st_a } else { &st_b };
                let ret_val = if branch == 0 {
                    bar_ret_a[r]
                } else {
                    bar_ret_b[r]
                };
                let clr_val = if branch == 0 {
                    bar_clr_a[r]
                } else {
                    bar_clr_b[r]
                };
                let nd_val = if branch == 0 {
                    bar_nd_a[r]
                } else {
                    bar_nd_b[r]
                };
                for j in 0..k {
                    let row = (r * 2 + branch) * k + j;
                    st.write_obs(&data, &mut post_obs[row * OBS_DIM..(row + 1) * OBS_DIM]);
                    post_ret[row] = ret_val;
                    post_clr[row] = clr_val;
                    post_nd[row] = nd_val;
                }
            }
        }

        let crn_batch = CrnBatch {
            n_roots: m_r,
            crn_seeds: k,
            post_obs,
            post_ret,
            post_clr,
            post_nd,
            rc_gain,
            alive,
            nd_alive,
            term_clr,
            term_nd,
            bar_ret_a,
            bar_ret_b,
            bar_clr_a,
            bar_clr_b,
            bar_nd_a,
            bar_nd_b,
            mean_abs_dg: 0.0,
        };
        let crn_dev = crn_batch.to_device(Device::Cpu);
        let root_idx_t = Tensor::from_slice(&[0i64, 1, 2, 3]);
        let crn_chunk = crn_dev.slice_roots(&root_idx_t);

        let mut mc_obs_raw = vec![0.0f32; mc_anchor_n * OBS_DIM];
        for i in 0..mc_anchor_n {
            let st = ChallengeState::new(&data, 5000 + i as u64);
            st.write_obs(&data, &mut mc_obs_raw[i * OBS_DIM..(i + 1) * OBS_DIM]);
        }
        let mc_obs = Tensor::from_slice(&mc_obs_raw).view([mc_anchor_n as i64, OBS_DIM as i64]);
        let mc_ret = Tensor::full([mc_anchor_n as i64], 5.0, (Kind::Float, Device::Cpu));
        let mc_yr = Tensor::full([mc_anchor_n as i64], 0.5, (Kind::Float, Device::Cpu));
        let mc_yc = Tensor::full([mc_anchor_n as i64], 0.3, (Kind::Float, Device::Cpu));
        let mc_ynd = Tensor::full([mc_anchor_n as i64], 0.2, (Kind::Float, Device::Cpu));

        let mut losses = Vec::with_capacity(5);
        let mut errs = Vec::with_capacity(5);
        for _ in 0..5 {
            let (loss_dv, dv_err) = crn_joint_step(
                &net,
                &mut critic_opt,
                &bin_edges_t,
                5.0e-4,
                &mc_obs,
                &mc_ret,
                &mc_yr,
                &mc_yc,
                &mc_ynd,
                &crn_chunk,
            );
            losses.push(f64::try_from(&loss_dv).unwrap());
            errs.push(f64::try_from(&dv_err).unwrap());
        }

        let vars = net.critic_vs.variables_.lock().unwrap();
        for (name, tensor) in &vars.named_variables {
            assert!(
                bool::try_from(&tensor.isfinite().all()).unwrap(),
                "critic parameter {name} became non-finite"
            );
        }
        drop(vars);

        assert!(
            losses[4] < losses[0],
            "expected CRN loss_dv to decrease over 5 steps: {losses:?}"
        );
        assert!(
            errs[4] < errs[0],
            "expected CRN |dV - dG| error to decrease over 5 steps: {errs:?}"
        );
    }

    #[test]
    fn bce_with_logits_gradient_at_zero_matches_half_minus_target() {
        for &(target, expected_grad) in &[(1.0f32, -0.5f32), (0.0f32, 0.5f32)] {
            let logits_mean = Tensor::from_slice(&[0.0f32]).set_requires_grad(true);
            let tgt = Tensor::from_slice(&[target]);
            let loss_mean = bce_with_logits_mean(&logits_mean, &tgt);
            loss_mean.backward();
            let grad_mean = f32::try_from(&logits_mean.grad()).unwrap();
            assert!(
                (grad_mean - expected_grad).abs() < 1e-6,
                "mean target={target}: expected grad {expected_grad}, got {grad_mean}"
            );

            let logits_unred = Tensor::from_slice(&[0.0f32]).set_requires_grad(true);
            let loss_unred = bce_with_logits_unreduced(&logits_unred, &tgt).sum(Kind::Float);
            loss_unred.backward();
            let grad_unred = f32::try_from(&logits_unred.grad()).unwrap();
            assert!(
                (grad_unred - expected_grad).abs() < 1e-6,
                "unreduced target={target}: expected grad {expected_grad}, got {grad_unred}"
            );
        }
    }

    #[test]
    fn bounded_cand_heap_keeps_smallest_keys_deterministically_across_merge_orders() {
        const STEP_SAMPLES: [usize; NUM_CRN_DEPTH_BUCKETS] = [0, 16, 48, 112, 240, 496, 1008, 2032];
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 314);
        let obs = [0.0f32; OBS_DIM];
        let synthetic: Vec<CrnCandidate> = (0usize..512)
            .map(|i| {
                // Include duplicate hash_keys to exercise tie-breaking on (ep_idx, step_count)
                // while spanning all 8 log-step depth buckets evenly.
                let hash_key = splitmix64_cand((i / 3) as u64 ^ 0x1234_5678_9abc_def0);
                CrnCandidate {
                    hash_key,
                    ep_idx: (i * 7) % 53,
                    step_count: STEP_SAMPLES[i % NUM_CRN_DEPTH_BUCKETS],
                    state: st.clone(),
                    obs,
                    a_greedy: 0,
                    a_alt: 1,
                    h_norm: 0.5,
                }
            })
            .collect();

        let mut forward_heap = BoundedCandHeap::new(32);
        for c in &synthetic {
            forward_heap.push(CrnCandidate {
                hash_key: c.hash_key,
                ep_idx: c.ep_idx,
                step_count: c.step_count,
                state: c.state.clone(),
                obs: c.obs,
                a_greedy: c.a_greedy,
                a_alt: c.a_alt,
                h_norm: c.h_norm,
            });
        }
        let forward = forward_heap.into_sorted_vec();
        assert_eq!(forward.len(), 32);
        for b in 0..NUM_CRN_DEPTH_BUCKETS {
            let count = forward
                .iter()
                .filter(|c| crn_depth_bucket(c.step_count) == b)
                .count();
            assert_eq!(count, 4, "bucket {b} expected exact capacity 4");
        }

        let mut rev_heap = BoundedCandHeap::new(32);
        for c in synthetic.iter().rev() {
            rev_heap.push(CrnCandidate {
                hash_key: c.hash_key,
                ep_idx: c.ep_idx,
                step_count: c.step_count,
                state: c.state.clone(),
                obs: c.obs,
                a_greedy: c.a_greedy,
                a_alt: c.a_alt,
                h_norm: c.h_norm,
            });
        }
        let reversed = rev_heap.into_sorted_vec();

        let build_worker_heaps = || {
            let mut heaps = [
                BoundedCandHeap::new(32),
                BoundedCandHeap::new(32),
                BoundedCandHeap::new(32),
                BoundedCandHeap::new(32),
            ];
            for (i, c) in synthetic.iter().enumerate() {
                let mut ep_vec = vec![CrnCandidate {
                    hash_key: c.hash_key,
                    ep_idx: c.ep_idx,
                    step_count: c.step_count,
                    state: c.state.clone(),
                    obs: c.obs,
                    a_greedy: c.a_greedy,
                    a_alt: c.a_alt,
                    h_norm: c.h_norm,
                }];
                heaps[(i / NUM_CRN_DEPTH_BUCKETS) % 4].drain_ep(&mut ep_vec);
                assert!(ep_vec.is_empty());
            }
            heaps
        };

        let mut merged_fwd_heap = BoundedCandHeap::new(32);
        for wh in build_worker_heaps().into_iter() {
            merged_fwd_heap.merge(wh);
        }
        let merged_fwd = merged_fwd_heap.into_sorted_vec();

        let mut merged_rev_heap = BoundedCandHeap::new(32);
        for wh in build_worker_heaps().into_iter().rev() {
            merged_rev_heap.merge(wh);
        }
        let merged_rev = merged_rev_heap.into_sorted_vec();

        let mut expected_keys: Vec<(u64, usize, usize)> = Vec::with_capacity(32);
        for b in 0..NUM_CRN_DEPTH_BUCKETS {
            let mut b_keys: Vec<(u64, usize, usize)> = synthetic
                .iter()
                .filter(|c| crn_depth_bucket(c.step_count) == b)
                .map(CrnCandidate::order_key)
                .collect();
            b_keys.sort_unstable();
            b_keys.truncate(BoundedCandHeap::bucket_cap(32, b));
            expected_keys.extend(b_keys);
        }
        expected_keys.sort_unstable();

        let forward_keys: Vec<(u64, usize, usize)> =
            forward.iter().map(CrnCandidate::order_key).collect();
        let reversed_keys: Vec<(u64, usize, usize)> =
            reversed.iter().map(CrnCandidate::order_key).collect();
        let merged_fwd_keys: Vec<(u64, usize, usize)> =
            merged_fwd.iter().map(CrnCandidate::order_key).collect();
        let merged_rev_keys: Vec<(u64, usize, usize)> =
            merged_rev.iter().map(CrnCandidate::order_key).collect();

        assert_eq!(forward_keys, expected_keys);
        assert_eq!(reversed_keys, expected_keys);
        assert_eq!(merged_fwd_keys, forward_keys);
        assert_eq!(merged_rev_keys, forward_keys);
    }

    #[test]
    fn crn_depth_stratification_preserves_early_buckets_under_late_flood() {
        const EARLY_STEPS: [usize; 8] = [0, 16, 24, 48, 64, 80, 96, 112];
        let data = GameData::load_default().unwrap();
        let mut ep = PolEpState::new_fresh(&data, 202, None);
        ep.st.write_obs(&data, &mut ep.step_obs);
        ep.st.legal_action_mask(&data, &mut ep.step_mask);
        ep.legal_count = ep.step_mask.iter().filter(|&&ok| ok).count();
        let mut lp = [-1.0e9f32; NUM_ACTIONS];
        lp[Action::AcceptBoard.to_index()] = 0.7f32.ln();
        lp[Action::RerollBoard.to_index()] = 0.3f32.ln();

        // Record early steps across buckets 0..=3 on PolEpState, then flood bucket 7.
        for &step in &EARLY_STEPS {
            ep.step_count = step;
            maybe_record_crn_candidate(&mut ep, 0, &lp);
        }
        assert_eq!(ep.crn_cands.len(), EARLY_STEPS.len());
        for i in 0usize..2_000 {
            ep.step_count = 2032 + i;
            maybe_record_crn_candidate(&mut ep, 0, &lp);
        }
        let ep_early_steps: Vec<usize> = ep
            .crn_cands
            .iter()
            .filter(|c| crn_depth_bucket(c.step_count) < 4)
            .map(|c| c.step_count)
            .collect();
        assert_eq!(ep_early_steps, EARLY_STEPS.to_vec());
        let ep_late_count = ep
            .crn_cands
            .iter()
            .filter(|c| crn_depth_bucket(c.step_count) == NUM_CRN_DEPTH_BUCKETS - 1)
            .count();
        assert_eq!(ep_late_count, CRN_CANDS_PER_EP_BUCKET);
        assert_eq!(
            ep.crn_cands.len(),
            EARLY_STEPS.len() + CRN_CANDS_PER_EP_BUCKET
        );

        // Flood BoundedCandHeap::new(64) with 32 early candidates (buckets 0..=3) and 2,000 late
        // candidates (step_count >= 2032 in bucket 7).
        let obs = ep.step_obs;
        let mut heap = BoundedCandHeap::new(64);
        for i in 0usize..32 {
            let step_count = EARLY_STEPS[i % EARLY_STEPS.len()];
            assert!(crn_depth_bucket(step_count) <= 3);
            heap.push(CrnCandidate {
                hash_key: splitmix64_cand(i as u64 ^ 0xfeed_face_cafe_babe),
                ep_idx: i / EARLY_STEPS.len(),
                step_count,
                state: ep.st.clone(),
                obs,
                a_greedy: Action::AcceptBoard.to_index(),
                a_alt: Action::RerollBoard.to_index(),
                h_norm: 0.5,
            });
        }
        for i in 0usize..2_000 {
            let step_count = 2032 + i;
            assert_eq!(crn_depth_bucket(step_count), 7);
            heap.push(CrnCandidate {
                hash_key: splitmix64_cand((10_000 + i) as u64),
                ep_idx: i % 16,
                step_count,
                state: ep.st.clone(),
                obs,
                a_greedy: Action::AcceptBoard.to_index(),
                a_alt: Action::RerollBoard.to_index(),
                h_norm: 0.5,
            });
        }
        let survivors = heap.into_sorted_vec();
        let count_in_bucket = |b: usize| -> usize {
            survivors
                .iter()
                .filter(|c| crn_depth_bucket(c.step_count) == b)
                .count()
        };
        assert_eq!(count_in_bucket(0), 4);
        assert_eq!(count_in_bucket(1), 8);
        assert_eq!(count_in_bucket(2), 8);
        assert_eq!(count_in_bucket(3), 4);
        assert_eq!(count_in_bucket(7), 8);
        assert_eq!(survivors.len(), 32);
    }

    #[test]
    fn crn_uncertainty_weight_and_gumbel_prioritize_uncertain_clear_states() {
        let w_mid = crn_uncertainty_weight(0.5, 0.5, 0.5);
        let w_uncertain = crn_uncertainty_weight(0.85, 0.5, 0.4);
        let w_safe_late = crn_uncertainty_weight(0.998, 0.85, 0.4);
        assert!(
            w_mid > 20.0 * w_safe_late,
            "expected w_mid={w_mid} >> w_safe_late={w_safe_late}"
        );
        assert!(
            w_uncertain > 10.0 * w_safe_late,
            "expected w_uncertain={w_uncertain} >> w_safe_late={w_safe_late}"
        );

        let expected_diff = 2.0 * (w_uncertain as f64 / w_safe_late as f64).ln();
        let mut rng_hi = Rng::new(42);
        let mut rng_lo = Rng::new(42);
        let exact_paired_diff =
            crn_gumbel_key(w_uncertain, &mut rng_hi) - crn_gumbel_key(w_safe_late, &mut rng_lo);
        assert!((exact_paired_diff - expected_diff).abs() < 1e-12);

        let n_samples = 20_000usize;
        let mut rng = Rng::new(1337);
        let mut sum_diff = 0.0f64;
        for _ in 0..n_samples {
            sum_diff +=
                crn_gumbel_key(w_uncertain, &mut rng) - crn_gumbel_key(w_safe_late, &mut rng);
        }
        let mean_diff = sum_diff / n_samples as f64;
        assert!(
            (mean_diff - expected_diff).abs() < 0.05,
            "expected E[d_gumbel] ~= {expected_diff}, got {mean_diff}"
        );

        let w0 = crn_uncertainty_weight(0.0, 0.0, 0.0);
        let w1 = crn_uncertainty_weight(0.0, 0.0, 0.4);
        assert!((w0 - 1.0e-6).abs() < 1e-12);
        assert!((w1 - 5.0e-6).abs() < 1e-12);
        let mut rng_a = Rng::new(77);
        let mut rng_b = Rng::new(77);
        let subfloor_diff = crn_gumbel_key(w1, &mut rng_b) - crn_gumbel_key(w0, &mut rng_a);
        assert!(
            (subfloor_diff - 2.0 * 5.0f64.ln()).abs() < 1e-5,
            "expected sub-1e-5 log gap 2*ln(5)={}, got {subfloor_diff}",
            2.0 * 5.0f64.ln()
        );

        let mut extreme_rng = Rng::new(999);
        for &(pc, pnd, h_norm) in &[
            (0.0f32, 0.0f32, 0.0f32),
            (1.0, 1.0, 1.0),
            (f32::NAN, 0.5, 0.5),
            (f32::INFINITY, 0.5, 0.5),
            (f32::NEG_INFINITY, 0.5, 0.5),
            (0.5, f32::NAN, 0.5),
            (0.5, f32::INFINITY, 0.5),
            (0.5, f32::NEG_INFINITY, 0.5),
            (0.5, 0.5, f32::NAN),
            (0.5, 0.5, f32::INFINITY),
            (0.5, 0.5, f32::NEG_INFINITY),
        ] {
            let w = crn_uncertainty_weight(pc, pnd, h_norm);
            assert!(
                w.is_finite() && w >= 1.0e-5f32 * 0.10f32,
                "invalid weight for ({pc}, {pnd}, {h_norm}): {w}"
            );
            let g = crn_gumbel_key(w, &mut extreme_rng);
            assert!(g.is_finite(), "non-finite gumbel key for w={w}: {g}");
        }
        for w in [0.0f32, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                crn_gumbel_key(w, &mut extreme_rng).is_finite(),
                "non-finite gumbel key for direct w={w}"
            );
        }
    }

    #[test]
    fn weighted_crn_report_means_weights_tail_chunks_by_root_count() {
        // 65 roots split [64, 1]: 64 zero-error roots and 1 root with error 10.0.
        let root_errs: Vec<f64> = (0..65).map(|i| if i == 64 { 10.0 } else { 0.0 }).collect();
        let mut sum_64_1 = 0.0f64;
        let mut roots_64_1 = 0usize;
        for chunk in root_errs.chunks(CRN_ROOT_BATCH) {
            sum_64_1 += chunk.iter().sum::<f64>();
            roots_64_1 += chunk.len();
        }
        assert_eq!(roots_64_1, 65);
        let (mean_loss_64_1, mean_err_64_1) =
            weighted_crn_report_means(sum_64_1, sum_64_1, roots_64_1);
        let expected = 10.0 / 65.0;
        assert!((mean_loss_64_1 - expected).abs() < 1e-12);
        assert!((mean_err_64_1 - expected).abs() < 1e-12);

        let mut sum_32_33 = 0.0f64;
        let mut roots_32_33 = 0usize;
        for chunk in [&root_errs[..32], &root_errs[32..]] {
            sum_32_33 += chunk.iter().sum::<f64>();
            roots_32_33 += chunk.len();
        }
        let (mean_loss_32_33, mean_err_32_33) =
            weighted_crn_report_means(sum_32_33, sum_32_33, roots_32_33);
        assert!((mean_loss_32_33 - expected).abs() < 1e-12);
        assert!((mean_err_32_33 - expected).abs() < 1e-12);
    }

    #[test]
    fn critic_refit_round_targets_prioritize_early_and_failure_rounds() {
        use std::collections::HashSet;

        let active: Vec<(usize, Vec<usize>)> = vec![
            (5, (0..600).collect()),
            (18, (600..1000).collect()),
            (60, (1000..1100).collect()),
            (85, (1100..1300).collect()),
        ];
        let mut fail_counts = [0usize; 100];
        let mut bust_counts = [0usize; 100];
        fail_counts[5] = 8;
        fail_counts[18] = 2;
        bust_counts[5] = 4;
        bust_counts[18] = 4;
        let targets = compute_critic_refit_round_targets(&active, &fail_counts, &bust_counts);
        assert_eq!(targets.len(), 4);
        // Late p25 across R60 (100) and R85 (200) is 100.
        // R5: base 3*100=300 + boost(100*(3.0*0.8 + 1.0*0.5)=290) = 590 (<= len 600)
        // R18: base 2*100=200 + boost(100*(3.0*0.2 + 1.0*0.5)=110) = 310 (<= len 400)
        // R60: base 100, R85: base 100
        assert_eq!(targets, vec![590, 310, 100, 100]);

        let mut active_mut = active.clone();
        let mut rng = Rng::new(4242);
        let ep_idx = build_critic_refit_epoch_indices(&mut active_mut, &targets, &mut rng);
        let unique: HashSet<usize> = ep_idx.iter().copied().collect();
        assert_eq!(ep_idx.len(), targets.iter().sum::<usize>());
        assert_eq!(unique.len(), ep_idx.len());
        assert_eq!(ep_idx.iter().filter(|&&i| i < 600).count(), 590);
        assert_eq!(
            ep_idx.iter().filter(|&&i| (600..1000).contains(&i)).count(),
            310
        );
        assert_eq!(
            ep_idx
                .iter()
                .filter(|&&i| (1000..1100).contains(&i))
                .count(),
            100
        );
        assert_eq!(
            ep_idx
                .iter()
                .filter(|&&i| (1100..1300).contains(&i))
                .count(),
            100
        );

        // Zero in-epoch duplication for scarce buckets and safe 0 for empty buckets.
        let scarce_and_empty: Vec<(usize, Vec<usize>)> = vec![
            (1, (0..50).collect()),
            (2, Vec::new()),
            (60, (100..200).collect()),
            (85, (200..400).collect()),
        ];
        let mut scarce_fails = [0usize; 100];
        let scarce_busts = [0usize; 100];
        scarce_fails[1] = 10;
        let scarce_targets =
            compute_critic_refit_round_targets(&scarce_and_empty, &scarce_fails, &scarce_busts);
        assert_eq!(scarce_targets, vec![50, 0, 100, 100]);

        let mut scarce_mut = scarce_and_empty.clone();
        let scarce_ep_idx =
            build_critic_refit_epoch_indices(&mut scarce_mut, &scarce_targets, &mut rng);
        let scarce_unique: HashSet<usize> = scarce_ep_idx.iter().copied().collect();
        assert_eq!(scarce_ep_idx.len(), scarce_targets.iter().sum::<usize>());
        assert_eq!(scarce_unique.len(), scarce_ep_idx.len());
        assert_eq!(scarce_ep_idx.iter().filter(|&&i| i < 50).count(), 50);
        assert_eq!(
            scarce_ep_idx
                .iter()
                .filter(|&&i| (100..200).contains(&i))
                .count(),
            100
        );
        assert_eq!(
            scarce_ep_idx
                .iter()
                .filter(|&&i| (200..400).contains(&i))
                .count(),
            100
        );

        // Bounded share boost with 99 active rounds (no `n_active` blowup).
        let many_capped: Vec<(usize, Vec<usize>)> =
            (1..=99).map(|r| (r, (0..1000).collect())).collect();
        let mut many_fails = [0usize; 100];
        let mut many_busts = [0usize; 100];
        many_fails[9] = 35;
        many_fails[50] = 65;
        many_busts[9] = 20;
        many_busts[50] = 80;
        let t_capped = compute_critic_refit_round_targets(&many_capped, &many_fails, &many_busts);
        assert_eq!(t_capped[8], 1000);

        let many_large_r9: Vec<(usize, Vec<usize>)> = (1..=99)
            .map(|r| (r, (0..if r == 9 { 10_000 } else { 1000 }).collect()))
            .collect();
        let t_large = compute_critic_refit_round_targets(&many_large_r9, &many_fails, &many_busts);
        // base_cap=1000 -> R9: 3*1000 + round(1000*(3.0*0.35 + 1.0*0.20)) = 4250 (<= 7 * base_cap).
        assert_eq!(t_large[8], 4250);
        assert!(t_large[8] <= 7 * 1000);
    }

    #[test]
    fn actor_round_stratified_indices_prioritize_early_rounds() {
        let mut pairs = Vec::new();
        for i in 0..50i64 {
            pairs.push((i, 5u8));
            pairs.push((100 + i, 18u8));
            pairs.push((200 + i, 60u8));
            pairs.push((300 + i, 85u8));
        }
        let mut rng = Rng::new(777);
        let idxs = build_round_stratified_indices(&pairs, &mut rng);
        let mut counts = [0usize; 4];
        for gidx in idxs {
            counts[(gidx / 100) as usize] += 1;
        }
        // base_cap from late rounds (50) -> R5=150 (3x), R18=100 (2x), R60=50, R85=50.
        assert_eq!(counts, [150, 100, 50, 50]);
    }

    #[test]
    fn crn_make_twin_ep_uses_distinct_rng_across_seeds_for_first_action() {
        use std::collections::HashSet;

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 2026);
        st.phase = Phase::BoardReroll;
        st.coins = 500;
        st.free_changes_left = 1;
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        st.write_obs(&data, &mut obs);
        st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::AcceptBoard.to_index()]);
        assert!(mask[Action::RerollBoard.to_index()]);

        let roots = [CrnCandidate {
            hash_key: 0,
            ep_idx: 0,
            step_count: 0,
            state: st.clone(),
            obs,
            a_greedy: Action::AcceptBoard.to_index(),
            a_alt: Action::RerollBoard.to_index(),
            h_norm: 0.5,
        }];
        let crn_seeds = 8usize;
        let base_seed = 9001u64;
        let iter = 3usize;
        let mut rng_states: Vec<Rng> = Vec::new();
        let mut boards = HashSet::new();

        for k in 0..crn_seeds {
            let twin_idx = crn_seeds + k; // branch = 1 -> RerollBoard
            let twin = make_crn_twin_ep(&data, &roots, crn_seeds, base_seed, iter, twin_idx);

            let seed_ik = splitmix64_cand(
                base_seed
                    ^ ((iter as u64)
                        .wrapping_add(1)
                        .wrapping_mul(0x517c_c1b7_2722_0a95))
                    ^ (k as u64),
            );
            let mut expected = st.clone();
            expected.rng = Rng::new(seed_ik);
            let mut clock = CrnClock::new(seed_ik);
            expected.step_crn(&data, Action::RerollBoard.to_index(), &mut clock);
            let mut exp_obs = [0.0f32; OBS_DIM];
            let mut exp_mask = [false; NUM_ACTIONS];
            fast_forward_crn_ep(
                &data,
                &mut expected,
                &mut clock,
                &mut exp_obs,
                &mut exp_mask,
            );

            assert_eq!(twin.st.glass_drinks, expected.glass_drinks);
            assert_eq!(twin.st.rng, expected.rng);
            assert_eq!(twin.st.reroll_count, expected.reroll_count);
            assert_eq!(twin.st.coins, expected.coins);

            if !rng_states.contains(&twin.st.rng) {
                rng_states.push(twin.st.rng);
            }
            boards.insert(twin.st.glass_drinks);
        }

        assert!(
            rng_states.len() > 1,
            "CRN first action must diverge st.rng across seeds"
        );
        assert!(
            boards.len() > 1,
            "CRN first reroll must produce distinct boards across seeds"
        );
    }

    #[test]
    fn perturbed_bank_episodes_feed_mc_crn_harvest_without_polluting_bank_or_clean_metrics() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu = cpu_net_from_model(&net);
        let normal_st = ChallengeState::new(&data, 505);
        let mouth = 0u8;
        let mut crisis_st = ChallengeState::new(&data, 506);
        crisis_st.phase = Phase::SelectGlass;
        crisis_st.player_alcohol = crisis_st.player_alcohol_max - 1;
        crisis_st.fam_alcohol = 0;
        crisis_st.glass_drinks = [mouth, mouth, mouth];
        crisis_st.glass_intact = [true, true, true];
        crisis_st.glass_opened = [false, false, false];
        crisis_st.glass_mult = [1, 1, 1];
        crisis_st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        crisis_st.validate(&data).expect("valid R1 crisis board");

        let out = collect_policy_episodes_batched(
            &data,
            EvalBackend::Cpu(&cpu),
            0,
            &[normal_st, crisis_st],
            9_000,
            64,
        );
        assert!(out.mc.len() > 0);
        assert!(out.bank_crisis.is_empty());
        assert!(out.bank_rewinds.is_empty());
        assert!(out.bank_survivals.is_empty());
        assert!(out.mc.fail_rounds.is_empty());
        assert_eq!(out.pol_col_clr, 0.0);
        assert_eq!(out.pol_col_nd, 0.0);
        assert_eq!(out.explore_eps, 0);
        assert!(
            !out.crn_cands.is_empty(),
            "expected PerturbedBank to produce CRN candidates"
        );
        assert!(
            !out.harvested.is_empty(),
            "expected PerturbedBank bust/crisis to harvest DAgger states"
        );
    }

    #[test]
    fn explore_fresh_post_perturb_bust_replays_from_perturbed_state() {
        let data = GameData::load_default().unwrap();
        let cool_act = Action::UseCoolOff.to_index();
        let mouth = 0u8;
        let mut ep = PolEpState::new_fresh(
            &data,
            1234,
            Some(ExplorePlan {
                target_round: 1,
                shop_only: false,
                skip_choices: 0,
                perturbed: false,
                post_steps: 0,
                rng_seed: 99,
            }),
        );
        let expected_pre_bust_alc = ep.st.player_alcohol_max - 1;
        ep.st.player_alcohol = expected_pre_bust_alc;
        ep.st.fam_alcohol = 0;
        ep.st.glass_drinks = [mouth, mouth, mouth];
        ep.st.glass_intact = [true, true, true];
        ep.st.glass_opened = [false, false, false];
        ep.st.glass_mult = [1, 1, 1];
        ep.st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        ep.st.validate(&data).expect("valid R1 board");

        fast_forward_pol_ep(&data, &mut ep, cool_act, 1);
        if let EpOrigin::ExploreFresh(plan) = &mut ep.origin {
            plan.perturbed = true;
        }
        step_pol_ep(
            &data,
            &mut ep,
            Action::AcceptBoard.to_index(),
            true,
            cool_act,
            1,
        );
        assert_eq!(ep.round_start_snap.phase, ep.st.phase);
        assert!(ep.round_actions.is_empty());
        assert!(ep.cur_win_shops.is_empty());
        assert!(ep.prev_win_shops.is_empty());

        // Advance post-perturbation turns without manually overwriting `round_start_snap`.
        fast_forward_pol_ep(&data, &mut ep, cool_act, 1);
        if ep.st.phase == Phase::TrickPhase {
            step_pol_ep(
                &data,
                &mut ep,
                Action::EndTrickPhase.to_index(),
                false,
                cool_act,
                1,
            );
            fast_forward_pol_ep(&data, &mut ep, cool_act, 1);
        }
        assert_eq!(ep.st.phase, Phase::SelectGlass);
        step_pol_ep(
            &data,
            &mut ep,
            Action::SelectGlass(0).to_index(),
            false,
            cool_act,
            1,
        );
        assert_eq!(ep.st.total_busts, 1);
        assert!(ep.st.is_terminal());
        assert!(
            !ep.harvested.is_empty(),
            "expected post-perturb bust harvest"
        );
        assert!(ep.harvested.iter().all(|s| s.round == 1));
        assert!(
            ep.harvested
                .iter()
                .all(|s| s.player_alcohol == expected_pre_bust_alc)
        );
        assert!(ep.harvested.iter().all(|s| s.validate(&data).is_ok()));

        let finalized = finalize_pol_episodes(vec![(0, ep)], Vec::new());
        assert!(finalized.mc.len() > 0);
        assert!(finalized.mc.ret.iter().all(|&v| v == 0.0));
        assert!(finalized.mc.round_win.iter().all(|&v| v == 0.0));
        assert!(finalized.mc.run_clear.iter().all(|&v| v == 0.0));
        assert!(finalized.mc.run_nd.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn bank_anchor_zero_death_counts_only_further_busts() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu = cpu_net_from_model(&net);
        let mouth = 0u8;
        let mut st = ChallengeState::new(&data, 909);
        let lvl = data.player_level(20);
        st.player_level = 20;
        st.max_lp = lvl.lp.clamp(0, 5);
        st.lp = st.max_lp - 1;
        st.total_busts = 1;
        st.base_player_alcohol_max = lvl.alcohol_max;
        st.hand_limit = lvl.hand_limit;
        st.recompute_player_alcohol_max(&data);
        st.round = 99;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(99);
        st.phase = Phase::SelectGlass;
        st.player_alcohol = 0;
        st.fam_alcohol = st.fam_alcohol_max - 1;
        st.glass_drinks = [mouth, mouth, mouth];
        st.glass_intact = [true, true, true];
        st.glass_opened = [false, false, false];
        st.glass_mult = [1, 1, 1];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st.first_player_pick = None;
        st.double_fist_remaining = 0;
        st.validate(&data).expect("valid Lv.20 R99 state");

        let mut cache = LeafCache::new();
        let out = collect_anchor_search_episode_from(
            &data,
            EvalBackend::Cpu(&cpu),
            st,
            909,
            None,
            None,
            &mut cache,
        );
        assert!(out.survived_clear);
        assert!(out.survived_zero_death);
    }

    #[test]
    fn maybe_update_distill_best_skips_zero_completed_and_tracks_stalled_counts() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let dir =
            std::env::temp_dir().join(format!("pukey_distill_best_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let stalled_sum = crate::eval::EvalSummary {
            agent: "policy".to_string(),
            episodes: 0,
            stalled: 3,
            mean_round: 0.0,
            median_round: 0.0,
            max_round: 0,
            clear_rate: 0.0,
            zero_death_rate: 0.0,
            mean_final_level: 0.0,
            mean_final_coins: 0.0,
            mean_lp_remaining: 0.0,
            mean_turns_per_round: 0.0,
            total_steps: 0,
            wall_secs: 0.0,
        };
        let valid_sum = crate::eval::EvalSummary {
            episodes: 2,
            stalled: 1,
            mean_round: 4.0,
            ..stalled_sum.clone()
        };
        let mut best: Option<crate::eval::EvalSummary> = None;
        assert!(!maybe_update_distill_best(&net, &dir, &stalled_sum, &mut best).unwrap());
        assert!(best.is_none());
        assert!(!dir.join("best.ot").exists());
        assert!(!dir.join("best_metrics.json").exists());

        assert!(maybe_update_distill_best(&net, &dir, &valid_sum, &mut best).unwrap());
        assert_eq!(best.as_ref().unwrap().episodes, 2);
        assert!(dir.join("best.ot").exists());
        assert!(dir.join("best_metrics.json").exists());
        let _ = std::fs::remove_dir_all(&dir);

        let mut done_ep = make_pol_ep(&data, 1, &[], 10, 0);
        done_ep.st.phase = Phase::Terminal { cleared: true };
        done_ep.cleared = true;
        let mut stalled_ep = make_pol_ep(&data, 2, &[], 10, 1);
        stalled_ep.st.turn_in_round = 80;
        let fin = finalize_pol_episodes(vec![(0, done_ep), (1, stalled_ep)], Vec::new());
        assert_eq!(fin.pol_col_done, 1);
        assert_eq!(fin.pol_col_stalled, 1);
        assert_eq!(fin.pol_col_clr, 100.0);
    }

    #[test]
    fn ema_swap_guard_saves_ema_and_preserves_online_weights() {
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let mut actor_opt = FlatAdamW::new(&net.actor_vs, ACTOR_WEIGHT_DECAY);
        let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WEIGHT_DECAY);

        let sample_name = net
            .actor_vs
            .variables()
            .keys()
            .find(|k| k.ends_with(".weight"))
            .expect("actor weight tensor")
            .clone();
        for _ in 0..2 {
            let actor_loss = net.actor_vs.variables()[&sample_name]
                .square()
                .mean(Kind::Float)
                * 10.0;
            actor_opt.backward_step(&actor_loss, 5.0e-2, 0.5);
            let critic_loss = net
                .critic_vs
                .variables()
                .values()
                .next()
                .unwrap()
                .square()
                .mean(Kind::Float)
                * 10.0;
            critic_opt.backward_step(&critic_loss, 5.0e-2, 0.5);
        }

        let online_sample = net.actor_vs.variables()[&sample_name].detach().copy();

        let dir = std::env::temp_dir().join(format!("pukey_ema_save_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let latest_path = dir.join("latest.ot");
        let ema_sample = {
            let _ema = EmaSwapGuard::enter(&mut actor_opt, &mut critic_opt);
            net.save(&latest_path).unwrap();
            net.actor_vs.variables()[&sample_name].detach().copy()
        };

        assert!((&online_sample - &ema_sample).abs().max().double_value(&[]) > 1.0e-5);
        let after_sample = net.actor_vs.variables()[&sample_name].detach().copy();
        assert!(
            (&after_sample - &online_sample)
                .abs()
                .max()
                .double_value(&[])
                == 0.0
        );

        let reloaded = PolicyValueNet::load_from_path(&latest_path, Device::Cpu, None).unwrap();
        let reloaded_sample = reloaded.actor_vs.variables()[&sample_name].detach().copy();
        assert!(
            (&reloaded_sample - &ema_sample)
                .abs()
                .max()
                .double_value(&[])
                == 0.0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
