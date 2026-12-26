use anyhow::{Result, bail};
use pukey_cuda::{
    AutocastBf16Guard, CudaEvent, CudaGraph, CudaStream, GraphPool, PinnedBoolBuf, PinnedF32Buf,
};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA, Rng};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::eval::{
    AgentMode, CliffEvalSummary, EvalSummary, eval_cliff_snapshots_gpu, eval_greedy_policy,
    eval_greedy_policy_gpu, format_cliff_summary, is_better_eval, write_metrics_json,
};
use crate::gpu_eval::{
    CRITIC_OUT_STRIDE, CaptureMode, EvalBackend, FULL_OUT_STRIDE, GpuEvalServer, MAX_GPU_BATCH,
};
use crate::model::{
    ModelArch, NUM_VALUE_BINS, PolicyValueNet, bce_with_logits_mean, cond_nd_bce_mean,
    cpu_net_from_model, hl_gauss_targets, make_value_bin_edges,
};
use crate::optim::{EmaSwapGuard, FlatAdamW};
use crate::snapshot_bank::{
    MIN_MILESTONE_REWIND_ROUND, RECENT_CRISIS_TTL, ResetPlan, SnapshotBank, SnapshotMode,
    SnapshotSource, generate_explore_random,
};

const TARGET_KL: f64 = 0.02;
const ROUND_HISTORY_CAP: usize = 16;
const EXPLORE_SEED_COUNT: usize = 256;
const BUST_WINDOW_CAP: usize = 256;
const MIN_BUSTS_FOR_CLIFF: usize = 16;
const MAX_PREFIX_TARGET_ROUND: usize = 85;
const PPO_VAL_SEED: u64 = 9_100_000;
const RESUME_CRITIC_WARMUP_UPDATES: usize = 3;
const MIN_PHASE_NORM_SAMPLES: usize = 32;
const MC_SAMPLE_STRIDE: usize = 16;
const EARLY_MC_MAX_ROUND: usize = 26;
const EARLY_MC_SAMPLE_STRIDE: usize = 4;
const ACTOR_WEIGHT_DECAY: f64 = 1.0e-4;
const CRITIC_WEIGHT_DECAY: f64 = 1.0e-2;
const MC_EP_RING_BATCH_MULT: usize = 8;
const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
const ROUND_TAIL_STRIDE: usize = 4;

#[inline]
const fn early_round_weight(round: usize) -> usize {
    match round {
        0..=10 => 4,
        11..=26 => 3,
        _ => 2,
    }
}

fn weighted_round_sample_indices(rounds: &[u8], take_n: usize, rng: &mut Rng) -> Vec<usize> {
    if rounds.is_empty() || take_n == 0 {
        return Vec::new();
    }
    let mut round_buckets: [Vec<usize>; 100] = std::array::from_fn(|_| Vec::new());
    for (i, &r) in rounds.iter().enumerate() {
        round_buckets[(r as usize).min(99)].push(i);
    }
    let mut cum_buckets: Vec<(usize, &Vec<usize>)> = Vec::with_capacity(100);
    let mut total_weight = 0usize;
    for (r, bucket) in round_buckets.iter().enumerate() {
        if !bucket.is_empty() {
            total_weight += early_round_weight(r);
            cum_buckets.push((total_weight, bucket));
        }
    }
    let mut idxs = Vec::with_capacity(take_n);
    for _ in 0..take_n {
        let u = rng.gen_range(total_weight);
        let b_idx = cum_buckets.partition_point(|&(cum, _)| cum <= u);
        let bucket = cum_buckets[b_idx].1;
        idxs.push(bucket[rng.gen_range(bucket.len())]);
    }
    idxs
}

fn copy_indexed_obs(ring_obs: &[f32], idxs: &[usize], dst_obs: &mut [f32]) {
    let take_n = idxs.len();
    dst_obs[..take_n * OBS_DIM]
        .par_chunks_mut(OBS_DIM)
        .zip(idxs.par_iter())
        .for_each(|(dst, &idx)| {
            dst.copy_from_slice(&ring_obs[idx * OBS_DIM..(idx + 1) * OBS_DIM]);
        });
}

fn gather_and_upload_obs(
    ring_obs: &[f32],
    idxs: &[usize],
    pin_opt: Option<&mut PinnedF32Buf>,
    gpu_opt: Option<&Tensor>,
    heap_opt: Option<&mut Vec<f32>>,
    dev: Device,
) -> (Tensor, bool) {
    let take_n = idxs.len();
    if let (Some(pin), Some(gpu)) = (pin_opt, gpu_opt) {
        copy_indexed_obs(ring_obs, idxs, pin.as_mut_slice());
        let dst_view = gpu.narrow(0, 0, take_n as i64);
        pin.copy_to_tensor_async(&dst_view, take_n * OBS_DIM);
        (dst_view, true)
    } else {
        let heap = heap_opt.expect("heap obs buffer required when CUDA DMA is disabled");
        copy_indexed_obs(ring_obs, idxs, heap.as_mut_slice());
        let t = Tensor::from_slice(&heap[..take_n * OBS_DIM])
            .view([take_n as i64, OBS_DIM as i64])
            .to_device(dev);
        (t, false)
    }
}
/// Unified Inner + Outer advantage blend weights applied uniformly across all 6 phases:
/// - `v_rounds` (`1.0`, undiscounted `gamma = 1.0`): expected remaining rounds cleared (`0..=99`)
/// - `v_round` (`INNER_ADV_COEF = 0.35`, resets at round boundary): low-variance 1-round combat & speed
/// - `p_clear` (`CLEAR_ADV_COEF = 0.50`, `gamma = 1.0`): R99 clear survival pressure
/// - `p_nd` (`ND_ADV_COEF = 0.25`, `gamma = 1.0`, resets on bust): non-saturated 99-round margin
const INNER_ADV_COEF: f32 = 0.35;
const CLEAR_ADV_COEF: f32 = 0.50;
const ND_ADV_COEF: f32 = 0.25;
const SURV_ADV_STD_FLOOR: f64 = 0.01;

pub struct TrainConfig {
    pub total_steps: usize,
    pub num_envs: usize,
    pub rollout_steps: usize,
    pub device: Device,
    pub lr: f64,
    pub gae_lambda: f32,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub clip_eps: f64,
    pub value_coef: f64,
    pub clear_coef: f64,
    pub ent_start: f64,
    pub ent_end: f64,
    pub eval_every_updates: usize,
    pub eval_episodes: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub snapshot_mode: SnapshotMode,
    pub snapshot_bank_path: Option<PathBuf>,
    pub cliff_states: Vec<ChallengeState>,
}

struct RolloutEnv {
    st: ChallengeState,
    crisis_entry_snap: ChallengeState,
    round_history: VecDeque<ChallengeState>,
    round_history_last_round: usize,
    in_win_shop: bool,
    snap_pushed: bool,
    is_fresh_ep: bool,
    prefix_target_round: Option<usize>,
    ep_mc_obs: Vec<f32>,
    ep_mc_rc: Vec<u8>,
    ep_mc_busts: Vec<u16>,
    ep_mc_round: Vec<u8>,
    ep_mc_step: usize,
    ep_rnd_obs: Vec<f32>,
    ep_rnd_turns: Vec<u16>,
    ep_rnd_round: Vec<u8>,
    ep_rnd_step: usize,
}

impl RolloutEnv {
    fn new(data: &GameData, seed: u64) -> Self {
        let st = ChallengeState::new(data, seed);
        Self {
            crisis_entry_snap: st.clone(),
            st,
            round_history: VecDeque::with_capacity(ROUND_HISTORY_CAP),
            round_history_last_round: 0,
            in_win_shop: false,
            snap_pushed: false,
            is_fresh_ep: true,
            prefix_target_round: None,
            ep_mc_obs: Vec::new(),
            ep_mc_rc: Vec::new(),
            ep_mc_busts: Vec::new(),
            ep_mc_round: Vec::new(),
            ep_mc_step: 0,
            ep_rnd_obs: Vec::new(),
            ep_rnd_turns: Vec::new(),
            ep_rnd_round: Vec::new(),
            ep_rnd_step: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        data: &GameData,
        rng: &mut Rng,
        next_seed: &mut u64,
        pending_twin: &mut Option<(ChallengeState, u64)>,
        snapshot_bank: &SnapshotBank,
        snapshot_mode: SnapshotMode,
        cliff_target: Option<usize>,
    ) {
        self.ep_mc_obs.clear();
        self.ep_mc_rc.clear();
        self.ep_mc_busts.clear();
        self.ep_mc_round.clear();
        self.ep_mc_step = 0;
        self.ep_rnd_obs.clear();
        self.ep_rnd_turns.clear();
        self.ep_rnd_round.clear();
        self.ep_rnd_step = 0;
        self.round_history.clear();
        self.round_history_last_round = 0;

        if let Some((twin, _shared_seed)) = pending_twin.take() {
            self.st = twin;
            self.is_fresh_ep = false;
            self.prefix_target_round = None;
        } else {
            *next_seed = next_seed.wrapping_add(1);
            let seed = *next_seed;
            match snapshot_bank.sample_reset(data, snapshot_mode, rng, seed, cliff_target) {
                ResetPlan::Fresh => {
                    self.st = ChallengeState::new(data, seed);
                    self.is_fresh_ep = true;
                    self.prefix_target_round = None;
                }
                ResetPlan::Prefix(target) => {
                    self.st = ChallengeState::new(data, seed);
                    self.is_fresh_ep = false;
                    self.prefix_target_round = Some(target);
                }
                ResetPlan::Snapshot(snap) => {
                    self.st = snap;
                    self.is_fresh_ep = false;
                    self.prefix_target_round = None;
                }
                ResetPlan::TwinPair {
                    base,
                    twin,
                    shared_seed,
                } => {
                    self.st = base;
                    self.is_fresh_ep = false;
                    self.prefix_target_round = None;
                    *pending_twin = Some((twin, shared_seed));
                }
            }
        }
        if crate::eval::is_rollout_stopped(&self.st) {
            *next_seed = next_seed.wrapping_add(1);
            self.st = ChallengeState::new(data, *next_seed);
            self.is_fresh_ep = true;
            self.prefix_target_round = None;
        }
        self.crisis_entry_snap = self.st.clone();
        self.in_win_shop = false;
        self.snap_pushed = false;
    }
}

struct RolloutWorker {
    envs: Vec<RolloutEnv>,
    rng: Rng,
    next_seed: u64,
    pending_twin: Option<(ChallengeState, u64)>,
    step_obs: Vec<f32>,
    step_mask: Vec<bool>,
    step_lp: Vec<f32>,
    step_val: Vec<f32>,
    step_pr: Vec<f32>,
    step_pc: Vec<f32>,
    step_pnd: Vec<f32>,
    last_vals: Vec<f32>,
    last_prs: Vec<f32>,
    last_pcs: Vec<f32>,
    last_pnds: Vec<f32>,
    rew: Vec<f32>,
    val: Vec<f32>,
    pr: Vec<f32>,
    pc: Vec<f32>,
    pnd: Vec<f32>,
    done: Vec<bool>,
    cleared: Vec<bool>,
    busted: Vec<bool>,
    turn_adv: Vec<bool>,
    trunc: Vec<bool>,
    trunc_next_val: Vec<f32>,
    trunc_next_pr: Vec<f32>,
    trunc_next_pc: Vec<f32>,
    trunc_next_pnd: Vec<f32>,
    round_cleared: Vec<bool>,
    trunc_envs: Vec<usize>,
    trunc_obs: Vec<f32>,
    trunc_vals: Vec<f32>,
    trunc_pr: Vec<f32>,
    trunc_pc: Vec<f32>,
    trunc_pnd: Vec<f32>,
}

impl RolloutWorker {
    fn new(
        data: &GameData,
        env_start: usize,
        k: usize,
        num_envs: usize,
        rollout_steps: usize,
        base_seed: u64,
        worker_idx: usize,
    ) -> Self {
        let envs = (0..k)
            .map(|i| RolloutEnv::new(data, base_seed.wrapping_add((env_start + i) as u64 + 1)))
            .collect();
        let slots = k * rollout_steps;
        let w_mix = (worker_idx as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self {
            envs,
            rng: Rng::new(base_seed ^ 0x55aa_1234_9876_cafe ^ w_mix),
            next_seed: base_seed
                .wrapping_add(num_envs as u64 + 1000)
                .wrapping_add((worker_idx as u64).wrapping_mul(1_000_000_000)),
            pending_twin: None,
            step_obs: vec![0.0; k * OBS_DIM],
            step_mask: vec![false; k * NUM_ACTIONS],
            step_lp: vec![0.0; k * NUM_ACTIONS],
            step_val: vec![0.0; k],
            step_pr: vec![0.0; k],
            step_pc: vec![0.0; k],
            step_pnd: vec![0.0; k],
            last_vals: vec![0.0; k],
            last_prs: vec![0.0; k],
            last_pcs: vec![0.0; k],
            last_pnds: vec![0.0; k],
            rew: vec![0.0; slots],
            val: vec![0.0; slots],
            pr: vec![0.0; slots],
            pc: vec![0.0; slots],
            pnd: vec![0.0; slots],
            done: vec![false; slots],
            cleared: vec![false; slots],
            busted: vec![false; slots],
            turn_adv: vec![false; slots],
            trunc: vec![false; slots],
            trunc_next_val: vec![0.0; slots],
            trunc_next_pr: vec![0.0; slots],
            trunc_next_pc: vec![0.0; slots],
            trunc_next_pnd: vec![0.0; slots],
            round_cleared: vec![false; slots],
            trunc_envs: Vec::with_capacity(k),
            trunc_obs: Vec::new(),
            trunc_vals: Vec::new(),
            trunc_pr: Vec::new(),
            trunc_pc: Vec::new(),
            trunc_pnd: Vec::new(),
        }
    }
}

struct RndMcSegment {
    obs: Vec<f32>,
    ys: Vec<f32>,
    round: Vec<u8>,
}

struct EpMcSegment {
    obs: Vec<f32>,
    vr: Vec<f32>,
    clr: f32,
    nd: Vec<f32>,
    round: Vec<u8>,
}

#[derive(Default)]
struct WorkerEvents {
    rnd_segs: Vec<RndMcSegment>,
    ep_segs: Vec<EpMcSegment>,
    completed_mc_eps: usize,
    bust_rounds: Vec<usize>,
    new_crisis: Vec<ChallengeState>,
    new_milestones: Vec<(ChallengeState, SnapshotSource)>,
    recent_rounds: Vec<f64>,
    recent_clears: usize,
    recent_eps: usize,
}

fn phase_index(phase: Phase) -> u8 {
    match phase {
        Phase::BoardReroll => 0,
        Phase::TrickPhase => 1,
        Phase::SelectGlass => 2,
        Phase::DiscardExcess => 3,
        Phase::FamRuleSuggest => 4,
        Phase::SoulShop | Phase::Terminal { .. } => 5,
    }
}

fn mean_std_from_moments(sum: f64, sum2: f64, cnt: usize) -> (f64, f64) {
    if cnt == 0 {
        return (0.0, 1.0);
    }
    let nf = cnt as f64;
    let mean = sum / nf;
    let var = (sum2 / nf - mean * mean).max(0.0);
    let std = (var + 1.0e-8).sqrt();
    (mean, std)
}

fn push_rnd_segment(
    mc_obs_ring: &mut Vec<f32>,
    mc_y_ring: &mut Vec<f32>,
    mc_round_ring: &mut Vec<u8>,
    mc_cursor: &mut usize,
    mc_cap: usize,
    seg: &RndMcSegment,
) {
    debug_assert_eq!(seg.obs.len(), seg.ys.len() * OBS_DIM);
    debug_assert_eq!(seg.round.len(), seg.ys.len());
    for (k, &y) in seg.ys.iter().enumerate() {
        let src = &seg.obs[k * OBS_DIM..(k + 1) * OBS_DIM];
        let r = seg.round[k];
        if mc_y_ring.len() < mc_cap {
            mc_obs_ring.extend_from_slice(src);
            mc_y_ring.push(y);
            mc_round_ring.push(r);
        } else {
            let idx = *mc_cursor;
            mc_obs_ring[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(src);
            mc_y_ring[idx] = y;
            mc_round_ring[idx] = r;
            *mc_cursor = (idx + 1) % mc_cap;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_ep_segment(
    obs_ring: &mut Vec<f32>,
    vr_ring: &mut Vec<f32>,
    clr_ring: &mut Vec<f32>,
    nd_ring: &mut Vec<f32>,
    round_ring: &mut Vec<u8>,
    cursor: &mut usize,
    cap: usize,
    seg: &EpMcSegment,
) {
    let steps = seg.vr.len();
    debug_assert_eq!(seg.obs.len(), steps * OBS_DIM);
    debug_assert_eq!(seg.nd.len(), steps);
    debug_assert_eq!(seg.round.len(), steps);
    for k in 0..steps {
        let src = &seg.obs[k * OBS_DIM..(k + 1) * OBS_DIM];
        if clr_ring.len() < cap {
            obs_ring.extend_from_slice(src);
            vr_ring.push(seg.vr[k]);
            clr_ring.push(seg.clr);
            nd_ring.push(seg.nd[k]);
            round_ring.push(seg.round[k]);
        } else {
            let idx = *cursor;
            obs_ring[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(src);
            vr_ring[idx] = seg.vr[k];
            clr_ring[idx] = seg.clr;
            nd_ring[idx] = seg.nd[k];
            round_ring[idx] = seg.round[k];
            *cursor = (idx + 1) % cap;
        }
    }
}

struct PpoCudaGraphs {
    dev_idx: usize,
    mb: i64,
    mc_mb: i64,
    a_obs: Tensor,
    a_mask: Tensor,
    a_act: Tensor,
    a_old_lp: Tensor,
    a_adv: Tensor,
    a_choice_f: Tensor,
    a_ent_gpu: Tensor,
    a_pg_acc: Tensor,
    a_ent_acc: Tensor,
    a_epoch_kl_acc: Tensor,
    actor_graph: CudaGraph,
    c_cat_obs: Tensor,
    c_target_probs: Tensor,
    c_mc_vr_target_probs: Tensor,
    c_rnd_y: Tensor,
    c_clr_y: Tensor,
    c_nd_y: Tensor,
    c_weights_gpu: Tensor,
    c_vf_acc: Tensor,
    c_rnd_acc: Tensor,
    c_clr_acc: Tensor,
    c_nd_acc: Tensor,
    critic_graph: CudaGraph,
    critic_stream: CudaStream,
    fork_ev: CudaEvent,
    join_ev: CudaEvent,
}

impl PpoCudaGraphs {
    fn capture(
        dev_idx: usize,
        mb: i64,
        mc_mb: i64,
        clip_eps: f64,
        net: &PolicyValueNet,
        actor_opt: &mut FlatAdamW,
        critic_opt: &mut FlatAdamW,
    ) -> Self {
        let dev = Device::Cuda(dev_idx);
        // Separate memory pools are mandatory because `actor_graph` (default stream) and
        // `critic_graph` (`critic_stream`) replay concurrently on 2 streams.
        let actor_pool = GraphPool::new();
        let critic_pool = GraphPool::new();

        let a_obs = Tensor::zeros([mb, OBS_DIM as i64], (Kind::Float, dev));
        let a_mask = Tensor::ones([mb, NUM_ACTIONS as i64], (Kind::Bool, dev));
        let a_act = Tensor::zeros([mb, 1], (Kind::Int64, dev));
        let a_old_lp = Tensor::zeros([mb], (Kind::Float, dev));
        let a_adv = Tensor::zeros([mb], (Kind::Float, dev));
        let a_choice_f = Tensor::ones([mb], (Kind::Float, dev));
        let a_ent_gpu = Tensor::zeros([1], (Kind::Float, dev));
        let a_pg_acc = Tensor::zeros([], (Kind::Float, dev));
        let a_ent_acc = Tensor::zeros([], (Kind::Float, dev));
        let a_epoch_kl_acc = Tensor::zeros([], (Kind::Float, dev));

        let actor_snap = actor_opt.snapshot_state();
        let run_actor_step = || {
            // Actor runs in FP32/TF32 (no BF16 autocast) so `new_lp - old_lp` has zero BF16
            // ratio-noise floor; its B=2048 step hides behind the concurrent B=4096 BF16 critic.
            let b_choice_sum = a_choice_f.sum(Kind::Float).clamp_min(1.0);
            let log_probs = net.forward_actor(&a_obs, &a_mask);
            let new_lp = log_probs.gather(1, &a_act, false).squeeze_dim(-1);
            let log_ratio = &new_lp - &a_old_lp;
            let ratio = log_ratio.exp();

            let kl_elem = ((&ratio - 1.0) - &log_ratio) * &a_choice_f;
            let approx_kl_t = kl_elem.sum(Kind::Float) / &b_choice_sum;

            let surr1 = &ratio * &a_adv;
            let surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * &a_adv;
            let policy_loss =
                -(surr1.minimum(&surr2) * &a_choice_f).sum(Kind::Float) / &b_choice_sum;

            let probs = log_probs.exp();
            let safe_term = (&probs * &log_probs).where_scalarother(&a_mask, 0.0);
            let ent_elem = -safe_term.sum_dim_intlist([-1].as_slice(), false, Kind::Float);
            let entropy = (&ent_elem * &a_choice_f).sum(Kind::Float) / &b_choice_sum;

            let ent_coef = a_ent_gpu.narrow(0, 0, 1).squeeze_dim(0);
            let actor_loss = &policy_loss - &ent_coef * &entropy;
            actor_opt.backward_step_graphed(&actor_loss, 0.5);

            tch::no_grad(|| {
                let _ = a_pg_acc.shallow_clone().g_add_(&policy_loss.detach());
                let _ = a_ent_acc.shallow_clone().g_add_(&entropy.detach());
                let _ = a_epoch_kl_acc.shallow_clone().g_add_(&approx_kl_t.detach());
            });
        };
        let actor_graph =
            CudaGraph::capture(dev_idx, actor_pool, 3, run_actor_step, run_actor_step);
        actor_opt.restore_state_inplace(&actor_snap);

        let c_cat_obs = Tensor::zeros([mb + 2 * mc_mb, OBS_DIM as i64], (Kind::Float, dev));
        let c_target_probs = Tensor::full(
            [mb, NUM_VALUE_BINS],
            1.0 / (NUM_VALUE_BINS as f64),
            (Kind::Float, dev),
        );
        let c_mc_vr_target_probs = Tensor::full(
            [mc_mb, NUM_VALUE_BINS],
            1.0 / (NUM_VALUE_BINS as f64),
            (Kind::Float, dev),
        );
        let c_rnd_y = Tensor::zeros([mc_mb], (Kind::Float, dev));
        let c_clr_y = Tensor::zeros([mc_mb], (Kind::Float, dev));
        let c_nd_y = Tensor::zeros([mc_mb], (Kind::Float, dev));
        let c_weights_gpu = Tensor::ones([5], (Kind::Float, dev));
        let c_vf_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_rnd_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_clr_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_nd_acc = Tensor::zeros([], (Kind::Float, dev));

        let critic_snap = critic_opt.snapshot_state();
        let run_critic_step = || {
            let (critic_loss, value_loss, rnd_loss, clr_loss, nd_loss) = {
                let _ac = AutocastBf16Guard::enter();
                let (all_v_logits, all_rnd_logits, all_clr_logits, all_nd_logits) =
                    net.forward_critic_logits(&c_cat_obs);
                let value_logits = all_v_logits.narrow(0, 0, mb);
                let value_log_probs = value_logits.log_softmax(-1, Kind::Float);
                let td_val_loss = -(&c_target_probs * value_log_probs)
                    .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                    .mean(Kind::Float);

                let mc_val_logits = all_v_logits.narrow(0, mb + mc_mb, mc_mb);
                let mc_val_log_probs = mc_val_logits.log_softmax(-1, Kind::Float);
                let mc_val_loss = -(&c_mc_vr_target_probs * mc_val_log_probs)
                    .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                    .mean(Kind::Float);

                let mc_rnd_logits = all_rnd_logits.narrow(0, mb, mc_mb).to_kind(Kind::Float);
                let rnd_loss = bce_with_logits_mean(&mc_rnd_logits, &c_rnd_y);

                let mc_clr_logits = all_clr_logits
                    .narrow(0, mb + mc_mb, mc_mb)
                    .to_kind(Kind::Float);
                let clr_loss = bce_with_logits_mean(&mc_clr_logits, &c_clr_y);

                let mc_nd_logits = all_nd_logits
                    .narrow(0, mb + mc_mb, mc_mb)
                    .to_kind(Kind::Float);
                let nd_loss = cond_nd_bce_mean(&mc_nd_logits, &c_clr_y, &c_nd_y);

                let w_td = c_weights_gpu.narrow(0, 0, 1).squeeze_dim(0);
                let w_mc = c_weights_gpu.narrow(0, 1, 1).squeeze_dim(0);
                let w_rnd = c_weights_gpu.narrow(0, 2, 1).squeeze_dim(0);
                let w_clr = c_weights_gpu.narrow(0, 3, 1).squeeze_dim(0);
                let w_nd = c_weights_gpu.narrow(0, 4, 1).squeeze_dim(0);
                let critic_loss = &w_td * &td_val_loss
                    + &w_mc * &mc_val_loss
                    + &w_rnd * &rnd_loss
                    + &w_clr * &clr_loss
                    + &w_nd * &nd_loss;
                (critic_loss, td_val_loss, rnd_loss, clr_loss, nd_loss)
            };
            critic_opt.backward_step_graphed(&critic_loss, 0.5);

            tch::no_grad(|| {
                let _ = c_vf_acc.shallow_clone().g_add_(&value_loss.detach());
                let _ = c_rnd_acc.shallow_clone().g_add_(&rnd_loss.detach());
                let _ = c_clr_acc.shallow_clone().g_add_(&clr_loss.detach());
                let _ = c_nd_acc.shallow_clone().g_add_(&nd_loss.detach());
            });
        };
        let critic_graph =
            CudaGraph::capture(dev_idx, critic_pool, 3, run_critic_step, run_critic_step);
        critic_opt.restore_state_inplace(&critic_snap);

        tch::no_grad(|| {
            let _ = a_pg_acc.shallow_clone().zero_();
            let _ = a_ent_acc.shallow_clone().zero_();
            let _ = a_epoch_kl_acc.shallow_clone().zero_();
            let _ = c_vf_acc.shallow_clone().zero_();
            let _ = c_rnd_acc.shallow_clone().zero_();
            let _ = c_clr_acc.shallow_clone().zero_();
            let _ = c_nd_acc.shallow_clone().zero_();
        });

        Self {
            dev_idx,
            mb,
            mc_mb,
            a_obs,
            a_mask,
            a_act,
            a_old_lp,
            a_adv,
            a_choice_f,
            a_ent_gpu,
            a_pg_acc,
            a_ent_acc,
            a_epoch_kl_acc,
            actor_graph,
            c_cat_obs,
            c_target_probs,
            c_mc_vr_target_probs,
            c_rnd_y,
            c_clr_y,
            c_nd_y,
            c_weights_gpu,
            c_vf_acc,
            c_rnd_acc,
            c_clr_acc,
            c_nd_acc,
            critic_graph,
            critic_stream: CudaStream::new(dev_idx),
            fork_ev: CudaEvent::new(dev_idx),
            join_ev: CudaEvent::new(dev_idx),
        }
    }
}

#[inline]
fn device_randperm(n: i64, dev: Device) -> Tensor {
    if matches!(dev, Device::Cuda(_)) {
        Tensor::randperm(n, (Kind::Int64, dev))
    } else {
        Tensor::randperm(n, (Kind::Int64, Device::Cpu)).to_device(dev)
    }
}

struct RolloutParams<'a> {
    data: &'a GameData,
    snapshot_bank: &'a SnapshotBank,
    snapshot_mode: SnapshotMode,
    cliff_target: Option<usize>,
    rollout_steps: usize,
    gae_lambda: f32,
}

#[allow(clippy::too_many_arguments)]
fn compute_worker_gae(
    w: &RolloutWorker,
    rollout_steps: usize,
    gae_lambda: f32,
    w_adv: &mut [f32],
    w_adv_r: &mut [f32],
    w_adv_c: &mut [f32],
    w_adv_nd: &mut [f32],
    w_ret: &mut [f32],
) {
    let k = w.envs.len();
    for e in 0..k {
        let base = e * rollout_steps;
        let mut gae_vr = 0.0f32;
        let mut gae_r = 0.0f32;
        let mut gae_c = 0.0f32;
        let mut gae_nd = 0.0f32;
        for t in (0..rollout_steps).rev() {
            let idx = base + t;
            let step_lambda = if w.round_cleared[idx] {
                gae_lambda
            } else {
                0.98
            };
            let (next_vr, next_pr, next_pc, next_pnd, next_gae_mult) = if w.done[idx] {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            } else if w.trunc[idx] {
                (
                    w.trunc_next_val[idx],
                    w.trunc_next_pr[idx],
                    w.trunc_next_pc[idx],
                    w.trunc_next_pnd[idx],
                    0.0,
                )
            } else if t + 1 < rollout_steps {
                (
                    w.val[idx + 1],
                    w.pr[idx + 1],
                    w.pc[idx + 1],
                    w.pnd[idx + 1],
                    1.0,
                )
            } else {
                (
                    w.last_vals[e],
                    w.last_prs[e],
                    w.last_pcs[e],
                    w.last_pnds[e],
                    1.0,
                )
            };

            // 1. Outer `v_rounds` (undiscounted `gamma = 1.0`, `r = +1` on round clear).
            let delta_vr = w.rew[idx] + next_vr - w.val[idx];
            gae_vr = delta_vr + step_lambda * next_gae_mult * gae_vr;
            w_adv[idx] = gae_vr;
            w_ret[idx] = (gae_vr + w.val[idx]).clamp(0.0, 99.0);

            // 2. Inner `v_round` (1-round tactical win * turn-speed, resets at round boundary/bust).
            let r_rnd = if w.round_cleared[idx] { 1.0f32 } else { 0.0f32 };
            let ended_round = w.done[idx] || w.round_cleared[idx] || w.busted[idx];
            let turn_g = if !ended_round && w.turn_adv[idx] {
                ROUND_TURN_GAMMA
            } else {
                1.0
            };
            let next_rnd = if ended_round { 0.0 } else { next_pr };
            let cont_rnd = if ended_round || w.trunc[idx] {
                0.0
            } else {
                1.0
            };
            let delta_r = r_rnd + turn_g * next_rnd - w.pr[idx];
            gae_r = delta_r + turn_g * 0.97 * cont_rnd * gae_r;
            w_adv_r[idx] = gae_r;

            // 3. Outer `p_clear` (`gamma = 1.0`).
            let r_clear = if w.cleared[idx] { 1.0f32 } else { 0.0f32 };
            let delta_c = r_clear + next_pc - w.pc[idx];
            gae_c = delta_c + step_lambda * next_gae_mult * gae_c;
            w_adv_c[idx] = gae_c;

            // 4. Outer `p_nd` (`gamma = 1.0`, resets to `0` immediately on any bust).
            let r_nd = if w.cleared[idx] && !w.busted[idx] {
                1.0f32
            } else {
                0.0f32
            };
            let next_nd = if w.done[idx] || w.busted[idx] {
                0.0
            } else {
                next_pnd
            };
            let cont_nd = if w.done[idx] || w.busted[idx] || w.trunc[idx] {
                0.0
            } else {
                1.0
            };
            let delta_nd = r_nd + next_nd - w.pnd[idx];
            gae_nd = delta_nd + step_lambda * cont_nd * gae_nd;
            w_adv_nd[idx] = gae_nd;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_rollout_env(
    env: &mut RolloutEnv,
    obs_row: &[f32],
    act: usize,
    data: &GameData,
    rng: &mut Rng,
    next_seed: &mut u64,
    pending_twin: &mut Option<(ChallengeState, u64)>,
    p: &RolloutParams<'_>,
    ev: &mut WorkerEvents,
) -> (pukey_sim::StepResult, bool, bool) {
    let pre_step_round = env.st.round;
    let prev_turn = env.st.effective_turn_in_round();
    let eff_turn = prev_turn;
    if env.ep_rnd_step < ROUND_HEAD_STRIDE1_STEPS
        || env.ep_rnd_step.is_multiple_of(ROUND_TAIL_STRIDE)
    {
        env.ep_rnd_obs.extend_from_slice(obs_row);
        env.ep_rnd_turns.push(eff_turn);
        env.ep_rnd_round.push(env.st.round.min(99) as u8);
    }
    env.ep_rnd_step += 1;

    if env.prefix_target_round.is_none() {
        let mc_stride = if env.st.round <= EARLY_MC_MAX_ROUND || env.st.lp == 0 {
            EARLY_MC_SAMPLE_STRIDE
        } else {
            MC_SAMPLE_STRIDE
        };
        if env.ep_rnd_step == 1
            || env.st.phase == Phase::SoulShop
            || env.ep_mc_step.is_multiple_of(mc_stride)
        {
            env.ep_mc_obs.extend_from_slice(obs_row);
            env.ep_mc_rc.push(env.st.rounds_cleared() as u8);
            env.ep_mc_busts.push(env.st.total_busts);
            env.ep_mc_round.push(env.st.round.min(99) as u8);
        }
        env.ep_mc_step += 1;
    }

    let res = env.st.step(data, act);
    let turn_adv = !res.done
        && !res.round_cleared
        && !res.player_busted
        && env.st.effective_turn_in_round() > prev_turn;

    if res.cleared || res.round_cleared {
        if !env.ep_rnd_obs.is_empty() {
            let obs = std::mem::take(&mut env.ep_rnd_obs);
            let turns = std::mem::take(&mut env.ep_rnd_turns);
            let round = std::mem::take(&mut env.ep_rnd_round);
            let ys: Vec<f32> = turns
                .into_iter()
                .map(|ti| ROUND_TURN_GAMMA.powi(prev_turn.saturating_sub(ti) as i32))
                .collect();
            ev.rnd_segs.push(RndMcSegment { obs, ys, round });
        }
        env.ep_rnd_step = 0;
    } else if res.player_busted || res.done {
        if !env.ep_rnd_obs.is_empty() {
            let obs = std::mem::take(&mut env.ep_rnd_obs);
            let round = std::mem::take(&mut env.ep_rnd_round);
            let n = env.ep_rnd_turns.len();
            env.ep_rnd_turns.clear();
            ev.rnd_segs.push(RndMcSegment {
                obs,
                ys: vec![0.0; n],
                round,
            });
        }
        env.ep_rnd_step = 0;
    }

    if env.prefix_target_round.is_none() && res.done {
        if !env.ep_mc_obs.is_empty() {
            let final_rc = env.st.rounds_cleared();
            let final_busts = env.st.total_busts;
            let obs = std::mem::take(&mut env.ep_mc_obs);
            let rcs = std::mem::take(&mut env.ep_mc_rc);
            let busts = std::mem::take(&mut env.ep_mc_busts);
            let round = std::mem::take(&mut env.ep_mc_round);
            let vr: Vec<f32> = rcs
                .into_iter()
                .map(|rc| final_rc.saturating_sub(rc as usize) as f32)
                .collect();
            let clr = if res.cleared { 1.0 } else { 0.0 };
            let nd: Vec<f32> = busts
                .into_iter()
                .map(|b| {
                    if res.cleared && final_busts == b {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            ev.ep_segs.push(EpMcSegment {
                obs,
                vr,
                clr,
                nd,
                round,
            });
        }
        env.ep_mc_step = 0;
        ev.completed_mc_eps += 1;
    }

    if res.done && !res.cleared && env.is_fresh_ep {
        ev.bust_rounds.push(env.st.round);
        let death_round = pre_step_round;
        let mut candidates: Vec<&ChallengeState> = Vec::with_capacity(env.round_history.len());
        for snap in &env.round_history {
            let delta = death_round.saturating_sub(snap.round);
            if !snap.is_terminal()
                && snap.round >= MIN_MILESTONE_REWIND_ROUND
                && (3..=15).contains(&delta)
            {
                candidates.push(snap);
            }
        }
        if !candidates.is_empty() {
            let snap = candidates[rng.gen_range(candidates.len())];
            ev.new_milestones
                .push((snap.clone(), SnapshotSource::MilestoneRewind));
        }
    }
    if res.player_busted && env.is_fresh_ep && !env.snap_pushed {
        ev.new_crisis.push(env.crisis_entry_snap.clone());
        env.snap_pushed = true;
    }

    let prefix_truncated = !res.done
        && env
            .prefix_target_round
            .is_some_and(|target| env.st.round > target);
    let stalled_truncated =
        !res.done && env.st.turn_in_round >= crate::eval::MAX_ROLLOUT_TURNS_PER_ROUND;
    if prefix_truncated || stalled_truncated {
        return (res, turn_adv, true);
    }

    if res.done {
        if env.is_fresh_ep {
            ev.recent_rounds.push(res.round_reached as f64);
            if res.cleared {
                ev.recent_clears += 1;
            }
            ev.recent_eps += 1;
        }
        env.reset(
            data,
            rng,
            next_seed,
            pending_twin,
            p.snapshot_bank,
            p.snapshot_mode,
            p.cliff_target,
        );
    } else {
        if env.is_fresh_ep
            && ((env.st.phase == Phase::SoulShop && !env.st.shop_is_lose) || res.round_advanced)
            && env.round_history_last_round != env.st.round
        {
            if env.round_history.len() == ROUND_HISTORY_CAP {
                env.round_history.pop_front();
            }
            env.round_history.push_back(env.st.clone());
            env.round_history_last_round = env.st.round;
        }
        if res.round_advanced && env.is_fresh_ep && env.st.round >= 10 && rng.next_f32() < 0.15 {
            ev.new_milestones
                .push((env.st.clone(), SnapshotSource::MilestoneSurvival));
        }

        if env.st.phase == Phase::SoulShop && !env.st.shop_is_lose {
            if !env.in_win_shop {
                env.crisis_entry_snap = env.st.clone();
                env.in_win_shop = true;
                env.snap_pushed = false;
            }
        } else if res.round_advanced {
            if !env.in_win_shop {
                env.crisis_entry_snap = env.st.clone();
                env.snap_pushed = false;
            }
            env.in_win_shop = false;
        } else {
            env.in_win_shop = false;
        }
    }

    (res, turn_adv, false)
}

#[allow(clippy::too_many_arguments)]
fn run_one_rollout_worker(
    w: &mut RolloutWorker,
    backend: EvalBackend<'_>,
    p: &RolloutParams<'_>,
    w_obs: &mut [f32],
    w_mask: &mut [bool],
    w_act: &mut [i64],
    w_old_lp: &mut [f32],
    w_phase: &mut [u8],
    w_choice: &mut [bool],
    w_adv: &mut [f32],
    w_adv_r: &mut [f32],
    w_adv_c: &mut [f32],
    w_adv_nd: &mut [f32],
    w_ret: &mut [f32],
) -> WorkerEvents {
    let k = w.envs.len();
    let mut ev = WorkerEvents::default();
    let data = p.data;
    let rollout_steps = p.rollout_steps;

    for t in 0..rollout_steps {
        for e in 0..k {
            let env = &w.envs[e];
            let obs_dst = &mut w.step_obs[e * OBS_DIM..(e + 1) * OBS_DIM];
            let mask_dst = &mut w.step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
            env.st.write_obs(data, obs_dst);
            env.st.legal_action_mask(data, mask_dst);
            let idx = e * rollout_steps + t;
            w_phase[idx] = phase_index(env.st.phase);
            w_choice[idx] = mask_dst.iter().filter(|&&ok| ok).count() > 1;
        }

        backend.infer_batch_full_seq(
            &w.step_obs,
            &w.step_mask,
            k,
            &mut w.step_lp,
            &mut w.step_val,
            &mut w.step_pr,
            &mut w.step_pc,
            &mut w.step_pnd,
        );

        w.trunc_envs.clear();
        for e in 0..k {
            let obs_row = &w.step_obs[e * OBS_DIM..(e + 1) * OBS_DIM];
            let mask_row = &w.step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
            let lp_row = &w.step_lp[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
            let act = sample_categorical(lp_row, mask_row, &mut w.rng);
            let idx = e * rollout_steps + t;

            w_obs[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(obs_row);
            w_mask[idx * NUM_ACTIONS..(idx + 1) * NUM_ACTIONS].copy_from_slice(mask_row);
            w_act[idx] = act as i64;
            w_old_lp[idx] = lp_row[act];
            w.val[idx] = w.step_val[e];
            w.pr[idx] = w.step_pr[e];
            w.pc[idx] = w.step_pc[e];
            w.pnd[idx] = w.step_pnd[e];

            let (res, turn_adv, prefix_trunc) = step_rollout_env(
                &mut w.envs[e],
                obs_row,
                act,
                data,
                &mut w.rng,
                &mut w.next_seed,
                &mut w.pending_twin,
                p,
                &mut ev,
            );
            w.rew[idx] = res.reward;
            w.done[idx] = res.done;
            w.cleared[idx] = res.cleared;
            w.busted[idx] = res.player_busted;
            w.turn_adv[idx] = turn_adv;
            w.trunc[idx] = prefix_trunc;
            w.trunc_next_val[idx] = 0.0;
            w.trunc_next_pr[idx] = 0.0;
            w.trunc_next_pc[idx] = 0.0;
            w.trunc_next_pnd[idx] = 0.0;
            w.round_cleared[idx] = res.round_cleared;
            if prefix_trunc {
                w.trunc_envs.push(e);
            }
        }

        if !w.trunc_envs.is_empty() {
            let nt = w.trunc_envs.len();
            w.trunc_obs.resize(nt * OBS_DIM, 0.0);
            w.trunc_vals.resize(nt, 0.0);
            w.trunc_pr.resize(nt, 0.0);
            w.trunc_pc.resize(nt, 0.0);
            w.trunc_pnd.resize(nt, 0.0);
            for (row, &e) in w.trunc_envs.iter().enumerate() {
                w.envs[e]
                    .st
                    .write_obs(data, &mut w.trunc_obs[row * OBS_DIM..(row + 1) * OBS_DIM]);
            }
            backend.infer_batch_critic_seq(
                &w.trunc_obs,
                nt,
                &mut w.trunc_vals,
                &mut w.trunc_pr,
                &mut w.trunc_pc,
                &mut w.trunc_pnd,
            );
            for (row, &e) in w.trunc_envs.iter().enumerate() {
                let idx = e * rollout_steps + t;
                w.trunc_next_val[idx] = w.trunc_vals[row];
                w.trunc_next_pr[idx] = w.trunc_pr[row];
                w.trunc_next_pc[idx] = w.trunc_pc[row];
                w.trunc_next_pnd[idx] = w.trunc_pnd[row];
                w.envs[e].reset(
                    data,
                    &mut w.rng,
                    &mut w.next_seed,
                    &mut w.pending_twin,
                    p.snapshot_bank,
                    p.snapshot_mode,
                    p.cliff_target,
                );
            }
        }
    }

    // Final critic bootstrap + contiguous per-env GAE inside each worker.
    for (e, env) in w.envs.iter().enumerate() {
        env.st
            .write_obs(data, &mut w.step_obs[e * OBS_DIM..(e + 1) * OBS_DIM]);
    }
    backend.infer_batch_critic_seq(
        &w.step_obs,
        k,
        &mut w.last_vals,
        &mut w.last_prs,
        &mut w.last_pcs,
        &mut w.last_pnds,
    );

    compute_worker_gae(
        w,
        rollout_steps,
        p.gae_lambda,
        w_adv,
        w_adv_r,
        w_adv_c,
        w_adv_nd,
        w_ret,
    );
    ev
}

#[allow(clippy::too_many_arguments)]
fn run_rollout_gpu_direct(
    workers: &mut [RolloutWorker],
    server: &mut GpuEvalServer,
    p: &RolloutParams<'_>,
    num_envs: usize,
    worker_chunk_envs: usize,
    worker_step_chunk: usize,
    obs_buf: &mut [f32],
    mask_buf: &mut [bool],
    act_buf: &mut [i64],
    old_lp_buf: &mut [f32],
    phase_buf: &mut [u8],
    choice_buf: &mut [bool],
    adv_buf: &mut [f32],
    adv_round_buf: &mut [f32],
    adv_clear_buf: &mut [f32],
    adv_nd_buf: &mut [f32],
    ret_buf: &mut [f32],
) -> Vec<WorkerEvents> {
    let data = p.data;
    let rollout_steps = p.rollout_steps;
    let mut events: Vec<WorkerEvents> = (0..workers.len())
        .map(|_| WorkerEvents::default())
        .collect();
    let mut trunc_list: Vec<(usize, usize)> = Vec::new();

    for t in 0..rollout_steps {
        {
            let (obs_dst, mask_dst) = server.stage_inputs_mut(num_envs);
            workers
                .par_iter_mut()
                .zip(obs_dst.par_chunks_mut(worker_chunk_envs * OBS_DIM))
                .zip(mask_dst.par_chunks_mut(worker_chunk_envs * NUM_ACTIONS))
                .zip(phase_buf.par_chunks_mut(worker_step_chunk))
                .zip(choice_buf.par_chunks_mut(worker_step_chunk))
                .for_each(|((((w, o_chunk), m_chunk), w_phase), w_choice)| {
                    for (e, env) in w.envs.iter().enumerate() {
                        let o = &mut o_chunk[e * OBS_DIM..(e + 1) * OBS_DIM];
                        let m = &mut m_chunk[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                        env.st.write_obs(data, o);
                        env.st.legal_action_mask(data, m);
                        w.step_obs[e * OBS_DIM..(e + 1) * OBS_DIM].copy_from_slice(o);
                        w.step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS].copy_from_slice(m);
                        let idx = e * rollout_steps + t;
                        w_phase[idx] = phase_index(env.st.phase);
                        w_choice[idx] = m.iter().filter(|&&ok| ok).count() > 1;
                    }
                });
        }
        let full_out = server.run_full_staged(num_envs);
        workers
            .par_iter_mut()
            .zip(events.par_iter_mut())
            .zip(full_out.par_chunks(worker_chunk_envs * FULL_OUT_STRIDE))
            .zip(obs_buf.par_chunks_mut(worker_step_chunk * OBS_DIM))
            .zip(mask_buf.par_chunks_mut(worker_step_chunk * NUM_ACTIONS))
            .zip(act_buf.par_chunks_mut(worker_step_chunk))
            .zip(old_lp_buf.par_chunks_mut(worker_step_chunk))
            .for_each(
                |((((((w, ev), out_chunk), w_obs), w_mask), w_act), w_old_lp)| {
                    w.trunc_envs.clear();
                    let k = w.envs.len();
                    for e in 0..k {
                        let obs_row = &w.step_obs[e * OBS_DIM..(e + 1) * OBS_DIM];
                        let mask_row = &w.step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                        let out_base = e * FULL_OUT_STRIDE;
                        let lp_row = &out_chunk[out_base..out_base + NUM_ACTIONS];
                        let act = sample_categorical(lp_row, mask_row, &mut w.rng);
                        let idx = e * rollout_steps + t;

                        w_obs[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(obs_row);
                        w_mask[idx * NUM_ACTIONS..(idx + 1) * NUM_ACTIONS]
                            .copy_from_slice(mask_row);
                        w_act[idx] = act as i64;
                        w_old_lp[idx] = lp_row[act];
                        w.val[idx] = out_chunk[out_base + NUM_ACTIONS];
                        w.pr[idx] = out_chunk[out_base + NUM_ACTIONS + 1];
                        w.pc[idx] = out_chunk[out_base + NUM_ACTIONS + 2];
                        w.pnd[idx] = out_chunk[out_base + NUM_ACTIONS + 3];

                        let (res, turn_adv, prefix_trunc) = step_rollout_env(
                            &mut w.envs[e],
                            obs_row,
                            act,
                            data,
                            &mut w.rng,
                            &mut w.next_seed,
                            &mut w.pending_twin,
                            p,
                            ev,
                        );
                        w.rew[idx] = res.reward;
                        w.done[idx] = res.done;
                        w.cleared[idx] = res.cleared;
                        w.busted[idx] = res.player_busted;
                        w.turn_adv[idx] = turn_adv;
                        w.trunc[idx] = prefix_trunc;
                        w.trunc_next_val[idx] = 0.0;
                        w.trunc_next_pr[idx] = 0.0;
                        w.trunc_next_pc[idx] = 0.0;
                        w.trunc_next_pnd[idx] = 0.0;
                        w.round_cleared[idx] = res.round_cleared;
                        if prefix_trunc {
                            w.trunc_envs.push(e);
                        }
                    }
                },
            );

        trunc_list.clear();
        for (wi, w) in workers.iter().enumerate() {
            for &e in &w.trunc_envs {
                trunc_list.push((wi, e));
            }
        }
        if !trunc_list.is_empty() {
            let nt = trunc_list.len();
            {
                let obs_dst = server.stage_obs_mut(nt);
                for (row, &(wi, e)) in trunc_list.iter().enumerate() {
                    workers[wi].envs[e]
                        .st
                        .write_obs(data, &mut obs_dst[row * OBS_DIM..(row + 1) * OBS_DIM]);
                }
            }
            let crit_src = server.run_critic_staged(nt);
            for (row, &(wi, e)) in trunc_list.iter().enumerate() {
                let w = &mut workers[wi];
                let idx = e * rollout_steps + t;
                let base = row * CRITIC_OUT_STRIDE;
                w.trunc_next_val[idx] = crit_src[base];
                w.trunc_next_pr[idx] = crit_src[base + 1];
                w.trunc_next_pc[idx] = crit_src[base + 2];
                w.trunc_next_pnd[idx] = crit_src[base + 3];
                w.envs[e].reset(
                    data,
                    &mut w.rng,
                    &mut w.next_seed,
                    &mut w.pending_twin,
                    p.snapshot_bank,
                    p.snapshot_mode,
                    p.cliff_target,
                );
            }
        }
    }

    // Final critic bootstrap in one direct GPU batch, then parallel GAE per worker.
    {
        let obs_dst = server.stage_obs_mut(num_envs);
        workers
            .par_iter()
            .zip(obs_dst.par_chunks_mut(worker_chunk_envs * OBS_DIM))
            .for_each(|(w, o_chunk)| {
                for (e, env) in w.envs.iter().enumerate() {
                    env.st
                        .write_obs(data, &mut o_chunk[e * OBS_DIM..(e + 1) * OBS_DIM]);
                }
            });
    }
    let crit_src = server.run_critic_staged(num_envs);
    workers
        .par_iter_mut()
        .zip(crit_src.par_chunks(worker_chunk_envs * CRITIC_OUT_STRIDE))
        .zip(adv_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_round_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_clear_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_nd_buf.par_chunks_mut(worker_step_chunk))
        .zip(ret_buf.par_chunks_mut(worker_step_chunk))
        .for_each(
            |((((((w, c_chunk), w_adv), w_adv_r), w_adv_c), w_adv_nd), w_ret)| {
                let k = w.envs.len();
                for e in 0..k {
                    let base = e * CRITIC_OUT_STRIDE;
                    w.last_vals[e] = c_chunk[base];
                    w.last_prs[e] = c_chunk[base + 1];
                    w.last_pcs[e] = c_chunk[base + 2];
                    w.last_pnds[e] = c_chunk[base + 3];
                }
                compute_worker_gae(
                    w,
                    rollout_steps,
                    p.gae_lambda,
                    w_adv,
                    w_adv_r,
                    w_adv_c,
                    w_adv_nd,
                    w_ret,
                );
            },
        );

    events
}

#[allow(clippy::too_many_arguments)]
fn run_rollout_workers_cpu(
    workers: &mut [RolloutWorker],
    backend: EvalBackend<'_>,
    p: &RolloutParams<'_>,
    worker_step_chunk: usize,
    obs_buf: &mut [f32],
    mask_buf: &mut [bool],
    act_buf: &mut [i64],
    old_lp_buf: &mut [f32],
    phase_buf: &mut [u8],
    choice_buf: &mut [bool],
    adv_buf: &mut [f32],
    adv_round_buf: &mut [f32],
    adv_clear_buf: &mut [f32],
    adv_nd_buf: &mut [f32],
    ret_buf: &mut [f32],
) -> Vec<WorkerEvents> {
    workers
        .par_iter_mut()
        .zip(obs_buf.par_chunks_mut(worker_step_chunk * OBS_DIM))
        .zip(mask_buf.par_chunks_mut(worker_step_chunk * NUM_ACTIONS))
        .zip(act_buf.par_chunks_mut(worker_step_chunk))
        .zip(old_lp_buf.par_chunks_mut(worker_step_chunk))
        .zip(phase_buf.par_chunks_mut(worker_step_chunk))
        .zip(choice_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_round_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_clear_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_nd_buf.par_chunks_mut(worker_step_chunk))
        .zip(ret_buf.par_chunks_mut(worker_step_chunk))
        .map(
            |(
                (
                    (
                        (
                            (
                                ((((((w, w_obs), w_mask), w_act), w_old_lp), w_phase), w_choice),
                                w_adv,
                            ),
                            w_adv_r,
                        ),
                        w_adv_c,
                    ),
                    w_adv_nd,
                ),
                w_ret,
            )| {
                run_one_rollout_worker(
                    w, backend, p, w_obs, w_mask, w_act, w_old_lp, w_phase, w_choice, w_adv,
                    w_adv_r, w_adv_c, w_adv_nd, w_ret,
                )
            },
        )
        .collect()
}

#[cfg(test)]
struct TrainTestSeed {
    rnd_obs: Vec<f32>,
    rnd_y: Vec<f32>,
    rnd_round: Vec<u8>,
    ep_obs: Vec<f32>,
    ep_vr: Vec<f32>,
    ep_clr: Vec<f32>,
    ep_nd: Vec<f32>,
    ep_round: Vec<u8>,
    completed_mc_eps: usize,
}

#[cfg(test)]
#[derive(Default)]
struct TrainTestTelemetry {
    mc_rnd_dma_copies: usize,
    mc_ep_dma_copies: usize,
    gpu_eval_updates: Vec<usize>,
    gpu_cliff_updates: Vec<usize>,
}

pub fn run_training(data: &GameData, cfg: &TrainConfig, resume_path: Option<&Path>) -> Result<()> {
    run_training_inner(
        data,
        cfg,
        resume_path,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

fn run_training_inner(
    data: &GameData,
    cfg: &TrainConfig,
    resume_path: Option<&Path>,
    #[cfg(test)] test_seed: Option<TrainTestSeed>,
    #[cfg(test)] mut test_telemetry: Option<&mut TrainTestTelemetry>,
) -> Result<()> {
    if cfg.num_envs == 0 {
        bail!("num_envs must be >= 1");
    }
    if cfg.rollout_steps == 0 {
        bail!("rollout_steps must be >= 1");
    }
    if cfg.minibatch_size < 2 {
        bail!("minibatch_size must be >= 2 (got {})", cfg.minibatch_size);
    }
    if cfg.eval_every_updates == 0 {
        bail!("eval_every_updates must be >= 1");
    }
    if cfg.epochs == 0 {
        bail!("epochs must be >= 1");
    }
    let batch_n = cfg
        .num_envs
        .checked_mul(cfg.rollout_steps)
        .ok_or_else(|| anyhow::anyhow!("batch_n overflow"))?;
    let batch_obs_elems = batch_n
        .checked_mul(OBS_DIM)
        .ok_or_else(|| anyhow::anyhow!("batch_obs_elems overflow"))?;
    let batch_mask_elems = batch_n
        .checked_mul(NUM_ACTIONS)
        .ok_or_else(|| anyhow::anyhow!("batch_mask_elems overflow"))?;
    if std::alloc::Layout::array::<f32>(batch_obs_elems).is_err() {
        bail!("batch_obs_elems allocation layout overflow");
    }
    if std::alloc::Layout::array::<bool>(batch_mask_elems).is_err() {
        bail!("batch_mask_elems allocation layout overflow");
    }
    if std::alloc::Layout::array::<i64>(batch_n).is_err() {
        bail!("batch_n allocation layout overflow");
    }
    let mc_ep_cap = batch_n
        .checked_mul(MC_EP_RING_BATCH_MULT)
        .ok_or_else(|| anyhow::anyhow!("mc_ep_cap overflow"))?
        .max(8192);
    let mc_ep_obs_elems = mc_ep_cap
        .checked_mul(OBS_DIM)
        .ok_or_else(|| anyhow::anyhow!("mc_ep_obs_elems overflow"))?;
    if std::alloc::Layout::array::<f32>(mc_ep_obs_elems).is_err() {
        bail!("mc_ep_obs_elems allocation layout overflow");
    }

    std::fs::create_dir_all(&cfg.out_dir)?;
    tch::manual_seed(cfg.seed as i64);
    let net = match resume_path {
        Some(p) => {
            let n = PolicyValueNet::load_from_path(p, cfg.device, None)?;
            println!("Resumed weights ({:?}) from {}", n.arch(), p.display());
            n
        }
        None => PolicyValueNet::new_with_arch(cfg.device, ModelArch::DEFAULT),
    };

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, ACTOR_WEIGHT_DECAY);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WEIGHT_DECAY);

    let mb = cfg.minibatch_size.min(batch_n).max(1);
    let mut ppo_graphs = match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() && batch_n >= mb && mb >= 2 => {
            let graph_mc_mb = (mb / 2).max(1) as i64;
            Some(PpoCudaGraphs::capture(
                dev_idx,
                mb as i64,
                graph_mc_mb,
                cfg.clip_eps,
                &net,
                &mut actor_opt,
                &mut critic_opt,
            ))
        }
        _ => None,
    };
    let use_graph = ppo_graphs.is_some();
    // When CUDA graphs are enabled, drop any partial tail minibatch (`len < mb`) so all
    // graph steps stay 2-stream and have identical actor/critic schedules and numerics.
    let n_mbs = if use_graph {
        (batch_n / mb).max(1)
    } else {
        batch_n.div_ceil(mb).max(1)
    };
    let mc_mb = (mb / 2).max(1);
    let mc_batch_n = if use_graph {
        n_mbs * mc_mb
    } else {
        (batch_n / 2).max(1)
    };
    let mc_obs_elems = mc_batch_n
        .checked_mul(OBS_DIM)
        .ok_or_else(|| anyhow::anyhow!("mc_obs_elems overflow"))?;
    if std::alloc::Layout::array::<f32>(mc_obs_elems).is_err() {
        bail!("mc_obs_elems allocation layout overflow");
    }

    let mut gpu_eval = match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() && cfg.num_envs <= MAX_GPU_BATCH => {
            Some(GpuEvalServer::capture(
                dev_idx,
                &net,
                CaptureMode::WithFull(cfg.num_envs),
            ))
        }
        _ => None,
    };

    let n_workers = if gpu_eval.is_some() {
        8usize.min(cfg.num_envs.div_ceil(8)).max(1)
    } else {
        rayon::current_num_threads()
            .min(cfg.num_envs.div_ceil(4))
            .max(1)
    };
    let worker_chunk_envs = cfg.num_envs.div_ceil(n_workers);
    let mut workers: Vec<RolloutWorker> = (0..n_workers)
        .filter_map(|w| {
            let start_e = w * worker_chunk_envs;
            let end_e = ((w + 1) * worker_chunk_envs).min(cfg.num_envs);
            (start_e < end_e).then(|| {
                RolloutWorker::new(
                    data,
                    start_e,
                    end_e - start_e,
                    cfg.num_envs,
                    cfg.rollout_steps,
                    cfg.seed,
                    w,
                )
            })
        })
        .collect();
    let worker_step_chunk = worker_chunk_envs * cfg.rollout_steps;

    let mut snapshot_bank = if let Some(ref p) = cfg.snapshot_bank_path {
        SnapshotBank::load_jsonl(p, data)?
    } else {
        SnapshotBank::new()
    };
    if cfg.snapshot_mode == SnapshotMode::V9
        && snapshot_bank.explore_random_len() < EXPLORE_SEED_COUNT
    {
        let needed = EXPLORE_SEED_COUNT - snapshot_bank.explore_random_len();
        for st in generate_explore_random(data, needed, cfg.seed ^ 0x51a9_7700) {
            snapshot_bank.push_explore(st);
        }
    }
    let mut recent_bust_rounds: VecDeque<usize> = VecDeque::with_capacity(BUST_WINDOW_CAP + 1);

    let mut action_rng = Rng::new(cfg.seed ^ 0x55aa_1234_9876_cafe);

    let total_updates = cfg.total_steps.div_ceil(batch_n).max(1);
    let warmup_updates = if total_updates < 10 {
        0
    } else {
        ((total_updates as f64) * 0.05).round().clamp(1.0, 20.0) as usize
    };
    let lr_min = cfg.lr * 0.05;
    let bin_edges_t = make_value_bin_edges(cfg.device);

    let mc_rnd_cap = 2 * batch_n;
    let mut mc_ep_obs_ring: Vec<f32> = Vec::new();
    let mut mc_ep_vr_ring: Vec<f32> = Vec::new();
    let mut mc_ep_clr_ring: Vec<f32> = Vec::new();
    let mut mc_ep_nd_ring: Vec<f32> = Vec::new();
    let mut mc_ep_round_ring: Vec<u8> = Vec::new();
    let mut mc_ep_cursor: usize = 0;
    let mut mc_rnd_obs_ring: Vec<f32> = Vec::new();
    let mut mc_rnd_y_ring: Vec<f32> = Vec::new();
    let mut mc_rnd_round_ring: Vec<u8> = Vec::new();
    let mut mc_rnd_cursor: usize = 0;
    let mut completed_mc_eps: usize = 0;
    #[cfg(test)]
    if let Some(seed) = test_seed {
        assert_eq!(seed.rnd_obs.len(), seed.rnd_y.len() * OBS_DIM);
        assert_eq!(seed.rnd_round.len(), seed.rnd_y.len());
        assert_eq!(seed.ep_obs.len(), seed.ep_clr.len() * OBS_DIM);
        assert_eq!(seed.ep_vr.len(), seed.ep_clr.len());
        assert_eq!(seed.ep_nd.len(), seed.ep_clr.len());
        assert_eq!(seed.ep_round.len(), seed.ep_clr.len());
        mc_rnd_obs_ring = seed.rnd_obs;
        mc_rnd_y_ring = seed.rnd_y;
        mc_rnd_round_ring = seed.rnd_round;
        mc_rnd_cursor = mc_rnd_y_ring.len() % mc_rnd_cap;
        mc_ep_obs_ring = seed.ep_obs;
        mc_ep_vr_ring = seed.ep_vr;
        mc_ep_clr_ring = seed.ep_clr;
        mc_ep_nd_ring = seed.ep_nd;
        mc_ep_round_ring = seed.ep_round;
        mc_ep_cursor = mc_ep_clr_ring.len() % mc_ep_cap;
        completed_mc_eps = seed.completed_mc_eps;
    }

    let use_cuda_dma = matches!(cfg.device, Device::Cuda(_)) && pukey_cuda::is_available();
    // Drop order invariant: GPU destination tensors MUST be declared before pinned host buffers
    // so `Pinned*Buf::drop` waits for any in-flight async H2D DMA while the GPU tensors live.
    let obs_gpu = use_cuda_dma
        .then(|| Tensor::empty([batch_n as i64, OBS_DIM as i64], (Kind::Float, cfg.device)));
    let mask_gpu = use_cuda_dma.then(|| {
        Tensor::empty(
            [batch_n as i64, NUM_ACTIONS as i64],
            (Kind::Bool, cfg.device),
        )
    });
    let mc_rnd_obs_gpu = use_cuda_dma.then(|| {
        Tensor::empty(
            [mc_batch_n as i64, OBS_DIM as i64],
            (Kind::Float, cfg.device),
        )
    });
    let mc_ep_obs_gpu = use_cuda_dma.then(|| {
        Tensor::empty(
            [mc_batch_n as i64, OBS_DIM as i64],
            (Kind::Float, cfg.device),
        )
    });

    let mut obs_pin = use_cuda_dma.then(|| PinnedF32Buf::new(batch_obs_elems));
    let mut mask_pin = use_cuda_dma.then(|| PinnedBoolBuf::new(batch_mask_elems));
    let mut mc_rnd_obs_pin = use_cuda_dma.then(|| PinnedF32Buf::new(mc_obs_elems));
    let mut mc_ep_obs_pin = use_cuda_dma.then(|| PinnedF32Buf::new(mc_obs_elems));

    let mut obs_heap = (!use_cuda_dma).then(|| vec![0.0f32; batch_obs_elems]);
    let mut mask_heap = (!use_cuda_dma).then(|| vec![false; batch_mask_elems]);
    let mut mc_rnd_obs_heap = (!use_cuda_dma).then(|| vec![0.0f32; mc_obs_elems]);
    let mut mc_ep_obs_heap = (!use_cuda_dma).then(|| vec![0.0f32; mc_obs_elems]);

    let mut act_buf = vec![0i64; batch_n];
    let mut old_lp_buf = vec![0.0f32; batch_n];
    let mut phase_buf = vec![0u8; batch_n];
    let mut choice_buf = vec![false; batch_n];
    let mut choice_f_buf = vec![0.0f32; batch_n];
    let mut adv_buf = vec![0.0f32; batch_n];
    let mut adv_round_buf = vec![0.0f32; batch_n];
    let mut adv_clear_buf = vec![0.0f32; batch_n];
    let mut adv_nd_buf = vec![0.0f32; batch_n];
    let mut ret_buf = vec![0.0f32; batch_n];

    let mut recent_rounds = Vec::new();
    let mut recent_clears = 0usize;
    let mut recent_eps = 0usize;
    let mut best_summary: Option<EvalSummary> = None;

    struct EvalSnapshot {
        update_num: usize,
        steps_done: usize,
        elapsed: f64,
        bank_crisis: usize,
        bank_milestone: usize,
        bank_explore: usize,
        cliff_target: usize,
        mc_rnd_len: usize,
        mc_ep_len: usize,
        mean_train_r: f64,
        clear_train: f64,
        pg_loss: f64,
        v_loss: f64,
        rnd_loss: f64,
        clr_loss: f64,
        nd_loss: f64,
        kl: f64,
        ent: f64,
        t_roll: f64,
        t_upd: f64,
    }

    let print_eval = |snap: &EvalSnapshot, summary: &EvalSummary, ev_dur: f64| {
        println!(
            "upd={:4}/{} steps={:8} ({:6.0} s/s) bank=({:4},{:4},{:3}) cliff=R{:2} mc={:6}/{:6} tr={:5.2}({:4.1}%) ev={:5.2} clr={:5.1}% nd={:5.1}% lp={:.2} t/R={:.2} lvl={:4.1} pg={:+.4} vf={:.3} r_bce={:.3} c_bce={:.3} nd_bce={:.3} kl={:.4} ent={:.3} [roll={:.1}s upd={:.1}s ev={:.1}s]",
            snap.update_num,
            total_updates,
            snap.steps_done,
            (snap.steps_done as f64) / snap.elapsed,
            snap.bank_crisis,
            snap.bank_milestone,
            snap.bank_explore,
            snap.cliff_target,
            snap.mc_rnd_len,
            snap.mc_ep_len,
            snap.mean_train_r,
            snap.clear_train,
            summary.mean_round,
            summary.clear_rate * 100.0,
            summary.zero_death_rate * 100.0,
            summary.mean_lp_remaining,
            summary.mean_turns_per_round,
            summary.mean_final_level,
            snap.pg_loss,
            snap.v_loss,
            snap.rnd_loss,
            snap.clr_loss,
            snap.nd_loss,
            snap.kl,
            snap.ent,
            snap.t_roll,
            snap.t_upd,
            ev_dur,
        );
    };

    let best_ot = cfg.out_dir.join("best.ot");
    let best_tmp = cfg.out_dir.join("best.ot.tmp");
    let best_metrics_path = cfg.out_dir.join("best_metrics.json");
    let cliff_metrics_path = cfg.out_dir.join("cliff_metrics.json");
    let latest_cliff_metrics_path = cfg.out_dir.join("latest_cliff_metrics.json");
    let snapshot_bank_path = cfg.out_dir.join("snapshot_bank.jsonl");
    let latest_ot = cfg.out_dir.join("latest.ot");
    let cliff_states: &[ChallengeState] = &cfg.cliff_states;
    let mut record_eval = |snap: &EvalSnapshot,
                           summary: EvalSummary,
                           cliff_sum: Option<CliffEvalSummary>,
                           ev_dur: f64,
                           src_ot: &Path|
     -> Result<()> {
        print_eval(snap, &summary, ev_dur);
        if let Some(ref cs) = cliff_sum {
            println!("  {}", format_cliff_summary(cs));
            write_cliff_metrics_json(&latest_cliff_metrics_path, cs)?;
        }
        let better = summary.episodes > 0
            && best_summary
                .as_ref()
                .is_none_or(|b| is_better_eval(&summary, b));
        if better {
            best_summary = Some(summary.clone());
            std::fs::copy(src_ot, &best_tmp)?;
            std::fs::rename(&best_tmp, &best_ot)?;
            write_metrics_json(&best_metrics_path, &summary)?;
            if let Some(ref cs) = cliff_sum {
                write_cliff_metrics_json(&cliff_metrics_path, cs)?;
            }
        }
        Ok(())
    };

    let start = Instant::now();
    let mut t_roll_acc = 0.0f64;
    let mut t_upd_acc = 0.0f64;
    let run_res: Result<()> = (|| -> Result<()> {
        for update in 0..total_updates {
            let progress = (update as f64) / (total_updates.max(1) as f64);
            let cur_lr = if warmup_updates > 0 && update < warmup_updates {
                let frac = ((update + 1) as f64) / (warmup_updates as f64);
                lr_min + (cfg.lr - lr_min) * frac
            } else {
                let decay_steps = total_updates.saturating_sub(warmup_updates).max(1) as f64;
                let t = (update.saturating_sub(warmup_updates) as f64) / decay_steps;
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * t.clamp(0.0, 1.0)).cos());
                lr_min + (cfg.lr - lr_min) * cosine
            };
            let cur_ent = cfg.ent_start + (cfg.ent_end - cfg.ent_start) * progress;

            snapshot_bank.advance_clock_and_expire(RECENT_CRISIS_TTL);

            let t_roll = Instant::now();

            // Dynamic cliff round = empirical p75 bust round (+2 round margin) from recent full runs.
            let cliff_target: Option<usize> = if recent_bust_rounds.len() >= MIN_BUSTS_FOR_CLIFF {
                let mut sorted: Vec<usize> = recent_bust_rounds.iter().copied().collect();
                sorted.sort_unstable();
                let p75 = sorted[((sorted.len() * 3) / 4).min(sorted.len() - 1)];
                let target = (p75 + 2).min(MAX_PREFIX_TARGET_ROUND);
                (p75 < MAX_PREFIX_TARGET_ROUND).then_some(target)
            } else {
                None
            };

            // 1+2. Outer-parallel worker-local rollout + bootstrap + GAE (GPU-coalesced on CUDA,
            // single-barrier Rayon on CPU/MPS).
            let rollout_params = RolloutParams {
                data,
                snapshot_bank: &snapshot_bank,
                snapshot_mode: cfg.snapshot_mode,
                cliff_target,
                rollout_steps: cfg.rollout_steps,
                gae_lambda: cfg.gae_lambda,
            };
            let events: Vec<WorkerEvents> = {
                let (obs_buf, mask_buf) = if use_cuda_dma {
                    (
                        obs_pin.as_mut().unwrap().as_mut_slice(),
                        mask_pin.as_mut().unwrap().as_mut_slice(),
                    )
                } else {
                    (
                        obs_heap.as_mut().unwrap().as_mut_slice(),
                        mask_heap.as_mut().unwrap().as_mut_slice(),
                    )
                };
                if let Some(ref mut server) = gpu_eval {
                    run_rollout_gpu_direct(
                        &mut workers,
                        server,
                        &rollout_params,
                        cfg.num_envs,
                        worker_chunk_envs,
                        worker_step_chunk,
                        obs_buf,
                        mask_buf,
                        &mut act_buf,
                        &mut old_lp_buf,
                        &mut phase_buf,
                        &mut choice_buf,
                        &mut adv_buf,
                        &mut adv_round_buf,
                        &mut adv_clear_buf,
                        &mut adv_nd_buf,
                        &mut ret_buf,
                    )
                } else {
                    let cpu_net = cpu_net_from_model(&net);
                    run_rollout_workers_cpu(
                        &mut workers,
                        EvalBackend::Cpu(&cpu_net),
                        &rollout_params,
                        worker_step_chunk,
                        obs_buf,
                        mask_buf,
                        &mut act_buf,
                        &mut old_lp_buf,
                        &mut phase_buf,
                        &mut choice_buf,
                        &mut adv_buf,
                        &mut adv_round_buf,
                        &mut adv_clear_buf,
                        &mut adv_nd_buf,
                        &mut ret_buf,
                    )
                }
            };

            for ev in events {
                for seg in ev.rnd_segs {
                    push_rnd_segment(
                        &mut mc_rnd_obs_ring,
                        &mut mc_rnd_y_ring,
                        &mut mc_rnd_round_ring,
                        &mut mc_rnd_cursor,
                        mc_rnd_cap,
                        &seg,
                    );
                }
                for seg in ev.ep_segs {
                    push_ep_segment(
                        &mut mc_ep_obs_ring,
                        &mut mc_ep_vr_ring,
                        &mut mc_ep_clr_ring,
                        &mut mc_ep_nd_ring,
                        &mut mc_ep_round_ring,
                        &mut mc_ep_cursor,
                        mc_ep_cap,
                        &seg,
                    );
                }
                completed_mc_eps += ev.completed_mc_eps;
                for r in ev.bust_rounds {
                    if recent_bust_rounds.len() >= BUST_WINDOW_CAP {
                        recent_bust_rounds.pop_front();
                    }
                    recent_bust_rounds.push_back(r);
                }
                for st in ev.new_crisis {
                    snapshot_bank.push_crisis(st);
                }
                for (st, src) in ev.new_milestones {
                    snapshot_bank.push_milestone(st, src);
                }
                recent_rounds.extend(ev.recent_rounds);
                recent_clears += ev.recent_clears;
                recent_eps += ev.recent_eps;
            }

            // Activate Outer `P_clear` and `P_nd` advantages once the episode MC ring has real signal.
            let min_mc_eps = (cfg.num_envs / 2).max(1);
            let mc_clr_pos = mc_ep_clr_ring.iter().filter(|&&y| y > 0.5).count();
            let mc_nd_pos = mc_ep_nd_ring.iter().filter(|&&y| y > 0.5).count();
            let has_clear_signal = completed_mc_eps >= min_mc_eps
                && !mc_ep_clr_ring.is_empty()
                && mc_clr_pos * 100 >= mc_ep_clr_ring.len()
                && mc_clr_pos < mc_ep_clr_ring.len();
            let has_nd_signal = completed_mc_eps >= min_mc_eps
                && !mc_ep_nd_ring.is_empty()
                && mc_nd_pos * 100 >= mc_ep_nd_ring.len()
                && mc_nd_pos < mc_ep_nd_ring.len();

            // Normalize all 4 separated Inner/Outer advantages per phase strictly over choice steps.
            let mut g_cnt = 0usize;
            let mut p_cnt = [0usize; 6];
            let mut g_sum = [0.0f64; 4];
            let mut g_sum2 = [0.0f64; 4];
            let mut p_sum = [[0.0f64; 4]; 6];
            let mut p_sum2 = [[0.0f64; 4]; 6];
            for i in 0..batch_n {
                if choice_buf[i] {
                    let vals = [
                        adv_buf[i] as f64,
                        adv_round_buf[i] as f64,
                        adv_clear_buf[i] as f64,
                        adv_nd_buf[i] as f64,
                    ];
                    let p = (phase_buf[i] as usize).min(5);
                    g_cnt += 1;
                    p_cnt[p] += 1;
                    for k in 0..4 {
                        g_sum[k] += vals[k];
                        g_sum2[k] += vals[k] * vals[k];
                        p_sum[p][k] += vals[k];
                        p_sum2[p][k] += vals[k] * vals[k];
                    }
                }
            }
            let global_stats: [(f64, f64); 4] =
                std::array::from_fn(|k| mean_std_from_moments(g_sum[k], g_sum2[k], g_cnt));
            let mut phase_stats = [global_stats; 6];
            for p in 0..6 {
                if p_cnt[p] >= MIN_PHASE_NORM_SAMPLES {
                    for k in 0..4 {
                        phase_stats[p][k] =
                            mean_std_from_moments(p_sum[p][k], p_sum2[p][k], p_cnt[p]);
                    }
                }
            }
            for i in 0..batch_n {
                if choice_buf[i] {
                    let p = (phase_buf[i] as usize).min(5);
                    let st = &phase_stats[p];
                    let mut a_norm = ((adv_buf[i] as f64 - st[0].0) / st[0].1) as f32;
                    let a_rnd = ((adv_round_buf[i] as f64 - st[1].0)
                        / st[1].1.max(SURV_ADV_STD_FLOOR)) as f32;
                    a_norm += INNER_ADV_COEF * a_rnd;
                    if has_clear_signal {
                        let a_clr = ((adv_clear_buf[i] as f64 - st[2].0)
                            / st[2].1.max(SURV_ADV_STD_FLOOR))
                            as f32;
                        a_norm += CLEAR_ADV_COEF * a_clr;
                    }
                    if has_nd_signal {
                        let a_nd = ((adv_nd_buf[i] as f64 - st[3].0)
                            / st[3].1.max(SURV_ADV_STD_FLOOR))
                            as f32;
                        a_norm += ND_ADV_COEF * a_nd;
                    }
                    adv_buf[i] = a_norm;
                    choice_f_buf[i] = 1.0;
                } else {
                    adv_buf[i] = 0.0;
                    choice_f_buf[i] = 0.0;
                }
            }

            t_roll_acc += t_roll.elapsed().as_secs_f64();
            let t_upd = Instant::now();

            // 3. Upload rollout tensors + fresh MC clear targets and run pre-shuffled PPO updates.
            // Kick off async H2D DMA for `obs_t` and `mask_t` FIRST so PCIe transfers overlap
            // with parallel CPU MC ring gathering below.
            let dev = cfg.device;
            let (obs_t, mask_t) = if use_cuda_dma {
                let o_gpu = obs_gpu.as_ref().unwrap();
                let m_gpu = mask_gpu.as_ref().unwrap();
                obs_pin
                    .as_ref()
                    .unwrap()
                    .copy_to_tensor_async(o_gpu, batch_obs_elems);
                mask_pin
                    .as_ref()
                    .unwrap()
                    .copy_to_tensor_async(m_gpu, batch_mask_elems);
                (o_gpu.shallow_clone(), m_gpu.shallow_clone())
            } else {
                (
                    Tensor::from_slice(obs_heap.as_ref().unwrap())
                        .view([batch_n as i64, OBS_DIM as i64])
                        .to_device(dev),
                    Tensor::from_slice(mask_heap.as_ref().unwrap())
                        .view([batch_n as i64, NUM_ACTIONS as i64])
                        .to_device(dev),
                )
            };

            let mut sample_rnd_ring =
                |ring_obs: &[f32], ring_y: &[f32], ring_round: &[u8], rng: &mut Rng| {
                    let n_ring = ring_y.len();
                    let take_n = if use_graph {
                        mc_batch_n
                    } else {
                        n_ring.min(mc_batch_n)
                    };
                    let idxs = weighted_round_sample_indices(ring_round, take_n, rng);
                    let s_y: Vec<f32> = idxs.par_iter().map(|&idx| ring_y[idx]).collect();
                    let (obs_out, did_dma) = gather_and_upload_obs(
                        ring_obs,
                        &idxs,
                        mc_rnd_obs_pin.as_mut(),
                        mc_rnd_obs_gpu.as_ref(),
                        mc_rnd_obs_heap.as_mut(),
                        dev,
                    );
                    let y_out = Tensor::from_slice(&s_y).to_device(dev);
                    (obs_out, y_out, take_n, did_dma)
                };
            let mut sample_ep_ring = |rng: &mut Rng| {
                let n_ring = mc_ep_clr_ring.len();
                let take_n = if use_graph {
                    mc_batch_n
                } else {
                    n_ring.min(mc_batch_n)
                };
                // Early-round weighted stratified sampling so scarce R1..R26 crisis steps
                // receive higher critic gradient priority than trivial late-game rounds.
                let idxs = weighted_round_sample_indices(&mc_ep_round_ring, take_n, rng);
                let s_vr: Vec<f32> = idxs.par_iter().map(|&idx| mc_ep_vr_ring[idx]).collect();
                let s_clr: Vec<f32> = idxs.par_iter().map(|&idx| mc_ep_clr_ring[idx]).collect();
                let s_nd: Vec<f32> = idxs.par_iter().map(|&idx| mc_ep_nd_ring[idx]).collect();
                let (obs_out, did_dma) = gather_and_upload_obs(
                    &mc_ep_obs_ring,
                    &idxs,
                    mc_ep_obs_pin.as_mut(),
                    mc_ep_obs_gpu.as_ref(),
                    mc_ep_obs_heap.as_mut(),
                    dev,
                );
                let vr_t = Tensor::from_slice(&s_vr).to_device(dev);
                let vr_probs_t = hl_gauss_targets(&vr_t, &bin_edges_t);
                (
                    obs_out,
                    vr_probs_t,
                    Tensor::from_slice(&s_clr).to_device(dev),
                    Tensor::from_slice(&s_nd).to_device(dev),
                    take_n,
                    did_dma,
                )
            };
            let (mc_rnd_tensors, _mc_rnd_dma) = if !mc_rnd_y_ring.is_empty() {
                let (o, y, n, dma) = sample_rnd_ring(
                    &mc_rnd_obs_ring,
                    &mc_rnd_y_ring,
                    &mc_rnd_round_ring,
                    &mut action_rng,
                );
                (Some((o, y, n)), dma)
            } else {
                (None, false)
            };
            let (mc_ep_tensors, _mc_ep_dma) =
                if completed_mc_eps >= min_mc_eps && !mc_ep_clr_ring.is_empty() {
                    let (o, vr, clr, nd, n, dma) = sample_ep_ring(&mut action_rng);
                    (Some((o, vr, clr, nd, n)), dma)
                } else {
                    (None, false)
                };
            #[cfg(test)]
            if let Some(t) = test_telemetry.as_deref_mut() {
                if _mc_rnd_dma {
                    t.mc_rnd_dma_copies += 1;
                }
                if _mc_ep_dma {
                    t.mc_ep_dma_copies += 1;
                }
            }

            let act_t = Tensor::from_slice(&act_buf).to_device(dev);
            let old_lp_t = Tensor::from_slice(&old_lp_buf).to_device(dev);
            let adv_t = Tensor::from_slice(&adv_buf).to_device(dev);
            let ret_t = Tensor::from_slice(&ret_buf).to_device(dev);
            let target_probs_t = hl_gauss_targets(&ret_t, &bin_edges_t);
            let choice_f_t = Tensor::from_slice(&choice_f_buf).to_device(dev);

            let mut pg_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut vf_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut rnd_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut clr_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut nd_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut ent_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut kl_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut actor_batches = 0usize;
            let mut vf_batches = 0usize;
            let mut rnd_batches = 0usize;
            let mut clr_batches = 0usize;
            let mut nd_batches = 0usize;
            let mut kl_batches = 0usize;

            let has_rnd = mc_rnd_tensors.is_some();
            let has_ep = mc_ep_tensors.is_some();
            if let Some(ref mut g) = ppo_graphs {
                let cw = [
                    if has_ep {
                        (0.5 * cfg.value_coef) as f32
                    } else {
                        cfg.value_coef as f32
                    },
                    if has_ep {
                        (0.5 * cfg.value_coef) as f32
                    } else {
                        0.0
                    },
                    if has_rnd { cfg.clear_coef as f32 } else { 0.0 },
                    if has_ep { cfg.clear_coef as f32 } else { 0.0 },
                    if has_ep { cfg.clear_coef as f32 } else { 0.0 },
                ];
                let ent_t = Tensor::from_slice(&[cur_ent as f32]).to_device(dev);
                let cw_t = Tensor::from_slice(&cw).to_device(dev);
                tch::no_grad(|| {
                    g.a_ent_gpu.copy_(&ent_t);
                    g.c_weights_gpu.copy_(&cw_t);
                    let _ = g.a_pg_acc.zero_();
                    let _ = g.a_ent_acc.zero_();
                    let _ = g.c_vf_acc.zero_();
                    let _ = g.c_rnd_acc.zero_();
                    let _ = g.c_clr_acc.zero_();
                    let _ = g.c_nd_acc.zero_();
                });
            }

            let mut actor_stopped = resume_path.is_some()
                && total_updates >= 10
                && update < RESUME_CRITIC_WARMUP_UPDATES;

            let full_mbs_per_epoch = batch_n / mb;
            for _epoch in 0..cfg.epochs {
                let perm_t = device_randperm(batch_n as i64, dev);
                let shuf_obs = obs_t.index_select(0, &perm_t);
                let shuf_mask = mask_t.index_select(0, &perm_t);
                let shuf_act = act_t.index_select(0, &perm_t).unsqueeze(-1);
                let shuf_old_lp = old_lp_t.index_select(0, &perm_t);
                let shuf_adv = adv_t.index_select(0, &perm_t);
                let shuf_target_probs = target_probs_t.index_select(0, &perm_t);
                let shuf_choice_f = choice_f_t.index_select(0, &perm_t);

                let shuf_mc_rnd = mc_rnd_tensors.as_ref().map(|(mo, my, n)| {
                    let pt = device_randperm(*n as i64, dev);
                    (mo.index_select(0, &pt), my.index_select(0, &pt), *n)
                });
                let shuf_mc_ep = mc_ep_tensors.as_ref().map(|(mo, mvr, mclr, mnd, n)| {
                    let pt = device_randperm(*n as i64, dev);
                    (
                        mo.index_select(0, &pt),
                        mvr.index_select(0, &pt),
                        mclr.index_select(0, &pt),
                        mnd.index_select(0, &pt),
                        *n,
                    )
                });

                let (actor_sched, critic_sched) = if ppo_graphs.is_some() && full_mbs_per_epoch > 0
                {
                    let lrs = vec![cur_lr; full_mbs_per_epoch];
                    let a_s = (!actor_stopped).then(|| actor_opt.build_step_schedule(&lrs));
                    let c_s = Some(critic_opt.build_step_schedule(&lrs));
                    (a_s, c_s)
                } else {
                    (None, None)
                };

                let mut epoch_kl_acc = Tensor::zeros([], (Kind::Float, dev));
                if let Some(ref mut g) = ppo_graphs {
                    tch::no_grad(|| {
                        let _ = g.a_epoch_kl_acc.zero_();
                    });
                    // Fork `critic_stream` after `shuf_*` and `critic_sched` are ready on default stream.
                    g.fork_ev.record_current(g.dev_idx);
                    g.critic_stream
                        .with_current(|| g.fork_ev.wait_on_current(g.dev_idx));
                }
                let mut epoch_kl_batches = 0usize;
                let mut start_idx = 0i64;
                let mut mb_idx = 0usize;
                let mut used_critic_stream = false;
                while start_idx < batch_n as i64 {
                    let len = (mb as i64).min(batch_n as i64 - start_idx);
                    let b_obs = shuf_obs.narrow(0, start_idx, len);
                    let b_mask = shuf_mask.narrow(0, start_idx, len);
                    let b_act = shuf_act.narrow(0, start_idx, len);
                    let b_old_lp = shuf_old_lp.narrow(0, start_idx, len);
                    let b_adv = shuf_adv.narrow(0, start_idx, len);
                    let b_target_probs = shuf_target_probs.narrow(0, start_idx, len);
                    let b_choice_f = shuf_choice_f.narrow(0, start_idx, len);

                    let rnd_slice = shuf_mc_rnd.as_ref().and_then(|(mo, my, n)| {
                        let s = (mb_idx * (*n)) / n_mbs;
                        let e = (((mb_idx + 1) * (*n)) / n_mbs).min(*n);
                        if e > s {
                            let sl = (e - s) as i64;
                            Some((mo.narrow(0, s as i64, sl), my.narrow(0, s as i64, sl), sl))
                        } else {
                            None
                        }
                    });
                    let ep_slice = shuf_mc_ep.as_ref().and_then(|(mo, mvr, mclr, mnd, n)| {
                        let s = (mb_idx * (*n)) / n_mbs;
                        let e = (((mb_idx + 1) * (*n)) / n_mbs).min(*n);
                        if e > s {
                            let sl = (e - s) as i64;
                            Some((
                                mo.narrow(0, s as i64, sl),
                                mvr.narrow(0, s as i64, sl),
                                mclr.narrow(0, s as i64, sl),
                                mnd.narrow(0, s as i64, sl),
                                sl,
                            ))
                        } else {
                            None
                        }
                    });

                    if let Some(ref mut g) = ppo_graphs {
                        if len < g.mb {
                            // Partial tail minibatch dropped under CUDA Graphs (matches `n_mbs = batch_n / mb`).
                            start_idx += len;
                            mb_idx += 1;
                            continue;
                        }
                        // Enqueue Critic graph on `critic_stream` concurrently with Actor on default stream.
                        let c_sched = critic_sched.as_ref().unwrap();
                        g.critic_stream.with_current(|| {
                            tch::no_grad(|| {
                                g.c_cat_obs.narrow(0, 0, g.mb).copy_(&b_obs);
                                g.c_target_probs.copy_(&b_target_probs);
                                if let Some((ro, ry, _)) = &rnd_slice {
                                    g.c_cat_obs.narrow(0, g.mb, g.mc_mb).copy_(ro);
                                    g.c_rnd_y.copy_(ry);
                                }
                                if let Some((eo, evr, eclr, end, _)) = &ep_slice {
                                    g.c_cat_obs.narrow(0, g.mb + g.mc_mb, g.mc_mb).copy_(eo);
                                    g.c_mc_vr_target_probs.copy_(evr);
                                    g.c_clr_y.copy_(eclr);
                                    g.c_nd_y.copy_(end);
                                }
                            });
                            critic_opt.load_scheduled_step(c_sched, mb_idx);
                            g.critic_graph.replay();
                        });
                        used_critic_stream = true;
                        vf_batches += 1;
                        if has_rnd {
                            rnd_batches += 1;
                        }
                        if has_ep {
                            clr_batches += 1;
                            nd_batches += 1;
                        }

                        if !actor_stopped {
                            let a_sched = actor_sched.as_ref().unwrap();
                            tch::no_grad(|| {
                                g.a_obs.copy_(&b_obs);
                                g.a_mask.copy_(&b_mask);
                                g.a_act.copy_(&b_act);
                                g.a_old_lp.copy_(&b_old_lp);
                                g.a_adv.copy_(&b_adv);
                                g.a_choice_f.copy_(&b_choice_f);
                            });
                            actor_opt.load_scheduled_step(a_sched, mb_idx);
                            g.actor_graph.replay();
                            epoch_kl_batches += 1;
                            actor_batches += 1;
                        }
                    } else {
                        if !actor_stopped {
                            let b_choice_sum = b_choice_f.sum(Kind::Float).clamp_min(1.0);
                            let log_probs = net.forward_actor(&b_obs, &b_mask);
                            let new_lp = log_probs.gather(1, &b_act, false).squeeze_dim(-1);
                            let log_ratio = &new_lp - &b_old_lp;
                            let ratio = log_ratio.exp();

                            let kl_elem = ((&ratio - 1.0) - &log_ratio) * &b_choice_f;
                            let approx_kl_t = kl_elem.sum(Kind::Float) / &b_choice_sum;
                            epoch_kl_acc += approx_kl_t.detach();
                            epoch_kl_batches += 1;

                            let surr1 = &ratio * &b_adv;
                            let surr2 =
                                ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * &b_adv;
                            let policy_loss = -(surr1.minimum(&surr2) * &b_choice_f)
                                .sum(Kind::Float)
                                / &b_choice_sum;

                            let probs = log_probs.exp();
                            let safe_term = (&probs * &log_probs).where_scalarother(&b_mask, 0.0);
                            let ent_elem =
                                -safe_term.sum_dim_intlist([-1].as_slice(), false, Kind::Float);
                            let entropy =
                                (&ent_elem * &b_choice_f).sum(Kind::Float) / &b_choice_sum;

                            let actor_loss = &policy_loss - cur_ent * &entropy;
                            actor_opt.backward_step(&actor_loss, cur_lr, 0.5);

                            pg_acc += policy_loss.detach();
                            ent_acc += entropy.detach();
                            actor_batches += 1;
                        }

                        // Fused single forward_critic call for HL-Gauss v_rounds + v_round + p_clear + p_nd.
                        let mut cat_parts: Vec<&Tensor> = Vec::with_capacity(3);
                        cat_parts.push(&b_obs);
                        if let Some((ro, _, _)) = &rnd_slice {
                            cat_parts.push(ro);
                        }
                        if let Some((eo, _, _, _, _)) = &ep_slice {
                            cat_parts.push(eo);
                        }
                        let cat_obs = if cat_parts.len() == 1 {
                            b_obs.shallow_clone()
                        } else {
                            Tensor::cat(&cat_parts, 0)
                        };
                        let (all_v_logits, all_rnd_logits, all_clr_logits, all_nd_logits) =
                            net.forward_critic_logits(&cat_obs);

                        let value_logits = all_v_logits.narrow(0, 0, len);
                        let value_log_probs = value_logits.log_softmax(-1, Kind::Float);
                        let td_val_loss = -(b_target_probs * value_log_probs)
                            .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                            .mean(Kind::Float);

                        let td_w = if ep_slice.is_some() {
                            0.5 * cfg.value_coef
                        } else {
                            cfg.value_coef
                        };
                        let mut critic_loss = td_w * &td_val_loss;
                        let mut offset = len;

                        if let Some((_, b_mc_y, sl)) = &rnd_slice {
                            let mc_rnd_logits = all_rnd_logits.narrow(0, offset, *sl);
                            let rnd_loss = bce_with_logits_mean(&mc_rnd_logits, b_mc_y);
                            critic_loss = &critic_loss + cfg.clear_coef * &rnd_loss;
                            rnd_acc += rnd_loss.detach();
                            rnd_batches += 1;
                            offset += *sl;
                        }
                        if let Some((_, b_mc_vr_probs, b_mc_clr, b_mc_nd, sl)) = &ep_slice {
                            let mc_val_logits = all_v_logits.narrow(0, offset, *sl);
                            let mc_val_lp = mc_val_logits.log_softmax(-1, Kind::Float);
                            let mc_val_loss = -(b_mc_vr_probs * mc_val_lp)
                                .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                                .mean(Kind::Float);

                            let mc_clr_logits = all_clr_logits.narrow(0, offset, *sl);
                            let clear_loss = bce_with_logits_mean(&mc_clr_logits, b_mc_clr);

                            let mc_nd_logits = all_nd_logits.narrow(0, offset, *sl);
                            let nd_loss = cond_nd_bce_mean(&mc_nd_logits, b_mc_clr, b_mc_nd);

                            critic_loss = &critic_loss
                                + (0.5 * cfg.value_coef) * &mc_val_loss
                                + cfg.clear_coef * &clear_loss
                                + cfg.clear_coef * &nd_loss;
                            clr_acc += clear_loss.detach();
                            clr_batches += 1;
                            nd_acc += nd_loss.detach();
                            nd_batches += 1;
                        }

                        critic_opt.backward_step(&critic_loss, cur_lr, 0.5);

                        vf_acc += td_val_loss.detach();
                        vf_batches += 1;
                    }

                    start_idx += len;
                    mb_idx += 1;
                }

                if used_critic_stream && let Some(ref g) = ppo_graphs {
                    // Join `critic_stream` back onto default stream BEFORE `shuf_*` drop so
                    // LibTorch's caching allocator never reuses blocks while `critic_stream` reads them.
                    g.critic_stream
                        .with_current(|| g.join_ev.record_current(g.dev_idx));
                    g.join_ev.wait_on_current(g.dev_idx);
                }

                if epoch_kl_batches > 0 {
                    if let Some(ref g) = ppo_graphs {
                        epoch_kl_acc += &g.a_epoch_kl_acc;
                    }
                    kl_acc += &epoch_kl_acc;
                    kl_batches += epoch_kl_batches;
                    let epoch_kl = f64::try_from(&epoch_kl_acc).unwrap_or(f64::INFINITY)
                        / (epoch_kl_batches as f64);
                    if !epoch_kl.is_finite() || epoch_kl > TARGET_KL {
                        actor_stopped = true;
                    }
                }
            }

            if let Some(ref g) = ppo_graphs {
                pg_acc += &g.a_pg_acc;
                ent_acc += &g.a_ent_acc;
                vf_acc += &g.c_vf_acc;
                if has_rnd {
                    rnd_acc += &g.c_rnd_acc;
                }
                if has_ep {
                    clr_acc += &g.c_clr_acc;
                    nd_acc += &g.c_nd_acc;
                }
            }

            let last_pg_loss = if actor_batches > 0 {
                f64::try_from(&pg_acc).unwrap_or(0.0) / (actor_batches as f64)
            } else {
                0.0
            };
            let last_v_loss = if vf_batches > 0 {
                f64::try_from(&vf_acc).unwrap_or(0.0) / (vf_batches as f64)
            } else {
                0.0
            };
            let last_rnd_loss = if rnd_batches > 0 {
                f64::try_from(&rnd_acc).unwrap_or(0.0) / (rnd_batches as f64)
            } else {
                0.0
            };
            let last_clr_loss = if clr_batches > 0 {
                f64::try_from(&clr_acc).unwrap_or(0.0) / (clr_batches as f64)
            } else {
                0.0
            };
            let last_nd_loss = if nd_batches > 0 {
                f64::try_from(&nd_acc).unwrap_or(0.0) / (nd_batches as f64)
            } else {
                0.0
            };
            let last_ent = if actor_batches > 0 {
                f64::try_from(&ent_acc).unwrap_or(0.0) / (actor_batches as f64)
            } else {
                0.0
            };
            let last_kl = if kl_batches > 0 {
                f64::try_from(&kl_acc).unwrap_or(0.0) / (kl_batches as f64)
            } else {
                0.0
            };
            t_upd_acc += t_upd.elapsed().as_secs_f64();

            let steps_done = ((update + 1) * batch_n).min(cfg.total_steps);
            let is_last = update + 1 == total_updates;
            if (update + 1).is_multiple_of(cfg.eval_every_updates) || is_last {
                if !snapshot_bank.is_empty() {
                    snapshot_bank.save_jsonl(&snapshot_bank_path)?;
                }

                let mean_train_r = if recent_rounds.is_empty() {
                    0.0
                } else {
                    recent_rounds.iter().sum::<f64>() / (recent_rounds.len() as f64)
                };
                let clear_train = if recent_eps > 0 {
                    (recent_clears as f64) * 100.0 / (recent_eps as f64)
                } else {
                    0.0
                };
                let snap = EvalSnapshot {
                    update_num: update + 1,
                    steps_done,
                    elapsed: start.elapsed().as_secs_f64().max(1e-6),
                    bank_crisis: snapshot_bank.recent_crisis_len(),
                    bank_milestone: snapshot_bank.milestone_len(),
                    bank_explore: snapshot_bank.explore_random_len(),
                    cliff_target: cliff_target.unwrap_or(0),
                    mc_rnd_len: mc_rnd_y_ring.len(),
                    mc_ep_len: mc_ep_clr_ring.len(),
                    mean_train_r,
                    clear_train,
                    pg_loss: last_pg_loss,
                    v_loss: last_v_loss,
                    rnd_loss: last_rnd_loss,
                    clr_loss: last_clr_loss,
                    nd_loss: last_nd_loss,
                    kl: last_kl,
                    ent: last_ent,
                    t_roll: t_roll_acc,
                    t_upd: t_upd_acc,
                };
                t_roll_acc = 0.0;
                t_upd_acc = 0.0;
                recent_rounds.clear();
                recent_clears = 0;
                recent_eps = 0;

                {
                    let _ema = EmaSwapGuard::enter(&mut actor_opt, &mut critic_opt);
                    net.save(&latest_ot)?;
                    let t_eval = Instant::now();
                    let (summary, cliff_sum) = if let Some(ref mut server) = gpu_eval {
                        let (summary, _) = eval_greedy_policy_gpu(
                            data,
                            server,
                            cfg.eval_episodes,
                            PPO_VAL_SEED,
                            None,
                        );
                        #[cfg(test)]
                        if let Some(t) = test_telemetry.as_deref_mut() {
                            t.gpu_eval_updates.push(update + 1);
                        }
                        let cliff_sum = (!cliff_states.is_empty()).then(|| {
                            server.serve_while(|client| {
                                eval_cliff_snapshots_gpu(
                                    data,
                                    EvalBackend::Gpu(client),
                                    cliff_states,
                                    AgentMode::Policy,
                                    PPO_VAL_SEED,
                                )
                            })
                        });
                        #[cfg(test)]
                        if cliff_sum.is_some()
                            && let Some(t) = test_telemetry.as_deref_mut()
                        {
                            t.gpu_cliff_updates.push(update + 1);
                        }
                        (summary, cliff_sum)
                    } else {
                        let eval_cpu = cpu_net_from_model(&net);
                        let (summary, _) = eval_greedy_policy(
                            data,
                            EvalBackend::Cpu(&eval_cpu),
                            cfg.eval_episodes,
                            PPO_VAL_SEED,
                            None,
                        );
                        let cliff_sum = (!cliff_states.is_empty()).then(|| {
                            eval_cliff_snapshots_gpu(
                                data,
                                EvalBackend::Cpu(&eval_cpu),
                                cliff_states,
                                AgentMode::Policy,
                                PPO_VAL_SEED,
                            )
                        });
                        (summary, cliff_sum)
                    };
                    let ev_dur = t_eval.elapsed().as_secs_f64();
                    record_eval(&snap, summary, cliff_sum, ev_dur, &latest_ot)?;
                }
            }
        }
        Ok(())
    })();
    let _ = std::fs::remove_file(&best_tmp);
    run_res
}

fn write_cliff_metrics_json(path: &Path, summary: &CliffEvalSummary) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(summary)?)?;
    Ok(())
}

fn sample_categorical(log_probs: &[f32], mask: &[bool], rng: &mut Rng) -> usize {
    let mut max_lp = f32::NEG_INFINITY;
    for (i, &ok) in mask.iter().enumerate() {
        if ok && log_probs[i] > max_lp {
            max_lp = log_probs[i];
        }
    }
    let mut probs = [0.0f32; NUM_ACTIONS];
    let mut sum = 0.0f32;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            let p = (log_probs[i] - max_lp).exp();
            probs[i] = p;
            sum += p;
        }
    }
    if sum <= 0.0 {
        return mask.iter().position(|&ok| ok).unwrap_or(0);
    }
    let mut r = rng.next_f32() * sum;
    let mut fallback = 0usize;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            fallback = i;
            if r < probs[i] {
                return i;
            }
            r -= probs[i];
        }
    }
    fallback
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppo_rollout_env_milestone_rewind_and_survival_harvesting() {
        let data = GameData::load_default().unwrap();
        let bank = SnapshotBank::new();
        let params = RolloutParams {
            data: &data,
            snapshot_bank: &bank,
            snapshot_mode: SnapshotMode::V9,
            cliff_target: None,
            rollout_steps: 32,
            gae_lambda: 0.95,
        };
        let mut env = RolloutEnv::new(&data, 100);
        let mut rng = Rng::new(777);
        let mut next_seed = 1000u64;
        let mut pending_twin = None;
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        let mut ev = WorkerEvents::default();

        // Advance a fresh episode via random legal steps until it dies and triggers a reset,
        // verifying round_history stays bounded <= 16 and rewind/survival milestones are harvested.
        let mut saw_done = false;
        let mut max_history_seen = 0usize;
        for _ in 0..10_000 {
            env.st.write_obs(&data, &mut obs);
            env.st.legal_action_mask(&data, &mut mask);
            let legal: Vec<usize> = mask
                .iter()
                .enumerate()
                .filter_map(|(i, &ok)| ok.then_some(i))
                .collect();
            let act = legal[rng.gen_range(legal.len())];
            let was_fresh = env.is_fresh_ep;
            let (res, _, _) = step_rollout_env(
                &mut env,
                &obs,
                act,
                &data,
                &mut rng,
                &mut next_seed,
                &mut pending_twin,
                &params,
                &mut ev,
            );
            max_history_seen = max_history_seen.max(env.round_history.len());
            assert!(env.round_history.len() <= ROUND_HISTORY_CAP);
            if res.done && was_fresh {
                saw_done = true;
                assert!(env.round_history.is_empty());
                assert_eq!(env.round_history_last_round, 0);
                break;
            }
        }
        assert!(saw_done);
        assert!(max_history_seen > 0);
        for (st, src) in &ev.new_milestones {
            assert!(!st.is_terminal());
            match src {
                SnapshotSource::MilestoneRewind => {
                    assert!((MIN_MILESTONE_REWIND_ROUND..=99).contains(&st.round))
                }
                SnapshotSource::MilestoneSurvival => assert!(st.round >= 10),
                _ => panic!("unexpected milestone source: {src:?}"),
            }
        }
    }

    #[test]
    fn ppo_rollout_env_crn_twin_pair_preserves_shared_rng() {
        let data = GameData::load_default().unwrap();
        let mut bank = SnapshotBank::new();
        for st in generate_explore_random(&data, 12, 54321) {
            bank.push_explore(st);
        }
        let mut env_a = RolloutEnv::new(&data, 1);
        let mut env_b = RolloutEnv::new(&data, 2);
        let mut rng = Rng::new(98765);
        let mut next_seed = 500u64;
        let mut pending_twin = None;

        // Sample until TwinPair is produced (V9 explore=0.22..0.25, twin=0.25..0.30).
        let mut paired = false;
        for _ in 0..400 {
            env_a.reset(
                &data,
                &mut rng,
                &mut next_seed,
                &mut pending_twin,
                &bank,
                SnapshotMode::V9,
                None,
            );
            if pending_twin.is_some() {
                assert!(!env_a.is_fresh_ep);
                assert!(env_a.prefix_target_round.is_none());
                let base_rng = env_a.st.rng;
                let base_souls = env_a.st.owned_unique_souls;

                env_b.reset(
                    &data,
                    &mut rng,
                    &mut next_seed,
                    &mut pending_twin,
                    &bank,
                    SnapshotMode::V9,
                    None,
                );
                assert!(pending_twin.is_none());
                assert!(!env_b.is_fresh_ep);
                assert!(env_b.prefix_target_round.is_none());
                assert_eq!(env_b.st.rng, base_rng);
                assert_ne!(env_b.st.owned_unique_souls, base_souls);
                paired = true;
                break;
            }
        }
        assert!(paired, "expected TwinPair reset within 400 V9 resets");
    }

    fn make_fatal_select_glass_state(data: &GameData, round: usize, seed: u64) -> ChallengeState {
        let mut st = ChallengeState::new(data, seed);
        let hell = data.hellspirytus_idx as u8;
        let water = data.water_idx as u8;
        st.round = round;
        st.phase = Phase::SelectGlass;
        st.lp = 0;
        st.player_alcohol = st.player_alcohol_max;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.glass_drinks = [hell, water, water];
        st.glass_mult = [1, 1, 1];
        st.glass_opened = [true, true, true];
        st
    }

    fn state_at_round(data: &GameData, seed: u64, round: usize) -> ChallengeState {
        let mut st = ChallengeState::new(data, seed);
        st.round = round;
        st
    }

    #[test]
    fn ppo_rewind_skips_short_history_and_enforces_inclusive_3_to_15_delta() {
        let data = GameData::load_default().unwrap();
        let bank = SnapshotBank::new();
        let params = RolloutParams {
            data: &data,
            snapshot_bank: &bank,
            snapshot_mode: SnapshotMode::V9,
            cliff_target: None,
            rollout_steps: 32,
            gae_lambda: 0.95,
        };
        let obs = [0.0f32; OBS_DIM];
        let act = pukey_sim::Action::SelectGlass(0).to_index();

        // 1. Short history at death_round = 4 with [2, 3, 4] (max delta = 2) emits zero rewinds.
        let mut env = RolloutEnv::new(&data, 1);
        env.st = make_fatal_select_glass_state(&data, 4, 1);
        env.is_fresh_ep = true;
        env.round_history.clear();
        for r in [2usize, 3, 4] {
            env.round_history
                .push_back(state_at_round(&data, 100 + r as u64, r));
        }
        let mut rng = Rng::new(42);
        let mut next_seed = 500u64;
        let mut pending_twin = None;
        let mut ev = WorkerEvents::default();
        let (res, _, _) = step_rollout_env(
            &mut env,
            &obs,
            act,
            &data,
            &mut rng,
            &mut next_seed,
            &mut pending_twin,
            &params,
            &mut ev,
        );
        assert!(res.done && !res.cleared);
        assert!(
            !ev.new_milestones
                .iter()
                .any(|(_, src)| *src == SnapshotSource::MilestoneRewind),
            "short history with max delta 2 must emit zero rewind snapshots"
        );

        // 2. At death_round = 20 with history [4 (delta 16), 5 (delta 15), 17 (delta 3), 18 (delta 2)]:
        //    only rounds 5 and 17 are eligible.
        let mut seen_rounds = std::collections::BTreeSet::new();
        for trial in 0..64u64 {
            let mut env = RolloutEnv::new(&data, 10 + trial);
            env.st = make_fatal_select_glass_state(&data, 20, 10 + trial);
            env.is_fresh_ep = true;
            env.round_history.clear();
            for r in [4usize, 5, 17, 18] {
                env.round_history
                    .push_back(state_at_round(&data, 200 + r as u64, r));
            }
            let mut trial_rng = Rng::new(1000 + trial);
            let mut trial_ev = WorkerEvents::default();
            let (res, _, _) = step_rollout_env(
                &mut env,
                &obs,
                act,
                &data,
                &mut trial_rng,
                &mut next_seed,
                &mut pending_twin,
                &params,
                &mut trial_ev,
            );
            assert!(res.done && !res.cleared);
            let rewinds: Vec<usize> = trial_ev
                .new_milestones
                .iter()
                .filter_map(|(st, src)| {
                    (*src == SnapshotSource::MilestoneRewind).then_some(st.round)
                })
                .collect();
            assert_eq!(rewinds.len(), 1);
            assert!(
                rewinds[0] == 5 || rewinds[0] == 17,
                "unexpected rewind round {} (expected 5 or 17)",
                rewinds[0]
            );
            seen_rounds.insert(rewinds[0]);
        }
        assert!(seen_rounds.contains(&5) && seen_rounds.contains(&17));

        // 3. At death_round = 10 with history [2 (delta 8), 4 (delta 6), 5 (delta 5)]:
        //    only round 5 is eligible (rounds 2 and 4 excluded by MIN_MILESTONE_REWIND_ROUND).
        let mut floor_seen = std::collections::BTreeSet::new();
        for trial in 0..32u64 {
            let mut env = RolloutEnv::new(&data, 100 + trial);
            env.st = make_fatal_select_glass_state(&data, 10, 100 + trial);
            env.is_fresh_ep = true;
            env.round_history.clear();
            for r in [2usize, 4, 5] {
                env.round_history
                    .push_back(state_at_round(&data, 300 + r as u64, r));
            }
            let mut trial_rng = Rng::new(2000 + trial);
            let mut trial_ev = WorkerEvents::default();
            let (res, _, _) = step_rollout_env(
                &mut env,
                &obs,
                act,
                &data,
                &mut trial_rng,
                &mut next_seed,
                &mut pending_twin,
                &params,
                &mut trial_ev,
            );
            assert!(res.done && !res.cleared);
            let rewinds: Vec<usize> = trial_ev
                .new_milestones
                .iter()
                .filter_map(|(st, src)| {
                    (*src == SnapshotSource::MilestoneRewind).then_some(st.round)
                })
                .collect();
            assert_eq!(rewinds, vec![5]);
            floor_seen.insert(rewinds[0]);
        }
        assert_eq!(floor_seen.len(), 1);
        assert!(floor_seen.contains(&5));
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn base_test_train_config(out_dir: PathBuf) -> TrainConfig {
        TrainConfig {
            total_steps: 512,
            num_envs: 16,
            rollout_steps: 16,
            device: Device::Cpu,
            lr: 3e-4,
            gae_lambda: 0.95,
            epochs: 2,
            minibatch_size: 64,
            clip_eps: 0.2,
            value_coef: 1.0,
            clear_coef: 1.0,
            ent_start: 0.015,
            ent_end: 0.002,
            eval_every_updates: 1,
            eval_episodes: 4,
            seed: 42,
            out_dir,
            snapshot_mode: SnapshotMode::V9,
            snapshot_bank_path: None,
            cliff_states: Vec::new(),
        }
    }

    #[test]
    fn run_training_rejects_invalid_dimensions() {
        let data = GameData::load_default().unwrap();
        let tmp = TempDir::new("pukey_train_invalid_dims");
        let bad_out = tmp.path.join("must_not_be_created");

        let mut cfg_mb = base_test_train_config(bad_out.clone());
        cfg_mb.minibatch_size = 1;
        let err = run_training(&data, &cfg_mb, None).unwrap_err().to_string();
        assert!(err.contains("minibatch_size"), "unexpected err: {err}");

        let mut cfg_envs = base_test_train_config(bad_out.clone());
        cfg_envs.num_envs = 0;
        let err = run_training(&data, &cfg_envs, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("num_envs"), "unexpected err: {err}");

        let mut cfg_roll = base_test_train_config(bad_out.clone());
        cfg_roll.rollout_steps = 0;
        let err = run_training(&data, &cfg_roll, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("rollout_steps"), "unexpected err: {err}");

        let mut cfg_eval = base_test_train_config(bad_out.clone());
        cfg_eval.eval_every_updates = 0;
        let err = run_training(&data, &cfg_eval, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("eval_every_updates"), "unexpected err: {err}");

        let mut cfg_epochs = base_test_train_config(bad_out.clone());
        cfg_epochs.epochs = 0;
        let err = run_training(&data, &cfg_epochs, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("epochs"), "unexpected err: {err}");

        let mut cfg_batch_ovf = base_test_train_config(bad_out.clone());
        cfg_batch_ovf.num_envs = usize::MAX;
        cfg_batch_ovf.rollout_steps = 2;
        let err = run_training(&data, &cfg_batch_ovf, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("batch_n overflow"), "unexpected err: {err}");

        let mut cfg_obs_ovf = base_test_train_config(bad_out.clone());
        cfg_obs_ovf.num_envs = 1;
        cfg_obs_ovf.rollout_steps = usize::MAX / OBS_DIM + 1;
        let err = run_training(&data, &cfg_obs_ovf, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("batch_obs_elems overflow"),
            "unexpected err: {err}"
        );

        let mut cfg_layout_ovf = base_test_train_config(bad_out.clone());
        cfg_layout_ovf.num_envs = 1;
        cfg_layout_ovf.rollout_steps =
            (isize::MAX as usize) / (OBS_DIM * std::mem::size_of::<f32>()) + 1;
        let err = run_training(&data, &cfg_layout_ovf, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("batch_obs_elems allocation layout overflow"),
            "unexpected err: {err}"
        );

        let mut cfg_mc_ep_layout_ovf = base_test_train_config(bad_out.clone());
        cfg_mc_ep_layout_ovf.num_envs = 1;
        cfg_mc_ep_layout_ovf.rollout_steps = (isize::MAX as usize)
            / (MC_EP_RING_BATCH_MULT * OBS_DIM * std::mem::size_of::<f32>())
            + 1;
        let err = run_training(&data, &cfg_mc_ep_layout_ovf, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("mc_ep_obs_elems allocation layout overflow"),
            "unexpected err: {err}"
        );

        assert!(!bad_out.exists());
        assert!(!bad_out.join("best.ot").exists());
    }

    #[test]
    fn run_training_cuda_pinned_dma_and_gpu_eval_smoke() {
        if !pukey_cuda::is_available() {
            return;
        }
        let data = GameData::load_default().unwrap();
        let tmp = TempDir::new("pukey_train_cuda_smoke");
        let mut cfg = base_test_train_config(tmp.path.clone());
        cfg.device = Device::Cuda(0);
        cfg.cliff_states = generate_explore_random(&data, 4, 9999);

        let n_seed = 16usize;
        let seed = TrainTestSeed {
            rnd_obs: vec![0.0f32; n_seed * OBS_DIM],
            rnd_y: (0..n_seed)
                .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
                .collect(),
            rnd_round: (10u8..26u8).collect(),
            ep_obs: vec![0.0f32; n_seed * OBS_DIM],
            ep_vr: (0..n_seed).map(|i| (i % 10) as f32).collect(),
            ep_clr: (0..n_seed)
                .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
                .collect(),
            ep_nd: (0..n_seed)
                .map(|i| if i % 3 == 0 { 1.0 } else { 0.0 })
                .collect(),
            ep_round: (10u8..26u8).collect(),
            completed_mc_eps: n_seed,
        };
        let mut telemetry = TrainTestTelemetry::default();
        run_training_inner(&data, &cfg, None, Some(seed), Some(&mut telemetry)).unwrap();

        assert_eq!(telemetry.mc_rnd_dma_copies, 2);
        assert_eq!(telemetry.mc_ep_dma_copies, 2);
        assert_eq!(telemetry.gpu_eval_updates, vec![1, 2]);
        assert_eq!(telemetry.gpu_cliff_updates, vec![1, 2]);
        assert!(tmp.path.join("best.ot").exists());
        assert!(tmp.path.join("latest.ot").exists());
        assert!(tmp.path.join("best_metrics.json").exists());
        assert!(tmp.path.join("cliff_metrics.json").exists());
        assert!(tmp.path.join("latest_cliff_metrics.json").exists());
        assert!(tmp.path.join("snapshot_bank.jsonl").exists());
        assert!(!tmp.path.join("eval_pending.ot").exists());
    }

    #[test]
    fn weighted_round_sample_indices_prioritizes_early_rounds() {
        // Deliberately unequal bucket sizes (5 vs 20 vs 100) verify round-level 4:3:2 weights.
        let mut rounds = Vec::with_capacity(125);
        rounds.extend(std::iter::repeat_n(5u8, 5));
        rounds.extend(std::iter::repeat_n(18u8, 20));
        rounds.extend(std::iter::repeat_n(60u8, 100));
        let mut rng = Rng::new(12345);
        let idxs = weighted_round_sample_indices(&rounds, 30_000, &mut rng);
        assert_eq!(idxs.len(), 30_000);
        let mut c5 = 0usize;
        let mut c18 = 0usize;
        let mut c60 = 0usize;
        for &idx in &idxs {
            match rounds[idx] {
                5 => c5 += 1,
                18 => c18 += 1,
                60 => c60 += 1,
                other => panic!("unexpected round {other}"),
            }
        }
        // Expected weights: R5=4 (~13333), R18=3 (~10000), R60=2 (~6667) -> ~2.0x and ~1.5x vs R60.
        let ratio_5_vs_60 = (c5 as f64) / (c60 as f64);
        let ratio_18_vs_60 = (c18 as f64) / (c60 as f64);
        assert!(
            (ratio_5_vs_60 - 2.0).abs() < 0.15,
            "expected ~2.0x R5/R60 ratio, got {ratio_5_vs_60:.3} ({c5} vs {c60})"
        );
        assert!(
            (ratio_18_vs_60 - 1.5).abs() < 0.15,
            "expected ~1.5x R18/R60 ratio, got {ratio_18_vs_60:.3} ({c18} vs {c60})"
        );
    }

    #[test]
    fn push_ep_segment_wraparound_preserves_obs_and_label_alignment() {
        let make_seg = |ids: &[usize], clr: f32| -> EpMcSegment {
            let mut obs = Vec::with_capacity(ids.len() * OBS_DIM);
            let mut vr = Vec::with_capacity(ids.len());
            let mut nd = Vec::with_capacity(ids.len());
            let mut round = Vec::with_capacity(ids.len());
            for &id in ids {
                let mut row = vec![0.0f32; OBS_DIM];
                row[0] = id as f32;
                row[OBS_DIM - 1] = -(id as f32);
                obs.extend_from_slice(&row);
                vr.push(10.0 + id as f32);
                nd.push(if id % 2 == 0 { 1.0 } else { 0.0 });
                round.push((id + 1) as u8);
            }
            EpMcSegment {
                obs,
                vr,
                clr,
                nd,
                round,
            }
        };

        let mut obs_ring = Vec::new();
        let mut vr_ring = Vec::new();
        let mut clr_ring = Vec::new();
        let mut nd_ring = Vec::new();
        let mut round_ring = Vec::new();
        let mut cursor = 0usize;
        let cap = 4usize;

        push_ep_segment(
            &mut obs_ring,
            &mut vr_ring,
            &mut clr_ring,
            &mut nd_ring,
            &mut round_ring,
            &mut cursor,
            cap,
            &make_seg(&[0, 1, 2], 1.0),
        );
        assert_eq!(cursor, 0);
        assert_eq!(clr_ring.len(), 3);

        push_ep_segment(
            &mut obs_ring,
            &mut vr_ring,
            &mut clr_ring,
            &mut nd_ring,
            &mut round_ring,
            &mut cursor,
            cap,
            &make_seg(&[3, 4, 5, 6], 0.0),
        );
        assert_eq!(cursor, 3);
        assert_eq!(obs_ring.len(), cap * OBS_DIM);
        assert_eq!(vr_ring.len(), cap);
        assert_eq!(clr_ring.len(), cap);
        assert_eq!(nd_ring.len(), cap);
        assert_eq!(round_ring.len(), cap);

        for (slot, &id) in [4usize, 5, 6, 3].iter().enumerate() {
            assert_eq!(obs_ring[slot * OBS_DIM], id as f32);
            assert_eq!(obs_ring[(slot + 1) * OBS_DIM - 1], -(id as f32));
            assert_eq!(vr_ring[slot], 10.0 + id as f32);
            assert_eq!(clr_ring[slot], 0.0);
            assert_eq!(nd_ring[slot], if id % 2 == 0 { 1.0 } else { 0.0 });
            assert_eq!(round_ring[slot], (id + 1) as u8);
        }
    }

    #[test]
    fn step_rollout_env_truncates_on_turn_80_without_flushing_mc() {
        let data = GameData::load_default().unwrap();
        let mut env = RolloutEnv::new(&data, 1);
        env.st.phase = Phase::DiscardExcess;
        env.st.turn_in_round = 79;
        env.st.hand_limit = 2;
        env.st.hand = pukey_sim::state::HandBuf::from_slice(
            &[pukey_sim::state::HandCard {
                kind: pukey_sim::action::CardKind::Active(pukey_sim::state::TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            }; 3],
        );
        env.prefix_target_round = None;
        let obs = vec![0.0f32; OBS_DIM];
        let bank = SnapshotBank::new();
        let mut rng = Rng::new(7);
        let mut next_seed = 10u64;
        let mut pending_twin = None;
        let mut ev = WorkerEvents::default();
        let p = RolloutParams {
            data: &data,
            snapshot_bank: &bank,
            snapshot_mode: SnapshotMode::Baseline,
            cliff_target: None,
            rollout_steps: 4,
            gae_lambda: 0.95,
        };
        let act = pukey_sim::Action::DiscardCardType(pukey_sim::action::CardKind::Active(
            pukey_sim::state::TRICK_CHECK as u8,
        ))
        .to_index();
        let (res, _turn_adv, trunc) = step_rollout_env(
            &mut env,
            &obs,
            act,
            &data,
            &mut rng,
            &mut next_seed,
            &mut pending_twin,
            &p,
            &mut ev,
        );
        assert!(!res.done);
        assert!(!res.player_busted);
        assert!(trunc);
        assert_eq!(env.st.turn_in_round, 80);
        assert!(ev.ep_segs.is_empty());
        assert!(ev.rnd_segs.is_empty());
        assert_eq!(ev.completed_mc_eps, 0);
    }
}
