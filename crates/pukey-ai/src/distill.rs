use anyhow::Result;
use pukey_cuda::{AutocastBf16Guard, CudaGraph, GraphPool, PinnedF32Buf};
use pukey_sim::data::SoulCategory;
use pukey_sim::{
    Action, ChallengeState, GAMMA_INTRA, GAMMA_ROUND, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng,
};
use rayon::prelude::*;
use std::f64::consts::SQRT_2;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::cpu_infer::CpuNet;
use crate::eval::{eval_greedy_policy, eval_greedy_policy_gpu, is_better_eval, write_metrics_json};
use crate::gpu_eval::{CaptureMode, EvalBackend, GpuEvalServer, MAX_GPU_BATCH};
use crate::model::{PolicyValueNet, hl_gauss_targets, make_value_bin_edges, select_greedy_action};
use crate::optim::FlatAdamW;
use crate::search::{
    EARLY_SHOP_CAUSAL_MAX_ROUND, EARLY_SHOP_TARGET_ROUND, LeafCache, TreeEval, W_BUST_NONFATAL,
    assign_undominated_shop_credits, board_bust_risk, build_search_policy,
    select_action_for_distill_cached, select_action_for_distill_precomputed,
    shop_has_affordable_unique, symmetric_class_prob, valid_shop_subsets, w_bust_for_lp,
};

const MAX_DAGGER_POOL: usize = 120_000;
const MAX_HARVESTED_PER_ITER: usize = 12_000;
/// Full-horizon counterfactual `Phase::SoulShop` oracle budgets per PVI iteration:
/// - `early`: `Win R1-17` rolled out to `R18*` (`CF_EARLY_K = 24` CRN-resynced trajectories/subset)
/// - `late`: `Win R18-98` rolled out to `R99` terminal (`CF_LATE_K = 8` CRN-resynced trajectories/subset)
const MAX_CF_EARLY_SHOP: usize = 300;
const MAX_CF_LATE_SHOP: usize = 200;
const CF_EARLY_K: usize = 24;
const CF_LATE_K: usize = 8;
const CF_TURN_PENALTY: f32 = 0.005;
const ROUND_CRISIS_TAIL: usize = 128;
const DAGGER_POOL_DECAY: f32 = 0.70;
const DISTILL_VAL_SEED: u64 = 9_200_000;
const CRITIC_REFIT_EPOCHS: usize = 2;
const CRITIC_REFIT_BATCH: usize = 2048;
const CRITIC_REFIT_BATCH_CUDA: usize = 4096;
const DAGGER_TASK_CHUNK: usize = 64;
const MC_UPLOAD_CHUNK: usize = 65_536;
/// Heuristic anchor pre-search confidence gate: on safe, non-strategic, post-cliff, LP>=1 states
/// not selected for the 20% random anchor sample, skip full search when symmetry-class policy
/// mass is >= 0.99.
const ANCHOR_CONF_GATE: f32 = 0.99;
const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
const MAX_CLIFF_ANCHOR_EPISODES: usize = 32;
const MAX_ROUND_REPEAT: usize = 2;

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
}

impl SampleBatch {
    fn len(&self) -> usize {
        self.pw.len()
    }

    fn push(&mut self, obs: &[f32], mask: &[bool], pi: &[f32], pw: f32) {
        self.obs.extend_from_slice(obs);
        self.mask.extend_from_slice(mask);
        self.pi.extend_from_slice(pi);
        self.pw.push(pw);
    }

    fn extend(&mut self, other: &SampleBatch) {
        self.obs.extend_from_slice(&other.obs);
        self.mask.extend_from_slice(&other.mask);
        self.pi.extend_from_slice(&other.pi);
        self.pw.extend_from_slice(&other.pw);
    }

    fn trim_oldest_to(&mut self, cap: usize) {
        let cur = self.len();
        if cur > cap {
            let drop = cur - cap;
            self.obs.drain(..drop * OBS_DIM);
            self.mask.drain(..drop * NUM_ACTIONS);
            self.pi.drain(..drop * NUM_ACTIONS);
            self.pw.drain(..drop);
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
    reward: f32,
    round_cleared: bool,
    player_busted: bool,
    done: bool,
    cleared: bool,
}

struct PolEpState {
    st: ChallengeState,
    round_start_snap: ChallengeState,
    round_actions: Vec<usize>,
    early_shop: Vec<ChallengeState>,
    late_shop: Vec<ChallengeState>,
    bust_rounds: Vec<usize>,
    harvested: Vec<ChallengeState>,
    mc_obs: Vec<f32>,
    mc_trace: Vec<McTraceStep>,
    step_count: usize,
    round_step_count: usize,
    cleared: bool,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
}

impl PolEpState {
    fn new(data: &GameData, seed: u64) -> Self {
        let st = ChallengeState::new(data, seed);
        Self {
            round_start_snap: st.clone(),
            st,
            round_actions: Vec::with_capacity(64),
            early_shop: Vec::with_capacity(24),
            late_shop: Vec::with_capacity(64),
            bust_rounds: Vec::with_capacity(4),
            harvested: Vec::new(),
            mc_obs: Vec::new(),
            mc_trace: Vec::with_capacity(256),
            step_count: 0,
            round_step_count: 0,
            cleared: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }
}

fn replay_round_tail_on_bust(
    data: &GameData,
    round_start: &ChallengeState,
    round_actions: &[usize],
    cool_act: usize,
    cool_limit: u8,
    out_harvested: &mut Vec<ChallengeState>,
) {
    let mut rep = round_start.clone();
    let mut mask = [false; NUM_ACTIONS];
    let mut candidates: Vec<ChallengeState> = Vec::with_capacity(round_actions.len());
    for &act in round_actions {
        rep.legal_action_mask(data, &mut mask);
        let legal_count = mask.iter().filter(|&&ok| ok).count();
        if legal_count > 1 && (rep.phase != Phase::SoulShop || rep.shop_is_lose) {
            let fatal_cool = rep.phase == Phase::TrickPhase
                && rep.cool_off_uses + 1 >= cool_limit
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

#[inline]
fn step_pol_ep(
    data: &GameData,
    ep: &mut PolEpState,
    act: usize,
    cool_act: usize,
    cool_limit: u8,
    mc_stride: usize,
) {
    let cur_round = ep.st.round;
    let capture_mc = ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
        || ep.st.lp == 0
        || ep.st.phase == Phase::SoulShop
        || ep.step_count.is_multiple_of(mc_stride);
    let obs_slot = if capture_mc {
        let s = ep.mc_obs.len() / OBS_DIM;
        ep.mc_obs.extend_from_slice(&ep.step_obs);
        Some(s)
    } else {
        None
    };

    if ep.legal_count > 1 {
        if ep.st.phase == Phase::SoulShop && !ep.st.shop_is_lose && ep.st.round < 99 {
            if ep.st.round <= EARLY_SHOP_CAUSAL_MAX_ROUND {
                ep.early_shop.push(ep.st.clone());
            } else {
                ep.late_shop.push(ep.st.clone());
            }
        } else if ep.st.phase == Phase::TrickPhase
            && ep.st.cool_off_uses + 1 >= cool_limit
            && ep.step_mask[cool_act]
        {
            ep.harvested.push(ep.st.clone());
        }
    }
    ep.round_actions.push(act);

    let res = ep.st.step(data, act);
    ep.cleared = res.cleared;
    ep.step_count += 1;
    ep.round_step_count += 1;
    ep.mc_trace.push(McTraceStep {
        obs_slot,
        round: cur_round.min(99) as u8,
        reward: res.reward,
        round_cleared: res.round_cleared,
        player_busted: res.player_busted,
        done: res.done,
        cleared: res.cleared,
    });

    if res.player_busted {
        ep.bust_rounds.push(cur_round.min(99));
        replay_round_tail_on_bust(
            data,
            &ep.round_start_snap,
            &ep.round_actions,
            cool_act,
            cool_limit,
            &mut ep.harvested,
        );
        ep.round_start_snap = ep.st.clone();
        ep.round_actions.clear();
        ep.round_step_count = 0;
    } else if res.round_advanced {
        ep.round_start_snap = ep.st.clone();
        ep.round_actions.clear();
        ep.round_step_count = 0;
    }
}

/// Fast-forwards forced (`legal_count <= 1`) steps on a policy episode until either a real choice
/// (`legal_count > 1`) is reached (with `ep.step_obs` and `ep.step_mask` populated) or terminal.
#[inline]
fn fast_forward_pol_ep(
    data: &GameData,
    ep: &mut PolEpState,
    cool_act: usize,
    cool_limit: u8,
    mc_stride: usize,
) {
    while !ep.st.is_terminal() {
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
        let capture_mc = ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
            || ep.st.lp == 0
            || ep.st.phase == Phase::SoulShop
            || ep.step_count.is_multiple_of(mc_stride);
        if capture_mc {
            ep.st.write_obs(data, &mut ep.step_obs);
        }
        step_pol_ep(data, ep, first, cool_act, cool_limit, mc_stride);
    }
}

struct CollectedPolData {
    harvested: Vec<ChallengeState>,
    early_shop: Vec<ChallengeState>,
    late_shop: Vec<ChallengeState>,
    mc: McDataset,
    pol_col_clr: f64,
    pol_col_nd: f64,
}

fn finalize_pol_episodes(
    episodes: usize,
    mut indexed_eps: Vec<(usize, PolEpState)>,
) -> CollectedPolData {
    indexed_eps.sort_unstable_by_key(|(idx, _)| *idx);
    let eps: Vec<PolEpState> = indexed_eps.into_iter().map(|(_, ep)| ep).collect();

    let cleared_cnt = eps.iter().filter(|ep| ep.cleared).count();
    let zero_deaths = eps
        .iter()
        .filter(|ep| ep.cleared && ep.st.total_busts == 0)
        .count();
    let pol_col_clr = (cleared_cnt as f64) * 100.0 / (episodes.max(1) as f64);
    let pol_col_nd = (zero_deaths as f64) * 100.0 / (episodes.max(1) as f64);

    // Compute per-episode MC labels in parallel while keeping each episode's `mc_obs` chunk
    // in place (zero 4 GB host zero-fill / double-memcpy).
    struct EpMcPart {
        obs_chunk: Vec<f32>,
        obs_slots: Vec<u32>,
        ret: Vec<f32>,
        round_win: Vec<f32>,
        run_clear: Vec<f32>,
        round: Vec<u8>,
        harvested: Vec<ChallengeState>,
        early_shop: Vec<ChallengeState>,
        late_shop: Vec<ChallengeState>,
        bust_rounds: Vec<usize>,
        fail_round: Option<usize>,
    }
    let parts: Vec<EpMcPart> = eps
        .into_par_iter()
        .map(|ep| {
            let n = ep.mc_obs.len() / OBS_DIM;
            let mut obs_slots = Vec::with_capacity(n);
            let mut ret = Vec::with_capacity(n);
            let mut round_win = Vec::with_capacity(n);
            let mut run_clear = Vec::with_capacity(n);
            let mut round = Vec::with_capacity(n);

            let run_clear_y = if ep.cleared { 1.0f32 } else { 0.0f32 };
            let mut g_ret = 0.0f32;
            let mut future_round_ok = ep.cleared;
            for step in ep.mc_trace.iter().rev() {
                let non_term = if step.done { 0.0 } else { 1.0 };
                let gamma = if step.round_cleared {
                    GAMMA_ROUND
                } else {
                    GAMMA_INTRA
                };
                g_ret = step.reward + gamma * non_term * g_ret;

                let cur_round_ok = if step.cleared || step.round_cleared {
                    true
                } else if step.player_busted || step.done {
                    false
                } else {
                    future_round_ok
                };
                future_round_ok = cur_round_ok;

                if let Some(slot) = step.obs_slot {
                    obs_slots.push(slot as u32);
                    ret.push(g_ret);
                    round_win.push(if cur_round_ok { 1.0 } else { 0.0 });
                    run_clear.push(run_clear_y);
                    round.push(step.round);
                }
            }
            EpMcPart {
                obs_chunk: ep.mc_obs,
                obs_slots,
                ret,
                round_win,
                run_clear,
                round,
                harvested: ep.harvested,
                early_shop: ep.early_shop,
                late_shop: ep.late_shop,
                bust_rounds: ep.bust_rounds,
                fail_round: (!ep.cleared).then(|| ep.st.round.min(99)),
            }
        })
        .collect();

    let total_mc: usize = parts.iter().map(|p| p.ret.len()).sum();
    let total_harv: usize = parts.iter().map(|p| p.harvested.len()).sum();
    let total_early_shop: usize = parts.iter().map(|p| p.early_shop.len()).sum();
    let total_late_shop: usize = parts.iter().map(|p| p.late_shop.len()).sum();
    let mut all_harvested = Vec::with_capacity(total_harv);
    let mut all_early_shop = Vec::with_capacity(total_early_shop);
    let mut all_late_shop = Vec::with_capacity(total_late_shop);
    let mut mc = McDataset::default();
    mc.obs_chunks.reserve_exact(parts.len());
    mc.obs_loc.reserve_exact(total_mc);
    mc.ret.reserve_exact(total_mc);
    mc.round_win.reserve_exact(total_mc);
    mc.run_clear.reserve_exact(total_mc);
    mc.round.reserve_exact(total_mc);

    for p in parts {
        let chunk_idx = mc.obs_chunks.len() as u32;
        mc.obs_chunks.push(p.obs_chunk);
        for slot in p.obs_slots {
            mc.obs_loc.push((chunk_idx, slot));
        }
        all_harvested.extend(p.harvested);
        all_early_shop.extend(p.early_shop);
        all_late_shop.extend(p.late_shop);
        for br in p.bust_rounds {
            if br < mc.bust_round_counts.len() {
                mc.bust_round_counts[br] += 1;
            }
        }
        if let Some(fr) = p.fail_round {
            mc.fail_rounds.push(fr);
        }
        mc.ret.extend_from_slice(&p.ret);
        mc.round_win.extend_from_slice(&p.round_win);
        mc.run_clear.extend_from_slice(&p.run_clear);
        mc.round.extend_from_slice(&p.round);
    }

    CollectedPolData {
        harvested: all_harvested,
        early_shop: all_early_shop,
        late_shop: all_late_shop,
        mc,
        pol_col_clr,
        pol_col_nd,
    }
}

/// Synchronous main-thread lockstep GPU policy rollout collector writing observations directly
/// into `GpuEvalServer` pinned buffers with forced-step fast-forwarding and parallel MC assembly.
fn collect_policy_episodes_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    episodes: usize,
    base_seed: u64,
) -> CollectedPolData {
    if episodes == 0 {
        return CollectedPolData {
            harvested: Vec::new(),
            early_shop: Vec::new(),
            late_shop: Vec::new(),
            mc: McDataset::default(),
            pol_col_clr: 0.0,
            pol_col_nd: 0.0,
        };
    }
    let cool_act = Action::UseCoolOff.to_index();
    let cool_limit = data.self_destruct_use_count;
    let mc_stride = if episodes <= 64 { 1 } else { 8 };

    let slot_cap = episodes.min(MAX_GPU_BATCH);
    let mut active: Vec<(usize, PolEpState)> = Vec::with_capacity(slot_cap);
    let mut finished: Vec<(usize, PolEpState)> = Vec::with_capacity(episodes);
    let mut next_ep = 0usize;

    let refill_and_prep = |act: &mut Vec<(usize, PolEpState)>,
                           fin: &mut Vec<(usize, PolEpState)>,
                           next: &mut usize| {
        while act.len() < slot_cap && *next < episodes {
            let idx = *next;
            *next += 1;
            let mut ep = PolEpState::new(data, base_seed + idx as u64);
            fast_forward_pol_ep(data, &mut ep, cool_act, cool_limit, mc_stride);
            if ep.st.is_terminal() {
                fin.push((idx, ep));
            } else {
                act.push((idx, ep));
            }
        }
    };
    let sweep_done =
        |act: &mut Vec<(usize, PolEpState)>, fin: &mut Vec<(usize, PolEpState)>| -> bool {
            let mut any = false;
            let mut i = 0usize;
            while i < act.len() {
                if act[i].1.st.is_terminal() {
                    any = true;
                    fin.push(act.swap_remove(i));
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
        active.push((idx, PolEpState::new(data, base_seed + idx as u64)));
    }
    active.par_iter_mut().with_min_len(128).for_each(|(_, ep)| {
        fast_forward_pol_ep(data, ep, cool_act, cool_limit, mc_stride);
    });
    if sweep_done(&mut active, &mut finished) {
        refill_and_prep(&mut active, &mut finished, &mut next_ep);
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
                .for_each(|((_, ep), lp)| {
                    let act = select_greedy_action(lp, &ep.step_mask);
                    step_pol_ep(data, ep, act, cool_act, cool_limit, mc_stride);
                    fast_forward_pol_ep(data, ep, cool_act, cool_limit, mc_stride);
                });
        } else {
            for (row, (_, ep)) in active.iter_mut().enumerate() {
                let lp = &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(lp, &ep.step_mask);
                step_pol_ep(data, ep, act, cool_act, cool_limit, mc_stride);
                fast_forward_pol_ep(data, ep, cool_act, cool_limit, mc_stride);
            }
        }
        if sweep_done(&mut active, &mut finished) {
            refill_and_prep(&mut active, &mut finished, &mut next_ep);
        }
    }

    finalize_pol_episodes(episodes, finished)
}

fn collect_policy_episodes_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    episodes: usize,
    base_seed: u64,
) -> CollectedPolData {
    if episodes == 0 {
        return CollectedPolData {
            harvested: Vec::new(),
            early_shop: Vec::new(),
            late_shop: Vec::new(),
            mc: McDataset::default(),
            pol_col_clr: 0.0,
            pol_col_nd: 0.0,
        };
    }
    let cool_act = Action::UseCoolOff.to_index();
    let cool_limit = data.self_destruct_use_count;
    let mc_stride = if episodes <= 64 { 1 } else { 8 };

    // Dynamic-refill outer-parallel batching for CPU/MPS policy rollouts.
    let n_workers = rayon::current_num_threads()
        .min(episodes.div_ceil(8))
        .max(1);
    let slot_cap = episodes.div_ceil(n_workers).clamp(8, 32);
    let next_ep = AtomicUsize::new(0);

    let run_worker = || -> Vec<(usize, PolEpState)> {
        let mut active: Vec<(usize, PolEpState)> = Vec::with_capacity(slot_cap);
        let mut finished: Vec<(usize, PolEpState)> = Vec::new();
        let mut batch_obs: Vec<f32> = Vec::with_capacity(slot_cap * OBS_DIM);
        let mut batch_mask: Vec<bool> = Vec::with_capacity(slot_cap * NUM_ACTIONS);
        let mut batch_lp: Vec<f32> = vec![0.0; slot_cap * NUM_ACTIONS];

        let refill = |act: &mut Vec<(usize, PolEpState)>| {
            while act.len() < slot_cap {
                let idx = next_ep.fetch_add(1, Ordering::Relaxed);
                if idx >= episodes {
                    break;
                }
                act.push((idx, PolEpState::new(data, base_seed + idx as u64)));
            }
        };

        refill(&mut active);
        while !active.is_empty() {
            loop {
                let mut any_done = false;
                for (_, ep) in &mut active {
                    fast_forward_pol_ep(data, ep, cool_act, cool_limit, mc_stride);
                    if ep.st.is_terminal() {
                        any_done = true;
                    }
                }
                if any_done {
                    let mut i = 0usize;
                    while i < active.len() {
                        if active[i].1.st.is_terminal() {
                            finished.push(active.swap_remove(i));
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

            for (row, (_, ep)) in active.iter_mut().enumerate() {
                let lp_row = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(lp_row, &ep.step_mask);
                step_pol_ep(data, ep, act, cool_act, cool_limit, mc_stride);
            }
            let mut slot = 0usize;
            while slot < active.len() {
                if active[slot].1.st.is_terminal() {
                    finished.push(active.swap_remove(slot));
                } else {
                    slot += 1;
                }
            }
            refill(&mut active);
        }
        finished
    };

    let indexed_eps: Vec<(usize, PolEpState)> = (0..n_workers)
        .into_par_iter()
        .flat_map(|_| run_worker())
        .collect();
    finalize_pol_episodes(episodes, indexed_eps)
}

struct AnchorEpisodeOut {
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

fn collect_anchor_search_episode(
    data: &GameData,
    backend: EvalBackend<'_>,
    ep_seed: u64,
    max_round: Option<usize>,
    cliff_round: Option<usize>,
    leaf_cache: &mut LeafCache,
) -> AnchorEpisodeOut {
    let mut st = ChallengeState::new(data, ep_seed);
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

    while !st.is_terminal() && max_round.is_none_or(|mr| st.round <= mr) {
        st.legal_action_mask(data, &mut mask_tmp);
        let legal_count = mask_tmp.iter().filter(|&&ok| ok).count();
        if legal_count <= 1 {
            let act = mask_tmp.iter().position(|&ok| ok).unwrap_or(0);
            let res = st.step(data, act);
            cleared = res.cleared;
            continue;
        }

        // Mid/late Win-Shop (`round > 17`) with permanent Unique offers is supervised by the
        // full-horizon R99 counterfactual shop oracle (`label_shop_states_counterfactual`), never
        // by the ~3-round myopic Critic leaf. Follow the policy directly without echoing priors.
        if st.phase == Phase::SoulShop
            && !st.shop_is_lose
            && st.round > EARLY_SHOP_CAUSAL_MAX_ROUND
            && shop_has_affordable_unique(data, &st)
        {
            st.write_obs(data, &mut obs_tmp);
            backend.infer_actor_one_tls(&obs_tmp, &mask_tmp, &mut lp_tmp);
            let pol_act = select_greedy_action(&lp_tmp, &mask_tmp);
            let res = st.step(data, pol_act);
            cleared = res.cleared;
            continue;
        }

        let is_strategic = matches!(st.phase, Phase::FamRuleSuggest | Phase::SoulShop);
        let is_cliff_or_zero_lp = st.lp == 0 || cliff_round.is_some_and(|cr| st.round <= cr);
        let random_keep = keep_rng.chance_f32(0.20);

        let mut precomputed_root = false;
        let mut obs_ready = false;
        if !is_strategic && !is_cliff_or_zero_lp && !random_keep {
            st.write_obs(data, &mut obs_tmp);
            obs_ready = true;
            let has_bust_risk = st.is_board_phase() && board_bust_risk(&obs_tmp).1 > 0.0;
            if !has_bust_risk {
                backend.infer_actor_one_tls(&obs_tmp, &mask_tmp, &mut lp_tmp);
                let pol_act = select_greedy_action(&lp_tmp, &mask_tmp);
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
            let pol_act = select_greedy_action(&dec.root_lp, &mask_tmp);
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
        let pw = if st.phase == Phase::SoulShop {
            // Moderate inverse-frequency upweighting for rare `Phase::SoulShop` (~2% of anchor
            // steps) without drowning out combat gradients.
            Some(if dec.disagreed && is_cliff_or_zero_lp {
                6.0
            } else if dec.disagreed {
                4.5
            } else {
                2.0
            })
        } else if is_critical {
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
            batch.push(&obs_tmp, &mask_tmp, &dec.pi, w);
        }

        let res = st.step(data, dec.action);
        cleared = res.cleared;
    }

    let survived_clear = match max_round {
        Some(mr) => cleared || st.round > mr,
        None => cleared,
    };
    let survived_zero_death = survived_clear && st.total_busts == 0;
    AnchorEpisodeOut {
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

struct DistillCudaGraphs {
    ref_mb: i64,
    c_obs: Tensor,
    c_ret: Tensor,
    c_yr: Tensor,
    c_yc: Tensor,
    c_vf_acc: Tensor,
    c_rbce_acc: Tensor,
    c_cbce_acc: Tensor,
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
        let c_vf_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_rbce_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_cbce_acc = Tensor::zeros([], (Kind::Float, dev));

        let c_snap = critic_opt.snapshot_state();
        let run_critic = || {
            let (critic_loss, value_loss, rnd_loss, clr_loss) = {
                let _ac = AutocastBf16Guard::enter();
                let (value_logits, _, round_logits, clear_logits) = net.forward_critic(&c_obs);
                let target_probs = hl_gauss_targets(&c_ret, bin_edges_t);
                let value_loss = -(target_probs * value_logits.log_softmax(-1, Kind::Float))
                    .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                    .mean(Kind::Float);
                let rl = round_logits.to_kind(Kind::Float);
                let rnd_loss =
                    (rl.clamp_min(0.0) - &rl * &c_yr + (-rl.abs()).exp().log1p()).mean(Kind::Float);
                let cl = clear_logits.to_kind(Kind::Float);
                let clr_loss =
                    (cl.clamp_min(0.0) - &cl * &c_yc + (-cl.abs()).exp().log1p()).mean(Kind::Float);
                let critic_loss = &value_loss + &rnd_loss + &clr_loss;
                (critic_loss, value_loss, rnd_loss, clr_loss)
            };
            critic_opt.backward_step_graphed(&critic_loss, 0.5);

            tch::no_grad(|| {
                let _ = c_vf_acc.shallow_clone().g_add_(&value_loss.detach());
                let _ = c_rbce_acc.shallow_clone().g_add_(&rnd_loss.detach());
                let _ = c_cbce_acc.shallow_clone().g_add_(&clr_loss.detach());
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
            let _ = a_ce_acc.shallow_clone().zero_();
            let _ = a_ent_acc.shallow_clone().zero_();
        });

        Self {
            ref_mb,
            c_obs,
            c_ret,
            c_yr,
            c_yc,
            c_vf_acc,
            c_rbce_acc,
            c_cbce_acc,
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

/// Runs AlphaZero Policy+Value Iteration (PVI):
/// batched `CpuNet` episode collection + bust action-replay DAgger + Greedy MC Critic refit,
/// stratified 50/50 actor updates with decayed pool weights and grouped `AdamW`.
pub fn run_distillation(data: &GameData, cfg: &DistillConfig, resume_path: &Path) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    tch::manual_seed(cfg.seed as i64);
    let mut net = PolicyValueNet::new(cfg.device);
    net.load(resume_path)?;
    net.save(&cfg.out_dir.join("best.ot"))?;

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);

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
            EvalBackend::Cpu(&CpuNet::from_net(&net)),
            cfg.eval_episodes,
            DISTILL_VAL_SEED,
            None,
        )
    };
    let mut best_summary = base_sum.clone();
    write_metrics_json(&cfg.out_dir.join("best_metrics.json"), &base_sum)?;
    println!(
        "iter=0/{} baseline pol_clr={:5.1}% pol_nd={:5.1}% pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} ev_r={:.2}",
        cfg.iters,
        base_sum.clear_rate * 100.0,
        base_sum.zero_death_rate * 100.0,
        base_sum.mean_lp_remaining,
        base_sum.mean_turns_per_round,
        base_sum.mean_final_level,
        base_sum.mean_round,
    );

    for iter in 0..cfg.iters {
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

        let collected = if let Some(ref mut srv) = gpu_eval {
            collect_policy_episodes_gpu(data, srv, cfg.policy_episodes, pol_seed)
        } else {
            let pol_cpu_net = CpuNet::from_net(&net);
            collect_policy_episodes_batched(
                data,
                EvalBackend::Cpu(&pol_cpu_net),
                cfg.policy_episodes,
                pol_seed,
            )
        };
        let mc_data = collected.mc;
        let pol_col_clr = collected.pol_col_clr;
        let pol_col_nd = collected.pol_col_nd;
        let harvested = sample_ordered_cap(collected.harvested, MAX_HARVESTED_PER_ITER, &mut rng);

        let cf_early_cap = (cfg.policy_episodes * 3 / 10).min(MAX_CF_EARLY_SHOP);
        let cf_late_cap = (cfg.policy_episodes / 5).min(MAX_CF_LATE_SHOP);
        let cf_early_states = sample_ordered_cap(collected.early_shop, cf_early_cap, &mut rng);
        let (late_unq, late_com): (Vec<ChallengeState>, Vec<ChallengeState>) = collected
            .late_shop
            .into_iter()
            .partition(|st| shop_has_affordable_unique(data, st));
        let half_late = cf_late_cap / 2;
        let unq_take = half_late.max(cf_late_cap.saturating_sub(late_com.len()));
        let com_take = cf_late_cap.saturating_sub(unq_take.min(late_unq.len()));
        let mut cf_late_states = sample_ordered_cap(late_unq, unq_take, &mut rng);
        cf_late_states.extend(sample_ordered_cap(late_com, com_take, &mut rng));
        let dt_pol = t_pol.elapsed().as_secs_f64();

        let cliff_round = mc_data.p75_fail_round();

        // Policy Evaluation BEFORE Policy Improvement: refit the separate critic VarStore
        // on fresh on-policy Greedy MC returns & Dual-Horizon labels (`P_round`, `P_clear`) using
        // `CRITIC_REFIT_BATCH_CUDA = 4096` on CUDA (`2048` on CPU/MPS) and parallel chunked DMA upload.
        let t_ref = Instant::now();
        let mut last_vf = 0.0f64;
        let mut last_rbce = 0.0f64;
        let mut last_cbce = 0.0f64;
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
                round: mc_round,
                bust_round_counts,
                fail_rounds: _,
            } = mc_data;

            let mut round_slots: Vec<Vec<usize>> = vec![Vec::new(); 100];
            for (idx, &r) in mc_round.iter().enumerate() {
                round_slots[(r as usize).min(99)].push(idx);
            }
            let mut active_rounds: Vec<(usize, Vec<usize>)> = round_slots
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .collect();
            let n_active = active_rounds.len();
            let mut round_sizes: Vec<usize> = active_rounds.iter().map(|(_, v)| v.len()).collect();
            round_sizes.sort_unstable();
            let base_cap = round_sizes[round_sizes.len() / 4].max(1);
            let total_busts: usize = active_rounds
                .iter()
                .map(|&(r, _)| bust_round_counts[r])
                .sum();

            // Build all round-balanced epoch index schedules on CPU first, then upload ONLY the
            // unique referenced rows to GPU (cuts ~2 GB PCIe H2D transfer by ~50-60%).
            let mut all_epoch_raw: Vec<Vec<usize>> = Vec::with_capacity(CRITIC_REFIT_EPOCHS);
            let mut remap = vec![u32::MAX; n_mc];
            let mut unique_rows: Vec<usize> = Vec::new();
            for _ in 0..CRITIC_REFIT_EPOCHS {
                let mut ep_idx = Vec::new();
                for (r, bucket) in &mut active_rounds {
                    rng.shuffle(bucket);
                    let bust_boost = if total_busts > 0 {
                        let frac = (bust_round_counts[*r] as f64) / (total_busts as f64);
                        ((base_cap as f64) * frac * (n_active as f64) * 0.25).round() as usize
                    } else {
                        0
                    };
                    let target = (base_cap + bust_boost).min(bucket.len() * MAX_ROUND_REPEAT);
                    let full_passes = target / bucket.len();
                    let rem = target % bucket.len();
                    for _ in 0..full_passes {
                        ep_idx.extend_from_slice(bucket);
                    }
                    ep_idx.extend_from_slice(&bucket[..rem]);
                }
                rng.shuffle(&mut ep_idx);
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
            let mc_ret_t = Tensor::from_slice(&used_ret).to_device(cfg.device);
            let mc_yr_t = Tensor::from_slice(&used_yr).to_device(cfg.device);
            let mc_yc_t = Tensor::from_slice(&used_yc).to_device(cfg.device);
            drop(used_ret);
            drop(used_yr);
            drop(used_yc);
            drop(mc_ret);
            drop(mc_yr);
            drop(mc_yc);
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
                for buf in pin_bufs.iter() {
                    buf.wait_dma();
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
            if let Some(ref mut g) = distill_graphs {
                tch::no_grad(|| {
                    let _ = g.c_vf_acc.zero_();
                    let _ = g.c_rbce_acc.zero_();
                    let _ = g.c_cbce_acc.zero_();
                });
            }
            let mut c_batches = 0usize;

            for ep_raw in all_epoch_raw {
                let epoch_indices: Vec<i64> =
                    ep_raw.par_iter().map(|&orig| remap[orig] as i64).collect();
                let perm_t = Tensor::from_slice(&epoch_indices).to_device(cfg.device);
                let n_ep = epoch_indices.len() as i64;
                let full_steps = if let Some(ref g) = distill_graphs
                    && (mb as i64) == g.ref_mb
                {
                    (n_ep / g.ref_mb) as usize
                } else {
                    0
                };
                let critic_sched = (full_steps > 0)
                    .then(|| critic_opt.build_step_schedule(&vec![c_lr; full_steps]));

                let mut start_idx = 0i64;
                let mut step_idx = 0usize;
                while start_idx < n_ep {
                    let len = (mb as i64).min(n_ep - start_idx);
                    let idx = perm_t.narrow(0, start_idx, len);
                    let b_obs = mc_obs_t.index_select(0, &idx);
                    let b_ret = mc_ret_t.index_select(0, &idx);
                    let b_yr = mc_yr_t.index_select(0, &idx);
                    let b_yc = mc_yc_t.index_select(0, &idx);

                    if let Some(ref mut g) = distill_graphs
                        && len == g.ref_mb
                    {
                        let sched = critic_sched.as_ref().unwrap();
                        tch::no_grad(|| {
                            g.c_obs.copy_(&b_obs);
                            g.c_ret.copy_(&b_ret);
                            g.c_yr.copy_(&b_yr);
                            g.c_yc.copy_(&b_yc);
                        });
                        critic_opt.load_scheduled_step(sched, step_idx);
                        g.critic_graph.replay();
                        step_idx += 1;
                    } else {
                        let (value_logits, _, round_logits, clear_logits) =
                            net.forward_critic(&b_obs);
                        let target_probs = hl_gauss_targets(&b_ret, &bin_edges_t);
                        let value_loss = -(target_probs
                            * value_logits.log_softmax(-1, Kind::Float))
                        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                        .mean(Kind::Float);
                        let rnd_loss = (round_logits.clamp_min(0.0) - &round_logits * &b_yr
                            + (-round_logits.abs()).exp().log1p())
                        .mean(Kind::Float);
                        let clr_loss = (clear_logits.clamp_min(0.0) - &clear_logits * &b_yc
                            + (-clear_logits.abs()).exp().log1p())
                        .mean(Kind::Float);
                        let critic_loss = &value_loss + &rnd_loss + &clr_loss;

                        critic_opt.backward_step(&critic_loss, c_lr, 0.5);

                        vf_acc += value_loss.detach();
                        rbce_acc += rnd_loss.detach();
                        cbce_acc += clr_loss.detach();
                    }
                    c_batches += 1;
                    start_idx += len;
                }
            }

            if let Some(ref g) = distill_graphs {
                vf_acc += &g.c_vf_acc;
                rbce_acc += &g.c_rbce_acc;
                cbce_acc += &g.c_cbce_acc;
            }
            let cbf = c_batches.max(1) as f64;
            last_vf = f64::try_from(&vf_acc).unwrap_or(0.0) / cbf;
            last_rbce = f64::try_from(&rbce_acc).unwrap_or(0.0) / cbf;
            last_cbce = f64::try_from(&cbce_acc).unwrap_or(0.0) / cbf;
        }
        let dt_ref = t_ref.elapsed().as_secs_f64();

        // Full-horizon counterfactual SoulShop oracle: rolls every valid purchase subset forward
        // with per-round CRN resync through R18* (early) or R99 terminal (mid/late) in a single
        // direct lockstep GPU batch (~1.5M steps/s on RTX 4090), eliminating ~3-round Critic myopia.
        let t_cf = Instant::now();
        let cf_out = if let Some(ref mut srv) = gpu_eval {
            label_shop_states_counterfactual(
                data,
                CfBackend::Gpu(srv),
                &cf_early_states,
                &cf_late_states,
            )
        } else {
            let cf_cpu = CpuNet::from_net(&net);
            label_shop_states_counterfactual(
                data,
                CfBackend::Cpu(&cf_cpu),
                &cf_early_states,
                &cf_late_states,
            )
        };
        let dt_cf = t_cf.elapsed().as_secs_f64();

        // Run Search Oracle backed by `GpuEvalServer` (80 oversubscribed CPU workers coalescing
        // into CUDA-Graph buckets on RTX 4090) or local `CpuNet` on macOS/CPU.
        let t_srch = Instant::now();

        struct LabeledCrisis {
            stats: PhaseStats,
            obs: [f32; OBS_DIM],
            mask: [bool; NUM_ACTIONS],
            pi: [f32; NUM_ACTIONS],
            pw: f32,
            disagreed: bool,
        }

        let cliff_eps = match cliff_round {
            Some(cr) if cr < 99 && cfg.anchor_episodes > 0 => {
                let base = (cfg.anchor_episodes * 4).min(MAX_CLIFF_ANCHOR_EPISODES);
                (base * 18 / cr.max(9)).clamp(cfg.anchor_episodes.min(8), MAX_CLIFF_ANCHOR_EPISODES)
            }
            _ => 0,
        };

        enum SearchTask<'a> {
            Anchor(u64),
            Cliff(u64),
            Dagger(&'a [ChallengeState]),
        }
        enum SearchOut {
            Anchor(AnchorEpisodeOut),
            Cliff(AnchorEpisodeOut),
            Dagger(Vec<LabeledCrisis>, usize, usize),
        }

        let mut tasks: Vec<SearchTask<'_>> = Vec::with_capacity(
            cfg.anchor_episodes + cliff_eps + harvested.len().div_ceil(DAGGER_TASK_CHUNK),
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
                            SearchOut::Anchor(collect_anchor_search_episode(
                                data,
                                backend,
                                ep_seed,
                                None,
                                cliff_round,
                                &mut leaf_cache,
                            ))
                        }
                        SearchTask::Cliff(ep_seed) => {
                            SearchOut::Cliff(collect_anchor_search_episode(
                                data,
                                backend,
                                ep_seed,
                                cliff_round,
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
                                let pw = if hst.phase == Phase::SoulShop {
                                    if dec.disagreed { 6.0 } else { 2.0 }
                                } else if dec.disagreed {
                                    6.0
                                } else {
                                    1.5
                                };
                                out.push(LabeledCrisis {
                                    stats: st,
                                    obs: o,
                                    mask: m,
                                    pi: dec.pi,
                                    pw,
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
            let cpu_net = CpuNet::from_net(&net);
            run_search_phase(EvalBackend::Cpu(&cpu_net))
        };
        indexed_outputs.sort_unstable_by_key(|(idx, _)| *idx);
        let outputs: Vec<SearchOut> = indexed_outputs.into_iter().map(|(_, o)| o).collect();
        let dt_srch = t_srch.elapsed().as_secs_f64();

        let mut labeled = Vec::with_capacity(harvested.len());
        let mut anchor_res = Vec::with_capacity(cfg.anchor_episodes);
        let mut cliff_res = Vec::with_capacity(cliff_eps);
        let mut cache_hits = 0usize;
        let mut cache_total = 0usize;
        for out in outputs {
            match out {
                SearchOut::Anchor(a) => anchor_res.push(a),
                SearchOut::Cliff(c) => cliff_res.push(c),
                SearchOut::Dagger(mut items, hits, tot) => {
                    labeled.append(&mut items);
                    cache_hits += hits;
                    cache_total += tot;
                }
            }
        }

        // Decay previous DAgger pool weights before merging fresh crisis + counterfactual shop states.
        for w in &mut dagger_pool.pw {
            *w *= DAGGER_POOL_DECAY;
        }
        let dagger_new = labeled.len() + cf_out.batch.len();
        let mut dagger_dis = cf_out.early_dis + cf_out.late_dis;
        let mut dag_stats = PhaseStats::default();
        for item in labeled {
            dag_stats.merge(&item.stats);
            if item.disagreed {
                dagger_dis += 1;
            }
            dagger_pool.push(&item.obs, &item.mask, &item.pi, item.pw);
        }
        dag_stats.merge(&cf_out.stats);
        dagger_pool.extend(&cf_out.batch);
        dagger_pool.trim_oldest_to(MAX_DAGGER_POOL);
        let dag_dis_pct = (dagger_dis as f64) * 100.0 / (dagger_new.max(1) as f64);

        let n_anch = anchor_res.len().max(1) as f64;
        let srch_clr =
            (anchor_res.iter().filter(|r| r.survived_clear).count() as f64) * 100.0 / n_anch;
        let srch_nd =
            (anchor_res.iter().filter(|r| r.survived_zero_death).count() as f64) * 100.0 / n_anch;
        let cliff_clr = if cliff_res.is_empty() {
            0.0
        } else {
            (cliff_res.iter().filter(|r| r.survived_clear).count() as f64) * 100.0
                / (cliff_res.len() as f64)
        };
        let mut anch_stats = PhaseStats::default();
        let mut anchor_batch = SampleBatch::default();
        let mut gate_skips = 0usize;
        let mut gate_rk_checked = 0usize;
        let mut gate_rk_disagreed = 0usize;
        for ep in anchor_res.into_iter().chain(cliff_res) {
            anch_stats.merge(&ep.stats);
            anchor_batch.extend(&ep.batch);
            cache_hits += ep.cache_hits;
            cache_total += ep.cache_total;
            gate_skips += ep.skipped_searches;
            gate_rk_checked += ep.gate_rk_checked;
            gate_rk_disagreed += ep.gate_rk_disagreed;
        }
        let cache_hit_pct = (cache_hits as f64) * 100.0 / (cache_total.max(1) as f64);

        // Stratified 50/50 actor updates on &net.actor_vs (single per-epoch index upload, zero per-step H2D syncs).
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
            let mut dag_perm: Vec<i64> = (0..n_dag as i64).collect();
            let mut anc_perm: Vec<i64> = (0..n_anc as i64).map(|i| i + n_dag as i64).collect();

            let mb = cfg.batch_size.max(2);
            let steps_per_epoch = (n_dag + n_anc).div_ceil(mb).max(1);
            let (d_take, a_take) = match (n_dag > 0, n_anc > 0) {
                (true, true) => {
                    let dt = (mb / 2).max(1);
                    let at = mb.saturating_sub(dt).max(1);
                    (dt, at)
                }
                (true, false) => (mb.min(n_dag), 0),
                (false, true) => (0, mb.min(n_anc)),
                (false, false) => unreachable!(),
            };
            let step_len = (d_take + a_take) as i64;
            let mut d_step_buf = Vec::with_capacity(d_take);
            let mut a_step_buf = Vec::with_capacity(a_take);
            let mut step_idx_buf = Vec::with_capacity(steps_per_epoch * (d_take + a_take));

            for _epoch in 0..cfg.epochs {
                let progress = (global_epoch as f64) / (total_epochs as f64);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress.clamp(0.0, 1.0)).cos());
                let cur_lr = cfg.lr * 0.1 + (cfg.lr - cfg.lr * 0.1) * cosine;
                global_epoch += 1;

                rng.shuffle(&mut dag_perm);
                rng.shuffle(&mut anc_perm);
                let mut d_cur = 0usize;
                let mut a_cur = 0usize;

                step_idx_buf.clear();
                for _ in 0..steps_per_epoch {
                    if d_take > 0 {
                        fill_cyclic_indices(&mut d_step_buf, &dag_perm, &mut d_cur, d_take);
                        step_idx_buf.extend_from_slice(&d_step_buf);
                    }
                    if a_take > 0 {
                        fill_cyclic_indices(&mut a_step_buf, &anc_perm, &mut a_cur, a_take);
                        step_idx_buf.extend_from_slice(&a_step_buf);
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

        let t_ev = Instant::now();
        let (summary, _) = if let Some(ref mut srv) = gpu_eval {
            eval_greedy_policy_gpu(data, srv, cfg.eval_episodes, DISTILL_VAL_SEED, None)
        } else {
            eval_greedy_policy(
                data,
                EvalBackend::Cpu(&CpuNet::from_net(&net)),
                cfg.eval_episodes,
                DISTILL_VAL_SEED,
                None,
            )
        };
        let dt_ev = t_ev.elapsed().as_secs_f64();
        println!(
            "iter={}/{} col={:5.1}%/{:5.1}% dag_new={:5} dag_pool={:6} dag_dis={:4.1}% srch={:5.1}%/{:5.1}% cliff=R{:2}({:5.1}%/{}) mc={:6} | pol_clr={:5.1}% pol_nd={:5.1}% pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} | ce={:.4} ent={:.3} vf={:.3} r_bce={:.3} c_bce={:.3} elapsed={:.1}s [pol={:.1}s ref={:.1}s cf={:.1}s srch={:.1}s act={:.1}s ev={:.1}s cache={:.1}% skip={} gate_dis={}/{}]",
            iter + 1,
            cfg.iters,
            pol_col_clr,
            pol_col_nd,
            dagger_new,
            dagger_pool.len(),
            dag_dis_pct,
            srch_clr,
            srch_nd,
            cliff_round.unwrap_or(0),
            cliff_clr,
            cliff_eps,
            n_mc,
            summary.clear_rate * 100.0,
            summary.zero_death_rate * 100.0,
            summary.mean_lp_remaining,
            summary.mean_turns_per_round,
            summary.mean_final_level,
            last_ce,
            last_ent,
            last_vf,
            last_rbce,
            last_cbce,
            start.elapsed().as_secs_f64(),
            dt_pol,
            dt_ref,
            dt_cf,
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
        if cf_out.early_n + cf_out.late_n > 0 {
            let e_pct = (cf_out.early_dis as f64) * 100.0 / (cf_out.early_n.max(1) as f64);
            let l_pct = (cf_out.late_dis as f64) * 100.0 / (cf_out.late_n.max(1) as f64);
            println!(
                "  CF-Shop: early={e_pct:4.1}%({}) late={l_pct:4.1}%({}) | PolBuyCom->Lv={} PolBuyUnq->Lv={} PolLv->BuyCom={} PolLv->BuyUnq={} BuyDiff={}",
                cf_out.early_n,
                cf_out.late_n,
                cf_out.pol_buy_com_cf_leave,
                cf_out.pol_buy_unq_cf_leave,
                cf_out.pol_leave_cf_buy_com,
                cf_out.pol_leave_cf_buy_unq,
                cf_out.buy_diff,
            );
        }

        net.save(&cfg.out_dir.join("latest.ot"))?;
        if is_better_eval(&summary, &best_summary) {
            best_summary = summary.clone();
            net.save(&cfg.out_dir.join("best.ot"))?;
            write_metrics_json(&cfg.out_dir.join("best_metrics.json"), &summary)?;
        }
    }

    Ok(())
}

enum CfBackend<'a> {
    Gpu(&'a mut GpuEvalServer),
    Cpu(&'a CpuNet),
}

#[derive(Default)]
struct CfShopOutput {
    batch: SampleBatch,
    stats: PhaseStats,
    early_n: usize,
    early_dis: usize,
    late_n: usize,
    late_dis: usize,
    pol_buy_com_cf_leave: usize,
    pol_buy_unq_cf_leave: usize,
    pol_leave_cf_buy_com: usize,
    pol_leave_cf_buy_unq: usize,
    buy_diff: usize,
}

#[derive(Clone, Copy, Default)]
struct CfSubsetAgg {
    sum_surv: f32,
    sum_clean: f32,
    sum_extra_busts: f32,
    sum_turns: f32,
    sum_disc_ret: f32,
    sum_boot_v: f32,
}

#[inline]
fn cf_round_crn_seed(seed_k: u64, round: usize) -> u64 {
    seed_k ^ (round as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

/// Evaluates all valid purchase subsets of harvested `early_shop` (`R1-17 -> R18*`) and
/// `late_shop` (`R18-98 -> R99` terminal) states via CRN-resynced greedy rollouts in a single
/// direct lockstep GPU/CPU batch, producing full-horizon Pareto-undominated KL targets `pi*`.
fn label_shop_states_counterfactual(
    data: &GameData,
    mut backend: CfBackend<'_>,
    early_states: &[ChallengeState],
    late_states: &[ChallengeState],
) -> CfShopOutput {
    let mut out = CfShopOutput::default();
    let total_states = early_states.len() + late_states.len();
    if total_states == 0 {
        return out;
    }

    let states: Vec<&ChallengeState> = early_states.iter().chain(late_states.iter()).collect();
    let n_early = early_states.len();
    let leave_act = Action::LeaveSoulShop.to_index();

    struct CfJob {
        state_idx: usize,
        sub_pos: usize,
        sub_mask: usize,
        seed_k: u64,
        target_round: usize,
    }

    let mut state_subsets: Vec<Vec<usize>> = Vec::with_capacity(total_states);
    let mut aggs: Vec<Vec<CfSubsetAgg>> = Vec::with_capacity(total_states);
    let mut jobs: Vec<CfJob> = Vec::new();

    for (si, st) in states.iter().enumerate() {
        let valid = valid_shop_subsets(data, st);
        let is_early = si < n_early;
        let k_reps = if is_early { CF_EARLY_K } else { CF_LATE_K };
        let target_round = if is_early {
            EARLY_SHOP_TARGET_ROUND
        } else {
            99
        };
        let root_crn = st.root_crn_seed();
        aggs.push(vec![CfSubsetAgg::default(); valid.len()]);
        if valid.len() > 1 {
            for (sub_pos, &sub_mask) in valid.iter().enumerate() {
                for k in 0..k_reps {
                    let seed_k = root_crn
                        ^ ((k as u64)
                            .wrapping_add(1)
                            .wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    jobs.push(CfJob {
                        state_idx: si,
                        sub_pos,
                        sub_mask,
                        seed_k,
                        target_round,
                    });
                }
            }
        }
        state_subsets.push(valid);
    }

    struct CfSim {
        state_idx: usize,
        sub_pos: usize,
        seed_k: u64,
        target_round: usize,
        root_busts: u16,
        st: ChallengeState,
        step_obs: [f32; OBS_DIM],
        step_mask: [bool; NUM_ACTIONS],
        disc_ret: f32,
        disc_g: f32,
        turns: u32,
        survived: bool,
        done: bool,
    }

    #[inline]
    fn step_cf_sim(data: &GameData, sim: &mut CfSim, act: usize) {
        let prev_turn = sim.st.turn_in_round;
        let res = sim.st.step(data, act);
        if res.round_advanced || sim.st.turn_in_round != prev_turn {
            sim.turns += 1;
        }
        if res.round_advanced && !res.done {
            sim.st.rng = Rng::new(cf_round_crn_seed(sim.seed_k, sim.st.round));
        }
        sim.disc_ret += sim.disc_g * res.reward;
        sim.disc_g *= if res.done {
            0.0
        } else if res.round_cleared {
            GAMMA_ROUND
        } else {
            GAMMA_INTRA
        };
        if res.cleared || sim.st.round > sim.target_round {
            sim.survived = true;
            sim.done = true;
        } else if res.done {
            sim.done = true;
        }
    }

    #[inline]
    fn fast_forward_cf_sim(data: &GameData, sim: &mut CfSim) {
        while !sim.done {
            sim.st.legal_action_mask(data, &mut sim.step_mask);
            let mut cnt = 0usize;
            let mut first = 0usize;
            for (a, &ok) in sim.step_mask.iter().enumerate() {
                if ok {
                    if cnt == 0 {
                        first = a;
                    }
                    cnt += 1;
                    if cnt > 1 {
                        break;
                    }
                }
            }
            if cnt > 1 {
                sim.st.write_obs(data, &mut sim.step_obs);
                return;
            }
            step_cf_sim(data, sim, first);
        }
    }

    let spawn_sim = |job: &CfJob| -> CfSim {
        let root = states[job.state_idx];
        let mut st = root.clone();
        st.rng = Rng::new(job.seed_k);
        for slot in 0..3 {
            if (job.sub_mask & (1 << slot)) != 0 {
                st.step(data, Action::BuySoulOffer(slot).to_index());
            }
        }
        if st.phase == Phase::SoulShop {
            st.step(data, leave_act);
        }
        let (r1, g1) = root.transition_reward_gamma(data, &st);
        let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
        let failed = matches!(st.phase, Phase::Terminal { cleared: false });
        let reached = cleared || st.round > job.target_round;
        let mut sim = CfSim {
            state_idx: job.state_idx,
            sub_pos: job.sub_pos,
            seed_k: job.seed_k,
            target_round: job.target_round,
            root_busts: root.total_busts,
            st,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            disc_ret: r1,
            disc_g: g1,
            turns: 0,
            survived: reached,
            done: reached || failed,
        };
        if !sim.done {
            fast_forward_cf_sim(data, &mut sim);
        }
        sim
    };

    let slot_cap = match backend {
        CfBackend::Gpu(_) => MAX_GPU_BATCH,
        CfBackend::Cpu(_) => 256,
    };
    let mut active: Vec<CfSim> = Vec::with_capacity(slot_cap);
    let mut boot_meta: Vec<(usize, usize, f32)> = Vec::new();
    let mut boot_obs: Vec<f32> = Vec::new();
    let mut next_job = 0usize;

    let mut record_done = |sim: CfSim| {
        let a = &mut aggs[sim.state_idx][sim.sub_pos];
        if sim.survived {
            a.sum_surv += 1.0;
            if sim.st.total_busts == sim.root_busts {
                a.sum_clean += 1.0;
            }
        }
        a.sum_extra_busts += sim.st.total_busts.saturating_sub(sim.root_busts) as f32;
        a.sum_turns += sim.turns as f32;
        a.sum_disc_ret += sim.disc_ret;
        if sim.state_idx < n_early && !sim.st.is_terminal() && sim.disc_g > 0.0 {
            let mut o = [0.0f32; OBS_DIM];
            sim.st.write_obs(data, &mut o);
            boot_obs.extend_from_slice(&o);
            boot_meta.push((sim.state_idx, sim.sub_pos, sim.disc_g));
        }
    };

    let refill = |act: &mut Vec<CfSim>, next: &mut usize, rec: &mut dyn FnMut(CfSim)| {
        while act.len() < slot_cap && *next < jobs.len() {
            let need = slot_cap.saturating_sub(act.len()).min(jobs.len() - *next);
            let slice = &jobs[*next..*next + need];
            *next += need;
            let spawned: Vec<CfSim> = if need >= 32 {
                slice.par_iter().map(spawn_sim).collect()
            } else {
                slice.iter().map(spawn_sim).collect()
            };
            for sim in spawned {
                if sim.done {
                    rec(sim);
                } else {
                    act.push(sim);
                }
            }
        }
    };

    refill(&mut active, &mut next_job, &mut record_done);
    let mut cpu_obs = Vec::new();
    let mut cpu_mask = Vec::new();
    let mut cpu_lp = Vec::new();

    while !active.is_empty() {
        let n = active.len();
        let lp_slice: &[f32] = match &mut backend {
            CfBackend::Gpu(srv) => {
                {
                    let (obs_dst, mask_dst) = srv.stage_inputs_mut(n);
                    if n >= 64 {
                        active
                            .par_iter()
                            .zip(obs_dst.par_chunks_mut(OBS_DIM))
                            .zip(mask_dst.par_chunks_mut(NUM_ACTIONS))
                            .with_min_len(64)
                            .for_each(|((sim, o), m)| {
                                o.copy_from_slice(&sim.step_obs);
                                m.copy_from_slice(&sim.step_mask);
                            });
                    } else {
                        for (row, sim) in active.iter().enumerate() {
                            obs_dst[row * OBS_DIM..(row + 1) * OBS_DIM]
                                .copy_from_slice(&sim.step_obs);
                            mask_dst[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                                .copy_from_slice(&sim.step_mask);
                        }
                    }
                }
                srv.run_actor_staged(n)
            }
            CfBackend::Cpu(cpu_net) => {
                cpu_obs.resize(n * OBS_DIM, 0.0);
                cpu_mask.resize(n * NUM_ACTIONS, false);
                cpu_lp.resize(n * NUM_ACTIONS, 0.0);
                for (row, sim) in active.iter().enumerate() {
                    cpu_obs[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&sim.step_obs);
                    cpu_mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .copy_from_slice(&sim.step_mask);
                }
                cpu_net.infer_batch_actor(&cpu_obs, &cpu_mask, n, &mut cpu_lp);
                &cpu_lp[..n * NUM_ACTIONS]
            }
        };

        if n >= 64 {
            active
                .par_iter_mut()
                .zip(lp_slice.par_chunks(NUM_ACTIONS))
                .with_min_len(64)
                .for_each(|(sim, lp)| {
                    let act = select_greedy_action(lp, &sim.step_mask);
                    step_cf_sim(data, sim, act);
                    if !sim.done {
                        fast_forward_cf_sim(data, sim);
                    }
                });
        } else {
            for (row, sim) in active.iter_mut().enumerate() {
                let lp = &lp_slice[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(lp, &sim.step_mask);
                step_cf_sim(data, sim, act);
                if !sim.done {
                    fast_forward_cf_sim(data, sim);
                }
            }
        }

        let mut i = 0usize;
        let mut any_done = false;
        while i < active.len() {
            if active[i].done {
                any_done = true;
                let sim = active.swap_remove(i);
                record_done(sim);
            } else {
                i += 1;
            }
        }
        if any_done && next_job < jobs.len() {
            refill(&mut active, &mut next_job, &mut record_done);
        }
    }

    // Batched Critic continuation bootstrap for early_shop (`R18*`) non-terminal endpoints.
    let n_boot = boot_meta.len();
    if n_boot > 0 {
        let mut off = 0usize;
        let mut bv = Vec::new();
        let mut bpr = Vec::new();
        let mut bpc = Vec::new();
        while off < n_boot {
            let chunk = MAX_GPU_BATCH.min(n_boot - off);
            match &mut backend {
                CfBackend::Gpu(srv) => {
                    srv.stage_obs_mut(chunk)
                        .copy_from_slice(&boot_obs[off * OBS_DIM..(off + chunk) * OBS_DIM]);
                    let crit = srv.run_critic_staged(chunk);
                    for j in 0..chunk {
                        let (si, sp, g) = boot_meta[off + j];
                        aggs[si][sp].sum_boot_v += g * crit[j * 3];
                    }
                }
                CfBackend::Cpu(cpu_net) => {
                    bv.resize(chunk, 0.0);
                    bpr.resize(chunk, 0.0);
                    bpc.resize(chunk, 0.0);
                    cpu_net.infer_batch_critic(
                        &boot_obs[off * OBS_DIM..(off + chunk) * OBS_DIM],
                        chunk,
                        &mut bv,
                        &mut bpr,
                        &mut bpc,
                    );
                    for j in 0..chunk {
                        let (si, sp, g) = boot_meta[off + j];
                        aggs[si][sp].sum_boot_v += g * bv[j];
                    }
                }
            }
            off += chunk;
        }
    }

    // Evaluate root actor log-probs for all shop states in batched chunks.
    let mut root_obs = vec![0.0f32; total_states * OBS_DIM];
    let mut root_mask = vec![false; total_states * NUM_ACTIONS];
    let mut root_lp = vec![0.0f32; total_states * NUM_ACTIONS];
    for (i, st) in states.iter().enumerate() {
        st.write_obs(data, &mut root_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
        st.legal_action_mask(data, &mut root_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
    }
    let mut off = 0usize;
    while off < total_states {
        let chunk = MAX_GPU_BATCH.min(total_states - off);
        match &mut backend {
            CfBackend::Gpu(srv) => {
                {
                    let (obs_dst, mask_dst) = srv.stage_inputs_mut(chunk);
                    obs_dst.copy_from_slice(&root_obs[off * OBS_DIM..(off + chunk) * OBS_DIM]);
                    mask_dst.copy_from_slice(
                        &root_mask[off * NUM_ACTIONS..(off + chunk) * NUM_ACTIONS],
                    );
                }
                let lp = srv.run_actor_staged(chunk);
                root_lp[off * NUM_ACTIONS..(off + chunk) * NUM_ACTIONS].copy_from_slice(lp);
            }
            CfBackend::Cpu(cpu_net) => {
                cpu_net.infer_batch_actor(
                    &root_obs[off * OBS_DIM..(off + chunk) * OBS_DIM],
                    &root_mask[off * NUM_ACTIONS..(off + chunk) * NUM_ACTIONS],
                    chunk,
                    &mut root_lp[off * NUM_ACTIONS..(off + chunk) * NUM_ACTIONS],
                );
            }
        }
        off += chunk;
    }

    for (si, st) in states.iter().enumerate() {
        let valid = &state_subsets[si];
        if valid.len() <= 1 {
            continue;
        }
        let obs = &root_obs[si * OBS_DIM..(si + 1) * OBS_DIM];
        let mask = &root_mask[si * NUM_ACTIONS..(si + 1) * NUM_ACTIONS];
        let lp = &root_lp[si * NUM_ACTIONS..(si + 1) * NUM_ACTIONS];
        let is_early = si < n_early;
        let inv_k = 1.0f32 / (if is_early { CF_EARLY_K } else { CF_LATE_K } as f32);
        let w_bust = if is_early {
            w_bust_for_lp(st.lp)
        } else {
            W_BUST_NONFATAL
        };

        let subset_evals: Vec<(usize, TreeEval)> = valid
            .iter()
            .enumerate()
            .map(|(sp, &sub_mask)| {
                let a = aggs[si][sp];
                let ev = if is_early {
                    TreeEval {
                        bust: 0.0,
                        p_round: a.sum_clean * inv_k,
                        p_clear: a.sum_surv * inv_k,
                        q: (a.sum_disc_ret + a.sum_boot_v) * inv_k,
                    }
                } else {
                    TreeEval {
                        bust: a.sum_extra_busts * inv_k,
                        p_round: a.sum_clean * inv_k,
                        p_clear: a.sum_surv * inv_k,
                        q: -CF_TURN_PENALTY * (a.sum_turns * inv_k),
                    }
                };
                (sub_mask, ev)
            })
            .collect();

        let best_for_action = assign_undominated_shop_credits(&subset_evals, w_bust);
        let mut scored = Vec::with_capacity(4);
        for (k, ev_opt) in best_for_action.iter().enumerate() {
            let act = 44 + k;
            if mask[act]
                && let Some(ev) = *ev_opt
            {
                scored.push((act, ev));
            }
        }
        if scored.is_empty() {
            continue;
        }
        let (cf_act, pi) = build_search_policy(st, mask, lp, &scored, w_bust);
        let pol_act = select_greedy_action(lp, mask);
        let disagreed = cf_act != pol_act;
        if is_early {
            out.early_n += 1;
            if disagreed {
                out.early_dis += 1;
            }
        } else {
            out.late_n += 1;
            if disagreed {
                out.late_dis += 1;
            }
        }
        if disagreed {
            let pol_slot = (44..47).contains(&pol_act).then_some(pol_act - 44);
            let cf_slot = (44..47).contains(&cf_act).then_some(cf_act - 44);
            match (pol_slot, cf_slot) {
                (Some(ps), None) if cf_act == leave_act => {
                    if let Some(s_idx) = st.shop_offers[ps] {
                        if data.souls[s_idx].category == SoulCategory::Common {
                            out.pol_buy_com_cf_leave += 1;
                        } else {
                            out.pol_buy_unq_cf_leave += 1;
                        }
                    }
                }
                (None, Some(cs)) if pol_act == leave_act => {
                    if let Some(s_idx) = st.shop_offers[cs] {
                        if data.souls[s_idx].category == SoulCategory::Common {
                            out.pol_leave_cf_buy_com += 1;
                        } else {
                            out.pol_leave_cf_buy_unq += 1;
                        }
                    }
                }
                (Some(_), Some(_)) => out.buy_diff += 1,
                _ => {}
            }
        }
        out.stats.record(st.phase, st.lp, disagreed);
        let pw = if disagreed { 8.0 } else { 3.0 };
        out.batch.push(obs, mask, &pi, pw);
    }

    out
}
