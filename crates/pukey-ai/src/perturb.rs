use anyhow::{Result, bail};
use pukey_engine::search::{LeafCache, select_action_for_distill_cached};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;
use std::collections::{HashSet, VecDeque};
use std::time::Instant;
use tch::Device;

use crate::eval::{AgentMode, CliffEvalSummary, eval_cliff_snapshots_gpu};
use crate::gpu_eval::{CaptureMode, EvalBackend, GpuEvalServer, MAX_GPU_BATCH};
use crate::model::{PolicyValueNet, cpu_net_from_model};
use crate::snapshot_bank::SnapshotBank;

/// Maximum `--count` accepted by `probe-starts` to avoid oversized allocations.
pub const MAX_PROBE_COUNT: usize = 16_384;

const PERTURB_REWIND_WINDOW: usize = 6;
const PERTURB_PLAN_RNG_MIX: u64 = 0x9e37_79b9_7f4a_7c15;
const PERTURB_WARMUP_ENV_MIX: u64 = 0x243f_6a88_85a3_08d3;
const PERTURB_INIT_WORLD_MIX: u64 = 0xbf58_476d_1ce4_e5b9;
const PERTURB_ACT_MIX: u64 = 0xd6e8_feb8_6659_fd93;
const PERTURB_POST_WORLD_MIX: u64 = 0x94d0_49bb_1331_11eb;
const PERTURB_POST_ENV_MIX: u64 = 0x517c_c1b7_2722_0a95;
const PERTURB_UNIFORM_K_MIX: u64 = 0x7777_3333_5555_9999;

/// Validates `probe-starts` CLI dimensions before loading models or banks.
pub fn validate_probe_args(count: usize, max_uniform_k: usize) -> Result<()> {
    if count == 0 {
        bail!("probe-starts requires --count > 0");
    }
    if count > MAX_PROBE_COUNT {
        bail!("probe-starts --count {count} exceeds maximum {MAX_PROBE_COUNT}");
    }
    if max_uniform_k.checked_add(1).is_none() {
        bail!("probe-starts --max-uniform-k {max_uniform_k} overflows range bound");
    }
    Ok(())
}

/// Terminal reason that triggered a rewind back into the safe pre-terminal decision window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmupRewind {
    None,
    Cleared,
    Failed,
}

/// Non-terminal start state produced by multi-scale warmup perturbation from a `SnapshotBank` entry.
#[derive(Debug, Clone)]
pub struct PerturbedStart {
    pub state: ChallengeState,
    pub seed: u64,
    pub has_choice: bool,
    pub k_target: usize,
    pub k_taken: usize,
    pub rewind: WarmupRewind,
    pub busted_during_warmup: bool,
}

#[derive(Debug, Clone, Copy)]
struct WarmupPlan {
    k_target: usize,
    temp: f32,
    eps_uniform: f32,
}

#[inline]
fn log_uniform(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    let ratio = (hi / lo).ln();
    (lo.ln() + rng.next_f32() * ratio).exp()
}

/// Hybrid policy-anchored + uniform-random stress perturbation schedule:
/// - 20% pristine bank state (`K = 0`)
/// - 40% short tactical drift (`K = 1..=20`, `T in [1.5, 4.5]`, `eps = 0.10`)
/// - 25% medium multi-round build drift (`K = 21..=80`, `T in [1.2, 2.5]`, `eps = 0.05`)
/// - 15% uniform-random stress drift (`K = 1..=60`, `T = 1.0`, `eps = 1.0`, with rewind)
fn sample_policy_anchored_plan(rng: &mut Rng) -> WarmupPlan {
    let u = rng.next_f32();
    if u < 0.20 {
        WarmupPlan {
            k_target: 0,
            temp: 1.0,
            eps_uniform: 0.0,
        }
    } else if u < 0.60 {
        WarmupPlan {
            k_target: 1 + rng.gen_range(20),
            temp: log_uniform(rng, 1.5, 4.5),
            eps_uniform: 0.10,
        }
    } else if u < 0.85 {
        WarmupPlan {
            k_target: 21 + rng.gen_range(60),
            temp: log_uniform(rng, 1.2, 2.5),
            eps_uniform: 0.05,
        }
    } else {
        WarmupPlan {
            k_target: 1 + rng.gen_range(60),
            temp: 1.0,
            eps_uniform: 1.0,
        }
    }
}

/// Non-linearly combines `call_seed` and `st_seed` so strided iteration seeds never cancel.
#[inline]
fn mix_seed_key(call_seed: u64, st_seed: u64) -> u64 {
    let a = Rng::new(call_seed ^ PERTURB_PLAN_RNG_MIX).next_u64();
    let b = Rng::new(st_seed ^ PERTURB_WARMUP_ENV_MIX).next_u64();
    Rng::new(a.wrapping_add(b.rotate_left(29))).next_u64()
}

#[inline]
fn plan_for_seed(call_seed: u64, st_seed: u64) -> WarmupPlan {
    let key = mix_seed_key(call_seed, st_seed);
    let mut prng = Rng::new(key ^ PERTURB_PLAN_RNG_MIX);
    sample_policy_anchored_plan(&mut prng)
}

/// Resamples hidden `glass_drinks` weighted by belief-consistent world probabilities while
/// preserving all opened glasses and Heaven-or-Hell overrides.
fn resample_hidden_glasses(st: &mut ChallengeState, rng: &mut Rng) {
    if !st.is_board_phase() {
        return;
    }
    let worlds = st.belief.consistent_worlds();
    if worlds.len <= 1 {
        return;
    }
    let total_w: f32 = worlds.entries[..worlds.len].iter().map(|e| e.1).sum();
    if !total_w.is_finite() || total_w <= 0.0 {
        return;
    }
    let target = rng.next_f32() * total_w;
    let mut acc = 0.0f32;
    let mut picked = worlds.entries[worlds.len - 1].0;
    for &(drinks, w) in &worlds.entries[..worlds.len] {
        acc += w;
        if target < acc {
            picked = drinks;
            break;
        }
    }
    st.glass_drinks = picked;
}

fn count_legal_actions(
    data: &GameData,
    st: &ChallengeState,
    mask: &mut [bool; NUM_ACTIONS],
) -> (usize, usize) {
    st.legal_action_mask(data, mask);
    let mut cnt = 0usize;
    let mut first = 0usize;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            if cnt == 0 {
                first = i;
            }
            cnt += 1;
        }
    }
    (cnt, first)
}

/// Samples a legal action from tempered policy logits with an optional uniform-random override.
pub fn sample_tempered_action(
    lp: &[f32],
    mask: &[bool],
    temp: f32,
    eps_uniform: f32,
    rng: &mut Rng,
) -> Option<usize> {
    let mut legal = [0usize; NUM_ACTIONS];
    let mut legal_cnt = 0usize;
    let limit = mask.len().min(NUM_ACTIONS);
    for (a, &ok) in mask[..limit].iter().enumerate() {
        if ok {
            legal[legal_cnt] = a;
            legal_cnt += 1;
        }
    }
    if legal_cnt == 0 {
        return None;
    }
    if legal_cnt == 1 {
        return Some(legal[0]);
    }
    if eps_uniform >= 1.0 || (eps_uniform > 0.0 && rng.chance_f32(eps_uniform)) {
        return Some(legal[rng.gen_range(legal_cnt)]);
    }

    let mut max_lp = f32::NEG_INFINITY;
    let mut any_finite = false;
    for &a in &legal[..legal_cnt] {
        if let Some(&v) = lp.get(a)
            && v.is_finite()
            && v > max_lp
        {
            max_lp = v;
            any_finite = true;
        }
    }
    if !any_finite {
        return Some(legal[rng.gen_range(legal_cnt)]);
    }

    let t = temp.max(1e-3);
    let mut weights = [0.0f32; NUM_ACTIONS];
    let mut total_w = 0.0f32;
    for (i, &a) in legal[..legal_cnt].iter().enumerate() {
        if let Some(&v) = lp.get(a)
            && v.is_finite()
        {
            let w = ((v - max_lp) / t).exp();
            if w.is_finite() && w > 0.0 {
                weights[i] = w;
                total_w += w;
            }
        }
    }
    if !total_w.is_finite() || total_w <= 0.0 {
        return Some(legal[rng.gen_range(legal_cnt)]);
    }

    let target = rng.next_f32() * total_w;
    let mut acc = 0.0f32;
    for (i, &a) in legal[..legal_cnt].iter().enumerate() {
        acc += weights[i];
        if target < acc && weights[i] > 0.0 {
            return Some(a);
        }
    }
    for (i, &a) in legal[..legal_cnt].iter().enumerate().rev() {
        if weights[i] > 0.0 {
            return Some(a);
        }
    }
    Some(legal[rng.gen_range(legal_cnt)])
}

struct WarmupEp {
    base_key: u64,
    seed: u64,
    initial_state: ChallengeState,
    st: ChallengeState,
    safe_ring: VecDeque<ChallengeState>,
    act_rng: Rng,
    k_target: usize,
    k_taken: usize,
    temp: f32,
    eps_uniform: f32,
    rewind: WarmupRewind,
    busted_during_warmup: bool,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
}

impl WarmupEp {
    fn new(base: &ChallengeState, call_seed: u64, st_seed: u64, plan: WarmupPlan) -> Self {
        // Derive every RNG stream from non-linearly mixed `(call_seed, st_seed)` (never `idx`) so
        // counterfactual twins sharing `st_seed` retain identical plans and common random numbers,
        // while strided iterations never cancel via XOR.
        let base_key = mix_seed_key(call_seed, st_seed);
        let mut initial_state = base.clone();
        let mut init_world_rng = Rng::new(base_key ^ PERTURB_INIT_WORLD_MIX);
        resample_hidden_glasses(&mut initial_state, &mut init_world_rng);
        initial_state.rng = Rng::new(base_key ^ PERTURB_WARMUP_ENV_MIX);
        let st = initial_state.clone();
        let act_rng = Rng::new(base_key ^ PERTURB_ACT_MIX);
        Self {
            base_key,
            seed: st_seed,
            initial_state,
            st,
            safe_ring: VecDeque::with_capacity(PERTURB_REWIND_WINDOW),
            act_rng,
            k_target: plan.k_target,
            k_taken: 0,
            temp: plan.temp,
            eps_uniform: plan.eps_uniform,
            rewind: WarmupRewind::None,
            busted_during_warmup: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }

    #[inline]
    fn needs_nn(&self) -> bool {
        self.k_taken < self.k_target
            && !crate::eval::is_rollout_stopped(&self.st)
            && self.legal_count > 1
    }

    #[inline]
    fn is_done(&self) -> bool {
        crate::eval::is_rollout_stopped(&self.st)
            || self.legal_count == 0
            || self.k_taken >= self.k_target
    }

    fn init_for_warmup(&mut self, data: &GameData) {
        if crate::eval::is_rollout_stopped(&self.st) {
            self.legal_count = 0;
            return;
        }
        if self.k_target == 0 {
            let (cnt, _) = count_legal_actions(data, &self.st, &mut self.step_mask);
            self.legal_count = cnt;
            return;
        }
        self.fast_forward_to_choice(data);
    }

    fn fast_forward_to_choice(&mut self, data: &GameData) {
        while !crate::eval::is_rollout_stopped(&self.st) {
            let (cnt, first) = count_legal_actions(data, &self.st, &mut self.step_mask);
            self.legal_count = cnt;
            if cnt == 0 {
                break;
            }
            if cnt > 1 {
                self.st.write_obs(data, &mut self.step_obs);
                return;
            }
            let res = self.st.step(data, first);
            if res.player_busted {
                self.busted_during_warmup = true;
            }
        }
        if crate::eval::is_rollout_stopped(&self.st) {
            self.legal_count = 0;
        }
    }

    fn step_with_action(&mut self, data: &GameData, act: usize) {
        if self.safe_ring.len() >= PERTURB_REWIND_WINDOW {
            self.safe_ring.pop_front();
        }
        self.safe_ring.push_back(self.st.clone());
        let res = self.st.step(data, act);
        if res.player_busted {
            self.busted_during_warmup = true;
        }
        self.k_taken += 1;
    }

    fn finalize(mut self, data: &GameData) -> Option<PerturbedStart> {
        if crate::eval::is_rollout_stalled(&self.st) {
            return None;
        }
        if self.st.is_terminal() {
            self.rewind = match self.st.phase {
                Phase::Terminal { cleared: true } => WarmupRewind::Cleared,
                _ => WarmupRewind::Failed,
            };
            self.st = self
                .safe_ring
                .front()
                .cloned()
                .unwrap_or(self.initial_state);
            if crate::eval::is_rollout_stalled(&self.st) {
                return None;
            }
            let mut post_world_rng = Rng::new(self.base_key ^ PERTURB_POST_WORLD_MIX);
            resample_hidden_glasses(&mut self.st, &mut post_world_rng);
            let (cnt, _) = count_legal_actions(data, &self.st, &mut self.step_mask);
            self.legal_count = cnt;
        } else {
            assert!(
                self.legal_count > 0,
                "non-terminal state has zero legal actions in warmup (phase={:?}, round={})",
                self.st.phase,
                self.st.round
            );
        }
        self.st.rng = Rng::new(self.base_key ^ PERTURB_POST_ENV_MIX);
        Some(PerturbedStart {
            state: self.st,
            seed: self.seed,
            has_choice: self.legal_count > 1,
            k_target: self.k_target,
            k_taken: self.k_taken,
            rewind: self.rewind,
            busted_during_warmup: self.busted_during_warmup,
        })
    }
}

fn run_uniform_eps(
    data: &GameData,
    base_states: &[(ChallengeState, u64)],
    call_seed: u64,
    plans: &[WarmupPlan],
) -> Vec<PerturbedStart> {
    let mut out: Vec<(usize, PerturbedStart)> = base_states
        .par_iter()
        .zip(plans.par_iter())
        .enumerate()
        .filter_map(|(idx, ((st, st_seed), &plan))| {
            if crate::eval::is_rollout_stopped(st) {
                return None;
            }
            let mut ep = WarmupEp::new(st, call_seed, *st_seed, plan);
            ep.init_for_warmup(data);
            while ep.needs_nn() {
                let Some(act) =
                    sample_tempered_action(&[], &ep.step_mask, ep.temp, 1.0, &mut ep.act_rng)
                else {
                    break;
                };
                ep.step_with_action(data, act);
                ep.fast_forward_to_choice(data);
            }
            ep.finalize(data).map(|ps| (idx, ps))
        })
        .collect();
    out.sort_unstable_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, s)| s).collect()
}

fn perturb_with_plans_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    base_states: &[(ChallengeState, u64)],
    call_seed: u64,
    plans: &[WarmupPlan],
) -> Vec<PerturbedStart> {
    if base_states.is_empty() {
        return Vec::new();
    }
    let total = base_states.len();
    let slot_cap = total.min(MAX_GPU_BATCH);
    let mut active: Vec<(usize, WarmupEp)> = Vec::with_capacity(slot_cap);
    let mut finished: Vec<(usize, PerturbedStart)> = Vec::with_capacity(total);
    let mut src_iter = base_states
        .iter()
        .zip(plans.iter())
        .enumerate()
        .filter(|(_, ((st, _), _))| !crate::eval::is_rollout_stopped(st));

    let refill =
        |act: &mut Vec<(usize, WarmupEp)>,
         fin: &mut Vec<(usize, PerturbedStart)>,
         src: &mut dyn Iterator<Item = (usize, (&(ChallengeState, u64), &WarmupPlan))>| {
            while act.len() < slot_cap {
                let Some((idx, ((st, st_seed), &plan))) = src.next() else {
                    break;
                };
                let mut ep = WarmupEp::new(st, call_seed, *st_seed, plan);
                ep.init_for_warmup(data);
                if ep.is_done() {
                    if let Some(ps) = ep.finalize(data) {
                        fin.push((idx, ps));
                    }
                } else {
                    act.push((idx, ep));
                }
            }
        };

    while active.len() < slot_cap {
        let Some((idx, ((st, st_seed), &plan))) = src_iter.next() else {
            break;
        };
        active.push((idx, WarmupEp::new(st, call_seed, *st_seed, plan)));
    }
    active.par_iter_mut().with_min_len(128).for_each(|(_, ep)| {
        ep.init_for_warmup(data);
    });
    let mut i = 0usize;
    while i < active.len() {
        if active[i].1.is_done() {
            let (idx, ep) = active.swap_remove(i);
            if let Some(ps) = ep.finalize(data) {
                finished.push((idx, ps));
            }
        } else {
            i += 1;
        }
    }
    refill(&mut active, &mut finished, &mut src_iter);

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
                    if let Some(act) = sample_tempered_action(
                        lp,
                        &ep.step_mask,
                        ep.temp,
                        ep.eps_uniform,
                        &mut ep.act_rng,
                    ) {
                        ep.step_with_action(data, act);
                        ep.fast_forward_to_choice(data);
                    } else {
                        ep.legal_count = 0;
                    }
                });
        } else {
            for (row, (_, ep)) in active.iter_mut().enumerate() {
                let lp = &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                if let Some(act) = sample_tempered_action(
                    lp,
                    &ep.step_mask,
                    ep.temp,
                    ep.eps_uniform,
                    &mut ep.act_rng,
                ) {
                    ep.step_with_action(data, act);
                    ep.fast_forward_to_choice(data);
                } else {
                    ep.legal_count = 0;
                }
            }
        }
        let mut any_done = false;
        let mut slot = 0usize;
        while slot < active.len() {
            if active[slot].1.is_done() {
                any_done = true;
                let (idx, ep) = active.swap_remove(slot);
                if let Some(ps) = ep.finalize(data) {
                    finished.push((idx, ps));
                }
            } else {
                slot += 1;
            }
        }
        if any_done {
            refill(&mut active, &mut finished, &mut src_iter);
        }
    }

    finished.sort_unstable_by_key(|(idx, _)| *idx);
    finished.into_iter().map(|(_, s)| s).collect()
}

fn perturb_with_plans_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    base_states: &[(ChallengeState, u64)],
    call_seed: u64,
    plans: &[WarmupPlan],
) -> Vec<PerturbedStart> {
    if base_states.is_empty() {
        return Vec::new();
    }
    let total = base_states.len();
    let chunk_size = total
        .div_ceil(rayon::current_num_threads().max(1))
        .clamp(8, 32);

    let mut finished: Vec<(usize, PerturbedStart)> = base_states
        .par_chunks(chunk_size)
        .zip(plans.par_chunks(chunk_size))
        .enumerate()
        .flat_map(|(c_idx, (st_chunk, plan_chunk))| {
            let mut active: Vec<(usize, WarmupEp)> = Vec::with_capacity(st_chunk.len());
            let mut local_fin: Vec<(usize, PerturbedStart)> = Vec::with_capacity(st_chunk.len());
            for (local_i, ((st, st_seed), &plan)) in
                st_chunk.iter().zip(plan_chunk.iter()).enumerate()
            {
                if crate::eval::is_rollout_stopped(st) {
                    continue;
                }
                let idx = c_idx * chunk_size + local_i;
                let mut ep = WarmupEp::new(st, call_seed, *st_seed, plan);
                ep.init_for_warmup(data);
                if ep.is_done() {
                    if let Some(ps) = ep.finalize(data) {
                        local_fin.push((idx, ps));
                    }
                } else {
                    active.push((idx, ep));
                }
            }
            let mut batch_obs = Vec::with_capacity(st_chunk.len() * OBS_DIM);
            let mut batch_mask = Vec::with_capacity(st_chunk.len() * NUM_ACTIONS);
            let mut batch_lp = vec![0.0f32; st_chunk.len() * NUM_ACTIONS];

            while !active.is_empty() {
                let nn_n = active.len();
                batch_obs.clear();
                batch_mask.clear();
                for (_, ep) in &active {
                    batch_obs.extend_from_slice(&ep.step_obs);
                    batch_mask.extend_from_slice(&ep.step_mask);
                }
                backend.infer_batch_actor_seq(&batch_obs, &batch_mask, nn_n, &mut batch_lp);

                // Step every row 1-to-1 with `batch_lp` BEFORE removing finished items.
                for (row, (_, ep)) in active.iter_mut().enumerate() {
                    let lp = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    if let Some(act) = sample_tempered_action(
                        lp,
                        &ep.step_mask,
                        ep.temp,
                        ep.eps_uniform,
                        &mut ep.act_rng,
                    ) {
                        ep.step_with_action(data, act);
                        ep.fast_forward_to_choice(data);
                    } else {
                        ep.legal_count = 0;
                    }
                }
                let mut slot = 0usize;
                while slot < active.len() {
                    if active[slot].1.is_done() {
                        let (idx, ep) = active.swap_remove(slot);
                        if let Some(ps) = ep.finalize(data) {
                            local_fin.push((idx, ps));
                        }
                    } else {
                        slot += 1;
                    }
                }
            }
            local_fin
        })
        .collect();

    finished.sort_unstable_by_key(|(idx, _)| *idx);
    finished.into_iter().map(|(_, s)| s).collect()
}

/// Applies the multi-scale policy-anchored perturbation schedule on GPU using `GpuEvalServer`.
pub fn perturb_bank_states_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    base_states: &[(ChallengeState, u64)],
    seed: u64,
) -> Vec<PerturbedStart> {
    let plans: Vec<WarmupPlan> = base_states
        .iter()
        .map(|(_, st_seed)| plan_for_seed(seed, *st_seed))
        .collect();
    perturb_with_plans_gpu(data, server, base_states, seed, &plans)
}

/// Applies the multi-scale policy-anchored perturbation schedule using CPU/batched `EvalBackend`.
pub fn perturb_bank_states_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    base_states: &[(ChallengeState, u64)],
    seed: u64,
) -> Vec<PerturbedStart> {
    let plans: Vec<WarmupPlan> = base_states
        .iter()
        .map(|(_, st_seed)| plan_for_seed(seed, *st_seed))
        .collect();
    perturb_with_plans_batched(data, backend, base_states, seed, &plans)
}

fn phase_bucket(phase: Phase) -> Option<usize> {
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

fn percentile_usize(sorted: &[usize], pct_num: usize, pct_den: usize) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len().saturating_sub(1) * pct_num) / pct_den;
    sorted[idx]
}

fn report_probe_arm(
    name: &str,
    data: &GameData,
    starts: &[PerturbedStart],
    cliff: &CliffEvalSummary,
    pc: &[f32],
    pnd: &[f32],
    search_stats: (usize, f64, f64, f64, f64),
) {
    let n = starts.len();
    if n == 0 {
        println!("\n[{name}] empty");
        return;
    }
    let nf = n as f64;
    let valid_cnt = starts
        .iter()
        .filter(|s| s.state.validate(data).is_ok())
        .count();
    let non_term_cnt = starts.iter().filter(|s| !s.state.is_terminal()).count();
    let multi_cnt = starts.iter().filter(|s| s.has_choice).count();
    let rew_clear_cnt = starts
        .iter()
        .filter(|s| s.rewind == WarmupRewind::Cleared)
        .count();
    let rew_fail_cnt = starts
        .iter()
        .filter(|s| s.rewind == WarmupRewind::Failed)
        .count();
    let rew_total_cnt = rew_clear_cnt + rew_fail_cnt;
    let busted_cnt = starts.iter().filter(|s| s.busted_during_warmup).count();
    let k_tgt_sum: u128 = starts.iter().map(|s| s.k_target as u128).sum();
    let k_tgt_mean = (k_tgt_sum as f64) / nf;
    let mut ks: Vec<usize> = starts.iter().map(|s| s.k_taken).collect();
    ks.sort_unstable();
    let k_sum: u128 = ks.iter().map(|&k| k as u128).sum();
    let k_mean = (k_sum as f64) / nf;
    let k_p50 = percentile_usize(&ks, 50, 100);
    let k_p90 = percentile_usize(&ks, 90, 100);

    let mut phase_cnt = [0usize; 6];
    let mut round_cnt = [0usize; 4];
    let mut lp_cnt = [0usize; 4];
    let mut alc_ratio_sum = 0.0f64;
    let mut hand_sum = 0.0f64;
    let mut coins_sum = 0.0f64;
    let mut unique_souls: HashSet<u64> = HashSet::with_capacity(n);
    for s in starts {
        if let Some(p) = phase_bucket(s.state.phase) {
            phase_cnt[p] += 1;
        }
        let rb = match s.state.round {
            0..=9 => 0,
            10..=25 => 1,
            26..=55 => 2,
            _ => 3,
        };
        round_cnt[rb] += 1;
        lp_cnt[s.state.lp.clamp(0, 3) as usize] += 1;
        alc_ratio_sum += s.state.player_alcohol as f64 / s.state.player_alcohol_max.max(1) as f64;
        hand_sum += s.state.hand.len() as f64;
        coins_sum += s.state.coins as f64;
        unique_souls.insert(s.state.owned_unique_souls);
    }
    let phase_h_bits: f64 = phase_cnt
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / nf;
            -p * p.log2()
        })
        .sum();

    let emp_clr = cliff.rescue_clear_rate * 100.0;
    let emp_nfb = cliff.clean_rescue_rate * 100.0;
    let emp_rsurv = cliff.round_survival_rate * 100.0;

    let mean_pc = pc.iter().map(|&v| v as f64).sum::<f64>() / nf;
    let mean_pnd = pnd.iter().map(|&v| v as f64).sum::<f64>() / nf;
    let corpse_cnt = pc.iter().filter(|&&v| v < 0.05).count();
    let gold_clr_cnt = pc.iter().filter(|&&v| (0.05..=0.95).contains(&v)).count();
    let gold_any_cnt = pc
        .iter()
        .zip(pnd.iter())
        .filter(|&(&c, &nd)| (0.05..=0.95).contains(&c) || (0.05..=0.95).contains(&nd))
        .count();
    let trivial_cnt = pc
        .iter()
        .zip(pnd.iter())
        .filter(|&(&c, &nd)| c > 0.98 && nd > 0.95)
        .count();

    let (sn, dis_pct, mean_kl, low_conf_pct, bust_risk_pct) = search_stats;
    println!("\n=== {name} (n={n}) ===");
    println!(
        "  Warmup   : valid={:.1}% non_term={:.1}% multi_choice={:.1}% | k_tgt={k_tgt_mean:.1} k_taken(mean={k_mean:.1}, p50={k_p50}, p90={k_p90}) | raw_surv={:.1}% rewound={:.1}%(death={:.1}%, clear={:.1}%) busted_warmup={:.1}%",
        valid_cnt as f64 * 100.0 / nf,
        non_term_cnt as f64 * 100.0 / nf,
        multi_cnt as f64 * 100.0 / nf,
        (n - rew_total_cnt) as f64 * 100.0 / nf,
        rew_total_cnt as f64 * 100.0 / nf,
        rew_fail_cnt as f64 * 100.0 / nf,
        rew_clear_cnt as f64 * 100.0 / nf,
        busted_cnt as f64 * 100.0 / nf,
    );
    println!(
        "  Phases   : BR={:.1}% Tr={:.1}% SG={:.1}% DE={:.1}% FR={:.1}% SS={:.1}% | H={phase_h_bits:.3} bits",
        phase_cnt[0] as f64 * 100.0 / nf,
        phase_cnt[1] as f64 * 100.0 / nf,
        phase_cnt[2] as f64 * 100.0 / nf,
        phase_cnt[3] as f64 * 100.0 / nf,
        phase_cnt[4] as f64 * 100.0 / nf,
        phase_cnt[5] as f64 * 100.0 / nf,
    );
    println!(
        "  State    : R[1-9={:.1}% 10-25={:.1}% 26-55={:.1}% 56-99={:.1}%] | LP[0={:.1}% 1={:.1}% 2={:.1}% 3={:.1}%] | alc={:.2} hand={:.2} coins={:.1} unique_souls={}/{n} ({:.1}%)",
        round_cnt[0] as f64 * 100.0 / nf,
        round_cnt[1] as f64 * 100.0 / nf,
        round_cnt[2] as f64 * 100.0 / nf,
        round_cnt[3] as f64 * 100.0 / nf,
        lp_cnt[0] as f64 * 100.0 / nf,
        lp_cnt[1] as f64 * 100.0 / nf,
        lp_cnt[2] as f64 * 100.0 / nf,
        lp_cnt[3] as f64 * 100.0 / nf,
        alc_ratio_sum / nf,
        hand_sum / nf,
        coins_sum / nf,
        unique_souls.len(),
        unique_souls.len() as f64 * 100.0 / nf,
    );
    println!(
        "  Recovery : emp_clr={emp_clr:.1}% emp_no_bust={emp_nfb:.1}% emp_round_surv={emp_rsurv:.1}% | critic(p_clr={:.1}%, p_nd={:.1}%) cal_err(clr={:+.1}pp, nd={:+.1}pp)",
        mean_pc * 100.0,
        mean_pnd * 100.0,
        mean_pc * 100.0 - emp_clr,
        mean_pnd * 100.0 - emp_nfb,
    );
    println!(
        "  Goldilcks: corpse(p_clr<5%)={:.1}% | gold_clr(5-95%)={:.1}% | gold_any(clr/nd 5-95%)={:.1}% | trivial(>98/>95%)={:.1}%",
        corpse_cnt as f64 * 100.0 / nf,
        gold_clr_cnt as f64 * 100.0 / nf,
        gold_any_cnt as f64 * 100.0 / nf,
        trivial_cnt as f64 * 100.0 / nf,
    );
    println!(
        "  Search   : n={sn} disagree={dis_pct:.1}% mean_kl={mean_kl:.4} low_conf={low_conf_pct:.1}% bust_risk={bust_risk_pct:.1}%",
    );
}

type SearchChunkStats = (usize, usize, f64, usize, usize);

fn validate_and_compute_search_kl(
    pi: &[f32; NUM_ACTIONS],
    root_lp: &[f32; NUM_ACTIONS],
    round: usize,
    phase: Phase,
) -> Result<f64> {
    let mut p_sum = 0.0f64;
    let mut row_kl = 0.0f64;
    for (a, &p) in pi.iter().enumerate() {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            bail!("invalid search prob ({p}) at action {a} (round={round}, phase={phase:?})");
        }
        p_sum += p as f64;
        if p > 1e-12 {
            let lp = root_lp[a];
            if !lp.is_finite() {
                bail!(
                    "non-finite root_lp ({lp}) at action {a} with search prob {p} (round={round}, phase={phase:?})"
                );
            }
            row_kl += (p as f64) * ((p.ln() - lp) as f64);
        }
    }
    if !(0.99..=1.01).contains(&p_sum) {
        bail!(
            "search prob distribution does not sum to 1 (sum={p_sum}, round={round}, phase={phase:?})"
        );
    }
    Ok(row_kl)
}

fn eval_search_chunk(
    data: &GameData,
    backend: EvalBackend<'_>,
    chunk: &[&ChallengeState],
) -> Result<SearchChunkStats> {
    let mut cache = LeafCache::new();
    let (mut n, mut dis, mut kl_sum, mut lc, mut br) = (0usize, 0usize, 0.0f64, 0usize, 0usize);
    for st in chunk {
        let dec = select_action_for_distill_cached(data, backend, st, &mut cache);
        n += 1;
        if dec.disagreed {
            dis += 1;
        }
        if dec.low_conf {
            lc += 1;
        }
        if dec.has_bust_risk {
            br += 1;
        }
        kl_sum += validate_and_compute_search_kl(&dec.pi, &dec.root_lp, st.round, st.phase)?;
    }
    Ok((n, dis, kl_sum, lc, br))
}

fn eval_search_signal(
    data: &GameData,
    backend: EvalBackend<'_>,
    starts: &[PerturbedStart],
    search_sample: usize,
) -> Result<(usize, f64, f64, f64, f64)> {
    let selected: Vec<&ChallengeState> = starts
        .iter()
        .filter(|s| s.has_choice && !s.state.is_terminal())
        .take(search_sample)
        .map(|s| &s.state)
        .collect();
    if selected.is_empty() {
        return Ok((0, 0.0, 0.0, 0.0, 0.0));
    }
    let chunk_size = selected
        .len()
        .div_ceil(if backend.is_gpu() {
            80
        } else {
            rayon::current_num_threads().max(1)
        })
        .max(1);
    let parts: Vec<Result<SearchChunkStats>> = if backend.is_gpu() {
        std::thread::scope(|s| {
            let handles: Vec<_> = selected
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let _wg = backend.register_worker();
                        eval_search_chunk(data, backend, chunk)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        selected
            .par_chunks(chunk_size)
            .map(|chunk| eval_search_chunk(data, backend, chunk))
            .collect()
    };
    let (mut n, mut dis, mut kl_sum, mut lc, mut br) = (0usize, 0usize, 0.0f64, 0usize, 0usize);
    for res in parts {
        let (pn, pd, pk, pl, pb) = res?;
        n += pn;
        dis += pd;
        kl_sum += pk;
        lc += pl;
        br += pb;
    }
    let nf = n.max(1) as f64;
    Ok((
        n,
        dis as f64 * 100.0 / nf,
        (kl_sum / nf).max(0.0),
        lc as f64 * 100.0 / nf,
        br as f64 * 100.0 / nf,
    ))
}

fn build_probe_plans(
    base_states: &[(ChallengeState, u64)],
    max_uniform_k: usize,
    seed: u64,
) -> (u64, Vec<WarmupPlan>, Vec<WarmupPlan>) {
    let probe_call_seed = seed ^ 0x61c8_8646_80b5_83eb;
    let raw_plans = vec![
        WarmupPlan {
            k_target: 0,
            temp: 1.0,
            eps_uniform: 0.0,
        };
        base_states.len()
    ];
    let max_k_range = max_uniform_k.checked_add(1).expect("validated above");
    let uniform_plans: Vec<WarmupPlan> = base_states
        .iter()
        .map(|(_, st_seed)| {
            let mut k_rng =
                Rng::new(mix_seed_key(probe_call_seed, *st_seed) ^ PERTURB_UNIFORM_K_MIX);
            WarmupPlan {
                k_target: k_rng.gen_range(max_k_range),
                temp: 1.0,
                eps_uniform: 1.0,
            }
        })
        .collect();
    (probe_call_seed, raw_plans, uniform_plans)
}

/// Empirically benchmarks `RawBank (K=0)` vs `UniformRandom (0..=max_uniform_k)` vs
/// `PolicyAnchored (multi-scale)` starting from the exact same `SnapshotBank` sample.
pub fn probe_start_distributions(
    data: &GameData,
    net: &PolicyValueNet,
    bank: &SnapshotBank,
    count: usize,
    search_sample: usize,
    max_uniform_k: usize,
    seed: u64,
) -> Result<()> {
    validate_probe_args(count, max_uniform_k)?;
    if bank.is_empty() {
        bail!("probe-starts requires a non-empty SnapshotBank");
    }
    let t0 = Instant::now();
    let mut rng = Rng::new(seed ^ 0x4444_8888);
    let base_states = bank.sample_bank_states(data, count, 0.35, &mut rng, seed ^ 0x4444_8888);

    let (probe_call_seed, raw_plans, uniform_plans) =
        build_probe_plans(&base_states, max_uniform_k, seed);

    let mut gpu_eval = match net.device() {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => Some((
            dev_idx,
            GpuEvalServer::capture(dev_idx, net, CaptureMode::ActorCritic),
        )),
        _ => None,
    };
    let cpu_net = gpu_eval.is_none().then(|| cpu_net_from_model(net));
    let backend_label = match gpu_eval.as_ref() {
        Some((dev_idx, _)) => format!("Gpu({dev_idx})"),
        None => "Cpu".to_string(),
    };

    let raw_starts = run_uniform_eps(data, &base_states, probe_call_seed, &raw_plans);
    let uni_starts = run_uniform_eps(data, &base_states, probe_call_seed, &uniform_plans);
    let pol_starts = if let Some((_, ref mut srv)) = gpu_eval {
        perturb_bank_states_gpu(data, srv, &base_states, probe_call_seed)
    } else {
        perturb_bank_states_batched(
            data,
            EvalBackend::Cpu(cpu_net.as_ref().unwrap()),
            &base_states,
            probe_call_seed,
        )
    };

    let arms = [
        ("RawBank (K=0)", raw_starts),
        ("UniformRandom (0..=max_k)", uni_starts),
        ("PolicyAnchored (hybrid)", pol_starts),
    ];

    println!(
        "Start-State Distribution Probe: count={} search_sample={} max_uniform_k={} seed={} backend={backend_label} model_device={:?}",
        base_states.len(),
        search_sample,
        max_uniform_k,
        seed,
        net.device()
    );

    let eval_seed = seed ^ 0x243f_6a88_85a3_08d3;
    for (name, starts) in &arms {
        let states: Vec<ChallengeState> = starts.iter().map(|s| s.state.clone()).collect();
        let cliff = if let Some((_, ref mut srv)) = gpu_eval {
            srv.serve_while(|client| {
                eval_cliff_snapshots_gpu(
                    data,
                    EvalBackend::Gpu(client),
                    &states,
                    AgentMode::Policy,
                    eval_seed,
                )
            })
        } else {
            eval_cliff_snapshots_gpu(
                data,
                EvalBackend::Cpu(cpu_net.as_ref().unwrap()),
                &states,
                AgentMode::Policy,
                eval_seed,
            )
        };

        let mut obs_flat = vec![0.0f32; starts.len() * OBS_DIM];
        for (i, s) in starts.iter().enumerate() {
            s.state
                .write_obs(data, &mut obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM]);
        }
        let mut out_v = vec![0.0f32; starts.len()];
        let mut out_pr = vec![0.0f32; starts.len()];
        let mut out_pc = vec![0.0f32; starts.len()];
        let mut out_pnd = vec![0.0f32; starts.len()];
        if let Some((_, ref mut srv)) = gpu_eval {
            for off in (0..starts.len()).step_by(MAX_GPU_BATCH) {
                let len = MAX_GPU_BATCH.min(starts.len() - off);
                srv.stage_obs_mut(len)
                    .copy_from_slice(&obs_flat[off * OBS_DIM..(off + len) * OBS_DIM]);
                let crit = srv.run_critic_staged(len);
                for j in 0..len {
                    out_v[off + j] = crit[j * 4];
                    out_pr[off + j] = crit[j * 4 + 1];
                    out_pc[off + j] = crit[j * 4 + 2];
                    out_pnd[off + j] = crit[j * 4 + 3];
                }
            }
        } else {
            EvalBackend::Cpu(cpu_net.as_ref().unwrap()).infer_batch_critic_seq(
                &obs_flat,
                starts.len(),
                &mut out_v,
                &mut out_pr,
                &mut out_pc,
                &mut out_pnd,
            );
        }

        let search_stats = if let Some((_, ref mut srv)) = gpu_eval {
            srv.serve_while(|client| {
                eval_search_signal(data, EvalBackend::Gpu(client), starts, search_sample)
            })?
        } else {
            eval_search_signal(
                data,
                EvalBackend::Cpu(cpu_net.as_ref().unwrap()),
                starts,
                search_sample,
            )?
        };
        report_probe_arm(name, data, starts, &cliff, &out_pc, &out_pnd, search_stats);
    }
    println!("\nProbe completed in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cpu_net_from_model;
    use crate::snapshot_bank::generate_explore_random;
    use pukey_sim::belief::BoardBelief;

    #[test]
    fn sample_tempered_action_respects_mask_and_handles_non_finite() {
        let mut rng = Rng::new(42);
        let mut mask = [false; NUM_ACTIONS];
        assert_eq!(sample_tempered_action(&[], &mask, 1.0, 0.0, &mut rng), None);

        mask[5] = true;
        let lp_nan = [f32::NAN; NUM_ACTIONS];
        assert_eq!(
            sample_tempered_action(&lp_nan, &mask, 2.0, 0.0, &mut rng),
            Some(5)
        );

        mask[12] = true;
        let mut lp = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp[5] = -1.0;
        lp[12] = f32::NAN;
        for _ in 0..32 {
            let act = sample_tempered_action(&lp, &mask, 2.0, 0.0, &mut rng).unwrap();
            assert_eq!(act, 5);
        }
        for _ in 0..64 {
            let act = sample_tempered_action(&lp_nan, &mask, 2.0, 0.0, &mut rng).unwrap();
            assert!(mask[act]);
        }
    }

    #[test]
    fn perturb_bank_states_produces_valid_deterministic_non_terminal_starts() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu = cpu_net_from_model(&net);
        let base: Vec<(ChallengeState, u64)> = generate_explore_random(&data, 12, 1234)
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, 10_000 + i as u64))
            .collect();

        let a = perturb_bank_states_batched(&data, EvalBackend::Cpu(&cpu), &base, 99);
        let b = perturb_bank_states_batched(&data, EvalBackend::Cpu(&cpu), &base, 99);
        assert_eq!(a.len(), base.len());
        assert_eq!(b.len(), base.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!(!x.state.is_terminal());
            assert!(x.state.validate(&data).is_ok());
            assert_eq!(x.k_target, y.k_target);
            assert_eq!(x.k_taken, y.k_taken);
            assert_eq!(x.rewind, y.rewind);
            assert_eq!(x.state.round, y.state.round);
            assert_eq!(x.state.phase, y.state.phase);
            assert_eq!(x.state.rng, y.state.rng);
        }
    }

    #[test]
    fn cpu_batched_warmup_matches_single_item_across_mixed_k() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu = cpu_net_from_model(&net);
        let ks = [1usize, 2, 3, 1, 4, 2, 5, 1];
        let base: Vec<(ChallengeState, u64)> = generate_explore_random(&data, ks.len(), 2468)
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, 50_000 + i as u64))
            .collect();
        let plans: Vec<WarmupPlan> = ks
            .iter()
            .map(|&k| WarmupPlan {
                k_target: k,
                temp: 0.2,
                eps_uniform: 0.0,
            })
            .collect();
        let call_seed = 77_123u64;
        let batched =
            perturb_with_plans_batched(&data, EvalBackend::Cpu(&cpu), &base, call_seed, &plans);
        assert_eq!(batched.len(), base.len());
        for (i, got) in batched.iter().enumerate() {
            let single = perturb_with_plans_batched(
                &data,
                EvalBackend::Cpu(&cpu),
                &base[i..i + 1],
                call_seed,
                &plans[i..i + 1],
            );
            assert_eq!(single.len(), 1);
            let exp = &single[0];
            assert_eq!(got.k_taken, exp.k_taken);
            assert_eq!(got.rewind, exp.rewind);
            assert_eq!(got.state.round, exp.state.round);
            assert_eq!(got.state.phase, exp.state.phase);
            assert_eq!(got.state.coins, exp.state.coins);
            assert_eq!(got.state.player_alcohol, exp.state.player_alcohol);
            assert_eq!(got.state.glass_drinks, exp.state.glass_drinks);
            assert_eq!(got.state.rng, exp.state.rng);
        }
    }

    #[test]
    fn warmup_distinguishes_r99_clear_rewind_from_death_rewind() {
        let data = GameData::load_default().unwrap();

        let mut fail_st = ChallengeState::new(&data, 777);
        fail_st.lp = 0;
        let fail_res = run_uniform_eps(
            &data,
            &[(fail_st, 777)],
            11,
            &[WarmupPlan {
                k_target: 400,
                temp: 1.0,
                eps_uniform: 1.0,
            }],
        );
        assert_eq!(fail_res.len(), 1);
        assert_eq!(fail_res[0].rewind, WarmupRewind::Failed);
        assert!(!fail_res[0].state.is_terminal());
        assert!(fail_res[0].state.validate(&data).is_ok());
        assert!(fail_res[0].has_choice);

        let mouth = 0u8;
        let mut clear_st = ChallengeState::new(&data, 888);
        let lvl = data.player_level(20);
        clear_st.player_level = 20;
        clear_st.max_lp = lvl.lp.clamp(0, 5);
        clear_st.lp = clear_st.max_lp - 1;
        clear_st.total_busts = 1;
        clear_st.base_player_alcohol_max = lvl.alcohol_max;
        clear_st.hand_limit = lvl.hand_limit;
        clear_st.recompute_player_alcohol_max(&data);
        clear_st.round = 99;
        clear_st.fam_alcohol_max = data.challenge_fam_alcohol_max(99);
        clear_st.phase = Phase::SelectGlass;
        clear_st.player_alcohol = 0;
        clear_st.fam_alcohol = clear_st.fam_alcohol_max - 1;
        clear_st.glass_drinks = [mouth, mouth, mouth];
        clear_st.glass_intact = [true, true, true];
        clear_st.glass_opened = [false, false, false];
        clear_st.glass_mult = [1, 1, 1];
        clear_st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        clear_st.first_player_pick = None;
        clear_st.double_fist_remaining = 0;
        clear_st.validate(&data).expect("valid Lv.20 R99 state");
        let clear_res = run_uniform_eps(
            &data,
            &[(clear_st, 888)],
            22,
            &[WarmupPlan {
                k_target: 10,
                temp: 1.0,
                eps_uniform: 1.0,
            }],
        );
        assert_eq!(clear_res.len(), 1);
        assert_eq!(clear_res[0].rewind, WarmupRewind::Cleared);
        assert!(!clear_res[0].state.is_terminal());
        assert!(clear_res[0].state.validate(&data).is_ok());
        assert!(clear_res[0].has_choice);
    }

    #[test]
    fn resample_hidden_glasses_preserves_opened_and_belief_validity() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mouth = 0u8;
        let water = data
            .drinks
            .iter()
            .position(|d| d.alcohol < 0)
            .expect("water drink") as u8;
        let mut st = ChallengeState::new(&data, 123);
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, water];
        st.glass_intact = [true, true, true];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([hell, mouth, water]);
        st.belief.observe_original_slot(0, hell);

        let mut seen = HashSet::new();
        for s in 0..32u64 {
            let mut copy = st.clone();
            let mut rng = Rng::new(1000 + s);
            resample_hidden_glasses(&mut copy, &mut rng);
            assert_eq!(copy.glass_drinks[0], hell);
            assert!(
                copy.belief
                    .validate_against_board(&copy.glass_drinks, &copy.glass_opened)
                    .is_ok()
            );
            seen.insert(copy.glass_drinks);
        }
        assert!(seen.len() > 1, "expected multiple consistent worlds");

        let mut ov_st = ChallengeState::new(&data, 124);
        ov_st.phase = Phase::SelectGlass;
        ov_st.glass_drinks = [hell, mouth, water];
        ov_st.glass_intact = [true, true, true];
        ov_st.glass_opened = [true, false, false];
        ov_st.belief = BoardBelief::from_dealt([water, mouth, water]);
        ov_st.belief.set_override(0, hell);
        for s in 0..32u64 {
            let mut copy = ov_st.clone();
            let mut rng = Rng::new(2000 + s);
            resample_hidden_glasses(&mut copy, &mut rng);
            assert_eq!(copy.glass_drinks[0], hell);
            assert!(
                copy.belief
                    .validate_against_board(&copy.glass_drinks, &copy.glass_opened)
                    .is_ok()
            );
        }
    }

    #[test]
    fn shared_seed_twins_preserve_warmup_plan_and_post_rng() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 555);
        let shared_seed = 90_000u64;
        let call_seed = 12_345u64;
        let pair = [(st.clone(), shared_seed), (st, shared_seed)];
        let plans: Vec<WarmupPlan> = pair
            .iter()
            .map(|(_, s)| plan_for_seed(call_seed, *s))
            .collect();
        assert_eq!(plans[0].k_target, plans[1].k_target);
        assert_eq!(plans[0].temp, plans[1].temp);
        assert_eq!(plans[0].eps_uniform, plans[1].eps_uniform);

        let zero_plans = [
            WarmupPlan {
                k_target: 0,
                temp: 1.0,
                eps_uniform: 0.0,
            },
            WarmupPlan {
                k_target: 0,
                temp: 1.0,
                eps_uniform: 0.0,
            },
        ];
        let out = run_uniform_eps(&data, &pair, call_seed, &zero_plans);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].state.rng, out[1].state.rng);
    }

    #[test]
    fn k_zero_preserves_raw_state_without_fast_forward() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 321);
        st.phase = Phase::SoulShop;
        st.shop_searches_left = 1;
        st.shop_is_lose = false;
        st.trip_death_pending = false;
        st.shop_offers = [None, None, None];
        st.validate(&data).expect("valid raw SoulShop state");
        let out = run_uniform_eps(
            &data,
            &[(st, 321)],
            44,
            &[WarmupPlan {
                k_target: 0,
                temp: 1.0,
                eps_uniform: 0.0,
            }],
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].state.phase, Phase::SoulShop);
        assert!(out[0].state.validate(&data).is_ok());
        assert!(!out[0].has_choice);
        assert_eq!(out[0].rewind, WarmupRewind::None);
    }

    #[test]
    fn seed_key_does_not_cancel_across_strided_iterations() {
        let data = GameData::load_default().unwrap();
        let b = 0x4444_8888u64;
        let c = 0x61c8_8646_80b5_83ebu64;
        let s0 = 500_000u64;
        let s1 = 600_000u64;
        for j in 0..32u64 {
            let k0 = mix_seed_key(s0 ^ c, (s0 ^ b).wrapping_add(j));
            let k1 = mix_seed_key(s1 ^ c, (s1 ^ b).wrapping_add(j));
            assert_ne!(k0, k1, "seed keys collided at j={j}");
        }
        let st = ChallengeState::new(&data, 42);
        let zero = [WarmupPlan {
            k_target: 0,
            temp: 1.0,
            eps_uniform: 0.0,
        }];
        let out0 = run_uniform_eps(&data, &[(st.clone(), s0 ^ b)], s0 ^ c, &zero);
        let out1 = run_uniform_eps(&data, &[(st, s1 ^ b)], s1 ^ c, &zero);
        assert_ne!(out0[0].state.rng, out1[0].state.rng);
    }

    #[test]
    fn probe_raw_and_uniform_zero_share_initial_world_and_twins_share_uniform_k() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mouth = 0u8;
        let water = data
            .drinks
            .iter()
            .position(|d| d.alcohol < 0)
            .expect("water drink") as u8;
        let mut st = ChallengeState::new(&data, 707);
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, water];
        st.glass_intact = [true, true, true];
        st.glass_opened = [false, false, false];
        st.belief = BoardBelief::from_dealt([hell, mouth, water]);
        st.validate(&data).expect("valid multi-world board");

        let base_zero = [(st.clone(), 111)];
        let (zero_call_seed, raw_plans, uni_zero_plans) = build_probe_plans(&base_zero, 0, 20_000);
        assert_eq!(uni_zero_plans[0].k_target, 0);
        assert!((uni_zero_plans[0].eps_uniform - 1.0).abs() < 1e-6);
        let raw = run_uniform_eps(&data, &base_zero, zero_call_seed, &raw_plans);
        let uni = run_uniform_eps(&data, &base_zero, zero_call_seed, &uni_zero_plans);
        assert_eq!(raw[0].state.glass_drinks, uni[0].state.glass_drinks);
        assert_eq!(raw[0].state.rng, uni[0].state.rng);

        let batch_a = [
            (st.clone(), 111),
            (st.clone(), 222),
            (st.clone(), 333),
            (st.clone(), 222),
        ];
        let batch_b = [(st.clone(), 222), (st, 444)];
        let (call_seed_a, _, uni_a) = build_probe_plans(&batch_a, 120, 20_000);
        let (call_seed_b, _, uni_b) = build_probe_plans(&batch_b, 120, 20_000);
        assert_eq!(call_seed_a, call_seed_b);
        assert_eq!(uni_a[1].k_target, uni_a[3].k_target);
        assert_eq!(uni_a[1].k_target, uni_b[0].k_target);
        for plan in &uni_a {
            assert!(plan.k_target <= 120);
            assert!((plan.eps_uniform - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn validate_and_compute_search_kl_rejects_nan_mass_and_non_finite_lp() {
        let mut lp = [-1.0f32; NUM_ACTIONS];
        let mut pi_nan = [0.0f32; NUM_ACTIONS];
        pi_nan[0] = f32::NAN;
        assert!(validate_and_compute_search_kl(&pi_nan, &lp, 1, Phase::BoardReroll).is_err());

        let mut pi_neg = [0.0f32; NUM_ACTIONS];
        pi_neg[0] = -0.1;
        pi_neg[1] = 1.1;
        assert!(validate_and_compute_search_kl(&pi_neg, &lp, 1, Phase::BoardReroll).is_err());

        let pi_zero = [0.0f32; NUM_ACTIONS];
        assert!(validate_and_compute_search_kl(&pi_zero, &lp, 1, Phase::BoardReroll).is_err());

        let mut pi_ok = [0.0f32; NUM_ACTIONS];
        pi_ok[0] = 0.5;
        pi_ok[1] = 0.5;
        lp[0] = f32::NEG_INFINITY;
        assert!(validate_and_compute_search_kl(&pi_ok, &lp, 1, Phase::BoardReroll).is_err());

        lp[0] = 0.5f32.ln();
        lp[1] = 0.5f32.ln();
        let kl = validate_and_compute_search_kl(&pi_ok, &lp, 1, Phase::BoardReroll).unwrap();
        assert!(kl.abs() < 1e-6);
    }

    #[test]
    fn validate_probe_args_rejects_zero_oversized_and_max_k_overflow() {
        assert!(validate_probe_args(0, 120).is_err());
        assert!(validate_probe_args(MAX_PROBE_COUNT + 1, 120).is_err());
        assert!(validate_probe_args(16, usize::MAX).is_err());
        assert!(validate_probe_args(16, 120).is_ok());
    }

    #[test]
    fn probe_start_distributions_runs_cleanly_on_tiny_bank() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let mut bank = SnapshotBank::new();
        for st in generate_explore_random(&data, 6, 321) {
            bank.push_explore(st);
        }
        probe_start_distributions(&data, &net, &bank, 4, 2, 16, 999).unwrap();
    }

    #[test]
    fn sample_policy_anchored_plan_matches_hybrid_bucket_schedule() {
        let mut rng = Rng::new(2026_1226);
        let n = 4_000usize;
        let mut counts = [0usize; 4];
        for _ in 0..n {
            let p = sample_policy_anchored_plan(&mut rng);
            if p.k_target == 0 && (p.eps_uniform - 0.0).abs() < 1e-6 {
                assert!((p.temp - 1.0).abs() < 1e-6);
                counts[0] += 1;
            } else if (1..=20).contains(&p.k_target) && (p.eps_uniform - 0.10).abs() < 1e-6 {
                assert!((1.5 - 1e-5..=4.5 + 1e-5).contains(&p.temp));
                counts[1] += 1;
            } else if (21..=80).contains(&p.k_target) && (p.eps_uniform - 0.05).abs() < 1e-6 {
                assert!((1.2 - 1e-5..=2.5 + 1e-5).contains(&p.temp));
                counts[2] += 1;
            } else if (1..=60).contains(&p.k_target) && (p.eps_uniform - 1.0).abs() < 1e-6 {
                assert!((p.temp - 1.0).abs() < 1e-6);
                counts[3] += 1;
            } else {
                panic!("unexpected warmup plan: {p:?}");
            }
        }
        let expected = [0.20f64, 0.40, 0.25, 0.15];
        for (i, (&c, &exp)) in counts.iter().zip(expected.iter()).enumerate() {
            let frac = (c as f64) / (n as f64);
            assert!(
                (frac - exp).abs() <= 0.03,
                "bucket {i} proportion {frac:.4} outside {exp:.2} +/- 0.03 (counts={counts:?})"
            );
        }
    }

    #[test]
    fn warmup_drops_stalled_inputs_and_turn_80_transitions() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu = cpu_net_from_model(&net);

        let mut st_80 = ChallengeState::new(&data, 1);
        st_80.turn_in_round = 80;

        let mut st_79 = ChallengeState::new(&data, 2);
        st_79.phase = Phase::DiscardExcess;
        st_79.turn_in_round = 79;
        st_79.hand_limit = 2;
        st_79.hand = pukey_sim::state::HandBuf::from_slice(
            &[pukey_sim::state::HandCard {
                kind: pukey_sim::action::CardKind::Active(pukey_sim::state::TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            }; 3],
        );

        let p_zero = WarmupPlan {
            k_target: 0,
            temp: 1.0,
            eps_uniform: 0.0,
        };
        let p_step = WarmupPlan {
            k_target: 2,
            temp: 1.0,
            eps_uniform: 0.0,
        };
        let inputs = vec![(st_80, 1u64), (st_79, 2u64)];
        let plans = vec![p_zero, p_step];

        assert!(run_uniform_eps(&data, &inputs, 77, &plans).is_empty());
        assert!(
            perturb_with_plans_batched(&data, EvalBackend::Cpu(&cpu), &inputs, 77, &plans)
                .is_empty()
        );
    }
}
