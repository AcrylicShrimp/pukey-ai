use anyhow::{Result, bail};
use pukey_engine::search::{LeafCache, select_action_for_distill_cached};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;
use std::collections::{HashSet, VecDeque};
use std::time::Instant;
use tch::Device;

use crate::gpu_eval::{CaptureMode, EvalBackend, GpuEvalServer, MAX_GPU_BATCH};
use crate::model::{PolicyValueNet, cpu_net_from_model, select_greedy_action};
use crate::snapshot_bank::SnapshotBank;

const PERTURB_REWIND_WINDOW: usize = 6;
const PERTURB_PLAN_RNG_MIX: u64 = 0x9e37_79b9_7f4a_7c15;
const PERTURB_POST_RNG_MIX: u64 = 0x517c_c1b7_2722_0a95;
const PERTURB_IDX_MIX: u64 = 0xbf58_476d_1ce4_e5b9;
const PERTURB_OUT_MIX: u64 = 0x94d0_49bb_1331_11eb;
const PERTURB_ACT_MIX: u64 = 0xd6e8_feb8_6659_fd93;

/// Non-terminal start state produced by multi-scale warmup perturbation from a `SnapshotBank` entry.
#[derive(Debug, Clone)]
pub struct PerturbedStart {
    pub state: ChallengeState,
    pub seed: u64,
    pub legal_count: usize,
    pub k_target: usize,
    pub k_taken: usize,
    pub rewound_on_death: bool,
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

/// Multi-scale policy-anchored perturbation schedule:
/// - 20% pristine bank state (`K = 0`)
/// - 50% short tactical drift (`K = 1..=20`, `T in [1.5, 4.5]`, `eps = 0.10`)
/// - 30% medium multi-round build drift (`K = 21..=80`, `T in [1.2, 2.5]`, `eps = 0.05`)
fn sample_policy_anchored_plan(rng: &mut Rng) -> WarmupPlan {
    let u = rng.next_f32();
    if u < 0.20 {
        WarmupPlan {
            k_target: 0,
            temp: 1.0,
            eps_uniform: 0.0,
        }
    } else if u < 0.70 {
        WarmupPlan {
            k_target: 1 + rng.gen_range(20),
            temp: log_uniform(rng, 1.5, 4.5),
            eps_uniform: 0.10,
        }
    } else {
        WarmupPlan {
            k_target: 21 + rng.gen_range(60),
            temp: log_uniform(rng, 1.2, 2.5),
            eps_uniform: 0.05,
        }
    }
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
    idx: usize,
    seed: u64,
    initial_state: ChallengeState,
    st: ChallengeState,
    safe_ring: VecDeque<ChallengeState>,
    act_rng: Rng,
    k_target: usize,
    k_taken: usize,
    temp: f32,
    eps_uniform: f32,
    rewound_on_death: bool,
    busted_during_warmup: bool,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
}

impl WarmupEp {
    fn new(idx: usize, base: &ChallengeState, seed: u64, plan: WarmupPlan) -> Self {
        let mix = (idx as u64).wrapping_add(1).wrapping_mul(PERTURB_IDX_MIX);
        let mut initial_state = base.clone();
        initial_state.rng = Rng::new(seed ^ PERTURB_PLAN_RNG_MIX ^ mix);
        let st = initial_state.clone();
        let act_rng = Rng::new(seed ^ PERTURB_ACT_MIX ^ mix);
        Self {
            idx,
            seed,
            initial_state,
            st,
            safe_ring: VecDeque::with_capacity(PERTURB_REWIND_WINDOW),
            act_rng,
            k_target: plan.k_target,
            k_taken: 0,
            temp: plan.temp,
            eps_uniform: plan.eps_uniform,
            rewound_on_death: false,
            busted_during_warmup: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }

    #[inline]
    fn needs_nn(&self) -> bool {
        self.k_taken < self.k_target && !self.st.is_terminal() && self.legal_count > 1
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.st.is_terminal() || self.legal_count == 0 || self.k_taken >= self.k_target
    }

    fn fast_forward_to_choice(&mut self, data: &GameData) {
        while !self.st.is_terminal() {
            self.st.legal_action_mask(data, &mut self.step_mask);
            let mut cnt = 0usize;
            let mut first = 0usize;
            for (i, &ok) in self.step_mask.iter().enumerate() {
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
        if self.st.is_terminal() {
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

    fn finalize(mut self, data: &GameData) -> PerturbedStart {
        if self.st.is_terminal() || self.legal_count == 0 {
            self.st = self
                .safe_ring
                .front()
                .cloned()
                .unwrap_or(self.initial_state);
            self.rewound_on_death = true;
            self.st.legal_action_mask(data, &mut self.step_mask);
            self.legal_count = self.step_mask.iter().filter(|&&ok| ok).count();
        }
        let out_mix = (self.idx as u64)
            .wrapping_add(1)
            .wrapping_mul(PERTURB_OUT_MIX);
        self.st.rng = Rng::new(self.seed ^ PERTURB_POST_RNG_MIX ^ out_mix);
        PerturbedStart {
            state: self.st,
            seed: self.seed,
            legal_count: self.legal_count,
            k_target: self.k_target,
            k_taken: self.k_taken,
            rewound_on_death: self.rewound_on_death,
            busted_during_warmup: self.busted_during_warmup,
        }
    }
}

fn plan_for_item(seed: u64, idx: usize) -> WarmupPlan {
    let mut prng = Rng::new(
        seed ^ PERTURB_PLAN_RNG_MIX ^ ((idx as u64).wrapping_add(1).wrapping_mul(PERTURB_IDX_MIX)),
    );
    sample_policy_anchored_plan(&mut prng)
}

fn build_planned_eps(
    base_states: &[(ChallengeState, u64)],
    plans: &[WarmupPlan],
) -> Vec<(usize, WarmupEp)> {
    let mut eps = Vec::with_capacity(base_states.len());
    for (idx, ((st, st_seed), &plan)) in base_states.iter().zip(plans.iter()).enumerate() {
        if st.is_terminal() {
            continue;
        }
        eps.push((idx, WarmupEp::new(idx, st, *st_seed, plan)));
    }
    eps
}

fn run_uniform_eps(
    data: &GameData,
    base_states: &[(ChallengeState, u64)],
    plans: &[WarmupPlan],
) -> Vec<PerturbedStart> {
    let mut out: Vec<(usize, PerturbedStart)> = build_planned_eps(base_states, plans)
        .into_par_iter()
        .map(|(idx, mut ep)| {
            ep.fast_forward_to_choice(data);
            while ep.needs_nn() {
                let Some(act) =
                    sample_tempered_action(&[], &ep.step_mask, ep.temp, 1.0, &mut ep.act_rng)
                else {
                    break;
                };
                ep.step_with_action(data, act);
                ep.fast_forward_to_choice(data);
            }
            (idx, ep.finalize(data))
        })
        .collect();
    out.sort_unstable_by_key(|(idx, _)| *idx);
    out.into_iter().map(|(_, s)| s).collect()
}

fn perturb_with_plans_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    base_states: &[(ChallengeState, u64)],
    plans: &[WarmupPlan],
) -> Vec<PerturbedStart> {
    let pending = build_planned_eps(base_states, plans);
    if pending.is_empty() {
        return Vec::new();
    }
    let total = pending.len();
    let slot_cap = total.min(MAX_GPU_BATCH);
    let mut active: Vec<(usize, WarmupEp)> = Vec::with_capacity(slot_cap);
    let mut finished: Vec<(usize, PerturbedStart)> = Vec::with_capacity(total);
    let mut next_ep = 0usize;

    let mut iter_pending = pending.into_iter();
    let refill = |act: &mut Vec<(usize, WarmupEp)>,
                  fin: &mut Vec<(usize, PerturbedStart)>,
                  src: &mut std::vec::IntoIter<(usize, WarmupEp)>,
                  cnt: &mut usize| {
        while act.len() < slot_cap {
            let Some((idx, mut ep)) = src.next() else {
                break;
            };
            *cnt += 1;
            ep.fast_forward_to_choice(data);
            if ep.is_done() {
                fin.push((idx, ep.finalize(data)));
            } else {
                act.push((idx, ep));
            }
        }
    };

    while active.len() < slot_cap {
        let Some(item) = iter_pending.next() else {
            break;
        };
        next_ep += 1;
        active.push(item);
    }
    active.par_iter_mut().with_min_len(128).for_each(|(_, ep)| {
        ep.fast_forward_to_choice(data);
    });
    let mut i = 0usize;
    while i < active.len() {
        if active[i].1.is_done() {
            let (idx, ep) = active.swap_remove(i);
            finished.push((idx, ep.finalize(data)));
        } else {
            i += 1;
        }
    }
    refill(&mut active, &mut finished, &mut iter_pending, &mut next_ep);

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
                finished.push((idx, ep.finalize(data)));
            } else {
                slot += 1;
            }
        }
        if any_done {
            refill(&mut active, &mut finished, &mut iter_pending, &mut next_ep);
        }
    }

    finished.sort_unstable_by_key(|(idx, _)| *idx);
    finished.into_iter().map(|(_, s)| s).collect()
}

fn perturb_with_plans_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    base_states: &[(ChallengeState, u64)],
    plans: &[WarmupPlan],
) -> Vec<PerturbedStart> {
    let all_eps = build_planned_eps(base_states, plans);
    if all_eps.is_empty() {
        return Vec::new();
    }
    let total = all_eps.len();
    let chunk_size = total
        .div_ceil(rayon::current_num_threads().max(1))
        .clamp(8, 32);

    let mut finished: Vec<(usize, PerturbedStart)> = all_eps
        .par_chunks(chunk_size)
        .flat_map(|chunk| {
            let mut active: Vec<(usize, WarmupEp)> = Vec::with_capacity(chunk.len());
            let mut local_fin: Vec<(usize, PerturbedStart)> = Vec::with_capacity(chunk.len());
            for (idx, ep_ref) in chunk {
                let mut ep = WarmupEp::new(
                    *idx,
                    &ep_ref.initial_state,
                    ep_ref.seed,
                    WarmupPlan {
                        k_target: ep_ref.k_target,
                        temp: ep_ref.temp,
                        eps_uniform: ep_ref.eps_uniform,
                    },
                );
                ep.fast_forward_to_choice(data);
                if ep.is_done() {
                    local_fin.push((*idx, ep.finalize(data)));
                } else {
                    active.push((*idx, ep));
                }
            }
            let mut batch_obs = Vec::with_capacity(chunk.len() * OBS_DIM);
            let mut batch_mask = Vec::with_capacity(chunk.len() * NUM_ACTIONS);
            let mut batch_lp = vec![0.0f32; chunk.len() * NUM_ACTIONS];

            while !active.is_empty() {
                let nn_n = active.len();
                batch_obs.clear();
                batch_mask.clear();
                for (_, ep) in &active {
                    batch_obs.extend_from_slice(&ep.step_obs);
                    batch_mask.extend_from_slice(&ep.step_mask);
                }
                backend.infer_batch_actor_seq(&batch_obs, &batch_mask, nn_n, &mut batch_lp);

                let mut slot = 0usize;
                for row in 0..nn_n {
                    let lp = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let act_opt = {
                        let ep = &mut active[slot].1;
                        sample_tempered_action(
                            lp,
                            &ep.step_mask,
                            ep.temp,
                            ep.eps_uniform,
                            &mut ep.act_rng,
                        )
                    };
                    if let Some(act) = act_opt {
                        let ep = &mut active[slot].1;
                        ep.step_with_action(data, act);
                        ep.fast_forward_to_choice(data);
                    } else {
                        active[slot].1.legal_count = 0;
                    }
                    if active[slot].1.is_done() {
                        let (idx, ep) = active.swap_remove(slot);
                        local_fin.push((idx, ep.finalize(data)));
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
    let plans: Vec<WarmupPlan> = (0..base_states.len())
        .map(|idx| plan_for_item(seed, idx))
        .collect();
    perturb_with_plans_gpu(data, server, base_states, &plans)
}

/// Applies the multi-scale policy-anchored perturbation schedule using CPU/batched `EvalBackend`.
pub fn perturb_bank_states_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    base_states: &[(ChallengeState, u64)],
    seed: u64,
) -> Vec<PerturbedStart> {
    let plans: Vec<WarmupPlan> = (0..base_states.len())
        .map(|idx| plan_for_item(seed, idx))
        .collect();
    perturb_with_plans_batched(data, backend, base_states, &plans)
}

struct RolloutOutcome {
    cleared: bool,
    no_further_bust: bool,
    round_survived: bool,
}

fn eval_greedy_outcomes_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    starts: &[PerturbedStart],
    eval_seed: u64,
) -> Vec<RolloutOutcome> {
    if starts.is_empty() {
        return Vec::new();
    }
    struct EvalEp {
        idx: usize,
        st: ChallengeState,
        start_busts: u16,
        round_decided: bool,
        round_survived: bool,
        cleared: bool,
        step_obs: [f32; OBS_DIM],
        step_mask: [bool; NUM_ACTIONS],
        legal_count: usize,
    }
    impl EvalEp {
        fn fast_forward(&mut self, data: &GameData) {
            while !self.st.is_terminal() {
                self.st.legal_action_mask(data, &mut self.step_mask);
                let mut cnt = 0usize;
                let mut first = 0usize;
                for (i, &ok) in self.step_mask.iter().enumerate() {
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
                self.legal_count = cnt;
                if cnt == 0 {
                    break;
                }
                if cnt > 1 {
                    self.st.write_obs(data, &mut self.step_obs);
                    return;
                }
                self.step_one(data, first);
            }
            if self.st.is_terminal() {
                self.legal_count = 0;
            }
        }
        fn step_one(&mut self, data: &GameData, act: usize) {
            let res = self.st.step(data, act);
            self.cleared = res.cleared;
            if !self.round_decided {
                if res.player_busted {
                    self.round_decided = true;
                    self.round_survived = false;
                } else if res.round_advanced || res.cleared {
                    self.round_decided = true;
                    self.round_survived = true;
                }
            }
        }
        fn is_done(&self) -> bool {
            self.st.is_terminal() || self.legal_count == 0
        }
    }

    let mut iter_src = starts
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let mut st = s.state.clone();
            st.rng =
                Rng::new(eval_seed ^ ((idx as u64).wrapping_add(1).wrapping_mul(PERTURB_IDX_MIX)));
            EvalEp {
                idx,
                start_busts: st.total_busts,
                st,
                round_decided: false,
                round_survived: false,
                cleared: false,
                step_obs: [0.0; OBS_DIM],
                step_mask: [false; NUM_ACTIONS],
                legal_count: 0,
            }
        })
        .collect::<Vec<_>>()
        .into_iter();
    let slot_cap = starts.len().min(MAX_GPU_BATCH);
    let mut active: Vec<EvalEp> = Vec::with_capacity(slot_cap);
    let mut finished: Vec<(usize, RolloutOutcome)> = Vec::with_capacity(starts.len());
    let finish_ep = |ep: EvalEp| -> (usize, RolloutOutcome) {
        (
            ep.idx,
            RolloutOutcome {
                cleared: ep.cleared,
                no_further_bust: ep.cleared && ep.st.total_busts == ep.start_busts,
                round_survived: ep.round_decided && ep.round_survived,
            },
        )
    };
    while active.len() < slot_cap {
        let Some(mut ep) = iter_src.next() else {
            break;
        };
        ep.fast_forward(data);
        if ep.is_done() {
            finished.push(finish_ep(ep));
        } else {
            active.push(ep);
        }
    }
    while !active.is_empty() {
        let n = active.len();
        {
            let (obs_dst, mask_dst) = server.stage_inputs_mut(n);
            for (row, ep) in active.iter().enumerate() {
                obs_dst[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.step_obs);
                mask_dst[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.step_mask);
            }
        }
        let lp_src = server.run_actor_staged(n);
        let mut i = 0usize;
        for row in 0..n {
            let lp = &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
            let act = select_greedy_action(&active[i].st, lp, &active[i].step_mask);
            active[i].step_one(data, act);
            active[i].fast_forward(data);
            if active[i].is_done() {
                let done = active.swap_remove(i);
                finished.push(finish_ep(done));
                if let Some(mut nxt) = iter_src.next() {
                    nxt.fast_forward(data);
                    if nxt.is_done() {
                        finished.push(finish_ep(nxt));
                    } else {
                        active.push(nxt);
                    }
                }
            } else {
                i += 1;
            }
        }
    }
    finished.sort_unstable_by_key(|(idx, _)| *idx);
    finished.into_iter().map(|(_, o)| o).collect()
}

fn eval_greedy_outcomes_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    starts: &[PerturbedStart],
    eval_seed: u64,
) -> Vec<RolloutOutcome> {
    if starts.is_empty() {
        return Vec::new();
    }
    let chunk_size = starts
        .len()
        .div_ceil(rayon::current_num_threads().max(1))
        .clamp(4, 32);
    let mut indexed: Vec<(usize, RolloutOutcome)> = starts
        .par_chunks(chunk_size)
        .enumerate()
        .flat_map(|(c_idx, chunk)| {
            let mut batch_obs = Vec::with_capacity(chunk.len() * OBS_DIM);
            let mut batch_mask = Vec::with_capacity(chunk.len() * NUM_ACTIONS);
            let mut batch_lp = vec![0.0f32; chunk.len() * NUM_ACTIONS];

            struct Ep {
                idx: usize,
                st: ChallengeState,
                start_busts: u16,
                round_decided: bool,
                round_survived: bool,
                cleared: bool,
                obs: [f32; OBS_DIM],
                mask: [bool; NUM_ACTIONS],
                legal_cnt: usize,
            }
            let ff = |ep: &mut Ep| {
                while !ep.st.is_terminal() {
                    ep.st.legal_action_mask(data, &mut ep.mask);
                    let mut cnt = 0usize;
                    let mut first = 0usize;
                    for (i, &ok) in ep.mask.iter().enumerate() {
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
                    ep.legal_cnt = cnt;
                    if cnt == 0 {
                        break;
                    }
                    if cnt > 1 {
                        ep.st.write_obs(data, &mut ep.obs);
                        return;
                    }
                    let res = ep.st.step(data, first);
                    ep.cleared = res.cleared;
                    if !ep.round_decided {
                        if res.player_busted {
                            ep.round_decided = true;
                            ep.round_survived = false;
                        } else if res.round_advanced || res.cleared {
                            ep.round_decided = true;
                            ep.round_survived = true;
                        }
                    }
                }
                if ep.st.is_terminal() {
                    ep.legal_cnt = 0;
                }
            };

            let mut active = Vec::with_capacity(chunk.len());
            let mut fin = Vec::with_capacity(chunk.len());
            for (local_i, s) in chunk.iter().enumerate() {
                let idx = c_idx * chunk_size + local_i;
                let mut st = s.state.clone();
                st.rng = Rng::new(
                    eval_seed ^ ((idx as u64).wrapping_add(1).wrapping_mul(PERTURB_IDX_MIX)),
                );
                let mut ep = Ep {
                    idx,
                    start_busts: st.total_busts,
                    st,
                    round_decided: false,
                    round_survived: false,
                    cleared: false,
                    obs: [0.0; OBS_DIM],
                    mask: [false; NUM_ACTIONS],
                    legal_cnt: 0,
                };
                ff(&mut ep);
                if ep.st.is_terminal() || ep.legal_cnt == 0 {
                    fin.push((
                        ep.idx,
                        RolloutOutcome {
                            cleared: ep.cleared,
                            no_further_bust: ep.cleared && ep.st.total_busts == ep.start_busts,
                            round_survived: ep.round_decided && ep.round_survived,
                        },
                    ));
                } else {
                    active.push(ep);
                }
            }

            while !active.is_empty() {
                let nn_n = active.len();
                batch_obs.clear();
                batch_mask.clear();
                for ep in &active {
                    batch_obs.extend_from_slice(&ep.obs);
                    batch_mask.extend_from_slice(&ep.mask);
                }
                backend.infer_batch_actor_seq(&batch_obs, &batch_mask, nn_n, &mut batch_lp);
                let mut slot = 0usize;
                for row in 0..nn_n {
                    let lp = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let act = select_greedy_action(&active[slot].st, lp, &active[slot].mask);
                    let res = active[slot].st.step(data, act);
                    active[slot].cleared = res.cleared;
                    if !active[slot].round_decided {
                        if res.player_busted {
                            active[slot].round_decided = true;
                            active[slot].round_survived = false;
                        } else if res.round_advanced || res.cleared {
                            active[slot].round_decided = true;
                            active[slot].round_survived = true;
                        }
                    }
                    ff(&mut active[slot]);
                    if active[slot].st.is_terminal() || active[slot].legal_cnt == 0 {
                        let done = active.swap_remove(slot);
                        fin.push((
                            done.idx,
                            RolloutOutcome {
                                cleared: done.cleared,
                                no_further_bust: done.cleared
                                    && done.st.total_busts == done.start_busts,
                                round_survived: done.round_decided && done.round_survived,
                            },
                        ));
                    } else {
                        slot += 1;
                    }
                }
            }
            fin
        })
        .collect();
    indexed.sort_unstable_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, o)| o).collect()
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
    outcomes: &[RolloutOutcome],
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
    let multi_cnt = starts.iter().filter(|s| s.legal_count > 1).count();
    let rewound_cnt = starts.iter().filter(|s| s.rewound_on_death).count();
    let busted_cnt = starts.iter().filter(|s| s.busted_during_warmup).count();
    let k_tgt_mean = starts.iter().map(|s| s.k_target).sum::<usize>() as f64 / nf;
    let mut ks: Vec<usize> = starts.iter().map(|s| s.k_taken).collect();
    ks.sort_unstable();
    let k_mean = ks.iter().sum::<usize>() as f64 / nf;
    let k_p50 = percentile_usize(&ks, 50, 100);
    let k_p90 = percentile_usize(&ks, 90, 100);

    let mut phase_cnt = [0usize; 6];
    let mut round_cnt = [0usize; 4];
    let mut lp_cnt = [0usize; 4];
    let mut alc_ratio_sum = 0.0f64;
    let mut hand_sum = 0.0f64;
    let mut coins_sum = 0.0f64;
    let mut builds: HashSet<(u64, usize)> = HashSet::with_capacity(n);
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
        builds.insert((s.state.owned_unique_souls, s.state.round / 10));
    }
    let phase_h_bits: f64 = phase_cnt
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / nf;
            -p * p.log2()
        })
        .sum();

    let emp_clr = outcomes.iter().filter(|o| o.cleared).count() as f64 * 100.0 / nf;
    let emp_nfb = outcomes.iter().filter(|o| o.no_further_bust).count() as f64 * 100.0 / nf;
    let emp_rsurv = outcomes.iter().filter(|o| o.round_survived).count() as f64 * 100.0 / nf;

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
        "  Warmup   : valid={:.1}% non_term={:.1}% multi_choice={:.1}% | k_tgt={k_tgt_mean:.1} k_taken(mean={k_mean:.1}, p50={k_p50}, p90={k_p90}) | raw_surv={:.1}% rewound={:.1}% busted_warmup={:.1}%",
        valid_cnt as f64 * 100.0 / nf,
        non_term_cnt as f64 * 100.0 / nf,
        multi_cnt as f64 * 100.0 / nf,
        (n - rewound_cnt) as f64 * 100.0 / nf,
        rewound_cnt as f64 * 100.0 / nf,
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
        "  State    : R[1-9={:.1}% 10-25={:.1}% 26-55={:.1}% 56-99={:.1}%] | LP[0={:.1}% 1={:.1}% 2={:.1}% 3={:.1}%] | alc={:.2} hand={:.2} coins={:.1} builds={}/{n} ({:.1}%)",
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
        builds.len(),
        builds.len() as f64 * 100.0 / nf,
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

fn eval_search_signal(
    data: &GameData,
    backend: EvalBackend<'_>,
    starts: &[PerturbedStart],
    search_sample: usize,
) -> (usize, f64, f64, f64, f64) {
    let selected: Vec<&ChallengeState> = starts
        .iter()
        .filter(|s| s.legal_count > 1 && !s.state.is_terminal())
        .take(search_sample)
        .map(|s| &s.state)
        .collect();
    if selected.is_empty() {
        return (0, 0.0, 0.0, 0.0, 0.0);
    }
    let chunk_size = selected
        .len()
        .div_ceil(if backend.is_gpu() {
            80
        } else {
            rayon::current_num_threads().max(1)
        })
        .max(1);
    let parts: Vec<(usize, usize, f64, usize, usize)> = if backend.is_gpu() {
        std::thread::scope(|s| {
            let handles: Vec<_> = selected
                .chunks(chunk_size)
                .map(|chunk| {
                    s.spawn(move || {
                        let _wg = backend.register_worker();
                        let mut cache = LeafCache::new();
                        let (mut n, mut dis, mut kl_sum, mut lc, mut br) = (0, 0, 0.0f64, 0, 0);
                        for st in chunk {
                            let dec =
                                select_action_for_distill_cached(data, backend, st, &mut cache);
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
                            for (a, &p) in dec.pi.iter().enumerate() {
                                if p > 1e-12 && dec.root_lp[a].is_finite() {
                                    kl_sum += (p as f64) * ((p.ln() - dec.root_lp[a]) as f64);
                                }
                            }
                        }
                        (n, dis, kl_sum, lc, br)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        selected
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut cache = LeafCache::new();
                let (mut n, mut dis, mut kl_sum, mut lc, mut br) = (0, 0, 0.0f64, 0, 0);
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
                    for (a, &p) in dec.pi.iter().enumerate() {
                        if p > 1e-12 && dec.root_lp[a].is_finite() {
                            kl_sum += (p as f64) * ((p.ln() - dec.root_lp[a]) as f64);
                        }
                    }
                }
                (n, dis, kl_sum, lc, br)
            })
            .collect()
    };
    let (mut n, mut dis, mut kl_sum, mut lc, mut br) = (0usize, 0usize, 0.0f64, 0usize, 0usize);
    for (pn, pd, pk, pl, pb) in parts {
        n += pn;
        dis += pd;
        kl_sum += pk;
        lc += pl;
        br += pb;
    }
    let nf = n.max(1) as f64;
    (
        n,
        dis as f64 * 100.0 / nf,
        (kl_sum / nf).max(0.0),
        lc as f64 * 100.0 / nf,
        br as f64 * 100.0 / nf,
    )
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
    if count == 0 {
        bail!("probe-starts requires --count > 0");
    }
    if bank.is_empty() {
        bail!("probe-starts requires a non-empty SnapshotBank");
    }
    let t0 = Instant::now();
    let mut rng = Rng::new(seed ^ 0x4444_8888);
    let base_states = bank.sample_bank_states(data, count, 0.35, &mut rng, seed ^ 0x4444_8888);

    let raw_plans = vec![
        WarmupPlan {
            k_target: 0,
            temp: 1.0,
            eps_uniform: 0.0,
        };
        base_states.len()
    ];
    let mut u_rng = Rng::new(seed ^ 0x7777_3333);
    let uniform_plans: Vec<WarmupPlan> = (0..base_states.len())
        .map(|_| WarmupPlan {
            k_target: u_rng.gen_range(max_uniform_k.saturating_add(1)),
            temp: 1.0,
            eps_uniform: 1.0,
        })
        .collect();

    let mut gpu_eval = match net.device() {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => Some(GpuEvalServer::capture(
            dev_idx,
            net,
            CaptureMode::ActorCritic,
        )),
        _ => None,
    };
    let cpu_net = gpu_eval.is_none().then(|| cpu_net_from_model(net));

    let raw_starts = run_uniform_eps(data, &base_states, &raw_plans);
    let uni_starts = run_uniform_eps(data, &base_states, &uniform_plans);
    let pol_starts = if let Some(ref mut srv) = gpu_eval {
        perturb_bank_states_gpu(data, srv, &base_states, seed ^ 0x61c8_8646_80b5_83eb)
    } else {
        perturb_bank_states_batched(
            data,
            EvalBackend::Cpu(cpu_net.as_ref().unwrap()),
            &base_states,
            seed ^ 0x61c8_8646_80b5_83eb,
        )
    };

    let arms = [
        ("RawBank (K=0)", raw_starts),
        ("UniformRandom (0..=max_k)", uni_starts),
        ("PolicyAnchored (multi-scale)", pol_starts),
    ];

    println!(
        "Start-State Distribution Probe: count={} search_sample={} max_uniform_k={} seed={} device={:?}",
        base_states.len(),
        search_sample,
        max_uniform_k,
        seed,
        net.device()
    );

    for (arm_idx, (name, starts)) in arms.iter().enumerate() {
        let eval_seed = seed ^ 0x243f_6a88_85a3_08d3 ^ ((arm_idx as u64).wrapping_mul(0x1000_0001));
        let outcomes = if let Some(ref mut srv) = gpu_eval {
            eval_greedy_outcomes_gpu(data, srv, starts, eval_seed)
        } else {
            eval_greedy_outcomes_batched(
                data,
                EvalBackend::Cpu(cpu_net.as_ref().unwrap()),
                starts,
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
        if let Some(ref mut srv) = gpu_eval {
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

        let search_stats = if let Some(ref mut srv) = gpu_eval {
            srv.serve_while(|client| {
                eval_search_signal(data, EvalBackend::Gpu(client), starts, search_sample)
            })
        } else {
            eval_search_signal(
                data,
                EvalBackend::Cpu(cpu_net.as_ref().unwrap()),
                starts,
                search_sample,
            )
        };
        report_probe_arm(
            name,
            data,
            starts,
            &outcomes,
            &out_pc,
            &out_pnd,
            search_stats,
        );
    }
    println!("\nProbe completed in {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelArch;
    use crate::snapshot_bank::generate_explore_random;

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
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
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
            assert_eq!(x.rewound_on_death, y.rewound_on_death);
            assert_eq!(x.state.round, y.state.round);
            assert_eq!(x.state.phase, y.state.phase);
            assert_eq!(x.state.rng, y.state.rng);
        }
    }

    #[test]
    fn rewind_before_terminal_recovers_live_crisis_state() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 777);
        st.lp = 0;
        let plans = [WarmupPlan {
            k_target: 400,
            temp: 1.0,
            eps_uniform: 1.0,
        }];
        let res = run_uniform_eps(&data, &[(st, 777)], &plans);
        assert_eq!(res.len(), 1);
        let s = &res[0];
        assert!(
            s.rewound_on_death,
            "expected lethal random warmup to rewind"
        );
        assert!(!s.state.is_terminal());
        assert!(s.state.validate(&data).is_ok());
        assert!(s.legal_count > 1);
    }

    #[test]
    fn probe_start_distributions_runs_cleanly_on_tiny_bank() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let mut bank = SnapshotBank::new();
        for st in generate_explore_random(&data, 6, 321) {
            bank.push_explore(st);
        }
        probe_start_distributions(&data, &net, &bank, 4, 2, 16, 999).unwrap();
    }
}
