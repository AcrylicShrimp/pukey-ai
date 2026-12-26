use anyhow::{Result, bail};
use pukey_cuda::{AutocastBf16Guard, CudaGraph, GraphPool};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::eval::{
    AgentMode, CliffEvalSummary, EvalSummary, eval_cliff_snapshots_gpu, eval_greedy_policy,
    eval_greedy_policy_gpu, format_cliff_summary, is_better_eval, write_metrics_json,
};
use crate::gpu_eval::{CaptureMode, EvalBackend, GpuEvalServer, MAX_GPU_BATCH};
use crate::model::{
    ModelArch, NUM_VALUE_BINS, PolicyValueNet, bce_with_logits_mean, cond_nd_bce_mean,
    cpu_net_from_model, select_greedy_action,
};
use crate::optim::FlatAdamW;
use crate::perturb::{perturb_bank_states_batched, perturb_bank_states_gpu};
use crate::snapshot_bank::{SnapshotBank, generate_explore_random};

const MAX_STUDENT_DATASET: usize = 480_000;
const PER_ROUND_STUDENT_BUDGET: usize = 80_000;
const EARLY_ROUND_MAX: usize = 26;
const STUDENT_DISTILL_VAL_SEED: u64 = 9_300_000;
const ROUND_SEED_STRIDE: u64 = 100_000;
const LABEL_CHUNK: usize = 4096;
const MAX_ROUND_REPEAT: usize = 12;

#[derive(Debug, Clone)]
pub struct StudentDistillConfig {
    pub teacher_path: PathBuf,
    pub student_arch: ModelArch,
    pub resume_student: Option<PathBuf>,
    pub rounds: usize,
    pub episodes: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub device: Device,
    pub lr: f64,
    pub eval_episodes: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub snapshot_bank_path: Option<PathBuf>,
    pub cliff_states: Vec<ChallengeState>,
    pub export_pukey: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct StudentDistillReport {
    pub teacher_eval: EvalSummary,
    pub best_student_eval: EvalSummary,
    pub initial_actor_kl: f64,
    pub final_actor_kl: f64,
    pub initial_critic_loss: f64,
    pub final_critic_loss: f64,
    pub final_top1_agree: f64,
    pub dataset_size: usize,
}

#[derive(Default)]
struct CollectedStates {
    obs: Vec<f32>,
    mask: Vec<bool>,
    is_decision: Vec<bool>,
    round: Vec<u8>,
    is_shop: Vec<bool>,
}

impl CollectedStates {
    fn len(&self) -> usize {
        self.is_decision.len()
    }

    fn push(&mut self, obs: &[f32], mask: &[bool], is_decision: bool, round: u8, is_shop: bool) {
        self.obs.extend_from_slice(obs);
        self.mask.extend_from_slice(mask);
        self.is_decision.push(is_decision);
        self.round.push(round);
        self.is_shop.push(is_shop);
    }

    fn extend(&mut self, other: &CollectedStates) {
        self.obs.extend_from_slice(&other.obs);
        self.mask.extend_from_slice(&other.mask);
        self.is_decision.extend_from_slice(&other.is_decision);
        self.round.extend_from_slice(&other.round);
        self.is_shop.extend_from_slice(&other.is_shop);
    }
}

#[derive(Default)]
struct StudentDataset {
    obs: Vec<f32>,
    mask: Vec<bool>,
    is_decision: Vec<bool>,
    round: Vec<u8>,
    is_shop: Vec<bool>,
    t_pi: Vec<f32>,
    t_vprobs: Vec<f32>,
    t_pr: Vec<f32>,
    t_pc: Vec<f32>,
    t_pnd: Vec<f32>,
}

impl StudentDataset {
    fn len(&self) -> usize {
        self.is_decision.len()
    }

    #[allow(clippy::too_many_arguments)]
    fn extend_chunk(
        &mut self,
        obs: &[f32],
        mask: &[bool],
        is_decision: &[bool],
        round: &[u8],
        is_shop: &[bool],
        t_pi: &[f32],
        t_vprobs: &[f32],
        t_pr: &[f32],
        t_pc: &[f32],
        t_pnd: &[f32],
    ) {
        self.obs.extend_from_slice(obs);
        self.mask.extend_from_slice(mask);
        self.is_decision.extend_from_slice(is_decision);
        self.round.extend_from_slice(round);
        self.is_shop.extend_from_slice(is_shop);
        self.t_pi.extend_from_slice(t_pi);
        self.t_vprobs.extend_from_slice(t_vprobs);
        self.t_pr.extend_from_slice(t_pr);
        self.t_pc.extend_from_slice(t_pc);
        self.t_pnd.extend_from_slice(t_pnd);
    }

    fn trim_oldest_to(&mut self, cap: usize) {
        let cur = self.len();
        if cur > cap {
            let drop = cur - cap;
            self.obs.drain(..drop * OBS_DIM);
            self.mask.drain(..drop * NUM_ACTIONS);
            self.is_decision.drain(..drop);
            self.round.drain(..drop);
            self.is_shop.drain(..drop);
            self.t_pi.drain(..drop * NUM_ACTIONS);
            self.t_vprobs.drain(..drop * (NUM_VALUE_BINS as usize));
            self.t_pr.drain(..drop);
            self.t_pc.drain(..drop);
            self.t_pnd.drain(..drop);
        }
    }
}

#[derive(Clone, Copy)]
struct ExplorePlan {
    target_round: usize,
    perturbed: bool,
    rng_seed: u64,
}

struct EpState {
    st: ChallengeState,
    collected: CollectedStates,
    explore: Option<ExplorePlan>,
    step_count: usize,
    round_step_count: usize,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
}

impl EpState {
    fn new(data: &GameData, seed: u64, explore: Option<ExplorePlan>) -> Self {
        Self {
            st: ChallengeState::new(data, seed),
            collected: CollectedStates::default(),
            explore,
            step_count: 0,
            round_step_count: 0,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }

    fn new_bank(st: ChallengeState) -> Self {
        Self {
            st,
            collected: CollectedStates::default(),
            explore: None,
            step_count: 0,
            round_step_count: 0,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
        }
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.st.is_terminal()
            || self.legal_count == 0
            || self.st.turn_in_round >= crate::eval::MAX_ROLLOUT_TURNS_PER_ROUND
    }
}

fn make_explore_plan(idx: usize, n_clean: usize, base_seed: u64) -> Option<ExplorePlan> {
    if idx < n_clean {
        return None;
    }
    let mut r = Rng::new(
        base_seed
            ^ ((idx as u64)
                .wrapping_add(1)
                .wrapping_mul(0xd6e8_feb8_6659_fd93)),
    );
    Some(ExplorePlan {
        target_round: 1 + r.gen_range(99),
        perturbed: false,
        rng_seed: r.next_u64(),
    })
}

#[inline]
fn should_capture(ep: &EpState, stride: usize) -> bool {
    ep.st.phase == Phase::SoulShop
        || ep.st.lp == 0
        || ep.round_step_count < 8
        || ep.step_count.is_multiple_of(stride)
}

#[inline]
fn choose_action(ep: &mut EpState, lp: &[f32]) -> usize {
    let greedy = select_greedy_action(&ep.st, lp, &ep.step_mask);
    if let Some(plan) = ep.explore.as_mut()
        && !plan.perturbed
        && ep.legal_count > 1
        && ep.st.round >= plan.target_round
    {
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
            return chosen;
        }
    }
    greedy
}

#[inline]
fn step_ep_state(data: &GameData, ep: &mut EpState, act: usize) {
    let res = ep.st.step(data, act);
    ep.step_count += 1;
    if res.player_busted || res.round_advanced {
        ep.round_step_count = 0;
    } else {
        ep.round_step_count += 1;
    }
}

/// Fast-forwards forced (`legal_count == 1`) steps while still recording captured states,
/// stopping at terminal, `legal_count == 0` (never recorded), or `legal_count > 1`.
#[inline]
fn fast_forward_ep(data: &GameData, ep: &mut EpState, stride: usize) {
    while !ep.st.is_terminal() && ep.st.turn_in_round < crate::eval::MAX_ROLLOUT_TURNS_PER_ROUND {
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
        if cnt == 0 {
            break;
        }
        if cnt > 1 {
            ep.st.write_obs(data, &mut ep.step_obs);
            return;
        }
        if should_capture(ep, stride) {
            ep.st.write_obs(data, &mut ep.step_obs);
            ep.collected.push(
                &ep.step_obs,
                &ep.step_mask,
                false,
                ep.st.round.clamp(1, 99) as u8,
                ep.st.phase == Phase::SoulShop,
            );
        }
        step_ep_state(data, ep, first);
    }
}

enum RolloutSpec<'a> {
    Fresh { episodes: usize, base_seed: u64 },
    Bank(&'a [ChallengeState]),
}

impl RolloutSpec<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Fresh { episodes, .. } => *episodes,
            Self::Bank(states) => states.len(),
        }
    }

    fn make_ep(&self, data: &GameData, idx: usize) -> EpState {
        match self {
            Self::Fresh {
                episodes,
                base_seed,
            } => {
                let n_explore = if *episodes >= 5 { *episodes / 5 } else { 0 };
                let n_clean = *episodes - n_explore;
                let plan = make_explore_plan(idx, n_clean, *base_seed);
                EpState::new(data, *base_seed + idx as u64, plan)
            }
            Self::Bank(states) => EpState::new_bank(states[idx].clone()),
        }
    }
}

fn finalize_episodes(mut indexed_eps: Vec<(usize, EpState)>) -> CollectedStates {
    indexed_eps.sort_unstable_by_key(|(idx, _)| *idx);
    let mut out = CollectedStates::default();
    for (_, ep) in indexed_eps {
        out.extend(&ep.collected);
    }
    out
}

fn collect_episodes_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    spec: RolloutSpec<'_>,
    stride: usize,
) -> CollectedStates {
    let episodes = spec.len();
    if episodes == 0 {
        return CollectedStates::default();
    }
    let slot_cap = episodes.min(MAX_GPU_BATCH);
    let mut active: Vec<(usize, EpState)> = Vec::with_capacity(slot_cap);
    let mut finished: Vec<(usize, EpState)> = Vec::with_capacity(episodes);
    let mut next_ep = 0usize;

    let refill_and_prep =
        |act: &mut Vec<(usize, EpState)>, fin: &mut Vec<(usize, EpState)>, next: &mut usize| {
            while act.len() < slot_cap && *next < episodes {
                let idx = *next;
                *next += 1;
                let mut ep = spec.make_ep(data, idx);
                fast_forward_ep(data, &mut ep, stride);
                if ep.is_done() {
                    fin.push((idx, ep));
                } else {
                    act.push((idx, ep));
                }
            }
        };
    let sweep_done = |act: &mut Vec<(usize, EpState)>, fin: &mut Vec<(usize, EpState)>| -> bool {
        let mut any = false;
        let mut i = 0usize;
        while i < act.len() {
            if act[i].1.is_done() {
                any = true;
                fin.push(act.swap_remove(i));
            } else {
                i += 1;
            }
        }
        any
    };

    while active.len() < slot_cap && next_ep < episodes {
        let idx = next_ep;
        next_ep += 1;
        active.push((idx, spec.make_ep(data, idx)));
    }
    active.par_iter_mut().with_min_len(128).for_each(|(_, ep)| {
        fast_forward_ep(data, ep, stride);
    });
    if sweep_done(&mut active, &mut finished) {
        refill_and_prep(&mut active, &mut finished, &mut next_ep);
    }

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
        let step_one = |ep: &mut EpState, lp: &[f32]| {
            let act = choose_action(ep, lp);
            if should_capture(ep, stride) {
                ep.collected.push(
                    &ep.step_obs,
                    &ep.step_mask,
                    true,
                    ep.st.round.clamp(1, 99) as u8,
                    ep.st.phase == Phase::SoulShop,
                );
            }
            step_ep_state(data, ep, act);
            fast_forward_ep(data, ep, stride);
        };
        if n >= 64 {
            active
                .par_iter_mut()
                .zip(lp_src.par_chunks(NUM_ACTIONS))
                .with_min_len(64)
                .for_each(|((_, ep), lp)| step_one(ep, lp));
        } else {
            for (row, (_, ep)) in active.iter_mut().enumerate() {
                step_one(ep, &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]);
            }
        }
        if sweep_done(&mut active, &mut finished) {
            refill_and_prep(&mut active, &mut finished, &mut next_ep);
        }
    }

    finalize_episodes(finished)
}

fn collect_episodes_batched(
    data: &GameData,
    backend: EvalBackend<'_>,
    spec: RolloutSpec<'_>,
    stride: usize,
) -> CollectedStates {
    let episodes = spec.len();
    if episodes == 0 {
        return CollectedStates::default();
    }
    let n_workers = rayon::current_num_threads()
        .min(episodes.div_ceil(8))
        .max(1);
    let slot_cap = episodes.div_ceil(n_workers).clamp(8, 32);
    let next_ep = AtomicUsize::new(0);

    let run_worker = || -> Vec<(usize, EpState)> {
        let mut active: Vec<(usize, EpState)> = Vec::with_capacity(slot_cap);
        let mut finished: Vec<(usize, EpState)> = Vec::new();
        let mut batch_obs: Vec<f32> = Vec::with_capacity(slot_cap * OBS_DIM);
        let mut batch_mask: Vec<bool> = Vec::with_capacity(slot_cap * NUM_ACTIONS);
        let mut batch_lp: Vec<f32> = vec![0.0; slot_cap * NUM_ACTIONS];

        let refill = |act: &mut Vec<(usize, EpState)>| {
            while act.len() < slot_cap {
                let idx = next_ep.fetch_add(1, Ordering::Relaxed);
                if idx >= episodes {
                    break;
                }
                act.push((idx, spec.make_ep(data, idx)));
            }
        };

        refill(&mut active);
        while !active.is_empty() {
            loop {
                let mut any_done = false;
                for (_, ep) in &mut active {
                    fast_forward_ep(data, ep, stride);
                    if ep.is_done() {
                        any_done = true;
                    }
                }
                if any_done {
                    let mut i = 0usize;
                    while i < active.len() {
                        if active[i].1.is_done() {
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
                let act = choose_action(ep, lp_row);
                if should_capture(ep, stride) {
                    ep.collected.push(
                        &ep.step_obs,
                        &ep.step_mask,
                        true,
                        ep.st.round.clamp(1, 99) as u8,
                        ep.st.phase == Phase::SoulShop,
                    );
                }
                step_ep_state(data, ep, act);
            }
            let mut slot = 0usize;
            while slot < active.len() {
                if active[slot].1.is_done() {
                    finished.push(active.swap_remove(slot));
                } else {
                    slot += 1;
                }
            }
            refill(&mut active);
        }
        finished
    };

    let indexed_eps: Vec<(usize, EpState)> = (0..n_workers)
        .into_par_iter()
        .flat_map(|_| run_worker())
        .collect();
    finalize_episodes(indexed_eps)
}

#[inline]
const fn student_round_weight(round: usize) -> f64 {
    match round {
        0..=10 => 3.0,
        11..=26 => 2.0,
        _ => 1.0,
    }
}

fn subsample_collected_states(
    states: &CollectedStates,
    cap: usize,
    rng: &mut Rng,
) -> CollectedStates {
    let n = states.len();
    if cap == 0 || n == 0 {
        return CollectedStates::default();
    }
    let selected: Vec<usize> = if n <= cap {
        let mut idx: Vec<usize> = (0..n).collect();
        rng.shuffle(&mut idx);
        idx
    } else {
        let mut buckets: [Vec<usize>; 100] = std::array::from_fn(|_| Vec::new());
        for (i, &r) in states.round.iter().enumerate() {
            buckets[(r as usize).min(99)].push(i);
        }
        let mut active: Vec<(usize, Vec<usize>)> = buckets
            .into_iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .collect();
        for (_, b) in &mut active {
            rng.shuffle(b);
        }
        let mut quotas = vec![0usize; active.len()];
        let mut rem_cap = cap;
        while rem_cap > 0 {
            let before_rem = rem_cap;
            let avail_w_sum: f64 = active
                .iter()
                .enumerate()
                .filter(|(i, (_, b))| quotas[*i] < b.len())
                .map(|(_, (r, _))| student_round_weight(*r))
                .sum();
            if avail_w_sum <= 0.0 {
                break;
            }
            for (i, (r, b)) in active.iter().enumerate() {
                let headroom = b.len().saturating_sub(quotas[i]);
                if headroom == 0 {
                    continue;
                }
                let exact = (before_rem as f64) * (student_round_weight(*r) / avail_w_sum);
                let take = (exact.floor() as usize).min(headroom).min(rem_cap);
                quotas[i] += take;
                rem_cap -= take;
            }
            if rem_cap == before_rem {
                // Remaining slots are fewer than weighted buckets (<1 each); assign 1 each to
                // highest-weight unsaturated buckets.
                let mut unsat: Vec<(f64, usize)> = active
                    .iter()
                    .enumerate()
                    .filter(|(i, (_, b))| quotas[*i] < b.len())
                    .map(|(i, (r, _))| (student_round_weight(*r), i))
                    .collect();
                unsat.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (_, i) in unsat {
                    if rem_cap == 0 {
                        break;
                    }
                    quotas[i] += 1;
                    rem_cap -= 1;
                }
                break;
            }
        }
        let mut out_idx = Vec::with_capacity(cap);
        for (i, (_, b)) in active.into_iter().enumerate() {
            out_idx.extend_from_slice(&b[..quotas[i]]);
        }
        rng.shuffle(&mut out_idx);
        out_idx
    };

    let mut out = CollectedStates::default();
    out.obs.reserve(selected.len() * OBS_DIM);
    out.mask.reserve(selected.len() * NUM_ACTIONS);
    out.is_decision.reserve(selected.len());
    out.round.reserve(selected.len());
    out.is_shop.reserve(selected.len());
    for i in selected {
        out.push(
            &states.obs[i * OBS_DIM..(i + 1) * OBS_DIM],
            &states.mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
            states.is_decision[i],
            states.round[i],
            states.is_shop[i],
        );
    }
    out
}

fn collect_round_states(
    data: &GameData,
    cfg: &StudentDistillConfig,
    round_idx: usize,
    mut gpu_eval: Option<&mut GpuEvalServer>,
    cpu_net: Option<&CpuNet>,
    bank: &SnapshotBank,
    rng: &mut Rng,
) -> CollectedStates {
    let stride = if cfg.episodes <= 32 {
        1
    } else if cfg.episodes <= 128 {
        4
    } else {
        8
    };
    let round_seed = cfg.seed + (round_idx as u64) * ROUND_SEED_STRIDE;
    let fresh_spec = RolloutSpec::Fresh {
        episodes: cfg.episodes,
        base_seed: round_seed,
    };
    let fresh_out = if let Some(srv) = gpu_eval.as_deref_mut() {
        collect_episodes_gpu(data, srv, fresh_spec, stride)
    } else {
        collect_episodes_batched(
            data,
            EvalBackend::Cpu(cpu_net.expect("CPU rollout requires CpuNet")),
            fresh_spec,
            stride,
        )
    };
    let bank_out = if !bank.is_empty() {
        let bank_eps = (cfg.episodes / 4).max(8).min(cfg.episodes);
        let bank_states =
            bank.sample_bank_states(data, bank_eps, 0.35, rng, round_seed ^ 0x4444_8888);
        let perturb_seed = round_seed ^ 0x61c8_8646_80b5_83eb;
        if let Some(srv) = gpu_eval {
            let perturbed_states: Vec<ChallengeState> =
                perturb_bank_states_gpu(data, srv, &bank_states, perturb_seed)
                    .into_iter()
                    .map(|p| p.state)
                    .collect();
            let bank_spec = RolloutSpec::Bank(&perturbed_states);
            collect_episodes_gpu(data, srv, bank_spec, stride)
        } else {
            let backend = EvalBackend::Cpu(cpu_net.expect("CPU rollout requires CpuNet"));
            let perturbed_states: Vec<ChallengeState> =
                perturb_bank_states_batched(data, backend, &bank_states, perturb_seed)
                    .into_iter()
                    .map(|p| p.state)
                    .collect();
            let bank_spec = RolloutSpec::Bank(&perturbed_states);
            collect_episodes_batched(data, backend, bank_spec, stride)
        }
    } else {
        CollectedStates::default()
    };

    let fresh_len = fresh_out.len();
    let bank_len = bank_out.len();
    if fresh_len + bank_len <= PER_ROUND_STUDENT_BUDGET {
        let mut combined = fresh_out;
        combined.extend(&bank_out);
        return subsample_collected_states(&combined, combined.len(), rng);
    }

    let (fresh_cap, bank_cap) = if bank_len == 0 {
        (PER_ROUND_STUDENT_BUDGET, 0)
    } else if fresh_len == 0 {
        (0, PER_ROUND_STUDENT_BUDGET)
    } else {
        let f_base = (PER_ROUND_STUDENT_BUDGET * 60) / 100;
        let b_base = PER_ROUND_STUDENT_BUDGET - f_base;
        if fresh_len < f_base {
            (
                fresh_len,
                (PER_ROUND_STUDENT_BUDGET - fresh_len).min(bank_len),
            )
        } else if bank_len < b_base {
            (
                (PER_ROUND_STUDENT_BUDGET - bank_len).min(fresh_len),
                bank_len,
            )
        } else {
            (f_base, b_base)
        }
    };
    let mut combined = subsample_collected_states(&fresh_out, fresh_cap, rng);
    let bank_sub = subsample_collected_states(&bank_out, bank_cap, rng);
    combined.extend(&bank_sub);
    subsample_collected_states(&combined, combined.len(), rng)
}

/// Labels newly collected states using the frozen Teacher strictly in FP32 inside `tch::no_grad`.
fn label_states_with_teacher(
    teacher: &PolicyValueNet,
    states: &CollectedStates,
    dataset: &mut StudentDataset,
) {
    let n = states.len();
    if n == 0 {
        return;
    }
    let dev = teacher.device();
    let to_cpu_vec = |t: &Tensor| -> Vec<f32> {
        Vec::<f32>::try_from(&t.to_device(Device::Cpu).flatten(0, -1).contiguous())
            .expect("teacher label tensor to Vec<f32>")
    };

    tch::no_grad(|| {
        for start in (0..n).step_by(LABEL_CHUNK) {
            let end = (start + LABEL_CHUNK).min(n);
            let c_len = end - start;
            let obs_slice = &states.obs[start * OBS_DIM..end * OBS_DIM];
            let mask_slice = &states.mask[start * NUM_ACTIONS..end * NUM_ACTIONS];
            let obs_t = Tensor::from_slice(obs_slice)
                .view([c_len as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(mask_slice)
                .view([c_len as i64, NUM_ACTIONS as i64])
                .to_device(dev);

            let t_lp = teacher.forward_actor(&obs_t, &mask_t);
            let raw_pi = t_lp.exp().where_scalarother(&mask_t, 0.0);
            let pi_sum = raw_pi
                .sum_dim_intlist([-1].as_slice(), true, Kind::Float)
                .clamp_min(1.0e-12);
            let t_pi = raw_pi / pi_sum;

            let (t_vl, t_rl, t_cl, t_nl) = teacher.forward_critic_logits(&obs_t);
            let t_vp = t_vl.softmax(-1, Kind::Float);
            let t_pr = t_rl.sigmoid();
            let t_pc = t_cl.sigmoid();
            let t_pnd = &t_pc * t_nl.sigmoid();

            let pi_vec = to_cpu_vec(&t_pi);
            let vp_vec = to_cpu_vec(&t_vp);
            let pr_vec = to_cpu_vec(&t_pr);
            let pc_vec = to_cpu_vec(&t_pc);
            let pnd_vec = to_cpu_vec(&t_pnd);

            dataset.extend_chunk(
                obs_slice,
                mask_slice,
                &states.is_decision[start..end],
                &states.round[start..end],
                &states.is_shop[start..end],
                &pi_vec,
                &vp_vec,
                &pr_vec,
                &pc_vec,
                &pnd_vec,
            );
        }
    });
    dataset.trim_oldest_to(MAX_STUDENT_DATASET);
}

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
        let target = ((base_cap as f64) * student_round_weight(*r))
            .round()
            .max(1.0) as usize;
        let target = target.min(bucket.len() * MAX_ROUND_REPEAT);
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

/// Interleaves all combat indices with shop indices, repeating shop rows cyclically if needed
/// to guarantee a `>= 10%` `SoulShop` share while handling empty combat or empty shop gracefully.
fn build_actor_epoch_indices(
    combat_pairs: &[(i64, u8)],
    shop_pairs: &[(i64, u8)],
    rng: &mut Rng,
) -> Vec<i64> {
    let combat_perm = build_round_stratified_indices(combat_pairs, rng);
    let shop_perm = build_round_stratified_indices(shop_pairs, rng);
    if combat_perm.is_empty() {
        return shop_perm;
    }
    if shop_perm.is_empty() {
        return combat_perm;
    }
    let n_c = combat_perm.len();
    let target_shop = n_c.div_ceil(9).max(shop_perm.len());
    let total = n_c + target_shop;
    let mut out = Vec::with_capacity(total);
    let mut c_idx = 0usize;
    let mut s_idx = 0usize;
    let mut acc = 0usize;
    for _ in 0..total {
        acc += target_shop;
        if s_idx < target_shop && (c_idx >= n_c || acc >= total) {
            if acc >= total {
                acc -= total;
            }
            out.push(shop_perm[s_idx % shop_perm.len()]);
            s_idx += 1;
        } else {
            out.push(combat_perm[c_idx]);
            c_idx += 1;
        }
    }
    out
}

#[inline]
fn compute_actor_ce_kl_top1(
    student: &PolicyValueNet,
    obs: &Tensor,
    mask: &Tensor,
    t_pi: &Tensor,
) -> (Tensor, Tensor, Tensor) {
    let log_probs = student.forward_actor(obs, mask);
    let ce_loss = -(t_pi * &log_probs)
        .where_scalarother(mask, 0.0)
        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
        .mean(Kind::Float);
    let t_ent = -(t_pi * t_pi.clamp_min(1.0e-12).log())
        .where_scalarother(mask, 0.0)
        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
        .mean(Kind::Float);
    let kl = &ce_loss - &t_ent;
    let stu_top1 = log_probs.where_scalarother(mask, -1.0e9).argmax(-1, false);
    let tch_top1 = t_pi.where_scalarother(mask, -1.0).argmax(-1, false);
    let top1_agree = stu_top1
        .eq_tensor(&tch_top1)
        .to_kind(Kind::Float)
        .mean(Kind::Float);
    (ce_loss, kl, top1_agree)
}

#[inline]
fn compute_critic_loss(
    student: &PolicyValueNet,
    obs: &Tensor,
    t_vp: &Tensor,
    t_pr: &Tensor,
    t_pc: &Tensor,
    t_pnd: &Tensor,
    use_bf16_autocast: bool,
) -> Tensor {
    let _ac = use_bf16_autocast.then(AutocastBf16Guard::enter);
    let (vl, rl, cl, nl) = student.forward_critic_logits(obs);
    let value_loss = -(t_vp * vl.log_softmax(-1, Kind::Float))
        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
        .mean(Kind::Float);
    &value_loss
        + bce_with_logits_mean(&rl, t_pr)
        + bce_with_logits_mean(&cl, t_pc)
        + cond_nd_bce_mean(&nl, t_pc, t_pnd)
}

#[inline]
fn weighted_mean_from_sums(weighted_sum: f64, total_rows: usize) -> f64 {
    if total_rows == 0 {
        0.0
    } else {
        weighted_sum / (total_rows as f64)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_distill_dataset_metrics(
    student: &PolicyValueNet,
    obs_t: &Tensor,
    mask_t: &Tensor,
    pi_t: &Tensor,
    vp_t: &Tensor,
    pr_t: &Tensor,
    pc_t: &Tensor,
    pnd_t: &Tensor,
    decision_indices: &[i64],
    mb: usize,
) -> (f64, f64, f64) {
    let dev = obs_t.device();
    let chunk = mb.max(1) as i64;
    let (mut actor_kl, mut top1_agree, mut critic_loss) = (0.0f64, 0.0f64, 0.0f64);

    tch::no_grad(|| {
        if !decision_indices.is_empty() {
            let dec_t = Tensor::from_slice(decision_indices).to_device(dev);
            let n_dec = decision_indices.len() as i64;
            let mut kl_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut top1_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut start = 0i64;
            while start < n_dec {
                let len = chunk.min(n_dec - start);
                let idx = dec_t.narrow(0, start, len);
                let b_obs = obs_t.index_select(0, &idx);
                let b_mask = mask_t.index_select(0, &idx);
                let b_pi = pi_t.index_select(0, &idx);
                let (_, kl, top1) = compute_actor_ce_kl_top1(student, &b_obs, &b_mask, &b_pi);
                let len_f = len as f64;
                kl_acc += kl * len_f;
                top1_acc += top1 * len_f;
                start += len;
            }
            actor_kl = weighted_mean_from_sums(
                f64::try_from(&kl_acc).unwrap_or(0.0),
                decision_indices.len(),
            );
            top1_agree = weighted_mean_from_sums(
                f64::try_from(&top1_acc).unwrap_or(0.0),
                decision_indices.len(),
            );
        }

        let n_all = obs_t.size()[0];
        if n_all > 0 {
            let mut crit_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut start = 0i64;
            while start < n_all {
                let len = chunk.min(n_all - start);
                let b_obs = obs_t.narrow(0, start, len);
                let b_vp = vp_t.narrow(0, start, len);
                let b_pr = pr_t.narrow(0, start, len);
                let b_pc = pc_t.narrow(0, start, len);
                let b_pnd = pnd_t.narrow(0, start, len);
                let loss = compute_critic_loss(student, &b_obs, &b_vp, &b_pr, &b_pc, &b_pnd, false);
                crit_acc += loss * (len as f64);
                start += len;
            }
            critic_loss =
                weighted_mean_from_sums(f64::try_from(&crit_acc).unwrap_or(0.0), n_all as usize);
        }
    });

    (actor_kl, top1_agree, critic_loss)
}

#[allow(clippy::too_many_arguments)]
fn train_actor_epoch(
    student: &PolicyValueNet,
    actor_opt: &mut FlatAdamW,
    mut graphs: Option<&mut StudentDistillCudaGraphs>,
    obs_t: &Tensor,
    mask_t: &Tensor,
    pi_t: &Tensor,
    actor_indices: &[i64],
    mb: usize,
    cur_lr: f64,
) -> (f64, f64) {
    if actor_indices.is_empty() {
        return (0.0, 0.0);
    }
    let dev = obs_t.device();
    let act_perm_t = Tensor::from_slice(actor_indices).to_device(dev);
    let n_act = actor_indices.len() as i64;
    let full_act_steps = graphs.as_ref().map_or(0, |g| (n_act / g.act_mb) as usize);
    let actor_sched =
        (full_act_steps > 0).then(|| actor_opt.build_step_schedule(&vec![cur_lr; full_act_steps]));

    let mut kl_acc = Tensor::zeros([], (Kind::Float, dev));
    let mut top1_acc = Tensor::zeros([], (Kind::Float, dev));
    if let Some(ref mut g) = graphs {
        tch::no_grad(|| {
            let _ = g.a_kl_acc.zero_();
            let _ = g.a_top1_acc.zero_();
        });
    }

    let mut start_idx = 0i64;
    let mut step_idx = 0usize;
    while start_idx < n_act {
        let len = (mb as i64).min(n_act - start_idx);
        let idx = act_perm_t.narrow(0, start_idx, len);
        let b_obs = obs_t.index_select(0, &idx);
        let b_mask = mask_t.index_select(0, &idx);
        let b_pi = pi_t.index_select(0, &idx);

        if let Some(ref mut g) = graphs
            && len == g.act_mb
        {
            let sched = actor_sched.as_ref().unwrap();
            tch::no_grad(|| {
                g.a_obs.copy_(&b_obs);
                g.a_mask.copy_(&b_mask);
                g.a_pi.copy_(&b_pi);
            });
            actor_opt.load_scheduled_step(sched, step_idx);
            g.actor_graph.replay();
            step_idx += 1;
        } else {
            let (ce_loss, kl, top1_agree) =
                compute_actor_ce_kl_top1(student, &b_obs, &b_mask, &b_pi);
            actor_opt.backward_step(&ce_loss, cur_lr, 0.5);
            let len_f = len as f64;
            kl_acc += kl.detach() * len_f;
            top1_acc += top1_agree.detach() * len_f;
        }
        start_idx += len;
    }

    if let Some(ref g) = graphs {
        kl_acc += &g.a_kl_acc * (g.act_mb as f64);
        top1_acc += &g.a_top1_acc * (g.act_mb as f64);
    }
    let total_rows = n_act as usize;
    (
        weighted_mean_from_sums(f64::try_from(&kl_acc).unwrap_or(0.0), total_rows),
        weighted_mean_from_sums(f64::try_from(&top1_acc).unwrap_or(0.0), total_rows),
    )
}

#[allow(clippy::too_many_arguments)]
fn train_critic_epoch(
    student: &PolicyValueNet,
    critic_opt: &mut FlatAdamW,
    mut graphs: Option<&mut StudentDistillCudaGraphs>,
    obs_t: &Tensor,
    vp_t: &Tensor,
    pr_t: &Tensor,
    pc_t: &Tensor,
    pnd_t: &Tensor,
    critic_indices: &[i64],
    mb: usize,
    cur_lr: f64,
    use_bf16_autocast: bool,
) -> f64 {
    if critic_indices.is_empty() {
        return 0.0;
    }
    let dev = obs_t.device();
    let crit_perm_t = Tensor::from_slice(critic_indices).to_device(dev);
    let n_crit = critic_indices.len() as i64;
    let full_crit_steps = graphs.as_ref().map_or(0, |g| (n_crit / g.crit_mb) as usize);
    let critic_sched = (full_crit_steps > 0)
        .then(|| critic_opt.build_step_schedule(&vec![cur_lr; full_crit_steps]));

    let mut c_loss_acc = Tensor::zeros([], (Kind::Float, dev));
    if let Some(ref mut g) = graphs {
        tch::no_grad(|| {
            let _ = g.c_loss_acc.zero_();
        });
    }

    let mut start_idx = 0i64;
    let mut step_idx = 0usize;
    while start_idx < n_crit {
        let len = (mb as i64).min(n_crit - start_idx);
        let idx = crit_perm_t.narrow(0, start_idx, len);
        let b_obs = obs_t.index_select(0, &idx);
        let b_vp = vp_t.index_select(0, &idx);
        let b_pr = pr_t.index_select(0, &idx);
        let b_pc = pc_t.index_select(0, &idx);
        let b_pnd = pnd_t.index_select(0, &idx);

        if let Some(ref mut g) = graphs
            && len == g.crit_mb
        {
            let sched = critic_sched.as_ref().unwrap();
            tch::no_grad(|| {
                g.c_obs.copy_(&b_obs);
                g.c_vp.copy_(&b_vp);
                g.c_pr.copy_(&b_pr);
                g.c_pc.copy_(&b_pc);
                g.c_pnd.copy_(&b_pnd);
            });
            critic_opt.load_scheduled_step(sched, step_idx);
            g.critic_graph.replay();
            step_idx += 1;
        } else {
            let critic_loss = compute_critic_loss(
                student,
                &b_obs,
                &b_vp,
                &b_pr,
                &b_pc,
                &b_pnd,
                use_bf16_autocast,
            );
            critic_opt.backward_step(&critic_loss, cur_lr, 0.5);
            c_loss_acc += critic_loss.detach() * (len as f64);
        }
        start_idx += len;
    }

    if let Some(ref g) = graphs {
        c_loss_acc += &g.c_loss_acc * (g.crit_mb as f64);
    }
    weighted_mean_from_sums(f64::try_from(&c_loss_acc).unwrap_or(0.0), n_crit as usize)
}

struct StudentDistillCudaGraphs {
    crit_mb: i64,
    c_obs: Tensor,
    c_vp: Tensor,
    c_pr: Tensor,
    c_pc: Tensor,
    c_pnd: Tensor,
    c_loss_acc: Tensor,
    critic_graph: CudaGraph,
    act_mb: i64,
    a_obs: Tensor,
    a_mask: Tensor,
    a_pi: Tensor,
    a_kl_acc: Tensor,
    a_top1_acc: Tensor,
    actor_graph: CudaGraph,
}

impl StudentDistillCudaGraphs {
    fn capture(
        dev_idx: usize,
        mb: i64,
        student: &PolicyValueNet,
        actor_opt: &mut FlatAdamW,
        critic_opt: &mut FlatAdamW,
    ) -> Self {
        let dev = Device::Cuda(dev_idx);
        let pool = GraphPool::new();

        let c_obs = Tensor::zeros([mb, OBS_DIM as i64], (Kind::Float, dev));
        let c_vp = Tensor::full(
            [mb, NUM_VALUE_BINS],
            1.0 / (NUM_VALUE_BINS as f64),
            (Kind::Float, dev),
        );
        let c_pr = Tensor::zeros([mb], (Kind::Float, dev));
        let c_pc = Tensor::zeros([mb], (Kind::Float, dev));
        let c_pnd = Tensor::zeros([mb], (Kind::Float, dev));
        let c_loss_acc = Tensor::zeros([], (Kind::Float, dev));

        let c_snap = critic_opt.snapshot_state();
        let run_critic = || {
            let critic_loss =
                compute_critic_loss(student, &c_obs, &c_vp, &c_pr, &c_pc, &c_pnd, true);
            critic_opt.backward_step_graphed(&critic_loss, 0.5);
            tch::no_grad(|| {
                let _ = c_loss_acc.shallow_clone().g_add_(&critic_loss.detach());
            });
        };
        let critic_graph = CudaGraph::capture(dev_idx, pool, 3, run_critic, run_critic);
        critic_opt.restore_state_inplace(&c_snap);

        let a_obs = Tensor::zeros([mb, OBS_DIM as i64], (Kind::Float, dev));
        let a_mask = Tensor::ones([mb, NUM_ACTIONS as i64], (Kind::Bool, dev));
        let a_pi = Tensor::full(
            [mb, NUM_ACTIONS as i64],
            1.0 / (NUM_ACTIONS as f64),
            (Kind::Float, dev),
        );
        let a_kl_acc = Tensor::zeros([], (Kind::Float, dev));
        let a_top1_acc = Tensor::zeros([], (Kind::Float, dev));

        let a_snap = actor_opt.snapshot_state();
        let run_actor = || {
            let (ce_loss, kl, top1_agree) =
                compute_actor_ce_kl_top1(student, &a_obs, &a_mask, &a_pi);
            actor_opt.backward_step_graphed(&ce_loss, 0.5);
            tch::no_grad(|| {
                let _ = a_kl_acc.shallow_clone().g_add_(&kl.detach());
                let _ = a_top1_acc.shallow_clone().g_add_(&top1_agree.detach());
            });
        };
        let actor_graph = CudaGraph::capture(dev_idx, pool, 3, run_actor, run_actor);
        actor_opt.restore_state_inplace(&a_snap);

        tch::no_grad(|| {
            let _ = c_loss_acc.shallow_clone().zero_();
            let _ = a_kl_acc.shallow_clone().zero_();
            let _ = a_top1_acc.shallow_clone().zero_();
        });

        Self {
            crit_mb: mb,
            c_obs,
            c_vp,
            c_pr,
            c_pc,
            c_pnd,
            c_loss_acc,
            critic_graph,
            act_mb: mb,
            a_obs,
            a_mask,
            a_pi,
            a_kl_acc,
            a_top1_acc,
            actor_graph,
        }
    }
}

fn eval_track_a(
    data: &GameData,
    eval_episodes: usize,
    gpu_eval: Option<&mut GpuEvalServer>,
    cpu_net: Option<&CpuNet>,
) -> EvalSummary {
    let (summary, _) = if let Some(srv) = gpu_eval {
        eval_greedy_policy_gpu(data, srv, eval_episodes, STUDENT_DISTILL_VAL_SEED, None)
    } else {
        eval_greedy_policy(
            data,
            EvalBackend::Cpu(cpu_net.expect("CPU eval requires CpuNet")),
            eval_episodes,
            STUDENT_DISTILL_VAL_SEED,
            None,
        )
    };
    summary
}

fn eval_track_b_and_write(
    data: &GameData,
    cliff_states: &[ChallengeState],
    gpu_eval: Option<&mut GpuEvalServer>,
    cpu_net: Option<&CpuNet>,
    out_path: &Path,
) -> Result<Option<CliffEvalSummary>> {
    if cliff_states.is_empty() {
        return Ok(None);
    }
    let summary = if let Some(srv) = gpu_eval {
        srv.serve_while(|client| {
            eval_cliff_snapshots_gpu(
                data,
                EvalBackend::Gpu(client),
                cliff_states,
                AgentMode::Policy,
                STUDENT_DISTILL_VAL_SEED,
            )
        })
    } else {
        eval_cliff_snapshots_gpu(
            data,
            EvalBackend::Cpu(cpu_net.expect("CPU cliff eval requires CpuNet")),
            cliff_states,
            AgentMode::Policy,
            STUDENT_DISTILL_VAL_SEED,
        )
    };
    std::fs::write(out_path, serde_json::to_string_pretty(&summary)?)?;
    Ok(Some(summary))
}

const MAX_SYMLINK_DEPTH: usize = 40;

fn resolve_path_components(base: PathBuf, path: &Path, depth: usize) -> Result<PathBuf> {
    if depth > MAX_SYMLINK_DEPTH {
        bail!(
            "too many levels of symbolic links resolving {}",
            path.display()
        );
    }
    let mut cur = base;
    for comp in path.components() {
        match comp {
            std::path::Component::Prefix(p) => {
                cur = PathBuf::from(p.as_os_str());
            }
            std::path::Component::RootDir => {
                cur.push(std::path::Component::RootDir);
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                cur.pop();
            }
            std::path::Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(canon) = std::fs::canonicalize(&cur) {
                    cur = canon;
                } else if std::fs::symlink_metadata(&cur)
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(false)
                {
                    let target = std::fs::read_link(&cur)?;
                    cur.pop();
                    let next_base = if target.is_absolute() {
                        PathBuf::new()
                    } else {
                        cur
                    };
                    cur = resolve_path_components(next_base, &target, depth + 1)?;
                }
            }
        }
    }
    Ok(cur)
}

fn normalize_path_for_overlap(path: &Path) -> Result<PathBuf> {
    let start = if path.is_absolute() {
        PathBuf::new()
    } else {
        let cwd = std::env::current_dir()?;
        std::fs::canonicalize(&cwd).unwrap_or(cwd)
    };
    resolve_path_components(start, path, 0)
}

fn paths_overlap(a: &Path, b: &Path) -> Result<bool> {
    Ok(normalize_path_for_overlap(a)? == normalize_path_for_overlap(b)?)
}

fn validate_config(cfg: &StudentDistillConfig) -> Result<()> {
    if cfg.rounds == 0 {
        bail!("student distillation requires rounds >= 1");
    }
    if cfg.episodes == 0 {
        bail!("student distillation requires episodes >= 1");
    }
    if cfg.epochs == 0 {
        bail!("student distillation requires epochs >= 1");
    }
    if cfg.batch_size < 2 {
        bail!(
            "student distillation requires batch_size >= 2, got {}",
            cfg.batch_size
        );
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        bail!(
            "student distillation requires finite lr > 0, got {}",
            cfg.lr
        );
    }
    if cfg.eval_episodes == 0 {
        bail!("student distillation requires eval_episodes >= 1");
    }
    cfg.student_arch.validate()?;

    let rounds_u64 =
        u64::try_from(cfg.rounds).map_err(|_| anyhow::anyhow!("rounds overflows u64"))?;
    let episodes_u64 =
        u64::try_from(cfg.episodes).map_err(|_| anyhow::anyhow!("episodes overflows u64"))?;
    let eval_eps_u64 = u64::try_from(cfg.eval_episodes)
        .map_err(|_| anyhow::anyhow!("eval_episodes overflows u64"))?;
    let val_start = STUDENT_DISTILL_VAL_SEED;
    let val_end = val_start
        .checked_add(eval_eps_u64)
        .ok_or_else(|| anyhow::anyhow!("Track A validation seed range overflows u64"))?;
    let last_round_off = (rounds_u64 - 1)
        .checked_mul(ROUND_SEED_STRIDE)
        .ok_or_else(|| anyhow::anyhow!("student distillation round seed range overflows u64"))?;
    let last_start = cfg
        .seed
        .checked_add(last_round_off)
        .ok_or_else(|| anyhow::anyhow!("student distillation seed overflows u64"))?;
    let _last_end = last_start
        .checked_add(episodes_u64)
        .ok_or_else(|| anyhow::anyhow!("student distillation episode seed range overflows u64"))?;
    if cfg.seed < val_end {
        let tr_end0 = cfg.seed + episodes_u64;
        let r_lo = (val_start + 1)
            .saturating_sub(tr_end0)
            .div_ceil(ROUND_SEED_STRIDE);
        let r_hi = ((val_end - 1) - cfg.seed) / ROUND_SEED_STRIDE;
        if r_lo <= r_hi.min(rounds_u64 - 1) {
            let bad_r = r_lo;
            let tr_s = cfg.seed + bad_r * ROUND_SEED_STRIDE;
            let tr_e = tr_s + episodes_u64;
            bail!(
                "student distillation fresh rollout seeds [{tr_s}, {tr_e}) in round {bad_r} overlap Track A validation seeds [{val_start}, {val_end})"
            );
        }
    }

    let out_files = [
        cfg.out_dir.join("teacher_metrics.json"),
        cfg.out_dir.join("teacher_cliff_metrics.json"),
        cfg.out_dir.join("best.ot"),
        cfg.out_dir.join("latest.ot"),
        cfg.out_dir.join("best_metrics.json"),
        cfg.out_dir.join("cliff_metrics.json"),
    ];
    let mut all_outputs: Vec<PathBuf> = out_files.to_vec();
    if let Some(ref export_path) = cfg.export_pukey {
        for out_path in &out_files {
            if paths_overlap(export_path, out_path)? {
                bail!(
                    "export_pukey {} overlaps output path {}",
                    export_path.display(),
                    out_path.display()
                );
            }
        }
        all_outputs.push(export_path.clone());
    }
    for out_path in &all_outputs {
        if paths_overlap(&cfg.teacher_path, out_path)? {
            bail!(
                "teacher_path {} overlaps output path {}",
                cfg.teacher_path.display(),
                out_path.display()
            );
        }
        if let Some(ref bank_path) = cfg.snapshot_bank_path
            && paths_overlap(bank_path, out_path)?
        {
            bail!(
                "snapshot_bank_path {} overlaps output path {}",
                bank_path.display(),
                out_path.display()
            );
        }
    }

    Ok(())
}

/// Runs stationary Teacher -> Student DAgger distillation over frozen Teacher targets.
pub fn run_student_distillation(
    data: &GameData,
    cfg: &StudentDistillConfig,
) -> Result<StudentDistillReport> {
    validate_config(cfg)?;
    let teacher = PolicyValueNet::load_from_path(&cfg.teacher_path, cfg.device, None)?;
    println!(
        "Loaded frozen Teacher {} ({:?})",
        cfg.teacher_path.display(),
        teacher.arch()
    );
    run_student_distillation_with_teacher(data, cfg, &teacher)
}

fn run_student_distillation_with_teacher(
    data: &GameData,
    cfg: &StudentDistillConfig,
    teacher: &PolicyValueNet,
) -> Result<StudentDistillReport> {
    validate_config(cfg)?;
    std::fs::create_dir_all(&cfg.out_dir)?;
    tch::manual_seed(cfg.seed as i64);

    let mut bank = if let Some(ref p) = cfg.snapshot_bank_path {
        SnapshotBank::load_jsonl(p, data)?
    } else {
        SnapshotBank::new()
    };
    if bank.explore_random_len() < 64 {
        let extra =
            generate_explore_random(data, 64 - bank.explore_random_len(), cfg.seed ^ 0x71b3_9901);
        for st in extra {
            bank.push_explore(st);
        }
    }

    let cuda_dev_idx = match cfg.device {
        Device::Cuda(idx) if pukey_cuda::is_available() => Some(idx),
        _ => None,
    };
    let use_cuda = cuda_dev_idx.is_some();

    let mut teacher_gpu_eval = cuda_dev_idx
        .map(|dev_idx| GpuEvalServer::capture(dev_idx, teacher, CaptureMode::ActorOnly));
    let mut teacher_cpu_net = teacher_gpu_eval
        .is_none()
        .then(|| cpu_net_from_model(teacher));

    let teacher_eval = eval_track_a(
        data,
        cfg.eval_episodes,
        teacher_gpu_eval.as_mut(),
        teacher_cpu_net.as_ref(),
    );
    write_metrics_json(&cfg.out_dir.join("teacher_metrics.json"), &teacher_eval)?;
    println!(
        "Teacher baseline pol_clr={:5.1}% pol_nd={:5.1}% pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} ev_r={:.2}",
        teacher_eval.clear_rate * 100.0,
        teacher_eval.zero_death_rate * 100.0,
        teacher_eval.mean_lp_remaining,
        teacher_eval.mean_turns_per_round,
        teacher_eval.mean_final_level,
        teacher_eval.mean_round,
    );
    if let Some(cliff_sum) = eval_track_b_and_write(
        data,
        &cfg.cliff_states,
        teacher_gpu_eval.as_mut(),
        teacher_cpu_net.as_ref(),
        &cfg.out_dir.join("teacher_cliff_metrics.json"),
    )? {
        println!("  Teacher {}", format_cliff_summary(&cliff_sum));
    }

    let student = if let Some(ref p) = cfg.resume_student {
        PolicyValueNet::load_from_path(p, cfg.device, Some(cfg.student_arch))?
    } else {
        PolicyValueNet::new_with_arch(cfg.device, cfg.student_arch)
    };
    let mut actor_opt = FlatAdamW::new(&student.actor_vs, 1.0e-4);
    let mut critic_opt = FlatAdamW::new(&student.critic_vs, 1.0e-4);

    let mb = cfg.batch_size.max(2);
    let mut student_graphs = cuda_dev_idx.map(|dev_idx| {
        StudentDistillCudaGraphs::capture(
            dev_idx,
            mb as i64,
            &student,
            &mut actor_opt,
            &mut critic_opt,
        )
    });
    let mut student_gpu_eval: Option<GpuEvalServer> = None;

    let mut dataset = StudentDataset::default();
    let mut rng = Rng::new(cfg.seed ^ 0x9e37_79b9_7f4a_7c15);
    let total_epochs = (cfg.rounds * cfg.epochs).max(1);
    let mut global_epoch = 0usize;

    let mut best_summary: Option<EvalSummary> = None;
    let mut total_stalled = 0usize;
    let mut initial_actor_kl: Option<f64> = None;
    let mut final_actor_kl = 0.0f64;
    let mut initial_critic_loss: Option<f64> = None;
    let mut final_critic_loss = 0.0f64;
    let mut final_top1_agree = 0.0f64;
    let start = Instant::now();

    for round_idx in 0..cfg.rounds {
        let t_col = Instant::now();
        let collected = if round_idx == 0 {
            let states = collect_round_states(
                data,
                cfg,
                round_idx,
                teacher_gpu_eval.as_mut(),
                teacher_cpu_net.as_ref(),
                &bank,
                &mut rng,
            );
            teacher_gpu_eval.take();
            teacher_cpu_net.take();
            student_gpu_eval = cuda_dev_idx
                .map(|dev_idx| GpuEvalServer::capture(dev_idx, &student, CaptureMode::ActorOnly));
            states
        } else {
            let roll_cpu_net = student_gpu_eval
                .is_none()
                .then(|| cpu_net_from_model(&student));
            collect_round_states(
                data,
                cfg,
                round_idx,
                student_gpu_eval.as_mut(),
                roll_cpu_net.as_ref(),
                &bank,
                &mut rng,
            )
        };
        let dt_col = t_col.elapsed().as_secs_f64();

        let t_lbl = Instant::now();
        let new_states = collected.len();
        label_states_with_teacher(teacher, &collected, &mut dataset);
        drop(collected);
        let dt_lbl = t_lbl.elapsed().as_secs_f64();

        let t_trn = Instant::now();
        let n_data = dataset.len();
        if n_data > 0 {
            let obs_t = Tensor::from_slice(&dataset.obs)
                .view([n_data as i64, OBS_DIM as i64])
                .to_device(cfg.device);
            let mask_t = Tensor::from_slice(&dataset.mask)
                .view([n_data as i64, NUM_ACTIONS as i64])
                .to_device(cfg.device);
            let pi_t = Tensor::from_slice(&dataset.t_pi)
                .view([n_data as i64, NUM_ACTIONS as i64])
                .to_device(cfg.device);
            let vp_t = Tensor::from_slice(&dataset.t_vprobs)
                .view([n_data as i64, NUM_VALUE_BINS])
                .to_device(cfg.device);
            let pr_t = Tensor::from_slice(&dataset.t_pr).to_device(cfg.device);
            let pc_t = Tensor::from_slice(&dataset.t_pc).to_device(cfg.device);
            let pnd_t = Tensor::from_slice(&dataset.t_pnd).to_device(cfg.device);

            let mut combat_pairs: Vec<(i64, u8)> = Vec::new();
            let mut shop_pairs: Vec<(i64, u8)> = Vec::new();
            let mut critic_pairs: Vec<(i64, u8)> = Vec::with_capacity(n_data);
            let mut decision_indices: Vec<i64> = Vec::with_capacity(n_data);
            for i in 0..n_data {
                let r = dataset.round[i];
                let idx = i as i64;
                critic_pairs.push((idx, r));
                if dataset.is_decision[i] {
                    decision_indices.push(idx);
                    if dataset.is_shop[i] {
                        shop_pairs.push((idx, r));
                    } else {
                        combat_pairs.push((idx, r));
                    }
                }
            }

            if round_idx == 0 {
                let (init_kl, _, init_crit) = eval_distill_dataset_metrics(
                    &student,
                    &obs_t,
                    &mask_t,
                    &pi_t,
                    &vp_t,
                    &pr_t,
                    &pc_t,
                    &pnd_t,
                    &decision_indices,
                    mb,
                );
                initial_actor_kl = Some(init_kl);
                initial_critic_loss = Some(init_crit);
            }

            for _epoch in 0..cfg.epochs {
                let progress = (global_epoch as f64) / (total_epochs as f64);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress.clamp(0.0, 1.0)).cos());
                let cur_lr = cfg.lr * 0.05 + (cfg.lr - cfg.lr * 0.05) * cosine;
                global_epoch += 1;

                // Actor training (FP32/TF32 only — never inside BF16 autocast).
                let actor_indices = build_actor_epoch_indices(&combat_pairs, &shop_pairs, &mut rng);
                let _ = train_actor_epoch(
                    &student,
                    &mut actor_opt,
                    student_graphs.as_mut(),
                    &obs_t,
                    &mask_t,
                    &pi_t,
                    &actor_indices,
                    mb,
                    cur_lr,
                );

                // Critic training (BF16 autocast on CUDA via AutocastBf16Guard, FP32 on CPU).
                let critic_indices = build_round_stratified_indices(&critic_pairs, &mut rng);
                let _ = train_critic_epoch(
                    &student,
                    &mut critic_opt,
                    student_graphs.as_mut(),
                    &obs_t,
                    &vp_t,
                    &pr_t,
                    &pc_t,
                    &pnd_t,
                    &critic_indices,
                    mb,
                    cur_lr,
                    use_cuda,
                );
            }

            let (post_kl, post_top1, post_crit) = eval_distill_dataset_metrics(
                &student,
                &obs_t,
                &mask_t,
                &pi_t,
                &vp_t,
                &pr_t,
                &pc_t,
                &pnd_t,
                &decision_indices,
                mb,
            );
            final_actor_kl = post_kl;
            final_top1_agree = post_top1;
            final_critic_loss = post_crit;
        }
        let dt_trn = t_trn.elapsed().as_secs_f64();

        let t_ev = Instant::now();
        let eval_cpu_net = student_gpu_eval
            .is_none()
            .then(|| cpu_net_from_model(&student));
        let eval_sum = eval_track_a(
            data,
            cfg.eval_episodes,
            student_gpu_eval.as_mut(),
            eval_cpu_net.as_ref(),
        );
        let dt_ev = t_ev.elapsed().as_secs_f64();

        total_stalled += eval_sum.stalled;
        student.save(&cfg.out_dir.join("latest.ot"))?;
        let best_updated = eval_sum.episodes > 0
            && best_summary
                .as_ref()
                .is_none_or(|b| is_better_eval(&eval_sum, b));
        if best_updated {
            best_summary = Some(eval_sum.clone());
            student.save(&cfg.out_dir.join("best.ot"))?;
            write_metrics_json(&cfg.out_dir.join("best_metrics.json"), &eval_sum)?;
        }

        println!(
            "round={}/{} new={} pool={} | stu_clr={:5.1}% stu_nd={:5.1}% stu_lp={:.3} t/R={:.2} stu_lvl={:4.1} | kl={:.4} top1={:5.1}% crit={:.4} elapsed={:.1}s [col={:.1}s lbl={:.1}s trn={:.1}s ev={:.1}s]",
            round_idx + 1,
            cfg.rounds,
            new_states,
            dataset.len(),
            eval_sum.clear_rate * 100.0,
            eval_sum.zero_death_rate * 100.0,
            eval_sum.mean_lp_remaining,
            eval_sum.mean_turns_per_round,
            eval_sum.mean_final_level,
            final_actor_kl,
            final_top1_agree * 100.0,
            final_critic_loss,
            start.elapsed().as_secs_f64(),
            dt_col,
            dt_lbl,
            dt_trn,
            dt_ev,
        );

        if (round_idx == 0 || best_updated)
            && let Some(cliff_sum) = eval_track_b_and_write(
                data,
                &cfg.cliff_states,
                student_gpu_eval.as_mut(),
                eval_cpu_net.as_ref(),
                &cfg.out_dir.join("cliff_metrics.json"),
            )?
        {
            println!("  Student {}", format_cliff_summary(&cliff_sum));
        }
    }

    let best_student_eval = finalize_student_best_and_export(
        data,
        &cfg.out_dir,
        cfg.student_arch,
        cfg.export_pukey.as_deref(),
        cfg.rounds,
        total_stalled,
        best_summary,
    )?;

    Ok(StudentDistillReport {
        teacher_eval,
        best_student_eval,
        initial_actor_kl: initial_actor_kl.unwrap_or(0.0),
        final_actor_kl,
        initial_critic_loss: initial_critic_loss.unwrap_or(0.0),
        final_critic_loss,
        final_top1_agree,
        dataset_size: dataset.len(),
    })
}

fn finalize_student_best_and_export(
    data: &GameData,
    out_dir: &Path,
    student_arch: ModelArch,
    export_pukey: Option<&Path>,
    rounds: usize,
    total_stalled: usize,
    best_summary: Option<EvalSummary>,
) -> Result<EvalSummary> {
    let Some(best_student_eval) = best_summary else {
        anyhow::bail!(
            "student distillation produced 0 completed evaluation episodes across {rounds} round(s) (stalled={total_stalled}); no best checkpoint was selected or exported"
        );
    };
    if let Some(pukey_path) = export_pukey {
        let best_student = PolicyValueNet::load_from_path(
            &out_dir.join("best.ot"),
            Device::Cpu,
            Some(student_arch),
        )?;
        let (bytes, max_diff) = crate::export_and_verify_pukey(data, &best_student, pukey_path)?;
        println!(
            "Exported best Student {} ({bytes} bytes), verified roundtrip parity max_diff={max_diff:.3e}",
            pukey_path.display()
        );
    }
    Ok(best_student_eval)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestTempDir(PathBuf);

    impl TestTempDir {
        fn new(label: &str) -> Self {
            let pid = std::process::id();
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("pukey_s3_student_{label}_{pid}_{seq}"));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn base_test_cfg(
        teacher_path: PathBuf,
        out_dir: PathBuf,
        device: Device,
    ) -> StudentDistillConfig {
        StudentDistillConfig {
            teacher_path,
            student_arch: ModelArch::STUDENT_256,
            resume_student: None,
            rounds: 1,
            episodes: 2,
            epochs: 2,
            batch_size: 32,
            device,
            lr: 3e-3,
            eval_episodes: 2,
            seed: 42_000,
            out_dir,
            snapshot_bank_path: None,
            cliff_states: Vec::new(),
            export_pukey: None,
        }
    }

    fn sharpen_teacher_for_test(teacher: &PolicyValueNet) {
        tch::no_grad(|| {
            for (name, mut t) in teacher
                .actor_vs
                .variables()
                .into_iter()
                .chain(teacher.critic_vs.variables())
            {
                if !name.contains("trunk") {
                    let _ = t.g_mul_scalar_(25.0);
                }
            }
        });
    }

    #[test]
    fn soft_bce_zero_logit_gradient_matches_half_minus_target() {
        for &(target, expected_grad) in &[(0.5f32, 0.0f32), (0.25f32, 0.25f32)] {
            let logits = Tensor::from_slice(&[0.0f32]).set_requires_grad(true);
            let tgt = Tensor::from_slice(&[target]);
            let loss = bce_with_logits_mean(&logits, &tgt);
            loss.backward();
            let grad = f32::try_from(&logits.grad()).unwrap();
            assert!(
                (grad - expected_grad).abs() < 1e-6,
                "target={target}: expected grad {expected_grad}, got {grad}"
            );
        }
    }

    #[test]
    fn row_weighted_endpoint_metrics_distinguish_pre_post_and_weight_tails() {
        // (b) 33 rows with mb = 32 (32x 1.0 + 1x 0.0) -> 32.0 / 33.0, not unweighted 0.5.
        let weighted = weighted_mean_from_sums(1.0 * 32.0 + 0.0 * 1.0, 33);
        assert!(
            (weighted - (32.0 / 33.0)).abs() < 1e-9,
            "expected row-weighted mean 32/33, got {weighted}"
        );

        // Also check eval_distill_dataset_metrics across 33 non-uniform rows with mb=32 vs mb=64.
        tch::manual_seed(909);
        let stu = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let n = 33usize;
        let obs_t = Tensor::randn([n as i64, OBS_DIM as i64], (Kind::Float, Device::Cpu));
        let mut mask_vec = vec![false; n * NUM_ACTIONS];
        let mut pi_vec = vec![0.0f32; n * NUM_ACTIONS];
        for r in 0..n {
            for a in 0..4 {
                mask_vec[r * NUM_ACTIONS + a] = true;
                pi_vec[r * NUM_ACTIONS + a] = if r < 32 {
                    if a == 0 { 0.7 } else { 0.1 }
                } else if a == 3 {
                    0.7
                } else {
                    0.1
                };
            }
        }
        let mask_t = Tensor::from_slice(&mask_vec).view([n as i64, NUM_ACTIONS as i64]);
        let pi_t = Tensor::from_slice(&pi_vec).view([n as i64, NUM_ACTIONS as i64]);
        let vp_t = Tensor::randn([n as i64, NUM_VALUE_BINS], (Kind::Float, Device::Cpu))
            .softmax(-1, Kind::Float);
        let pr_t = Tensor::full([n as i64], 0.6, (Kind::Float, Device::Cpu));
        let pc_t = Tensor::full([n as i64], 0.4, (Kind::Float, Device::Cpu));
        let pnd_t = Tensor::full([n as i64], 0.2, (Kind::Float, Device::Cpu));
        let dec_idx: Vec<i64> = (0..n as i64).collect();
        let (kl_32, top1_32, crit_32) = eval_distill_dataset_metrics(
            &stu, &obs_t, &mask_t, &pi_t, &vp_t, &pr_t, &pc_t, &pnd_t, &dec_idx, 32,
        );
        let (kl_64, top1_64, crit_64) = eval_distill_dataset_metrics(
            &stu, &obs_t, &mask_t, &pi_t, &vp_t, &pr_t, &pc_t, &pnd_t, &dec_idx, 64,
        );
        assert!((kl_32 - kl_64).abs() < 1e-6);
        assert!((top1_32 - top1_64).abs() < 1e-9);
        assert!((crit_32 - crit_64).abs() < 1e-6);

        // (a) Single round, single epoch with non-multiple batch_size produces distinct pre/post.
        let data = GameData::load_default().unwrap();
        let tmp = TestTempDir::new("pre_post_1ep");
        let teacher_path = tmp.path().join("teacher.ot");
        let out_dir = tmp.path().join("out");
        tch::manual_seed(910);
        let teacher = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::TEACHER_512);
        sharpen_teacher_for_test(&teacher);
        teacher.save(&teacher_path).unwrap();

        let mut cfg = base_test_cfg(teacher_path, out_dir, Device::Cpu);
        cfg.rounds = 1;
        cfg.episodes = 2;
        cfg.epochs = 1;
        cfg.batch_size = 7;
        cfg.lr = 1e-3;
        cfg.eval_episodes = 2;

        let report = run_student_distillation_with_teacher(&data, &cfg, &teacher).unwrap();
        assert!(report.initial_actor_kl.is_finite());
        assert!(report.final_actor_kl.is_finite());
        assert!(report.initial_critic_loss.is_finite());
        assert!(report.final_critic_loss.is_finite());
        assert!(
            report.final_actor_kl < report.initial_actor_kl,
            "1-epoch actor KL should strictly decrease: init={}, final={}",
            report.initial_actor_kl,
            report.final_actor_kl
        );
        assert!(
            report.final_critic_loss < report.initial_critic_loss,
            "1-epoch critic loss should strictly decrease: init={}, final={}",
            report.initial_critic_loss,
            report.final_critic_loss
        );
    }

    #[test]
    fn teacher_512_to_student_256_stationary_loss_decreases() {
        let data = GameData::load_default().unwrap();
        let tmp = TestTempDir::new("loss_decreases");
        let teacher_path = tmp.path().join("teacher.ot");
        let out_dir = tmp.path().join("out");

        tch::manual_seed(111);
        let teacher = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::TEACHER_512);
        sharpen_teacher_for_test(&teacher);
        teacher.save(&teacher_path).unwrap();
        let teacher_bytes = std::fs::read(&teacher_path).unwrap();
        let snap_vars: Vec<(String, Tensor)> = tch::no_grad(|| {
            teacher
                .actor_vs
                .variables()
                .into_iter()
                .chain(teacher.critic_vs.variables())
                .map(|(k, v)| (k, v.copy()))
                .collect()
        });

        let mut cfg = base_test_cfg(teacher_path.clone(), out_dir, Device::Cpu);
        cfg.rounds = 1;
        cfg.episodes = 2;
        cfg.epochs = 6;
        cfg.batch_size = 32;
        cfg.lr = 3e-3;
        cfg.eval_episodes = 2;

        let report = run_student_distillation_with_teacher(&data, &cfg, &teacher).unwrap();
        assert!(report.initial_actor_kl.is_finite());
        assert!(report.final_actor_kl.is_finite());
        assert!(
            report.final_actor_kl < report.initial_actor_kl,
            "expected actor KL to decrease: init={}, final={}",
            report.initial_actor_kl,
            report.final_actor_kl
        );
        assert!(
            report.final_critic_loss < report.initial_critic_loss,
            "expected critic loss to decrease: init={}, final={}",
            report.initial_critic_loss,
            report.final_critic_loss
        );
        assert!(report.final_top1_agree > 0.0);

        // Verify live in-memory teacher variables did not change at all.
        let live_map: std::collections::HashMap<String, Tensor> = teacher
            .actor_vs
            .variables()
            .into_iter()
            .chain(teacher.critic_vs.variables())
            .collect();
        assert_eq!(live_map.len(), snap_vars.len());
        for (name, snap) in snap_vars {
            let cur = live_map.get(&name).expect("missing live teacher tensor");
            assert!(cur.equal(&snap), "live teacher tensor {name} mutated");
        }
        assert_eq!(std::fs::read(&teacher_path).unwrap(), teacher_bytes);
    }

    #[test]
    fn teacher_512_to_student_256_dagger_and_pukey_export_smoke() {
        let data = GameData::load_default().unwrap();
        let tmp = TestTempDir::new("dagger_pukey");
        let teacher_path = tmp.path().join("teacher.ot");
        let out_dir = tmp.path().join("out");
        let bank_path = tmp.path().join("snapshot_bank.jsonl");
        let pukey_path = tmp.path().join("student.pukey");

        tch::manual_seed(222);
        let teacher = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::TEACHER_512);
        teacher.save(&teacher_path).unwrap();

        let cliff_states = generate_explore_random(&data, 2, 123);
        assert_eq!(cliff_states.len(), 2);

        let mut bank = SnapshotBank::new();
        for st in generate_explore_random(&data, 4, 456) {
            bank.push_explore(st);
        }
        bank.save_jsonl(&bank_path).unwrap();

        let mut cfg = base_test_cfg(teacher_path, out_dir.clone(), Device::Cpu);
        cfg.rounds = 2;
        cfg.episodes = 2;
        cfg.epochs = 2;
        cfg.batch_size = 32;
        cfg.eval_episodes = 2;
        cfg.snapshot_bank_path = Some(bank_path);
        cfg.cliff_states = cliff_states;
        cfg.export_pukey = Some(pukey_path.clone());

        let report = run_student_distillation(&data, &cfg).unwrap();
        assert!(report.initial_actor_kl.is_finite());
        assert!(report.final_actor_kl.is_finite());
        assert!(report.initial_critic_loss.is_finite());
        assert!(report.final_critic_loss.is_finite());
        assert!(report.final_top1_agree.is_finite());
        assert!(report.dataset_size > 0);

        for file in [
            "teacher_metrics.json",
            "teacher_cliff_metrics.json",
            "best.ot",
            "latest.ot",
            "best_metrics.json",
            "cliff_metrics.json",
        ] {
            assert!(
                out_dir.join(file).exists(),
                "expected output file {} to exist",
                out_dir.join(file).display()
            );
        }
        assert!(pukey_path.exists());

        let reloaded_ot =
            PolicyValueNet::load_from_path(&out_dir.join("best.ot"), Device::Cpu, None).unwrap();
        assert_eq!(reloaded_ot.arch(), ModelArch::STUDENT_256);

        let reloaded_pukey = CpuNet::load_pukey(&pukey_path).unwrap();
        assert_eq!(reloaded_pukey.arch(), ModelArch::STUDENT_256);
    }

    #[test]
    fn distill_student_rejects_invalid_config() {
        let data = GameData::load_default().unwrap();
        let tmp = TestTempDir::new("invalid_cfg");
        let teacher_path = tmp.path().join("teacher.ot");
        let out_dir = tmp.path().join("out");

        tch::manual_seed(404);
        let valid_teacher = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        valid_teacher.save(&teacher_path).unwrap();
        let teacher_bytes = std::fs::read(&teacher_path).unwrap();

        let base = base_test_cfg(teacher_path, out_dir.clone(), Device::Cpu);
        let expect_err_contains = |cfg: &StudentDistillConfig, substr: &str| {
            let err = run_student_distillation(&data, cfg).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains(substr),
                "expected error containing {substr:?}, got: {msg}"
            );
        };

        let mut c = base.clone();
        c.rounds = 0;
        expect_err_contains(&c, "rounds");

        let mut c = base.clone();
        c.episodes = 0;
        expect_err_contains(&c, "episodes");

        let mut c = base.clone();
        c.epochs = 0;
        expect_err_contains(&c, "epochs");

        let mut c = base.clone();
        c.batch_size = 1;
        expect_err_contains(&c, "batch_size");

        for bad_lr in [0.0, -1e-3, f64::NAN, f64::INFINITY] {
            let mut c = base.clone();
            c.lr = bad_lr;
            expect_err_contains(&c, "lr");
        }

        let mut c = base.clone();
        c.eval_episodes = 0;
        expect_err_contains(&c, "eval_episodes");

        let mut c = base.clone();
        c.student_arch = ModelArch {
            hidden_dim: 0,
            ..ModelArch::STUDENT_256
        };
        expect_err_contains(&c, "ModelArch");

        // Overlapping export_pukey before out_dir exists must fail without creating out_dir.
        let mut c = base.clone();
        c.export_pukey = Some(out_dir.join("best.ot"));
        expect_err_contains(&c, "overlap");
        assert!(!out_dir.exists());

        // Overlapping teacher_path / snapshot_bank_path against existing output files must not touch disk.
        std::fs::create_dir_all(&out_dir).unwrap();
        let best_ot = out_dir.join("best.ot");
        let latest_ot = out_dir.join("latest.ot");
        std::fs::write(&best_ot, &teacher_bytes).unwrap();
        std::fs::write(&latest_ot, &teacher_bytes).unwrap();

        for bad_teacher in [
            best_ot.clone(),
            latest_ot.clone(),
            tmp.path().join("out/../out/best.ot"),
        ] {
            let mut c = base.clone();
            c.teacher_path = bad_teacher;
            expect_err_contains(&c, "overlap");
            assert_eq!(std::fs::read(&best_ot).unwrap(), teacher_bytes);
            assert_eq!(std::fs::read(&latest_ot).unwrap(), teacher_bytes);
        }

        let mut c = base.clone();
        c.snapshot_bank_path = Some(out_dir.join("teacher_metrics.json"));
        expect_err_contains(&c, "overlap");

        // Track A validation seed overlaps and overflow.
        let mut c = base.clone();
        c.seed = STUDENT_DISTILL_VAL_SEED;
        expect_err_contains(&c, "overlap");

        let mut c = base.clone();
        c.seed = STUDENT_DISTILL_VAL_SEED - ROUND_SEED_STRIDE;
        c.rounds = 2;
        expect_err_contains(&c, "overlap");

        let mut c = base.clone();
        c.seed = u64::MAX;
        expect_err_contains(&c, "overflow");

        // Valid adjacent boundary seeds (left and right of Track A validation range).
        let mut c = base.clone();
        c.seed = STUDENT_DISTILL_VAL_SEED - 2;
        c.episodes = 2;
        c.rounds = 1;
        c.eval_episodes = 2;
        validate_config(&c).unwrap();

        let mut c = base;
        c.seed = STUDENT_DISTILL_VAL_SEED + 2;
        c.episodes = 2;
        c.rounds = 1;
        c.eval_episodes = 2;
        validate_config(&c).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn distill_student_rejects_symlink_parent_overlap() {
        let data = GameData::load_default().unwrap();
        let tmp = TestTempDir::new("symlink_overlap");
        let real_dir = tmp.path().join("real_dir");
        let real_sub = real_dir.join("sub");
        let alias_dir = tmp.path().join("alias_dir");
        std::fs::create_dir_all(&real_sub).unwrap();
        std::fs::create_dir_all(&alias_dir).unwrap();

        let real_latest = real_dir.join("latest.ot");
        tch::manual_seed(405);
        let valid_teacher = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        valid_teacher.save(&real_latest).unwrap();
        let orig_bytes = std::fs::read(&real_latest).unwrap();

        let link_path = alias_dir.join("link");
        std::os::unix::fs::symlink(&real_sub, &link_path).unwrap();

        let expect_overlap = |teacher_path: PathBuf, out_dir: PathBuf| {
            let cfg = base_test_cfg(teacher_path, out_dir, Device::Cpu);
            let err = run_student_distillation(&data, &cfg).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("overlap"),
                "expected overlap error, got: {msg}"
            );
            assert_eq!(std::fs::read(&real_latest).unwrap(), orig_bytes);
        };

        expect_overlap(real_latest.clone(), link_path.join(".."));
        expect_overlap(link_path.join("..").join("latest.ot"), real_dir.clone());
    }

    #[test]
    fn distill_student_cuda_graph_matches_eager() {
        if !pukey_cuda::is_available() {
            return;
        }
        let tmp = TestTempDir::new("cuda_graph");
        let init_path = tmp.path().join("init.ot");
        let dev = Device::Cuda(0);

        tch::manual_seed(333);
        let init_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        init_net.save(&init_path).unwrap();

        let stu_eager =
            PolicyValueNet::load_from_path(&init_path, dev, Some(ModelArch::STUDENT_256)).unwrap();
        let stu_graph =
            PolicyValueNet::load_from_path(&init_path, dev, Some(ModelArch::STUDENT_256)).unwrap();

        type VarSnap = Vec<(String, Tensor)>;
        let snap_vars = |net: &PolicyValueNet| -> (VarSnap, VarSnap) {
            tch::no_grad(|| {
                let mut act: VarSnap = net
                    .actor_vs
                    .variables()
                    .into_iter()
                    .map(|(k, v)| (k, v.to_device(Device::Cpu).copy()))
                    .collect();
                let mut crit: VarSnap = net
                    .critic_vs
                    .variables()
                    .into_iter()
                    .map(|(k, v)| (k, v.to_device(Device::Cpu).copy()))
                    .collect();
                act.sort_by(|a, b| a.0.cmp(&b.0));
                crit.sort_by(|a, b| a.0.cmp(&b.0));
                (act, crit)
            })
        };
        let (init_act, init_crit) = snap_vars(&stu_graph);

        let mut eager_act_opt = FlatAdamW::new(&stu_eager.actor_vs, 1.0e-4);
        let mut eager_crit_opt = FlatAdamW::new(&stu_eager.critic_vs, 1.0e-4);
        let mut graph_act_opt = FlatAdamW::new(&stu_graph.actor_vs, 1.0e-4);
        let mut graph_crit_opt = FlatAdamW::new(&stu_graph.critic_vs, 1.0e-4);

        let mb = 16usize;
        let mut graphs = StudentDistillCudaGraphs::capture(
            0,
            mb as i64,
            &stu_graph,
            &mut graph_act_opt,
            &mut graph_crit_opt,
        );

        let n = 37usize;
        tch::manual_seed(777);
        let obs_t =
            Tensor::randn([n as i64, OBS_DIM as i64], (Kind::Float, Device::Cpu)).to_device(dev);
        let mut mask_vec = vec![false; n * NUM_ACTIONS];
        let mut pi_vec = vec![0.0f32; n * NUM_ACTIONS];
        for r in 0..n {
            let mut sum = 0.0f32;
            for k in 0..4 {
                let a = (r + k * 7) % NUM_ACTIONS;
                mask_vec[r * NUM_ACTIONS + a] = true;
                let w = (k + 1) as f32;
                pi_vec[r * NUM_ACTIONS + a] = w;
                sum += w;
            }
            for k in 0..4 {
                let a = (r + k * 7) % NUM_ACTIONS;
                pi_vec[r * NUM_ACTIONS + a] /= sum;
            }
        }
        let mask_t = Tensor::from_slice(&mask_vec)
            .view([n as i64, NUM_ACTIONS as i64])
            .to_device(dev);
        let pi_t = Tensor::from_slice(&pi_vec)
            .view([n as i64, NUM_ACTIONS as i64])
            .to_device(dev);
        let vp_t = Tensor::randn([n as i64, NUM_VALUE_BINS], (Kind::Float, Device::Cpu))
            .softmax(-1, Kind::Float)
            .to_device(dev);
        let pr_vec: Vec<f32> = (0..n).map(|i| 0.1 + 0.8 * ((i % 7) as f32 / 6.0)).collect();
        let pc_vec: Vec<f32> = (0..n)
            .map(|i| 0.15 + 0.7 * (((i + 2) % 5) as f32 / 4.0))
            .collect();
        let pnd_vec: Vec<f32> = (0..n)
            .map(|i| 0.2 + 0.6 * (((i + 4) % 9) as f32 / 8.0))
            .collect();
        let pr_t = Tensor::from_slice(&pr_vec).to_device(dev);
        let pc_t = Tensor::from_slice(&pc_vec).to_device(dev);
        let pnd_t = Tensor::from_slice(&pnd_vec).to_device(dev);

        let indices: Vec<i64> = (0..n as i64).collect();
        let mut eager_metrics = Vec::new();
        let mut graph_metrics = Vec::new();
        for &lr in &[1e-3f64, 7e-4f64] {
            let (e_kl, e_top1) = train_actor_epoch(
                &stu_eager,
                &mut eager_act_opt,
                None,
                &obs_t,
                &mask_t,
                &pi_t,
                &indices,
                mb,
                lr,
            );
            let e_crit = train_critic_epoch(
                &stu_eager,
                &mut eager_crit_opt,
                None,
                &obs_t,
                &vp_t,
                &pr_t,
                &pc_t,
                &pnd_t,
                &indices,
                mb,
                lr,
                true,
            );
            eager_metrics.push((e_kl, e_top1, e_crit));

            let (g_kl, g_top1) = train_actor_epoch(
                &stu_graph,
                &mut graph_act_opt,
                Some(&mut graphs),
                &obs_t,
                &mask_t,
                &pi_t,
                &indices,
                mb,
                lr,
            );
            let g_crit = train_critic_epoch(
                &stu_graph,
                &mut graph_crit_opt,
                Some(&mut graphs),
                &obs_t,
                &vp_t,
                &pr_t,
                &pc_t,
                &pnd_t,
                &indices,
                mb,
                lr,
                true,
            );
            graph_metrics.push((g_kl, g_top1, g_crit));
        }

        for (ep, (&(e_kl, e_top1, e_crit), &(g_kl, g_top1, g_crit))) in
            eager_metrics.iter().zip(graph_metrics.iter()).enumerate()
        {
            assert!(
                e_kl.is_finite() && g_kl.is_finite(),
                "epoch {ep} non-finite actor KL: eager={e_kl}, graph={g_kl}"
            );
            assert!(
                e_top1.is_finite() && g_top1.is_finite(),
                "epoch {ep} non-finite actor top1: eager={e_top1}, graph={g_top1}"
            );
            assert!(
                e_crit.is_finite() && g_crit.is_finite(),
                "epoch {ep} non-finite critic loss: eager={e_crit}, graph={g_crit}"
            );
            assert!(
                (e_kl - g_kl).abs() < 1e-4,
                "epoch {ep} actor KL mismatch: eager={e_kl}, graph={g_kl}"
            );
            assert!(
                (e_top1 - g_top1).abs() < 1e-4,
                "epoch {ep} actor top1 mismatch: eager={e_top1}, graph={g_top1}"
            );
            assert!(
                (e_crit - g_crit).abs() < 5e-3,
                "epoch {ep} critic loss mismatch: eager={e_crit}, graph={g_crit}"
            );
        }

        let max_abs_delta = |a: &[(String, Tensor)], b: &[(String, Tensor)]| -> f64 {
            assert_eq!(a.len(), b.len());
            let mut m = 0.0f64;
            for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                assert_eq!(ka, kb);
                assert!(
                    bool::try_from(&va.isfinite().all()).unwrap(),
                    "non-finite tensor {ka} (a)"
                );
                assert!(
                    bool::try_from(&vb.isfinite().all()).unwrap(),
                    "non-finite tensor {kb} (b)"
                );
                let d = f64::try_from(&(va - vb).abs().max()).unwrap();
                assert!(d.is_finite(), "non-finite max diff for {ka}");
                m = m.max(d);
            }
            m
        };

        let (eager_act, eager_crit) = snap_vars(&stu_eager);
        let (graph_act, graph_crit) = snap_vars(&stu_graph);

        let moved_act = max_abs_delta(&init_act, &graph_act);
        let moved_crit = max_abs_delta(&init_crit, &graph_crit);
        assert!(
            moved_act > 1e-5,
            "graph actor weights barely moved: {moved_act}"
        );
        assert!(
            moved_crit > 1e-5,
            "graph critic weights barely moved: {moved_crit}"
        );

        let diff_act = max_abs_delta(&eager_act, &graph_act);
        let diff_crit = max_abs_delta(&eager_crit, &graph_crit);
        assert!(
            diff_act < 1e-4,
            "actor eager vs graph weight diff too large: {diff_act}"
        );
        assert!(
            diff_crit < 5e-3,
            "critic eager vs graph weight diff too large: {diff_crit}"
        );
    }

    #[test]
    fn subsample_collected_states_bounds_size_and_prioritizes_early_rounds() {
        let mut src = CollectedStates::default();
        let mut obs = [0.0f32; OBS_DIM];
        let mask = [true; NUM_ACTIONS];
        // R5: 40 rows, R18: 80 rows, R60: 200 rows -> 320 rows total
        let spec = [(5u8, 40usize), (18u8, 80usize), (60u8, 200usize)];
        let mut seq = 0usize;
        for &(r, cnt) in &spec {
            for _ in 0..cnt {
                obs[0] = seq as f32;
                src.push(&obs, &mask, seq.is_multiple_of(2), r, false);
                seq += 1;
            }
        }
        assert_eq!(src.len(), 320);

        // Lossless passthrough when len <= cap (no dropped rows, exact set preservation).
        let mut rng_full = Rng::new(101);
        let passthrough = subsample_collected_states(&src, 500, &mut rng_full);
        assert_eq!(passthrough.len(), 320);
        let mut seen_full = std::collections::HashSet::new();
        for i in 0..passthrough.len() {
            let id = passthrough.obs[i * OBS_DIM].round() as usize;
            assert!(seen_full.insert(id), "duplicate row {id} in passthrough");
        }
        assert_eq!(seen_full.len(), 320);

        // Subsample to cap=120: weights are 3 : 2 : 1 (R5 wants 60 -> clamped to 40,
        // remaining 80 distributed 2:1 between R18 (~53) and R60 (~27)).
        let mut rng_sub = Rng::new(202);
        let sub = subsample_collected_states(&src, 120, &mut rng_sub);
        assert_eq!(sub.len(), 120);
        let mut seen_sub = std::collections::HashSet::new();
        let mut c5 = 0usize;
        let mut c18 = 0usize;
        let mut c60 = 0usize;
        for i in 0..sub.len() {
            let id = sub.obs[i * OBS_DIM].round() as usize;
            assert!(seen_sub.insert(id), "duplicate row {id} in subsample");
            match sub.round[i] {
                5 => c5 += 1,
                18 => c18 += 1,
                60 => c60 += 1,
                other => panic!("unexpected round {other}"),
            }
        }
        assert_eq!(c5, 40, "saturated early R5 bucket should keep all 40");
        assert!(
            (c18 as isize - 53).abs() <= 1,
            "expected R18 ~53 after water-filling, got {c18}"
        );
        assert!(
            (c60 as isize - 27).abs() <= 1,
            "expected R60 ~27 after water-filling, got {c60}"
        );
    }

    #[test]
    fn build_round_stratified_indices_prioritizes_early_rounds() {
        let mut pairs = Vec::new();
        for i in 0..50i64 {
            pairs.push((i, 5u8));
            pairs.push((100 + i, 18u8));
            pairs.push((200 + i, 60u8));
            pairs.push((300 + i, 85u8));
        }
        let mut rng = Rng::new(888);
        let idxs = build_round_stratified_indices(&pairs, &mut rng);
        let mut counts = [0usize; 4];
        for gidx in idxs {
            counts[(gidx / 100) as usize] += 1;
        }
        assert_eq!(counts, [150, 100, 50, 50]);
    }

    #[test]
    fn finalize_student_best_rejects_all_stalled_without_exporting_stale_best() {
        let data = GameData::load_default().unwrap();
        let tmp = TestTempDir::new("all_stalled");
        let stale_best = tmp.path().join("best.ot");
        let export_path = tmp.path().join("student.pukey");
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        net.save(&stale_best).unwrap();

        let err_no_export = finalize_student_best_and_export(
            &data,
            tmp.path(),
            ModelArch::STUDENT_256,
            None,
            2,
            4,
            None,
        )
        .expect_err("expected error when 0 completed episodes");
        assert!(err_no_export.to_string().contains("stalled=4"));

        let err_with_export = finalize_student_best_and_export(
            &data,
            tmp.path(),
            ModelArch::STUDENT_256,
            Some(&export_path),
            2,
            4,
            None,
        )
        .expect_err("expected error before touching stale best.ot");
        assert!(err_with_export.to_string().contains("0 completed"));
        assert!(!export_path.exists());

        // Round 1 stalled (episodes=0), round 2 valid (episodes=2): selects round 2 and exports.
        let r1 = EvalSummary {
            agent: "policy".to_string(),
            episodes: 0,
            stalled: 2,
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
        let r2 = EvalSummary {
            episodes: 2,
            stalled: 0,
            mean_round: 5.0,
            ..r1.clone()
        };
        let mut best: Option<EvalSummary> = None;
        assert!(!(r1.episodes > 0 && best.as_ref().is_none_or(|b| is_better_eval(&r1, b))));
        if r2.episodes > 0 && best.as_ref().is_none_or(|b| is_better_eval(&r2, b)) {
            best = Some(r2.clone());
            net.save(&stale_best).unwrap();
        }
        let chosen = finalize_student_best_and_export(
            &data,
            tmp.path(),
            ModelArch::STUDENT_256,
            Some(&export_path),
            2,
            2,
            best,
        )
        .unwrap();
        assert_eq!(chosen.episodes, 2);
        assert_eq!(chosen.mean_round, 5.0);
        assert!(export_path.exists());
    }
}
