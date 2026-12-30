use anyhow::{Context, Result};
use pukey_cuda::{CudaEvent, CudaGraph, GraphPool, PinnedBoolBuf, PinnedF32Buf};
use pukey_engine::search::{TreeSearch, WaveBatch, is_toast_action};
use pukey_engine::{INV_MAX_ROUNDS, Val5};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::eval::{
    AgentMode, EvalSummary, MAX_EPISODE_STEPS_SAFETY, eval_cliff_with_evaluator,
    eval_search_with_evaluator, format_cliff_summary, is_better_eval, is_valid_eval,
    sole_equiv_class_action,
};
use crate::gpu_eval::{CaptureMode, GpuEvalServer, WaveEvaluator};
use crate::model::{PolicyValueNet, bce_with_logits_unreduced, cpu_net_from_model};
use crate::optim::{EmaSwapGuard, FlatAdamW};

const ACTOR_WD: f64 = 0.0;
const CRITIC_WD: f64 = 1.0e-2;
const GRAD_CLIP_NORM: f64 = 0.5;
const SELF_PLAY_CONCURRENCY: usize = 1024;
const PAR_GROUP_THRESHOLD: usize = 24;
const MAX_STEPS_PER_EPOCH: usize = 512;
const NUM_DECISION_PHASES: usize = 6;
const CRITIC_LABEL_SMOOTH: f64 = 1.0e-4;
const CRITIC_TOAST_SCALE: f64 = 1.0 / 40.0;

#[inline]
fn phase_index(phase: Phase) -> u8 {
    match phase {
        Phase::BoardReroll => 0,
        Phase::TrickPhase => 1,
        Phase::SelectGlass => 2,
        Phase::DiscardExcess => 3,
        Phase::FamRuleSuggest => 4,
        Phase::SoulShop => 5,
        Phase::Terminal { .. } => 0,
    }
}

#[derive(Clone)]
pub struct TrainConfig {
    pub iters: usize,
    pub episodes_per_iter: usize,
    pub sims: usize,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub device: Device,
    pub lr_actor: f64,
    pub lr_critic: f64,
    pub eval_every: usize,
    pub eval_episodes: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
    pub cliff_states: Vec<ChallengeState>,
}

#[derive(Clone)]
pub(crate) struct ActorSample {
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    target_pi: [f32; NUM_ACTIONS],
    phase: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct CriticSample {
    pub(crate) obs: [f32; OBS_DIM],
    pub(crate) y_c: f32,
    pub(crate) y_n: f32,
    pub(crate) y_r: f32,
    pub(crate) y_w: f32,
    pub(crate) y_t: f32,
    pub(crate) phase: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct CriticTraceStep {
    pub(crate) obs: [f32; OBS_DIM],
    pub(crate) phase: u8,
    pub(crate) busts_so_far: u16,
    pub(crate) toast_d: f32,
    pub(crate) round_cleared: bool,
    pub(crate) player_busted: bool,
    pub(crate) done: bool,
    pub(crate) cleared: bool,
    pub(crate) clean_mc: bool,
}

#[derive(Default)]
struct CollectedBatch {
    actor_samples: Vec<ActorSample>,
    critic_samples: Vec<CriticSample>,
    episodes: usize,
    clears: usize,
    no_deaths: usize,
    incomplete: usize,
    turn80_entries: usize,
    round_sum: usize,
    toasts_sum: usize,
    y_c_pos: usize,
    y_n_cond: usize,
    waves: usize,
    total_crit_rows: usize,
    total_act_rows: usize,
    pa_secs: f64,
    sub_secs: f64,
    wait_secs: f64,
    tail_waves: usize,
}

impl CollectedBatch {
    fn merge(&mut self, mut other: Self) {
        self.actor_samples.append(&mut other.actor_samples);
        self.critic_samples.append(&mut other.critic_samples);
        self.episodes += other.episodes;
        self.clears += other.clears;
        self.no_deaths += other.no_deaths;
        self.incomplete += other.incomplete;
        self.turn80_entries += other.turn80_entries;
        self.round_sum += other.round_sum;
        self.toasts_sum += other.toasts_sum;
        self.y_c_pos += other.y_c_pos;
        self.y_n_cond += other.y_n_cond;
        self.waves += other.waves;
        self.total_crit_rows += other.total_crit_rows;
        self.total_act_rows += other.total_act_rows;
        self.pa_secs += other.pa_secs;
        self.sub_secs += other.sub_secs;
        self.wait_secs += other.wait_secs;
        self.tail_waves += other.tail_waves;
    }
}

/// Computes exact undiscounted reverse-pass MC targets `(Y_C, Y_N, Y_R, Y_W, Y_T)` matching the
/// Bellman `Val5` recursion, emitting samples strictly for clean (`g = 0`) steps.
pub(crate) fn compute_episode_mc_targets(
    trace: &[CriticTraceStep],
    final_cleared: bool,
    final_busts: u16,
    out: &mut Vec<CriticSample>,
) -> (usize, usize) {
    let mut next_won = false;
    let mut next_rem_toasts = 0.0f32;
    let mut next_rem_rounds = 0.0f32;
    let mut y_c_pos = 0usize;
    let mut y_n_cond = 0usize;
    let y_c = if final_cleared { 1.0f32 } else { 0.0f32 };

    for s in trace.iter().rev() {
        let (y_w, y_t) = if s.cleared || s.round_cleared {
            next_won = true;
            next_rem_toasts = s.toast_d;
            next_rem_rounds = (next_rem_rounds + INV_MAX_ROUNDS).min(1.0);
            (1.0f32, s.toast_d)
        } else if s.player_busted || s.done {
            next_won = false;
            next_rem_toasts = 0.0;
            (0.0f32, 0.0f32)
        } else if next_won {
            next_rem_toasts += s.toast_d;
            (1.0f32, next_rem_toasts)
        } else {
            (0.0f32, 0.0f32)
        };
        if s.clean_mc {
            let y_n = if final_cleared && final_busts == s.busts_so_far {
                1.0f32
            } else {
                0.0f32
            };
            if final_cleared {
                y_c_pos += 1;
                if y_n > 0.5 {
                    y_n_cond += 1;
                }
            }
            out.push(CriticSample {
                obs: s.obs,
                y_c,
                y_n,
                y_r: next_rem_rounds,
                y_w,
                y_t,
                phase: s.phase,
            });
        }
    }
    (y_c_pos, y_n_cond)
}

/// Weighted FP32 Actor cross-entropy loss against clean `g = 0` `pi_imp`.
pub(crate) fn masked_actor_loss(
    log_probs: &Tensor,
    target_pi: &Tensor,
    weights: &Tensor,
) -> Tensor {
    let lp = log_probs.to_kind(Kind::Float);
    let pi = target_pi.to_kind(Kind::Float);
    let w = weights.to_kind(Kind::Float);
    let w_sum = w.sum(Kind::Float);
    let denom = w_sum.where_scalarother(&w_sum.gt(0.0), 1.0);
    // Avoid `0.0 * (-1.0e9)` or `0.0 * (-inf)` contributions on masked actions.
    let safe_lp = lp.where_scalarother(&pi.gt(0.0), 0.0);
    let row_ce = -(pi * safe_lp).sum_dim_intlist([-1].as_slice(), false, Kind::Float);
    (row_ce * &w).sum(Kind::Float) / denom
}

/// Weighted FP32 5-head physical `Val5 = (C, N, R, W, M)` Critic loss with a single unified
/// denominator across all 5 heads, `1e-4` smoothing on `C`/`N` targets only, and unsmoothed `0/1`
/// conditional masks. Empty batches produce exact finite `0.0` loss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_critic_loss_terms(
    logits: &Tensor,
    y_c: &Tensor,
    y_n: &Tensor,
    y_r: &Tensor,
    y_w: &Tensor,
    y_t: &Tensor,
    weights: &Tensor,
) -> (Tensor, [Tensor; 5]) {
    let z = logits.to_kind(Kind::Float);
    let z_c = z.select(1, 0);
    let z_n = z.select(1, 1);
    let z_r = z.select(1, 2);
    let z_w = z.select(1, 3);
    let z_t = z.select(1, 4);
    let yc = y_c.to_kind(Kind::Float);
    let yn = y_n.to_kind(Kind::Float);
    let yr = y_r.to_kind(Kind::Float);
    let yw = y_w.to_kind(Kind::Float);
    let yt = y_t.to_kind(Kind::Float);
    let w = weights.to_kind(Kind::Float);

    let w_sum = w.sum(Kind::Float);
    let denom = w_sum.where_scalarother(&w_sum.gt(0.0), 1.0);

    let eps = CRITIC_LABEL_SMOOTH;
    let yc_s = &yc * (1.0 - 2.0 * eps) + eps;
    let yn_s = &yn * (1.0 - 2.0 * eps) + eps;

    let m_n = &w * &yc;
    let m_w = &w * (1.0 - &yn);
    let m_t = &w * &yw;

    let l_c = (bce_with_logits_unreduced(&z_c, &yc_s) * &w).sum(Kind::Float) / &denom;
    let l_n = (bce_with_logits_unreduced(&z_n, &yn_s) * &m_n).sum(Kind::Float) / &denom;
    let l_r = (bce_with_logits_unreduced(&z_r, &yr) * &w).sum(Kind::Float) / &denom;
    let l_w = (bce_with_logits_unreduced(&z_w, &yw) * &m_w).sum(Kind::Float) / &denom;
    let l_t =
        (((z_t.softplus() - &yt) * CRITIC_TOAST_SCALE).square() * &m_t).sum(Kind::Float) / denom;

    let total = &l_c + &l_n + &l_r + &l_w + &l_t;
    (total, [l_c, l_n, l_r, l_w, l_t])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn masked_critic_loss(
    logits: &Tensor,
    y_c: &Tensor,
    y_n: &Tensor,
    y_r: &Tensor,
    y_w: &Tensor,
    y_t: &Tensor,
    weights: &Tensor,
) -> Tensor {
    masked_critic_loss_terms(logits, y_c, y_n, y_r, y_w, y_t, weights).0
}

fn validate_lr(name: &str, lr: f64) -> Result<()> {
    if !lr.is_finite() || lr <= 0.0 || !(lr as f32).is_finite() || (lr as f32) <= 0.0 {
        anyhow::bail!(
            "--{name} must be finite, > 0, and representable as a positive finite f32 (got {lr})"
        );
    }
    Ok(())
}

pub(crate) fn validate_train_config(cfg: &TrainConfig) -> Result<()> {
    if cfg.iters == 0 {
        anyhow::bail!("--iters must be >= 1");
    }
    if cfg.episodes_per_iter == 0 {
        anyhow::bail!("--episodes-per-iter must be >= 1");
    }
    if cfg.sims == 0 {
        anyhow::bail!("--sims must be >= 1");
    }
    if cfg.epochs == 0 {
        anyhow::bail!("--epochs must be >= 1");
    }
    if cfg.minibatch_size == 0 {
        anyhow::bail!("--minibatch-size must be >= 1");
    }
    if cfg.eval_every == 0 {
        anyhow::bail!("--eval-every must be >= 1");
    }
    validate_lr("lr-actor", cfg.lr_actor)?;
    validate_lr("lr-critic", cfg.lr_critic)?;
    Ok(())
}

fn write_json_atomic_file<T: serde::Serialize>(path: &Path, value: &T) -> Result<()> {
    let json = serde_json::to_string_pretty(value)?;
    crate::snapshot_bank::ensure_parent_dir(path)?;
    let (tmp_path, mut file) = crate::snapshot_bank::create_unique_tmp_file(path)?;
    let write_res = (|| -> Result<()> {
        file.write_all(json.as_bytes())?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err)
            .with_context(|| format!("rename {} -> {}", tmp_path.display(), path.display()));
    }
    Ok(())
}

struct TrainEp {
    ep_idx: usize,
    st: ChallengeState,
    gumbel_rng: Option<Rng>,
    switch_round: Option<usize>,
    clean_mode: bool,
    in_turn80: bool,
    turn80_entries: usize,
    toasts: usize,
    steps: usize,
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    trace: Vec<CriticTraceStep>,
    actor_samples: Vec<ActorSample>,
    search: Option<TreeSearch>,
    search_active: bool,
    needs_apply: bool,
    local_batch: WaveBatch,
    c_off: usize,
    c_len: usize,
    a_off: usize,
    a_len: usize,
    finished: bool,
}

impl TrainEp {
    fn new(data: &GameData, ep_idx: usize, seed: u64) -> Self {
        let st = ChallengeState::new(data, seed);
        let explored = ep_idx % 2 == 1;
        let (gumbel_rng, switch_round, clean_mode) = if explored {
            let mut rng = Rng::new(seed ^ 0xd1b5_4a32_d192_ed03);
            let sr = if rng.chance_f32(0.5) {
                1 + rng.gen_range(18)
            } else {
                19 + rng.gen_range(81)
            };
            if st.round >= sr {
                (None, Some(sr), true)
            } else {
                (Some(rng), Some(sr), false)
            }
        } else {
            (None, None, true)
        };
        Self {
            ep_idx,
            st,
            gumbel_rng,
            switch_round,
            clean_mode,
            in_turn80: false,
            turn80_entries: 0,
            toasts: 0,
            steps: 0,
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            trace: Vec::with_capacity(256),
            actor_samples: Vec::with_capacity(128),
            search: None,
            search_active: false,
            needs_apply: false,
            local_batch: WaveBatch::new(),
            c_off: 0,
            c_len: 0,
            a_off: 0,
            a_len: 0,
            finished: false,
        }
    }

    fn update_mode_and_turn80(&mut self) {
        if !self.clean_mode
            && let Some(sr) = self.switch_round
            && self.st.round >= sr
        {
            self.clean_mode = true;
            self.gumbel_rng = None;
        }
        if self.st.turn_in_round >= 80 {
            if !self.in_turn80 {
                self.turn80_entries += 1;
                self.in_turn80 = true;
            }
        } else {
            self.in_turn80 = false;
        }
    }

    fn record_step(&mut self, data: &GameData, act: usize, choice_pi: Option<[f32; NUM_ACTIONS]>) {
        self.st.write_obs(data, &mut self.obs);
        self.st.legal_action_mask(data, &mut self.mask);
        let phase = phase_index(self.st.phase);
        if let Some(pi_imp) = choice_pi {
            self.actor_samples.push(ActorSample {
                obs: self.obs,
                mask: self.mask,
                target_pi: pi_imp,
                phase,
            });
        }
        let toast_d = if is_toast_action(&self.st, act) {
            self.toasts += 1;
            1.0
        } else {
            0.0
        };
        let busts_so_far = self.st.total_busts;
        debug_assert_eq!(self.clean_mode, self.gumbel_rng.is_none());
        let clean_mc = self.clean_mode;
        let res = self.st.step(data, act);
        self.steps += 1;
        self.trace.push(CriticTraceStep {
            obs: self.obs,
            phase,
            busts_so_far,
            toast_d,
            round_cleared: res.round_cleared,
            player_busted: res.player_busted,
            done: res.done,
            cleared: res.cleared,
            clean_mc,
        });
        self.update_mode_and_turn80();
        if res.done || self.steps >= MAX_EPISODE_STEPS_SAFETY {
            self.finished = true;
        }
    }

    fn fast_forward_forced(&mut self, data: &GameData) {
        while !self.finished {
            self.update_mode_and_turn80();
            if self.st.is_terminal() || self.steps >= MAX_EPISODE_STEPS_SAFETY {
                self.finished = true;
                return;
            }
            self.st.legal_action_mask(data, &mut self.mask);
            if let Some(act) = sole_equiv_class_action(data, &self.st, &self.mask) {
                self.record_step(data, act, None);
            } else {
                return;
            }
        }
    }

    fn finish_into(self, batch: &mut CollectedBatch) {
        batch.episodes += 1;
        batch.turn80_entries += self.turn80_entries;
        batch.round_sum += self.st.round;
        batch.toasts_sum += self.toasts;
        batch.actor_samples.extend(self.actor_samples);
        if self.st.is_terminal() {
            let cleared = matches!(self.st.phase, Phase::Terminal { cleared: true });
            if cleared {
                batch.clears += 1;
                if self.st.total_busts == 0 {
                    batch.no_deaths += 1;
                }
            }
            let (yc, yn) = compute_episode_mc_targets(
                &self.trace,
                cleared,
                self.st.total_busts,
                &mut batch.critic_samples,
            );
            batch.y_c_pos += yc;
            batch.y_n_cond += yn;
        } else {
            // Catastrophic safety-cap episodes never contaminate critic MC targets.
            batch.incomplete += 1;
        }
    }
}

fn validate_search_decision(res: &pukey_engine::search::SearchResult) -> Result<()> {
    if !res.root_eval.is_finite() {
        anyhow::bail!("non-finite search root_eval: {:?}", res.root_eval);
    }
    for c in &res.candidates {
        if !c.q_vec.is_finite() || !c.prob.is_finite() {
            anyhow::bail!(
                "non-finite search candidate action {}: q_vec={:?}, prob={}",
                c.action,
                c.q_vec,
                c.prob
            );
        }
    }
    if res.is_choice {
        let mut sum = 0.0f32;
        for (a, &p) in res.pi_imp.iter().enumerate() {
            if !p.is_finite() || p < 0.0 {
                anyhow::bail!("invalid search pi_imp[{a}]={p}");
            }
            sum += p;
        }
        if !sum.is_finite() || (sum - 1.0).abs() > 1.0e-3 {
            anyhow::bail!("search pi_imp sum out of bounds: {sum}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_search_cpu_checked(
    data: &GameData,
    net: &pukey_engine::cpu_infer::CpuNet,
    state: &ChallengeState,
    sims: usize,
    gumbel_rng: Option<&mut Rng>,
    batch: &mut WaveBatch,
    critic_out: &mut Vec<Val5>,
    actor_out: &mut Vec<f32>,
) -> Result<pukey_engine::search::SearchResult> {
    let mut tree = TreeSearch::new(data, state, sims, gumbel_rng);
    while !tree.is_done() {
        batch.clear();
        tree.prepare_wave(data, batch);
        if tree.is_done() {
            break;
        }
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        critic_out.resize(nc, Val5::ZERO);
        actor_out.resize(na * NUM_ACTIONS, 0.0);
        if nc > 0 {
            net.infer_batch_critic_seq(batch.critic_obs(), nc, &mut critic_out[..nc]);
            if critic_out[..nc].iter().any(|v| !v.is_finite()) {
                anyhow::bail!("non-finite critic output in CPU self-play wave");
            }
        }
        if na > 0 {
            net.infer_batch_actor_seq(
                batch.actor_obs(),
                batch.actor_masks(),
                na,
                &mut actor_out[..na * NUM_ACTIONS],
            );
            if actor_out[..na * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
                anyhow::bail!("non-finite actor output in CPU self-play wave");
            }
        }
        tree.apply_wave(data, &critic_out[..nc], &actor_out[..na * NUM_ACTIONS]);
    }
    let res = tree.finish();
    validate_search_decision(&res)?;
    Ok(res)
}

enum PendingGroup {
    Async,
    SyncOverflow,
}

fn drain_finished_eps(group: &mut Vec<TrainEp>, completed: &mut Vec<(usize, CollectedBatch)>) {
    let mut i = 0usize;
    while i < group.len() {
        if group[i].finished {
            let ep = group.swap_remove(i);
            let ep_idx = ep.ep_idx;
            let mut local = CollectedBatch::default();
            ep.finish_into(&mut local);
            completed.push((ep_idx, local));
        } else {
            i += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_and_prepare_train_group(
    data: &GameData,
    group: &mut Vec<TrainEp>,
    critic_out: &[Val5],
    actor_out: &[f32],
    next_ep: &mut usize,
    episodes: usize,
    seed_base: u64,
    sims: usize,
    target_cap: usize,
    completed: &mut Vec<(usize, CollectedBatch)>,
) -> Result<(usize, usize)> {
    if critic_out.iter().any(|v| !v.is_finite()) {
        anyhow::bail!("non-finite critic output in GPU self-play wave");
    }
    if actor_out.iter().any(|x| !x.is_finite()) {
        anyhow::bail!("non-finite actor output in GPU self-play wave");
    }
    while group.len() < target_cap && *next_ep < episodes {
        let idx = *next_ep;
        *next_ep += 1;
        group.push(TrainEp::new(data, idx, seed_base.wrapping_add(idx as u64)));
    }
    if group.is_empty() {
        return Ok((0, 0));
    }
    let step_ep = |ep: &mut TrainEp| -> Result<()> {
        if ep.needs_apply {
            ep.needs_apply = false;
            if ep.search_active {
                let c_slice = &critic_out[ep.c_off..ep.c_off + ep.c_len];
                let a_slice =
                    &actor_out[ep.a_off * NUM_ACTIONS..(ep.a_off + ep.a_len) * NUM_ACTIONS];
                let tree = ep.search.as_mut().unwrap();
                tree.apply_wave(data, c_slice, a_slice);
                if tree.is_done() {
                    let res = tree.finish_ref();
                    validate_search_decision(&res)?;
                    ep.search_active = false;
                    let pi_opt = res.is_choice.then_some(res.pi_imp);
                    ep.record_step(data, res.action, pi_opt);
                }
            }
        }
        ep.local_batch.clear();
        ep.c_len = 0;
        ep.a_len = 0;
        loop {
            if ep.finished {
                return Ok(());
            }
            if !ep.search_active {
                ep.fast_forward_forced(data);
                if ep.finished {
                    return Ok(());
                }
                if let Some(tree) = ep.search.as_mut() {
                    tree.reset(data, &ep.st, sims, ep.gumbel_rng.as_mut());
                } else {
                    ep.search = Some(TreeSearch::new(data, &ep.st, sims, ep.gumbel_rng.as_mut()));
                }
                ep.search_active = true;
            }
            let done_now = {
                let tree = ep.search.as_mut().unwrap();
                if !tree.is_done() {
                    tree.prepare_wave(data, &mut ep.local_batch);
                }
                tree.is_done()
            };
            if done_now {
                let res = ep.search.as_ref().unwrap().finish_ref();
                validate_search_decision(&res)?;
                ep.search_active = false;
                let pi_opt = res.is_choice.then_some(res.pi_imp);
                ep.record_step(data, res.action, pi_opt);
                ep.local_batch.clear();
                continue;
            }
            if ep.local_batch.critic_rows() == 0 && ep.local_batch.actor_rows() == 0 {
                let finished_now = {
                    let tree = ep.search.as_mut().unwrap();
                    tree.apply_wave(data, &[], &[]);
                    tree.is_done()
                };
                if finished_now {
                    let res = ep.search.as_ref().unwrap().finish_ref();
                    validate_search_decision(&res)?;
                    ep.search_active = false;
                    let pi_opt = res.is_choice.then_some(res.pi_imp);
                    ep.record_step(data, res.action, pi_opt);
                }
                ep.local_batch.clear();
                continue;
            }
            ep.c_len = ep.local_batch.critic_rows();
            ep.a_len = ep.local_batch.actor_rows();
            ep.needs_apply = true;
            return Ok(());
        }
    };
    if group.len() >= PAR_GROUP_THRESHOLD {
        group.par_iter_mut().try_for_each(step_ep)?;
    } else {
        for ep in group.iter_mut() {
            step_ep(ep)?;
        }
    }
    drain_finished_eps(group, completed);
    let mut total_nc = 0usize;
    let mut total_na = 0usize;
    for ep in group.iter_mut() {
        ep.c_off = total_nc;
        total_nc += ep.c_len;
        ep.a_off = total_na;
        total_na += ep.a_len;
    }
    Ok((total_nc, total_na))
}

fn submit_train_group_gpu(
    srv: &mut GpuEvalServer,
    slot: usize,
    group: &[TrainEp],
    total_nc: usize,
    total_na: usize,
    crit_buf: &mut Vec<Val5>,
    act_buf: &mut Vec<f32>,
) -> PendingGroup {
    if total_nc <= crate::gpu_eval::MAX_GPU_BATCH && total_na <= crate::gpu_eval::MAX_GPU_BATCH {
        let (c_dst, a_dst, m_dst) = srv.stage_wave_slot_mut(slot, total_nc, total_na);
        if group.len() >= PAR_GROUP_THRESHOLD && total_nc + total_na >= 256 {
            let mut c_rem = c_dst;
            let mut a_rem = a_dst;
            let mut m_rem = m_dst;
            let mut jobs = Vec::with_capacity(group.len());
            for ep in group {
                let (cs, c_next) = c_rem.split_at_mut(ep.c_len * OBS_DIM);
                c_rem = c_next;
                let (as_, a_next) = a_rem.split_at_mut(ep.a_len * OBS_DIM);
                a_rem = a_next;
                let (ms, m_next) = m_rem.split_at_mut(ep.a_len * NUM_ACTIONS);
                m_rem = m_next;
                jobs.push((ep, cs, as_, ms));
            }
            jobs.into_par_iter().for_each(|(ep, cs, as_, ms)| {
                if ep.c_len > 0 {
                    cs.copy_from_slice(ep.local_batch.critic_obs());
                }
                if ep.a_len > 0 {
                    as_.copy_from_slice(ep.local_batch.actor_obs());
                    ms.copy_from_slice(ep.local_batch.actor_masks());
                }
            });
        } else {
            for ep in group {
                if ep.c_len > 0 {
                    c_dst[ep.c_off * OBS_DIM..(ep.c_off + ep.c_len) * OBS_DIM]
                        .copy_from_slice(ep.local_batch.critic_obs());
                }
                if ep.a_len > 0 {
                    a_dst[ep.a_off * OBS_DIM..(ep.a_off + ep.a_len) * OBS_DIM]
                        .copy_from_slice(ep.local_batch.actor_obs());
                    m_dst[ep.a_off * NUM_ACTIONS..(ep.a_off + ep.a_len) * NUM_ACTIONS]
                        .copy_from_slice(ep.local_batch.actor_masks());
                }
            }
        }
        srv.submit_wave_slot(slot, total_nc, total_na);
        PendingGroup::Async
    } else {
        srv.sync_wave_slots();
        let mut c_flat = vec![0.0f32; total_nc * OBS_DIM];
        let mut a_flat = vec![0.0f32; total_na * OBS_DIM];
        let mut m_flat = vec![false; total_na * NUM_ACTIONS];
        for ep in group {
            if ep.c_len > 0 {
                c_flat[ep.c_off * OBS_DIM..(ep.c_off + ep.c_len) * OBS_DIM]
                    .copy_from_slice(ep.local_batch.critic_obs());
            }
            if ep.a_len > 0 {
                a_flat[ep.a_off * OBS_DIM..(ep.a_off + ep.a_len) * OBS_DIM]
                    .copy_from_slice(ep.local_batch.actor_obs());
                m_flat[ep.a_off * NUM_ACTIONS..(ep.a_off + ep.a_len) * NUM_ACTIONS]
                    .copy_from_slice(ep.local_batch.actor_masks());
            }
        }
        crit_buf.resize(total_nc, Val5::ZERO);
        act_buf.resize(total_na * NUM_ACTIONS, 0.0);
        if total_nc > 0 {
            srv.eval_critic_chunked(&c_flat, total_nc, &mut crit_buf[..total_nc]);
        }
        if total_na > 0 {
            srv.eval_actor_chunked(
                &a_flat,
                &m_flat,
                total_na,
                &mut act_buf[..total_na * NUM_ACTIONS],
            );
        }
        PendingGroup::SyncOverflow
    }
}

fn collect_gumbel_pvi_episodes(
    data: &GameData,
    evaluator: &mut WaveEvaluator<'_>,
    episodes: usize,
    sims: usize,
    seed_base: u64,
) -> Result<CollectedBatch> {
    let mut out = CollectedBatch::default();
    if episodes == 0 {
        return Ok(out);
    }

    if let WaveEvaluator::Cpu(cpu_net) = evaluator {
        let parts: Vec<CollectedBatch> = (0..episodes)
            .into_par_iter()
            .map(|ep_idx| -> Result<CollectedBatch> {
                let seed = seed_base.wrapping_add(ep_idx as u64);
                let mut ep = TrainEp::new(data, ep_idx, seed);
                let mut batch = WaveBatch::new();
                let mut critic_out = Vec::new();
                let mut actor_out = Vec::new();
                while !ep.finished {
                    ep.fast_forward_forced(data);
                    if ep.finished {
                        break;
                    }
                    let res = run_search_cpu_checked(
                        data,
                        cpu_net,
                        &ep.st,
                        sims,
                        ep.gumbel_rng.as_mut(),
                        &mut batch,
                        &mut critic_out,
                        &mut actor_out,
                    )?;
                    let pi_opt = res.is_choice.then_some(res.pi_imp);
                    ep.record_step(data, res.action, pi_opt);
                }
                let mut local = CollectedBatch::default();
                ep.finish_into(&mut local);
                Ok(local)
            })
            .collect::<Result<Vec<_>>>()?;
        for p in parts {
            out.merge(p);
        }
        return Ok(out);
    }

    let WaveEvaluator::Gpu(srv) = evaluator else {
        unreachable!();
    };
    let slot_cap = episodes.min(SELF_PLAY_CONCURRENCY);
    let target_cap = slot_cap.div_ceil(2).max(1);
    let mut groups: [Vec<TrainEp>; 2] = [
        Vec::with_capacity(target_cap),
        Vec::with_capacity(target_cap),
    ];
    let mut crit_bufs: [Vec<Val5>; 2] = [Vec::new(), Vec::new()];
    let mut act_bufs: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut pending: [Option<PendingGroup>; 2] = [None, None];
    let mut completed: Vec<(usize, CollectedBatch)> = Vec::with_capacity(episodes);
    let mut next_ep = 0usize;
    let mut waves = 0usize;
    let mut total_crit_rows = 0usize;
    let mut total_act_rows = 0usize;
    let mut pa_secs = 0.0f64;
    let mut sub_secs = 0.0f64;
    let mut wait_secs = 0.0f64;
    let mut tail_waves = 0usize;

    for slot in 0..2 {
        let tpa = Instant::now();
        let (nc, na) = apply_and_prepare_train_group(
            data,
            &mut groups[slot],
            &[],
            &[],
            &mut next_ep,
            episodes,
            seed_base,
            sims,
            target_cap,
            &mut completed,
        )?;
        pa_secs += tpa.elapsed().as_secs_f64();
        if !groups[slot].is_empty() {
            debug_assert!(nc > 0 || na > 0);
            if groups[slot].len() <= 32 && groups[slot].len() < target_cap {
                tail_waves += 1;
            }
            let ts = Instant::now();
            pending[slot] = Some(submit_train_group_gpu(
                srv,
                slot,
                &groups[slot],
                nc,
                na,
                &mut crit_bufs[slot],
                &mut act_bufs[slot],
            ));
            sub_secs += ts.elapsed().as_secs_f64();
            total_crit_rows += nc;
            total_act_rows += na;
            waves += 1;
        }
    }

    let mut cur = 0usize;
    while pending[0].is_some() || pending[1].is_some() {
        if pending[cur].is_none() {
            cur = 1 - cur;
        }
        let mode = pending[cur].take().unwrap();
        let other = 1 - cur;
        if matches!(mode, PendingGroup::Async) {
            let tw = Instant::now();
            srv.wait_wave_slot(cur, &mut crit_bufs[cur], &mut act_bufs[cur]);
            wait_secs += tw.elapsed().as_secs_f64();
        }
        // Consolidate stragglers into one group once the tail fits in a single small batch.
        if next_ep >= episodes
            && groups[0].len() + groups[1].len() <= 32
            && pending[other].is_none()
            && !groups[other].is_empty()
        {
            debug_assert!(groups[other].iter().all(|ep| !ep.needs_apply));
            let tail = std::mem::take(&mut groups[other]);
            groups[cur].extend(tail);
        }
        let tpa = Instant::now();
        let (nc, na) = match apply_and_prepare_train_group(
            data,
            &mut groups[cur],
            &crit_bufs[cur],
            &act_bufs[cur],
            &mut next_ep,
            episodes,
            seed_base,
            sims,
            target_cap,
            &mut completed,
        ) {
            Ok(dims) => dims,
            Err(err) => {
                srv.discard_wave_slots();
                return Err(err);
            }
        };
        pa_secs += tpa.elapsed().as_secs_f64();
        if !groups[cur].is_empty() {
            debug_assert!(nc > 0 || na > 0);
            if groups[cur].len() <= 32 && groups[cur].len() < target_cap {
                tail_waves += 1;
            }
            let ts = Instant::now();
            pending[cur] = Some(submit_train_group_gpu(
                srv,
                cur,
                &groups[cur],
                nc,
                na,
                &mut crit_bufs[cur],
                &mut act_bufs[cur],
            ));
            sub_secs += ts.elapsed().as_secs_f64();
            total_crit_rows += nc;
            total_act_rows += na;
            waves += 1;
        }
        cur = other;
    }

    assert_eq!(completed.len(), episodes, "GPU collect dropped episodes");
    completed.sort_unstable_by_key(|(idx, _)| *idx);
    for (_, part) in completed {
        out.merge(part);
    }
    out.waves = waves;
    out.total_crit_rows = total_crit_rows;
    out.total_act_rows = total_act_rows;
    out.pa_secs = pa_secs;
    out.sub_secs = sub_secs;
    out.wait_secs = wait_secs;
    out.tail_waves = tail_waves;
    Ok(out)
}

/// Computes sqrt-inverse phase weights `w[p] ∝ 1 / sqrt(n_p)` normalized so dataset mean
/// weight equals `1.0`, balancing rare high-leverage phases (e.g., `SoulShop`) without duplication.
fn compute_phase_weights(
    phases: impl Iterator<Item = u8>,
) -> ([f32; NUM_DECISION_PHASES], [usize; NUM_DECISION_PHASES]) {
    let mut counts = [0usize; NUM_DECISION_PHASES];
    for p in phases {
        counts[p as usize] += 1;
    }
    let total: usize = counts.iter().sum();
    let total_sqrt: f64 = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| (c as f64).sqrt())
        .sum();
    let mut weights = [0.0f32; NUM_DECISION_PHASES];
    if total > 0 && total_sqrt > 0.0 {
        for p in 0..NUM_DECISION_PHASES {
            if counts[p] > 0 {
                weights[p] = ((total as f64) / ((counts[p] as f64).sqrt() * total_sqrt)) as f32;
            }
        }
    }
    (weights, counts)
}

/// Samples a uniform without-replacement shuffled subset capped to `min(n, clamp(n/mb, 1, max_steps) * mb)`.
fn sample_epoch_indices(n: usize, mb: usize, max_steps: usize, rng: &mut Rng) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let steps = (n / mb).clamp(1, max_steps);
    let used = n.min(steps * mb);
    let mut idxs: Vec<usize> = (0..n).collect();
    for i in 0..used {
        let j = i + rng.gen_range(n - i);
        idxs.swap(i, j);
    }
    idxs.truncate(used);
    idxs
}

#[inline]
fn cosine_lr(base: f64, iter_idx: usize, total_iters: usize) -> f64 {
    if total_iters <= 1 {
        return base;
    }
    let prog = (iter_idx as f64) / ((total_iters - 1) as f64);
    let cos = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
    base * ((1.0 / 3.0) + (2.0 / 3.0) * cos)
}

struct PviCudaGraphs {
    dev_idx: usize,
    mb: usize,
    act_obs_gpu: Tensor,
    act_mask_gpu: Tensor,
    act_pi_gpu: Tensor,
    act_valid_gpu: Tensor,
    act_loss_acc: Tensor,
    crt_obs_gpu: Tensor,
    crt_yc_gpu: Tensor,
    crt_yn_gpu: Tensor,
    crt_yr_gpu: Tensor,
    crt_yw_gpu: Tensor,
    crt_yt_gpu: Tensor,
    crt_valid_gpu: Tensor,
    crt_loss_acc: Tensor,
    crt_head_loss_acc: Tensor,
    act_obs_pin: [PinnedF32Buf; 2],
    act_mask_pin: [PinnedBoolBuf; 2],
    act_pi_pin: [PinnedF32Buf; 2],
    act_valid_pin: [PinnedF32Buf; 2],
    act_h2d_ev: [CudaEvent; 2],
    crt_obs_pin: [PinnedF32Buf; 2],
    crt_yc_pin: [PinnedF32Buf; 2],
    crt_yn_pin: [PinnedF32Buf; 2],
    crt_yr_pin: [PinnedF32Buf; 2],
    crt_yw_pin: [PinnedF32Buf; 2],
    crt_yt_pin: [PinnedF32Buf; 2],
    crt_valid_pin: [PinnedF32Buf; 2],
    crt_h2d_ev: [CudaEvent; 2],
    actor_graph: CudaGraph,
    critic_graph: CudaGraph,
    done_ev: CudaEvent,
}

impl PviCudaGraphs {
    fn capture(
        dev_idx: usize,
        net: &PolicyValueNet,
        actor_opt: &mut FlatAdamW,
        critic_opt: &mut FlatAdamW,
        mb: usize,
    ) -> Self {
        let dev = Device::Cuda(dev_idx);
        let mbi = mb as i64;
        let pool = GraphPool::new();

        let act_obs_gpu = Tensor::zeros([mbi, OBS_DIM as i64], (Kind::Float, dev));
        let mut init_mask = vec![false; mb * NUM_ACTIONS];
        for r in 0..mb {
            init_mask[r * NUM_ACTIONS + 47] = true;
        }
        let act_mask_gpu = Tensor::from_slice(&init_mask)
            .view([mbi, NUM_ACTIONS as i64])
            .to_device(dev);
        let act_pi_gpu = Tensor::zeros([mbi, NUM_ACTIONS as i64], (Kind::Float, dev));
        let act_valid_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let act_loss_acc = Tensor::zeros([1], (Kind::Float, dev));

        let crt_obs_gpu = Tensor::zeros([mbi, OBS_DIM as i64], (Kind::Float, dev));
        let crt_yc_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let crt_yn_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let crt_yr_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let crt_yw_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let crt_yt_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let crt_valid_gpu = Tensor::zeros([mbi], (Kind::Float, dev));
        let crt_loss_acc = Tensor::zeros([1], (Kind::Float, dev));
        let crt_head_loss_acc = Tensor::zeros([5], (Kind::Float, dev));

        let a_snap = actor_opt.snapshot_state();
        let c_snap = critic_opt.snapshot_state();

        let actor_step = || {
            let lp = net.forward_actor(&act_obs_gpu, &act_mask_gpu);
            let loss = masked_actor_loss(&lp, &act_pi_gpu, &act_valid_gpu);
            tch::no_grad(|| {
                let mut acc = act_loss_acc.shallow_clone();
                let _ = acc.g_add_(&loss);
            });
            actor_opt.backward_step_graphed(&loss, GRAD_CLIP_NORM);
        };
        let actor_graph = CudaGraph::capture(dev_idx, pool, 3, actor_step, actor_step);

        let critic_step = || {
            let logits = {
                let _bf16 = pukey_cuda::AutocastBf16Guard::enter();
                net.forward_critic_logits(&crt_obs_gpu)
            };
            let (loss, head_losses) = masked_critic_loss_terms(
                &logits,
                &crt_yc_gpu,
                &crt_yn_gpu,
                &crt_yr_gpu,
                &crt_yw_gpu,
                &crt_yt_gpu,
                &crt_valid_gpu,
            );
            tch::no_grad(|| {
                let mut acc = crt_loss_acc.shallow_clone();
                let _ = acc.g_add_(&loss);
                let mut hacc = crt_head_loss_acc.shallow_clone();
                let stacked = Tensor::stack(&head_losses, 0);
                let _ = hacc.g_add_(&stacked);
            });
            critic_opt.backward_step_graphed(&loss, GRAD_CLIP_NORM);
        };
        let critic_graph = CudaGraph::capture(dev_idx, pool, 3, critic_step, critic_step);

        actor_opt.restore_state_inplace(&a_snap);
        critic_opt.restore_state_inplace(&c_snap);
        tch::no_grad(|| {
            let _ = act_loss_acc.shallow_clone().zero_();
            let _ = crt_loss_acc.shallow_clone().zero_();
            let _ = crt_head_loss_acc.shallow_clone().zero_();
        });

        let mk_mask_pin = || {
            let mut p = PinnedBoolBuf::new(mb * NUM_ACTIONS);
            for r in 0..mb {
                p.as_mut_slice()[r * NUM_ACTIONS + 47] = true;
            }
            p
        };

        Self {
            dev_idx,
            mb,
            act_obs_gpu,
            act_mask_gpu,
            act_pi_gpu,
            act_valid_gpu,
            act_loss_acc,
            crt_obs_gpu,
            crt_yc_gpu,
            crt_yn_gpu,
            crt_yr_gpu,
            crt_yw_gpu,
            crt_yt_gpu,
            crt_valid_gpu,
            crt_loss_acc,
            crt_head_loss_acc,
            act_obs_pin: [
                PinnedF32Buf::new(mb * OBS_DIM),
                PinnedF32Buf::new(mb * OBS_DIM),
            ],
            act_mask_pin: [mk_mask_pin(), mk_mask_pin()],
            act_pi_pin: [
                PinnedF32Buf::new(mb * NUM_ACTIONS),
                PinnedF32Buf::new(mb * NUM_ACTIONS),
            ],
            act_valid_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            act_h2d_ev: [CudaEvent::new(dev_idx), CudaEvent::new(dev_idx)],
            crt_obs_pin: [
                PinnedF32Buf::new(mb * OBS_DIM),
                PinnedF32Buf::new(mb * OBS_DIM),
            ],
            crt_yc_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            crt_yn_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            crt_yr_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            crt_yw_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            crt_yt_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            crt_valid_pin: [PinnedF32Buf::new(mb), PinnedF32Buf::new(mb)],
            crt_h2d_ev: [CudaEvent::new(dev_idx), CudaEvent::new(dev_idx)],
            actor_graph,
            critic_graph,
            done_ev: CudaEvent::new(dev_idx),
        }
    }

    fn train_actor_epoch(
        &mut self,
        samples: &[ActorSample],
        indices: &[usize],
        phase_weights: &[f32; NUM_DECISION_PHASES],
        actor_opt: &mut FlatAdamW,
        lr: f64,
    ) -> (f64, usize) {
        let num_steps = indices.len().div_ceil(self.mb);
        if num_steps == 0 {
            return (0.0, 0);
        }
        tch::no_grad(|| {
            let _ = self.act_loss_acc.shallow_clone().zero_();
        });
        let lrs = vec![lr; num_steps];
        let sched = actor_opt.build_step_schedule(&lrs);
        for (step, chunk) in indices.chunks(self.mb).enumerate() {
            let slot = step & 1;
            if step >= 2 {
                // Ensure the H2D DMA issued 2 steps ago has drained before reusing pinned slot.
                self.act_h2d_ev[slot].synchronize();
            }
            let obs_s = self.act_obs_pin[slot].as_mut_slice();
            let mask_s = self.act_mask_pin[slot].as_mut_slice();
            let pi_s = self.act_pi_pin[slot].as_mut_slice();
            let val_s = self.act_valid_pin[slot].as_mut_slice();
            for (row, &si) in chunk.iter().enumerate() {
                let s = &samples[si];
                obs_s[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
                mask_s[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&s.mask);
                pi_s[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&s.target_pi);
                val_s[row] = phase_weights[s.phase as usize];
            }
            if chunk.len() < self.mb {
                obs_s[chunk.len() * OBS_DIM..].fill(0.0);
                mask_s[chunk.len() * NUM_ACTIONS..].fill(false);
                pi_s[chunk.len() * NUM_ACTIONS..].fill(0.0);
                val_s[chunk.len()..].fill(0.0);
                for row in chunk.len()..self.mb {
                    // Keep padding rows masked-valid on action 47 so log_softmax never emits NaN.
                    mask_s[row * NUM_ACTIONS + 47] = true;
                }
            }
            self.act_obs_pin[slot].copy_to_tensor_async(&self.act_obs_gpu, self.mb * OBS_DIM);
            self.act_mask_pin[slot].copy_to_tensor_async(&self.act_mask_gpu, self.mb * NUM_ACTIONS);
            self.act_pi_pin[slot].copy_to_tensor_async(&self.act_pi_gpu, self.mb * NUM_ACTIONS);
            self.act_valid_pin[slot].copy_to_tensor_async(&self.act_valid_gpu, self.mb);
            self.act_h2d_ev[slot].record_current(self.dev_idx);
            actor_opt.load_scheduled_step(&sched, step);
            self.actor_graph.replay();
        }
        self.done_ev.record_current(self.dev_idx);
        self.done_ev.synchronize();
        let loss = f64::try_from(&self.act_loss_acc.to_device(Device::Cpu)).unwrap_or(f64::NAN)
            / (num_steps as f64);
        (loss, num_steps)
    }

    fn train_critic_epoch(
        &mut self,
        samples: &[CriticSample],
        indices: &[usize],
        phase_weights: &[f32; NUM_DECISION_PHASES],
        critic_opt: &mut FlatAdamW,
        lr: f64,
    ) -> (f64, [f64; 5], usize) {
        let num_steps = indices.len().div_ceil(self.mb);
        if num_steps == 0 {
            return (0.0, [0.0; 5], 0);
        }
        tch::no_grad(|| {
            let _ = self.crt_loss_acc.shallow_clone().zero_();
            let _ = self.crt_head_loss_acc.shallow_clone().zero_();
        });
        let lrs = vec![lr; num_steps];
        let sched = critic_opt.build_step_schedule(&lrs);
        for (step, chunk) in indices.chunks(self.mb).enumerate() {
            let slot = step & 1;
            if step >= 2 {
                // Ensure the H2D DMA issued 2 steps ago has drained before reusing pinned slot.
                self.crt_h2d_ev[slot].synchronize();
            }
            let obs_s = self.crt_obs_pin[slot].as_mut_slice();
            let yc_s = self.crt_yc_pin[slot].as_mut_slice();
            let yn_s = self.crt_yn_pin[slot].as_mut_slice();
            let yr_s = self.crt_yr_pin[slot].as_mut_slice();
            let yw_s = self.crt_yw_pin[slot].as_mut_slice();
            let yt_s = self.crt_yt_pin[slot].as_mut_slice();
            let val_s = self.crt_valid_pin[slot].as_mut_slice();
            for (row, &si) in chunk.iter().enumerate() {
                let s = &samples[si];
                obs_s[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
                yc_s[row] = s.y_c;
                yn_s[row] = s.y_n;
                yr_s[row] = s.y_r;
                yw_s[row] = s.y_w;
                yt_s[row] = s.y_t;
                val_s[row] = phase_weights[s.phase as usize];
            }
            if chunk.len() < self.mb {
                obs_s[chunk.len() * OBS_DIM..].fill(0.0);
                yc_s[chunk.len()..].fill(0.0);
                yn_s[chunk.len()..].fill(0.0);
                yr_s[chunk.len()..].fill(0.0);
                yw_s[chunk.len()..].fill(0.0);
                yt_s[chunk.len()..].fill(0.0);
                val_s[chunk.len()..].fill(0.0);
            }
            self.crt_obs_pin[slot].copy_to_tensor_async(&self.crt_obs_gpu, self.mb * OBS_DIM);
            self.crt_yc_pin[slot].copy_to_tensor_async(&self.crt_yc_gpu, self.mb);
            self.crt_yn_pin[slot].copy_to_tensor_async(&self.crt_yn_gpu, self.mb);
            self.crt_yr_pin[slot].copy_to_tensor_async(&self.crt_yr_gpu, self.mb);
            self.crt_yw_pin[slot].copy_to_tensor_async(&self.crt_yw_gpu, self.mb);
            self.crt_yt_pin[slot].copy_to_tensor_async(&self.crt_yt_gpu, self.mb);
            self.crt_valid_pin[slot].copy_to_tensor_async(&self.crt_valid_gpu, self.mb);
            self.crt_h2d_ev[slot].record_current(self.dev_idx);
            critic_opt.load_scheduled_step(&sched, step);
            self.critic_graph.replay();
        }
        self.done_ev.record_current(self.dev_idx);
        self.done_ev.synchronize();
        let inv = 1.0 / (num_steps as f64);
        let loss =
            f64::try_from(&self.crt_loss_acc.to_device(Device::Cpu)).unwrap_or(f64::NAN) * inv;
        let heads_vec = Vec::<f32>::try_from(&self.crt_head_loss_acc.to_device(Device::Cpu))
            .unwrap_or_else(|_| vec![f32::NAN; 5]);
        let heads = [
            f64::from(heads_vec[0]) * inv,
            f64::from(heads_vec[1]) * inv,
            f64::from(heads_vec[2]) * inv,
            f64::from(heads_vec[3]) * inv,
            f64::from(heads_vec[4]) * inv,
        ];
        (loss, heads, num_steps)
    }
}

#[allow(clippy::too_many_arguments)]
fn train_actor_epoch_eager(
    net: &PolicyValueNet,
    actor_opt: &mut FlatAdamW,
    samples: &[ActorSample],
    indices: &[usize],
    phase_weights: &[f32; NUM_DECISION_PHASES],
    mb: usize,
    lr: f64,
    dev: Device,
) -> (f64, usize) {
    if indices.is_empty() {
        return (0.0, 0);
    }
    let mut loss_sum = 0.0f64;
    let mut steps = 0usize;
    for chunk in indices.chunks(mb) {
        let b = chunk.len();
        let mut obs = vec![0.0f32; b * OBS_DIM];
        let mut mask = vec![false; b * NUM_ACTIONS];
        let mut pi = vec![0.0f32; b * NUM_ACTIONS];
        let mut weights = vec![0.0f32; b];
        for (row, &si) in chunk.iter().enumerate() {
            let s = &samples[si];
            obs[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
            mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&s.mask);
            pi[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&s.target_pi);
            weights[row] = phase_weights[s.phase as usize];
        }
        let obs_t = Tensor::from_slice(&obs)
            .view([b as i64, OBS_DIM as i64])
            .to_device(dev);
        let mask_t = Tensor::from_slice(&mask)
            .view([b as i64, NUM_ACTIONS as i64])
            .to_device(dev);
        let pi_t = Tensor::from_slice(&pi)
            .view([b as i64, NUM_ACTIONS as i64])
            .to_device(dev);
        let weights_t = Tensor::from_slice(&weights).to_device(dev);
        let lp = net.forward_actor(&obs_t, &mask_t);
        let loss = masked_actor_loss(&lp, &pi_t, &weights_t);
        loss_sum += f64::try_from(&loss.detach().to_device(Device::Cpu)).unwrap_or(f64::NAN);
        actor_opt.backward_step(&loss, lr, GRAD_CLIP_NORM);
        steps += 1;
    }
    (loss_sum / (steps.max(1) as f64), steps)
}

#[allow(clippy::too_many_arguments)]
fn train_critic_epoch_eager(
    net: &PolicyValueNet,
    critic_opt: &mut FlatAdamW,
    samples: &[CriticSample],
    indices: &[usize],
    phase_weights: &[f32; NUM_DECISION_PHASES],
    mb: usize,
    lr: f64,
    dev: Device,
) -> (f64, [f64; 5], usize) {
    if indices.is_empty() {
        return (0.0, [0.0; 5], 0);
    }
    let mut loss_sum = 0.0f64;
    let mut head_sums = [0.0f64; 5];
    let mut steps = 0usize;
    for chunk in indices.chunks(mb) {
        let b = chunk.len();
        let mut obs = vec![0.0f32; b * OBS_DIM];
        let mut yc = vec![0.0f32; b];
        let mut yn = vec![0.0f32; b];
        let mut yr = vec![0.0f32; b];
        let mut yw = vec![0.0f32; b];
        let mut yt = vec![0.0f32; b];
        let mut weights = vec![0.0f32; b];
        for (row, &si) in chunk.iter().enumerate() {
            let s = &samples[si];
            obs[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
            yc[row] = s.y_c;
            yn[row] = s.y_n;
            yr[row] = s.y_r;
            yw[row] = s.y_w;
            yt[row] = s.y_t;
            weights[row] = phase_weights[s.phase as usize];
        }
        let obs_t = Tensor::from_slice(&obs)
            .view([b as i64, OBS_DIM as i64])
            .to_device(dev);
        let yc_t = Tensor::from_slice(&yc).to_device(dev);
        let yn_t = Tensor::from_slice(&yn).to_device(dev);
        let yr_t = Tensor::from_slice(&yr).to_device(dev);
        let yw_t = Tensor::from_slice(&yw).to_device(dev);
        let yt_t = Tensor::from_slice(&yt).to_device(dev);
        let weights_t = Tensor::from_slice(&weights).to_device(dev);
        let logits = net.forward_critic_logits(&obs_t);
        let (loss, head_losses) =
            masked_critic_loss_terms(&logits, &yc_t, &yn_t, &yr_t, &yw_t, &yt_t, &weights_t);
        loss_sum += f64::try_from(&loss.detach().to_device(Device::Cpu)).unwrap_or(f64::NAN);
        for (hs, ht) in head_sums.iter_mut().zip(head_losses.iter()) {
            *hs += f64::try_from(&ht.detach().to_device(Device::Cpu)).unwrap_or(f64::NAN);
        }
        critic_opt.backward_step(&loss, lr, GRAD_CLIP_NORM);
        steps += 1;
    }
    let inv = 1.0 / (steps.max(1) as f64);
    for hs in &mut head_sums {
        *hs *= inv;
    }
    (loss_sum * inv, head_sums, steps)
}

fn eval_net_baseline_search(
    data: &GameData,
    net: &PolicyValueNet,
    cfg: &TrainConfig,
    eval_seed: u64,
) -> EvalSummary {
    match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
            let mut srv = GpuEvalServer::capture(dev_idx, net, CaptureMode::ActorCritic);
            let mut ev = WaveEvaluator::Gpu(&mut srv);
            eval_search_with_evaluator(data, &mut ev, cfg.eval_episodes, cfg.sims, eval_seed, None)
                .0
        }
        _ => {
            let cpu_net = cpu_net_from_model(net);
            let mut ev = WaveEvaluator::Cpu(&cpu_net);
            eval_search_with_evaluator(data, &mut ev, cfg.eval_episodes, cfg.sims, eval_seed, None)
                .0
        }
    }
}

fn ensure_regular_or_absent_output_path(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to use symlink at managed output path {}",
                    path.display()
                );
            }
            if !meta.file_type().is_file() {
                anyhow::bail!(
                    "Refusing to use non-regular file at managed output path {}",
                    path.display()
                );
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err)
            .with_context(|| format!("failed inspecting managed output path {}", path.display())),
    }
}

fn validate_out_dir_checkpoint_paths(out_dir: &Path) -> Result<()> {
    for name in [
        "best.ot",
        "latest.ot",
        "metrics.json",
        "cliff_metrics.json",
        "latest_cliff_metrics.json",
    ] {
        ensure_regular_or_absent_output_path(&out_dir.join(name))?;
    }
    Ok(())
}

/// Single-loop `Gumbel-PVI` trainer (zero PPO, zero distill, undiscounted `Val5 = (C, N, R, W, M)`).
pub fn run_training(data: &GameData, cfg: &TrainConfig, resume: Option<&Path>) -> Result<()> {
    validate_train_config(cfg)?;
    std::fs::create_dir_all(&cfg.out_dir)?;
    validate_out_dir_checkpoint_paths(&cfg.out_dir)?;
    let net = match resume {
        Some(path) => PolicyValueNet::load_from_path(path, cfg.device, None)?,
        None => {
            tch::manual_seed(cfg.seed as i64);
            PolicyValueNet::new_with_arch(cfg.device, pukey_engine::ModelArch::DEFAULT)
        }
    };
    let eval_seed = cfg.seed.wrapping_add(1_000_000);
    let mut best_summary: Option<EvalSummary> = if let Some(resume_path) = resume
        && cfg.eval_episodes > 0
    {
        let best_path = cfg.out_dir.join("best.ot");
        if best_path.exists() {
            let same_file = std::fs::canonicalize(resume_path)
                .ok()
                .zip(std::fs::canonicalize(&best_path).ok())
                .is_some_and(|(a, b)| a == b);
            let baseline = if same_file {
                eval_net_baseline_search(data, &net, cfg, eval_seed)
            } else {
                let best_net = PolicyValueNet::load_from_path(&best_path, cfg.device, None)?;
                eval_net_baseline_search(data, &best_net, cfg, eval_seed)
            };
            println!(
                "  [resume-best:{}] eps={} inc={} t80={} clr={:.1}% nd={:.1}% mean_r={:.2} t/R={:.2} wall={:.2}s",
                baseline.agent,
                baseline.episodes,
                baseline.incomplete,
                baseline.turn80_entries,
                100.0 * baseline.clear_rate,
                100.0 * baseline.zero_death_rate,
                baseline.mean_round,
                baseline.mean_turns_per_round,
                baseline.wall_secs,
            );
            is_valid_eval(&baseline).then_some(baseline)
        } else {
            None
        }
    } else {
        None
    };

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, ACTOR_WD);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WD);

    let mb = cfg.minibatch_size;
    let (mut pvi_graphs, mut gpu_srv) = match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
            let graphs = PviCudaGraphs::capture(dev_idx, &net, &mut actor_opt, &mut critic_opt, mb);
            let srv = GpuEvalServer::capture(dev_idx, &net, CaptureMode::ActorCritic);
            (Some(graphs), Some(srv))
        }
        _ => (None, None),
    };

    let mut rng = Rng::new(cfg.seed ^ 0x9e37_79b9_7f4a_7c15);

    for iter in 1..=cfg.iters {
        let t0 = Instant::now();
        let iter_seed = cfg
            .seed
            .wrapping_add((iter as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        let collected = {
            // Collect self-play with EMA weights so collection, eval, and checkpoints match.
            let _ema = EmaSwapGuard::enter(&mut actor_opt, &mut critic_opt);
            match gpu_srv.as_mut() {
                Some(srv) => {
                    let mut ev = WaveEvaluator::Gpu(srv);
                    collect_gumbel_pvi_episodes(
                        data,
                        &mut ev,
                        cfg.episodes_per_iter,
                        cfg.sims,
                        iter_seed,
                    )?
                }
                None => {
                    let cpu_net = cpu_net_from_model(&net);
                    let mut ev = WaveEvaluator::Cpu(&cpu_net);
                    collect_gumbel_pvi_episodes(
                        data,
                        &mut ev,
                        cfg.episodes_per_iter,
                        cfg.sims,
                        iter_seed,
                    )?
                }
            }
        };

        let col_secs = t0.elapsed().as_secs_f64();
        let t_upd = Instant::now();
        let lr_a = cosine_lr(cfg.lr_actor, iter - 1, cfg.iters);
        let lr_c = cosine_lr(cfg.lr_critic, iter - 1, cfg.iters);
        let (a_weights, a_counts) =
            compute_phase_weights(collected.actor_samples.iter().map(|s| s.phase));
        let (c_weights, _) =
            compute_phase_weights(collected.critic_samples.iter().map(|s| s.phase));
        let a_total = collected.actor_samples.len();
        let shop_raw_pct = if a_total > 0 {
            100.0 * a_counts[5] as f64 / a_total as f64
        } else {
            0.0
        };
        let shop_w_pct = if a_total > 0 {
            let w_sum: f64 = a_counts
                .iter()
                .zip(a_weights.iter())
                .map(|(&c, &w)| c as f64 * f64::from(w))
                .sum();
            if w_sum > 0.0 {
                100.0 * (a_counts[5] as f64 * f64::from(a_weights[5])) / w_sum
            } else {
                0.0
            }
        } else {
            0.0
        };
        let (hr_num, hr_den) = collected
            .critic_samples
            .iter()
            .fold((0.0f64, 0.0f64), |acc, s| {
                let w = f64::from(c_weights[s.phase as usize]);
                let y = f64::from(s.y_r);
                let h = if y > 0.0 && y < 1.0 {
                    -y * y.ln() - (1.0 - y) * (1.0 - y).ln()
                } else {
                    0.0
                };
                (acc.0 + w * h, acc.1 + w)
            });
        let h_r = if hr_den > 0.0 { hr_num / hr_den } else { 0.0 };

        let mut act_loss = 0.0f64;
        let mut crt_loss = 0.0f64;
        let mut crt_heads = [0.0f64; 5];
        let mut act_epochs = 0usize;
        let mut crt_epochs = 0usize;
        let mut a_steps = 0usize;
        let mut c_steps = 0usize;
        for _ in 0..cfg.epochs {
            if !collected.actor_samples.is_empty() {
                let a_idx = sample_epoch_indices(
                    collected.actor_samples.len(),
                    mb,
                    MAX_STEPS_PER_EPOCH,
                    &mut rng,
                );
                let (al, st) = match pvi_graphs.as_mut() {
                    Some(g) => g.train_actor_epoch(
                        &collected.actor_samples,
                        &a_idx,
                        &a_weights,
                        &mut actor_opt,
                        lr_a,
                    ),
                    None => train_actor_epoch_eager(
                        &net,
                        &mut actor_opt,
                        &collected.actor_samples,
                        &a_idx,
                        &a_weights,
                        mb,
                        lr_a,
                        cfg.device,
                    ),
                };
                act_loss += al;
                a_steps += st;
                act_epochs += 1;
            }
            if !collected.critic_samples.is_empty() {
                let c_idx = sample_epoch_indices(
                    collected.critic_samples.len(),
                    mb,
                    MAX_STEPS_PER_EPOCH,
                    &mut rng,
                );
                let (cl, ch, st) = match pvi_graphs.as_mut() {
                    Some(g) => g.train_critic_epoch(
                        &collected.critic_samples,
                        &c_idx,
                        &c_weights,
                        &mut critic_opt,
                        lr_c,
                    ),
                    None => train_critic_epoch_eager(
                        &net,
                        &mut critic_opt,
                        &collected.critic_samples,
                        &c_idx,
                        &c_weights,
                        mb,
                        lr_c,
                        cfg.device,
                    ),
                };
                crt_loss += cl;
                for (dst, src) in crt_heads.iter_mut().zip(ch.iter()) {
                    *dst += *src;
                }
                c_steps += st;
                crt_epochs += 1;
            }
        }
        if act_epochs > 0 {
            act_loss /= act_epochs as f64;
        }
        if crt_epochs > 0 {
            let inv = 1.0 / (crt_epochs as f64);
            crt_loss *= inv;
            for h in &mut crt_heads {
                *h *= inv;
            }
        }
        if !act_loss.is_finite()
            || !crt_loss.is_finite()
            || !crt_heads.iter().all(|h| h.is_finite())
        {
            anyhow::bail!(
                "non-finite Gumbel-PVI loss at iter {iter}: act_loss={act_loss}, crt_loss={crt_loss}, crt_heads={crt_heads:?}"
            );
        }
        net.check_finite().with_context(|| {
            format!("non-finite Gumbel-PVI model weights after update at iter {iter}")
        })?;
        actor_opt.update_ema_inplace(crate::optim::ITER_EMA_ALPHA);
        critic_opt.update_ema_inplace(crate::optim::ITER_EMA_ALPHA);

        let upd_secs = t_upd.elapsed().as_secs_f64();
        let ep_f = collected.episodes.max(1) as f64;
        let mean_r = collected.round_sum as f64 / ep_f;
        let t_per_r = collected.toasts_sum as f64 / collected.round_sum.max(1) as f64;
        let w_f = collected.waves.max(1) as f64;
        let avg_c = collected.total_crit_rows as f64 / w_f;
        let avg_a = collected.total_act_rows as f64 / w_f;
        let r_ex = crt_heads[2] - h_r;
        println!(
            "iter {iter:3}/{}: eps={} inc={} t80={} clr={:.1}% nd={:.1}% mean_r={mean_r:.2} t/R={t_per_r:.2} | act={} crt={} y_c+={} y_n+={} steps=({a_steps},{c_steps}) shop={shop_raw_pct:.2}%/{shop_w_pct:.2}% | loss=({act_loss:.4}, {crt_loss:.4}) c_head=({:.4},{:.4},{r_ex:.4},{:.4},{:.4}) lr=({lr_a:.2e}, {lr_c:.2e}) wall={:.2}s (col={col_secs:.2}s[pa={:.2} s={:.2} w={:.2}] upd={upd_secs:.2}s waves={} tail={} avg_b={avg_c:.0}/{avg_a:.0})",
            cfg.iters,
            collected.episodes,
            collected.incomplete,
            collected.turn80_entries,
            100.0 * collected.clears as f64 / ep_f,
            100.0 * collected.no_deaths as f64 / ep_f,
            collected.actor_samples.len(),
            collected.critic_samples.len(),
            collected.y_c_pos,
            collected.y_n_cond,
            crt_heads[0],
            crt_heads[1],
            crt_heads[3],
            crt_heads[4],
            t0.elapsed().as_secs_f64(),
            collected.pa_secs,
            collected.sub_secs,
            collected.wait_secs,
            collected.waves,
            collected.tail_waves,
        );

        let should_eval = iter % cfg.eval_every == 0 || iter == cfg.iters;
        if should_eval {
            let _ema = EmaSwapGuard::enter(&mut actor_opt, &mut critic_opt);
            net.save(&cfg.out_dir.join("latest.ot"))?;

            if cfg.eval_episodes > 0 {
                let (summary, cliff_opt) = match gpu_srv.as_mut() {
                    Some(srv) => {
                        let mut ev = WaveEvaluator::Gpu(srv);
                        let (s, _) = eval_search_with_evaluator(
                            data,
                            &mut ev,
                            cfg.eval_episodes,
                            cfg.sims,
                            eval_seed,
                            None,
                        );
                        let c = (!cfg.cliff_states.is_empty()).then(|| {
                            eval_cliff_with_evaluator(
                                data,
                                Some(&mut ev),
                                &cfg.cliff_states,
                                AgentMode::Search(cfg.sims),
                                eval_seed,
                            )
                        });
                        (s, c)
                    }
                    None => {
                        let cpu_net = cpu_net_from_model(&net);
                        let mut ev = WaveEvaluator::Cpu(&cpu_net);
                        let (s, _) = eval_search_with_evaluator(
                            data,
                            &mut ev,
                            cfg.eval_episodes,
                            cfg.sims,
                            eval_seed,
                            None,
                        );
                        let c = (!cfg.cliff_states.is_empty()).then(|| {
                            eval_cliff_with_evaluator(
                                data,
                                Some(&mut ev),
                                &cfg.cliff_states,
                                AgentMode::Search(cfg.sims),
                                eval_seed,
                            )
                        });
                        (s, c)
                    }
                };
                println!(
                    "  [eval:{}] eps={} inc={} t80={} clr={:.1}% nd={:.1}% mean_r={:.2} t/R={:.2} wall={:.2}s",
                    summary.agent,
                    summary.episodes,
                    summary.incomplete,
                    summary.turn80_entries,
                    100.0 * summary.clear_rate,
                    100.0 * summary.zero_death_rate,
                    summary.mean_round,
                    summary.mean_turns_per_round,
                    summary.wall_secs,
                );
                if let Some(ref cs) = cliff_opt {
                    println!("  {}", format_cliff_summary(cs));
                    write_json_atomic_file(&cfg.out_dir.join("latest_cliff_metrics.json"), cs)?;
                }
                let improved = is_valid_eval(&summary)
                    && best_summary
                        .as_ref()
                        .is_none_or(|b| is_better_eval(&summary, b));
                if improved {
                    net.save(&cfg.out_dir.join("best.ot"))?;
                    write_json_atomic_file(&cfg.out_dir.join("metrics.json"), &summary)?;
                    if let Some(ref cs) = cliff_opt {
                        write_json_atomic_file(&cfg.out_dir.join("cliff_metrics.json"), cs)?;
                    }
                    best_summary = Some(summary);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn mk_step(
        phase: u8,
        busts_so_far: u16,
        toast_d: f32,
        round_cleared: bool,
        player_busted: bool,
        done: bool,
        cleared: bool,
        clean_mc: bool,
    ) -> CriticTraceStep {
        CriticTraceStep {
            obs: [0.0; OBS_DIM],
            phase,
            busts_so_far,
            toast_d,
            round_cleared,
            player_busted,
            done,
            cleared,
            clean_mc,
        }
    }

    #[test]
    fn reverse_mc_targets_match_bellman_across_win_bust_rematch_shop_and_gumbel_prefix() {
        // Sequence:
        // 0: Gumbel prefix R1 (excluded from critic targets)
        // 1: Clean R1 toast, player busts (lost attempt)
        // 2: Clean R1 Lose-Shop exit (attempt reset -> continuing to R1 retry win)
        // 3: Clean R1 Draw rematch toast (toast_d = 1.0, continuing)
        // 4: Clean R1 trick decision (toast_d = 0.0, continuing)
        // 5: Clean R1 lethal toast (round_cleared = true, toast_d = 1.0)
        // 6: Clean R2 clear (final cleared = true, total_busts = 1)
        let trace = vec![
            mk_step(1, 0, 1.0, false, false, false, false, false),
            mk_step(1, 0, 1.0, false, true, false, false, true),
            mk_step(1, 1, 0.0, false, false, false, false, true),
            mk_step(1, 1, 1.0, false, false, false, false, true),
            mk_step(1, 1, 0.0, false, false, false, false, true),
            mk_step(1, 1, 1.0, true, false, false, false, true),
            mk_step(2, 1, 1.0, true, false, true, true, true),
        ];
        let mut out = Vec::new();
        let (yc_pos, yn_cond) = compute_episode_mc_targets(&trace, true, 1, &mut out);
        assert_eq!(out.len(), 6, "Gumbel prefix step must be excluded");
        assert_eq!(yc_pos, 6);
        assert_eq!(
            yn_cond, 5,
            "steps with busts_so_far == final_busts (1) get Y_N = 1"
        );

        // Output is reversed chronological order: [step6, step5, step4, step3, step2, step1].
        let s6 = &out[0];
        let s5 = &out[1];
        let s4 = &out[2];
        let s3 = &out[3];
        let s2 = &out[4];
        let s1 = &out[5];

        assert_eq!((s6.y_c, s6.y_n, s6.y_w, s6.y_t), (1.0, 1.0, 1.0, 1.0));
        assert_eq!((s5.y_c, s5.y_n, s5.y_w, s5.y_t), (1.0, 1.0, 1.0, 1.0));
        assert_eq!((s4.y_c, s4.y_n, s4.y_w, s4.y_t), (1.0, 1.0, 1.0, 1.0));
        assert_eq!((s3.y_c, s3.y_n, s3.y_w, s3.y_t), (1.0, 1.0, 1.0, 2.0));
        assert_eq!((s2.y_c, s2.y_n, s2.y_w, s2.y_t), (1.0, 1.0, 1.0, 2.0));
        assert_eq!((s1.y_c, s1.y_n, s1.y_w, s1.y_t), (1.0, 0.0, 0.0, 0.0));
        assert!((s6.y_r - INV_MAX_ROUNDS).abs() < 1e-7);
        assert!((s5.y_r - 2.0 * INV_MAX_ROUNDS).abs() < 1e-7);
        assert!((s4.y_r - 2.0 * INV_MAX_ROUNDS).abs() < 1e-7);
        assert!((s3.y_r - 2.0 * INV_MAX_ROUNDS).abs() < 1e-7);
        assert!((s2.y_r - 2.0 * INV_MAX_ROUNDS).abs() < 1e-7);
        assert!((s1.y_r - 2.0 * INV_MAX_ROUNDS).abs() < 1e-7);

        for s in &out {
            assert!(0.0 <= s.y_n && s.y_n <= s.y_c);
            assert!(0.0 <= s.y_r && s.y_r <= 1.0);
            assert!(s.y_w >= 0.0 && s.y_t >= 0.0);
        }
    }

    #[test]
    fn reverse_mc_targets_satisfy_r99_invariants() {
        let trace_clear = vec![
            mk_step(1, 0, 1.0, false, false, false, false, true),
            mk_step(2, 0, 1.0, true, false, true, true, true),
        ];
        let mut out_c = Vec::new();
        compute_episode_mc_targets(&trace_clear, true, 0, &mut out_c);
        for s in &out_c {
            assert!((99.0 * s.y_r - s.y_c).abs() < 1e-6);
            assert_eq!(s.y_w, s.y_n);
        }

        let trace_bust = vec![
            mk_step(1, 0, 1.0, false, false, false, false, true),
            mk_step(2, 0, 1.0, false, true, true, false, true),
        ];
        let mut out_b = Vec::new();
        compute_episode_mc_targets(&trace_bust, false, 1, &mut out_b);
        for s in &out_b {
            assert!((99.0 * s.y_r - s.y_c).abs() < 1e-6);
            assert_eq!(s.y_w, s.y_n);
        }
    }

    #[test]
    fn masked_critic_loss_handles_empty_conditional_masks_without_nan() {
        // Case 1: All Y_C = 0 and all Y_W = 0 (both conditional masks m_n and m_t are empty).
        let logits = Tensor::zeros([4, 5], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let z4 = Tensor::zeros([4], (Kind::Float, Device::Cpu));
        let weights = Tensor::ones([4], (Kind::Float, Device::Cpu));
        let (loss, heads) = masked_critic_loss_terms(&logits, &z4, &z4, &z4, &z4, &z4, &weights);
        let val = f64::try_from(&loss).unwrap();
        assert!(
            val.is_finite(),
            "loss must be finite when m_n and m_t are empty, got {val}"
        );
        // C head uses smoothed target eps = 1e-4, so at z_c = 0 loss is ln(2).
        let lc = f64::try_from(&heads[0]).unwrap();
        assert!((lc - 2.0f64.ln()).abs() < 1e-5, "lc={lc}");
        loss.backward();
        let g = logits.grad();
        assert!(bool::try_from(&g.isfinite().all()).unwrap());
        let g_c = Vec::<f32>::try_from(&g.select(1, 0)).unwrap();
        let g_n = Vec::<f32>::try_from(&g.select(1, 1)).unwrap();
        let g_t = Vec::<f32>::try_from(&g.select(1, 4)).unwrap();
        let expected_gc = (0.5 - CRITIC_LABEL_SMOOTH) / 4.0;
        assert!(
            g_c.iter()
                .all(|&x| (f64::from(x) - expected_gc).abs() < 1e-6),
            "unexpected g_c={g_c:?}"
        );
        assert!(g_n.iter().all(|&x| x == 0.0));
        assert!(g_t.iter().all(|&x| x == 0.0));

        // Case 2: All weights = 0 (padded empty minibatch).
        let logits2 = Tensor::zeros([4, 5], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let loss2 = masked_critic_loss(&logits2, &z4, &z4, &z4, &z4, &z4, &z4);
        assert_eq!(f64::try_from(&loss2).unwrap(), 0.0);
        loss2.backward();
        assert!(bool::try_from(&logits2.grad().eq(0.0).all()).unwrap());

        // Case 3: Unified denominator scales sparse N head by w_i / sum(w), not 1 / sum(m_n).
        let logits3 = Tensor::zeros([4, 5], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let yc3 = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        let yn3 = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        let (loss3, heads3) =
            masked_critic_loss_terms(&logits3, &yc3, &yn3, &z4, &z4, &z4, &weights);
        let ln3 = f64::try_from(&heads3[1]).unwrap();
        assert!(
            (ln3 - 2.0f64.ln() / 4.0).abs() < 1e-5,
            "expected unified denom N loss ln(2)/4, got {ln3}"
        );
        loss3.backward();
        let g_n3 = Vec::<f32>::try_from(&logits3.grad().select(1, 1)).unwrap();
        let expected_gn0 = (0.5 - (1.0 - CRITIC_LABEL_SMOOTH)) / 4.0;
        assert!((f64::from(g_n3[0]) - expected_gn0).abs() < 1e-6);
        assert!(g_n3[1..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn train_ep_clean_mode_always_matches_gumbel_rng_absence() {
        let data = GameData::load_default().unwrap();
        let mut saw_sr_one = false;
        for ep_idx in 0..200usize {
            let mut ep = TrainEp::new(&data, ep_idx, 1000 + ep_idx as u64);
            assert_eq!(
                ep.clean_mode,
                ep.gumbel_rng.is_none(),
                "ep_idx={ep_idx} switch_round={:?}",
                ep.switch_round
            );
            if ep_idx % 2 == 1 && ep.switch_round == Some(1) {
                saw_sr_one = true;
                assert!(ep.clean_mode && ep.gumbel_rng.is_none());
            }
            ep.st.round = 99;
            ep.update_mode_and_turn80();
            assert!(
                ep.clean_mode && ep.gumbel_rng.is_none(),
                "after advancing to R99, ep_idx={ep_idx} must be clean with no gumbel_rng"
            );
        }
        assert!(
            saw_sr_one,
            "expected at least one explored episode with switch_round == Some(1)"
        );
    }

    fn base_test_train_config(out_dir: PathBuf) -> TrainConfig {
        TrainConfig {
            iters: 1,
            episodes_per_iter: 1,
            sims: 1,
            epochs: 1,
            minibatch_size: 32,
            device: Device::Cpu,
            lr_actor: 2e-4,
            lr_critic: 2e-4,
            eval_every: 1,
            eval_episodes: 0,
            seed: 42,
            out_dir,
            cliff_states: Vec::new(),
        }
    }

    #[test]
    fn validate_train_config_rejects_zero_params_and_invalid_lrs() {
        let base = base_test_train_config(std::env::temp_dir().join("pukey_cfg_validate_unused"));
        assert!(validate_train_config(&base).is_ok());

        for mut cfg in [
            {
                let mut c = base.clone();
                c.iters = 0;
                c
            },
            {
                let mut c = base.clone();
                c.episodes_per_iter = 0;
                c
            },
            {
                let mut c = base.clone();
                c.sims = 0;
                c
            },
            {
                let mut c = base.clone();
                c.epochs = 0;
                c
            },
            {
                let mut c = base.clone();
                c.minibatch_size = 0;
                c
            },
            {
                let mut c = base.clone();
                c.eval_every = 0;
                c
            },
        ] {
            cfg.eval_episodes = 0;
            assert!(validate_train_config(&cfg).is_err());
        }

        for bad_lr in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1e-4, 1e40] {
            let mut ca = base.clone();
            ca.lr_actor = bad_lr;
            assert!(
                validate_train_config(&ca).is_err(),
                "expected lr_actor={bad_lr} rejected"
            );
            let mut cc = base.clone();
            cc.lr_critic = bad_lr;
            assert!(
                validate_train_config(&cc).is_err(),
                "expected lr_critic={bad_lr} rejected"
            );
        }
    }

    #[test]
    fn single_minibatch_nan_update_rejected_before_publishing_checkpoint() {
        let dir =
            std::env::temp_dir().join(format!("pukey_nan_single_mb_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let latest = dir.join("latest.ot");

        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 1);
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        st.write_obs(&data, &mut obs);
        st.legal_action_mask(&data, &mut mask);
        let legal_cnt = mask.iter().filter(|&&ok| ok).count();
        let mut target_pi = [0.0f32; NUM_ACTIONS];
        for (a, &ok) in mask.iter().enumerate() {
            if ok {
                target_pi[a] = 1.0 / (legal_cnt as f32);
            }
        }
        let samples = vec![ActorSample {
            obs,
            mask,
            target_pi,
            phase: phase_index(st.phase),
        }];
        let (weights, _) = compute_phase_weights(samples.iter().map(|s| s.phase));

        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        net.save(&latest).unwrap();
        let orig_bytes = std::fs::read(&latest).unwrap();
        let mut actor_opt = FlatAdamW::new(&net.actor_vs, ACTOR_WD);
        let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WD);

        let (loss, steps) = train_actor_epoch_eager(
            &net,
            &mut actor_opt,
            &samples,
            &[0],
            &weights,
            32,
            f64::NAN,
            Device::Cpu,
        );
        assert_eq!(steps, 1);
        assert!(
            loss.is_finite(),
            "loss before NaN step should be finite, got {loss}"
        );
        // Online weights are poisoned, while EMA stays finite and untouched until update_ema_inplace.
        assert!(net.check_finite().is_err());
        {
            let _ema = EmaSwapGuard::enter(&mut actor_opt, &mut critic_opt);
            assert!(net.check_finite().is_ok());
        }
        assert!(net.check_finite().is_err());
        assert!(net.save(&latest).is_err());
        assert_eq!(std::fs::read(&latest).unwrap(), orig_bytes);
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase_weights_and_epoch_step_cap_match_sqrt_balance_and_bounds() {
        let mut phases = Vec::new();
        phases.extend(std::iter::repeat_n(0u8, 100));
        phases.extend(std::iter::repeat_n(5u8, 4));
        let (weights, counts) = compute_phase_weights(phases.iter().copied());
        assert_eq!(counts, [100, 0, 0, 0, 0, 4]);
        let ratio = f64::from(weights[5]) / f64::from(weights[0]);
        assert!((ratio - 5.0).abs() < 1e-5, "ratio={ratio}");
        let mean_w: f64 = phases
            .iter()
            .map(|&p| f64::from(weights[p as usize]))
            .sum::<f64>()
            / (phases.len() as f64);
        assert!((mean_w - 1.0).abs() < 1e-5, "mean_w={mean_w}");

        let mut rng = Rng::new(7);
        assert!(sample_epoch_indices(0, 2048, MAX_STEPS_PER_EPOCH, &mut rng).is_empty());
        let small = sample_epoch_indices(100, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(small.len(), 100);
        let mid = sample_epoch_indices(5000, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(mid.len(), 4096);
        let big = sample_epoch_indices(2_000_000, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(big.len(), MAX_STEPS_PER_EPOCH * 2048);
        let mut seen = vec![false; 5000];
        for idx in mid {
            assert!(!seen[idx], "duplicate index {idx}");
            seen[idx] = true;
        }
    }

    #[test]
    fn seeded_fresh_training_reproduces_identical_parameters() {
        if std::env::var_os("PUKEY_TEST_SEEDED_REPRO_CHILD").is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "train::tests::seeded_fresh_training_reproduces_identical_parameters",
                    "--test-threads=1",
                ])
                .env("PUKEY_TEST_SEEDED_REPRO_CHILD", "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "child seeded repro test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let data = GameData::load_default().unwrap();
        let dir1 =
            std::env::temp_dir().join(format!("pukey_seeded_repro_1_{}", std::process::id()));
        let dir2 =
            std::env::temp_dir().join(format!("pukey_seeded_repro_2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);

        let mut cfg1 = base_test_train_config(dir1.clone());
        cfg1.seed = 12345;
        run_training(&data, &cfg1, None).unwrap();

        let _perturb = Tensor::randn([64, 64], (Kind::Float, Device::Cpu));

        let mut cfg2 = base_test_train_config(dir2.clone());
        cfg2.seed = 12345;
        run_training(&data, &cfg2, None).unwrap();

        let n1 =
            PolicyValueNet::load_from_path(&dir1.join("latest.ot"), Device::Cpu, None).unwrap();
        let n2 =
            PolicyValueNet::load_from_path(&dir2.join("latest.ot"), Device::Cpu, None).unwrap();
        let mut v1: Vec<(String, Tensor)> = n1
            .actor_vs
            .variables()
            .into_iter()
            .chain(n1.critic_vs.variables())
            .collect();
        let mut v2: Vec<(String, Tensor)> = n2
            .actor_vs
            .variables()
            .into_iter()
            .chain(n2.critic_vs.variables())
            .collect();
        v1.sort_by(|a, b| a.0.cmp(&b.0));
        v2.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(v1.len(), v2.len());
        for ((k1, t1), (k2, t2)) in v1.iter().zip(v2.iter()) {
            assert_eq!(k1, k2);
            let a = Vec::<f32>::try_from(&t1.flatten(0, -1)).unwrap();
            let b = Vec::<f32>::try_from(&t2.flatten(0, -1)).unwrap();
            assert_eq!(a.len(), b.len());
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "param {k1}[{i}] diverged");
            }
        }

        let _ = std::fs::remove_dir_all(&dir1);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn resume_preserves_better_or_tied_existing_best_checkpoint_and_metrics() {
        let data = GameData::load_default().unwrap();
        let dir =
            std::env::temp_dir().join(format!("pukey_resume_keep_best_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut cfg = base_test_train_config(dir.clone());
        cfg.eval_episodes = 2;
        cfg.sims = 2;
        cfg.lr_actor = 1e-12;
        cfg.lr_critic = 1e-12;
        let eval_seed = cfg.seed.wrapping_add(1_000_000);

        tch::manual_seed(101);
        let net_a = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        tch::manual_seed(202);
        let net_b = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let sum_a = eval_net_baseline_search(&data, &net_a, &cfg, eval_seed);
        let sum_b = eval_net_baseline_search(&data, &net_b, &cfg, eval_seed);
        let (best_net, resume_net) = if is_better_eval(&sum_b, &sum_a) {
            (&net_b, &net_a)
        } else {
            (&net_a, &net_b)
        };

        let best_path = dir.join("best.ot");
        let resume_path = dir.join("resume.ot");
        let metrics_path = dir.join("metrics.json");
        let sentinel = b"{\n  \"sentinel\": \"keep-best\"\n}";
        best_net.save(&best_path).unwrap();
        resume_net.save(&resume_path).unwrap();
        std::fs::write(&metrics_path, sentinel).unwrap();
        let orig_best = std::fs::read(&best_path).unwrap();

        run_training(&data, &cfg, Some(&resume_path)).unwrap();

        assert!(dir.join("latest.ot").exists());
        assert_eq!(std::fs::read(&best_path).unwrap(), orig_best);
        assert_eq!(std::fs::read(&metrics_path).unwrap(), sentinel);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn resume_rejects_best_symlink_pointing_to_latest_and_preserves_files() {
        use std::os::unix::fs::symlink;

        let data = GameData::load_default().unwrap();
        let root =
            std::env::temp_dir().join(format!("pukey_managed_out_paths_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let ext_dir = root.join("ext");
        std::fs::create_dir_all(&ext_dir).unwrap();
        let resume_path = ext_dir.join("resume.ot");
        let resume_symlink = ext_dir.join("resume_link.ot");
        let resume_net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let best_net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        resume_net.save(&resume_path).unwrap();
        symlink(&resume_path, &resume_symlink).unwrap();

        let sentinel = b"{\n  \"sentinel\": \"keep-best\"\n}";

        // 1. Direct symlink best.ot -> latest.ot (eval_episodes=2 and 0).
        let d1 = root.join("direct");
        std::fs::create_dir_all(&d1).unwrap();
        let latest1 = d1.join("latest.ot");
        let best1 = d1.join("best.ot");
        let metrics1 = d1.join("metrics.json");
        best_net.save(&latest1).unwrap();
        std::fs::write(&metrics1, sentinel).unwrap();
        let orig_latest = std::fs::read(&latest1).unwrap();
        symlink("latest.ot", &best1).unwrap();
        for eval_eps in [2usize, 0] {
            let mut cfg = base_test_train_config(d1.clone());
            cfg.eval_episodes = eval_eps;
            cfg.sims = 2;
            assert!(run_training(&data, &cfg, Some(&resume_path)).is_err());
            assert_eq!(std::fs::read(&latest1).unwrap(), orig_latest);
            assert_eq!(std::fs::read(&best1).unwrap(), orig_latest);
            assert_eq!(std::fs::read(&metrics1).unwrap(), sentinel);
        }

        // 2. 17-hop dangling symlink best.ot -> m1 -> ... -> m16 -> latest.ot (latest absent).
        let d2 = root.join("hops17");
        std::fs::create_dir_all(&d2).unwrap();
        symlink("m1", d2.join("best.ot")).unwrap();
        for i in 1..16 {
            symlink(format!("m{}", i + 1), d2.join(format!("m{i}"))).unwrap();
        }
        symlink("latest.ot", d2.join("m16")).unwrap();
        let mut cfg2 = base_test_train_config(d2.clone());
        cfg2.eval_episodes = 0;
        assert!(run_training(&data, &cfg2, Some(&resume_path)).is_err());
        assert!(!d2.join("latest.ot").exists());

        // 3. Case-variant dangling symlink best.ot -> LATEST.OT (latest absent).
        let d3 = root.join("case_variant");
        std::fs::create_dir_all(&d3).unwrap();
        symlink("LATEST.OT", d3.join("best.ot")).unwrap();
        let mut cfg3 = base_test_train_config(d3.clone());
        cfg3.eval_episodes = 0;
        assert!(run_training(&data, &cfg3, Some(&resume_path)).is_err());
        assert!(!d3.join("latest.ot").exists());

        // 4. Cyclic symlink best.ot -> mid -> best.ot.
        let d4 = root.join("cycle");
        std::fs::create_dir_all(&d4).unwrap();
        symlink("mid", d4.join("best.ot")).unwrap();
        symlink("best.ot", d4.join("mid")).unwrap();
        let mut cfg4 = base_test_train_config(d4.clone());
        cfg4.eval_episodes = 0;
        assert!(run_training(&data, &cfg4, Some(&resume_path)).is_err());

        // 5. Nested directory symlink latest.ot -> sub, best.ot -> latest.ot/model.ot.
        let d5 = root.join("nested_dir_link");
        let sub5 = d5.join("sub");
        std::fs::create_dir_all(&sub5).unwrap();
        best_net.save(&sub5.join("model.ot")).unwrap();
        symlink("sub", d5.join("latest.ot")).unwrap();
        symlink("latest.ot/model.ot", d5.join("best.ot")).unwrap();
        let mut cfg5 = base_test_train_config(d5.clone());
        cfg5.eval_episodes = 0;
        assert!(run_training(&data, &cfg5, Some(&resume_path)).is_err());
        assert!(
            std::fs::symlink_metadata(d5.join("latest.ot"))
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // 6. Plain directory at latest.ot.
        let d6 = root.join("plain_dir");
        std::fs::create_dir_all(d6.join("latest.ot")).unwrap();
        let mut cfg6 = base_test_train_config(d6);
        cfg6.eval_episodes = 0;
        assert!(run_training(&data, &cfg6, Some(&resume_path)).is_err());

        // 7. cliff_metrics.json -> latest_cliff_metrics.json (direct, dangling, nested dir symlink).
        let d7a = root.join("cliff_direct");
        std::fs::create_dir_all(&d7a).unwrap();
        std::fs::write(d7a.join("latest_cliff_metrics.json"), sentinel).unwrap();
        symlink("latest_cliff_metrics.json", d7a.join("cliff_metrics.json")).unwrap();
        assert!(run_training(&data, &base_test_train_config(d7a), Some(&resume_path)).is_err());

        let d7b = root.join("cliff_dangling");
        std::fs::create_dir_all(&d7b).unwrap();
        symlink("latest_cliff_metrics.json", d7b.join("cliff_metrics.json")).unwrap();
        assert!(run_training(&data, &base_test_train_config(d7b), Some(&resume_path)).is_err());

        let d7c = root.join("cliff_nested");
        std::fs::create_dir_all(d7c.join("sub")).unwrap();
        std::fs::write(d7c.join("sub/m.json"), sentinel).unwrap();
        symlink("sub", d7c.join("latest_cliff_metrics.json")).unwrap();
        symlink(
            "latest_cliff_metrics.json/m.json",
            d7c.join("cliff_metrics.json"),
        )
        .unwrap();
        assert!(run_training(&data, &base_test_train_config(d7c), Some(&resume_path)).is_err());

        // 8. External symlink passed as --resume pointing outside out_dir succeeds.
        let d8 = root.join("ext_resume_ok");
        std::fs::create_dir_all(&d8).unwrap();
        let mut cfg8 = base_test_train_config(d8.clone());
        cfg8.eval_episodes = 0;
        run_training(&data, &cfg8, Some(&resume_symlink)).unwrap();
        assert!(d8.join("latest.ot").exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn finite_weight_critic_overflow_rejected_before_training_samples_or_save() {
        let data = GameData::load_default().unwrap();
        let dir =
            std::env::temp_dir().join(format!("pukey_critic_overflow_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let overflow_path = dir.join("overflow.ot");
        let latest_path = dir.join("latest.ot");
        let sentinel_net =
            PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        sentinel_net.save(&latest_path).unwrap();
        let orig_latest = std::fs::read(&latest_path).unwrap();

        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        {
            let mut vars = net.critic_vs.variables_.lock().unwrap();
            tch::no_grad(|| {
                for var in vars.named_variables.values_mut() {
                    let _ = var.fill_(0.0);
                }
                let _ = vars
                    .named_variables
                    .get_mut("critic.trunk.final_ln.bias")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .fill_(2.0);
                let _ = vars
                    .named_variables
                    .get_mut("critic.head_fc1.weight")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .narrow(1, 0, 1)
                    .fill_(f32::MAX as f64);
            });
        }
        assert!(net.check_finite().is_ok());
        net.save(&overflow_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&overflow_path, Device::Cpu, None).is_ok());

        let mut cfg = base_test_train_config(dir.clone());
        cfg.eval_episodes = 0;
        let err = run_training(&data, &cfg, Some(&overflow_path)).unwrap_err();
        assert!(
            err.to_string().contains("non-finite"),
            "unexpected error: {err}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_self_play_rejects_non_finite_actor_wave_and_root_only_critic_nan() {
        let data = GameData::load_default().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "pukey_cpu_wave_non_finite_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let latest_path = dir.join("latest.ot");
        let sentinel_net =
            PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        sentinel_net.save(&latest_path).unwrap();
        let orig_latest = std::fs::read(&latest_path).unwrap();

        // Repro A: finite actor.board.bias = [f32::MAX, -f32::MAX] -> -inf legal log-prob on wave 1.
        let actor_inf_path = dir.join("actor_inf.ot");
        let net_a = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        {
            let mut vars_a = net_a.actor_vs.variables_.lock().unwrap();
            let mut vars_c = net_a.critic_vs.variables_.lock().unwrap();
            tch::no_grad(|| {
                for var in vars_a
                    .named_variables
                    .values_mut()
                    .chain(vars_c.named_variables.values_mut())
                {
                    let _ = var.fill_(0.0);
                }
                let b = vars_a.named_variables.get_mut("actor.board.bias").unwrap();
                let _ = b.narrow(0, 0, 1).fill_(f32::MAX as f64);
                let _ = b.narrow(0, 1, 1).fill_(-(f32::MAX as f64));
            });
        }
        assert!(net_a.check_finite().is_ok());
        net_a.save(&actor_inf_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&actor_inf_path, Device::Cpu, None).is_ok());

        let cpu_a = cpu_net_from_model(&net_a);
        let mut ev_a = WaveEvaluator::Cpu(&cpu_a);
        let err_a_col = collect_gumbel_pvi_episodes(&data, &mut ev_a, 1, 1, 42)
            .err()
            .expect("expected actor non-finite error in collect_gumbel_pvi_episodes");
        assert!(
            err_a_col.to_string().contains("non-finite"),
            "unexpected err_a_col: {err_a_col}"
        );
        let mut cfg_a = base_test_train_config(dir.clone());
        cfg_a.sims = 1;
        cfg_a.eval_episodes = 0;
        let err_a_tr = run_training(&data, &cfg_a, Some(&actor_inf_path)).unwrap_err();
        assert!(
            err_a_tr.to_string().contains("non-finite"),
            "unexpected err_a_tr: {err_a_tr}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);

        // Repro B: root-only critic NaN masked after both children are visited (sims=2).
        let root_nan_path = dir.join("root_nan.ot");
        let net_b = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        {
            let mut vars_a = net_b.actor_vs.variables_.lock().unwrap();
            let mut vars_c = net_b.critic_vs.variables_.lock().unwrap();
            tch::no_grad(|| {
                for var in vars_a
                    .named_variables
                    .values_mut()
                    .chain(vars_c.named_variables.values_mut())
                {
                    let _ = var.fill_(0.0);
                }
                let in_w = vars_c
                    .named_variables
                    .get_mut("critic.trunk.in_proj.weight")
                    .unwrap();
                let _ = in_w.narrow(0, 0, 1).narrow(1, 0, 1).fill_(1.0);
                let _ = in_w.narrow(0, 0, 1).narrow(1, 29, 1).fill_(5.0);
                let _ = vars_c
                    .named_variables
                    .get_mut("critic.trunk.in_proj.bias")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .fill_(-1.0);
                let _ = vars_c
                    .named_variables
                    .get_mut("critic.trunk.final_ln.weight")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .fill_(1.0);
                let _ = vars_c
                    .named_variables
                    .get_mut("critic.head_fc1.weight")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .narrow(1, 0, 1)
                    .fill_(f32::MAX as f64);
            });
        }
        assert!(net_b.check_finite().is_ok());
        net_b.save(&root_nan_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&root_nan_path, Device::Cpu, None).is_ok());

        let cpu_b = cpu_net_from_model(&net_b);
        let mut ev_b = WaveEvaluator::Cpu(&cpu_b);
        let err_b_col = collect_gumbel_pvi_episodes(&data, &mut ev_b, 1, 2, 42)
            .err()
            .expect("expected root critic NaN error in collect_gumbel_pvi_episodes");
        assert!(
            err_b_col.to_string().contains("non-finite"),
            "unexpected err_b_col: {err_b_col}"
        );
        let mut cfg_b = base_test_train_config(dir.clone());
        cfg_b.sims = 2;
        cfg_b.eval_episodes = 0;
        let err_b_tr = run_training(&data, &cfg_b, Some(&root_nan_path)).unwrap_err();
        assert!(
            err_b_tr.to_string().contains("non-finite"),
            "unexpected err_b_tr: {err_b_tr}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_collect_and_eval_complete_all_episodes_without_drops() {
        if !pukey_cuda::is_available() {
            return;
        }
        let data = GameData::load_default().unwrap();
        tch::manual_seed(777);
        let net = PolicyValueNet::new_with_arch(Device::Cuda(0), crate::model::TEST_SMALL_ARCH);
        let cpu_net = cpu_net_from_model(&net);
        let mut srv = GpuEvalServer::capture(0, &net, CaptureMode::ActorCritic);

        const EPS: usize = 16;
        const SIMS: usize = 8;
        const SEED: u64 = 42;

        let mut gpu_ev = WaveEvaluator::Gpu(&mut srv);
        let gpu_col = collect_gumbel_pvi_episodes(&data, &mut gpu_ev, EPS, SIMS, SEED).unwrap();
        let (gpu_sum, _) = eval_search_with_evaluator(&data, &mut gpu_ev, EPS, SIMS, SEED, None);

        let mut cpu_ev = WaveEvaluator::Cpu(&cpu_net);
        let cpu_col = collect_gumbel_pvi_episodes(&data, &mut cpu_ev, EPS, SIMS, SEED).unwrap();
        let (cpu_sum, _) = eval_search_with_evaluator(&data, &mut cpu_ev, EPS, SIMS, SEED, None);

        assert_eq!(gpu_col.episodes, EPS);
        assert_eq!(cpu_col.episodes, EPS);
        assert_eq!(gpu_sum.episodes, EPS);
        assert_eq!(cpu_sum.episodes, EPS);
        assert!(gpu_col.waves > 0);
        assert_eq!(gpu_col.round_sum, cpu_col.round_sum);
        assert_eq!(gpu_col.clears, cpu_col.clears);
        assert_eq!(gpu_col.no_deaths, cpu_col.no_deaths);
        assert_eq!(gpu_sum.mean_round, cpu_sum.mean_round);
        assert_eq!(gpu_sum.clear_rate, cpu_sum.clear_rate);
        assert_eq!(gpu_sum.zero_death_rate, cpu_sum.zero_death_rate);
    }
}
