use anyhow::{Context, Result};
use pukey_cuda::{CudaEvent, CudaGraph, GraphPool, PinnedBoolBuf, PinnedF32Buf};
use pukey_engine::Val5;
use pukey_engine::search::{
    MIN_SEARCH_SIMS, TreeSearch, WaveBatch, is_toast_action, run_search_cpu_checked,
    validate_search_decision,
};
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
const MAX_STEPS_PER_EPOCH: usize = 128;
const CRITIC_REPLAY_ITERS: usize = 4;
const MAX_ROUNDS: usize = 99;
const CRITIC_MAX_SAMPLES_PER_ROUND: usize = 10;
const CRITIC_MAX_SAMPLES_PER_EP: usize = MAX_ROUNDS * CRITIC_MAX_SAMPLES_PER_ROUND;
const ROUND_WEIGHT_HALF_SCALE: f64 = 8.0;
const SHOP_WEIGHT_MULT: f64 = 4.0;
const ZERO_LP_WEIGHT_MULT: f64 = 3.0;
const MAX_CRITIC_REPLAY_BYTES: usize = 4_000_000_000;
const CRITIC_LABEL_SMOOTH: f64 = 1.0e-4;
const CRITIC_TOAST_SCALE: f64 = 1.0 / 40.0;

/// Pure `F_t`-measurable state importance weight flattening step-count imbalance across rounds
/// `1..=99`, `SoulShop`, and last-life (`lp <= 0`) states without depending on future trajectory
/// length or episode outcome.
#[inline]
pub(crate) fn state_importance_weight(round: usize, phase: Phase, lp: i32) -> f64 {
    let r = round.clamp(1, MAX_ROUNDS) as f64;
    let mut w = ROUND_WEIGHT_HALF_SCALE / (r + (ROUND_WEIGHT_HALF_SCALE - 1.0));
    if phase == Phase::SoulShop {
        w *= SHOP_WEIGHT_MULT;
    }
    if lp <= 0 {
        w *= ZERO_LP_WEIGHT_MULT;
    }
    w
}

#[derive(Clone, Debug)]
pub(crate) struct ReservoirObs {
    pub(crate) step_idx: usize,
    pub(crate) weight: f32,
    pub(crate) obs: [f32; OBS_DIM],
}

const EVENT_TOAST: u8 = 1 << 0;
const EVENT_ROUND_CLEARED: u8 = 1 << 1;
const EVENT_PLAYER_BUSTED: u8 = 1 << 2;
const EVENT_DONE: u8 = 1 << 3;
const EVENT_CLEARED: u8 = 1 << 4;

#[derive(Clone)]
pub struct TrainConfig {
    pub iters: usize,
    pub episodes_per_iter: usize,
    pub sims: usize,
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
    weight: f32,
    is_shop: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct CriticSample {
    pub(crate) obs: [f32; OBS_DIM],
    pub(crate) y_c: f32,
    pub(crate) y_n: f32,
    pub(crate) y_r: f32,
    pub(crate) y_w: f32,
    pub(crate) y_t: f32,
    pub(crate) ht_weight: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct McStepEvent {
    pub(crate) busts_so_far: u16,
    pub(crate) flags: u8,
}

impl McStepEvent {
    #[inline]
    pub(crate) fn from_step(
        busts_so_far: u16,
        is_toast: bool,
        res: &pukey_sim::StepResult,
    ) -> Self {
        let mut flags = 0u8;
        if is_toast {
            flags |= EVENT_TOAST;
        }
        if res.round_cleared {
            flags |= EVENT_ROUND_CLEARED;
        }
        if res.player_busted {
            flags |= EVENT_PLAYER_BUSTED;
        }
        if res.done {
            flags |= EVENT_DONE;
        }
        if res.cleared {
            flags |= EVENT_CLEARED;
        }
        Self {
            busts_so_far,
            flags,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct McStepTargets {
    pub(crate) y_c: f32,
    pub(crate) y_n: f32,
    pub(crate) rem_rounds: u16,
    pub(crate) y_w: f32,
    pub(crate) y_t: u32,
}

pub(crate) struct McReverseAcc {
    y_c: f32,
    final_cleared: bool,
    final_busts: u16,
    next_won: bool,
    next_rem_toasts: u32,
    next_rem_rounds: u16,
}

impl McReverseAcc {
    #[inline]
    pub(crate) fn new(final_cleared: bool, final_busts: u16) -> Self {
        Self {
            y_c: if final_cleared { 1.0 } else { 0.0 },
            final_cleared,
            final_busts,
            next_won: false,
            next_rem_toasts: 0,
            next_rem_rounds: 0,
        }
    }

    #[inline]
    pub(crate) fn step_rev(&mut self, ev: McStepEvent) -> McStepTargets {
        let toast_d = u32::from((ev.flags & EVENT_TOAST) != 0);
        let (y_w, y_t) = if (ev.flags & (EVENT_CLEARED | EVENT_ROUND_CLEARED)) != 0 {
            self.next_won = true;
            self.next_rem_toasts = toast_d;
            self.next_rem_rounds = self.next_rem_rounds.saturating_add(1).min(99);
            (1.0f32, toast_d)
        } else if (ev.flags & (EVENT_PLAYER_BUSTED | EVENT_DONE)) != 0 {
            self.next_won = false;
            self.next_rem_toasts = 0;
            (0.0f32, 0)
        } else if self.next_won {
            self.next_rem_toasts = self.next_rem_toasts.saturating_add(toast_d);
            (1.0f32, self.next_rem_toasts)
        } else {
            (0.0f32, 0)
        };
        let y_n = if self.final_cleared && self.final_busts == ev.busts_so_far {
            1.0f32
        } else {
            0.0f32
        };
        McStepTargets {
            y_c: self.y_c,
            y_n,
            rem_rounds: self.next_rem_rounds,
            y_w,
            y_t,
        }
    }
}

/// Unbiased uniform integer in `[0, upper)` via Lemire rejection sampling.
#[inline]
fn gen_range_unbiased(rng: &mut Rng, upper: usize) -> usize {
    assert!(upper > 0, "gen_range_unbiased requires upper > 0");
    let n = upper as u64;
    if n == 1 {
        return 0;
    }
    let threshold = n.wrapping_neg() % n;
    loop {
        let m = (rng.next_u64() as u128) * (n as u128);
        if (m as u64) >= threshold {
            return (m >> 64) as usize;
        }
    }
}

#[derive(Default)]
struct CriticRingSlot {
    chunks: Vec<Vec<CriticSample>>,
    offsets: Vec<usize>,
    len: usize,
}

struct CriticReplayRing {
    slots: [CriticRingSlot; CRITIC_REPLAY_ITERS],
    clean_ep_weight_sum: [f64; CRITIC_REPLAY_ITERS],
    clean_ep_weight_sq_sum: [f64; CRITIC_REPLAY_ITERS],
    head: usize,
    total_samples: usize,
    total_ht_weight: f64,
    row_scale: f32,
}

impl CriticReplayRing {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| CriticRingSlot::default()),
            clean_ep_weight_sum: [0.0; CRITIC_REPLAY_ITERS],
            clean_ep_weight_sq_sum: [0.0; CRITIC_REPLAY_ITERS],
            head: 0,
            total_samples: 0,
            total_ht_weight: 0.0,
            row_scale: 1.0,
        }
    }

    fn recompute_totals(&mut self) {
        let mut total_samples = 0usize;
        let mut total_ht_weight = 0.0f64;
        for s in &self.slots {
            total_samples += s.len;
            for chunk in &s.chunks {
                for row in chunk {
                    total_ht_weight += f64::from(row.ht_weight);
                }
            }
        }
        self.total_samples = total_samples;
        self.total_ht_weight = total_ht_weight;
        self.row_scale = if total_samples > 0 && total_ht_weight > 0.0 {
            (total_samples as f64 / total_ht_weight) as f32
        } else {
            0.0
        };
    }

    /// Evicts the oldest FIFO slot before collecting the next iteration so peak memory stays
    /// bounded to 3 resident slots plus active collection buffers.
    fn evict_next_slot(&mut self) {
        let slot = self.head;
        self.slots[slot] = CriticRingSlot::default();
        self.clean_ep_weight_sum[slot] = 0.0;
        self.clean_ep_weight_sq_sum[slot] = 0.0;
        self.recompute_totals();
    }

    fn push_iter(
        &mut self,
        chunks: Vec<Vec<CriticSample>>,
        clean_ep_weight_sum: f64,
        clean_ep_weight_sq_sum: f64,
    ) {
        let slot = self.head;
        let non_empty = chunks.iter().filter(|c| !c.is_empty()).count();
        let mut kept = Vec::with_capacity(non_empty);
        let mut offsets = Vec::with_capacity(non_empty);
        let mut len = 0usize;
        for chunk in chunks {
            if !chunk.is_empty() {
                len += chunk.len();
                kept.push(chunk);
                offsets.push(len);
            }
        }
        self.slots[slot] = CriticRingSlot {
            chunks: kept,
            offsets,
            len,
        };
        self.clean_ep_weight_sum[slot] = clean_ep_weight_sum;
        self.clean_ep_weight_sq_sum[slot] = clean_ep_weight_sq_sum;
        self.head = (self.head + 1) % CRITIC_REPLAY_ITERS;
        self.recompute_totals();
    }

    #[inline]
    fn total_len(&self) -> usize {
        self.total_samples
    }

    #[inline]
    fn row_scale(&self) -> f32 {
        self.row_scale
    }

    #[inline]
    fn get(&self, mut flat_idx: usize) -> &CriticSample {
        for s in &self.slots {
            if flat_idx < s.len {
                let c_idx = s.offsets.partition_point(|&end| end <= flat_idx);
                let prev_end = if c_idx == 0 { 0 } else { s.offsets[c_idx - 1] };
                return &s.chunks[c_idx][flat_idx - prev_end];
            }
            flat_idx -= s.len;
        }
        unreachable!("CriticReplayRing index out of bounds");
    }

    fn stats(&self) -> (f64, f64, f64) {
        if self.total_samples == 0 || self.total_ht_weight <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let scale = 1.0 / self.total_ht_weight;
        let mut h_r = 0.0f64;
        let mut win_crt = 0.0f64;
        for s in &self.slots {
            for chunk in &s.chunks {
                for row in chunk {
                    let p = f64::from(row.ht_weight) * scale;
                    let y = f64::from(row.y_r);
                    if y > 0.0 && y < 1.0 {
                        h_r += p * (-y * y.ln() - (1.0 - y) * (1.0 - y).ln());
                    }
                    win_crt += p * f64::from(row.y_c);
                }
            }
        }
        let sum_w: f64 = self.clean_ep_weight_sum.iter().sum();
        let sum_w_sq: f64 = self.clean_ep_weight_sq_sum.iter().sum();
        let n_eff_ep = if sum_w_sq > 0.0 {
            (sum_w * sum_w) / sum_w_sq
        } else {
            0.0
        };
        (h_r, 100.0 * win_crt, n_eff_ep)
    }
}

#[derive(Default)]
struct CollectedBatch {
    actor_samples: Vec<ActorSample>,
    critic_chunks: Vec<Vec<CriticSample>>,
    critic_samples_len: usize,
    shop_actor_samples: usize,
    episodes: usize,
    clears: usize,
    clean_ep_count: usize,
    clean_ep_clears: usize,
    clean_ep_incomplete: usize,
    explored_ep_count: usize,
    explored_ep_clears: usize,
    explored_ep_incomplete: usize,
    no_deaths: usize,
    incomplete: usize,
    turn80_entries: usize,
    round_sum: usize,
    toasts_sum: usize,
    clean_ep_weight_sum: f64,
    clean_ep_weight_sq_sum: f64,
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
        for chunk in other.critic_chunks {
            if !chunk.is_empty() {
                self.critic_samples_len += chunk.len();
                self.critic_chunks.push(chunk);
            }
        }
        self.shop_actor_samples += other.shop_actor_samples;
        self.episodes += other.episodes;
        self.clears += other.clears;
        self.clean_ep_count += other.clean_ep_count;
        self.clean_ep_clears += other.clean_ep_clears;
        self.clean_ep_incomplete += other.clean_ep_incomplete;
        self.explored_ep_count += other.explored_ep_count;
        self.explored_ep_clears += other.explored_ep_clears;
        self.explored_ep_incomplete += other.explored_ep_incomplete;
        self.no_deaths += other.no_deaths;
        self.incomplete += other.incomplete;
        self.turn80_entries += other.turn80_entries;
        self.round_sum += other.round_sum;
        self.toasts_sum += other.toasts_sum;
        self.clean_ep_weight_sum += other.clean_ep_weight_sum;
        self.clean_ep_weight_sq_sum += other.clean_ep_weight_sq_sum;
        self.waves += other.waves;
        self.total_crit_rows += other.total_crit_rows;
        self.total_act_rows += other.total_act_rows;
        self.pa_secs += other.pa_secs;
        self.sub_secs += other.sub_secs;
        self.wait_secs += other.wait_secs;
        self.tail_waves += other.tail_waves;
    }
}

/// Computes exact undiscounted reverse-pass MC targets `(Y_C, Y_N, Y_R, Y_W, Y_T)` over compact
/// clean (`g = 0`) events, emitting caller-weighted samples strictly for stratified reservoir rows.
pub(crate) fn compute_episode_mc_targets(
    events: &[McStepEvent],
    res_obs: &mut [ReservoirObs],
    final_cleared: bool,
    final_busts: u16,
    out: &mut Vec<CriticSample>,
) {
    let l_i = events.len();
    let m_i = res_obs.len();
    if l_i == 0 || m_i == 0 {
        return;
    }
    res_obs.sort_unstable_by_key(|e| e.step_idx);
    let mut acc = McReverseAcc::new(final_cleared, final_busts);
    let mut cursor = m_i;

    for (idx, &ev) in events.iter().enumerate().rev() {
        let targets = acc.step_rev(ev);
        if cursor > 0 && res_obs[cursor - 1].step_idx == idx {
            cursor -= 1;
            let y_r = if targets.rem_rounds >= 99 {
                1.0f32
            } else {
                (targets.rem_rounds as f64 / 99.0) as f32
            };
            out.push(CriticSample {
                obs: res_obs[cursor].obs,
                y_c: targets.y_c,
                y_n: targets.y_n,
                y_r,
                y_w: targets.y_w,
                y_t: targets.y_t as f32,
                ht_weight: res_obs[cursor].weight,
            });
        }
    }
    debug_assert_eq!(cursor, 0, "reservoir step index missing from events");
}

/// Weighted FP32 Actor cross-entropy loss normalized by valid row count `sum(w > 0)`.
pub(crate) fn masked_actor_loss(
    log_probs: &Tensor,
    target_pi: &Tensor,
    weights: &Tensor,
) -> Tensor {
    let lp = log_probs.to_kind(Kind::Float);
    let pi = target_pi.to_kind(Kind::Float);
    let w = weights.to_kind(Kind::Float);
    let valid_cnt = w.gt(0.0).to_kind(Kind::Float).sum(Kind::Float);
    let denom = valid_cnt.where_scalarother(&valid_cnt.gt(0.0), 1.0);
    // Avoid `0.0 * (-1.0e9)` or `0.0 * (-inf)` contributions on masked actions.
    let safe_lp = lp.where_scalarother(&pi.gt(0.0), 0.0);
    let row_ce = -(pi * safe_lp).sum_dim_intlist([-1].as_slice(), false, Kind::Float);
    (row_ce * &w).sum(Kind::Float) / denom
}

/// Weighted FP32 5-head physical `Val5 = (C, N, R, W, M)` Critic loss normalized by valid row
/// count `sum(w > 0)`, with `1e-4` smoothing on `C`/`N` targets only and unsmoothed `0/1`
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

    let valid_cnt = w.gt(0.0).to_kind(Kind::Float).sum(Kind::Float);
    let denom = valid_cnt.where_scalarother(&valid_cnt.gt(0.0), 1.0);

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
    let l_t = {
        // Mask before squaring so extreme finite z_t on zero-weight rows cannot turn inf * 0 into NaN.
        let t_scaled = (z_t.softplus() - &yt) * CRITIC_TOAST_SCALE;
        let safe_t_scaled = t_scaled.where_scalarother(&m_t.gt(0.0), 0.0);
        (safe_t_scaled.square() * &m_t).sum(Kind::Float) / denom
    };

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

fn validate_critic_memory_budget(episodes_per_iter: usize, minibatch_size: usize) -> Result<()> {
    let i64_max = i64::MAX as usize;
    if minibatch_size > i64_max
        || minibatch_size
            .checked_mul(OBS_DIM)
            .is_none_or(|v| v > i64_max)
        || minibatch_size
            .checked_mul(NUM_ACTIONS)
            .is_none_or(|v| v > i64_max)
    {
        anyhow::bail!("minibatch_size={minibatch_size} exceeds tensor element limits");
    }
    let ev_cap_per_ep = MAX_EPISODE_STEPS_SAFETY
        .checked_next_power_of_two()
        .ok_or_else(|| anyhow::anyhow!("critic event capacity overflow"))?;
    let ev_bytes_per_ep = ev_cap_per_ep
        .checked_mul(std::mem::size_of::<McStepEvent>())
        .ok_or_else(|| anyhow::anyhow!("critic event byte estimate overflow"))?;
    let ep_sample_bytes = CRITIC_MAX_SAMPLES_PER_EP
        .checked_mul(std::mem::size_of::<CriticSample>())
        .ok_or_else(|| anyhow::anyhow!("critic per-episode sample byte overflow"))?;
    let ep_res_bytes = CRITIC_MAX_SAMPLES_PER_EP
        .checked_mul(std::mem::size_of::<ReservoirObs>())
        .and_then(|v| {
            v.checked_add(MAX_ROUNDS.checked_mul(std::mem::size_of::<Vec<ReservoirObs>>())?)
        })
        .ok_or_else(|| anyhow::anyhow!("critic reservoir byte estimate overflow"))?;
    let chunk_meta_sz = std::mem::size_of::<Vec<CriticSample>>() + std::mem::size_of::<usize>();
    let per_slot_ep_bytes = ep_sample_bytes
        .checked_add(chunk_meta_sz)
        .ok_or_else(|| anyhow::anyhow!("critic slot metadata byte overflow"))?;
    let slot_bytes = episodes_per_iter
        .checked_mul(per_slot_ep_bytes)
        .ok_or_else(|| anyhow::anyhow!("critic slot byte estimate overflow"))?;
    let staging_bytes = 3usize
        .checked_mul(minibatch_size)
        .and_then(|v| v.checked_mul(std::mem::size_of::<CriticSample>()))
        .ok_or_else(|| anyhow::anyhow!("critic staging byte estimate overflow"))?;

    // Phase A: collection after evict_next_slot (3 old slots + active/finishing current iter).
    let per_active_ep_bytes = ev_bytes_per_ep
        .checked_add(ep_res_bytes)
        .and_then(|v| v.checked_add(ep_sample_bytes))
        .and_then(|v| v.checked_add(2 * chunk_meta_sz))
        .ok_or_else(|| anyhow::anyhow!("critic active episode byte overflow"))?;
    let phase_a = (CRITIC_REPLAY_ITERS - 1)
        .checked_mul(slot_bytes)
        .and_then(|v| v.checked_add(episodes_per_iter.checked_mul(per_active_ep_bytes)?))
        .and_then(|v| v.checked_add(staging_bytes))
        .ok_or_else(|| anyhow::anyhow!("critic phase-A budget overflow"))?;

    // Phase B: training epoch (4 full slots + index array + staging).
    let max_ring_samples = CRITIC_REPLAY_ITERS
        .checked_mul(episodes_per_iter)
        .and_then(|v| v.checked_mul(CRITIC_MAX_SAMPLES_PER_EP))
        .ok_or_else(|| anyhow::anyhow!("critic replay sample count overflow"))?;
    let index_bytes = max_ring_samples
        .checked_mul(std::mem::size_of::<usize>())
        .ok_or_else(|| anyhow::anyhow!("critic index byte estimate overflow"))?;
    let phase_b = CRITIC_REPLAY_ITERS
        .checked_mul(slot_bytes)
        .and_then(|v| v.checked_add(index_bytes))
        .and_then(|v| v.checked_add(staging_bytes))
        .ok_or_else(|| anyhow::anyhow!("critic phase-B budget overflow"))?;

    let total_bytes = phase_a.max(phase_b);
    if total_bytes > MAX_CRITIC_REPLAY_BYTES {
        anyhow::bail!(
            "critic replay memory budget exceeded: {total_bytes} bytes (phase_a={phase_a}, phase_b={phase_b}) > {MAX_CRITIC_REPLAY_BYTES} bytes for episodes_per_iter={episodes_per_iter}, minibatch_size={minibatch_size}"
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
    if cfg.sims < MIN_SEARCH_SIMS {
        anyhow::bail!("--sims must be >= {MIN_SEARCH_SIMS} (got {})", cfg.sims);
    }
    if cfg.minibatch_size == 0 {
        anyhow::bail!("--minibatch-size must be >= 1");
    }
    if cfg.eval_every == 0 {
        anyhow::bail!("--eval-every must be >= 1");
    }
    validate_critic_memory_budget(cfg.episodes_per_iter, cfg.minibatch_size)?;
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
    is_explored: bool,
    st: ChallengeState,
    gumbel_rng: Option<Rng>,
    reservoir_rng: Rng,
    switch_round: Option<usize>,
    clean_mode: bool,
    in_turn80: bool,
    turn80_entries: usize,
    toasts: usize,
    steps: usize,
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    clean_events: Vec<McStepEvent>,
    clean_round_counts: [usize; MAX_ROUNDS],
    clean_round_res: Vec<Vec<ReservoirObs>>,
    actor_samples: Vec<ActorSample>,
    shop_actor_samples: usize,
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
        let is_explored = ep_idx % 2 == 1;
        let (gumbel_rng, switch_round, clean_mode) = if is_explored {
            let mut rng = Rng::new(seed ^ 0xd1b5_4a32_d192_ed03);
            let sr = if rng.chance_f32(0.5) {
                1 + gen_range_unbiased(&mut rng, 18)
            } else {
                19 + gen_range_unbiased(&mut rng, 81)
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
            is_explored,
            st,
            gumbel_rng,
            reservoir_rng: Rng::new(seed ^ 0x94d0_49bb_1331_11eb),
            switch_round,
            clean_mode,
            in_turn80: false,
            turn80_entries: 0,
            toasts: 0,
            steps: 0,
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            clean_events: Vec::with_capacity(256),
            clean_round_counts: [0; MAX_ROUNDS],
            clean_round_res: vec![Vec::new(); MAX_ROUNDS],
            actor_samples: Vec::with_capacity(128),
            shop_actor_samples: 0,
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
        let pre_round = self.st.round;
        let pre_phase = self.st.phase;
        let pre_lp = self.st.lp;
        let step_alpha = state_importance_weight(pre_round, pre_phase, pre_lp) as f32;
        if let Some(pi_imp) = choice_pi {
            let is_shop = pre_phase == Phase::SoulShop;
            if is_shop {
                self.shop_actor_samples += 1;
            }
            self.actor_samples.push(ActorSample {
                obs: self.obs,
                mask: self.mask,
                target_pi: pi_imp,
                weight: step_alpha,
                is_shop,
            });
        }
        let is_toast = is_toast_action(&self.st, act);
        if is_toast {
            self.toasts += 1;
        }
        let busts_so_far = self.st.total_busts;
        debug_assert_eq!(self.clean_mode, self.gumbel_rng.is_none());
        let clean_mc = self.clean_mode;
        let res = self.st.step(data, act);
        self.steps += 1;
        if clean_mc {
            let t = self.clean_events.len();
            self.clean_events
                .push(McStepEvent::from_step(busts_so_far, is_toast, &res));
            let r_idx = pre_round.clamp(1, MAX_ROUNDS) - 1;
            let r_cnt = self.clean_round_counts[r_idx];
            self.clean_round_counts[r_idx] = r_cnt + 1;
            let bucket = &mut self.clean_round_res[r_idx];
            if bucket.len() < CRITIC_MAX_SAMPLES_PER_ROUND {
                bucket.push(ReservoirObs {
                    step_idx: t,
                    weight: step_alpha,
                    obs: self.obs,
                });
            } else {
                let j = gen_range_unbiased(&mut self.reservoir_rng, r_cnt + 1);
                if j < CRITIC_MAX_SAMPLES_PER_ROUND {
                    bucket[j] = ReservoirObs {
                        step_idx: t,
                        weight: step_alpha,
                        obs: self.obs,
                    };
                }
            }
        }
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

    fn finish_into(mut self, batch: &mut CollectedBatch) {
        batch.episodes += 1;
        batch.turn80_entries += self.turn80_entries;
        batch.round_sum += self.st.round;
        batch.toasts_sum += self.toasts;
        batch.shop_actor_samples += self.shop_actor_samples;
        batch.actor_samples.extend(self.actor_samples);
        if self.is_explored {
            batch.explored_ep_count += 1;
        } else {
            batch.clean_ep_count += 1;
        }
        if self.st.is_terminal() {
            let cleared = matches!(self.st.phase, Phase::Terminal { cleared: true });
            if cleared {
                if self.is_explored {
                    batch.explored_ep_clears += 1;
                } else {
                    batch.clean_ep_clears += 1;
                }
                batch.clears += 1;
                if self.st.total_busts == 0 {
                    batch.no_deaths += 1;
                }
            }
            let total_res: usize = self.clean_round_res.iter().map(Vec::len).sum();
            let mut flat_res = Vec::with_capacity(total_res);
            for r_idx in 0..MAX_ROUNDS {
                let bucket = &mut self.clean_round_res[r_idx];
                if bucket.is_empty() {
                    continue;
                }
                let ht_r = self.clean_round_counts[r_idx] as f64 / bucket.len() as f64;
                for mut entry in bucket.drain(..) {
                    entry.weight = (f64::from(entry.weight) * ht_r) as f32;
                    flat_res.push(entry);
                }
            }
            let mut local_critic = Vec::with_capacity(flat_res.len());
            compute_episode_mc_targets(
                &self.clean_events,
                &mut flat_res,
                cleared,
                self.st.total_busts,
                &mut local_critic,
            );
            debug_assert_eq!(local_critic.capacity(), local_critic.len());
            let ep_w: f64 = local_critic.iter().map(|s| f64::from(s.ht_weight)).sum();
            batch.clean_ep_weight_sum += ep_w;
            batch.clean_ep_weight_sq_sum += ep_w * ep_w;
            if !local_critic.is_empty() {
                batch.critic_samples_len += local_critic.len();
                if batch.critic_chunks.capacity() == 0 {
                    batch.critic_chunks.reserve_exact(1);
                }
                batch.critic_chunks.push(local_critic);
            }
        } else {
            // Catastrophic safety-cap episodes never contaminate critic MC targets, while still
            // staying inside assigned cohort denominators.
            batch.incomplete += 1;
            if self.is_explored {
                batch.explored_ep_incomplete += 1;
            } else {
                batch.clean_ep_incomplete += 1;
            }
        }
    }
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
        let total_actor: usize = parts.iter().map(|p| p.actor_samples.len()).sum();
        out.actor_samples = Vec::with_capacity(total_actor);
        out.critic_chunks = Vec::with_capacity(episodes);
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
        let (nc, na) = match apply_and_prepare_train_group(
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
        ) {
            Ok(dims) => dims,
            Err(err) => {
                srv.discard_wave_slots();
                return Err(err);
            }
        };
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
    let total_actor: usize = completed.iter().map(|(_, p)| p.actor_samples.len()).sum();
    out.actor_samples = Vec::with_capacity(total_actor);
    out.critic_chunks = Vec::with_capacity(episodes);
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

/// Samples `min(n, clamp(n/mb, 1, max_steps) * mb)` indices proportional to `weights`, falling
/// back to an exact uniform permutation without replacement when `used == n` or weights are invalid.
fn sample_weighted_epoch_indices(
    weights: &[f32],
    mb: usize,
    max_steps: usize,
    rng: &mut Rng,
) -> Vec<usize> {
    let n = weights.len();
    if n == 0 {
        return Vec::new();
    }
    let steps = (n / mb).clamp(1, max_steps);
    let used = n.min(steps * mb);
    if used == n {
        return sample_epoch_indices(n, mb, max_steps, rng);
    }
    let mut cdf = Vec::with_capacity(n);
    let mut total = 0.0f64;
    for &w in weights {
        let wf = f64::from(w);
        if wf.is_finite() && wf > 0.0 {
            total += wf;
        }
        cdf.push(total);
    }
    if !(total.is_finite() && total > 0.0) {
        return sample_epoch_indices(n, mb, max_steps, rng);
    }
    let mut idxs = Vec::with_capacity(used);
    let scale = 1.0 / ((1u64 << 53) as f64);
    for _ in 0..used {
        let u = ((rng.next_u64() >> 11) as f64) * scale;
        let target = u * total;
        let idx = cdf.partition_point(|&c| c <= target).min(n - 1);
        idxs.push(idx);
    }
    idxs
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
        let j = i + gen_range_unbiased(rng, n - i);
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
                val_s[row] = 1.0;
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
        ring: &CriticReplayRing,
        indices: &[usize],
        critic_opt: &mut FlatAdamW,
        lr: f64,
    ) -> (f64, [f64; 5], usize) {
        let num_steps = indices.len().div_ceil(self.mb);
        if num_steps == 0 {
            return (0.0, [0.0; 5], 0);
        }
        let row_scale = ring.row_scale();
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
                let s = ring.get(si);
                obs_s[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
                yc_s[row] = s.y_c;
                yn_s[row] = s.y_n;
                yr_s[row] = s.y_r;
                yw_s[row] = s.y_w;
                yt_s[row] = s.y_t;
                val_s[row] = s.ht_weight * row_scale;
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
        let weights = vec![1.0f32; b];
        for (row, &si) in chunk.iter().enumerate() {
            let s = &samples[si];
            obs[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
            mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&s.mask);
            pi[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&s.target_pi);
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
    ring: &CriticReplayRing,
    indices: &[usize],
    mb: usize,
    lr: f64,
    dev: Device,
) -> (f64, [f64; 5], usize) {
    if indices.is_empty() {
        return (0.0, [0.0; 5], 0);
    }
    let row_scale = ring.row_scale();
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
            let s = ring.get(si);
            obs[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&s.obs);
            yc[row] = s.y_c;
            yn[row] = s.y_n;
            yr[row] = s.y_r;
            yw[row] = s.y_w;
            yt[row] = s.y_t;
            weights[row] = s.ht_weight * row_scale;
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
) -> Result<EvalSummary> {
    match cfg.device {
        Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
            let mut srv = GpuEvalServer::capture(dev_idx, net, CaptureMode::ActorCritic);
            let mut ev = WaveEvaluator::Gpu(&mut srv);
            Ok(eval_search_with_evaluator(
                data,
                &mut ev,
                cfg.eval_episodes,
                cfg.sims,
                eval_seed,
                None,
            )?
            .0)
        }
        _ => {
            let cpu_net = cpu_net_from_model(net);
            let mut ev = WaveEvaluator::Cpu(&cpu_net);
            Ok(eval_search_with_evaluator(
                data,
                &mut ev,
                cfg.eval_episodes,
                cfg.sims,
                eval_seed,
                None,
            )?
            .0)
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
    let mut best_summary: Option<EvalSummary> = if cfg.eval_episodes > 0 {
        let init_summary = eval_net_baseline_search(data, &net, cfg, eval_seed)?;
        println!(
            "  [init:{}] eps={} inc={} t80={} clr={:.1}% nd={:.1}% mean_r={:.2} t/R={:.2} wall={:.2}s",
            init_summary.agent,
            init_summary.episodes,
            init_summary.incomplete,
            init_summary.turn80_entries,
            100.0 * init_summary.clear_rate,
            100.0 * init_summary.zero_death_rate,
            init_summary.mean_round,
            init_summary.mean_turns_per_round,
            init_summary.wall_secs,
        );
        let mut incumbent = is_valid_eval(&init_summary).then_some(init_summary);
        let best_path = cfg.out_dir.join("best.ot");
        if best_path.exists() {
            let same_file = resume.is_some_and(|resume_path| {
                std::fs::canonicalize(resume_path)
                    .ok()
                    .zip(std::fs::canonicalize(&best_path).ok())
                    .is_some_and(|(a, b)| a == b)
            });
            if !same_file {
                let best_net = PolicyValueNet::load_from_path(&best_path, cfg.device, None)?;
                let existing_best = eval_net_baseline_search(data, &best_net, cfg, eval_seed)?;
                println!(
                    "  [existing-best:{}] eps={} inc={} t80={} clr={:.1}% nd={:.1}% mean_r={:.2} t/R={:.2} wall={:.2}s",
                    existing_best.agent,
                    existing_best.episodes,
                    existing_best.incomplete,
                    existing_best.turn80_entries,
                    100.0 * existing_best.clear_rate,
                    100.0 * existing_best.zero_death_rate,
                    existing_best.mean_round,
                    existing_best.mean_turns_per_round,
                    existing_best.wall_secs,
                );
                if is_valid_eval(&existing_best)
                    && incumbent
                        .as_ref()
                        .is_none_or(|b| is_better_eval(&existing_best, b))
                {
                    incumbent = Some(existing_best);
                }
            }
        }
        incumbent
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
    let mut critic_ring = CriticReplayRing::new();

    for iter in 1..=cfg.iters {
        let t0 = Instant::now();
        let iter_seed = cfg
            .seed
            .wrapping_add((iter as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
        // Evict the oldest FIFO slot before collecting so peak critic memory stays capped.
        critic_ring.evict_next_slot();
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
        let a_total = collected.actor_samples.len();
        let c_iter_len = collected.critic_samples_len;
        let shop_raw_pct = if a_total > 0 {
            100.0 * collected.shop_actor_samples as f64 / a_total as f64
        } else {
            0.0
        };
        critic_ring.push_iter(
            collected.critic_chunks,
            collected.clean_ep_weight_sum,
            collected.clean_ep_weight_sq_sum,
        );
        let (h_r, win_crt_pct, n_eff_ep) = critic_ring.stats();

        let (act_loss, a_steps, shop_eff_pct) = if !collected.actor_samples.is_empty() {
            let act_weights: Vec<f32> = collected.actor_samples.iter().map(|s| s.weight).collect();
            let a_idx =
                sample_weighted_epoch_indices(&act_weights, mb, MAX_STEPS_PER_EPOCH, &mut rng);
            let shop_eff_cnt = a_idx
                .iter()
                .filter(|&&i| collected.actor_samples[i].is_shop)
                .count();
            let shop_eff_pct = if !a_idx.is_empty() {
                100.0 * shop_eff_cnt as f64 / a_idx.len() as f64
            } else {
                0.0
            };
            let (loss, steps) = match pvi_graphs.as_mut() {
                Some(g) => {
                    g.train_actor_epoch(&collected.actor_samples, &a_idx, &mut actor_opt, lr_a)
                }
                None => train_actor_epoch_eager(
                    &net,
                    &mut actor_opt,
                    &collected.actor_samples,
                    &a_idx,
                    mb,
                    lr_a,
                    cfg.device,
                ),
            };
            (loss, steps, shop_eff_pct)
        } else {
            (0.0, 0, 0.0)
        };
        let (crt_loss, crt_heads, c_steps) = if critic_ring.total_len() > 0 {
            let c_idx =
                sample_epoch_indices(critic_ring.total_len(), mb, MAX_STEPS_PER_EPOCH, &mut rng);
            match pvi_graphs.as_mut() {
                Some(g) => g.train_critic_epoch(&critic_ring, &c_idx, &mut critic_opt, lr_c),
                None => train_critic_epoch_eager(
                    &net,
                    &mut critic_opt,
                    &critic_ring,
                    &c_idx,
                    mb,
                    lr_c,
                    cfg.device,
                ),
            }
        } else {
            (0.0, [0.0; 5], 0)
        };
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
        let clean_clr_pct = if collected.clean_ep_count > 0 {
            100.0 * collected.clean_ep_clears as f64 / collected.clean_ep_count as f64
        } else {
            0.0
        };
        let exp_clr_pct = if collected.explored_ep_count > 0 {
            100.0 * collected.explored_ep_clears as f64 / collected.explored_ep_count as f64
        } else {
            0.0
        };
        let mean_r = collected.round_sum as f64 / ep_f;
        let t_per_r = collected.toasts_sum as f64 / collected.round_sum.max(1) as f64;
        let w_f = collected.waves.max(1) as f64;
        let avg_c = collected.total_crit_rows as f64 / w_f;
        let avg_a = collected.total_act_rows as f64 / w_f;
        let r_ex = crt_heads[2] - h_r;
        println!(
            "iter {iter:3}/{}: eps={} inc={} t80={} clr={:.1}% clean_clr={clean_clr_pct:.1}%({}/{},inc={}) exp_clr={exp_clr_pct:.1}%({}/{},inc={}) nd={:.1}% mean_r={mean_r:.2} t/R={t_per_r:.2} | act={a_total} crt={c_iter_len} ring={} win_crt={win_crt_pct:.1}% n_eff_ep={n_eff_ep:.1} steps=({a_steps},{c_steps}) shop={shop_raw_pct:.2}%/{shop_eff_pct:.2}% | loss=({act_loss:.4}, {crt_loss:.4}) c_head=({:.4},{:.4},{r_ex:.4},{:.4},{:.4}) lr=({lr_a:.2e}, {lr_c:.2e}) wall={:.2}s (col={col_secs:.2}s[pa={:.2} s={:.2} w={:.2}] upd={upd_secs:.2}s waves={} tail={} avg_b={avg_c:.0}/{avg_a:.0})",
            cfg.iters,
            collected.episodes,
            collected.incomplete,
            collected.turn80_entries,
            100.0 * collected.clears as f64 / ep_f,
            collected.clean_ep_clears,
            collected.clean_ep_count,
            collected.clean_ep_incomplete,
            collected.explored_ep_clears,
            collected.explored_ep_count,
            collected.explored_ep_incomplete,
            100.0 * collected.no_deaths as f64 / ep_f,
            critic_ring.total_len(),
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
                        )?;
                        let c = if !cfg.cliff_states.is_empty() {
                            Some(eval_cliff_with_evaluator(
                                data,
                                Some(&mut ev),
                                &cfg.cliff_states,
                                AgentMode::Search(cfg.sims),
                                eval_seed,
                            )?)
                        } else {
                            None
                        };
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
                        )?;
                        let c = if !cfg.cliff_states.is_empty() {
                            Some(eval_cliff_with_evaluator(
                                data,
                                Some(&mut ev),
                                &cfg.cliff_states,
                                AgentMode::Search(cfg.sims),
                                eval_seed,
                            )?)
                        } else {
                            None
                        };
                        (s, c)
                    }
                };
                // Save latest.ot only after finite eval completes cleanly.
                net.save(&cfg.out_dir.join("latest.ot"))?;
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
            } else {
                net.save(&cfg.out_dir.join("latest.ot"))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::Action;

    fn mk_event(
        busts_so_far: u16,
        toast: bool,
        round_cleared: bool,
        player_busted: bool,
        done: bool,
        cleared: bool,
    ) -> McStepEvent {
        let mut flags = 0u8;
        if toast {
            flags |= EVENT_TOAST;
        }
        if round_cleared {
            flags |= EVENT_ROUND_CLEARED;
        }
        if player_busted {
            flags |= EVENT_PLAYER_BUSTED;
        }
        if done {
            flags |= EVENT_DONE;
        }
        if cleared {
            flags |= EVENT_CLEARED;
        }
        McStepEvent {
            busts_so_far,
            flags,
        }
    }

    #[test]
    fn reverse_mc_targets_match_bellman_across_win_bust_rematch_and_shop() {
        // Sequence of clean steps:
        // 0: Clean R1 toast, player busts (lost attempt)
        // 1: Clean R1 Lose-Shop exit (attempt reset -> continuing to R1 retry win)
        // 2: Clean R1 Draw rematch toast (toast_d = 1.0, continuing)
        // 3: Clean R1 trick decision (toast_d = 0.0, continuing)
        // 4: Clean R1 lethal toast (round_cleared = true, toast_d = 1.0)
        // 5: Clean R2 clear (final cleared = true, total_busts = 1)
        let events = vec![
            mk_event(0, true, false, true, false, false),
            mk_event(1, false, false, false, false, false),
            mk_event(1, true, false, false, false, false),
            mk_event(1, false, false, false, false, false),
            mk_event(1, true, true, false, false, false),
            mk_event(1, true, true, false, true, true),
        ];
        let mut res_obs: Vec<ReservoirObs> = (0..events.len())
            .map(|i| ReservoirObs {
                step_idx: i,
                weight: 1.0,
                obs: [i as f32; OBS_DIM],
            })
            .collect();
        let mut out = Vec::new();
        compute_episode_mc_targets(&events, &mut res_obs, true, 1, &mut out);
        assert_eq!(out.len(), 6);
        assert!(out.iter().all(|s| (s.ht_weight - 1.0).abs() < 1e-6));

        // Output is reversed chronological order: [step5, step4, step3, step2, step1, step0].
        let s5 = &out[0];
        let s4 = &out[1];
        let s3 = &out[2];
        let s2 = &out[3];
        let s1 = &out[4];
        let s0 = &out[5];

        assert_eq!((s5.y_c, s5.y_n, s5.y_w, s5.y_t), (1.0, 1.0, 1.0, 1.0));
        assert_eq!((s4.y_c, s4.y_n, s4.y_w, s4.y_t), (1.0, 1.0, 1.0, 1.0));
        assert_eq!((s3.y_c, s3.y_n, s3.y_w, s3.y_t), (1.0, 1.0, 1.0, 1.0));
        assert_eq!((s2.y_c, s2.y_n, s2.y_w, s2.y_t), (1.0, 1.0, 1.0, 2.0));
        assert_eq!((s1.y_c, s1.y_n, s1.y_w, s1.y_t), (1.0, 1.0, 1.0, 2.0));
        assert_eq!((s0.y_c, s0.y_n, s0.y_w, s0.y_t), (1.0, 0.0, 0.0, 0.0));
        assert!((s5.y_r - (1.0 / 99.0)).abs() < 1e-7);
        assert!((s4.y_r - (2.0 / 99.0)).abs() < 1e-7);
        assert!((s3.y_r - (2.0 / 99.0)).abs() < 1e-7);
        assert!((s2.y_r - (2.0 / 99.0)).abs() < 1e-7);
        assert!((s1.y_r - (2.0 / 99.0)).abs() < 1e-7);
        assert!((s0.y_r - (2.0 / 99.0)).abs() < 1e-7);

        for s in &out {
            assert!(0.0 <= s.y_n && s.y_n <= s.y_c);
            assert!(0.0 <= s.y_r && s.y_r <= 1.0);
            assert!(s.y_w >= 0.0 && s.y_t >= 0.0);
        }

        // Exact integer round accumulation avoids f32 drift over 98 consecutive round clears.
        let mut events_98 = Vec::with_capacity(98);
        for i in 0..98 {
            events_98.push(mk_event(0, true, true, false, i == 97, i == 97));
        }
        let mut res_98 = vec![ReservoirObs {
            step_idx: 0,
            weight: 1.0,
            obs: [0.0; OBS_DIM],
        }];
        let mut out_98 = Vec::new();
        compute_episode_mc_targets(&events_98, &mut res_98, true, 0, &mut out_98);
        assert_eq!(out_98.len(), 1);
        assert_eq!(out_98[0].y_r, (98.0f64 / 99.0) as f32);
    }

    #[test]
    fn reservoir_ht_mc_parity_matches_exact_episode_targets() {
        let data = GameData::load_default().unwrap();
        let l_i = 2500usize;
        let mut events = Vec::with_capacity(l_i);
        for i in 0..l_i {
            let is_last = i + 1 == l_i;
            events.push(mk_event(0, i % 3 == 0, is_last, false, is_last, is_last));
        }
        let mut full_res: Vec<ReservoirObs> = (0..l_i)
            .map(|i| ReservoirObs {
                step_idx: i,
                weight: 1.0,
                obs: [i as f32; OBS_DIM],
            })
            .collect();
        let mut full_out = Vec::new();
        compute_episode_mc_targets(&events, &mut full_res, true, 0, &mut full_out);

        let mut rng = Rng::new(777);
        let mut sub_res: Vec<ReservoirObs> = Vec::with_capacity(CRITIC_MAX_SAMPLES_PER_ROUND);
        for i in 0..l_i {
            if sub_res.len() < CRITIC_MAX_SAMPLES_PER_ROUND {
                sub_res.push(ReservoirObs {
                    step_idx: i,
                    weight: 1.0,
                    obs: [i as f32; OBS_DIM],
                });
            } else {
                let j = gen_range_unbiased(&mut rng, i + 1);
                if j < CRITIC_MAX_SAMPLES_PER_ROUND {
                    sub_res[j] = ReservoirObs {
                        step_idx: i,
                        weight: 1.0,
                        obs: [i as f32; OBS_DIM],
                    };
                }
            }
        }
        let expected_ht = (l_i as f64 / CRITIC_MAX_SAMPLES_PER_ROUND as f64) as f32;
        for entry in &mut sub_res {
            entry.weight = expected_ht;
        }
        let mut sub_out = Vec::new();
        compute_episode_mc_targets(&events, &mut sub_res, true, 0, &mut sub_out);
        assert_eq!(sub_out.len(), CRITIC_MAX_SAMPLES_PER_ROUND);
        for s in &sub_out {
            assert!((s.ht_weight - expected_ht).abs() < 1e-6);
            let orig_idx = s.obs[0] as usize;
            let ref_s = &full_out[l_i - 1 - orig_idx];
            assert_eq!(s.y_c, ref_s.y_c);
            assert_eq!(s.y_n, ref_s.y_n);
            assert_eq!(s.y_r, ref_s.y_r);
            assert_eq!(s.y_w, ref_s.y_w);
            assert_eq!(s.y_t, ref_s.y_t);
        }

        // Drive real TrainEp::record_step + finish_into for L=0, L=10, L=11 (round 1), and incomplete.
        let mut ep_empty = TrainEp::new(&data, 0, 500);
        ep_empty.st.phase = Phase::Terminal { cleared: false };
        let mut b_empty = CollectedBatch::default();
        ep_empty.finish_into(&mut b_empty);
        assert_eq!(b_empty.critic_samples_len, 0);
        assert!(b_empty.critic_chunks.is_empty());
        assert_eq!(b_empty.clean_ep_count, 1);

        let mut ep_inc = TrainEp::new(&data, 2, 501);
        ep_inc.st.phase = Phase::BoardReroll;
        let mut m = [false; NUM_ACTIONS];
        ep_inc.st.legal_action_mask(&data, &mut m);
        ep_inc.record_step(&data, 0, None);
        assert!(!ep_inc.st.is_terminal());
        let mut b_inc = CollectedBatch::default();
        ep_inc.finish_into(&mut b_inc);
        assert_eq!(b_inc.episodes, 1);
        assert_eq!(b_inc.incomplete, 1);
        assert_eq!(b_inc.clean_ep_count, 1);
        assert_eq!(b_inc.clean_ep_incomplete, 1);
        assert_eq!(b_inc.critic_samples_len, 0);

        // Drive real TrainEp::record_step at the round-1 10 -> 11 reservoir boundary with
        // deterministic seeds covering slot 0 replacement (14), keep-all (1), and slot 9 (27).
        for (seed, expected_slot) in [(14u64, Some(0usize)), (1u64, None), (27u64, Some(9usize))] {
            let mut ep = TrainEp::new(&data, 4, seed);
            assert_eq!(ep.st.round, 1);
            ep.st.phase = Phase::BoardReroll;
            ep.clean_events.resize(
                CRITIC_MAX_SAMPLES_PER_ROUND,
                mk_event(0, false, false, false, false, false),
            );
            ep.clean_round_counts[0] = CRITIC_MAX_SAMPLES_PER_ROUND;
            let exp_alpha = state_importance_weight(1, Phase::BoardReroll, ep.st.lp) as f32;
            ep.clean_round_res[0] = (0..CRITIC_MAX_SAMPLES_PER_ROUND)
                .map(|i| ReservoirObs {
                    step_idx: i,
                    weight: exp_alpha,
                    obs: [i as f32; OBS_DIM],
                })
                .collect();
            let mut mask = [false; NUM_ACTIONS];
            ep.st.legal_action_mask(&data, &mut mask);
            let accept_act = Action::AcceptBoard.to_index();
            assert!(mask[accept_act], "AcceptBoard must be legal in BoardReroll");
            ep.record_step(&data, accept_act, None);
            assert_eq!(ep.clean_events.len(), CRITIC_MAX_SAMPLES_PER_ROUND + 1);
            assert_eq!(ep.clean_round_counts[0], CRITIC_MAX_SAMPLES_PER_ROUND + 1);
            assert_eq!(ep.clean_round_res[0].len(), CRITIC_MAX_SAMPLES_PER_ROUND);
            for (slot, entry) in ep.clean_round_res[0].iter().enumerate() {
                if Some(slot) == expected_slot {
                    assert_eq!(
                        entry.step_idx, CRITIC_MAX_SAMPLES_PER_ROUND,
                        "seed={seed:#x} slot={slot} was not replaced"
                    );
                    assert_eq!(entry.obs, ep.obs);
                    assert_eq!(entry.weight, exp_alpha);
                } else {
                    assert_eq!(
                        entry.step_idx, slot,
                        "seed={seed:#x} slot={slot} changed unexpectedly"
                    );
                    assert_eq!(entry.obs[0], slot as f32);
                }
            }
            ep.st.phase = Phase::Terminal { cleared: false };
            let mut b = CollectedBatch::default();
            ep.finish_into(&mut b);
            assert_eq!(b.critic_samples_len, CRITIC_MAX_SAMPLES_PER_ROUND);
            assert_eq!(b.critic_chunks.len(), 1);
            assert_eq!(b.critic_chunks[0].len(), CRITIC_MAX_SAMPLES_PER_ROUND);
            assert_eq!(b.critic_chunks[0].capacity(), CRITIC_MAX_SAMPLES_PER_ROUND);
            let exp_ht = (f64::from(exp_alpha)
                * ((CRITIC_MAX_SAMPLES_PER_ROUND + 1) as f64 / CRITIC_MAX_SAMPLES_PER_ROUND as f64))
                as f32;
            let exp_ep_w = CRITIC_MAX_SAMPLES_PER_ROUND as f64 * f64::from(exp_ht);
            assert!(
                (b.clean_ep_weight_sum - exp_ep_w).abs() < 1e-5,
                "clean_ep_weight_sum={} vs {exp_ep_w}",
                b.clean_ep_weight_sum
            );
            assert!(
                (b.clean_ep_weight_sq_sum - exp_ep_w * exp_ep_w).abs() < 1e-4,
                "clean_ep_weight_sq_sum={}",
                b.clean_ep_weight_sq_sum
            );
            assert!(
                b.critic_chunks[0]
                    .iter()
                    .all(|s| (s.ht_weight - exp_ht).abs() < 1e-6),
                "seed={seed:#x} expected ht_weight={exp_ht}"
            );
        }
    }

    #[test]
    fn reverse_mc_targets_satisfy_r99_invariants() {
        let trace_clear = vec![
            mk_event(0, true, false, false, false, false),
            mk_event(0, true, true, false, true, true),
        ];
        let mut res_c = vec![
            ReservoirObs {
                step_idx: 0,
                weight: 1.0,
                obs: [0.0; OBS_DIM],
            },
            ReservoirObs {
                step_idx: 1,
                weight: 1.0,
                obs: [0.0; OBS_DIM],
            },
        ];
        let mut out_c = Vec::new();
        compute_episode_mc_targets(&trace_clear, &mut res_c, true, 0, &mut out_c);
        assert_eq!(out_c.len(), 2);
        for s in &out_c {
            assert!((99.0 * s.y_r - s.y_c).abs() < 1e-6);
            assert_eq!(s.y_w, s.y_n);
        }

        let trace_bust = vec![
            mk_event(0, true, false, false, false, false),
            mk_event(0, true, false, true, true, false),
        ];
        let mut res_b = vec![
            ReservoirObs {
                step_idx: 0,
                weight: 1.0,
                obs: [0.0; OBS_DIM],
            },
            ReservoirObs {
                step_idx: 1,
                weight: 1.0,
                obs: [0.0; OBS_DIM],
            },
        ];
        let mut out_b = Vec::new();
        compute_episode_mc_targets(&trace_bust, &mut res_b, false, 1, &mut out_b);
        assert_eq!(out_b.len(), 2);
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

        // Case 3: Unified denominator scales sparse N head by w_i / valid_cnt.
        let logits3 = Tensor::zeros([4, 5], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let yc3 = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        let yn3 = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        let (_, heads3) = masked_critic_loss_terms(&logits3, &yc3, &yn3, &z4, &z4, &z4, &weights);
        let ln3 = f64::try_from(&heads3[1]).unwrap();
        assert!(
            (ln3 - 2.0f64.ln() / 4.0).abs() < 1e-5,
            "expected unified denom N loss ln(2)/4, got {ln3}"
        );
        heads3[1].backward();
        let g_n3 = Vec::<f32>::try_from(&logits3.grad().select(1, 1)).unwrap();
        let expected_gn0 = (0.5 - (1.0 - CRITIC_LABEL_SMOOTH)) / 4.0;
        assert!((f64::from(g_n3[0]) - expected_gn0).abs() < 1e-6);
        assert!(g_n3[1..].iter().all(|&x| x == 0.0));

        // Case 4: Non-uniform weights + padding divide by valid_cnt (2.0), NOT sum(weights) (6.0).
        let logits4 = Tensor::zeros([4, 5], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let w4 = Tensor::from_slice(&[5.0f32, 1.0, 0.0, 0.0]);
        let (_, heads4) = masked_critic_loss_terms(&logits4, &z4, &z4, &z4, &z4, &z4, &w4);
        let lc4 = f64::try_from(&heads4[0]).unwrap();
        assert!(
            (lc4 - 3.0 * 2.0f64.ln()).abs() < 1e-5,
            "expected (5+1)/2 * ln(2), got {lc4}"
        );

        let lp_a = Tensor::from_slice(&[-1.0f32, -2.0, -3.0]).view([3, 1]);
        let pi_a = Tensor::ones([3, 1], (Kind::Float, Device::Cpu));
        let w_a = Tensor::from_slice(&[5.0f32, 1.0, 0.0]);
        let a_loss = masked_actor_loss(&lp_a, &pi_a, &w_a);
        let a_val = f64::try_from(&a_loss).unwrap();
        assert!(
            (a_val - 3.5).abs() < 1e-5,
            "expected (5*1 + 1*2) / 2 = 3.5, got {a_val}"
        );

        // Non-uniform Critic gradients match w_i * (0.5 - eps) / valid_cnt.
        heads4[0].backward();
        let gc4 = Vec::<f32>::try_from(&logits4.grad().select(1, 0)).unwrap();
        let unit = 0.5 - CRITIC_LABEL_SMOOTH;
        assert!((f64::from(gc4[0]) - 5.0 * unit / 2.0).abs() < 1e-5);
        assert!((f64::from(gc4[1]) - unit / 2.0).abs() < 1e-5);
        assert_eq!(gc4[2], 0.0);
        assert_eq!(gc4[3], 0.0);

        // P2-3: extreme finite z_t = 1e21 separates w=0 (row 0 with y_w=1) and y_w=0 (row 1 with w=1).
        let logits_ext =
            Tensor::from_slice(&[0.0f32, 0.0, 0.0, 0.0, 1.0e21, 0.0, 0.0, 0.0, 0.0, 1.0e21])
                .view([2, 5])
                .set_requires_grad(true);
        let z2 = Tensor::zeros([2], (Kind::Float, Device::Cpu));
        let yw_ext = Tensor::from_slice(&[1.0f32, 0.0]);
        let w_ext = Tensor::from_slice(&[0.0f32, 1.0]);
        let (_, heads_ext) =
            masked_critic_loss_terms(&logits_ext, &z2, &z2, &z2, &yw_ext, &z2, &w_ext);
        assert_eq!(f64::try_from(&heads_ext[4]).unwrap(), 0.0);
        heads_ext[4].backward();
        let gt_ext = Vec::<f32>::try_from(&logits_ext.grad().select(1, 4)).unwrap();
        assert_eq!(gt_ext, vec![0.0, 0.0]);

        // Actor 0-row, all-zero weights, and pi=0 with lp=-inf stay finite 0.0.
        let lp_inf = Tensor::from_slice(&[0.0f32, f32::NEG_INFINITY]).view([1, 2]);
        let pi_inf = Tensor::from_slice(&[1.0f32, 0.0]).view([1, 2]);
        let w_one = Tensor::ones([1], (Kind::Float, Device::Cpu));
        assert_eq!(
            f64::try_from(&masked_actor_loss(&lp_inf, &pi_inf, &w_one)).unwrap(),
            0.0
        );
        let w_zero = Tensor::zeros([1], (Kind::Float, Device::Cpu));
        assert_eq!(
            f64::try_from(&masked_actor_loss(&lp_inf, &pi_inf, &w_zero)).unwrap(),
            0.0
        );
        let empty_lp = Tensor::zeros([0, 2], (Kind::Float, Device::Cpu));
        assert_eq!(
            f64::try_from(&masked_actor_loss(
                &empty_lp,
                &empty_lp,
                &Tensor::zeros([0], (Kind::Float, Device::Cpu))
            ))
            .unwrap(),
            0.0
        );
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
            sims: MIN_SEARCH_SIMS,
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
    fn validate_train_config_rejects_invalid_params_budget_and_lrs() {
        let base = base_test_train_config(std::env::temp_dir().join("pukey_cfg_validate_unused"));
        assert!(validate_train_config(&base).is_ok());
        assert!(validate_critic_memory_budget(256, 2048).is_ok());
        assert!(validate_critic_memory_budget(257, 2048).is_ok());
        assert!(validate_critic_memory_budget(378, 2048).is_ok());
        assert!(validate_critic_memory_budget(379, 2048).is_err());
        assert!(validate_critic_memory_budget(256, 2_097_152).is_err());
        assert!(validate_critic_memory_budget(usize::MAX, 2048).is_err());
        assert!(validate_critic_memory_budget(1, usize::MAX).is_err());
        assert!(validate_critic_memory_budget(1024, 2048).is_err());
        assert_eq!(cosine_lr(2.4e-5, 0, 15), 2.4e-5);
        assert!((cosine_lr(2.4e-5, 14, 15) - 8.0e-6).abs() < 1e-12);
        assert_eq!(cosine_lr(2.4e-5, 0, 1), 2.4e-5);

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
                c.sims = MIN_SEARCH_SIMS - 1;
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
            {
                let mut c = base.clone();
                c.episodes_per_iter = 1024;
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
            weight: 1.0,
            is_shop: false,
        }];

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
    fn critic_replay_ring_fifo_eviction_and_epoch_step_cap() {
        let mut ring = CriticReplayRing::new();
        let mk_sample = |tag: f32, ht_weight: f32| CriticSample {
            obs: [tag; OBS_DIM],
            y_c: if tag > 2.5 { 1.0 } else { 0.0 },
            y_n: 0.0,
            y_r: 0.5,
            y_w: 0.0,
            y_t: 0.0,
            ht_weight,
        };
        // Distinct chunk lengths [1, 2, 0, 3, 4] matching clean_ep_weight_sum and sq_sum.
        let lens = [1usize, 2, 0, 3, 4];
        for (i, &len) in lens.iter().enumerate() {
            let iter = i + 1;
            ring.evict_next_slot();
            let chunk: Vec<CriticSample> = if len > 0 {
                (0..len).map(|_| mk_sample(iter as f32, 1.0)).collect()
            } else {
                Vec::new()
            };
            ring.push_iter(
                if chunk.is_empty() {
                    Vec::new()
                } else {
                    vec![chunk]
                },
                len as f64,
                (len * len) as f64,
            );
        }
        // Only iters 2, 3, 4, 5 survive (2 + 0 + 3 + 4 = 9 rows total, iter=1 evicted).
        assert_eq!(ring.total_len(), 9);
        let tags: Vec<f32> = (0..ring.total_len()).map(|i| ring.get(i).obs[0]).collect();
        assert!(!tags.contains(&1.0), "iter 1 must be evicted, got {tags:?}");
        assert_eq!(tags.iter().filter(|&&t| t == 2.0).count(), 2);
        assert_eq!(tags.iter().filter(|&&t| t == 4.0).count(), 3);
        assert_eq!(tags.iter().filter(|&&t| t == 5.0).count(), 4);
        let mean_w: f64 = (0..ring.total_len())
            .map(|i| f64::from(ring.get(i).ht_weight * ring.row_scale()))
            .sum::<f64>()
            / (ring.total_len() as f64);
        assert!((mean_w - 1.0).abs() < 1e-5, "mean_w={mean_w}");
        let (h_r, win_crt, n_eff_ep) = ring.stats();
        assert!((h_r - 2.0f64.ln()).abs() < 1e-6, "h_r={h_r}");
        assert!((win_crt - (700.0 / 9.0)).abs() < 1e-4, "win_crt={win_crt}");
        // sum_L = 9, sum_L^2 = 4 + 0 + 9 + 16 = 29 -> 81/29.
        assert!(
            (n_eff_ep - (81.0 / 29.0)).abs() < 1e-6,
            "n_eff_ep={n_eff_ep}"
        );

        // Four consecutive empty pushes zero out ring stats cleanly.
        for _ in 0..4 {
            ring.evict_next_slot();
            ring.push_iter(Vec::new(), 0.0, 0.0);
        }
        assert_eq!(ring.total_len(), 0);
        assert_eq!(ring.stats(), (0.0, 0.0, 0.0));

        // Multi-chunk single slot with non-uniform HT verifies chunk-boundary get(), row_scale(),
        // and HT-weighted ring stats.
        ring.evict_next_slot();
        ring.push_iter(
            vec![
                vec![mk_sample(10.0, 3.0), mk_sample(1.0, 1.0)],
                vec![mk_sample(12.0, 2.0)],
            ],
            5.0,
            13.0,
        );
        assert_eq!(ring.total_len(), 3);
        assert_eq!(ring.get(0).obs[0], 10.0);
        assert_eq!(ring.get(1).obs[0], 1.0);
        assert_eq!(ring.get(2).obs[0], 12.0);
        assert!((ring.row_scale() - 0.5).abs() < 1e-6);
        let (h_r_w, win_crt_w, n_eff_w) = ring.stats();
        assert!((h_r_w - 2.0f64.ln()).abs() < 1e-6, "h_r_w={h_r_w}");
        assert!(
            (win_crt_w - (500.0 / 6.0)).abs() < 1e-6,
            "win_crt_w={win_crt_w}"
        );
        assert!((n_eff_w - (25.0 / 13.0)).abs() < 1e-6, "n_eff_w={n_eff_w}");
        ring.evict_next_slot();
        ring.push_iter(Vec::new(), 0.0, 0.0);

        // Exact chunk capacity check on 257 episodes (no Vec::append doubling).
        let mut big_chunks = Vec::with_capacity(257);
        for _ in 0..257 {
            let c = vec![mk_sample(1.0, 1.0), mk_sample(1.0, 1.0)];
            big_chunks.push(c);
        }
        ring.evict_next_slot();
        ring.push_iter(big_chunks, 514.0, 257.0 * 4.0);
        for slot in &ring.slots {
            for c in &slot.chunks {
                assert_eq!(c.capacity(), c.len());
            }
        }

        let mut rng = Rng::new(7);
        assert!(sample_epoch_indices(0, 2048, MAX_STEPS_PER_EPOCH, &mut rng).is_empty());
        let small = sample_epoch_indices(100, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(small.len(), 100);
        let mut seen_small = [false; 100];
        for idx in small {
            assert!(!seen_small[idx]);
            seen_small[idx] = true;
        }
        let mid = sample_epoch_indices(5000, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(mid.len(), 4096);
        let big = sample_epoch_indices(500_000, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(big.len(), MAX_STEPS_PER_EPOCH * 2048);
        let mut seen = vec![false; 5000];
        for idx in mid {
            assert!(!seen[idx], "duplicate index {idx}");
            seen[idx] = true;
        }
    }

    #[test]
    fn stratified_round_reservoir_preserves_early_rounds_and_is_unbiased() {
        let r1_n = 15usize;
        let r99_n = 500usize;
        let total_n = r1_n + r99_n;
        let mut events = Vec::with_capacity(total_n);
        for i in 0..total_n {
            let is_last = i + 1 == total_n;
            events.push(mk_event(
                0,
                false,
                i == r1_n - 1 || is_last,
                false,
                is_last,
                is_last,
            ));
        }
        let w_r1 = state_importance_weight(1, Phase::TrickPhase, 3);
        let w_r99 = state_importance_weight(99, Phase::TrickPhase, 3);
        assert!((w_r1 - 1.0).abs() < 1e-12);
        assert!((w_r99 - (8.0 / 106.0)).abs() < 1e-12);
        assert!((state_importance_weight(1, Phase::SoulShop, 3) - 4.0).abs() < 1e-12);
        assert!((state_importance_weight(1, Phase::TrickPhase, 0) - 3.0).abs() < 1e-12);
        assert!((state_importance_weight(1, Phase::SoulShop, 0) - 12.0).abs() < 1e-12);

        let trials = 4_000usize;
        let mut r1_w_sum = 0.0f64;
        let mut r99_w_sum = 0.0f64;
        let mut r1_idx_w_sum = 0.0f64;
        let mut r99_idx_w_sum = 0.0f64;
        for seed in 0..trials {
            let mut rng = Rng::new(0x1234_5678 ^ seed as u64);
            let mut buckets: [Vec<ReservoirObs>; 2] = [Vec::new(), Vec::new()];
            for i in 0..total_n {
                let (b_idx, local_cnt, w) = if i < r1_n {
                    (0, i, w_r1 as f32)
                } else {
                    (1, i - r1_n, w_r99 as f32)
                };
                let bucket = &mut buckets[b_idx];
                if bucket.len() < CRITIC_MAX_SAMPLES_PER_ROUND {
                    bucket.push(ReservoirObs {
                        step_idx: i,
                        weight: w,
                        obs: [i as f32; OBS_DIM],
                    });
                } else {
                    let j = gen_range_unbiased(&mut rng, local_cnt + 1);
                    if j < CRITIC_MAX_SAMPLES_PER_ROUND {
                        bucket[j] = ReservoirObs {
                            step_idx: i,
                            weight: w,
                            obs: [i as f32; OBS_DIM],
                        };
                    }
                }
            }
            assert_eq!(buckets[0].len(), CRITIC_MAX_SAMPLES_PER_ROUND);
            assert_eq!(buckets[1].len(), CRITIC_MAX_SAMPLES_PER_ROUND);
            let mut flat = Vec::with_capacity(2 * CRITIC_MAX_SAMPLES_PER_ROUND);
            for (b_idx, cnt) in [(0usize, r1_n), (1usize, r99_n)] {
                let ht = cnt as f64 / buckets[b_idx].len() as f64;
                for mut entry in buckets[b_idx].drain(..) {
                    entry.weight = (f64::from(entry.weight) * ht) as f32;
                    flat.push(entry);
                }
            }
            let mut out = Vec::with_capacity(flat.len());
            compute_episode_mc_targets(&events, &mut flat, true, 0, &mut out);
            for s in &out {
                let idx = s.obs[0] as usize;
                let w = f64::from(s.ht_weight);
                if idx < r1_n {
                    r1_w_sum += w;
                    r1_idx_w_sum += w * idx as f64;
                } else {
                    r99_w_sum += w;
                    r99_idx_w_sum += w * (idx - r1_n) as f64;
                }
            }
        }
        let exp_r1_w = r1_n as f64 * w_r1;
        let exp_r99_w = r99_n as f64 * w_r99;
        assert!(((r1_w_sum / trials as f64) - exp_r1_w).abs() < 1e-4);
        assert!(((r99_w_sum / trials as f64) - exp_r99_w).abs() < 1e-4);
        let mean_r1_idx = r1_idx_w_sum / r1_w_sum;
        let mean_r99_idx = r99_idx_w_sum / r99_w_sum;
        let exp_r1_idx = (r1_n - 1) as f64 / 2.0;
        let exp_r99_idx = (r99_n - 1) as f64 / 2.0;
        assert!(
            ((mean_r1_idx - exp_r1_idx) / exp_r1_idx).abs() < 0.01,
            "mean_r1_idx={mean_r1_idx} vs {exp_r1_idx}"
        );
        assert!(
            ((mean_r99_idx - exp_r99_idx) / exp_r99_idx).abs() < 0.01,
            "mean_r99_idx={mean_r99_idx} vs {exp_r99_idx}"
        );
    }

    #[test]
    fn weighted_actor_sampling_matches_target_proportions() {
        let mut rng = Rng::new(999);
        assert!(sample_weighted_epoch_indices(&[], 2048, MAX_STEPS_PER_EPOCH, &mut rng).is_empty());

        let small_w = vec![1.0f32; 100];
        let small = sample_weighted_epoch_indices(&small_w, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(small.len(), 100);
        let mut seen = [false; 100];
        for i in small {
            assert!(!seen[i]);
            seen[i] = true;
        }

        let mut weights = vec![1.0f32; 10_000];
        weights[5_000..].fill(4.0);
        let idxs = sample_weighted_epoch_indices(&weights, 2048, MAX_STEPS_PER_EPOCH, &mut rng);
        assert_eq!(idxs.len(), 8192);
        let high_cnt = idxs.iter().filter(|&&i| i >= 5_000).count();
        let high_frac = high_cnt as f64 / idxs.len() as f64;
        assert!(
            (high_frac - 0.80).abs() < 0.02,
            "expected ~0.80 high-weight share, got {high_frac}"
        );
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
        cfg.sims = MIN_SEARCH_SIMS;
        cfg.lr_actor = 1e-12;
        cfg.lr_critic = 1e-12;
        let eval_seed = cfg.seed.wrapping_add(1_000_000);

        tch::manual_seed(101);
        let net_a = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        tch::manual_seed(202);
        let net_b = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let sum_a = eval_net_baseline_search(&data, &net_a, &cfg, eval_seed).unwrap();
        let sum_b = eval_net_baseline_search(&data, &net_b, &cfg, eval_seed).unwrap();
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

        // Resumed run preserves existing better/tied best.ot.
        run_training(&data, &cfg, Some(&resume_path)).unwrap();

        assert!(dir.join("latest.ot").exists());
        assert_eq!(std::fs::read(&best_path).unwrap(), orig_best);
        assert_eq!(std::fs::read(&metrics_path).unwrap(), sentinel);

        // Fresh run (resume=None) also protects existing better/tied best.ot in out_dir (P1-2).
        let fresh_dir =
            std::env::temp_dir().join(format!("pukey_fresh_keep_best_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&fresh_dir);
        std::fs::create_dir_all(&fresh_dir).unwrap();
        let fresh_best = fresh_dir.join("best.ot");
        let fresh_metrics = fresh_dir.join("metrics.json");
        best_net.save(&fresh_best).unwrap();
        std::fs::write(&fresh_metrics, sentinel).unwrap();
        let orig_fresh_best = std::fs::read(&fresh_best).unwrap();
        let mut cfg_fresh = base_test_train_config(fresh_dir.clone());
        cfg_fresh.eval_episodes = 2;
        cfg_fresh.sims = MIN_SEARCH_SIMS;
        cfg_fresh.lr_actor = 1e-12;
        cfg_fresh.lr_critic = 1e-12;
        run_training(&data, &cfg_fresh, None).unwrap();
        assert_eq!(std::fs::read(&fresh_best).unwrap(), orig_fresh_best);
        assert_eq!(std::fs::read(&fresh_metrics).unwrap(), sentinel);

        // Deterministic promotion check: a strictly better checkpoint replaces weaker incumbent.
        let mut worse_sum = sum_a.clone();
        worse_sum.clear_rate = 0.0;
        let mut better_sum = sum_a.clone();
        better_sum.clear_rate = 1.0;
        assert!(is_better_eval(&better_sum, &worse_sum));
        assert!(!is_better_eval(&worse_sum, &better_sum));
        assert!(!is_better_eval(&better_sum, &better_sum));

        let _ = std::fs::remove_dir_all(&fresh_dir);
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
            cfg.sims = MIN_SEARCH_SIMS;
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
        let err_a_col = collect_gumbel_pvi_episodes(&data, &mut ev_a, 1, MIN_SEARCH_SIMS, 42)
            .err()
            .expect("expected actor non-finite error in collect_gumbel_pvi_episodes");
        assert!(
            err_a_col.to_string().contains("non-finite"),
            "unexpected err_a_col: {err_a_col}"
        );
        let mut cfg_a = base_test_train_config(dir.clone());
        cfg_a.sims = MIN_SEARCH_SIMS;
        cfg_a.eval_episodes = 0;
        let err_a_tr = run_training(&data, &cfg_a, Some(&actor_inf_path)).unwrap_err();
        assert!(
            err_a_tr.to_string().contains("non-finite"),
            "unexpected err_a_tr: {err_a_tr}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);

        // Repro B: root-only critic NaN rejected immediately on wave 0.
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
        let err_b_col = collect_gumbel_pvi_episodes(&data, &mut ev_b, 1, MIN_SEARCH_SIMS, 42)
            .err()
            .expect("expected root critic NaN error in collect_gumbel_pvi_episodes");
        assert!(
            err_b_col.to_string().contains("non-finite"),
            "unexpected err_b_col: {err_b_col}"
        );
        let mut cfg_b = base_test_train_config(dir.clone());
        cfg_b.sims = MIN_SEARCH_SIMS;
        cfg_b.eval_episodes = 0;
        let err_b_tr = run_training(&data, &cfg_b, Some(&root_nan_path)).unwrap_err();
        assert!(
            err_b_tr.to_string().contains("non-finite"),
            "unexpected err_b_tr: {err_b_tr}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);

        // P1-3: eval_episodes > 0 must also reject finite-weight non-finite models at existing
        // best.ot without overwriting latest.ot or best.ot.
        let best_path = dir.join("best.ot");
        std::fs::copy(&actor_inf_path, &best_path).unwrap();
        let orig_best = std::fs::read(&best_path).unwrap();
        let ok_resume = dir.join("ok_resume.ot");
        sentinel_net.save(&ok_resume).unwrap();
        let mut cfg_eval = base_test_train_config(dir.clone());
        cfg_eval.sims = MIN_SEARCH_SIMS;
        cfg_eval.eval_episodes = 1;
        let err_eval_best = run_training(&data, &cfg_eval, Some(&ok_resume)).unwrap_err();
        assert!(
            err_eval_best.to_string().contains("non-finite"),
            "unexpected err_eval_best: {err_eval_best}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);
        assert_eq!(std::fs::read(&best_path).unwrap(), orig_best);

        let err_eval_fresh_best = run_training(&data, &cfg_eval, None).unwrap_err();
        assert!(
            err_eval_fresh_best.to_string().contains("non-finite"),
            "unexpected err_eval_fresh_best: {err_eval_fresh_best}"
        );
        assert_eq!(std::fs::read(&latest_path).unwrap(), orig_latest);
        assert_eq!(std::fs::read(&best_path).unwrap(), orig_best);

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
        const SIMS: usize = pukey_engine::search::DEFAULT_SEARCH_SIMS;
        const SEED: u64 = 42;

        let mut gpu_ev = WaveEvaluator::Gpu(&mut srv);
        let gpu_col = collect_gumbel_pvi_episodes(&data, &mut gpu_ev, EPS, SIMS, SEED).unwrap();
        let (gpu_sum, _) =
            eval_search_with_evaluator(&data, &mut gpu_ev, EPS, SIMS, SEED, None).unwrap();

        let mut cpu_ev = WaveEvaluator::Cpu(&cpu_net);
        let cpu_col = collect_gumbel_pvi_episodes(&data, &mut cpu_ev, EPS, SIMS, SEED).unwrap();
        let (cpu_sum, _) =
            eval_search_with_evaluator(&data, &mut cpu_ev, EPS, SIMS, SEED, None).unwrap();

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
