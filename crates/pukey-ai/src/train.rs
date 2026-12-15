use anyhow::Result;
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::cpu_infer::CpuNet;
use crate::eval::{EvalSummary, eval_greedy_policy_cpu, is_better_eval, write_metrics_json};
use crate::model::{PolicyValueNet, hl_gauss_targets, make_value_bin_edges};
use crate::optim::FlatAdamW;

const TARGET_KL: f64 = 0.02;
const CRISIS_POOL_CAP: usize = 256;
const CRISIS_TTL_UPDATES: usize = 20;
const CRISIS_MIN_ROUND: usize = 1;
const CRISIS_MIN_POOL: usize = 16;
const CRISIS_REPLAY_FRAC: f32 = 0.25;
const PREFIX_REPLAY_FRAC: f32 = 0.30;
const BUST_WINDOW_CAP: usize = 256;
const MIN_BUSTS_FOR_CLIFF: usize = 16;
const MAX_PREFIX_TARGET_ROUND: usize = 85;
const PPO_VAL_SEED: u64 = 9_100_000;
const RESUME_CRITIC_WARMUP_UPDATES: usize = 3;
const MIN_PHASE_NORM_SAMPLES: usize = 32;
const MC_SAMPLE_STRIDE: usize = 16;
const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
const ROUND_TAIL_STRIDE: usize = 4;
/// Weight on the undiscounted `P_clear` GAE advantage (`gamma = 1.0`) combined with discounted
/// `V_run` GAE (`GAMMA_INTRA = 0.994`), giving the PPO actor full 99-round survival foresight
/// (preventing myopic early `+5` drink unlocks) while keeping combat speed pressure intact.
const CLEAR_ADV_COEF: f32 = 0.5;
const CLEAR_ADV_STD_FLOOR: f64 = 0.01;

pub struct TrainConfig {
    pub total_steps: usize,
    pub num_envs: usize,
    pub rollout_steps: usize,
    pub device: Device,
    pub lr: f64,
    pub gamma_intra: f32,
    pub gamma_round: f32,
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
    pub out_dir: std::path::PathBuf,
}

#[derive(Clone)]
struct CrisisEntry {
    state: ChallengeState,
    inserted_update: usize,
}

#[derive(Clone, Copy, Default)]
struct RollStepMeta {
    phase: u8,
    choice: bool,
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

fn push_mc_segment(
    mc_obs_ring: &mut Vec<f32>,
    mc_y_ring: &mut Vec<f32>,
    mc_cursor: &mut usize,
    mc_cap: usize,
    seg_obs: &[f32],
    y: f32,
) {
    let steps = seg_obs.len() / OBS_DIM;
    for k in 0..steps {
        let src = &seg_obs[k * OBS_DIM..(k + 1) * OBS_DIM];
        if mc_y_ring.len() < mc_cap {
            mc_obs_ring.extend_from_slice(src);
            mc_y_ring.push(y);
        } else {
            let idx = *mc_cursor;
            mc_obs_ring[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(src);
            mc_y_ring[idx] = y;
            *mc_cursor = (idx + 1) % mc_cap;
        }
    }
}

pub fn run_training(data: &GameData, cfg: &TrainConfig, resume_path: Option<&Path>) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let mut net = PolicyValueNet::new(cfg.device);
    if let Some(p) = resume_path {
        net.load(p)?;
        println!("Resumed weights from {}", p.display());
    }

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);

    let mut envs: Vec<ChallengeState> = (0..cfg.num_envs)
        .map(|i| ChallengeState::new(data, cfg.seed.wrapping_add(i as u64 + 1)))
        .collect();
    let mut crisis_entry_snap: Vec<ChallengeState> = envs.clone();
    let mut in_win_shop: Vec<bool> = vec![false; cfg.num_envs];
    let mut snap_pushed: Vec<bool> = vec![false; cfg.num_envs];
    let mut is_fresh_ep: Vec<bool> = vec![true; cfg.num_envs];
    let mut prefix_target_round: Vec<Option<usize>> = vec![None; cfg.num_envs];
    let mut ep_mc_obs: Vec<Vec<f32>> = vec![Vec::new(); cfg.num_envs];
    let mut ep_mc_step: Vec<usize> = vec![0; cfg.num_envs];
    let mut ep_rnd_obs: Vec<Vec<f32>> = vec![Vec::new(); cfg.num_envs];
    let mut ep_rnd_step: Vec<usize> = vec![0; cfg.num_envs];

    let mut crisis_pool: Vec<CrisisEntry> = Vec::with_capacity(CRISIS_POOL_CAP);
    let mut crisis_cursor: usize = 0;
    let mut recent_bust_rounds: VecDeque<usize> = VecDeque::with_capacity(BUST_WINDOW_CAP + 1);

    let mut next_seed = cfg.seed + (cfg.num_envs as u64) + 1000;
    let mut action_rng = Rng::new(cfg.seed ^ 0x55aa_1234_9876_cafe);

    let batch_n = cfg.num_envs * cfg.rollout_steps;
    let total_updates = cfg.total_steps.div_ceil(batch_n).max(1);
    let warmup_updates = if total_updates < 10 {
        0
    } else {
        ((total_updates as f64) * 0.05).round().clamp(1.0, 20.0) as usize
    };
    let lr_min = cfg.lr * 0.05;
    let bin_edges_t = make_value_bin_edges(cfg.device);

    let mc_rnd_cap = 2 * batch_n;
    let mc_clr_cap = batch_n.max(8192);
    let mut mc_clr_obs_ring: Vec<f32> = Vec::new();
    let mut mc_clr_y_ring: Vec<f32> = Vec::new();
    let mut mc_clr_cursor: usize = 0;
    let mut mc_rnd_obs_ring: Vec<f32> = Vec::new();
    let mut mc_rnd_y_ring: Vec<f32> = Vec::new();
    let mut mc_rnd_cursor: usize = 0;
    let mut completed_fresh_eps: usize = 0;

    let mut obs_buf = vec![0.0f32; batch_n * OBS_DIM];
    let mut mask_buf = vec![false; batch_n * NUM_ACTIONS];
    let mut act_buf = vec![0i64; batch_n];
    let mut old_lp_buf = vec![0.0f32; batch_n];
    let mut rew_buf = vec![0.0f32; batch_n];
    let mut val_buf = vec![0.0f32; batch_n];
    let mut pc_buf = vec![0.0f32; batch_n];
    let mut phase_buf = vec![0u8; batch_n];
    let mut choice_buf = vec![false; batch_n];
    let mut done_buf = vec![false; batch_n];
    let mut cleared_buf = vec![false; batch_n];
    let mut trunc_buf = vec![false; batch_n];
    let mut trunc_next_val_buf = vec![0.0f32; batch_n];
    let mut trunc_next_pc_buf = vec![0.0f32; batch_n];
    let mut round_cleared_buf = vec![false; batch_n];
    let mut adv_buf = vec![0.0f32; batch_n];
    let mut adv_clear_buf = vec![0.0f32; batch_n];
    let mut ret_buf = vec![0.0f32; batch_n];
    let mut trunc_envs: Vec<usize> = Vec::with_capacity(cfg.num_envs);
    let mut trunc_obs: Vec<f32> = Vec::new();
    let mut trunc_vals: Vec<f32> = Vec::new();
    let mut trunc_pr: Vec<f32> = Vec::new();
    let mut trunc_pc: Vec<f32> = Vec::new();

    let mut step_obs = vec![0.0f32; cfg.num_envs * OBS_DIM];
    let mut step_mask = vec![false; cfg.num_envs * NUM_ACTIONS];
    let mut step_lp = vec![0.0f32; cfg.num_envs * NUM_ACTIONS];
    let mut step_val = vec![0.0f32; cfg.num_envs];
    let mut step_pc = vec![0.0f32; cfg.num_envs];
    let mut step_meta = vec![RollStepMeta::default(); cfg.num_envs];
    let mut last_vals = vec![0.0f32; cfg.num_envs];
    let mut last_pcs = vec![0.0f32; cfg.num_envs];
    let mut pr_dummy = vec![0.0f32; cfg.num_envs];

    let mut recent_rounds = Vec::new();
    let mut recent_clears = 0usize;
    let mut recent_eps = 0usize;
    let mut best_summary: Option<EvalSummary> = None;

    struct EvalSnapshot {
        update_num: usize,
        steps_done: usize,
        elapsed: f64,
        pool_len: usize,
        cliff_target: usize,
        mc_rnd_len: usize,
        mc_clr_len: usize,
        mean_train_r: f64,
        clear_train: f64,
        pg_loss: f64,
        v_loss: f64,
        rnd_loss: f64,
        clr_loss: f64,
        kl: f64,
        ent: f64,
        t_roll: f64,
        t_upd: f64,
    }

    let pending_ot = cfg.out_dir.join("eval_pending.ot");
    let best_ot = cfg.out_dir.join("best.ot");
    let best_tmp = cfg.out_dir.join("best.ot.tmp");
    let best_metrics_path = cfg.out_dir.join("best_metrics.json");
    let latest_ot = cfg.out_dir.join("latest.ot");
    let mut deferred_eval: Option<(EvalSnapshot, CpuNet)> = None;

    let start = Instant::now();
    let mut t_roll_acc = 0.0f64;
    let mut t_upd_acc = 0.0f64;
    let run_res = std::thread::scope(|eval_scope| -> Result<()> {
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

            crisis_pool.retain(|e| update.saturating_sub(e.inserted_update) <= CRISIS_TTL_UPDATES);
            if crisis_cursor >= crisis_pool.len() {
                crisis_cursor = 0;
            }

            let t_roll = Instant::now();
            let cpu_net = CpuNet::from_net(&net);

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

            // 1. Collect rollout across parallel vectorized environments using batched BLAS CpuNet.
            for t in 0..cfg.rollout_steps {
                envs.par_iter()
                    .zip(step_obs.par_chunks_mut(OBS_DIM))
                    .zip(step_mask.par_chunks_mut(NUM_ACTIONS))
                    .zip(step_meta.par_iter_mut())
                    .for_each(|(((st, obs), mask), meta)| {
                        st.write_obs(data, obs);
                        st.legal_action_mask(data, mask);
                        meta.phase = phase_index(st.phase);
                        meta.choice = mask.iter().filter(|&&ok| ok).count() > 1;
                    });

                cpu_net.infer_batch_full(
                    &step_obs,
                    &step_mask,
                    cfg.num_envs,
                    &mut step_lp,
                    &mut step_val,
                    &mut pr_dummy,
                    &mut step_pc,
                );

                for e in 0..cfg.num_envs {
                    let obs_row = &step_obs[e * OBS_DIM..(e + 1) * OBS_DIM];
                    let mask_row = &step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                    let lp_row = &step_lp[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                    let act = sample_categorical(lp_row, mask_row, &mut action_rng);
                    let act_lp = lp_row[act];

                    let idx = t * cfg.num_envs + e;
                    obs_buf[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(obs_row);
                    mask_buf[idx * NUM_ACTIONS..(idx + 1) * NUM_ACTIONS].copy_from_slice(mask_row);
                    act_buf[idx] = act as i64;
                    old_lp_buf[idx] = act_lp;
                    val_buf[idx] = step_val[e];
                    pc_buf[idx] = step_pc[e];
                    phase_buf[idx] = step_meta[e].phase;
                    choice_buf[idx] = step_meta[e].choice;

                    if ep_rnd_step[e] < ROUND_HEAD_STRIDE1_STEPS
                        || ep_rnd_step[e].is_multiple_of(ROUND_TAIL_STRIDE)
                    {
                        ep_rnd_obs[e].extend_from_slice(obs_row);
                    }
                    ep_rnd_step[e] += 1;

                    if is_fresh_ep[e] {
                        if envs[e].phase == Phase::SoulShop
                            || ep_mc_step[e].is_multiple_of(MC_SAMPLE_STRIDE)
                        {
                            ep_mc_obs[e].extend_from_slice(obs_row);
                        }
                        ep_mc_step[e] += 1;
                    }
                }

                let results: Vec<_> = envs
                    .par_iter_mut()
                    .enumerate()
                    .map(|(e, st)| {
                        let act = act_buf[t * cfg.num_envs + e] as usize;
                        st.step(data, act)
                    })
                    .collect();

                trunc_envs.clear();
                for (e, res) in results.into_iter().enumerate() {
                    let idx = t * cfg.num_envs + e;
                    rew_buf[idx] = res.reward;
                    done_buf[idx] = res.done;
                    cleared_buf[idx] = res.cleared;
                    trunc_buf[idx] = false;
                    trunc_next_val_buf[idx] = 0.0;
                    trunc_next_pc_buf[idx] = 0.0;
                    round_cleared_buf[idx] = res.round_cleared;

                    // Per-round clean-win supervision (`P_round`) from every completed round segment.
                    if res.cleared || res.round_cleared {
                        push_mc_segment(
                            &mut mc_rnd_obs_ring,
                            &mut mc_rnd_y_ring,
                            &mut mc_rnd_cursor,
                            mc_rnd_cap,
                            &ep_rnd_obs[e],
                            1.0,
                        );
                        ep_rnd_obs[e].clear();
                        ep_rnd_step[e] = 0;
                    } else if res.player_busted || res.done {
                        push_mc_segment(
                            &mut mc_rnd_obs_ring,
                            &mut mc_rnd_y_ring,
                            &mut mc_rnd_cursor,
                            mc_rnd_cap,
                            &ep_rnd_obs[e],
                            0.0,
                        );
                        ep_rnd_obs[e].clear();
                        ep_rnd_step[e] = 0;
                    }

                    // Full-run clear supervision (`P_clear`) from complete fresh episodes.
                    if is_fresh_ep[e] && res.done {
                        push_mc_segment(
                            &mut mc_clr_obs_ring,
                            &mut mc_clr_y_ring,
                            &mut mc_clr_cursor,
                            mc_clr_cap,
                            &ep_mc_obs[e],
                            if res.cleared { 1.0 } else { 0.0 },
                        );
                        ep_mc_obs[e].clear();
                        ep_mc_step[e] = 0;
                        completed_fresh_eps += 1;
                    }

                    if res.player_busted && is_fresh_ep[e] {
                        if recent_bust_rounds.len() >= BUST_WINDOW_CAP {
                            recent_bust_rounds.pop_front();
                        }
                        recent_bust_rounds.push_back(envs[e].round);
                        if !snap_pushed[e] && envs[e].round >= CRISIS_MIN_ROUND {
                            let entry = CrisisEntry {
                                state: crisis_entry_snap[e].clone(),
                                inserted_update: update,
                            };
                            if crisis_pool.len() < CRISIS_POOL_CAP {
                                crisis_pool.push(entry);
                            } else {
                                crisis_pool[crisis_cursor] = entry;
                                crisis_cursor = (crisis_cursor + 1) % CRISIS_POOL_CAP;
                            }
                            snap_pushed[e] = true;
                        }
                    }

                    let prefix_truncated = !res.done
                        && prefix_target_round[e].is_some_and(|target| envs[e].round > target);
                    if prefix_truncated {
                        trunc_buf[idx] = true;
                        trunc_envs.push(e);
                        continue;
                    }

                    if res.done {
                        if is_fresh_ep[e] {
                            recent_rounds.push(res.round_reached as f64);
                            if res.cleared {
                                recent_clears += 1;
                            }
                            recent_eps += 1;
                        }
                        ep_mc_obs[e].clear();
                        ep_mc_step[e] = 0;
                        ep_rnd_obs[e].clear();
                        ep_rnd_step[e] = 0;
                        next_seed += 1;
                        let u = action_rng.next_f32();
                        if crisis_pool.len() >= CRISIS_MIN_POOL && u < CRISIS_REPLAY_FRAC {
                            let pick = action_rng.gen_range(crisis_pool.len());
                            let mut snap = crisis_pool[pick].state.clone();
                            snap.rng = Rng::new(next_seed ^ 0xa5a5_5a5a_1122_3344);
                            envs[e] = snap;
                            is_fresh_ep[e] = false;
                            prefix_target_round[e] = None;
                        } else if let Some(target) = cliff_target
                            && u < CRISIS_REPLAY_FRAC + PREFIX_REPLAY_FRAC
                        {
                            envs[e] = ChallengeState::new(data, next_seed);
                            is_fresh_ep[e] = false;
                            prefix_target_round[e] = Some(target);
                        } else {
                            envs[e] = ChallengeState::new(data, next_seed);
                            is_fresh_ep[e] = true;
                            prefix_target_round[e] = None;
                        }
                        crisis_entry_snap[e] = envs[e].clone();
                        in_win_shop[e] = false;
                        snap_pushed[e] = false;
                    } else if envs[e].phase == Phase::SoulShop && !envs[e].shop_is_lose {
                        if !in_win_shop[e] {
                            crisis_entry_snap[e] = envs[e].clone();
                            in_win_shop[e] = true;
                            snap_pushed[e] = false;
                        }
                    } else if res.round_advanced {
                        if !in_win_shop[e] {
                            crisis_entry_snap[e] = envs[e].clone();
                            snap_pushed[e] = false;
                        }
                        in_win_shop[e] = false;
                    } else {
                        in_win_shop[e] = false;
                    }
                }

                // Exact Pardo et al. Critic value bootstrap for prefix-truncated episodes before reset.
                if !trunc_envs.is_empty() {
                    let nt = trunc_envs.len();
                    trunc_obs.resize(nt * OBS_DIM, 0.0);
                    trunc_vals.resize(nt, 0.0);
                    trunc_pr.resize(nt, 0.0);
                    trunc_pc.resize(nt, 0.0);
                    for (row, &e) in trunc_envs.iter().enumerate() {
                        envs[e].write_obs(data, &mut trunc_obs[row * OBS_DIM..(row + 1) * OBS_DIM]);
                    }
                    cpu_net.infer_batch_critic(
                        &trunc_obs,
                        nt,
                        &mut trunc_vals,
                        &mut trunc_pr,
                        &mut trunc_pc,
                    );
                    for (row, &e) in trunc_envs.iter().enumerate() {
                        let idx = t * cfg.num_envs + e;
                        trunc_next_val_buf[idx] = trunc_vals[row];
                        trunc_next_pc_buf[idx] = trunc_pc[row];
                        ep_mc_obs[e].clear();
                        ep_mc_step[e] = 0;
                        ep_rnd_obs[e].clear();
                        ep_rnd_step[e] = 0;
                        next_seed += 1;
                        let u = action_rng.next_f32();
                        if crisis_pool.len() >= CRISIS_MIN_POOL && u < CRISIS_REPLAY_FRAC {
                            let pick = action_rng.gen_range(crisis_pool.len());
                            let mut snap = crisis_pool[pick].state.clone();
                            snap.rng = Rng::new(next_seed ^ 0xa5a5_5a5a_1122_3344);
                            envs[e] = snap;
                            is_fresh_ep[e] = false;
                            prefix_target_round[e] = None;
                        } else if let Some(target) = cliff_target
                            && u < CRISIS_REPLAY_FRAC + PREFIX_REPLAY_FRAC
                        {
                            envs[e] = ChallengeState::new(data, next_seed);
                            is_fresh_ep[e] = false;
                            prefix_target_round[e] = Some(target);
                        } else {
                            envs[e] = ChallengeState::new(data, next_seed);
                            is_fresh_ep[e] = true;
                            prefix_target_round[e] = None;
                        }
                        crisis_entry_snap[e] = envs[e].clone();
                        in_win_shop[e] = false;
                        snap_pushed[e] = false;
                    }
                }
            }

            // 2. Bootstrap final values via critic-only CpuNet and compute round-aware GAE
            // (`lambda = 0.98` within a round, `cfg.gae_lambda` across rounds).
            step_obs
                .par_chunks_mut(OBS_DIM)
                .zip(envs.par_iter())
                .for_each(|(obs, st)| {
                    st.write_obs(data, obs);
                });
            cpu_net.infer_batch_critic(
                &step_obs,
                cfg.num_envs,
                &mut last_vals,
                &mut pr_dummy,
                &mut last_pcs,
            );

            for e in 0..cfg.num_envs {
                let mut gae = 0.0f32;
                let mut gae_c = 0.0f32;
                for t in (0..cfg.rollout_steps).rev() {
                    let idx = t * cfg.num_envs + e;
                    let step_gamma = if round_cleared_buf[idx] {
                        cfg.gamma_round
                    } else {
                        cfg.gamma_intra
                    };
                    let step_lambda = if round_cleared_buf[idx] {
                        cfg.gae_lambda
                    } else {
                        0.98
                    };
                    let (next_val, next_pc, next_gae_mult) = if done_buf[idx] {
                        (0.0, 0.0, 0.0)
                    } else if trunc_buf[idx] {
                        (trunc_next_val_buf[idx], trunc_next_pc_buf[idx], 0.0)
                    } else if t + 1 < cfg.rollout_steps {
                        (
                            val_buf[(t + 1) * cfg.num_envs + e],
                            pc_buf[(t + 1) * cfg.num_envs + e],
                            1.0,
                        )
                    } else {
                        (last_vals[e], last_pcs[e], 1.0)
                    };
                    let delta = rew_buf[idx] + step_gamma * next_val - val_buf[idx];
                    gae = delta + step_gamma * step_lambda * next_gae_mult * gae;
                    adv_buf[idx] = gae;
                    ret_buf[idx] = gae + val_buf[idx];

                    // Undiscounted (`gamma = 1.0`) run-clear GAE from the supervised `P_clear` head.
                    let r_clear = if cleared_buf[idx] { 1.0f32 } else { 0.0f32 };
                    let delta_c = r_clear + next_pc - pc_buf[idx];
                    gae_c = delta_c + cfg.gae_lambda * next_gae_mult * gae_c;
                    adv_clear_buf[idx] = gae_c;
                }
            }

            // Activate Dual-Horizon `P_clear` advantage once the clear ring has real clear/fail signal.
            let mc_clr_pos = mc_clr_y_ring.iter().filter(|&&y| y > 0.5).count();
            let has_clear_signal = completed_fresh_eps >= (cfg.num_envs / 2).max(1)
                && !mc_clr_y_ring.is_empty()
                && mc_clr_pos * 100 >= mc_clr_y_ring.len()
                && mc_clr_pos * 100 <= mc_clr_y_ring.len() * 99;

            // Normalize advantages per phase strictly over choice steps (`legal_count > 1`).
            let mut g_sum = 0.0f64;
            let mut g_sum2 = 0.0f64;
            let mut g_cnt = 0usize;
            let mut p_sum = [0.0f64; 6];
            let mut p_sum2 = [0.0f64; 6];
            let mut p_cnt = [0usize; 6];
            let mut gc_sum = 0.0f64;
            let mut gc_sum2 = 0.0f64;
            let mut pc_sum = [0.0f64; 6];
            let mut pc_sum2 = [0.0f64; 6];
            for i in 0..batch_n {
                if choice_buf[i] {
                    let a = adv_buf[i] as f64;
                    let ac = adv_clear_buf[i] as f64;
                    let p = (phase_buf[i] as usize).min(5);
                    g_sum += a;
                    g_sum2 += a * a;
                    gc_sum += ac;
                    gc_sum2 += ac * ac;
                    g_cnt += 1;
                    p_sum[p] += a;
                    p_sum2[p] += a * a;
                    pc_sum[p] += ac;
                    pc_sum2[p] += ac * ac;
                    p_cnt[p] += 1;
                }
            }
            let global_stats = mean_std_from_moments(g_sum, g_sum2, g_cnt);
            let global_c_stats = mean_std_from_moments(gc_sum, gc_sum2, g_cnt);
            let mut phase_stats = [global_stats; 6];
            let mut phase_c_stats = [global_c_stats; 6];
            for p in 0..6 {
                if p_cnt[p] >= MIN_PHASE_NORM_SAMPLES {
                    phase_stats[p] = mean_std_from_moments(p_sum[p], p_sum2[p], p_cnt[p]);
                    phase_c_stats[p] = mean_std_from_moments(pc_sum[p], pc_sum2[p], p_cnt[p]);
                }
            }
            let mut choice_f_buf = vec![0.0f32; batch_n];
            for i in 0..batch_n {
                if choice_buf[i] {
                    let p = (phase_buf[i] as usize).min(5);
                    let (m, s) = phase_stats[p];
                    let mut a_norm = ((adv_buf[i] as f64 - m) / s) as f32;
                    // Apply undiscounted `P_clear` advantage on combat/tactical phases only (`p != 5`).
                    // On `Phase::SoulShop`, observational `P_clear` suffers survivorship bias
                    // (survivors accumulate unlocks), so shop macro choices are taught causally in PVI.
                    if has_clear_signal && p != 5 {
                        let (mc, sc) = phase_c_stats[p];
                        let a_clr =
                            ((adv_clear_buf[i] as f64 - mc) / sc.max(CLEAR_ADV_STD_FLOOR)) as f32;
                        a_norm += CLEAR_ADV_COEF * a_clr;
                    }
                    adv_buf[i] = a_norm;
                    choice_f_buf[i] = 1.0;
                } else {
                    adv_buf[i] = 0.0;
                }
            }

            t_roll_acc += t_roll.elapsed().as_secs_f64();
            // Overlap prior update's CPU policy evaluation with this update's GPU forward/backward.
            let running_eval = deferred_eval.take().map(|(snap, eval_cpu)| {
                let eval_eps = cfg.eval_episodes;
                let handle = eval_scope.spawn(move || {
                    let t_ev = Instant::now();
                    let (summary, _) =
                        eval_greedy_policy_cpu(data, &eval_cpu, eval_eps, PPO_VAL_SEED, None);
                    (summary, t_ev.elapsed().as_secs_f64())
                });
                (snap, handle)
            });
            let t_upd = Instant::now();

            // 3. Upload rollout tensors + fresh MC clear targets and run pre-shuffled PPO updates.
            let dev = cfg.device;
            let obs_t = Tensor::from_slice(&obs_buf)
                .view([batch_n as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(&mask_buf)
                .view([batch_n as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let act_t = Tensor::from_slice(&act_buf).to_device(dev);
            let old_lp_t = Tensor::from_slice(&old_lp_buf).to_device(dev);
            let adv_t = Tensor::from_slice(&adv_buf).to_device(dev);
            let ret_t = Tensor::from_slice(&ret_buf).to_device(dev);
            let target_probs_t = hl_gauss_targets(&ret_t, &bin_edges_t);
            let choice_f_t = Tensor::from_slice(&choice_f_buf).to_device(dev);

            let mc_batch_n = (batch_n / 2).max(1);
            let sample_ring = |ring_obs: &[f32], ring_y: &[f32], rng: &mut Rng| {
                let n_ring = ring_y.len();
                let take_n = n_ring.min(mc_batch_n);
                let mut s_obs = Vec::with_capacity(take_n * OBS_DIM);
                let mut s_y = Vec::with_capacity(take_n);
                if take_n == n_ring {
                    s_obs.extend_from_slice(&ring_obs[..n_ring * OBS_DIM]);
                    s_y.extend_from_slice(ring_y);
                } else {
                    for _ in 0..take_n {
                        let idx = rng.gen_range(n_ring);
                        s_obs.extend_from_slice(&ring_obs[idx * OBS_DIM..(idx + 1) * OBS_DIM]);
                        s_y.push(ring_y[idx]);
                    }
                }
                (
                    Tensor::from_slice(&s_obs)
                        .view([take_n as i64, OBS_DIM as i64])
                        .to_device(dev),
                    Tensor::from_slice(&s_y).to_device(dev),
                    take_n,
                )
            };
            let mc_rnd_tensors = (!mc_rnd_y_ring.is_empty())
                .then(|| sample_ring(&mc_rnd_obs_ring, &mc_rnd_y_ring, &mut action_rng));
            let mc_clr_tensors = (completed_fresh_eps >= (cfg.num_envs / 2).max(1)
                && !mc_clr_y_ring.is_empty())
            .then(|| sample_ring(&mc_clr_obs_ring, &mc_clr_y_ring, &mut action_rng));

            let mut perm: Vec<i64> = (0..batch_n as i64).collect();
            let mb = cfg.minibatch_size.min(batch_n).max(1);
            let n_mbs = batch_n.div_ceil(mb).max(1);
            let zero_t = Tensor::zeros([1], (Kind::Float, dev));

            let mut pg_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut vf_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut rnd_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut clr_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut ent_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut kl_acc = Tensor::zeros([], (Kind::Float, dev));
            let mut actor_batches = 0usize;
            let mut vf_batches = 0usize;
            let mut rnd_batches = 0usize;
            let mut clr_batches = 0usize;
            let mut kl_batches = 0usize;

            let mut actor_stopped = resume_path.is_some()
                && total_updates >= 10
                && update < RESUME_CRITIC_WARMUP_UPDATES;

            for _epoch in 0..cfg.epochs {
                action_rng.shuffle(&mut perm);
                let perm_t = Tensor::from_slice(&perm).to_device(dev);
                let shuf_obs = obs_t.index_select(0, &perm_t);
                let shuf_mask = mask_t.index_select(0, &perm_t);
                let shuf_act = act_t.index_select(0, &perm_t).unsqueeze(-1);
                let shuf_old_lp = old_lp_t.index_select(0, &perm_t);
                let shuf_adv = adv_t.index_select(0, &perm_t);
                let shuf_target_probs = target_probs_t.index_select(0, &perm_t);
                let shuf_choice_f = choice_f_t.index_select(0, &perm_t);

                let shuf_mc_rnd = mc_rnd_tensors.as_ref().map(|(mo, my, n)| {
                    let mut p: Vec<i64> = (0..*n as i64).collect();
                    action_rng.shuffle(&mut p);
                    let pt = Tensor::from_slice(&p).to_device(dev);
                    (mo.index_select(0, &pt), my.index_select(0, &pt), *n)
                });
                let shuf_mc_clr = mc_clr_tensors.as_ref().map(|(mo, my, n)| {
                    let mut p: Vec<i64> = (0..*n as i64).collect();
                    action_rng.shuffle(&mut p);
                    let pt = Tensor::from_slice(&p).to_device(dev);
                    (mo.index_select(0, &pt), my.index_select(0, &pt), *n)
                });

                let mut epoch_kl_acc = Tensor::zeros([], (Kind::Float, dev));
                let mut epoch_kl_batches = 0usize;
                let mut start_idx = 0i64;
                let mut mb_idx = 0usize;
                while start_idx < batch_n as i64 {
                    let len = (mb as i64).min(batch_n as i64 - start_idx);
                    let b_obs = shuf_obs.narrow(0, start_idx, len);
                    let b_mask = shuf_mask.narrow(0, start_idx, len);
                    let b_act = shuf_act.narrow(0, start_idx, len);
                    let b_old_lp = shuf_old_lp.narrow(0, start_idx, len);
                    let b_adv = shuf_adv.narrow(0, start_idx, len);
                    let b_target_probs = shuf_target_probs.narrow(0, start_idx, len);
                    let b_choice_f = shuf_choice_f.narrow(0, start_idx, len);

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
                        let surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * &b_adv;
                        let policy_loss =
                            -(surr1.minimum(&surr2) * &b_choice_f).sum(Kind::Float) / &b_choice_sum;

                        let probs = log_probs.exp();
                        let safe_term = (&probs * &log_probs).where_self(&b_mask, &zero_t);
                        let ent_elem =
                            -safe_term.sum_dim_intlist([-1].as_slice(), false, Kind::Float);
                        let entropy = (&ent_elem * &b_choice_f).sum(Kind::Float) / &b_choice_sum;

                        let actor_loss = &policy_loss - cur_ent * &entropy;
                        actor_opt.backward_step(&actor_loss, cur_lr, 0.5);

                        pg_acc += policy_loss.detach();
                        ent_acc += entropy.detach();
                        actor_batches += 1;
                    }

                    // Fused single forward_critic call for HL-Gauss value + P_round + P_clear + MoE aux.
                    let slice_for_mb = |opt: &Option<(Tensor, Tensor, usize)>| {
                        opt.as_ref().and_then(|(mo, my, n)| {
                            let s = (mb_idx * (*n)) / n_mbs;
                            let e = (((mb_idx + 1) * (*n)) / n_mbs).min(*n);
                            if e > s {
                                let sl = (e - s) as i64;
                                Some((mo.narrow(0, s as i64, sl), my.narrow(0, s as i64, sl), sl))
                            } else {
                                None
                            }
                        })
                    };
                    let rnd_slice = slice_for_mb(&shuf_mc_rnd);
                    let clr_slice = slice_for_mb(&shuf_mc_clr);

                    let mut cat_parts: Vec<&Tensor> = Vec::with_capacity(3);
                    cat_parts.push(&b_obs);
                    if let Some((ro, _, _)) = &rnd_slice {
                        cat_parts.push(ro);
                    }
                    if let Some((co, _, _)) = &clr_slice {
                        cat_parts.push(co);
                    }
                    let cat_obs = if cat_parts.len() == 1 {
                        b_obs.shallow_clone()
                    } else {
                        Tensor::cat(&cat_parts, 0)
                    };
                    let (all_v_logits, _, all_rnd_logits, all_clr_logits) =
                        net.forward_critic(&cat_obs);

                    let value_logits = all_v_logits.narrow(0, 0, len);
                    let value_log_probs = value_logits.log_softmax(-1, Kind::Float);
                    let value_loss = -(b_target_probs * value_log_probs)
                        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                        .mean(Kind::Float);

                    let mut critic_loss = cfg.value_coef * &value_loss;
                    let mut offset = len;

                    if let Some((_, b_mc_y, sl)) = &rnd_slice {
                        let mc_rnd_logits = all_rnd_logits.narrow(0, offset, *sl);
                        let bce_elem = mc_rnd_logits.clamp_min(0.0) - &mc_rnd_logits * b_mc_y
                            + (-mc_rnd_logits.abs()).exp().log1p();
                        let rnd_loss = bce_elem.mean(Kind::Float);
                        critic_loss = &critic_loss + (0.5 * cfg.clear_coef) * &rnd_loss;
                        rnd_acc += rnd_loss.detach();
                        rnd_batches += 1;
                        offset += *sl;
                    }
                    if let Some((_, b_mc_y, sl)) = &clr_slice {
                        let mc_clr_logits = all_clr_logits.narrow(0, offset, *sl);
                        let bce_elem = mc_clr_logits.clamp_min(0.0) - &mc_clr_logits * b_mc_y
                            + (-mc_clr_logits.abs()).exp().log1p();
                        let clear_loss = bce_elem.mean(Kind::Float);
                        critic_loss = &critic_loss + (0.5 * cfg.clear_coef) * &clear_loss;
                        clr_acc += clear_loss.detach();
                        clr_batches += 1;
                    }

                    critic_opt.backward_step(&critic_loss, cur_lr, 0.5);

                    vf_acc += value_loss.detach();
                    vf_batches += 1;

                    start_idx += len;
                    mb_idx += 1;
                }

                if epoch_kl_batches > 0 {
                    kl_acc += &epoch_kl_acc;
                    kl_batches += epoch_kl_batches;
                    let epoch_kl = f64::try_from(&epoch_kl_acc).unwrap_or(f64::INFINITY)
                        / (epoch_kl_batches as f64);
                    if !epoch_kl.is_finite() || epoch_kl > TARGET_KL {
                        actor_stopped = true;
                    }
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

            if let Some((snap, handle)) = running_eval {
                let t_wait = Instant::now();
                let (summary, ev_dur) = handle.join().expect("background eval thread panicked");
                let ev_wait = t_wait.elapsed().as_secs_f64();
                println!(
                    "upd={:4}/{} steps={:8} ({:6.0} s/s) pool={:3} cliff=R{:2} mc={:6}/{:6} tr={:5.2}({:4.1}%) ev={:5.2} clr={:5.1}% nd={:5.1}% lp={:.2} t/R={:.2} lvl={:4.1} pg={:+.4} vf={:.3} r_bce={:.3} c_bce={:.3} kl={:.4} ent={:.3} [roll={:.1}s upd={:.1}s ev={:.1}s/w={:.1}s]",
                    snap.update_num,
                    total_updates,
                    snap.steps_done,
                    (snap.steps_done as f64) / snap.elapsed,
                    snap.pool_len,
                    snap.cliff_target,
                    snap.mc_rnd_len,
                    snap.mc_clr_len,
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
                    snap.kl,
                    snap.ent,
                    snap.t_roll,
                    snap.t_upd,
                    ev_dur,
                    ev_wait,
                );
                let better = best_summary
                    .as_ref()
                    .is_none_or(|b| is_better_eval(&summary, b));
                if better {
                    best_summary = Some(summary.clone());
                    std::fs::copy(&pending_ot, &best_tmp)?;
                    std::fs::rename(&best_tmp, &best_ot)?;
                    write_metrics_json(&best_metrics_path, &summary)?;
                }
            }

            let steps_done = ((update + 1) * batch_n).min(cfg.total_steps);
            let is_last = update + 1 == total_updates;
            if (update + 1).is_multiple_of(cfg.eval_every_updates) || is_last {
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
                    pool_len: crisis_pool.len(),
                    cliff_target: cliff_target.unwrap_or(0),
                    mc_rnd_len: mc_rnd_y_ring.len(),
                    mc_clr_len: mc_clr_y_ring.len(),
                    mean_train_r,
                    clear_train,
                    pg_loss: last_pg_loss,
                    v_loss: last_v_loss,
                    rnd_loss: last_rnd_loss,
                    clr_loss: last_clr_loss,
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

                net.save(&latest_ot)?;
                let eval_cpu = CpuNet::from_net(&net);
                if !is_last {
                    std::fs::copy(&latest_ot, &pending_ot)?;
                    deferred_eval = Some((snap, eval_cpu));
                } else {
                    let t_eval = Instant::now();
                    let (summary, _) = eval_greedy_policy_cpu(
                        data,
                        &eval_cpu,
                        cfg.eval_episodes,
                        PPO_VAL_SEED,
                        None,
                    );
                    let ev_dur = t_eval.elapsed().as_secs_f64();
                    println!(
                        "upd={:4}/{} steps={:8} ({:6.0} s/s) pool={:3} cliff=R{:2} mc={:6}/{:6} tr={:5.2}({:4.1}%) ev={:5.2} clr={:5.1}% nd={:5.1}% lp={:.2} t/R={:.2} lvl={:4.1} pg={:+.4} vf={:.3} r_bce={:.3} c_bce={:.3} kl={:.4} ent={:.3} [roll={:.1}s upd={:.1}s ev={:.1}s/w={:.1}s]",
                        snap.update_num,
                        total_updates,
                        snap.steps_done,
                        (snap.steps_done as f64) / snap.elapsed,
                        snap.pool_len,
                        snap.cliff_target,
                        snap.mc_rnd_len,
                        snap.mc_clr_len,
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
                        snap.kl,
                        snap.ent,
                        snap.t_roll,
                        snap.t_upd,
                        ev_dur,
                        ev_dur,
                    );
                    let better = best_summary
                        .as_ref()
                        .is_none_or(|b| is_better_eval(&summary, b));
                    if better {
                        best_summary = Some(summary.clone());
                        net.save(&best_ot)?;
                        write_metrics_json(&best_metrics_path, &summary)?;
                    }
                }
            }
        }
        Ok(())
    });
    let _ = std::fs::remove_file(&pending_ot);
    let _ = std::fs::remove_file(&best_tmp);
    run_res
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
