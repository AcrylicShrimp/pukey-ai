use anyhow::Result;
use pukey_cuda::{AutocastBf16Guard, CudaEvent, CudaGraph, CudaStream, GraphPool};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::cpu_infer::CpuNet;
use crate::eval::{
    EvalSummary, eval_greedy_policy, eval_greedy_policy_gpu, is_better_eval, write_metrics_json,
};
use crate::gpu_eval::{CaptureMode, EvalBackend, FULL_OUT_STRIDE, GpuEvalServer, MAX_GPU_BATCH};
use crate::model::{NUM_VALUE_BINS, PolicyValueNet, hl_gauss_targets, make_value_bin_edges};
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

struct RolloutEnv {
    st: ChallengeState,
    crisis_entry_snap: ChallengeState,
    in_win_shop: bool,
    snap_pushed: bool,
    is_fresh_ep: bool,
    prefix_target_round: Option<usize>,
    ep_mc_obs: Vec<f32>,
    ep_mc_step: usize,
    ep_rnd_obs: Vec<f32>,
    ep_rnd_step: usize,
}

impl RolloutEnv {
    fn new(data: &GameData, seed: u64) -> Self {
        let st = ChallengeState::new(data, seed);
        Self {
            crisis_entry_snap: st.clone(),
            st,
            in_win_shop: false,
            snap_pushed: false,
            is_fresh_ep: true,
            prefix_target_round: None,
            ep_mc_obs: Vec::new(),
            ep_mc_step: 0,
            ep_rnd_obs: Vec::new(),
            ep_rnd_step: 0,
        }
    }

    fn reset(
        &mut self,
        data: &GameData,
        rng: &mut Rng,
        next_seed: &mut u64,
        crisis_pool: &[CrisisEntry],
        cliff_target: Option<usize>,
    ) {
        self.ep_mc_obs.clear();
        self.ep_mc_step = 0;
        self.ep_rnd_obs.clear();
        self.ep_rnd_step = 0;
        *next_seed = next_seed.wrapping_add(1);
        let seed = *next_seed;
        let u = rng.next_f32();
        if crisis_pool.len() >= CRISIS_MIN_POOL && u < CRISIS_REPLAY_FRAC {
            let pick = rng.gen_range(crisis_pool.len());
            let mut snap = crisis_pool[pick].state.clone();
            snap.rng = Rng::new(seed ^ 0xa5a5_5a5a_1122_3344);
            self.st = snap;
            self.is_fresh_ep = false;
            self.prefix_target_round = None;
        } else if let Some(target) = cliff_target
            && u < CRISIS_REPLAY_FRAC + PREFIX_REPLAY_FRAC
        {
            self.st = ChallengeState::new(data, seed);
            self.is_fresh_ep = false;
            self.prefix_target_round = Some(target);
        } else {
            self.st = ChallengeState::new(data, seed);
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
    step_obs: Vec<f32>,
    step_mask: Vec<bool>,
    step_lp: Vec<f32>,
    step_val: Vec<f32>,
    step_pc: Vec<f32>,
    pr_dummy: Vec<f32>,
    last_vals: Vec<f32>,
    last_pcs: Vec<f32>,
    rew: Vec<f32>,
    val: Vec<f32>,
    pc: Vec<f32>,
    done: Vec<bool>,
    cleared: Vec<bool>,
    trunc: Vec<bool>,
    trunc_next_val: Vec<f32>,
    trunc_next_pc: Vec<f32>,
    round_cleared: Vec<bool>,
    trunc_envs: Vec<usize>,
    trunc_obs: Vec<f32>,
    trunc_vals: Vec<f32>,
    trunc_pr: Vec<f32>,
    trunc_pc: Vec<f32>,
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
            step_obs: vec![0.0; k * OBS_DIM],
            step_mask: vec![false; k * NUM_ACTIONS],
            step_lp: vec![0.0; k * NUM_ACTIONS],
            step_val: vec![0.0; k],
            step_pc: vec![0.0; k],
            pr_dummy: vec![0.0; k],
            last_vals: vec![0.0; k],
            last_pcs: vec![0.0; k],
            rew: vec![0.0; slots],
            val: vec![0.0; slots],
            pc: vec![0.0; slots],
            done: vec![false; slots],
            cleared: vec![false; slots],
            trunc: vec![false; slots],
            trunc_next_val: vec![0.0; slots],
            trunc_next_pc: vec![0.0; slots],
            round_cleared: vec![false; slots],
            trunc_envs: Vec::with_capacity(k),
            trunc_obs: Vec::new(),
            trunc_vals: Vec::new(),
            trunc_pr: Vec::new(),
            trunc_pc: Vec::new(),
        }
    }
}

#[derive(Default)]
struct WorkerEvents {
    rnd_segs: Vec<(Vec<f32>, f32)>,
    clr_segs: Vec<(Vec<f32>, f32)>,
    completed_fresh: usize,
    bust_rounds: Vec<usize>,
    new_crisis: Vec<CrisisEntry>,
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
    c_rnd_y: Tensor,
    c_clr_y: Tensor,
    c_weights_gpu: Tensor,
    c_vf_acc: Tensor,
    c_rnd_acc: Tensor,
    c_clr_acc: Tensor,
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
        let c_rnd_y = Tensor::zeros([mc_mb], (Kind::Float, dev));
        let c_clr_y = Tensor::zeros([mc_mb], (Kind::Float, dev));
        let c_weights_gpu = Tensor::ones([3], (Kind::Float, dev));
        let c_vf_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_rnd_acc = Tensor::zeros([], (Kind::Float, dev));
        let c_clr_acc = Tensor::zeros([], (Kind::Float, dev));

        let critic_snap = critic_opt.snapshot_state();
        let run_critic_step = || {
            let (critic_loss, value_loss, rnd_loss, clr_loss) = {
                let _ac = AutocastBf16Guard::enter();
                let (all_v_logits, _, all_rnd_logits, all_clr_logits) =
                    net.forward_critic(&c_cat_obs);
                let value_logits = all_v_logits.narrow(0, 0, mb);
                let value_log_probs = value_logits.log_softmax(-1, Kind::Float);
                let value_loss = -(&c_target_probs * value_log_probs)
                    .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                    .mean(Kind::Float);

                let mc_rnd_logits = all_rnd_logits.narrow(0, mb, mc_mb).to_kind(Kind::Float);
                let rnd_loss = (mc_rnd_logits.clamp_min(0.0) - &mc_rnd_logits * &c_rnd_y
                    + (-mc_rnd_logits.abs()).exp().log1p())
                .mean(Kind::Float);

                let mc_clr_logits = all_clr_logits
                    .narrow(0, mb + mc_mb, mc_mb)
                    .to_kind(Kind::Float);
                let clr_loss = (mc_clr_logits.clamp_min(0.0) - &mc_clr_logits * &c_clr_y
                    + (-mc_clr_logits.abs()).exp().log1p())
                .mean(Kind::Float);

                let w_val = c_weights_gpu.narrow(0, 0, 1).squeeze_dim(0);
                let w_rnd = c_weights_gpu.narrow(0, 1, 1).squeeze_dim(0);
                let w_clr = c_weights_gpu.narrow(0, 2, 1).squeeze_dim(0);
                let critic_loss = &w_val * &value_loss + &w_rnd * &rnd_loss + &w_clr * &clr_loss;
                (critic_loss, value_loss, rnd_loss, clr_loss)
            };
            critic_opt.backward_step_graphed(&critic_loss, 0.5);

            tch::no_grad(|| {
                let _ = c_vf_acc.shallow_clone().g_add_(&value_loss.detach());
                let _ = c_rnd_acc.shallow_clone().g_add_(&rnd_loss.detach());
                let _ = c_clr_acc.shallow_clone().g_add_(&clr_loss.detach());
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
            c_rnd_y,
            c_clr_y,
            c_weights_gpu,
            c_vf_acc,
            c_rnd_acc,
            c_clr_acc,
            critic_graph,
            critic_stream: CudaStream::new(dev_idx),
            fork_ev: CudaEvent::new(),
            join_ev: CudaEvent::new(),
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
    crisis_pool: &'a [CrisisEntry],
    cliff_target: Option<usize>,
    update: usize,
    rollout_steps: usize,
    gamma_round: f32,
    gamma_intra: f32,
    gae_lambda: f32,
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
    w_adv_c: &mut [f32],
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
            &mut w.pr_dummy,
            &mut w.step_pc,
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
            w.pc[idx] = w.step_pc[e];

            let env = &mut w.envs[e];
            if env.ep_rnd_step < ROUND_HEAD_STRIDE1_STEPS
                || env.ep_rnd_step.is_multiple_of(ROUND_TAIL_STRIDE)
            {
                env.ep_rnd_obs.extend_from_slice(obs_row);
            }
            env.ep_rnd_step += 1;

            if env.is_fresh_ep {
                if env.st.phase == Phase::SoulShop
                    || env.ep_mc_step.is_multiple_of(MC_SAMPLE_STRIDE)
                {
                    env.ep_mc_obs.extend_from_slice(obs_row);
                }
                env.ep_mc_step += 1;
            }

            let res = env.st.step(data, act);
            w.rew[idx] = res.reward;
            w.done[idx] = res.done;
            w.cleared[idx] = res.cleared;
            w.trunc[idx] = false;
            w.trunc_next_val[idx] = 0.0;
            w.trunc_next_pc[idx] = 0.0;
            w.round_cleared[idx] = res.round_cleared;

            if res.cleared || res.round_cleared {
                if !env.ep_rnd_obs.is_empty() {
                    ev.rnd_segs.push((std::mem::take(&mut env.ep_rnd_obs), 1.0));
                }
                env.ep_rnd_step = 0;
            } else if res.player_busted || res.done {
                if !env.ep_rnd_obs.is_empty() {
                    ev.rnd_segs.push((std::mem::take(&mut env.ep_rnd_obs), 0.0));
                }
                env.ep_rnd_step = 0;
            }

            if env.is_fresh_ep && res.done {
                if !env.ep_mc_obs.is_empty() {
                    ev.clr_segs.push((
                        std::mem::take(&mut env.ep_mc_obs),
                        if res.cleared { 1.0 } else { 0.0 },
                    ));
                }
                env.ep_mc_step = 0;
                ev.completed_fresh += 1;
            }

            if res.player_busted && env.is_fresh_ep {
                ev.bust_rounds.push(env.st.round);
                if !env.snap_pushed && env.st.round >= CRISIS_MIN_ROUND {
                    ev.new_crisis.push(CrisisEntry {
                        state: env.crisis_entry_snap.clone(),
                        inserted_update: p.update,
                    });
                    env.snap_pushed = true;
                }
            }

            let prefix_truncated = !res.done
                && env
                    .prefix_target_round
                    .is_some_and(|target| env.st.round > target);
            if prefix_truncated {
                w.trunc[idx] = true;
                w.trunc_envs.push(e);
                continue;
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
                    &mut w.rng,
                    &mut w.next_seed,
                    p.crisis_pool,
                    p.cliff_target,
                );
            } else if env.st.phase == Phase::SoulShop && !env.st.shop_is_lose {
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

        if !w.trunc_envs.is_empty() {
            let nt = w.trunc_envs.len();
            w.trunc_obs.resize(nt * OBS_DIM, 0.0);
            w.trunc_vals.resize(nt, 0.0);
            w.trunc_pr.resize(nt, 0.0);
            w.trunc_pc.resize(nt, 0.0);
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
            );
            for (row, &e) in w.trunc_envs.iter().enumerate() {
                let idx = e * rollout_steps + t;
                w.trunc_next_val[idx] = w.trunc_vals[row];
                w.trunc_next_pc[idx] = w.trunc_pc[row];
                w.envs[e].reset(
                    data,
                    &mut w.rng,
                    &mut w.next_seed,
                    p.crisis_pool,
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
        &mut w.pr_dummy,
        &mut w.last_pcs,
    );

    for e in 0..k {
        let base = e * rollout_steps;
        let mut gae = 0.0f32;
        let mut gae_c = 0.0f32;
        for t in (0..rollout_steps).rev() {
            let idx = base + t;
            let step_gamma = if w.round_cleared[idx] {
                p.gamma_round
            } else {
                p.gamma_intra
            };
            let step_lambda = if w.round_cleared[idx] {
                p.gae_lambda
            } else {
                0.98
            };
            let (next_val, next_pc, next_gae_mult) = if w.done[idx] {
                (0.0, 0.0, 0.0)
            } else if w.trunc[idx] {
                (w.trunc_next_val[idx], w.trunc_next_pc[idx], 0.0)
            } else if t + 1 < rollout_steps {
                (w.val[idx + 1], w.pc[idx + 1], 1.0)
            } else {
                (w.last_vals[e], w.last_pcs[e], 1.0)
            };
            let delta = w.rew[idx] + step_gamma * next_val - w.val[idx];
            gae = delta + step_gamma * step_lambda * next_gae_mult * gae;
            w_adv[idx] = gae;
            w_ret[idx] = gae + w.val[idx];

            let r_clear = if w.cleared[idx] { 1.0f32 } else { 0.0f32 };
            let delta_c = r_clear + next_pc - w.pc[idx];
            gae_c = delta_c + p.gae_lambda * next_gae_mult * gae_c;
            w_adv_c[idx] = gae_c;
        }
    }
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
    adv_clear_buf: &mut [f32],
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
                        w.pc[idx] = out_chunk[out_base + NUM_ACTIONS + 2];

                        let env = &mut w.envs[e];
                        if env.ep_rnd_step < ROUND_HEAD_STRIDE1_STEPS
                            || env.ep_rnd_step.is_multiple_of(ROUND_TAIL_STRIDE)
                        {
                            env.ep_rnd_obs.extend_from_slice(obs_row);
                        }
                        env.ep_rnd_step += 1;

                        if env.is_fresh_ep {
                            if env.st.phase == Phase::SoulShop
                                || env.ep_mc_step.is_multiple_of(MC_SAMPLE_STRIDE)
                            {
                                env.ep_mc_obs.extend_from_slice(obs_row);
                            }
                            env.ep_mc_step += 1;
                        }

                        let res = env.st.step(data, act);
                        w.rew[idx] = res.reward;
                        w.done[idx] = res.done;
                        w.cleared[idx] = res.cleared;
                        w.trunc[idx] = false;
                        w.trunc_next_val[idx] = 0.0;
                        w.trunc_next_pc[idx] = 0.0;
                        w.round_cleared[idx] = res.round_cleared;

                        if res.cleared || res.round_cleared {
                            if !env.ep_rnd_obs.is_empty() {
                                ev.rnd_segs.push((std::mem::take(&mut env.ep_rnd_obs), 1.0));
                            }
                            env.ep_rnd_step = 0;
                        } else if res.player_busted || res.done {
                            if !env.ep_rnd_obs.is_empty() {
                                ev.rnd_segs.push((std::mem::take(&mut env.ep_rnd_obs), 0.0));
                            }
                            env.ep_rnd_step = 0;
                        }

                        if env.is_fresh_ep && res.done {
                            if !env.ep_mc_obs.is_empty() {
                                ev.clr_segs.push((
                                    std::mem::take(&mut env.ep_mc_obs),
                                    if res.cleared { 1.0 } else { 0.0 },
                                ));
                            }
                            env.ep_mc_step = 0;
                            ev.completed_fresh += 1;
                        }

                        if res.player_busted && env.is_fresh_ep {
                            ev.bust_rounds.push(env.st.round);
                            if !env.snap_pushed && env.st.round >= CRISIS_MIN_ROUND {
                                ev.new_crisis.push(CrisisEntry {
                                    state: env.crisis_entry_snap.clone(),
                                    inserted_update: p.update,
                                });
                                env.snap_pushed = true;
                            }
                        }

                        let prefix_truncated = !res.done
                            && env
                                .prefix_target_round
                                .is_some_and(|target| env.st.round > target);
                        if prefix_truncated {
                            w.trunc[idx] = true;
                            w.trunc_envs.push(e);
                            continue;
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
                                &mut w.rng,
                                &mut w.next_seed,
                                p.crisis_pool,
                                p.cliff_target,
                            );
                        } else if env.st.phase == Phase::SoulShop && !env.st.shop_is_lose {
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
                w.trunc_next_val[idx] = crit_src[row * 3];
                w.trunc_next_pc[idx] = crit_src[row * 3 + 2];
                w.envs[e].reset(
                    data,
                    &mut w.rng,
                    &mut w.next_seed,
                    p.crisis_pool,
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
        .zip(crit_src.par_chunks(worker_chunk_envs * 3))
        .zip(adv_buf.par_chunks_mut(worker_step_chunk))
        .zip(adv_clear_buf.par_chunks_mut(worker_step_chunk))
        .zip(ret_buf.par_chunks_mut(worker_step_chunk))
        .for_each(|((((w, c_chunk), w_adv), w_adv_c), w_ret)| {
            let k = w.envs.len();
            for e in 0..k {
                w.last_vals[e] = c_chunk[e * 3];
                w.last_pcs[e] = c_chunk[e * 3 + 2];
            }
            for e in 0..k {
                let base = e * rollout_steps;
                let mut gae = 0.0f32;
                let mut gae_c = 0.0f32;
                for t in (0..rollout_steps).rev() {
                    let idx = base + t;
                    let step_gamma = if w.round_cleared[idx] {
                        p.gamma_round
                    } else {
                        p.gamma_intra
                    };
                    let step_lambda = if w.round_cleared[idx] {
                        p.gae_lambda
                    } else {
                        0.98
                    };
                    let (next_val, next_pc, next_gae_mult) = if w.done[idx] {
                        (0.0, 0.0, 0.0)
                    } else if w.trunc[idx] {
                        (w.trunc_next_val[idx], w.trunc_next_pc[idx], 0.0)
                    } else if t + 1 < rollout_steps {
                        (w.val[idx + 1], w.pc[idx + 1], 1.0)
                    } else {
                        (w.last_vals[e], w.last_pcs[e], 1.0)
                    };
                    let delta = w.rew[idx] + step_gamma * next_val - w.val[idx];
                    gae = delta + step_gamma * step_lambda * next_gae_mult * gae;
                    w_adv[idx] = gae;
                    w_ret[idx] = gae + w.val[idx];

                    let r_clear = if w.cleared[idx] { 1.0f32 } else { 0.0f32 };
                    let delta_c = r_clear + next_pc - w.pc[idx];
                    gae_c = delta_c + p.gae_lambda * next_gae_mult * gae_c;
                    w_adv_c[idx] = gae_c;
                }
            }
        });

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
    adv_clear_buf: &mut [f32],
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
        .zip(adv_clear_buf.par_chunks_mut(worker_step_chunk))
        .zip(ret_buf.par_chunks_mut(worker_step_chunk))
        .map(
            |(
                (
                    (((((((w, w_obs), w_mask), w_act), w_old_lp), w_phase), w_choice), w_adv),
                    w_adv_c,
                ),
                w_ret,
            )| {
                run_one_rollout_worker(
                    w, backend, p, w_obs, w_mask, w_act, w_old_lp, w_phase, w_choice, w_adv,
                    w_adv_c, w_ret,
                )
            },
        )
        .collect()
}

pub fn run_training(data: &GameData, cfg: &TrainConfig, resume_path: Option<&Path>) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    tch::manual_seed(cfg.seed as i64);
    let mut net = PolicyValueNet::new(cfg.device);
    if let Some(p) = resume_path {
        net.load(p)?;
        println!("Resumed weights from {}", p.display());
    }

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);

    let batch_n = cfg.num_envs * cfg.rollout_steps;
    let mb_default = cfg.minibatch_size.min(batch_n).max(1);
    let mut ppo_graphs = match cfg.device {
        Device::Cuda(dev_idx)
            if pukey_cuda::is_available() && batch_n >= mb_default && mb_default >= 2 =>
        {
            let mc_mb = (mb_default / 2).max(1) as i64;
            Some(PpoCudaGraphs::capture(
                dev_idx,
                mb_default as i64,
                mc_mb,
                cfg.clip_eps,
                &net,
                &mut actor_opt,
                &mut critic_opt,
            ))
        }
        _ => None,
    };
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

    let mut crisis_pool: Vec<CrisisEntry> = Vec::with_capacity(CRISIS_POOL_CAP);
    let mut crisis_cursor: usize = 0;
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
    let mut phase_buf = vec![0u8; batch_n];
    let mut choice_buf = vec![false; batch_n];
    let mut choice_f_buf = vec![0.0f32; batch_n];
    let mut adv_buf = vec![0.0f32; batch_n];
    let mut adv_clear_buf = vec![0.0f32; batch_n];
    let mut ret_buf = vec![0.0f32; batch_n];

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

    let print_eval = |snap: &EvalSnapshot, summary: &EvalSummary, ev_dur: f64, ev_wait: f64| {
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
    };

    let pending_ot = cfg.out_dir.join("eval_pending.ot");
    let best_ot = cfg.out_dir.join("best.ot");
    let best_tmp = cfg.out_dir.join("best.ot.tmp");
    let best_metrics_path = cfg.out_dir.join("best_metrics.json");
    let latest_ot = cfg.out_dir.join("latest.ot");
    // Bounded Rayon pool for background CPU eval so it overlaps cleanly with GPU updates and
    // leaves headroom for 8-thread rollout workers on dual-CCD CPUs.
    let eval_threads = if gpu_eval.is_some() {
        (rayon::current_num_threads() / 2).clamp(1, 16)
    } else {
        rayon::current_num_threads()
    };
    let eval_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(eval_threads)
        .build()
        .expect("failed to build PPO background eval pool");

    let start = Instant::now();
    let mut t_roll_acc = 0.0f64;
    let mut t_upd_acc = 0.0f64;
    let run_res = std::thread::scope(|eval_scope| -> Result<()> {
        let mut running_eval: Option<(
            EvalSnapshot,
            std::thread::ScopedJoinHandle<'_, (EvalSummary, f64)>,
        )> = None;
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
                crisis_pool: &crisis_pool,
                cliff_target,
                update,
                rollout_steps: cfg.rollout_steps,
                gamma_round: cfg.gamma_round,
                gamma_intra: cfg.gamma_intra,
                gae_lambda: cfg.gae_lambda,
            };
            let events: Vec<WorkerEvents> = if let Some(ref mut server) = gpu_eval {
                run_rollout_gpu_direct(
                    &mut workers,
                    server,
                    &rollout_params,
                    cfg.num_envs,
                    worker_chunk_envs,
                    worker_step_chunk,
                    &mut obs_buf,
                    &mut mask_buf,
                    &mut act_buf,
                    &mut old_lp_buf,
                    &mut phase_buf,
                    &mut choice_buf,
                    &mut adv_buf,
                    &mut adv_clear_buf,
                    &mut ret_buf,
                )
            } else {
                let cpu_net = CpuNet::from_net(&net);
                run_rollout_workers_cpu(
                    &mut workers,
                    EvalBackend::Cpu(&cpu_net),
                    &rollout_params,
                    worker_step_chunk,
                    &mut obs_buf,
                    &mut mask_buf,
                    &mut act_buf,
                    &mut old_lp_buf,
                    &mut phase_buf,
                    &mut choice_buf,
                    &mut adv_buf,
                    &mut adv_clear_buf,
                    &mut ret_buf,
                )
            };

            for ev in events {
                for (seg, y) in ev.rnd_segs {
                    push_mc_segment(
                        &mut mc_rnd_obs_ring,
                        &mut mc_rnd_y_ring,
                        &mut mc_rnd_cursor,
                        mc_rnd_cap,
                        &seg,
                        y,
                    );
                }
                for (seg, y) in ev.clr_segs {
                    push_mc_segment(
                        &mut mc_clr_obs_ring,
                        &mut mc_clr_y_ring,
                        &mut mc_clr_cursor,
                        mc_clr_cap,
                        &seg,
                        y,
                    );
                }
                completed_fresh_eps += ev.completed_fresh;
                for r in ev.bust_rounds {
                    if recent_bust_rounds.len() >= BUST_WINDOW_CAP {
                        recent_bust_rounds.pop_front();
                    }
                    recent_bust_rounds.push_back(r);
                }
                for entry in ev.new_crisis {
                    if crisis_pool.len() < CRISIS_POOL_CAP {
                        crisis_pool.push(entry);
                    } else {
                        crisis_pool[crisis_cursor] = entry;
                        crisis_cursor = (crisis_cursor + 1) % CRISIS_POOL_CAP;
                    }
                }
                recent_rounds.extend(ev.recent_rounds);
                recent_clears += ev.recent_clears;
                recent_eps += ev.recent_eps;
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
                    choice_f_buf[i] = 0.0;
                }
            }

            t_roll_acc += t_roll.elapsed().as_secs_f64();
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

            let mb = cfg.minibatch_size.min(batch_n).max(1);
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
            let sample_ring = |ring_obs: &[f32], ring_y: &[f32], rng: &mut Rng| {
                let n_ring = ring_y.len();
                let take_n = if use_graph {
                    mc_batch_n
                } else {
                    n_ring.min(mc_batch_n)
                };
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

            let has_rnd = mc_rnd_tensors.is_some();
            let has_clr = mc_clr_tensors.is_some();
            if let Some(ref mut g) = ppo_graphs {
                let cw = [
                    cfg.value_coef as f32,
                    if has_rnd {
                        (0.5 * cfg.clear_coef) as f32
                    } else {
                        0.0
                    },
                    if has_clr {
                        (0.5 * cfg.clear_coef) as f32
                    } else {
                        0.0
                    },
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
                let shuf_mc_clr = mc_clr_tensors.as_ref().map(|(mo, my, n)| {
                    let pt = device_randperm(*n as i64, dev);
                    (mo.index_select(0, &pt), my.index_select(0, &pt), *n)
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
                                if let Some((co, cy, _)) = &clr_slice {
                                    g.c_cat_obs.narrow(0, g.mb + g.mc_mb, g.mc_mb).copy_(co);
                                    g.c_clr_y.copy_(cy);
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
                        if has_clr {
                            clr_batches += 1;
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

                        // Fused single forward_critic call for HL-Gauss value + P_round + P_clear.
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
                if has_clr {
                    clr_acc += &g.c_clr_acc;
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

            if running_eval.as_ref().is_some_and(|(_, h)| h.is_finished())
                && let Some((snap, handle)) = running_eval.take()
            {
                let t_wait = Instant::now();
                let (summary, ev_dur) = handle.join().expect("background eval thread panicked");
                let ev_wait = t_wait.elapsed().as_secs_f64();
                print_eval(&snap, &summary, ev_dur, ev_wait);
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
                // Join any still-running prior background eval before overwriting `pending_ot`.
                if let Some((snap, handle)) = running_eval.take() {
                    let t_wait = Instant::now();
                    let (summary, ev_dur) = handle.join().expect("background eval thread panicked");
                    let ev_wait = t_wait.elapsed().as_secs_f64();
                    print_eval(&snap, &summary, ev_dur, ev_wait);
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
                if !is_last {
                    // Unified non-blocking eval across all devices: snapshot `CpuNet` and overlap
                    // with the next `eval_every_updates` rollout/update window on idle CPU cores.
                    std::fs::copy(&latest_ot, &pending_ot)?;
                    let eval_cpu = CpuNet::from_net(&net);
                    let eval_eps = cfg.eval_episodes;
                    let pool_ref = &eval_pool;
                    let handle = eval_scope.spawn(move || {
                        let t_ev = Instant::now();
                        let (summary, _) = pool_ref.install(|| {
                            eval_greedy_policy(
                                data,
                                EvalBackend::Cpu(&eval_cpu),
                                eval_eps,
                                PPO_VAL_SEED,
                                None,
                            )
                        });
                        (summary, t_ev.elapsed().as_secs_f64())
                    });
                    running_eval = Some((snap, handle));
                } else {
                    let t_eval = Instant::now();
                    let (summary, _) = if let Some(ref mut server) = gpu_eval {
                        eval_greedy_policy_gpu(data, server, cfg.eval_episodes, PPO_VAL_SEED, None)
                    } else {
                        let eval_cpu = CpuNet::from_net(&net);
                        eval_greedy_policy(
                            data,
                            EvalBackend::Cpu(&eval_cpu),
                            cfg.eval_episodes,
                            PPO_VAL_SEED,
                            None,
                        )
                    };
                    let ev_dur = t_eval.elapsed().as_secs_f64();
                    print_eval(&snap, &summary, ev_dur, ev_dur);
                    let better = best_summary
                        .as_ref()
                        .is_none_or(|b| is_better_eval(&summary, b));
                    if better {
                        best_summary = Some(summary.clone());
                        std::fs::copy(&latest_ot, &best_tmp)?;
                        std::fs::rename(&best_tmp, &best_ot)?;
                        write_metrics_json(&best_metrics_path, &summary)?;
                    }
                }
            }
        }
        if let Some((snap, handle)) = running_eval.take() {
            let t_wait = Instant::now();
            let (summary, ev_dur) = handle.join().expect("background eval thread panicked");
            let ev_wait = t_wait.elapsed().as_secs_f64();
            print_eval(&snap, &summary, ev_dur, ev_wait);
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
