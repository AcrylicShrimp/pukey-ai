use anyhow::{Context, Result, bail};
use pukey_cuda::AutocastBf16Guard;
use pukey_sim::action::Action;
use pukey_sim::{
    ChallengeState, GLOBAL_DIM, GameData, NUM_ACTIONS, OBS_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET,
    Phase, ROUND_TURN_GAMMA, Rng, SLOT_DIM, SLOT_INTACT_OFFSET, StepResult,
};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::f64::consts::SQRT_2;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tch::{Device, Kind, Tensor, nn, nn::Module};

use crate::eval::{EvalSummary, is_better_eval, write_metrics_json};
use crate::model::{
    GROUP_DECAY, GROUP_NO_DECAY, NUM_VALUE_BINS, bce_with_logits_mean, cond_nd_bce_mean,
    hl_gauss_targets, make_value_bin_centers, make_value_bin_edges, select_greedy_action,
};
use crate::optim::FlatAdamW;
use crate::snapshot_bank::{
    MIN_MILESTONE_REWIND_ROUND, RECENT_CRISIS_TTL, ResetPlan, SnapshotBank, SnapshotMode,
    SnapshotSource, generate_explore_random,
};

const NEG_MASK_VAL: f64 = -1.0e9;
const THINK_ARCH_TENSOR_NAME: &str = "__think_arch__";
const NUM_BUCKETS: usize = 4;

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
const INNER_ADV_COEF: f32 = 0.35;
const CLEAR_ADV_COEF: f32 = 0.50;
const ND_ADV_COEF: f32 = 0.25;
const SURV_ADV_STD_FLOOR: f64 = 0.01;
const EVAL_FORWARD_BATCH: usize = 512;
const POLICY_SHIFT_MAX_EPS: usize = 64;

/// Architecture hyperparameters for the pure-RL 7-token looped latent-thinking network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkArch {
    pub d_model: i64,
    pub attn_heads: i64,
    pub ffn_dim: i64,
}

impl ThinkArch {
    pub const DEFAULT_256: Self = Self {
        d_model: 256,
        attn_heads: 8,
        ffn_dim: 512,
    };

    pub fn validate(&self) -> Result<()> {
        if self.d_model <= 0 || self.d_model > 4096 {
            bail!("d_model must be in 1..=4096 (got {})", self.d_model);
        }
        if self.attn_heads <= 0 || self.attn_heads > 64 {
            bail!("attn_heads must be in 1..=64 (got {})", self.attn_heads);
        }
        if self.d_model % self.attn_heads != 0 {
            bail!(
                "d_model ({}) must be divisible by attn_heads ({})",
                self.d_model,
                self.attn_heads
            );
        }
        if self.ffn_dim <= 0 || self.ffn_dim > 16384 {
            bail!("ffn_dim must be in 1..=16384 (got {})", self.ffn_dim);
        }
        Ok(())
    }

    #[inline]
    pub const fn head_dim(&self) -> i64 {
        self.d_model / self.attn_heads
    }
}

fn ortho_linear(p: &nn::Path, in_dim: i64, out_dim: i64, gain: f64) -> nn::Linear {
    let w_cpu = nn::init(
        nn::Init::Orthogonal { gain },
        &[out_dim, in_dim],
        Device::Cpu,
    );
    let ws = p
        .set_group(GROUP_DECAY)
        .var_copy("weight", &w_cpu.to_device(p.device()));
    let bs = Some(
        p.set_group(GROUP_NO_DECAY)
            .var("bias", &[out_dim], nn::Init::Const(0.0)),
    );
    nn::Linear { ws, bs }
}

fn no_decay_ln(p: &nn::Path, dim: i64) -> nn::LayerNorm {
    nn::layer_norm(
        p.set_group(GROUP_NO_DECAY),
        vec![dim],
        nn::LayerNormConfig::default(),
    )
}

#[inline]
fn linear_3d(lin: &nn::Linear, x: &Tensor) -> Tensor {
    let sz = x.size();
    lin.forward(&x.reshape([sz[0] * sz[1], sz[2]]))
        .view([sz[0], sz[1], -1])
}

#[inline]
fn masked_log_softmax(logits: &Tensor, mask: &Tensor) -> Tensor {
    logits
        .where_scalarother(mask, NEG_MASK_VAL)
        .log_softmax(-1, Kind::Float)
}

fn split_obs(obs: &Tensor) -> (Tensor, Tensor, Tensor) {
    let b = obs.size()[0];
    let global = obs.narrow(1, 0, GLOBAL_DIM as i64);
    let slots = obs
        .narrow(1, GLOBAL_DIM as i64, (3 * SLOT_DIM) as i64)
        .view([b, 3, SLOT_DIM as i64]);
    let offers = obs
        .narrow(
            1,
            (GLOBAL_DIM + 3 * SLOT_DIM) as i64,
            (3 * OFFER_DIM) as i64,
        )
        .view([b, 3, OFFER_DIM as i64]);
    (global, slots, offers)
}

/// Thin 1-layer input projections feeding ONE shared weight-tied 7-token ThinkBlock
/// with static input injection (`[s_prev, x_0_norm]`) and post-step sandwich LayerNorm.
#[derive(Debug)]
pub struct Looped7TokenTrunk {
    arch: ThinkArch,
    global_enc: nn::Linear,
    slot_enc: nn::Linear,
    offer_enc: nn::Linear,
    x_ln: nn::LayerNorm,
    inj_proj: nn::Linear,
    attn_ln: nn::LayerNorm,
    attn_qkv: nn::Linear,
    attn_q_ln: nn::LayerNorm,
    attn_k_ln: nn::LayerNorm,
    attn_out: nn::Linear,
    ffn_ln: nn::LayerNorm,
    ffn_gate_up: nn::Linear,
    ffn_down: nn::Linear,
    step_ln: nn::LayerNorm,
}

impl Looped7TokenTrunk {
    fn new(p: &nn::Path, arch: ThinkArch) -> Self {
        let d = arch.d_model;
        let head_d = arch.head_dim();
        let fd = arch.ffn_dim;
        let res_gain = 1.0 / SQRT_2;

        // `inj_proj: 2d -> d` initializes `s_prev` with gain=0.5 and `x_0_norm` with gain=1.0.
        let s_w = nn::init(nn::Init::Orthogonal { gain: 0.5 }, &[d, d], Device::Cpu);
        let x_w = nn::init(nn::Init::Orthogonal { gain: 1.0 }, &[d, d], Device::Cpu);
        let inj_w_cpu = Tensor::cat(&[&s_w, &x_w], 1);
        let inj_p = p / "inj_proj";
        let inj_proj = nn::Linear {
            ws: inj_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &inj_w_cpu.to_device(inj_p.device())),
            bs: Some(
                inj_p
                    .set_group(GROUP_NO_DECAY)
                    .var("bias", &[d], nn::Init::Const(0.0)),
            ),
        };

        let gate_w = nn::init(nn::Init::Orthogonal { gain: SQRT_2 }, &[fd, d], Device::Cpu);
        let up_w = nn::init(nn::Init::Orthogonal { gain: SQRT_2 }, &[fd, d], Device::Cpu);
        let gu_w_cpu = Tensor::cat(&[&gate_w, &up_w], 0);
        let gu_p = p / "ffn_gate_up";
        let ffn_gate_up = nn::Linear {
            ws: gu_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &gu_w_cpu.to_device(gu_p.device())),
            bs: Some(
                gu_p.set_group(GROUP_NO_DECAY)
                    .var("bias", &[2 * fd], nn::Init::Const(0.0)),
            ),
        };

        Self {
            arch,
            global_enc: ortho_linear(&(p / "global_enc"), GLOBAL_DIM as i64, d, 1.0),
            slot_enc: ortho_linear(&(p / "slot_enc"), SLOT_DIM as i64, d, 1.0),
            offer_enc: ortho_linear(&(p / "offer_enc"), OFFER_DIM as i64, d, 1.0),
            x_ln: no_decay_ln(&(p / "x_ln"), d),
            inj_proj,
            attn_ln: no_decay_ln(&(p / "attn_ln"), d),
            attn_qkv: ortho_linear(&(p / "attn_qkv"), d, 3 * d, 1.0),
            attn_q_ln: no_decay_ln(&(p / "attn_q_ln"), head_d),
            attn_k_ln: no_decay_ln(&(p / "attn_k_ln"), head_d),
            attn_out: ortho_linear(&(p / "attn_out"), d, d, res_gain),
            ffn_ln: no_decay_ln(&(p / "ffn_ln"), d),
            ffn_gate_up,
            ffn_down: ortho_linear(&(p / "ffn_down"), fd, d, res_gain),
            step_ln: no_decay_ln(&(p / "step_ln"), d),
        }
    }

    /// Encodes raw observation `[B, OBS_DIM]` into static normalized 7 tokens `[B, 7, d]`,
    /// validity mask `[B, 7]` (bool), and broadcast float mask `[B, 7, 1]` matching activation dtype.
    pub fn encode_static(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor) {
        let (global, slots, offers) = split_obs(obs);
        let b = global.size()[0];
        let dev = global.device();

        let tok_g = self.global_enc.forward(&global).unsqueeze(1);
        let act_kind = tok_g.kind();
        let slot_valid = slots.select(2, SLOT_INTACT_OFFSET as i64).gt(0.5);
        let offer_valid = offers.select(2, OFFER_PRESENT_OFFSET as i64).gt(0.5);
        let g_valid = Tensor::ones([b, 1], (Kind::Bool, dev));
        let tok_valid = Tensor::cat(&[&g_valid, &slot_valid, &offer_valid], 1);
        let tok_valid_f = tok_valid.to_kind(act_kind).unsqueeze(-1);
        let slot_valid_f = tok_valid_f.narrow(1, 1, 3);
        let offer_valid_f = tok_valid_f.narrow(1, 4, 3);

        let tok_s = linear_3d(&self.slot_enc, &slots) * &slot_valid_f;
        let tok_o = linear_3d(&self.offer_enc, &offers) * &offer_valid_f;
        let x_0_raw = Tensor::cat(&[&tok_g, &tok_s, &tok_o], 1);
        let x_0_norm = self.x_ln.forward(&x_0_raw) * &tok_valid_f;
        (x_0_norm, tok_valid, tok_valid_f)
    }

    /// Executes one weight-tied recurrent thinking step with static input injection.
    pub fn think_step(
        &self,
        s_prev: &Tensor,
        x_0_norm: &Tensor,
        tok_valid: &Tensor,
        tok_valid_f: &Tensor,
    ) -> Tensor {
        let b = s_prev.size()[0];
        let d = self.arch.d_model;
        let heads = self.arch.attn_heads;
        let head_d = self.arch.head_dim();
        let fd = self.arch.ffn_dim;

        let inj_in = Tensor::cat(&[s_prev, x_0_norm], -1);
        let h = linear_3d(&self.inj_proj, &inj_in) * tok_valid_f;

        // Masked Pre-Norm 7-token Self-Attention with per-head QK-Norm.
        let xn = self.attn_ln.forward(&h);
        let qkv = linear_3d(&self.attn_qkv, &xn).view([b, 7, 3, heads, head_d]);
        let q = self.attn_q_ln.forward(&qkv.select(2, 0).transpose(1, 2));
        let k = self.attn_k_ln.forward(&qkv.select(2, 1).transpose(1, 2));
        let v = qkv.select(2, 2).transpose(1, 2);
        let scale = (head_d as f64).sqrt().recip();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
        let attn = scores
            .where_scalarother(&key_mask, NEG_MASK_VAL)
            .softmax(-1, Kind::Float)
            .to_kind(q.kind());
        let ctx = attn.matmul(&v).transpose(1, 2).reshape([b, 7, d]);
        let h = (&h + linear_3d(&self.attn_out, &ctx)) * tok_valid_f;

        // Pre-Norm SwiGLU FFN.
        let fn_in = self.ffn_ln.forward(&h);
        let gu = linear_3d(&self.ffn_gate_up, &fn_in);
        let gate = gu.narrow(2, 0, fd);
        let up = gu.narrow(2, fd, fd);
        let h = (&h + linear_3d(&self.ffn_down, &(gate.silu() * up))) * tok_valid_f;

        // Post-step sandwich normalization, strictly re-zeroing invalid tokens.
        self.step_ln.forward(&h) * tok_valid_f
    }

    /// Runs `k_steps >= 1` recurrent steps using truncated BPTT over the final `grad_steps` steps.
    /// When `grad_steps > 0`, `x_0_norm` is re-encoded with gradients enabled during the live
    /// window so the 1-layer input encoders always receive gradients even when `k_steps > grad_steps`.
    pub fn forward_steps(&self, obs: &Tensor, k_steps: usize, grad_steps: usize) -> Tensor {
        assert!(k_steps >= 1, "k_steps must be >= 1");
        let b = obs.size()[0];
        let d = self.arch.d_model;
        let dev = obs.device();

        if grad_steps == 0 {
            return tch::no_grad(|| {
                let (x_0_norm, tok_valid, tok_valid_f) = self.encode_static(obs);
                let mut s = Tensor::zeros([b, 7, d], (x_0_norm.kind(), dev));
                for _ in 0..k_steps {
                    s = self.think_step(&s, &x_0_norm, &tok_valid, &tok_valid_f);
                }
                s
            });
        }

        let live_steps = k_steps.min(grad_steps);
        let warmup_steps = k_steps - live_steps;
        let mut s = if warmup_steps > 0 {
            tch::no_grad(|| {
                let (x_0_ng, tok_valid_ng, tok_valid_f_ng) = self.encode_static(obs);
                let mut s_ng = Tensor::zeros([b, 7, d], (x_0_ng.kind(), dev));
                for _ in 0..warmup_steps {
                    s_ng = self.think_step(&s_ng, &x_0_ng, &tok_valid_ng, &tok_valid_f_ng);
                }
                s_ng
            })
            .detach()
        } else {
            // Delay creation until `x_0_norm` gives the exact active dtype (e.g. BF16 under autocast).
            Tensor::new()
        };

        let (x_0_norm, tok_valid, tok_valid_f) = self.encode_static(obs);
        if warmup_steps == 0 {
            s = Tensor::zeros([b, 7, d], (x_0_norm.kind(), dev));
        } else if s.kind() != x_0_norm.kind() {
            s = s.to_kind(x_0_norm.kind());
        }
        for _ in 0..live_steps {
            s = self.think_step(&s, &x_0_norm, &tok_valid, &tok_valid_f);
        }
        s
    }
}

fn push_linear_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, in_dim: i64, out_dim: i64) {
    specs.push((format!("{prefix}.weight"), vec![out_dim, in_dim]));
    specs.push((format!("{prefix}.bias"), vec![out_dim]));
}

fn push_ln_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, dim: i64) {
    specs.push((format!("{prefix}.weight"), vec![dim]));
    specs.push((format!("{prefix}.bias"), vec![dim]));
}

fn push_trunk_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, arch: ThinkArch) {
    let d = arch.d_model;
    let hd = arch.head_dim();
    let fd = arch.ffn_dim;
    push_linear_specs(specs, &format!("{prefix}.global_enc"), GLOBAL_DIM as i64, d);
    push_linear_specs(specs, &format!("{prefix}.slot_enc"), SLOT_DIM as i64, d);
    push_linear_specs(specs, &format!("{prefix}.offer_enc"), OFFER_DIM as i64, d);
    push_ln_specs(specs, &format!("{prefix}.x_ln"), d);
    push_linear_specs(specs, &format!("{prefix}.inj_proj"), 2 * d, d);
    push_ln_specs(specs, &format!("{prefix}.attn_ln"), d);
    push_linear_specs(specs, &format!("{prefix}.attn_qkv"), d, 3 * d);
    push_ln_specs(specs, &format!("{prefix}.attn_q_ln"), hd);
    push_ln_specs(specs, &format!("{prefix}.attn_k_ln"), hd);
    push_linear_specs(specs, &format!("{prefix}.attn_out"), d, d);
    push_ln_specs(specs, &format!("{prefix}.ffn_ln"), d);
    push_linear_specs(specs, &format!("{prefix}.ffn_gate_up"), d, 2 * fd);
    push_linear_specs(specs, &format!("{prefix}.ffn_down"), fd, d);
    push_ln_specs(specs, &format!("{prefix}.step_ln"), d);
}

fn expected_think_tensors(arch: ThinkArch) -> Vec<(String, Vec<i64>)> {
    let d = arch.d_model;
    let mut specs = Vec::with_capacity(74);
    push_trunk_specs(&mut specs, "actor.trunk", arch);
    push_linear_specs(&mut specs, "actor.board", d, 2);
    push_linear_specs(&mut specs, "actor.trick_family", d, 12);
    push_linear_specs(&mut specs, "actor.slot_head", d, 6);
    push_linear_specs(&mut specs, "actor.discard", d, 15);
    push_linear_specs(&mut specs, "actor.fam_rule", d, 2);
    push_linear_specs(&mut specs, "actor.shop_decision", d, 2);
    push_linear_specs(&mut specs, "actor.offer_head", d, 1);

    push_trunk_specs(&mut specs, "critic.trunk", arch);
    push_linear_specs(&mut specs, "critic.value", d, NUM_VALUE_BINS);
    push_linear_specs(&mut specs, "critic.survival", d, 3);
    specs
}

fn decode_think_arch(loaded: &HashMap<String, Tensor>, path: &Path) -> Result<ThinkArch> {
    let arch_t = loaded.get(THINK_ARCH_TENSOR_NAME).with_context(|| {
        format!(
            "Missing required '{THINK_ARCH_TENSOR_NAME}' metadata tensor in checkpoint {}",
            path.display()
        )
    })?;
    if arch_t.kind() != Kind::Int64 {
        bail!(
            "Invalid '{THINK_ARCH_TENSOR_NAME}' kind {:?} in checkpoint {} (expected {:?})",
            arch_t.kind(),
            path.display(),
            Kind::Int64
        );
    }
    if arch_t.size() != [3] {
        bail!(
            "Invalid '{THINK_ARCH_TENSOR_NAME}' shape {:?} in checkpoint {} (expected [3])",
            arch_t.size(),
            path.display()
        );
    }
    let vals = Vec::<i64>::try_from(arch_t).with_context(|| {
        format!(
            "Failed reading '{THINK_ARCH_TENSOR_NAME}' values from {}",
            path.display()
        )
    })?;
    let arch = ThinkArch {
        d_model: vals[0],
        attn_heads: vals[1],
        ffn_dim: vals[2],
    };
    arch.validate().with_context(|| {
        format!(
            "Invalid '{THINK_ARCH_TENSOR_NAME}' metadata in {}",
            path.display()
        )
    })?;
    Ok(arch)
}

fn validate_think_checkpoint(
    loaded: &HashMap<String, Tensor>,
    path: &Path,
    expected_arch: Option<ThinkArch>,
) -> Result<ThinkArch> {
    let ckpt_arch = decode_think_arch(loaded, path)?;
    if let Some(expected) = expected_arch
        && ckpt_arch != expected
    {
        bail!(
            "Checkpoint {} ThinkArch mismatch: checkpoint has {:?}, expected {:?}",
            path.display(),
            ckpt_arch,
            expected
        );
    }
    for (name, expected_shape) in expected_think_tensors(ckpt_arch) {
        let src = loaded
            .get(&name)
            .with_context(|| format!("Missing tensor '{name}' in checkpoint {}", path.display()))?;
        if src.kind() != Kind::Float {
            bail!(
                "Kind mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                path.display(),
                src.kind(),
                Kind::Float
            );
        }
        if src.size() != expected_shape {
            bail!(
                "Shape mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                path.display(),
                src.size(),
                expected_shape
            );
        }
    }
    Ok(ckpt_arch)
}

/// Split Actor/Critic network built from thin 1-layer linear encoders, ONE shared looped
/// 7-token ThinkBlock per stream, and thin 1-layer linear readout heads directly on `s_K`.
#[derive(Debug)]
pub struct LatentThinkNet {
    arch: ThinkArch,
    pub actor_vs: nn::VarStore,
    pub critic_vs: nn::VarStore,
    actor_trunk: Looped7TokenTrunk,
    actor_board: nn::Linear,
    actor_trick_family: nn::Linear,
    actor_slot_head: nn::Linear,
    actor_discard: nn::Linear,
    actor_fam_rule: nn::Linear,
    actor_shop_decision: nn::Linear,
    actor_offer_head: nn::Linear,
    critic_trunk: Looped7TokenTrunk,
    critic_value: nn::Linear,
    critic_survival: nn::Linear,
    bin_centers: Tensor,
}

impl LatentThinkNet {
    pub fn new(device: Device, arch: ThinkArch) -> Result<Self> {
        arch.validate()?;
        let d = arch.d_model;
        let actor_vs = nn::VarStore::new(device);
        let critic_vs = nn::VarStore::new(device);
        let ar = actor_vs.root() / "actor";
        let cr = critic_vs.root() / "critic";
        Ok(Self {
            arch,
            actor_trunk: Looped7TokenTrunk::new(&(&ar / "trunk"), arch),
            actor_board: ortho_linear(&(&ar / "board"), d, 2, 0.01),
            actor_trick_family: ortho_linear(&(&ar / "trick_family"), d, 12, 0.01),
            actor_slot_head: ortho_linear(&(&ar / "slot_head"), d, 6, 0.01),
            actor_discard: ortho_linear(&(&ar / "discard"), d, 15, 0.01),
            actor_fam_rule: ortho_linear(&(&ar / "fam_rule"), d, 2, 0.01),
            actor_shop_decision: ortho_linear(&(&ar / "shop_decision"), d, 2, 0.01),
            actor_offer_head: ortho_linear(&(&ar / "offer_head"), d, 1, 0.01),
            critic_trunk: Looped7TokenTrunk::new(&(&cr / "trunk"), arch),
            critic_value: ortho_linear(&(&cr / "value"), d, NUM_VALUE_BINS, 0.01),
            critic_survival: ortho_linear(&(&cr / "survival"), d, 3, 0.01),
            bin_centers: make_value_bin_centers(device),
            actor_vs,
            critic_vs,
        })
    }

    #[inline]
    pub const fn arch(&self) -> ThinkArch {
        self.arch
    }

    pub fn device(&self) -> Device {
        self.actor_vs.device()
    }

    pub fn param_counts(&self) -> (i64, i64) {
        let count = |vs: &nn::VarStore| -> i64 {
            let vars = vs.variables_.lock().unwrap();
            vars.trainable_variables
                .iter()
                .map(|v| v.tensor.numel() as i64)
                .sum()
        };
        (count(&self.actor_vs), count(&self.critic_vs))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut owned: Vec<(String, Tensor)> = Vec::new();
        for (name, t) in self.actor_vs.variables() {
            owned.push((name, t.to_device(Device::Cpu)));
        }
        for (name, t) in self.critic_vs.variables() {
            owned.push((name, t.to_device(Device::Cpu)));
        }
        let arch_vals = [self.arch.d_model, self.arch.attn_heads, self.arch.ffn_dim];
        owned.push((
            THINK_ARCH_TENSOR_NAME.to_string(),
            Tensor::from_slice(&arch_vals),
        ));
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, path)
            .with_context(|| format!("Failed saving think checkpoint to {}", path.display()))
    }

    pub fn load_from_path(
        path: &Path,
        device: Device,
        expected_arch: Option<ThinkArch>,
    ) -> Result<Self> {
        let loaded: HashMap<String, Tensor> = Tensor::load_multi_with_device(path, Device::Cpu)
            .with_context(|| format!("Failed loading think checkpoint from {}", path.display()))?
            .into_iter()
            .collect();
        let arch = validate_think_checkpoint(&loaded, path, expected_arch)?;
        let mut net = Self::new(device, arch)?;
        for vs in [&mut net.actor_vs, &mut net.critic_vs] {
            let dev = vs.device();
            let mut vars = vs.variables_.lock().unwrap();
            for (name, var) in vars.named_variables.iter_mut() {
                let src = loaded.get(name).with_context(|| {
                    format!("Missing tensor '{name}' in checkpoint {}", path.display())
                })?;
                tch::no_grad(|| var.f_copy_(&src.to_device(dev))).with_context(|| {
                    format!("Failed copying tensor '{name}' from {}", path.display())
                })?;
            }
        }
        Ok(net)
    }

    fn actor_heads_from_state(&self, s: &Tensor, mask_bool: &Tensor) -> Tensor {
        let b = s.size()[0];
        let g_tok = s.select(1, 0);
        let slot_toks = s.narrow(1, 1, 3);
        let offer_toks = s.narrow(1, 4, 3);

        // 1. BoardReroll (0..2)
        let lp_board = masked_log_softmax(
            &self.actor_board.forward(&g_tok),
            &mask_bool.narrow(1, 0, 2),
        );

        // 2. TrickPhase (2..24) + 3. SelectGlass (24..27), reading slot tokens directly.
        let slot_all = linear_3d(&self.actor_slot_head, &slot_toks).transpose(1, 2);
        let trick_slot_logits = slot_all.narrow(1, 0, 5);
        let mask_trick_global = mask_bool.narrow(1, 2, 7);
        let mask_trick_slots = mask_bool.narrow(1, 9, 15).view([b, 5, 3]);
        let mask_slot_fam = mask_trick_slots.any_dim(2, false);
        let fam_mask = Tensor::cat(&[&mask_trick_global, &mask_slot_fam], 1);
        let fam_lp = masked_log_softmax(&self.actor_trick_family.forward(&g_tok), &fam_mask);
        let within_slot_lp = masked_log_softmax(&trick_slot_logits, &mask_trick_slots);
        let slot_joint_lp =
            (fam_lp.narrow(1, 7, 5).unsqueeze(-1) + within_slot_lp).reshape([b, 15]);
        let lp_sg = masked_log_softmax(&slot_all.select(1, 5), &mask_bool.narrow(1, 24, 3));

        // 4. DiscardExcess (27..42)
        let lp_disc = masked_log_softmax(
            &self.actor_discard.forward(&g_tok),
            &mask_bool.narrow(1, 27, 15),
        );

        // 5. FamRuleSuggest (42..44)
        let lp_fam = masked_log_softmax(
            &self.actor_fam_rule.forward(&g_tok),
            &mask_bool.narrow(1, 42, 2),
        );

        // 6. SoulShop (44..48), reading offer tokens directly.
        let offer_logits = linear_3d(&self.actor_offer_head, &offer_toks).squeeze_dim(-1);
        let mask_offers = mask_bool.narrow(1, 44, 3);
        let any_buy = mask_offers.any_dim(1, true);
        let leave_ok = mask_bool.narrow(1, 47, 1);
        let shop_dec_mask = Tensor::cat(&[&any_buy, &leave_ok], 1);
        let shop_dec_lp =
            masked_log_softmax(&self.actor_shop_decision.forward(&g_tok), &shop_dec_mask);
        let within_offer_lp = masked_log_softmax(&offer_logits, &mask_offers);
        let buy_joint_lp = shop_dec_lp.narrow(1, 0, 1) + within_offer_lp;

        Tensor::cat(
            &[
                &lp_board,
                &fam_lp.narrow(1, 0, 7),
                &slot_joint_lp,
                &lp_sg,
                &lp_disc,
                &lp_fam,
                &buy_joint_lp,
                &shop_dec_lp.narrow(1, 1, 1),
            ],
            1,
        )
        .where_scalarother(mask_bool, NEG_MASK_VAL)
    }

    fn critic_logits_from_state(&self, s: &Tensor) -> (Tensor, Tensor, Tensor, Tensor) {
        let g_tok = s.select(1, 0);
        let value_logits = self.critic_value.forward(&g_tok);
        let surv_logits = self.critic_survival.forward(&g_tok);
        let round_logits = surv_logits.select(1, 0);
        let clear_logits = surv_logits.select(1, 1);
        let nd_logits = surv_logits.select(1, 2);
        (value_logits, round_logits, clear_logits, nd_logits)
    }

    pub fn forward_actor_steps(
        &self,
        obs: &Tensor,
        mask_bool: &Tensor,
        k_steps: usize,
        grad_steps: usize,
    ) -> Tensor {
        let s = self.actor_trunk.forward_steps(obs, k_steps, grad_steps);
        self.actor_heads_from_state(&s, mask_bool)
    }

    pub fn forward_critic_logits_steps(
        &self,
        obs: &Tensor,
        k_steps: usize,
        grad_steps: usize,
    ) -> (Tensor, Tensor, Tensor, Tensor) {
        let s = self.critic_trunk.forward_steps(obs, k_steps, grad_steps);
        self.critic_logits_from_state(&s)
    }

    /// Progressive-narrow inference over 4 contiguous equal-size env buckets with non-decreasing
    /// step budgets `1 <= ks[0] <= ks[1] <= ks[2] <= ks[3]`.
    #[allow(clippy::type_complexity)]
    pub fn infer_bucketed_full(
        &self,
        obs: &Tensor,
        mask_bool: &Tensor,
        bucket_envs: usize,
        ks: [usize; NUM_BUCKETS],
    ) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        assert!(bucket_envs >= 1, "bucket_envs must be >= 1");
        let n = (bucket_envs * NUM_BUCKETS) as i64;
        assert_eq!(obs.size()[0], n);
        assert_eq!(mask_bool.size()[0], n);
        assert!(ks[0] >= 1, "ks[0] must be >= 1");
        for i in 1..NUM_BUCKETS {
            assert!(ks[i] >= ks[i - 1], "ks must be non-decreasing: {ks:?}");
        }

        let dev = self.device();
        let d = self.arch.d_model;
        let be = bucket_envs as i64;
        tch::no_grad(|| {
            let (mut x_a, mut tv_a, mut tvf_a) = self.actor_trunk.encode_static(obs);
            let (mut x_c, mut tv_c, mut tvf_c) = self.critic_trunk.encode_static(obs);
            let mut s_a = Tensor::zeros([n, 7, d], (x_a.kind(), dev));
            let mut s_c = Tensor::zeros([n, 7, d], (x_c.kind(), dev));

            let mut done_a: Vec<Tensor> = Vec::with_capacity(NUM_BUCKETS);
            let mut done_c: Vec<Tensor> = Vec::with_capacity(NUM_BUCKETS);
            let mut cur_k = 0usize;
            for (b_idx, &target_k) in ks.iter().enumerate() {
                let delta = target_k - cur_k;
                for _ in 0..delta {
                    s_a = self.actor_trunk.think_step(&s_a, &x_a, &tv_a, &tvf_a);
                    s_c = self.critic_trunk.think_step(&s_c, &x_c, &tv_c, &tvf_c);
                }
                cur_k = target_k;
                done_a.push(s_a.narrow(0, 0, be));
                done_c.push(s_c.narrow(0, 0, be));
                if b_idx + 1 < NUM_BUCKETS {
                    let rem = ((NUM_BUCKETS - b_idx - 1) as i64) * be;
                    s_a = s_a.narrow(0, be, rem);
                    x_a = x_a.narrow(0, be, rem);
                    tv_a = tv_a.narrow(0, be, rem);
                    tvf_a = tvf_a.narrow(0, be, rem);

                    s_c = s_c.narrow(0, be, rem);
                    x_c = x_c.narrow(0, be, rem);
                    tv_c = tv_c.narrow(0, be, rem);
                    tvf_c = tvf_c.narrow(0, be, rem);
                }
            }

            let all_sa = Tensor::cat(&done_a, 0);
            let all_sc = Tensor::cat(&done_c, 0);
            let lp = self.actor_heads_from_state(&all_sa, mask_bool);
            let (v_logits, rnd_l, clr_l, nd_l) = self.critic_logits_from_state(&all_sc);
            let v_rounds = v_logits.softmax(-1, Kind::Float).matmul(&self.bin_centers);
            let p_round = rnd_l.sigmoid();
            let p_clear = clr_l.sigmoid();
            let p_nd = &p_clear * nd_l.sigmoid();
            (lp, v_rounds, p_round, p_clear, p_nd)
        })
    }

    pub fn infer_bucketed_critic(
        &self,
        obs: &Tensor,
        bucket_envs: usize,
        ks: [usize; NUM_BUCKETS],
    ) -> (Tensor, Tensor, Tensor, Tensor) {
        assert!(bucket_envs >= 1, "bucket_envs must be >= 1");
        let n = (bucket_envs * NUM_BUCKETS) as i64;
        assert_eq!(obs.size()[0], n);
        assert!(ks[0] >= 1, "ks[0] must be >= 1");
        for i in 1..NUM_BUCKETS {
            assert!(ks[i] >= ks[i - 1], "ks must be non-decreasing: {ks:?}");
        }

        let dev = self.device();
        let d = self.arch.d_model;
        let be = bucket_envs as i64;
        tch::no_grad(|| {
            let (mut x_c, mut tv_c, mut tvf_c) = self.critic_trunk.encode_static(obs);
            let mut s_c = Tensor::zeros([n, 7, d], (x_c.kind(), dev));
            let mut done_c: Vec<Tensor> = Vec::with_capacity(NUM_BUCKETS);
            let mut cur_k = 0usize;
            for (b_idx, &target_k) in ks.iter().enumerate() {
                let delta = target_k - cur_k;
                for _ in 0..delta {
                    s_c = self.critic_trunk.think_step(&s_c, &x_c, &tv_c, &tvf_c);
                }
                cur_k = target_k;
                done_c.push(s_c.narrow(0, 0, be));
                if b_idx + 1 < NUM_BUCKETS {
                    let rem = ((NUM_BUCKETS - b_idx - 1) as i64) * be;
                    s_c = s_c.narrow(0, be, rem);
                    x_c = x_c.narrow(0, be, rem);
                    tv_c = tv_c.narrow(0, be, rem);
                    tvf_c = tvf_c.narrow(0, be, rem);
                }
            }
            let all_sc = Tensor::cat(&done_c, 0);
            let (v_logits, rnd_l, clr_l, nd_l) = self.critic_logits_from_state(&all_sc);
            let v_rounds = v_logits.softmax(-1, Kind::Float).matmul(&self.bin_centers);
            let p_round = rnd_l.sigmoid();
            let p_clear = clr_l.sigmoid();
            let p_nd = &p_clear * nd_l.sigmoid();
            (v_rounds, p_round, p_clear, p_nd)
        })
    }

    pub fn infer_critic_single_k(
        &self,
        obs_flat: &[f32],
        k_steps: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        let n = out_v.len();
        if n == 0 {
            return;
        }
        let dev = self.device();
        tch::no_grad(|| {
            let obs_t = Tensor::from_slice(obs_flat)
                .view([n as i64, OBS_DIM as i64])
                .to_device(dev);
            let (vl, rl, cl, nl) = self.forward_critic_logits_steps(&obs_t, k_steps, 0);
            let v = vl.softmax(-1, Kind::Float).matmul(&self.bin_centers);
            let pr = rl.sigmoid();
            let pc = cl.sigmoid();
            let pnd = &pc * nl.sigmoid();
            copy_1d_f32(&v, out_v);
            copy_1d_f32(&pr, out_pr);
            copy_1d_f32(&pc, out_pc);
            copy_1d_f32(&pnd, out_pnd);
        });
    }

    pub fn infer_actor_fixed_k_batch(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        k_steps: usize,
        out_lp: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        let dev = self.device();
        tch::no_grad(|| {
            let obs_t = Tensor::from_slice(obs_flat)
                .view([batch as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(mask_flat)
                .view([batch as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let lp = self.forward_actor_steps(&obs_t, &mask_t, k_steps, 0);
            let lp_cpu = lp.to_device(Device::Cpu).flatten(0, -1).contiguous();
            lp_cpu.copy_data(out_lp, batch * NUM_ACTIONS);
        });
    }

    /// Runs adaptive halting actor inference up to `max_k`, stopping each row once
    /// `KL(pi_k || pi_{k-1}) < kl_threshold` (with `k >= 2`).
    #[allow(clippy::too_many_arguments)]
    pub fn infer_actor_adaptive_batch(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        kl_threshold: f64,
        max_k: usize,
        out_lp: &mut [f32],
        out_used_k: &mut [usize],
    ) {
        assert!(max_k >= 1, "max_k must be >= 1");
        if batch == 0 {
            return;
        }
        let dev = self.device();
        let d = self.arch.d_model;
        tch::no_grad(|| {
            let obs_t = Tensor::from_slice(obs_flat)
                .view([batch as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(mask_flat)
                .view([batch as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let (mut x_0, mut tv, mut tvf) = self.actor_trunk.encode_static(&obs_t);
            let mut s = Tensor::zeros([batch as i64, 7, d], (x_0.kind(), dev));
            let mut active_idx: Vec<usize> = (0..batch).collect();
            let mut active_mask = mask_t;
            let mut prev_lp: Option<Tensor> = None;

            for k in 1..=max_k {
                s = self.actor_trunk.think_step(&s, &x_0, &tv, &tvf);
                let lp = self.actor_heads_from_state(&s, &active_mask);
                if k == max_k || (k == 1 && max_k == 1) {
                    let n_act = active_idx.len();
                    let mut lp_host = vec![0.0f32; n_act * NUM_ACTIONS];
                    lp.to_device(Device::Cpu)
                        .flatten(0, -1)
                        .contiguous()
                        .copy_data(&mut lp_host, n_act * NUM_ACTIONS);
                    for (local_i, &orig_i) in active_idx.iter().enumerate() {
                        out_lp[orig_i * NUM_ACTIONS..(orig_i + 1) * NUM_ACTIONS].copy_from_slice(
                            &lp_host[local_i * NUM_ACTIONS..(local_i + 1) * NUM_ACTIONS],
                        );
                        out_used_k[orig_i] = k;
                    }
                    break;
                }

                if let Some(ref plp) = prev_lp {
                    let probs = lp.exp();
                    let kl_per_row = (&probs * (&lp - plp))
                        .where_scalarother(&active_mask, 0.0)
                        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                        .clamp_min(0.0);
                    let mut kl_host = vec![0.0f32; active_idx.len()];
                    kl_per_row
                        .to_device(Device::Cpu)
                        .contiguous()
                        .copy_data(&mut kl_host, active_idx.len());

                    let mut halt_locals = Vec::new();
                    let mut keep_locals = Vec::new();
                    let mut keep_origs = Vec::with_capacity(active_idx.len());
                    for (local_i, (&orig_i, &kl_val)) in
                        active_idx.iter().zip(kl_host.iter()).enumerate()
                    {
                        if (kl_val as f64) < kl_threshold {
                            halt_locals.push(local_i);
                            out_used_k[orig_i] = k;
                        } else {
                            keep_locals.push(local_i as i64);
                            keep_origs.push(orig_i);
                        }
                    }

                    if !halt_locals.is_empty() {
                        let mut lp_host = vec![0.0f32; active_idx.len() * NUM_ACTIONS];
                        lp.to_device(Device::Cpu)
                            .flatten(0, -1)
                            .contiguous()
                            .copy_data(&mut lp_host, active_idx.len() * NUM_ACTIONS);
                        for &local_i in &halt_locals {
                            let orig_i = active_idx[local_i];
                            out_lp[orig_i * NUM_ACTIONS..(orig_i + 1) * NUM_ACTIONS]
                                .copy_from_slice(
                                    &lp_host[local_i * NUM_ACTIONS..(local_i + 1) * NUM_ACTIONS],
                                );
                        }
                        if keep_locals.is_empty() {
                            break;
                        }
                        let keep_t = Tensor::from_slice(&keep_locals).to_device(dev);
                        s = s.index_select(0, &keep_t);
                        x_0 = x_0.index_select(0, &keep_t);
                        tv = tv.index_select(0, &keep_t);
                        tvf = tvf.index_select(0, &keep_t);
                        active_mask = active_mask.index_select(0, &keep_t);
                        prev_lp = Some(lp.index_select(0, &keep_t));
                        active_idx = keep_origs;
                        continue;
                    }
                }
                prev_lp = Some(lp);
            }
        });
    }
}

#[inline]
fn copy_1d_f32(t: &Tensor, dst: &mut [f32]) {
    let cpu = t.to_device(Device::Cpu).flatten(0, -1).contiguous();
    cpu.copy_data(dst, dst.len());
}

/// Samples 4 non-decreasing thinking budgets in `1..=max_k`.
/// When `max_k >= 4`, stratifies `1..=max_k` into 4 contiguous non-empty ranges so every update
/// spans short, medium, and deep loops uniformly.
pub fn sample_bucket_ks(max_k: usize, rng: &mut Rng) -> [usize; NUM_BUCKETS] {
    assert!(max_k >= 1, "max_k must be >= 1");
    let mut ks = [1usize; NUM_BUCKETS];
    if max_k >= NUM_BUCKETS {
        for (b, slot) in ks.iter_mut().enumerate() {
            let lo = (b * max_k) / NUM_BUCKETS + 1;
            let hi = ((b + 1) * max_k) / NUM_BUCKETS;
            *slot = lo + rng.gen_range(hi - lo + 1);
        }
    } else {
        for slot in &mut ks {
            *slot = 1 + rng.gen_range(max_k);
        }
        ks.sort_unstable();
    }
    ks
}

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

fn will_cheer(st: &ChallengeState, act: usize) -> bool {
    match (st.phase, Action::from_index(act)) {
        (Phase::TrickPhase, Some(Action::UseBreakthrough(_))) => true,
        (Phase::SelectGlass, Some(Action::SelectGlass(_))) => st.double_fist_remaining != 2,
        _ => false,
    }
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

fn push_rnd_segment(
    mc_obs_ring: &mut Vec<f32>,
    mc_y_ring: &mut Vec<f32>,
    mc_round_ring: &mut Vec<u8>,
    mc_cursor: &mut usize,
    mc_cap: usize,
    seg: &RndMcSegment,
) {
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
    for k in 0..seg.vr.len() {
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
        pending_twin: &mut Option<ChallengeState>,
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

        if let Some(twin) = pending_twin.take() {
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
                ResetPlan::TwinPair { base, twin, .. } => {
                    self.st = base;
                    self.is_fresh_ep = false;
                    self.prefix_target_round = None;
                    *pending_twin = Some(twin);
                }
            }
        }
        self.crisis_entry_snap = self.st.clone();
        self.in_win_shop = false;
        self.snap_pushed = false;
    }
}

#[derive(Default)]
struct StepEvents {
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

#[allow(clippy::too_many_arguments)]
fn step_rollout_env(
    env: &mut RolloutEnv,
    obs_row: &[f32],
    act: usize,
    data: &GameData,
    rng: &mut Rng,
    next_seed: &mut u64,
    pending_twin: &mut Option<ChallengeState>,
    snapshot_bank: &SnapshotBank,
    snapshot_mode: SnapshotMode,
    cliff_target: Option<usize>,
    ev: &mut StepEvents,
) -> (StepResult, bool, bool) {
    let pre_step_round = env.st.round;
    let prev_turn = env.st.effective_turn_in_round();
    if env.ep_rnd_step < ROUND_HEAD_STRIDE1_STEPS
        || env.ep_rnd_step.is_multiple_of(ROUND_TAIL_STRIDE)
    {
        env.ep_rnd_obs.extend_from_slice(obs_row);
        env.ep_rnd_turns.push(prev_turn);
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
    if prefix_truncated {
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
            snapshot_bank,
            snapshot_mode,
            cliff_target,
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

/// Configuration for pure-RL looped latent-thinking PPO training.
pub struct ThinkTrainConfig {
    pub total_steps: usize,
    pub num_envs: usize,
    pub rollout_steps: usize,
    pub minibatch_size: usize,
    pub max_train_k: usize,
    pub bptt_steps: usize,
    pub eval_ks: Vec<usize>,
    pub device: Device,
    pub lr: f64,
    pub gae_lambda: f32,
    pub epochs: usize,
    pub clip_eps: f64,
    pub value_coef: f64,
    pub clear_coef: f64,
    pub ent_start: f64,
    pub ent_end: f64,
    pub eval_every_updates: usize,
    pub eval_episodes: usize,
    pub seed: u64,
    pub arch: Option<ThinkArch>,
    pub out_dir: PathBuf,
    pub snapshot_mode: SnapshotMode,
    pub snapshot_bank_path: Option<PathBuf>,
    pub resume_path: Option<PathBuf>,
}

fn validate_think_train_cfg(cfg: &ThinkTrainConfig) -> Result<(usize, usize, usize)> {
    if cfg.total_steps == 0 {
        bail!("total_steps must be >= 1");
    }
    if cfg.num_envs < NUM_BUCKETS || !cfg.num_envs.is_multiple_of(NUM_BUCKETS) {
        bail!(
            "num_envs must be >= {NUM_BUCKETS} and divisible by {NUM_BUCKETS} (got {})",
            cfg.num_envs
        );
    }
    if cfg.rollout_steps == 0 {
        bail!("rollout_steps must be >= 1");
    }
    if cfg.minibatch_size < NUM_BUCKETS || !cfg.minibatch_size.is_multiple_of(NUM_BUCKETS) {
        bail!(
            "minibatch_size must be >= {NUM_BUCKETS} and divisible by {NUM_BUCKETS} (got {})",
            cfg.minibatch_size
        );
    }
    if cfg.max_train_k == 0 {
        bail!("max_train_k must be >= 1");
    }
    if cfg.bptt_steps == 0 {
        bail!("bptt_steps must be >= 1");
    }
    if cfg.eval_ks.is_empty() || cfg.eval_ks.contains(&0) {
        bail!("eval_ks must be non-empty and all >= 1");
    }
    if cfg.eval_every_updates == 0 {
        bail!("eval_every_updates must be >= 1");
    }
    if cfg.eval_episodes == 0 {
        bail!("eval_episodes must be >= 1");
    }
    if cfg.epochs == 0 {
        bail!("epochs must be >= 1");
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 {
        bail!("lr must be finite and > 0 (got {})", cfg.lr);
    }
    if !cfg.clip_eps.is_finite() || cfg.clip_eps <= 0.0 {
        bail!("clip_eps must be finite and > 0 (got {})", cfg.clip_eps);
    }
    if !cfg.ent_start.is_finite() || cfg.ent_start < 0.0 {
        bail!("ent_start must be finite and >= 0 (got {})", cfg.ent_start);
    }
    if !cfg.ent_end.is_finite() || cfg.ent_end < 0.0 {
        bail!("ent_end must be finite and >= 0 (got {})", cfg.ent_end);
    }
    if let Some(arch) = cfg.arch {
        arch.validate()?;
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
    let mc_rnd_cap = batch_n
        .checked_mul(2)
        .ok_or_else(|| anyhow::anyhow!("mc_rnd_cap overflow"))?;
    let mc_rnd_obs_elems = mc_rnd_cap
        .checked_mul(OBS_DIM)
        .ok_or_else(|| anyhow::anyhow!("mc_rnd_obs_elems overflow"))?;
    if std::alloc::Layout::array::<f32>(mc_rnd_obs_elems).is_err() {
        bail!("mc_rnd_obs_elems allocation layout overflow");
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
    Ok((batch_n, mc_rnd_cap, mc_ep_cap))
}

fn select_anchor_k(eval_ks: &[usize], max_train_k: usize) -> usize {
    let target = 8.min(max_train_k);
    *eval_ks
        .iter()
        .min_by_key(|&&k| (k.abs_diff(target), k))
        .expect("eval_ks validated non-empty")
}

/// Runs pure-RL PPO training for the 7-token looped latent-thinking network.
pub fn run_think_training(data: &GameData, cfg: &ThinkTrainConfig) -> Result<()> {
    let (batch_n, mc_rnd_cap, mc_ep_cap) = validate_think_train_cfg(cfg)?;
    let bucket_envs = cfg.num_envs / NUM_BUCKETS;
    let bucket_n = batch_n / NUM_BUCKETS;
    let raw_mb = cfg.minibatch_size.min(batch_n);
    let mb = (raw_mb / NUM_BUCKETS).max(1) * NUM_BUCKETS;
    let mb_per_bucket = mb / NUM_BUCKETS;

    std::fs::create_dir_all(&cfg.out_dir)?;
    tch::manual_seed(cfg.seed as i64);

    let net = match cfg.resume_path.as_deref() {
        Some(p) => {
            let n = LatentThinkNet::load_from_path(p, cfg.device, cfg.arch)?;
            println!(
                "Resumed LatentThinkNet ({:?}) from {}",
                n.arch(),
                p.display()
            );
            n
        }
        None => LatentThinkNet::new(cfg.device, cfg.arch.unwrap_or(ThinkArch::DEFAULT_256))?,
    };
    let (actor_params, critic_params) = net.param_counts();
    println!(
        "LatentThinkNet arch={:?} params=(actor={actor_params}, critic={critic_params}) max_train_k={} bptt_steps={} eval_ks={:?}",
        net.arch(),
        cfg.max_train_k,
        cfg.bptt_steps,
        cfg.eval_ks
    );

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, ACTOR_WEIGHT_DECAY);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, CRITIC_WEIGHT_DECAY);

    let mut envs: Vec<RolloutEnv> = (0..cfg.num_envs)
        .map(|i| RolloutEnv::new(data, cfg.seed.wrapping_add(i as u64 + 1)))
        .collect();
    let mut env_rngs: Vec<Rng> = (0..cfg.num_envs)
        .map(|i| Rng::new(cfg.seed ^ 0x51b7_2233_9876_cafe ^ ((i as u64 + 1) * 0x9e37_79b9)))
        .collect();
    let mut env_next_seeds: Vec<u64> = (0..cfg.num_envs)
        .map(|i| {
            cfg.seed
                .wrapping_add(cfg.num_envs as u64 + 1000)
                .wrapping_add((i as u64) * 1_000_000)
        })
        .collect();
    let mut pending_twins: Vec<Option<ChallengeState>> = vec![None; cfg.num_envs];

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
    let mut schedule_rng = Rng::new(cfg.seed ^ 0x7711_55aa_1234_9876);

    let total_updates = cfg.total_steps.div_ceil(batch_n).max(1);
    let warmup_updates = if total_updates < 10 {
        0
    } else {
        ((total_updates as f64) * 0.05).round().clamp(1.0, 20.0) as usize
    };
    let lr_min = cfg.lr * 0.05;
    let bin_edges_t = make_value_bin_edges(cfg.device);
    let mc_batch_n = (batch_n / 2).max(1);
    let anchor_k = select_anchor_k(&cfg.eval_ks, cfg.max_train_k);

    let mut mc_ep_obs_ring: Vec<f32> = Vec::new();
    let mut mc_ep_vr_ring: Vec<f32> = Vec::new();
    let mut mc_ep_clr_ring: Vec<f32> = Vec::new();
    let mut mc_ep_nd_ring: Vec<f32> = Vec::new();
    let mut mc_ep_round_ring: Vec<u8> = Vec::new();
    let mut mc_ep_cursor = 0usize;
    let mut mc_rnd_obs_ring: Vec<f32> = Vec::new();
    let mut mc_rnd_y_ring: Vec<f32> = Vec::new();
    let mut mc_rnd_round_ring: Vec<u8> = Vec::new();
    let mut mc_rnd_cursor = 0usize;
    let mut completed_mc_eps = 0usize;

    // Rollout buffers laid out as [env, t] where envs 0..bucket_envs are bucket 0, etc.
    let mut obs_buf = vec![0.0f32; batch_n * OBS_DIM];
    let mut mask_buf = vec![false; batch_n * NUM_ACTIONS];
    let mut act_buf = vec![0i64; batch_n];
    let mut old_lp_buf = vec![0.0f32; batch_n];
    let mut phase_buf = vec![0u8; batch_n];
    let mut choice_buf = vec![false; batch_n];
    let mut choice_f_buf = vec![0.0f32; batch_n];
    let mut rew_buf = vec![0.0f32; batch_n];
    let mut val_buf = vec![0.0f32; batch_n];
    let mut pr_buf = vec![0.0f32; batch_n];
    let mut pc_buf = vec![0.0f32; batch_n];
    let mut pnd_buf = vec![0.0f32; batch_n];
    let mut done_buf = vec![false; batch_n];
    let mut cleared_buf = vec![false; batch_n];
    let mut busted_buf = vec![false; batch_n];
    let mut turn_adv_buf = vec![false; batch_n];
    let mut trunc_buf = vec![false; batch_n];
    let mut trunc_next_val = vec![0.0f32; batch_n];
    let mut trunc_next_pr = vec![0.0f32; batch_n];
    let mut trunc_next_pc = vec![0.0f32; batch_n];
    let mut trunc_next_pnd = vec![0.0f32; batch_n];
    let mut round_cleared_buf = vec![false; batch_n];
    let mut adv_buf = vec![0.0f32; batch_n];
    let mut adv_round_buf = vec![0.0f32; batch_n];
    let mut adv_clear_buf = vec![0.0f32; batch_n];
    let mut adv_nd_buf = vec![0.0f32; batch_n];
    let mut ret_buf = vec![0.0f32; batch_n];

    let mut step_obs = vec![0.0f32; cfg.num_envs * OBS_DIM];
    let mut step_mask = vec![false; cfg.num_envs * NUM_ACTIONS];
    let mut step_lp = vec![0.0f32; cfg.num_envs * NUM_ACTIONS];
    let mut step_val = vec![0.0f32; cfg.num_envs];
    let mut step_pr = vec![0.0f32; cfg.num_envs];
    let mut step_pc = vec![0.0f32; cfg.num_envs];
    let mut step_pnd = vec![0.0f32; cfg.num_envs];

    let mut recent_rounds = Vec::new();
    let mut recent_clears = 0usize;
    let mut recent_eps = 0usize;
    let mut best_summary: Option<EvalSummary> = None;

    let best_ot = cfg.out_dir.join("best.ot");
    let best_tmp = cfg.out_dir.join("best.ot.tmp");
    let latest_ot = cfg.out_dir.join("latest.ot");
    let best_metrics_path = cfg.out_dir.join("best_metrics.json");
    let snapshot_bank_path = cfg.out_dir.join("snapshot_bank.jsonl");

    let dev = cfg.device;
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
            let ks = sample_bucket_ks(cfg.max_train_k, &mut schedule_rng);

            snapshot_bank.advance_clock_and_expire(RECENT_CRISIS_TTL);
            let t_roll = Instant::now();

            let cliff_target: Option<usize> = if recent_bust_rounds.len() >= MIN_BUSTS_FOR_CLIFF {
                let mut sorted: Vec<usize> = recent_bust_rounds.iter().copied().collect();
                sorted.sort_unstable();
                let p75 = sorted[((sorted.len() * 3) / 4).min(sorted.len() - 1)];
                let target = (p75 + 2).min(MAX_PREFIX_TARGET_ROUND);
                (p75 < MAX_PREFIX_TARGET_ROUND).then_some(target)
            } else {
                None
            };

            let mut step_ev = StepEvents::default();
            let mut trunc_envs: Vec<usize> = Vec::new();
            for t in 0..cfg.rollout_steps {
                envs.par_iter()
                    .zip(step_obs.par_chunks_mut(OBS_DIM))
                    .zip(step_mask.par_chunks_mut(NUM_ACTIONS))
                    .for_each(|((env, o), m)| {
                        env.st.write_obs(data, o);
                        env.st.legal_action_mask(data, m);
                    });
                for e in 0..cfg.num_envs {
                    let idx = e * cfg.rollout_steps + t;
                    let m = &step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                    phase_buf[idx] = phase_index(envs[e].st.phase);
                    choice_buf[idx] = m.iter().filter(|&&ok| ok).count() > 1;
                }

                let (lp_t, v_t, pr_t, pc_t, pnd_t) = {
                    let obs_t = Tensor::from_slice(&step_obs)
                        .view([cfg.num_envs as i64, OBS_DIM as i64])
                        .to_device(dev);
                    let mask_t = Tensor::from_slice(&step_mask)
                        .view([cfg.num_envs as i64, NUM_ACTIONS as i64])
                        .to_device(dev);
                    net.infer_bucketed_full(&obs_t, &mask_t, bucket_envs, ks)
                };
                copy_1d_f32(&lp_t, &mut step_lp);
                copy_1d_f32(&v_t, &mut step_val);
                copy_1d_f32(&pr_t, &mut step_pr);
                copy_1d_f32(&pc_t, &mut step_pc);
                copy_1d_f32(&pnd_t, &mut step_pnd);

                trunc_envs.clear();
                for e in 0..cfg.num_envs {
                    let idx = e * cfg.rollout_steps + t;
                    let o = &step_obs[e * OBS_DIM..(e + 1) * OBS_DIM];
                    let m = &step_mask[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                    let lp = &step_lp[e * NUM_ACTIONS..(e + 1) * NUM_ACTIONS];
                    let act = sample_categorical(lp, m, &mut env_rngs[e]);

                    obs_buf[idx * OBS_DIM..(idx + 1) * OBS_DIM].copy_from_slice(o);
                    mask_buf[idx * NUM_ACTIONS..(idx + 1) * NUM_ACTIONS].copy_from_slice(m);
                    act_buf[idx] = act as i64;
                    old_lp_buf[idx] = lp[act];
                    val_buf[idx] = step_val[e];
                    pr_buf[idx] = step_pr[e];
                    pc_buf[idx] = step_pc[e];
                    pnd_buf[idx] = step_pnd[e];

                    let (res, turn_adv, prefix_trunc) = step_rollout_env(
                        &mut envs[e],
                        o,
                        act,
                        data,
                        &mut env_rngs[e],
                        &mut env_next_seeds[e],
                        &mut pending_twins[e],
                        &snapshot_bank,
                        cfg.snapshot_mode,
                        cliff_target,
                        &mut step_ev,
                    );
                    rew_buf[idx] = res.reward;
                    done_buf[idx] = res.done;
                    cleared_buf[idx] = res.cleared;
                    busted_buf[idx] = res.player_busted;
                    turn_adv_buf[idx] = turn_adv;
                    trunc_buf[idx] = prefix_trunc;
                    trunc_next_val[idx] = 0.0;
                    trunc_next_pr[idx] = 0.0;
                    trunc_next_pc[idx] = 0.0;
                    trunc_next_pnd[idx] = 0.0;
                    round_cleared_buf[idx] = res.round_cleared;
                    if prefix_trunc {
                        trunc_envs.push(e);
                    }
                }

                if !trunc_envs.is_empty() {
                    let mut bucket_groups: [Vec<usize>; NUM_BUCKETS] =
                        std::array::from_fn(|_| Vec::new());
                    for &e in &trunc_envs {
                        bucket_groups[(e / bucket_envs).min(NUM_BUCKETS - 1)].push(e);
                    }
                    let mut t_obs = Vec::new();
                    let mut tv = Vec::new();
                    let mut tpr = Vec::new();
                    let mut tpc = Vec::new();
                    let mut tpnd = Vec::new();
                    for (b_idx, group) in bucket_groups.iter().enumerate() {
                        if group.is_empty() {
                            continue;
                        }
                        let ng = group.len();
                        t_obs.resize(ng * OBS_DIM, 0.0);
                        tv.resize(ng, 0.0);
                        tpr.resize(ng, 0.0);
                        tpc.resize(ng, 0.0);
                        tpnd.resize(ng, 0.0);
                        for (row, &e) in group.iter().enumerate() {
                            envs[e]
                                .st
                                .write_obs(data, &mut t_obs[row * OBS_DIM..(row + 1) * OBS_DIM]);
                        }
                        net.infer_critic_single_k(
                            &t_obs, ks[b_idx], &mut tv, &mut tpr, &mut tpc, &mut tpnd,
                        );
                        for (row, &e) in group.iter().enumerate() {
                            let idx = e * cfg.rollout_steps + t;
                            trunc_next_val[idx] = tv[row];
                            trunc_next_pr[idx] = tpr[row];
                            trunc_next_pc[idx] = tpc[row];
                            trunc_next_pnd[idx] = tpnd[row];
                            envs[e].reset(
                                data,
                                &mut env_rngs[e],
                                &mut env_next_seeds[e],
                                &mut pending_twins[e],
                                &snapshot_bank,
                                cfg.snapshot_mode,
                                cliff_target,
                            );
                        }
                    }
                }
            }

            // Final critic bootstrap via progressive narrowing across all 4 buckets.
            envs.par_iter()
                .zip(step_obs.par_chunks_mut(OBS_DIM))
                .for_each(|(env, o)| env.st.write_obs(data, o));
            let (lv_t, lpr_t, lpc_t, lpnd_t) = {
                let obs_t = Tensor::from_slice(&step_obs)
                    .view([cfg.num_envs as i64, OBS_DIM as i64])
                    .to_device(dev);
                net.infer_bucketed_critic(&obs_t, bucket_envs, ks)
            };
            copy_1d_f32(&lv_t, &mut step_val);
            copy_1d_f32(&lpr_t, &mut step_pr);
            copy_1d_f32(&lpc_t, &mut step_pc);
            copy_1d_f32(&lpnd_t, &mut step_pnd);

            // Inner/Outer 4-head GAE per environment.
            for e in 0..cfg.num_envs {
                let base = e * cfg.rollout_steps;
                let mut gae_vr = 0.0f32;
                let mut gae_r = 0.0f32;
                let mut gae_c = 0.0f32;
                let mut gae_nd = 0.0f32;
                for t in (0..cfg.rollout_steps).rev() {
                    let idx = base + t;
                    let step_lambda = if round_cleared_buf[idx] {
                        cfg.gae_lambda
                    } else {
                        0.98
                    };
                    let (next_vr, next_pr, next_pc, next_pnd, next_gae_mult) = if done_buf[idx] {
                        (0.0, 0.0, 0.0, 0.0, 0.0)
                    } else if trunc_buf[idx] {
                        (
                            trunc_next_val[idx],
                            trunc_next_pr[idx],
                            trunc_next_pc[idx],
                            trunc_next_pnd[idx],
                            0.0,
                        )
                    } else if t + 1 < cfg.rollout_steps {
                        (
                            val_buf[idx + 1],
                            pr_buf[idx + 1],
                            pc_buf[idx + 1],
                            pnd_buf[idx + 1],
                            1.0,
                        )
                    } else {
                        (step_val[e], step_pr[e], step_pc[e], step_pnd[e], 1.0)
                    };

                    let delta_vr = rew_buf[idx] + next_vr - val_buf[idx];
                    gae_vr = delta_vr + step_lambda * next_gae_mult * gae_vr;
                    adv_buf[idx] = gae_vr;
                    ret_buf[idx] = (gae_vr + val_buf[idx]).clamp(0.0, 99.0);

                    let r_rnd = if round_cleared_buf[idx] { 1.0 } else { 0.0 };
                    let ended_round = done_buf[idx] || round_cleared_buf[idx] || busted_buf[idx];
                    let turn_g = if !ended_round && turn_adv_buf[idx] {
                        ROUND_TURN_GAMMA
                    } else {
                        1.0
                    };
                    let next_rnd = if ended_round { 0.0 } else { next_pr };
                    let cont_rnd = if ended_round || trunc_buf[idx] {
                        0.0
                    } else {
                        1.0
                    };
                    let delta_r = r_rnd + turn_g * next_rnd - pr_buf[idx];
                    gae_r = delta_r + turn_g * 0.97 * cont_rnd * gae_r;
                    adv_round_buf[idx] = gae_r;

                    let r_clear = if cleared_buf[idx] { 1.0 } else { 0.0 };
                    let delta_c = r_clear + next_pc - pc_buf[idx];
                    gae_c = delta_c + step_lambda * next_gae_mult * gae_c;
                    adv_clear_buf[idx] = gae_c;

                    let r_nd = if cleared_buf[idx] && !busted_buf[idx] {
                        1.0
                    } else {
                        0.0
                    };
                    let next_nd = if done_buf[idx] || busted_buf[idx] {
                        0.0
                    } else {
                        next_pnd
                    };
                    let cont_nd = if done_buf[idx] || busted_buf[idx] || trunc_buf[idx] {
                        0.0
                    } else {
                        1.0
                    };
                    let delta_nd = r_nd + next_nd - pnd_buf[idx];
                    gae_nd = delta_nd + step_lambda * cont_nd * gae_nd;
                    adv_nd_buf[idx] = gae_nd;
                }
            }

            // Flush MC rings, snapshot bank, and rolling episode stats.
            for seg in step_ev.rnd_segs {
                push_rnd_segment(
                    &mut mc_rnd_obs_ring,
                    &mut mc_rnd_y_ring,
                    &mut mc_rnd_round_ring,
                    &mut mc_rnd_cursor,
                    mc_rnd_cap,
                    &seg,
                );
            }
            for seg in step_ev.ep_segs {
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
            completed_mc_eps += step_ev.completed_mc_eps;
            for r in step_ev.bust_rounds {
                if recent_bust_rounds.len() >= BUST_WINDOW_CAP {
                    recent_bust_rounds.pop_front();
                }
                recent_bust_rounds.push_back(r);
            }
            for st in step_ev.new_crisis {
                snapshot_bank.push_crisis(st);
            }
            for (st, src) in step_ev.new_milestones {
                snapshot_bank.push_milestone(st, src);
            }
            recent_rounds.extend(step_ev.recent_rounds);
            recent_clears += step_ev.recent_clears;
            recent_eps += step_ev.recent_eps;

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

            // Per-phase advantage normalization strictly over choice steps.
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

            // Upload rollout tensors split into 4 contiguous bucket tensors so every transition
            // is updated at the EXACT `K = ks[b]` that produced its rollout `old_lp`.
            let obs_all = Tensor::from_slice(&obs_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_all = Tensor::from_slice(&mask_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let act_all = Tensor::from_slice(&act_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64])
                .to_device(dev);
            let old_lp_all = Tensor::from_slice(&old_lp_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64])
                .to_device(dev);
            let adv_all = Tensor::from_slice(&adv_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64])
                .to_device(dev);
            let ret_all = Tensor::from_slice(&ret_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64])
                .to_device(dev);
            let choice_all = Tensor::from_slice(&choice_f_buf)
                .view([NUM_BUCKETS as i64, bucket_n as i64])
                .to_device(dev);

            let mc_rnd_tensors = if !mc_rnd_y_ring.is_empty() {
                let take_n = mc_rnd_y_ring.len().min(mc_batch_n);
                let idxs =
                    weighted_round_sample_indices(&mc_rnd_round_ring, take_n, &mut schedule_rng);
                let mut s_obs = vec![0.0f32; take_n * OBS_DIM];
                let s_y: Vec<f32> = idxs.iter().map(|&idx| mc_rnd_y_ring[idx]).collect();
                s_obs
                    .par_chunks_mut(OBS_DIM)
                    .zip(idxs.par_iter())
                    .for_each(|(dst, &idx)| {
                        dst.copy_from_slice(&mc_rnd_obs_ring[idx * OBS_DIM..(idx + 1) * OBS_DIM]);
                    });
                Some((
                    Tensor::from_slice(&s_obs)
                        .view([take_n as i64, OBS_DIM as i64])
                        .to_device(dev),
                    Tensor::from_slice(&s_y).to_device(dev),
                    take_n,
                ))
            } else {
                None
            };
            let mc_ep_tensors = if completed_mc_eps >= min_mc_eps && !mc_ep_clr_ring.is_empty() {
                let take_n = mc_ep_clr_ring.len().min(mc_batch_n);
                let idxs =
                    weighted_round_sample_indices(&mc_ep_round_ring, take_n, &mut schedule_rng);
                let mut s_obs = vec![0.0f32; take_n * OBS_DIM];
                let s_vr: Vec<f32> = idxs.iter().map(|&idx| mc_ep_vr_ring[idx]).collect();
                let s_clr: Vec<f32> = idxs.iter().map(|&idx| mc_ep_clr_ring[idx]).collect();
                let s_nd: Vec<f32> = idxs.iter().map(|&idx| mc_ep_nd_ring[idx]).collect();
                s_obs
                    .par_chunks_mut(OBS_DIM)
                    .zip(idxs.par_iter())
                    .for_each(|(dst, &idx)| {
                        dst.copy_from_slice(&mc_ep_obs_ring[idx * OBS_DIM..(idx + 1) * OBS_DIM]);
                    });
                let vr_t = Tensor::from_slice(&s_vr).to_device(dev);
                let vr_probs_t = hl_gauss_targets(&vr_t, &bin_edges_t);
                Some((
                    Tensor::from_slice(&s_obs)
                        .view([take_n as i64, OBS_DIM as i64])
                        .to_device(dev),
                    vr_probs_t,
                    Tensor::from_slice(&s_clr).to_device(dev),
                    Tensor::from_slice(&s_nd).to_device(dev),
                    take_n,
                ))
            } else {
                None
            };

            let mut actor_stopped = cfg.resume_path.is_some()
                && total_updates >= 10
                && update < RESUME_CRITIC_WARMUP_UPDATES;

            let n_mbs = bucket_n.div_ceil(mb_per_bucket).max(1);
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

            for _epoch in 0..cfg.epochs {
                let perms: [Tensor; NUM_BUCKETS] = std::array::from_fn(|_| {
                    if dev.is_cuda() {
                        Tensor::randperm(bucket_n as i64, (Kind::Int64, dev))
                    } else {
                        Tensor::randperm(bucket_n as i64, (Kind::Int64, Device::Cpu)).to_device(dev)
                    }
                });
                let rnd_perm = mc_rnd_tensors.as_ref().map(|(_, _, n)| {
                    if dev.is_cuda() {
                        Tensor::randperm(*n as i64, (Kind::Int64, dev))
                    } else {
                        Tensor::randperm(*n as i64, (Kind::Int64, Device::Cpu)).to_device(dev)
                    }
                });
                let ep_perm = mc_ep_tensors.as_ref().map(|(_, _, _, _, n)| {
                    if dev.is_cuda() {
                        Tensor::randperm(*n as i64, (Kind::Int64, dev))
                    } else {
                        Tensor::randperm(*n as i64, (Kind::Int64, Device::Cpu)).to_device(dev)
                    }
                });

                let mut epoch_kl_acc = Tensor::zeros([], (Kind::Float, dev));
                let mut epoch_kl_batches = 0usize;

                for mb_idx in 0..n_mbs {
                    let s_idx = (mb_idx * mb_per_bucket) as i64;
                    let len = (mb_per_bucket as i64).min(bucket_n as i64 - s_idx);
                    if len <= 0 {
                        continue;
                    }

                    // 1. Actor update strictly in FP32 across all 4 K buckets simultaneously.
                    if !actor_stopped {
                        let mut total_choice_t = Tensor::zeros([], (Kind::Float, dev));
                        let mut pg_sum = Tensor::zeros([], (Kind::Float, dev));
                        let mut ent_sum = Tensor::zeros([], (Kind::Float, dev));
                        let mut kl_sum = Tensor::zeros([], (Kind::Float, dev));

                        for (b_idx, &k_val) in ks.iter().enumerate() {
                            let idx_t = perms[b_idx].narrow(0, s_idx, len);
                            let b_obs = obs_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            let b_mask = mask_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            let b_act = act_all
                                .select(0, b_idx as i64)
                                .index_select(0, &idx_t)
                                .unsqueeze(-1);
                            let b_old_lp =
                                old_lp_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            let b_adv = adv_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            let b_cf = choice_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            total_choice_t += b_cf.sum(Kind::Float);

                            let log_probs =
                                net.forward_actor_steps(&b_obs, &b_mask, k_val, cfg.bptt_steps);
                            let new_lp = log_probs.gather(1, &b_act, false).squeeze_dim(-1);
                            let log_ratio = &new_lp - &b_old_lp;
                            let ratio = log_ratio.exp();

                            let kl_elem = ((&ratio - 1.0) - &log_ratio) * &b_cf;
                            kl_sum += kl_elem.sum(Kind::Float);

                            let surr1 = &ratio * &b_adv;
                            let surr2 =
                                ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * &b_adv;
                            pg_sum += -(surr1.minimum(&surr2) * &b_cf).sum(Kind::Float);

                            let probs = log_probs.exp();
                            let safe_term = (&probs * &log_probs).where_scalarother(&b_mask, 0.0);
                            let ent_elem =
                                -safe_term.sum_dim_intlist([-1].as_slice(), false, Kind::Float);
                            ent_sum += (&ent_elem * &b_cf).sum(Kind::Float);
                        }

                        let inv_t = total_choice_t.clamp_min(1.0).reciprocal();
                        let policy_loss = &pg_sum * &inv_t;
                        let entropy = &ent_sum * &inv_t;
                        let approx_kl_t = (&kl_sum * &inv_t).detach();
                        let actor_loss = &policy_loss - cur_ent * &entropy;
                        actor_opt.backward_step(&actor_loss, cur_lr, 0.5);

                        pg_acc += policy_loss.detach();
                        ent_acc += entropy.detach();
                        epoch_kl_acc += approx_kl_t;
                        epoch_kl_batches += 1;
                        actor_batches += 1;
                    }

                    // 2. Critic update (BF16 autocast on CUDA) across all 4 K buckets + MC at random K.
                    let (critic_loss, td_val_loss, rnd_loss_opt, clr_loss_opt, nd_loss_opt) = {
                        let _ac = dev.is_cuda().then(AutocastBf16Guard::enter);
                        let rnd_slice = mc_rnd_tensors.as_ref().and_then(|(mo, my, n)| {
                            let s = (mb_idx * (*n)) / n_mbs;
                            let e = (((mb_idx + 1) * (*n)) / n_mbs).min(*n);
                            if e > s {
                                let p =
                                    rnd_perm
                                        .as_ref()
                                        .unwrap()
                                        .narrow(0, s as i64, (e - s) as i64);
                                Some((mo.index_select(0, &p), my.index_select(0, &p)))
                            } else {
                                None
                            }
                        });
                        let ep_slice =
                            mc_ep_tensors.as_ref().and_then(|(mo, mvr, mclr, mnd, n)| {
                                let s = (mb_idx * (*n)) / n_mbs;
                                let e = (((mb_idx + 1) * (*n)) / n_mbs).min(*n);
                                if e > s {
                                    let p = ep_perm.as_ref().unwrap().narrow(
                                        0,
                                        s as i64,
                                        (e - s) as i64,
                                    );
                                    Some((
                                        mo.index_select(0, &p),
                                        mvr.index_select(0, &p),
                                        mclr.index_select(0, &p),
                                        mnd.index_select(0, &p),
                                    ))
                                } else {
                                    None
                                }
                            });

                        let mut td_sum = Tensor::zeros([], (Kind::Float, dev));
                        for (b_idx, &k_val) in ks.iter().enumerate() {
                            let idx_t = perms[b_idx].narrow(0, s_idx, len);
                            let b_obs = obs_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            let b_ret = ret_all.select(0, b_idx as i64).index_select(0, &idx_t);
                            let b_target_probs = hl_gauss_targets(&b_ret, &bin_edges_t);
                            let (v_logits, _, _, _) =
                                net.forward_critic_logits_steps(&b_obs, k_val, cfg.bptt_steps);
                            let v_lp = v_logits.log_softmax(-1, Kind::Float);
                            let td_b = -(&b_target_probs * v_lp)
                                .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                                .mean(Kind::Float);
                            td_sum += td_b;
                        }
                        let td_val_loss = td_sum * (1.0 / (NUM_BUCKETS as f64));
                        let td_w = if ep_slice.is_some() {
                            0.5 * cfg.value_coef
                        } else {
                            cfg.value_coef
                        };
                        let mut c_loss = td_w * &td_val_loss;

                        let k_mc = 1 + schedule_rng.gen_range(cfg.max_train_k);
                        let rnd_loss_opt = if let Some((ro, ry)) = rnd_slice {
                            let (_, rnd_l, _, _) =
                                net.forward_critic_logits_steps(&ro, k_mc, cfg.bptt_steps);
                            let r_loss = bce_with_logits_mean(&rnd_l, &ry);
                            c_loss = &c_loss + cfg.clear_coef * &r_loss;
                            Some(r_loss.detach())
                        } else {
                            None
                        };
                        let (clr_loss_opt, nd_loss_opt) =
                            if let Some((eo, evr, eclr, end)) = ep_slice {
                                let (vl, _, cl, nl) =
                                    net.forward_critic_logits_steps(&eo, k_mc, cfg.bptt_steps);
                                let mc_v_lp = vl.log_softmax(-1, Kind::Float);
                                let mc_v_loss = -(&evr * mc_v_lp)
                                    .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                                    .mean(Kind::Float);
                                let clr_loss = bce_with_logits_mean(&cl, &eclr);
                                let nd_loss = cond_nd_bce_mean(&nl, &eclr, &end);
                                c_loss = &c_loss
                                    + (0.5 * cfg.value_coef) * &mc_v_loss
                                    + cfg.clear_coef * &clr_loss
                                    + cfg.clear_coef * &nd_loss;
                                (Some(clr_loss.detach()), Some(nd_loss.detach()))
                            } else {
                                (None, None)
                            };
                        (
                            c_loss,
                            td_val_loss.detach(),
                            rnd_loss_opt,
                            clr_loss_opt,
                            nd_loss_opt,
                        )
                    };
                    critic_opt.backward_step(&critic_loss, cur_lr, 0.5);

                    vf_acc += td_val_loss;
                    vf_batches += 1;
                    if let Some(t) = rnd_loss_opt {
                        rnd_acc += t;
                        rnd_batches += 1;
                    }
                    if let Some(t) = clr_loss_opt {
                        clr_acc += t;
                        clr_batches += 1;
                    }
                    if let Some(t) = nd_loss_opt {
                        nd_acc += t;
                        nd_batches += 1;
                    }
                }

                if epoch_kl_batches > 0 {
                    kl_acc += &epoch_kl_acc;
                    kl_batches += epoch_kl_batches;
                    let epoch_kl = f64::try_from(&epoch_kl_acc).unwrap_or(f64::INFINITY)
                        / (epoch_kl_batches as f64);
                    if !epoch_kl.is_finite() || epoch_kl > 1.5 * TARGET_KL {
                        actor_stopped = true;
                    }
                }
            }

            t_upd_acc += t_upd.elapsed().as_secs_f64();
            let steps_done = ((update + 1) * batch_n).min(cfg.total_steps);
            let is_last = update + 1 == total_updates;

            if (update + 1).is_multiple_of(cfg.eval_every_updates) || is_last {
                if !snapshot_bank.is_empty() {
                    snapshot_bank.save_jsonl(&snapshot_bank_path)?;
                }
                net.save(&latest_ot)?;

                let t_eval = Instant::now();
                let mut anchor_eval: Option<EvalSummary> = None;
                let mut k_report = String::new();
                for &ek in &cfg.eval_ks {
                    let s =
                        eval_greedy_think_fixed_k(data, &net, cfg.eval_episodes, PPO_VAL_SEED, ek);
                    if !k_report.is_empty() {
                        k_report.push(' ');
                    }
                    k_report.push_str(&format!(
                        "K{ek}={:.1}%/{:.1}%({:.1})",
                        s.clear_rate * 100.0,
                        s.zero_death_rate * 100.0,
                        s.mean_round
                    ));
                    if ek == anchor_k {
                        anchor_eval = Some(s);
                    }
                }
                let ev_dur = t_eval.elapsed().as_secs_f64();
                let elapsed = start.elapsed().as_secs_f64().max(1e-6);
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
                let avg = |acc: &Tensor, cnt: usize| {
                    if cnt > 0 {
                        f64::try_from(acc).unwrap_or(0.0) / (cnt as f64)
                    } else {
                        0.0
                    }
                };
                println!(
                    "upd={:4}/{} steps={:8} ({:6.0} s/s) ks={ks:?} tr={:5.2}({:4.1}%) {k_report} pg={:+.4} vf={:.3} r_bce={:.3} c_bce={:.3} nd_bce={:.3} kl={:.4} ent={:.3} [roll={:.1}s upd={:.1}s ev={:.1}s]",
                    update + 1,
                    total_updates,
                    steps_done,
                    (steps_done as f64) / elapsed,
                    mean_train_r,
                    clear_train,
                    avg(&pg_acc, actor_batches),
                    avg(&vf_acc, vf_batches),
                    avg(&rnd_acc, rnd_batches),
                    avg(&clr_acc, clr_batches),
                    avg(&nd_acc, nd_batches),
                    avg(&kl_acc, kl_batches),
                    avg(&ent_acc, actor_batches),
                    t_roll_acc,
                    t_upd_acc,
                    ev_dur
                );
                t_roll_acc = 0.0;
                t_upd_acc = 0.0;
                recent_rounds.clear();
                recent_clears = 0;
                recent_eps = 0;

                if let Some(summary) = anchor_eval {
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
        Ok(())
    })();
    let _ = std::fs::remove_file(&best_tmp);
    run_res
}

struct EvalEp {
    st: ChallengeState,
    obs: Vec<f32>,
    mask: Vec<bool>,
    steps: usize,
    turns: usize,
    done_res: Option<StepResult>,
}

fn fast_forward_eval_ep(data: &GameData, ep: &mut EvalEp) {
    while ep.done_res.is_none() {
        ep.st.legal_action_mask(data, &mut ep.mask);
        let mut legal_cnt = 0usize;
        let mut single_act = 0usize;
        for (a, &ok) in ep.mask.iter().enumerate() {
            if ok {
                legal_cnt += 1;
                single_act = a;
                if legal_cnt > 1 {
                    break;
                }
            }
        }
        if legal_cnt > 1 {
            ep.st.write_obs(data, &mut ep.obs);
            return;
        }
        if will_cheer(&ep.st, single_act) {
            ep.turns += 1;
        }
        let res = ep.st.step(data, single_act);
        ep.steps += 1;
        if res.done {
            ep.done_res = Some(res);
            return;
        }
    }
}

struct EvalEpResult {
    round: usize,
    cleared: bool,
    lp: i32,
    level: i32,
    coins: i32,
    busts: usize,
    steps: usize,
    turns: usize,
}

fn summarize_eval_eps(agent: String, episodes: Vec<EvalEpResult>, wall_secs: f64) -> EvalSummary {
    let n = episodes.len();
    if n == 0 {
        return EvalSummary {
            agent,
            episodes: 0,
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
            wall_secs,
        };
    }
    let mut rounds: Vec<usize> = episodes.iter().map(|e| e.round).collect();
    rounds.sort_unstable();
    let median_round = if n.is_multiple_of(2) {
        (rounds[n / 2 - 1] + rounds[n / 2]) as f64 / 2.0
    } else {
        rounds[n / 2] as f64
    };
    let total_rounds: usize = episodes.iter().map(|e| e.round).sum();
    let total_steps: usize = episodes.iter().map(|e| e.steps).sum();
    let total_turns: usize = episodes.iter().map(|e| e.turns).sum();
    let clears = episodes.iter().filter(|e| e.cleared).count();
    let zero_deaths = episodes
        .iter()
        .filter(|e| e.cleared && e.busts == 0)
        .count();
    let nf = n as f64;
    EvalSummary {
        agent,
        episodes: n,
        mean_round: (total_rounds as f64) / nf,
        median_round,
        max_round: *rounds.last().unwrap_or(&0),
        clear_rate: (clears as f64) / nf,
        zero_death_rate: (zero_deaths as f64) / nf,
        mean_final_level: episodes.iter().map(|e| e.level as f64).sum::<f64>() / nf,
        mean_final_coins: episodes.iter().map(|e| e.coins as f64).sum::<f64>() / nf,
        mean_lp_remaining: episodes.iter().map(|e| e.lp as f64).sum::<f64>() / nf,
        mean_turns_per_round: (total_turns as f64) / (total_rounds.max(1) as f64),
        total_steps,
        wall_secs,
    }
}

/// Evaluates greedy policy rollout at a fixed thinking depth `k_steps`.
pub fn eval_greedy_think_fixed_k(
    data: &GameData,
    net: &LatentThinkNet,
    episodes: usize,
    base_seed: u64,
    k_steps: usize,
) -> EvalSummary {
    let t0 = Instant::now();
    let mut done_out = Vec::with_capacity(episodes);
    let mut active: Vec<EvalEp> = (0..episodes)
        .map(|i| EvalEp {
            st: ChallengeState::new(data, base_seed + i as u64),
            obs: vec![0.0f32; OBS_DIM],
            mask: vec![false; NUM_ACTIONS],
            steps: 0,
            turns: 0,
            done_res: None,
        })
        .collect();
    let mut obs_batch = vec![0.0f32; active.len() * OBS_DIM];
    let mut mask_batch = vec![false; active.len() * NUM_ACTIONS];
    let mut lp_batch = vec![0.0f32; active.len() * NUM_ACTIONS];

    while !active.is_empty() {
        active
            .par_iter_mut()
            .for_each(|ep| fast_forward_eval_ep(data, ep));
        let mut i = 0;
        while i < active.len() {
            if let Some(res) = active[i].done_res {
                let ep = active.swap_remove(i);
                done_out.push(EvalEpResult {
                    round: res.round_reached,
                    cleared: res.cleared,
                    lp: ep.st.lp,
                    level: ep.st.player_level as i32,
                    coins: ep.st.coins,
                    busts: ep.st.total_busts as usize,
                    steps: ep.steps,
                    turns: ep.turns,
                });
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            break;
        }
        let n = active.len();
        let mut offset = 0usize;
        while offset < n {
            let chunk = (n - offset).min(EVAL_FORWARD_BATCH);
            for row in 0..chunk {
                let ep = &active[offset + row];
                obs_batch[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                mask_batch[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
            }
            net.infer_actor_fixed_k_batch(
                &obs_batch[..chunk * OBS_DIM],
                &mask_batch[..chunk * NUM_ACTIONS],
                chunk,
                k_steps,
                &mut lp_batch[..chunk * NUM_ACTIONS],
            );
            for row in 0..chunk {
                let ep = &mut active[offset + row];
                let lp = &lp_batch[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(&ep.st, lp, &ep.mask);
                if will_cheer(&ep.st, act) {
                    ep.turns += 1;
                }
                let res = ep.st.step(data, act);
                ep.steps += 1;
                if res.done {
                    ep.done_res = Some(res);
                }
            }
            offset += chunk;
        }
    }
    summarize_eval_eps(
        format!("think_policy_k{k_steps}"),
        done_out,
        t0.elapsed().as_secs_f64(),
    )
}

#[derive(Default, Clone, Copy)]
struct KAcc {
    sum: usize,
    cnt: usize,
}

impl KAcc {
    fn add(&mut self, k: usize) {
        self.sum += k;
        self.cnt += 1;
    }
    fn mean(self) -> f64 {
        if self.cnt > 0 {
            (self.sum as f64) / (self.cnt as f64)
        } else {
            0.0
        }
    }
}

#[derive(Default)]
struct AdaptiveStats {
    all: KAcc,
    lp0: KAcc,
    lp_pos: KAcc,
    r1_8: KAcc,
    r9: KAcc,
    r10_18: KAcc,
    r19_99: KAcc,
    phases: [KAcc; 6],
}

impl AdaptiveStats {
    fn record(&mut self, round: usize, lp: i32, phase: Phase, used_k: usize) {
        self.all.add(used_k);
        if lp == 0 {
            self.lp0.add(used_k);
        } else {
            self.lp_pos.add(used_k);
        }
        match round {
            1..=8 => self.r1_8.add(used_k),
            9 => self.r9.add(used_k),
            10..=18 => self.r10_18.add(used_k),
            _ => self.r19_99.add(used_k),
        }
        self.phases[phase_index(phase) as usize].add(used_k);
    }
}

fn eval_greedy_think_adaptive(
    data: &GameData,
    net: &LatentThinkNet,
    episodes: usize,
    base_seed: u64,
    kl_threshold: f64,
    max_k: usize,
) -> (EvalSummary, AdaptiveStats) {
    let t0 = Instant::now();
    let mut stats = AdaptiveStats::default();
    let mut done_out = Vec::with_capacity(episodes);
    let mut active: Vec<EvalEp> = (0..episodes)
        .map(|i| EvalEp {
            st: ChallengeState::new(data, base_seed + i as u64),
            obs: vec![0.0f32; OBS_DIM],
            mask: vec![false; NUM_ACTIONS],
            steps: 0,
            turns: 0,
            done_res: None,
        })
        .collect();
    let mut obs_batch = vec![0.0f32; active.len() * OBS_DIM];
    let mut mask_batch = vec![false; active.len() * NUM_ACTIONS];
    let mut lp_batch = vec![0.0f32; active.len() * NUM_ACTIONS];
    let mut k_batch = vec![0usize; active.len()];

    while !active.is_empty() {
        active
            .par_iter_mut()
            .for_each(|ep| fast_forward_eval_ep(data, ep));
        let mut i = 0;
        while i < active.len() {
            if let Some(res) = active[i].done_res {
                let ep = active.swap_remove(i);
                done_out.push(EvalEpResult {
                    round: res.round_reached,
                    cleared: res.cleared,
                    lp: ep.st.lp,
                    level: ep.st.player_level as i32,
                    coins: ep.st.coins,
                    busts: ep.st.total_busts as usize,
                    steps: ep.steps,
                    turns: ep.turns,
                });
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            break;
        }
        let n = active.len();
        let mut offset = 0usize;
        while offset < n {
            let chunk = (n - offset).min(EVAL_FORWARD_BATCH);
            for row in 0..chunk {
                let ep = &active[offset + row];
                obs_batch[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                mask_batch[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
            }
            net.infer_actor_adaptive_batch(
                &obs_batch[..chunk * OBS_DIM],
                &mask_batch[..chunk * NUM_ACTIONS],
                chunk,
                kl_threshold,
                max_k,
                &mut lp_batch[..chunk * NUM_ACTIONS],
                &mut k_batch[..chunk],
            );
            for row in 0..chunk {
                let ep = &mut active[offset + row];
                stats.record(ep.st.round, ep.st.lp, ep.st.phase, k_batch[row]);
                let lp = &lp_batch[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(&ep.st, lp, &ep.mask);
                if will_cheer(&ep.st, act) {
                    ep.turns += 1;
                }
                let res = ep.st.step(data, act);
                ep.steps += 1;
                if res.done {
                    ep.done_res = Some(res);
                }
            }
            offset += chunk;
        }
    }
    (
        summarize_eval_eps(
            format!("think_adaptive_kl{kl_threshold:.1e}_max{max_k}"),
            done_out,
            t0.elapsed().as_secs_f64(),
        ),
        stats,
    )
}

#[derive(Default, Clone, Copy)]
struct ShiftAcc {
    kl_sum: f64,
    flips: usize,
    cnt: usize,
}

impl ShiftAcc {
    fn add(&mut self, kl: f64, flipped: bool) {
        self.kl_sum += kl;
        if flipped {
            self.flips += 1;
        }
        self.cnt += 1;
    }
    fn mean_kl(self) -> f64 {
        if self.cnt > 0 {
            self.kl_sum / (self.cnt as f64)
        } else {
            0.0
        }
    }
    fn flip_pct(self) -> f64 {
        if self.cnt > 0 {
            (self.flips as f64) * 100.0 / (self.cnt as f64)
        } else {
            0.0
        }
    }
}

fn measure_policy_shift(
    data: &GameData,
    net: &LatentThinkNet,
    ks: &[usize],
    episodes: usize,
    base_seed: u64,
) {
    if ks.len() < 2 || episodes == 0 {
        return;
    }
    let ref_k = *ks.last().unwrap();
    let mut states_obs = Vec::new();
    let mut states_mask = Vec::new();
    let mut states_meta: Vec<(usize, i32, Phase)> = Vec::new();

    let mut active: Vec<EvalEp> = (0..episodes)
        .map(|i| EvalEp {
            st: ChallengeState::new(data, base_seed + i as u64),
            obs: vec![0.0f32; OBS_DIM],
            mask: vec![false; NUM_ACTIONS],
            steps: 0,
            turns: 0,
            done_res: None,
        })
        .collect();
    let mut obs_batch = vec![0.0f32; active.len().min(EVAL_FORWARD_BATCH) * OBS_DIM];
    let mut mask_batch = vec![false; active.len().min(EVAL_FORWARD_BATCH) * NUM_ACTIONS];
    let mut lp_batch = vec![0.0f32; active.len().min(EVAL_FORWARD_BATCH) * NUM_ACTIONS];

    while !active.is_empty() {
        active
            .par_iter_mut()
            .for_each(|ep| fast_forward_eval_ep(data, ep));
        let mut i = 0;
        while i < active.len() {
            if active[i].done_res.is_some() {
                active.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            break;
        }
        let n = active.len();
        let mut offset = 0usize;
        while offset < n {
            let chunk = (n - offset).min(EVAL_FORWARD_BATCH);
            for row in 0..chunk {
                let ep = &active[offset + row];
                obs_batch[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                mask_batch[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
                states_obs.extend_from_slice(&ep.obs);
                states_mask.extend_from_slice(&ep.mask);
                states_meta.push((ep.st.round, ep.st.lp, ep.st.phase));
            }
            net.infer_actor_fixed_k_batch(
                &obs_batch[..chunk * OBS_DIM],
                &mask_batch[..chunk * NUM_ACTIONS],
                chunk,
                ref_k,
                &mut lp_batch[..chunk * NUM_ACTIONS],
            );
            for row in 0..chunk {
                let ep = &mut active[offset + row];
                let lp = &lp_batch[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let act = select_greedy_action(&ep.st, lp, &ep.mask);
                let res = ep.st.step(data, act);
                ep.steps += 1;
                if res.done {
                    ep.done_res = Some(res);
                }
            }
            offset += chunk;
        }
    }

    let n_states = states_meta.len();
    if n_states == 0 {
        return;
    }
    let mut all_lps: Vec<Vec<f32>> = Vec::with_capacity(ks.len());
    for &k in ks {
        let mut lps = vec![0.0f32; n_states * NUM_ACTIONS];
        let mut off = 0usize;
        while off < n_states {
            let chunk = (n_states - off).min(EVAL_FORWARD_BATCH);
            net.infer_actor_fixed_k_batch(
                &states_obs[off * OBS_DIM..(off + chunk) * OBS_DIM],
                &states_mask[off * NUM_ACTIONS..(off + chunk) * NUM_ACTIONS],
                chunk,
                k,
                &mut lps[off * NUM_ACTIONS..(off + chunk) * NUM_ACTIONS],
            );
            off += chunk;
        }
        all_lps.push(lps);
    }

    println!("\nPolicy-shift trajectory ({episodes} eps, {n_states} choice states, ref=K{ref_k}):");
    for w in 1..ks.len() {
        let k_prev = ks[w - 1];
        let k_cur = ks[w];
        let prev_lps = &all_lps[w - 1];
        let cur_lps = &all_lps[w];
        let (mut s_all, mut s_lp0, mut s_shop, mut s_early, mut s_late) = (
            ShiftAcc::default(),
            ShiftAcc::default(),
            ShiftAcc::default(),
            ShiftAcc::default(),
            ShiftAcc::default(),
        );
        for (i, &(round, lp_rem, phase)) in states_meta.iter().enumerate() {
            let m = &states_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let p_row = &prev_lps[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let c_row = &cur_lps[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let mut kl = 0.0f64;
            let mut best_p = (0usize, f32::NEG_INFINITY);
            let mut best_c = (0usize, f32::NEG_INFINITY);
            for a in 0..NUM_ACTIONS {
                if m[a] {
                    let cp = (c_row[a] as f64).exp();
                    kl += cp * ((c_row[a] - p_row[a]) as f64);
                    if p_row[a] > best_p.1 {
                        best_p = (a, p_row[a]);
                    }
                    if c_row[a] > best_c.1 {
                        best_c = (a, c_row[a]);
                    }
                }
            }
            let kl = kl.max(0.0);
            let flipped = best_p.0 != best_c.0;
            s_all.add(kl, flipped);
            if lp_rem == 0 {
                s_lp0.add(kl, flipped);
            }
            if phase == Phase::SoulShop {
                s_shop.add(kl, flipped);
            }
            if round <= 18 {
                s_early.add(kl, flipped);
            } else {
                s_late.add(kl, flipped);
            }
        }
        println!(
            "  K{k_prev:2}->K{k_cur:2} | ALL kl={:.5} flip={:5.2}% | LP=0 kl={:.5} flip={:5.2}% | Shop kl={:.5} flip={:5.2}% | R1-18 kl={:.5} flip={:5.2}% | R19-99 kl={:.5} flip={:5.2}%",
            s_all.mean_kl(),
            s_all.flip_pct(),
            s_lp0.mean_kl(),
            s_lp0.flip_pct(),
            s_shop.mean_kl(),
            s_shop.flip_pct(),
            s_early.mean_kl(),
            s_early.flip_pct(),
            s_late.mean_kl(),
            s_late.flip_pct(),
        );
    }
}

/// Evaluates a saved `LatentThinkNet` across fixed `K` depths, prints the policy-shift
/// trajectory, and optionally runs Adaptive Halting evaluation.
#[allow(clippy::too_many_arguments)]
pub fn run_think_eval(
    data: &GameData,
    model_path: &Path,
    device: Device,
    episodes: usize,
    mut ks: Vec<usize>,
    adaptive_kl: Option<f64>,
    adaptive_max_k: usize,
    seed: u64,
) -> Result<()> {
    if episodes == 0 {
        bail!("episodes must be >= 1");
    }
    if ks.is_empty() || ks.contains(&0) {
        bail!("ks must be non-empty and all >= 1");
    }
    if adaptive_kl.is_some() && adaptive_max_k == 0 {
        bail!("adaptive_max_k must be >= 1");
    }
    if let Some(thr) = adaptive_kl
        && (!thr.is_finite() || thr < 0.0)
    {
        bail!("adaptive_kl must be finite and >= 0 (got {thr})");
    }
    ks.sort_unstable();
    ks.dedup();

    let net = LatentThinkNet::load_from_path(model_path, device, None)?;
    let (ap, cp) = net.param_counts();
    println!(
        "Loaded LatentThinkNet from {} (arch={:?}, actor_params={ap}, critic_params={cp}, device={device:?})",
        model_path.display(),
        net.arch()
    );
    println!("\nFixed-K sweep ({episodes} eps, seed={seed}):");
    for &k in &ks {
        let s = eval_greedy_think_fixed_k(data, &net, episodes, seed, k);
        println!(
            "  K={k:2} | clr={:5.2}% ND={:5.2}% mean_r={:5.2} med={:4.1} max={:2} lp={:.2} t/R={:5.2} lvl={:4.1} [{:.1}s]",
            s.clear_rate * 100.0,
            s.zero_death_rate * 100.0,
            s.mean_round,
            s.median_round,
            s.max_round,
            s.mean_lp_remaining,
            s.mean_turns_per_round,
            s.mean_final_level,
            s.wall_secs
        );
    }

    measure_policy_shift(data, &net, &ks, episodes.min(POLICY_SHIFT_MAX_EPS), seed);

    if let Some(thr) = adaptive_kl {
        let (s, ast) = eval_greedy_think_adaptive(data, &net, episodes, seed, thr, adaptive_max_k);
        println!(
            "\nAdaptive halting (kl<{thr:.1e}, max_k={adaptive_max_k}, {episodes} eps, seed={seed}):"
        );
        println!(
            "  clr={:5.2}% ND={:5.2}% mean_r={:5.2} med={:4.1} max={:2} lp={:.2} t/R={:5.2} lvl={:4.1} [{:.1}s]",
            s.clear_rate * 100.0,
            s.zero_death_rate * 100.0,
            s.mean_round,
            s.median_round,
            s.max_round,
            s.mean_lp_remaining,
            s.mean_turns_per_round,
            s.mean_final_level,
            s.wall_secs
        );
        println!(
            "  avg_K | ALL={:.2} (n={}) | LP=0={:.2} LP>=1={:.2} | R1-8={:.2} R9*={:.2} R10-18={:.2} R19-99={:.2}",
            ast.all.mean(),
            ast.all.cnt,
            ast.lp0.mean(),
            ast.lp_pos.mean(),
            ast.r1_8.mean(),
            ast.r9.mean(),
            ast.r10_18.mean(),
            ast.r19_99.mean(),
        );
        let pnames = [
            "BoardReroll",
            "TrickPhase",
            "SelectGlass",
            "DiscardExcess",
            "FamRuleSuggest",
            "SoulShop",
        ];
        let phase_line: Vec<String> = pnames
            .iter()
            .enumerate()
            .map(|(i, n)| format!("{n}={:.2}", ast.phases[i].mean()))
            .collect();
        println!("  avg_K by phase | {}", phase_line.join(" "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("pukey_think_{name}_{}_{nanos}", std::process::id()))
    }

    fn make_masked_obs(batch: usize, seed: i64) -> (Tensor, Tensor) {
        tch::manual_seed(seed);
        let obs = Tensor::randn([batch as i64, OBS_DIM as i64], (Kind::Float, Device::Cpu));
        // Force slot 0 intact, slots 1-2 broken, offer 0 present, offers 1-2 absent on row 0.
        let mut obs_vec = vec![0.0f32; batch * OBS_DIM];
        obs.flatten(0, -1)
            .contiguous()
            .copy_data(&mut obs_vec, batch * OBS_DIM);
        for row in 0..batch {
            let base = row * OBS_DIM;
            for s in 0..3 {
                let off = base + GLOBAL_DIM + s * SLOT_DIM + SLOT_INTACT_OFFSET;
                obs_vec[off] = if s == 0 { 1.0 } else { 0.0 };
            }
            for o in 0..3 {
                let off = base + GLOBAL_DIM + 3 * SLOT_DIM + o * OFFER_DIM + OFFER_PRESENT_OFFSET;
                obs_vec[off] = if o == 0 { 1.0 } else { 0.0 };
            }
        }
        let obs_t = Tensor::from_slice(&obs_vec).view([batch as i64, OBS_DIM as i64]);
        let mut mask_vec = vec![false; batch * NUM_ACTIONS];
        for row in 0..batch {
            let b = row * NUM_ACTIONS;
            mask_vec[b] = true;
            mask_vec[b + 1] = true;
            mask_vec[b + 2] = true;
            mask_vec[b + 9] = true;
            mask_vec[b + 24] = true;
            mask_vec[b + 27] = true;
            mask_vec[b + 42] = true;
            mask_vec[b + 44] = true;
            mask_vec[b + 47] = true;
        }
        let mask_t = Tensor::from_slice(&mask_vec).view([batch as i64, NUM_ACTIONS as i64]);
        (obs_t, mask_t)
    }

    #[test]
    fn think_arch_validation_and_checkpoint_roundtrip() {
        assert!(ThinkArch::DEFAULT_256.validate().is_ok());
        assert!(
            (ThinkArch {
                d_model: 0,
                attn_heads: 8,
                ffn_dim: 512
            })
            .validate()
            .is_err()
        );
        assert!(
            (ThinkArch {
                d_model: 130,
                attn_heads: 8,
                ffn_dim: 512
            })
            .validate()
            .is_err()
        );
        assert!(
            (ThinkArch {
                d_model: 64,
                attn_heads: 4,
                ffn_dim: 0
            })
            .validate()
            .is_err()
        );

        let arch = ThinkArch {
            d_model: 32,
            attn_heads: 4,
            ffn_dim: 64,
        };
        let net = LatentThinkNet::new(Device::Cpu, arch).unwrap();
        assert_eq!(
            expected_think_tensors(arch).len(),
            net.actor_vs.variables().len() + net.critic_vs.variables().len(),
            "expected_think_tensors must match all trainable variables"
        );
        let path = tmp_path("roundtrip.ot");
        net.save(&path).unwrap();

        let loaded = LatentThinkNet::load_from_path(&path, Device::Cpu, Some(arch)).unwrap();
        assert_eq!(loaded.arch(), arch);
        let (obs, mask) = make_masked_obs(2, 7);
        let lp0 = tch::no_grad(|| net.forward_actor_steps(&obs, &mask, 4, 0));
        let lp1 = tch::no_grad(|| loaded.forward_actor_steps(&obs, &mask, 4, 0));
        let max_diff = f64::try_from((lp0 - lp1).abs().max()).unwrap();
        assert!(max_diff < 1e-6, "roundtrip actor diff={max_diff}");

        // Reject arch mismatch.
        let wrong_arch = ThinkArch {
            d_model: 64,
            attn_heads: 4,
            ffn_dim: 128,
        };
        assert!(LatentThinkNet::load_from_path(&path, Device::Cpu, Some(wrong_arch)).is_err());

        // Reject missing metadata tensor.
        let bad_path = tmp_path("missing_meta.ot");
        let vars: Vec<(String, Tensor)> = Tensor::load_multi_with_device(&path, Device::Cpu)
            .unwrap()
            .into_iter()
            .filter(|(k, _)| k != THINK_ARCH_TENSOR_NAME)
            .collect();
        let refs: Vec<(&str, &Tensor)> = vars.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &bad_path).unwrap();
        assert!(LatentThinkNet::load_from_path(&bad_path, Device::Cpu, None).is_err());

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn looped_trunk_zero_masks_invalid_tokens_across_large_k() {
        let arch = ThinkArch {
            d_model: 32,
            attn_heads: 4,
            ffn_dim: 64,
        };
        let net = LatentThinkNet::new(Device::Cpu, arch).unwrap();
        let (obs, _) = make_masked_obs(2, 13);
        let s = net.actor_trunk.forward_steps(&obs, 64, 0);
        assert!(bool::try_from(s.isfinite().all()).unwrap());
        // Invalid slots (2, 3) and invalid offers (5, 6) must remain strictly zero after K=64.
        for tok_idx in [2i64, 3, 5, 6] {
            let max_abs = f64::try_from(s.select(1, tok_idx).abs().max()).unwrap();
            assert_eq!(
                max_abs, 0.0,
                "token {tok_idx} leaked nonzero value after K=64"
            );
        }
        // Valid tokens (0, 1, 4) should remain bounded by LayerNorm scale.
        for tok_idx in [0i64, 1, 4] {
            let norm = f64::try_from(s.select(1, tok_idx).norm()).unwrap();
            assert!(norm.is_finite() && norm > 0.0 && norm < 100.0);
        }
    }

    #[test]
    fn progressive_bucketed_forward_matches_separate_k_forwards() {
        let arch = ThinkArch {
            d_model: 32,
            attn_heads: 4,
            ffn_dim: 64,
        };
        let net = LatentThinkNet::new(Device::Cpu, arch).unwrap();
        let bucket_envs = 2usize;
        let ks = [1usize, 3, 6, 12];
        let (obs, mask) = make_masked_obs(bucket_envs * NUM_BUCKETS, 29);

        let (lp_b, v_b, pr_b, pc_b, pnd_b) = net.infer_bucketed_full(&obs, &mask, bucket_envs, ks);
        let (vc_b, prc_b, pcc_b, pndc_b) = net.infer_bucketed_critic(&obs, bucket_envs, ks);

        for (b_idx, &k) in ks.iter().enumerate() {
            let start = (b_idx * bucket_envs) as i64;
            let o_slice = obs.narrow(0, start, bucket_envs as i64);
            let m_slice = mask.narrow(0, start, bucket_envs as i64);
            let (lp_ref, v_ref, pr_ref, pc_ref, pnd_ref) = tch::no_grad(|| {
                let lp = net.forward_actor_steps(&o_slice, &m_slice, k, 0);
                let (vl, rl, cl, nl) = net.forward_critic_logits_steps(&o_slice, k, 0);
                let v = vl.softmax(-1, Kind::Float).matmul(&net.bin_centers);
                let pr = rl.sigmoid();
                let pc = cl.sigmoid();
                let pnd = &pc * nl.sigmoid();
                (lp, v, pr, pc, pnd)
            });
            let be = bucket_envs as i64;
            assert!(
                f64::try_from((lp_b.narrow(0, start, be) - &lp_ref).abs().max()).unwrap() < 1e-5
            );
            assert!(f64::try_from((v_b.narrow(0, start, be) - &v_ref).abs().max()).unwrap() < 1e-5);
            assert!(
                f64::try_from((pr_b.narrow(0, start, be) - &pr_ref).abs().max()).unwrap() < 1e-5
            );
            assert!(
                f64::try_from((pc_b.narrow(0, start, be) - &pc_ref).abs().max()).unwrap() < 1e-5
            );
            assert!(
                f64::try_from((pnd_b.narrow(0, start, be) - &pnd_ref).abs().max()).unwrap() < 1e-5
            );
            assert!(f64::try_from((vc_b.narrow(0, start, be) - v_ref).abs().max()).unwrap() < 1e-5);
            assert!(
                f64::try_from((prc_b.narrow(0, start, be) - pr_ref).abs().max()).unwrap() < 1e-5
            );
            assert!(
                f64::try_from((pcc_b.narrow(0, start, be) - pc_ref).abs().max()).unwrap() < 1e-5
            );
            assert!(
                f64::try_from((pndc_b.narrow(0, start, be) - pnd_ref).abs().max()).unwrap() < 1e-5
            );
        }
    }

    #[test]
    fn truncated_bptt_flows_gradients_to_encoders_and_think_block() {
        let arch = ThinkArch {
            d_model: 32,
            attn_heads: 4,
            ffn_dim: 64,
        };
        let net = LatentThinkNet::new(Device::Cpu, arch).unwrap();
        let (obs, mask) = make_masked_obs(4, 41);
        let lp = net.forward_actor_steps(&obs, &mask, 8, 4);
        let loss = lp.where_scalarother(&mask, 0.0).sum(Kind::Float);
        let vars = net.actor_vs.variables();
        let mut names = Vec::new();
        let mut tensors = Vec::new();
        for (name, t) in &vars {
            if name.contains("global_enc")
                || name.contains("slot_enc")
                || name.contains("offer_enc")
                || name.contains("inj_proj")
                || name.contains("attn_qkv")
                || name.contains("ffn_gate_up")
                || name.contains("step_ln")
            {
                names.push(name.clone());
                tensors.push(t.shallow_clone());
            }
        }
        let grads = Tensor::run_backward(&[&loss], &tensors, false, false);
        assert!(!grads.is_empty());
        for (name, g) in names.iter().zip(grads.iter()) {
            assert!(g.defined(), "missing gradient for {name}");
            let norm = f64::try_from(g.norm()).unwrap();
            assert!(
                norm.is_finite() && norm > 0.0,
                "zero or non-finite gradient for {name}: {norm}"
            );
        }
    }

    #[test]
    fn think_train_and_eval_cpu_smoke() {
        let data = GameData::load_default().unwrap();
        let out_dir = tmp_path("smoke_out");
        let arch = ThinkArch {
            d_model: 32,
            attn_heads: 4,
            ffn_dim: 64,
        };
        let cfg = ThinkTrainConfig {
            total_steps: 64,
            num_envs: 8,
            rollout_steps: 8,
            minibatch_size: 16,
            max_train_k: 4,
            bptt_steps: 2,
            eval_ks: vec![1, 2, 4],
            device: Device::Cpu,
            lr: 3e-4,
            gae_lambda: 0.95,
            epochs: 1,
            clip_eps: 0.2,
            value_coef: 1.0,
            clear_coef: 1.0,
            ent_start: 0.015,
            ent_end: 0.002,
            eval_every_updates: 1,
            eval_episodes: 4,
            seed: 42,
            arch: Some(arch),
            out_dir: out_dir.clone(),
            snapshot_mode: SnapshotMode::V9,
            snapshot_bank_path: None,
            resume_path: None,
        };
        run_think_training(&data, &cfg).unwrap();
        let latest = out_dir.join("latest.ot");
        let best = out_dir.join("best.ot");
        assert!(latest.exists());
        assert!(best.exists());
        assert!(out_dir.join("best_metrics.json").exists());

        run_think_eval(
            &data,
            &best,
            Device::Cpu,
            4,
            vec![1, 2, 4],
            Some(1e-2),
            6,
            123,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn sample_bucket_ks_stratifies_and_stays_in_range() {
        let mut rng = Rng::new(999);
        for _ in 0..32 {
            let ks = sample_bucket_ks(12, &mut rng);
            assert!((1..=3).contains(&ks[0]));
            assert!((4..=6).contains(&ks[1]));
            assert!((7..=9).contains(&ks[2]));
            assert!((10..=12).contains(&ks[3]));
            let ks_small = sample_bucket_ks(2, &mut rng);
            assert!(ks_small[0] >= 1 && ks_small[3] <= 2);
            assert!(ks_small.windows(2).all(|w| w[0] <= w[1]));
        }
    }

    #[test]
    fn adaptive_halting_matches_bounds_and_fixed_k() {
        let arch = ThinkArch {
            d_model: 32,
            attn_heads: 4,
            ffn_dim: 64,
        };
        let net = LatentThinkNet::new(Device::Cpu, arch).unwrap();
        let batch = 4usize;
        let max_k = 6usize;
        let (obs_t, mask_t) = make_masked_obs(batch, 53);
        let mut obs = vec![0.0f32; batch * OBS_DIM];
        let mut mask = vec![false; batch * NUM_ACTIONS];
        obs_t
            .flatten(0, -1)
            .contiguous()
            .copy_data(&mut obs, batch * OBS_DIM);
        mask_t
            .flatten(0, -1)
            .contiguous()
            .copy_data(&mut mask, batch * NUM_ACTIONS);

        // With kl_threshold = 0.0, KL >= 0 can never be strictly less than 0.0 -> runs to max_k.
        let mut lp_max = vec![0.0f32; batch * NUM_ACTIONS];
        let mut used_max = vec![0usize; batch];
        let mut lp_ref_max = vec![0.0f32; batch * NUM_ACTIONS];
        net.infer_actor_adaptive_batch(&obs, &mask, batch, 0.0, max_k, &mut lp_max, &mut used_max);
        net.infer_actor_fixed_k_batch(&obs, &mask, batch, max_k, &mut lp_ref_max);
        assert_eq!(used_max, vec![max_k; batch]);
        for (a, b) in lp_max.iter().zip(lp_ref_max.iter()) {
            assert!((a - b).abs() < 1e-5, "adaptive max_k diff: {a} vs {b}");
        }

        // With kl_threshold = 1e9, every row halts immediately at k = 2 and matches fixed K = 2.
        let mut lp_k2 = vec![0.0f32; batch * NUM_ACTIONS];
        let mut used_k2 = vec![0usize; batch];
        let mut lp_ref_k2 = vec![0.0f32; batch * NUM_ACTIONS];
        net.infer_actor_adaptive_batch(&obs, &mask, batch, 1.0e9, max_k, &mut lp_k2, &mut used_k2);
        net.infer_actor_fixed_k_batch(&obs, &mask, batch, 2, &mut lp_ref_k2);
        assert_eq!(used_k2, vec![2; batch]);
        for (a, b) in lp_k2.iter().zip(lp_ref_k2.iter()) {
            assert!((a - b).abs() < 1e-5, "adaptive k=2 diff: {a} vs {b}");
        }
    }
}
