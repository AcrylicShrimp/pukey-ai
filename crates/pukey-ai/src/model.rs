use anyhow::{Context, Result};
use pukey_engine::cpu_infer::{CpuMoeBlock, CpuNet, CpuTrunk, LayerNormW, LinearW};
pub use pukey_engine::{
    ATTN_HEADS, BIN_WIDTH, CRITIC_HEAD_HIDDEN, ENTITY_DIM, ENTITY_HEAD_HIDDEN, HEAD_DIM,
    HIDDEN_DIM, HL_GAUSS_SIGMA, MOE_EXPERT_DIM, MOE_EXPERTS, MOE_TOTAL_DIM, NUM_VALUE_BINS,
    TOKEN_FFN_DIM, TRUNK_IN_DIM, VALUE_MAX, VALUE_MIN, select_greedy_action,
};
use pukey_sim::{GLOBAL_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET};
use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::path::Path;
use tch::{Device, Kind, Tensor, nn, nn::Module};

pub const GROUP_DECAY: usize = 0;
pub const GROUP_NO_DECAY: usize = 1;

const NEG_MASK_VAL: f64 = -1.0e9;

pub fn select_device(spec: &str) -> Result<Device> {
    match spec {
        "auto" => {
            if tch::Cuda::is_available() {
                tch::Cuda::cudnn_set_benchmark(true);
                pukey_cuda::enable_tf32();
                Ok(Device::Cuda(0))
            } else if tch::utils::has_mps() {
                Ok(Device::Mps)
            } else {
                Ok(Device::Cpu)
            }
        }
        "cpu" => Ok(Device::Cpu),
        "cuda" => {
            if !tch::Cuda::is_available() {
                anyhow::bail!("CUDA requested but not available");
            }
            tch::Cuda::cudnn_set_benchmark(true);
            pukey_cuda::enable_tf32();
            Ok(Device::Cuda(0))
        }
        "mps" => {
            if !tch::utils::has_mps() {
                anyhow::bail!("MPS requested but not available");
            }
            Ok(Device::Mps)
        }
        s if s.starts_with("cuda:") => {
            let idx: usize = s[5..].parse()?;
            let count = tch::Cuda::device_count().max(0) as usize;
            if idx >= count {
                anyhow::bail!("CUDA device {idx} requested but only {count} available");
            }
            tch::Cuda::cudnn_set_benchmark(true);
            pukey_cuda::enable_tf32();
            Ok(Device::Cuda(idx))
        }
        other => anyhow::bail!("Unknown device '{other}' (expected auto|cpu|cuda|cuda:<n>|mps)"),
    }
}

/// Initializes an orthogonal weight matrix on CPU first (avoiding MPS `linalg_qr` gaps),
/// placing 2D weights in `GROUP_DECAY` and biases in `GROUP_NO_DECAY`.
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

pub fn make_value_bin_centers(device: Device) -> Tensor {
    let centers: Vec<f32> = (0..NUM_VALUE_BINS)
        .map(|k| VALUE_MIN + (k as f32) * BIN_WIDTH)
        .collect();
    Tensor::from_slice(&centers).to_device(device)
}

/// Precomputes HL-Gauss bin edges over `[VALUE_MIN - 0.5 * BIN_WIDTH, VALUE_MAX + 0.5 * BIN_WIDTH]`
/// (`[0.0, 99.0]`, `NUM_VALUE_BINS = 65`) of shape `[1, NUM_VALUE_BINS + 1]`.
pub fn make_value_bin_edges(device: Device) -> Tensor {
    let half = 0.5 * BIN_WIDTH;
    let edges: Vec<f32> = (0..=NUM_VALUE_BINS)
        .map(|k| (VALUE_MIN - half) + (k as f32) * BIN_WIDTH)
        .collect();
    Tensor::from_slice(&edges)
        .view([1, NUM_VALUE_BINS + 1])
        .to_device(device)
}

/// Computes normalized HL-Gauss categorical targets `[B, 65]` from scalar returns `[B]`.
pub fn hl_gauss_targets(targets: &Tensor, bin_edges: &Tensor) -> Tensor {
    let y = targets
        .clamp(VALUE_MIN as f64, VALUE_MAX as f64)
        .unsqueeze(-1);
    let inv_scale = 1.0 / ((HL_GAUSS_SIGMA as f64) * SQRT_2);
    let cdf = ((bin_edges - &y) * inv_scale).erf() * 0.5 + 0.5;
    let probs = cdf.narrow(1, 1, NUM_VALUE_BINS) - cdf.narrow(1, 0, NUM_VALUE_BINS);
    let z = probs
        .sum_dim_intlist([-1].as_slice(), true, Kind::Float)
        .clamp_min(1.0e-8);
    probs / z
}

/// Pre-Norm Shared + Soft Residual MoE Block (DeepSeek-style):
/// always-on `HIDDEN_DIM` (`256`) shared path fused with `MOE_EXPERTS = 4` x `64`-dim
/// continuous L2-normalized softmax specialists (`MOE_TOTAL_DIM = 512`), guaranteeing full
/// shared tactical transfer and >= 320 active width with zero auxiliary-loss conflict.
#[derive(Debug)]
pub(crate) struct MoeResBlock {
    pub(crate) ln: nn::LayerNorm,
    pub(crate) router: nn::Linear,
    pub(crate) fc1: nn::Linear,
    pub(crate) fc2: nn::Linear,
}

impl MoeResBlock {
    fn new(p: &nn::Path, out_gain: f64) -> Self {
        // Fused `fc1: 256 -> 512` = `[shared 256; 4 x specialist 64]`, independently orthogonalized.
        let mut fc1_blocks = Vec::with_capacity(1 + MOE_EXPERTS as usize);
        fc1_blocks.push(nn::init(
            nn::Init::Orthogonal { gain: SQRT_2 },
            &[HIDDEN_DIM, HIDDEN_DIM],
            Device::Cpu,
        ));
        for _ in 0..MOE_EXPERTS {
            fc1_blocks.push(nn::init(
                nn::Init::Orthogonal { gain: SQRT_2 },
                &[MOE_EXPERT_DIM, HIDDEN_DIM],
                Device::Cpu,
            ));
        }
        let fc1_w_cpu = Tensor::cat(&fc1_blocks, 0);
        let fc1_p = p / "fc1";
        let fc1 = nn::Linear {
            ws: fc1_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &fc1_w_cpu.to_device(fc1_p.device())),
            bs: Some(fc1_p.set_group(GROUP_NO_DECAY).var(
                "bias",
                &[MOE_TOTAL_DIM],
                nn::Init::Const(0.0),
            )),
        };

        // Fused `fc2: 512 -> 256`: shared path matches Dense ResBlock (`out_gain = 0.5`);
        // each 64-dim specialist starts at 0.25x residual amplitude (non-zero router grad from step 1).
        let spec_gain = 0.25 * out_gain * ((HIDDEN_DIM as f64) / (MOE_EXPERT_DIM as f64)).sqrt();
        let mut fc2_blocks = Vec::with_capacity(1 + MOE_EXPERTS as usize);
        fc2_blocks.push(nn::init(
            nn::Init::Orthogonal { gain: out_gain },
            &[HIDDEN_DIM, HIDDEN_DIM],
            Device::Cpu,
        ));
        for _ in 0..MOE_EXPERTS {
            fc2_blocks.push(nn::init(
                nn::Init::Orthogonal { gain: spec_gain },
                &[HIDDEN_DIM, MOE_EXPERT_DIM],
                Device::Cpu,
            ));
        }
        let fc2_w_cpu = Tensor::cat(&fc2_blocks, 1);
        let fc2_p = p / "fc2";
        let fc2 = nn::Linear {
            ws: fc2_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &fc2_w_cpu.to_device(fc2_p.device())),
            bs: Some(fc2_p.set_group(GROUP_NO_DECAY).var(
                "bias",
                &[HIDDEN_DIM],
                nn::Init::Const(0.0),
            )),
        };
        Self {
            ln: no_decay_ln(&(p / "ln"), HIDDEN_DIM),
            router: ortho_linear(&(p / "router"), HIDDEN_DIM, MOE_EXPERTS, 0.2),
            fc1,
            fc2,
        }
    }

    /// Returns `h_next: [B, HIDDEN_DIM]`.
    fn forward(&self, h: &Tensor) -> Tensor {
        let b = h.size()[0];
        let xn = self.ln.forward(h);
        let probs = self.router.forward(&xn).softmax(-1, Kind::Float);
        let l2 = (&probs * &probs)
            .sum_dim_intlist([-1].as_slice(), true, Kind::Float)
            .clamp_min(1.0e-12)
            .sqrt();
        let gates = &probs / l2;

        let act = self.fc1.forward(&xn).silu();
        let act_kind = act.kind();
        // Multiply `[B, 8, 64]` by `[B, 8, 1]` gates (`[1, 1, 1, 1, g0..g3]`), avoiding a full
        // `[B, 512]` tensor concatenation copy and keeping activations in `act_kind` (BF16 under
        // autocast) without promoting to FP32.
        let gates_k = if gates.kind() == act_kind {
            gates
        } else {
            gates.to_kind(act_kind)
        };
        let shared_ones = Tensor::ones([b, HIDDEN_DIM / MOE_EXPERT_DIM], (act_kind, act.device()));
        let full_gates = Tensor::cat(&[&shared_ones, &gates_k], 1).unsqueeze(-1);
        let combined = (act.view([b, MOE_TOTAL_DIM / MOE_EXPERT_DIM, MOE_EXPERT_DIM]) * full_gates)
            .view([b, MOE_TOTAL_DIM]);
        h + self.fc2.forward(&combined)
    }
}

/// 7-Token Masked Pre-Norm Entity Attention + Token FFN + 2-Block Pre-Norm Soft MoE Trunk.
#[derive(Debug)]
pub(crate) struct EquivariantTrunk {
    pub(crate) global_enc: nn::Linear,
    pub(crate) slot_enc: nn::Linear,
    pub(crate) offer_enc: nn::Linear,
    pub(crate) attn_ln: nn::LayerNorm,
    pub(crate) attn_qkv: nn::Linear,
    pub(crate) attn_out: nn::Linear,
    pub(crate) tok_ffn_ln: nn::LayerNorm,
    pub(crate) tok_ffn1: nn::Linear,
    pub(crate) tok_ffn2: nn::Linear,
    pub(crate) in_proj: nn::Linear,
    pub(crate) moe1: MoeResBlock,
    pub(crate) moe2: MoeResBlock,
    pub(crate) final_ln: nn::LayerNorm,
}

impl EquivariantTrunk {
    fn new(p: &nn::Path) -> Self {
        let res_tok_out_gain = 1.0 / SQRT_2;
        let res_trunk_out_gain = 0.5;
        Self {
            global_enc: ortho_linear(&(p / "global_enc"), GLOBAL_DIM as i64, ENTITY_DIM, 1.0),
            slot_enc: ortho_linear(&(p / "slot_enc"), SLOT_DIM as i64, ENTITY_DIM, 1.0),
            offer_enc: ortho_linear(&(p / "offer_enc"), OFFER_DIM as i64, ENTITY_DIM, 1.0),
            attn_ln: no_decay_ln(&(p / "attn_ln"), ENTITY_DIM),
            attn_qkv: ortho_linear(&(p / "attn_qkv"), ENTITY_DIM, 3 * ENTITY_DIM, 1.0),
            attn_out: ortho_linear(&(p / "attn_out"), ENTITY_DIM, ENTITY_DIM, res_tok_out_gain),
            tok_ffn_ln: no_decay_ln(&(p / "tok_ffn_ln"), ENTITY_DIM),
            tok_ffn1: ortho_linear(&(p / "tok_ffn1"), ENTITY_DIM, TOKEN_FFN_DIM, SQRT_2),
            tok_ffn2: ortho_linear(
                &(p / "tok_ffn2"),
                TOKEN_FFN_DIM,
                ENTITY_DIM,
                res_tok_out_gain,
            ),
            in_proj: ortho_linear(&(p / "in_proj"), TRUNK_IN_DIM, HIDDEN_DIM, 1.0),
            moe1: MoeResBlock::new(&(p / "moe1"), res_trunk_out_gain),
            moe2: MoeResBlock::new(&(p / "moe2"), res_trunk_out_gain),
            final_ln: no_decay_ln(&(p / "final_ln"), HIDDEN_DIM),
        }
    }

    fn forward(
        &self,
        global: &Tensor,
        slots: &Tensor,
        offers: &Tensor,
    ) -> (Tensor, Tensor, Tensor) {
        let b = global.size()[0];
        let dev = global.device();

        let tok_g = self.global_enc.forward(global).unsqueeze(1);
        let act_kind = tok_g.kind();
        let slot_valid = slots.select(2, SLOT_INTACT_OFFSET as i64).gt(0.5);
        let offer_valid = offers.select(2, OFFER_PRESENT_OFFSET as i64).gt(0.5);
        let g_valid = Tensor::ones([b, 1], (Kind::Bool, dev));
        let tok_valid = Tensor::cat(&[&g_valid, &slot_valid, &offer_valid], 1);
        let tok_valid_f = tok_valid.to_kind(act_kind).unsqueeze(-1);
        let slot_valid_f = tok_valid_f.narrow(1, 1, 3);
        let offer_valid_f = tok_valid_f.narrow(1, 4, 3);

        let tok_s = linear_3d(&self.slot_enc, slots) * &slot_valid_f;
        let tok_o = linear_3d(&self.offer_enc, offers) * &offer_valid_f;
        let tokens = Tensor::cat(&[&tok_g, &tok_s, &tok_o], 1);

        // Masked Pre-Norm Multi-Head Self-Attention (4 heads x 16 dim).
        // Manual tiny-L=7 attention is 4-5x faster than PyTorch SDPA on RTX 4090 (18us vs 78us @ B=512).
        let xn = self.attn_ln.forward(&tokens);
        let qkv = linear_3d(&self.attn_qkv, &xn).view([b, 7, 3, ATTN_HEADS, HEAD_DIM]);
        let q = qkv.select(2, 0).transpose(1, 2);
        let k = qkv.select(2, 1).transpose(1, 2);
        let v = qkv.select(2, 2).transpose(1, 2);
        let scale = (HEAD_DIM as f64).sqrt().recip();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
        let attn = scores
            .where_scalarother(&key_mask, NEG_MASK_VAL)
            .softmax(-1, Kind::Float)
            .to_kind(q.kind());
        let ctx = attn.matmul(&v).transpose(1, 2).reshape([b, 7, ENTITY_DIM]);
        let tokens = (&tokens + linear_3d(&self.attn_out, &ctx)) * &tok_valid_f;

        // Pre-Norm Token FFN, re-zeroing invalid tokens so LayerNorm bias never leaks.
        let ffn_h = linear_3d(&self.tok_ffn1, &self.tok_ffn_ln.forward(&tokens)).silu();
        let tokens = (&tokens + linear_3d(&self.tok_ffn2, &ffn_h)) * &tok_valid_f;

        let global_tok = tokens.select(1, 0);
        let slot_toks = tokens.narrow(1, 1, 3);
        let offer_toks = tokens.narrow(1, 4, 3);

        let tok_kind = slot_toks.kind();
        let slot_cnt = slot_valid_f
            .sum_dim_intlist([1].as_slice(), false, tok_kind)
            .clamp_min(1.0);
        let slot_mean = slot_toks.sum_dim_intlist([1].as_slice(), false, tok_kind) / &slot_cnt;
        let slot_any = slot_valid.any_dim(1, true).to_kind(tok_kind);
        let slot_max = slot_toks
            .where_scalarother(&slot_valid.unsqueeze(-1), NEG_MASK_VAL)
            .max_dim(1, false)
            .0
            * &slot_any;

        let offer_cnt = offer_valid_f
            .sum_dim_intlist([1].as_slice(), false, tok_kind)
            .clamp_min(1.0);
        let offer_mean = offer_toks.sum_dim_intlist([1].as_slice(), false, tok_kind) / &offer_cnt;
        let offer_any = offer_valid.any_dim(1, true).to_kind(tok_kind);
        let offer_max = offer_toks
            .where_scalarother(&offer_valid.unsqueeze(-1), NEG_MASK_VAL)
            .max_dim(1, false)
            .0
            * &offer_any;

        let cat = Tensor::cat(
            &[
                global,
                &global_tok,
                &slot_mean,
                &slot_max,
                &offer_mean,
                &offer_max,
            ],
            1,
        );
        let h0 = self.in_proj.forward(&cat);
        let h1 = self.moe1.forward(&h0);
        let h2 = self.moe2.forward(&h1);
        let h = self.final_ln.forward(&h2);
        (h, slot_toks, offer_toks)
    }

    /// Inference-only fused CUDA path for `EquivariantTrunk` (`tch::no_grad`), cutting ~50
    /// elementwise/attention/pooling/MoE micro-kernels down to 7 fused CUDA kernels.
    /// Parity with eager is within `--use_fast_math` ulp tolerance.
    fn forward_fused(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor) {
        const _: () = assert!(
            pukey_sim::OBS_DIM == 398
                && GLOBAL_DIM == 182
                && SLOT_DIM == 24
                && SLOT_INTACT_OFFSET == 12
                && OFFER_DIM == 48
                && OFFER_PRESENT_OFFSET == 0
                && pukey_sim::NUM_ACTIONS == 48
                && NUM_VALUE_BINS == 65
                && ENTITY_DIM == 64
                && TRUNK_IN_DIM == 502
                && HIDDEN_DIM == 256
                && MOE_TOTAL_DIM == 512
                && MOE_EXPERT_DIM == 64,
            "pukey-cuda kernels.cu layout constants must match pukey-sim / model.rs"
        );
        let b = obs.size()[0];
        let global = obs.narrow(1, 0, GLOBAL_DIM as i64).contiguous();
        let slots = obs
            .narrow(1, GLOBAL_DIM as i64, (3 * SLOT_DIM) as i64)
            .reshape([b * 3, SLOT_DIM as i64]);
        let offers = obs
            .narrow(
                1,
                (GLOBAL_DIM + 3 * SLOT_DIM) as i64,
                (3 * OFFER_DIM) as i64,
            )
            .reshape([b * 3, OFFER_DIM as i64]);

        let tok_g = self.global_enc.forward(&global);
        let tok_s = self.slot_enc.forward(&slots);
        let tok_o = self.offer_enc.forward(&offers);
        let (tokens, tok_valid) = pukey_cuda::fused_build_tokens(obs, &tok_g, &tok_s, &tok_o);

        let xn = self.attn_ln.forward(&tokens);
        let qkv = self
            .attn_qkv
            .forward(&xn.view([b * 7, ENTITY_DIM]))
            .view([b, 7, 3 * ENTITY_DIM]);
        let ctx = pukey_cuda::fused_attn7(&qkv, &tok_valid);
        let attn_out = self
            .attn_out
            .forward(&ctx.view([b * 7, ENTITY_DIM]))
            .view([b, 7, ENTITY_DIM]);
        let tokens = pukey_cuda::fused_residual_mask(&tokens, &attn_out, &tok_valid);

        let ffn_in = self.tok_ffn_ln.forward(&tokens).view([b * 7, ENTITY_DIM]);
        let ffn_h = self.tok_ffn1.forward(&ffn_in).silu();
        let ffn_out = self.tok_ffn2.forward(&ffn_h).view([b, 7, ENTITY_DIM]);
        let tokens = pukey_cuda::fused_residual_mask(&tokens, &ffn_out, &tok_valid);

        let cat = pukey_cuda::fused_entity_pool_cat(obs, &tokens, &tok_valid);
        let h0 = self.in_proj.forward(&cat);

        let xn1 = self.moe1.ln.forward(&h0);
        let comb1 = pukey_cuda::fused_moe_gate_silu(
            &self.moe1.router.forward(&xn1),
            &self.moe1.fc1.forward(&xn1),
        );
        let h1 = &h0 + self.moe1.fc2.forward(&comb1);

        let xn2 = self.moe2.ln.forward(&h1);
        let comb2 = pukey_cuda::fused_moe_gate_silu(
            &self.moe2.router.forward(&xn2),
            &self.moe2.fc1.forward(&xn2),
        );
        let h2 = &h1 + self.moe2.fc2.forward(&comb2);

        let h = self.final_ln.forward(&h2);
        let slot_toks = tokens.narrow(1, 1, 3);
        let offer_toks = tokens.narrow(1, 4, 3);
        (h, slot_toks, offer_toks)
    }
}

/// Split Actor/Critic Network with 7-Token Masked Entity Attention, Hierarchical Factorized
/// Policy Heads, and an Inner/Outer Critic (HL-Gauss `v_rounds` + `v_round` + `p_clear` + `p_nd`).
#[derive(Debug)]
pub struct PolicyValueNet {
    pub actor_vs: nn::VarStore,
    pub critic_vs: nn::VarStore,
    pub(crate) actor_trunk: EquivariantTrunk,
    pub(crate) actor_board: nn::Linear,
    pub(crate) actor_trick_family: nn::Linear,
    pub(crate) actor_slot_fc1: nn::Linear,
    pub(crate) actor_slot_fc2: nn::Linear,
    pub(crate) actor_discard: nn::Linear,
    pub(crate) actor_fam_rule: nn::Linear,
    pub(crate) actor_shop_decision: nn::Linear,
    pub(crate) actor_offer_fc1: nn::Linear,
    pub(crate) actor_offer_fc2: nn::Linear,
    pub(crate) critic_trunk: EquivariantTrunk,
    pub(crate) value_fc1: nn::Linear,
    pub(crate) value_fc2: nn::Linear,
    pub(crate) survival_fc1: nn::Linear,
    pub(crate) survival_fc2: nn::Linear,
    bin_centers: Tensor,
}

impl PolicyValueNet {
    pub fn new(device: Device) -> Self {
        let actor_vs = nn::VarStore::new(device);
        let critic_vs = nn::VarStore::new(device);
        let ar = actor_vs.root() / "actor";
        let cr = critic_vs.root() / "critic";
        let ent_in = HIDDEN_DIM + ENTITY_DIM;

        Self {
            actor_trunk: EquivariantTrunk::new(&(&ar / "trunk")),
            actor_board: ortho_linear(&(&ar / "board"), HIDDEN_DIM, 2, 0.01),
            actor_trick_family: ortho_linear(&(&ar / "trick_family"), HIDDEN_DIM, 12, 0.01),
            actor_slot_fc1: ortho_linear(&(&ar / "slot_fc1"), ent_in, ENTITY_HEAD_HIDDEN, SQRT_2),
            actor_slot_fc2: ortho_linear(&(&ar / "slot_fc2"), ENTITY_HEAD_HIDDEN, 6, 0.01),
            actor_discard: ortho_linear(&(&ar / "discard"), HIDDEN_DIM, 15, 0.01),
            actor_fam_rule: ortho_linear(&(&ar / "fam_rule"), HIDDEN_DIM, 2, 0.01),
            actor_shop_decision: ortho_linear(&(&ar / "shop_decision"), HIDDEN_DIM, 2, 0.01),
            actor_offer_fc1: ortho_linear(&(&ar / "offer_fc1"), ent_in, ENTITY_HEAD_HIDDEN, SQRT_2),
            actor_offer_fc2: ortho_linear(&(&ar / "offer_fc2"), ENTITY_HEAD_HIDDEN, 1, 0.01),
            critic_trunk: EquivariantTrunk::new(&(&cr / "trunk")),
            value_fc1: ortho_linear(&(&cr / "value_fc1"), HIDDEN_DIM, CRITIC_HEAD_HIDDEN, SQRT_2),
            value_fc2: ortho_linear(
                &(&cr / "value_fc2"),
                CRITIC_HEAD_HIDDEN,
                NUM_VALUE_BINS,
                0.01,
            ),
            survival_fc1: ortho_linear(
                &(&cr / "survival_fc1"),
                HIDDEN_DIM,
                CRITIC_HEAD_HIDDEN,
                SQRT_2,
            ),
            survival_fc2: ortho_linear(&(&cr / "survival_fc2"), CRITIC_HEAD_HIDDEN, 3, 0.01),
            bin_centers: make_value_bin_centers(device),
            actor_vs,
            critic_vs,
        }
    }

    pub fn device(&self) -> Device {
        self.actor_vs.device()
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
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, path)
            .with_context(|| format!("Failed saving model checkpoint to {}", path.display()))
    }

    pub fn load(&mut self, path: &Path) -> Result<()> {
        let loaded: HashMap<String, Tensor> = Tensor::load_multi_with_device(path, Device::Cpu)
            .with_context(|| format!("Failed loading model checkpoint from {}", path.display()))?
            .into_iter()
            .collect();
        for vs in [&mut self.actor_vs, &mut self.critic_vs] {
            let dev = vs.device();
            let mut vars = vs.variables_.lock().unwrap();
            for (name, var) in vars.named_variables.iter_mut() {
                let src = loaded.get(name).with_context(|| {
                    format!("Missing tensor '{name}' in checkpoint {}", path.display())
                })?;
                tch::no_grad(|| {
                    var.set_data(&var.to_kind(src.kind()));
                    var.f_copy_(&src.to_device(dev))
                })
                .with_context(|| {
                    format!("Failed copying tensor '{name}' from {}", path.display())
                })?;
            }
        }
        Ok(())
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

    /// Factorized hierarchical actor log-probabilities `[B, 48]`.
    pub fn forward_actor(&self, obs: &Tensor, mask_bool: &Tensor) -> Tensor {
        let b = obs.size()[0];
        let (global, slots, offers) = Self::split_obs(obs);
        let (h_a, slot_toks, offer_toks) = self.actor_trunk.forward(&global, &slots, &offers);

        // 1. BoardReroll (0..2)
        let lp_board =
            masked_log_softmax(&self.actor_board.forward(&h_a), &mask_bool.narrow(1, 0, 2));

        // Nonlinear context-conditioned slot logits shared between TrickPhase (0..5) and SelectGlass (5).
        // Project `h_a` once (`[B, 256] -> [B, 64]`) and broadcast-add to token projection (avoids
        // `[B, 3, 320]` expand+cat copy and cuts `h_a` matmul FLOPs 3x).
        let slot_wh = self.actor_slot_fc1.ws.narrow(1, 0, HIDDEN_DIM);
        let slot_wt = self.actor_slot_fc1.ws.narrow(1, HIDDEN_DIM, ENTITY_DIM);
        let slot_h = (h_a
            .linear(&slot_wh, self.actor_slot_fc1.bs.as_ref())
            .unsqueeze(1)
            + slot_toks
                .reshape([b * 3, ENTITY_DIM])
                .linear::<Tensor>(&slot_wt, None)
                .view([b, 3, ENTITY_HEAD_HIDDEN]))
        .silu();
        let slot_all = linear_3d(&self.actor_slot_fc2, &slot_h).transpose(1, 2);

        // 2. TrickPhase (2..24): log P(family) + log P(slot | family)
        let trick_slot_logits = slot_all.narrow(1, 0, 5);
        let mask_trick_global = mask_bool.narrow(1, 2, 7);
        let mask_trick_slots = mask_bool.narrow(1, 9, 15).view([b, 5, 3]);
        let mask_slot_fam = mask_trick_slots.any_dim(2, false);
        let fam_mask = Tensor::cat(&[&mask_trick_global, &mask_slot_fam], 1);
        let fam_lp = masked_log_softmax(&self.actor_trick_family.forward(&h_a), &fam_mask);
        let within_slot_lp = masked_log_softmax(&trick_slot_logits, &mask_trick_slots);
        let slot_joint_lp =
            (fam_lp.narrow(1, 7, 5).unsqueeze(-1) + within_slot_lp).reshape([b, 15]);

        // 3. SelectGlass (24..27)
        let sg_logits = slot_all.select(1, 5);
        let lp_sg = masked_log_softmax(&sg_logits, &mask_bool.narrow(1, 24, 3));

        // 4. DiscardExcess (27..42)
        let lp_disc = masked_log_softmax(
            &self.actor_discard.forward(&h_a),
            &mask_bool.narrow(1, 27, 15),
        );

        // 5. FamRuleSuggest (42..44)
        let lp_fam = masked_log_softmax(
            &self.actor_fam_rule.forward(&h_a),
            &mask_bool.narrow(1, 42, 2),
        );

        // 6. SoulShop (44..48): log P(Buy/Leave) + log P(offer | Buy)
        let offer_wh = self.actor_offer_fc1.ws.narrow(1, 0, HIDDEN_DIM);
        let offer_wt = self.actor_offer_fc1.ws.narrow(1, HIDDEN_DIM, ENTITY_DIM);
        let offer_h = (h_a
            .linear(&offer_wh, self.actor_offer_fc1.bs.as_ref())
            .unsqueeze(1)
            + offer_toks
                .reshape([b * 3, ENTITY_DIM])
                .linear::<Tensor>(&offer_wt, None)
                .view([b, 3, ENTITY_HEAD_HIDDEN]))
        .silu();
        let offer_logits = linear_3d(&self.actor_offer_fc2, &offer_h).squeeze_dim(-1);
        let mask_offers = mask_bool.narrow(1, 44, 3);
        let any_buy = mask_offers.any_dim(1, true);
        let leave_ok = mask_bool.narrow(1, 47, 1);
        let shop_dec_mask = Tensor::cat(&[&any_buy, &leave_ok], 1);
        let shop_dec_lp =
            masked_log_softmax(&self.actor_shop_decision.forward(&h_a), &shop_dec_mask);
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

    /// Fused inference-only CUDA Actor forward writing `[B, 48]` log-probs directly into `out_lp`.
    /// Falls back to `forward_actor` when `nvcc` fused kernels are unavailable.
    pub fn forward_actor_fused_into(&self, obs: &Tensor, mask_bool: &Tensor, out_lp: &Tensor) {
        if !pukey_cuda::has_fused_kernels() {
            let lp = self.forward_actor(obs, mask_bool);
            out_lp.shallow_clone().copy_(&lp);
            return;
        }
        let b = obs.size()[0];
        let (h_a, slot_toks, offer_toks) = self.actor_trunk.forward_fused(obs);

        let raw_b = self.actor_board.forward(&h_a);
        let raw_tf = self.actor_trick_family.forward(&h_a);
        let raw_disc = self.actor_discard.forward(&h_a);
        let raw_fr = self.actor_fam_rule.forward(&h_a);
        let raw_sd = self.actor_shop_decision.forward(&h_a);

        let slot_wh = self.actor_slot_fc1.ws.narrow(1, 0, HIDDEN_DIM);
        let slot_wt = self.actor_slot_fc1.ws.narrow(1, HIDDEN_DIM, ENTITY_DIM);
        let slot_h = (h_a
            .linear(&slot_wh, self.actor_slot_fc1.bs.as_ref())
            .unsqueeze(1)
            + slot_toks
                .reshape([b * 3, ENTITY_DIM])
                .linear::<Tensor>(&slot_wt, None)
                .view([b, 3, ENTITY_HEAD_HIDDEN]))
        .silu();
        let raw_slot = self
            .actor_slot_fc2
            .forward(&slot_h.view([b * 3, ENTITY_HEAD_HIDDEN]));

        let offer_wh = self.actor_offer_fc1.ws.narrow(1, 0, HIDDEN_DIM);
        let offer_wt = self.actor_offer_fc1.ws.narrow(1, HIDDEN_DIM, ENTITY_DIM);
        let offer_h = (h_a
            .linear(&offer_wh, self.actor_offer_fc1.bs.as_ref())
            .unsqueeze(1)
            + offer_toks
                .reshape([b * 3, ENTITY_DIM])
                .linear::<Tensor>(&offer_wt, None)
                .view([b, 3, ENTITY_HEAD_HIDDEN]))
        .silu();
        let raw_off = self
            .actor_offer_fc2
            .forward(&offer_h.view([b * 3, ENTITY_HEAD_HIDDEN]));

        pukey_cuda::fused_actor_heads_lsm(
            &raw_b, &raw_tf, &raw_slot, &raw_disc, &raw_fr, &raw_sd, &raw_off, mask_bool, out_lp,
        );
    }

    /// Fused inference-only CUDA Critic forward writing packed `[B, 4]`
    /// (`[v_rounds, v_round, p_clear, p_nd]`) directly into `out_crit`.
    /// Falls back to `forward_critic` when fused kernels are unavailable.
    pub fn forward_critic_fused_into(&self, obs: &Tensor, out_crit: &Tensor) {
        if !pukey_cuda::has_fused_kernels() {
            let (_, v, rl, cl, nl) = self.forward_critic(obs);
            let packed = Tensor::stack(&[&v, &rl.sigmoid(), &cl.sigmoid(), &nl.sigmoid()], -1);
            out_crit.shallow_clone().copy_(&packed);
            return;
        }
        let (h_c, _, _) = self.critic_trunk.forward_fused(obs);
        let value_logits = self.value_fc2.forward(&self.value_fc1.forward(&h_c).silu());
        let surv_logits = self
            .survival_fc2
            .forward(&self.survival_fc1.forward(&h_c).silu());
        pukey_cuda::fused_critic_pack(&value_logits, &self.bin_centers, &surv_logits, out_crit);
    }

    /// Training-oriented Critic forward returning `(value_logits: [B, 65], round_logits: [B], clear_logits: [B], nd_logits: [B])`
    /// without computing the unused `softmax + matmul` expectation `v_rounds`.
    pub fn forward_critic_logits(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor, Tensor) {
        let (global, slots, offers) = Self::split_obs(obs);
        let (h_c, _, _) = self.critic_trunk.forward(&global, &slots, &offers);
        let value_logits = self.value_fc2.forward(&self.value_fc1.forward(&h_c).silu());
        let surv_logits = self
            .survival_fc2
            .forward(&self.survival_fc1.forward(&h_c).silu());
        let round_logits = surv_logits.select(1, 0);
        let clear_logits = surv_logits.select(1, 1);
        let nd_logits = surv_logits.select(1, 2);
        (value_logits, round_logits, clear_logits, nd_logits)
    }

    /// Returns `(value_logits: [B, 65], v_rounds: [B], round_logits: [B], clear_logits: [B], nd_logits: [B])`.
    /// - `v_rounds`: expected remaining rounds cleared (`[0, 99]`, undiscounted `gamma = 1.0`)
    /// - `round_logits`: logit of 1-round win * turn-speed (`0.995^rem_turns`, resets each round)
    /// - `clear_logits`: logit of `P(eventually clear Round 99)`
    /// - `nd_logits`: logit of `P(clear Round 99 with zero further busts from this state)`
    pub fn forward_critic(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        let (value_logits, round_logits, clear_logits, nd_logits) = self.forward_critic_logits(obs);
        let values = value_logits
            .softmax(-1, Kind::Float)
            .matmul(&self.bin_centers);
        (value_logits, values, round_logits, clear_logits, nd_logits)
    }

    /// Returns `(log_probs: [B, 48], value_logits: [B, 65], v_rounds: [B], round_logits: [B], clear_logits: [B], nd_logits: [B])`.
    pub fn forward_all(
        &self,
        obs: &Tensor,
        mask_bool: &Tensor,
    ) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        let log_probs = self.forward_actor(obs, mask_bool);
        let (value_logits, values, round_logits, clear_logits, nd_logits) =
            self.forward_critic(obs);
        (
            log_probs,
            value_logits,
            values,
            round_logits,
            clear_logits,
            nd_logits,
        )
    }

    /// Batched `tch` inference helper under `tch::no_grad`.
    /// Returns `(log_probs_flat, v_rounds, round_probs, clear_probs, nd_probs)`.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub fn infer_batch_full(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        use pukey_sim::{NUM_ACTIONS, OBS_DIM};
        if batch == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let dev = self.device();
        tch::no_grad(|| {
            let obs_t = Tensor::from_slice(obs_flat)
                .view([batch as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(mask_flat)
                .view([batch as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let (lp, _, v, rnd_l, clr_l, nd_l) = self.forward_all(&obs_t, &mask_t);
            let rnd_p = rnd_l.sigmoid();
            let clr_p = clr_l.sigmoid();
            let nd_p = nd_l.sigmoid();
            let lp_cpu = lp.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let v_cpu = v.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let rp_cpu = rnd_p.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let cp_cpu = clr_p.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let np_cpu = nd_p.to_device(Device::Cpu).flatten(0, -1).contiguous();
            (
                Vec::<f32>::try_from(&lp_cpu).expect("log_probs to Vec<f32>"),
                Vec::<f32>::try_from(&v_cpu).expect("values to Vec<f32>"),
                Vec::<f32>::try_from(&rp_cpu).expect("round_probs to Vec<f32>"),
                Vec::<f32>::try_from(&cp_cpu).expect("clear_probs to Vec<f32>"),
                Vec::<f32>::try_from(&np_cpu).expect("nd_probs to Vec<f32>"),
            )
        })
    }
}

fn linear_from_tch(l: &nn::Linear) -> LinearW {
    let size = l.ws.size();
    assert_eq!(size.len(), 2);
    let out_dim = size[0] as usize;
    let in_dim = size[1] as usize;
    let (w, b) = tch::no_grad(|| {
        let w_cpu = l.ws.to_device(Device::Cpu).contiguous().flatten(0, -1);
        let w = Vec::<f32>::try_from(&w_cpu).expect("linear weight to Vec<f32>");
        let b = if let Some(bias) = &l.bs {
            let b_cpu = bias.to_device(Device::Cpu).contiguous().flatten(0, -1);
            Vec::<f32>::try_from(&b_cpu).expect("linear bias to Vec<f32>")
        } else {
            vec![0.0; out_dim]
        };
        (w, b)
    });
    LinearW::new(in_dim, out_dim, w, b).expect("valid tch linear shapes")
}

fn ln_from_tch(ln: &nn::LayerNorm) -> LayerNormW {
    let dim = ln.normalized_shape[0] as usize;
    let (w, b) = tch::no_grad(|| {
        let w = if let Some(ws) = &ln.ws {
            let c = ws.to_device(Device::Cpu).contiguous().flatten(0, -1);
            Vec::<f32>::try_from(&c).expect("ln weight to Vec<f32>")
        } else {
            vec![1.0; dim]
        };
        let b = if let Some(bs) = &ln.bs {
            let c = bs.to_device(Device::Cpu).contiguous().flatten(0, -1);
            Vec::<f32>::try_from(&c).expect("ln bias to Vec<f32>")
        } else {
            vec![0.0; dim]
        };
        (w, b)
    });
    LayerNormW::new(dim, w, b).expect("valid tch layernorm shapes")
}

fn moe_from_tch(m: &MoeResBlock) -> CpuMoeBlock {
    CpuMoeBlock::new(
        ln_from_tch(&m.ln),
        linear_from_tch(&m.router),
        linear_from_tch(&m.fc1),
        linear_from_tch(&m.fc2),
    )
    .expect("valid tch moe block")
}

fn trunk_from_tch(t: &EquivariantTrunk) -> CpuTrunk {
    CpuTrunk::new(
        linear_from_tch(&t.global_enc),
        linear_from_tch(&t.slot_enc),
        linear_from_tch(&t.offer_enc),
        ln_from_tch(&t.attn_ln),
        linear_from_tch(&t.attn_qkv),
        linear_from_tch(&t.attn_out),
        ln_from_tch(&t.tok_ffn_ln),
        linear_from_tch(&t.tok_ffn1),
        linear_from_tch(&t.tok_ffn2),
        linear_from_tch(&t.in_proj),
        moe_from_tch(&t.moe1),
        moe_from_tch(&t.moe2),
        ln_from_tch(&t.final_ln),
    )
    .expect("valid tch trunk")
}

/// Snapshots a `PolicyValueNet` (`tch::nn`) into a pure-Rust `CpuNet`.
pub fn cpu_net_from_model(net: &PolicyValueNet) -> CpuNet {
    CpuNet::from_parts(
        trunk_from_tch(&net.actor_trunk),
        linear_from_tch(&net.actor_board),
        linear_from_tch(&net.actor_trick_family),
        linear_from_tch(&net.actor_slot_fc1),
        linear_from_tch(&net.actor_slot_fc2),
        linear_from_tch(&net.actor_discard),
        linear_from_tch(&net.actor_fam_rule),
        linear_from_tch(&net.actor_shop_decision),
        linear_from_tch(&net.actor_offer_fc1),
        linear_from_tch(&net.actor_offer_fc2),
        trunk_from_tch(&net.critic_trunk),
        linear_from_tch(&net.value_fc1),
        linear_from_tch(&net.value_fc2),
        linear_from_tch(&net.survival_fc1),
        linear_from_tch(&net.survival_fc2),
    )
    .expect("valid PolicyValueNet shapes")
}
