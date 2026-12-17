use anyhow::{Context, Result};
use pukey_engine::cpu_infer::{CpuMoeBlock, CpuNet, CpuTrunk, LayerNormW, LinearW};
pub use pukey_engine::{
    BIN_WIDTH, HL_GAUSS_SIGMA, ModelArch, NUM_VALUE_BINS, VALUE_MAX, VALUE_MIN,
    select_greedy_action,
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
/// always-on `hidden_dim` shared path fused with `moe_experts` x `moe_expert_dim`-dim
/// continuous L2-normalized softmax specialists (`moe_total_dim`), guaranteeing full
/// shared tactical transfer with zero auxiliary-loss conflict.
#[derive(Debug)]
pub(crate) struct MoeResBlock {
    pub(crate) arch: ModelArch,
    pub(crate) ln: nn::LayerNorm,
    pub(crate) router: nn::Linear,
    pub(crate) fc1: nn::Linear,
    pub(crate) fc2: nn::Linear,
}

impl MoeResBlock {
    fn new(p: &nn::Path, arch: ModelArch, out_gain: f64) -> Self {
        let hd = arch.hidden_dim;
        let n_exp = arch.moe_experts;
        let exp_d = arch.moe_expert_dim;
        let moe_tot = arch.moe_total_dim();

        // Fused `fc1: hidden_dim -> moe_total_dim` = `[shared; experts]`, independently orthogonalized.
        let mut fc1_blocks = Vec::with_capacity(1 + n_exp as usize);
        fc1_blocks.push(nn::init(
            nn::Init::Orthogonal { gain: SQRT_2 },
            &[hd, hd],
            Device::Cpu,
        ));
        for _ in 0..n_exp {
            fc1_blocks.push(nn::init(
                nn::Init::Orthogonal { gain: SQRT_2 },
                &[exp_d, hd],
                Device::Cpu,
            ));
        }
        let fc1_w_cpu = Tensor::cat(&fc1_blocks, 0);
        let fc1_p = p / "fc1";
        let fc1 = nn::Linear {
            ws: fc1_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &fc1_w_cpu.to_device(fc1_p.device())),
            bs: Some(
                fc1_p
                    .set_group(GROUP_NO_DECAY)
                    .var("bias", &[moe_tot], nn::Init::Const(0.0)),
            ),
        };

        // Fused `fc2: moe_total_dim -> hidden_dim`: shared path matches Dense ResBlock (`out_gain = 0.5`);
        // each specialist starts at 0.25x residual amplitude (non-zero router grad from step 1).
        let spec_gain = 0.25 * out_gain * ((hd as f64) / (exp_d as f64)).sqrt();
        let mut fc2_blocks = Vec::with_capacity(1 + n_exp as usize);
        fc2_blocks.push(nn::init(
            nn::Init::Orthogonal { gain: out_gain },
            &[hd, hd],
            Device::Cpu,
        ));
        for _ in 0..n_exp {
            fc2_blocks.push(nn::init(
                nn::Init::Orthogonal { gain: spec_gain },
                &[hd, exp_d],
                Device::Cpu,
            ));
        }
        let fc2_w_cpu = Tensor::cat(&fc2_blocks, 1);
        let fc2_p = p / "fc2";
        let fc2 = nn::Linear {
            ws: fc2_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &fc2_w_cpu.to_device(fc2_p.device())),
            bs: Some(
                fc2_p
                    .set_group(GROUP_NO_DECAY)
                    .var("bias", &[hd], nn::Init::Const(0.0)),
            ),
        };
        Self {
            arch,
            ln: no_decay_ln(&(p / "ln"), hd),
            router: ortho_linear(&(p / "router"), hd, n_exp, 0.2),
            fc1,
            fc2,
        }
    }

    /// Returns `h_next: [B, hidden_dim]`.
    fn forward(&self, h: &Tensor) -> Tensor {
        let b = h.size()[0];
        let hd = self.arch.hidden_dim;
        let exp_d = self.arch.moe_expert_dim;
        let moe_tot = self.arch.moe_total_dim();
        let xn = self.ln.forward(h);
        let probs = self.router.forward(&xn).softmax(-1, Kind::Float);
        let l2 = (&probs * &probs)
            .sum_dim_intlist([-1].as_slice(), true, Kind::Float)
            .clamp_min(1.0e-12)
            .sqrt();
        let gates = &probs / l2;

        let act = self.fc1.forward(&xn).silu();
        let act_kind = act.kind();
        // Multiply `[B, moe_tot / exp_d, exp_d]` by `[B, moe_tot / exp_d, 1]` gates, avoiding
        // a full `[B, moe_tot]` tensor concatenation copy and keeping activations in `act_kind`.
        let gates_k = if gates.kind() == act_kind {
            gates
        } else {
            gates.to_kind(act_kind)
        };
        let shared_ones = Tensor::ones([b, hd / exp_d], (act_kind, act.device()));
        let full_gates = Tensor::cat(&[&shared_ones, &gates_k], 1).unsqueeze(-1);
        let combined = (act.view([b, moe_tot / exp_d, exp_d]) * full_gates).view([b, moe_tot]);
        h + self.fc2.forward(&combined)
    }
}

/// 7-Token Masked Pre-Norm Entity Attention + Token FFN + 2-Block Pre-Norm Soft MoE Trunk.
#[derive(Debug)]
pub(crate) struct EquivariantTrunk {
    pub(crate) arch: ModelArch,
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
    fn new(p: &nn::Path, arch: ModelArch) -> Self {
        let ed = arch.entity_dim;
        let hd = arch.hidden_dim;
        let ffn_d = arch.token_ffn_dim;
        let res_tok_out_gain = 1.0 / SQRT_2;
        let res_trunk_out_gain = 0.5;
        Self {
            arch,
            global_enc: ortho_linear(&(p / "global_enc"), GLOBAL_DIM as i64, ed, 1.0),
            slot_enc: ortho_linear(&(p / "slot_enc"), SLOT_DIM as i64, ed, 1.0),
            offer_enc: ortho_linear(&(p / "offer_enc"), OFFER_DIM as i64, ed, 1.0),
            attn_ln: no_decay_ln(&(p / "attn_ln"), ed),
            attn_qkv: ortho_linear(&(p / "attn_qkv"), ed, 3 * ed, 1.0),
            attn_out: ortho_linear(&(p / "attn_out"), ed, ed, res_tok_out_gain),
            tok_ffn_ln: no_decay_ln(&(p / "tok_ffn_ln"), ed),
            tok_ffn1: ortho_linear(&(p / "tok_ffn1"), ed, ffn_d, SQRT_2),
            tok_ffn2: ortho_linear(&(p / "tok_ffn2"), ffn_d, ed, res_tok_out_gain),
            in_proj: ortho_linear(&(p / "in_proj"), arch.trunk_in_dim(), hd, 1.0),
            moe1: MoeResBlock::new(&(p / "moe1"), arch, res_trunk_out_gain),
            moe2: MoeResBlock::new(&(p / "moe2"), arch, res_trunk_out_gain),
            final_ln: no_decay_ln(&(p / "final_ln"), hd),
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
        let ed = self.arch.entity_dim;
        let heads = self.arch.attn_heads;
        let head_d = self.arch.head_dim();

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

        // Masked Pre-Norm Multi-Head Self-Attention.
        // Manual tiny-L=7 attention is 4-5x faster than PyTorch SDPA on RTX 4090 (18us vs 78us @ B=512).
        let xn = self.attn_ln.forward(&tokens);
        let qkv = linear_3d(&self.attn_qkv, &xn).view([b, 7, 3, heads, head_d]);
        let q = qkv.select(2, 0).transpose(1, 2);
        let k = qkv.select(2, 1).transpose(1, 2);
        let v = qkv.select(2, 2).transpose(1, 2);
        let scale = (head_d as f64).sqrt().recip();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
        let attn = scores
            .where_scalarother(&key_mask, NEG_MASK_VAL)
            .softmax(-1, Kind::Float)
            .to_kind(q.kind());
        let ctx = attn.matmul(&v).transpose(1, 2).reshape([b, 7, ed]);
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
                && NUM_VALUE_BINS == 65,
            "pukey-cuda kernels.cu layout constants must match pukey-sim / model.rs"
        );
        let b = obs.size()[0];
        let ed = self.arch.entity_dim;
        let hd = self.arch.hidden_dim;
        let exp_d = self.arch.moe_expert_dim;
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
            .forward(&xn.view([b * 7, ed]))
            .view([b, 7, 3 * ed]);
        let ctx = pukey_cuda::fused_attn7(&qkv, &tok_valid, self.arch.attn_heads);
        let attn_out = self
            .attn_out
            .forward(&ctx.view([b * 7, ed]))
            .view([b, 7, ed]);
        let tokens = pukey_cuda::fused_residual_mask(&tokens, &attn_out, &tok_valid);

        let ffn_in = self.tok_ffn_ln.forward(&tokens).view([b * 7, ed]);
        let ffn_h = self.tok_ffn1.forward(&ffn_in).silu();
        let ffn_out = self.tok_ffn2.forward(&ffn_h).view([b, 7, ed]);
        let tokens = pukey_cuda::fused_residual_mask(&tokens, &ffn_out, &tok_valid);

        let cat = pukey_cuda::fused_entity_pool_cat(obs, &tokens, &tok_valid);
        let h0 = self.in_proj.forward(&cat);

        let xn1 = self.moe1.ln.forward(&h0);
        let comb1 = pukey_cuda::fused_moe_gate_silu(
            &self.moe1.router.forward(&xn1),
            &self.moe1.fc1.forward(&xn1),
            hd,
            exp_d,
        );
        let h1 = &h0 + self.moe1.fc2.forward(&comb1);

        let xn2 = self.moe2.ln.forward(&h1);
        let comb2 = pukey_cuda::fused_moe_gate_silu(
            &self.moe2.router.forward(&xn2),
            &self.moe2.fc1.forward(&xn2),
            hd,
            exp_d,
        );
        let h2 = &h1 + self.moe2.fc2.forward(&comb2);

        let h = self.final_ln.forward(&h2);
        let slot_toks = tokens.narrow(1, 1, 3);
        let offer_toks = tokens.narrow(1, 4, 3);
        (h, slot_toks, offer_toks)
    }
}

const ARCH_TENSOR_NAME: &str = "__arch__";

fn load_checkpoint_map(path: &Path) -> Result<HashMap<String, Tensor>> {
    Ok(Tensor::load_multi_with_device(path, Device::Cpu)
        .with_context(|| format!("Failed loading model checkpoint from {}", path.display()))?
        .into_iter()
        .collect())
}

fn detect_arch_from_map(loaded: &HashMap<String, Tensor>, path: &Path) -> Result<ModelArch> {
    if let Some(arch_t) = loaded.get(ARCH_TENSOR_NAME) {
        let sz = arch_t.size();
        if sz != [8] {
            anyhow::bail!(
                "Invalid '{ARCH_TENSOR_NAME}' shape {sz:?} in checkpoint {} (expected [8])",
                path.display()
            );
        }
        let vals = Vec::<i64>::try_from(&arch_t.to_kind(Kind::Int64)).with_context(|| {
            format!(
                "Failed reading '{ARCH_TENSOR_NAME}' values from {}",
                path.display()
            )
        })?;
        let arch = ModelArch {
            hidden_dim: vals[0],
            entity_dim: vals[1],
            attn_heads: vals[2],
            token_ffn_dim: vals[3],
            entity_head_hidden: vals[4],
            critic_head_hidden: vals[5],
            moe_experts: vals[6],
            moe_expert_dim: vals[7],
        };
        arch.validate().with_context(|| {
            format!(
                "Invalid '{ARCH_TENSOR_NAME}' metadata in {}",
                path.display()
            )
        })?;
        return Ok(arch);
    }

    let dim0 = |name: &str| -> Result<i64> {
        let t = loaded.get(name).with_context(|| {
            format!(
                "Missing tensor '{name}' while detecting architecture of {}",
                path.display()
            )
        })?;
        let sz = t.size();
        if sz.len() != 2 {
            anyhow::bail!(
                "Expected 2D weight '{name}' in {}, got shape {sz:?}",
                path.display()
            );
        }
        Ok(sz[0])
    };

    let hidden_dim = dim0("actor.trunk.in_proj.weight")?;
    let entity_dim = dim0("actor.trunk.global_enc.weight")?;
    let token_ffn_dim = dim0("actor.trunk.tok_ffn1.weight")?;
    let entity_head_hidden = dim0("actor.slot_fc1.weight")?;
    let critic_head_hidden = dim0("critic.value_fc1.weight")?;
    let moe_experts = dim0("actor.trunk.moe1.router.weight")?;
    let moe_total_dim = dim0("actor.trunk.moe1.fc1.weight")?;
    let spec_total = moe_total_dim - hidden_dim;
    if moe_experts <= 0 || spec_total <= 0 || spec_total % moe_experts != 0 {
        anyhow::bail!(
            "Cannot infer moe_expert_dim in {}: hidden_dim={hidden_dim}, moe_experts={moe_experts}, moe_total_dim={moe_total_dim}",
            path.display()
        );
    }
    let moe_expert_dim = spec_total / moe_experts;
    let attn_heads = match entity_dim {
        64 => 4,
        128 => 8,
        other => anyhow::bail!(
            "Cannot infer attn_heads for legacy checkpoint {} with entity_dim={other} (missing '{ARCH_TENSOR_NAME}')",
            path.display()
        ),
    };
    let arch = ModelArch {
        hidden_dim,
        entity_dim,
        attn_heads,
        token_ffn_dim,
        entity_head_hidden,
        critic_head_hidden,
        moe_experts,
        moe_expert_dim,
    };
    arch.validate()
        .with_context(|| format!("Inferred invalid ModelArch from {}", path.display()))?;
    Ok(arch)
}

#[inline]
fn project_entity_head(
    fc1: &nn::Linear,
    h: &Tensor,
    toks: &Tensor,
    b: i64,
    arch: ModelArch,
) -> Tensor {
    let wh = fc1.ws.narrow(1, 0, arch.hidden_dim);
    let wt = fc1.ws.narrow(1, arch.hidden_dim, arch.entity_dim);
    (h.linear(&wh, fc1.bs.as_ref()).unsqueeze(1)
        + toks
            .reshape([b * 3, arch.entity_dim])
            .linear::<Tensor>(&wt, None)
            .view([b, 3, arch.entity_head_hidden]))
    .silu()
}

/// Split Actor/Critic Network with 7-Token Masked Entity Attention, Hierarchical Factorized
/// Policy Heads, and an Inner/Outer Critic (HL-Gauss `v_rounds` + `v_round` + `p_clear` + `p_nd`).
#[derive(Debug)]
pub struct PolicyValueNet {
    pub arch: ModelArch,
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
    #[allow(dead_code)]
    pub fn new(device: Device) -> Self {
        Self::new_with_arch(device, ModelArch::STUDENT_256)
    }

    pub fn new_with_arch(device: Device, arch: ModelArch) -> Self {
        arch.validate().expect("invalid ModelArch");
        let hd = arch.hidden_dim;
        let ed = arch.entity_dim;
        let eh = arch.entity_head_hidden;
        let ch = arch.critic_head_hidden;
        let ent_in = hd + ed;

        let actor_vs = nn::VarStore::new(device);
        let critic_vs = nn::VarStore::new(device);
        let ar = actor_vs.root() / "actor";
        let cr = critic_vs.root() / "critic";

        Self {
            arch,
            actor_trunk: EquivariantTrunk::new(&(&ar / "trunk"), arch),
            actor_board: ortho_linear(&(&ar / "board"), hd, 2, 0.01),
            actor_trick_family: ortho_linear(&(&ar / "trick_family"), hd, 12, 0.01),
            actor_slot_fc1: ortho_linear(&(&ar / "slot_fc1"), ent_in, eh, SQRT_2),
            actor_slot_fc2: ortho_linear(&(&ar / "slot_fc2"), eh, 6, 0.01),
            actor_discard: ortho_linear(&(&ar / "discard"), hd, 15, 0.01),
            actor_fam_rule: ortho_linear(&(&ar / "fam_rule"), hd, 2, 0.01),
            actor_shop_decision: ortho_linear(&(&ar / "shop_decision"), hd, 2, 0.01),
            actor_offer_fc1: ortho_linear(&(&ar / "offer_fc1"), ent_in, eh, SQRT_2),
            actor_offer_fc2: ortho_linear(&(&ar / "offer_fc2"), eh, 1, 0.01),
            critic_trunk: EquivariantTrunk::new(&(&cr / "trunk"), arch),
            value_fc1: ortho_linear(&(&cr / "value_fc1"), hd, ch, SQRT_2),
            value_fc2: ortho_linear(&(&cr / "value_fc2"), ch, NUM_VALUE_BINS, 0.01),
            survival_fc1: ortho_linear(&(&cr / "survival_fc1"), hd, ch, SQRT_2),
            survival_fc2: ortho_linear(&(&cr / "survival_fc2"), ch, 3, 0.01),
            bin_centers: make_value_bin_centers(device),
            actor_vs,
            critic_vs,
        }
    }

    pub fn device(&self) -> Device {
        self.actor_vs.device()
    }

    #[allow(dead_code)]
    pub fn detect_checkpoint_arch(path: &Path) -> Result<ModelArch> {
        let loaded = load_checkpoint_map(path)?;
        detect_arch_from_map(&loaded, path)
    }

    pub fn load_auto(path: &Path, device: Device) -> Result<Self> {
        let loaded = load_checkpoint_map(path)?;
        let arch = detect_arch_from_map(&loaded, path)?;
        let mut net = Self::new_with_arch(device, arch);
        net.load_from_map(&loaded, path)?;
        Ok(net)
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
        let arch_vals = [
            self.arch.hidden_dim,
            self.arch.entity_dim,
            self.arch.attn_heads,
            self.arch.token_ffn_dim,
            self.arch.entity_head_hidden,
            self.arch.critic_head_hidden,
            self.arch.moe_experts,
            self.arch.moe_expert_dim,
        ];
        owned.push((ARCH_TENSOR_NAME.to_string(), Tensor::from_slice(&arch_vals)));
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, path)
            .with_context(|| format!("Failed saving model checkpoint to {}", path.display()))
    }

    fn load_from_map(&mut self, loaded: &HashMap<String, Tensor>, path: &Path) -> Result<()> {
        let ckpt_arch = detect_arch_from_map(loaded, path)?;
        if ckpt_arch != self.arch {
            anyhow::bail!(
                "Checkpoint {} architecture mismatch: checkpoint has {:?}, network expects {:?}",
                path.display(),
                ckpt_arch,
                self.arch
            );
        }
        for vs in [&mut self.actor_vs, &mut self.critic_vs] {
            let dev = vs.device();
            let mut vars = vs.variables_.lock().unwrap();
            for (name, var) in vars.named_variables.iter_mut() {
                let src = loaded.get(name).with_context(|| {
                    format!("Missing tensor '{name}' in checkpoint {}", path.display())
                })?;
                if src.size() != var.size() {
                    anyhow::bail!(
                        "Shape mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                        path.display(),
                        src.size(),
                        var.size()
                    );
                }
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

    pub fn load(&mut self, path: &Path) -> Result<()> {
        let loaded = load_checkpoint_map(path)?;
        self.load_from_map(&loaded, path)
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
        // Project `h_a` once and broadcast-add to token projection (avoids `[B, 3, hidden+entity]`
        // expand+cat copy and cuts `h_a` matmul FLOPs 3x).
        let slot_h = project_entity_head(&self.actor_slot_fc1, &h_a, &slot_toks, b, self.arch);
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
        let offer_h = project_entity_head(&self.actor_offer_fc1, &h_a, &offer_toks, b, self.arch);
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

        let slot_h = project_entity_head(&self.actor_slot_fc1, &h_a, &slot_toks, b, self.arch);
        let raw_slot = self
            .actor_slot_fc2
            .forward(&slot_h.view([b * 3, self.arch.entity_head_hidden]));

        let offer_h = project_entity_head(&self.actor_offer_fc1, &h_a, &offer_toks, b, self.arch);
        let raw_off = self
            .actor_offer_fc2
            .forward(&offer_h.view([b * 3, self.arch.entity_head_hidden]));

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
        m.arch,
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
        t.arch,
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
        net.arch,
    )
    .expect("valid PolicyValueNet shapes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::{NUM_ACTIONS, OBS_DIM, action::Action};

    #[test]
    fn teacher_512_forward_shapes_finite_and_fused_fallback() {
        tch::manual_seed(101);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::TEACHER_512);
        assert_eq!(net.arch, ModelArch::TEACHER_512);

        let obs = Tensor::randn([4, OBS_DIM as i64], (Kind::Float, Device::Cpu));
        let mut mask_raw = [false; 4 * NUM_ACTIONS];
        mask_raw[0] = true;
        mask_raw[1] = true;
        mask_raw[NUM_ACTIONS + 2] = true;
        mask_raw[NUM_ACTIONS + 9] = true;
        mask_raw[2 * NUM_ACTIONS + Action::LeaveSoulShop.to_index()] = true;
        mask_raw[3 * NUM_ACTIONS + 24] = true;
        mask_raw[3 * NUM_ACTIONS + 25] = true;
        let mask_t = Tensor::from_slice(&mask_raw).view([4, NUM_ACTIONS as i64]);

        let (lp, v_logits, vals, rnd_l, clr_l, nd_l) =
            tch::no_grad(|| net.forward_all(&obs, &mask_t));
        assert_eq!(lp.size(), [4, NUM_ACTIONS as i64]);
        assert_eq!(v_logits.size(), [4, NUM_VALUE_BINS]);
        assert_eq!(vals.size(), [4]);
        assert_eq!(rnd_l.size(), [4]);
        assert_eq!(clr_l.size(), [4]);
        assert_eq!(nd_l.size(), [4]);
        for t in [&lp, &v_logits, &vals, &rnd_l, &clr_l, &nd_l] {
            assert!(bool::try_from(&t.isfinite().all()).unwrap());
        }
        let row_sums = Vec::<f32>::try_from(&lp.exp().sum_dim_intlist(
            [-1].as_slice(),
            false,
            Kind::Float,
        ))
        .unwrap();
        for s in row_sums {
            assert!((s - 1.0).abs() < 1e-5, "row prob sum={s}");
        }

        let out_lp = Tensor::zeros([4, NUM_ACTIONS as i64], (Kind::Float, Device::Cpu));
        let out_crit = Tensor::zeros([4, 4], (Kind::Float, Device::Cpu));
        tch::no_grad(|| {
            net.forward_actor_fused_into(&obs, &mask_t, &out_lp);
            net.forward_critic_fused_into(&obs, &out_crit);
        });
        assert!(f32::try_from(&(&lp - &out_lp).abs().max()).unwrap() < 1e-5);
        let expected_crit = Tensor::stack(
            &[&vals, &rnd_l.sigmoid(), &clr_l.sigmoid(), &nd_l.sigmoid()],
            -1,
        );
        assert!(f32::try_from(&(&expected_crit - &out_crit).abs().max()).unwrap() < 1e-5);
    }

    #[test]
    fn checkpoint_save_load_auto_and_legacy_shape_inference() {
        let tmp_dir = std::env::temp_dir().join("pukey_model_arch_roundtrip");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let assert_params_exact = |a: &PolicyValueNet, b: &PolicyValueNet| {
            let mut max_diff = 0.0f32;
            let a_vars: HashMap<String, Tensor> = a
                .actor_vs
                .variables()
                .into_iter()
                .chain(a.critic_vs.variables())
                .collect();
            let b_vars: HashMap<String, Tensor> = b
                .actor_vs
                .variables()
                .into_iter()
                .chain(b.critic_vs.variables())
                .collect();
            assert_eq!(a_vars.len(), b_vars.len());
            for (name, ta) in &a_vars {
                let tb = b_vars.get(name).expect("matching variable");
                let d = f32::try_from(&(ta - tb).abs().max()).unwrap();
                max_diff = max_diff.max(d);
            }
            assert_eq!(max_diff, 0.0, "expected exact parameter match");
        };

        let student_ckpt = tmp_dir.join("student.ot");
        let teacher_ckpt = tmp_dir.join("teacher.ot");

        for (tag, arch, ckpt_path) in [
            ("student", ModelArch::STUDENT_256, &student_ckpt),
            ("teacher", ModelArch::TEACHER_512, &teacher_ckpt),
        ] {
            tch::manual_seed(if tag == "student" { 201 } else { 202 });
            let net = PolicyValueNet::new_with_arch(Device::Cpu, arch);
            net.save(ckpt_path).unwrap();

            assert_eq!(
                PolicyValueNet::detect_checkpoint_arch(ckpt_path).unwrap(),
                arch
            );
            let loaded = PolicyValueNet::load_auto(ckpt_path, Device::Cpu).unwrap();
            assert_eq!(loaded.arch, arch);
            assert_params_exact(&net, &loaded);

            // Legacy checkpoint without `__arch__`: strip metadata and re-save.
            let legacy_path = tmp_dir.join(format!("{tag}_legacy.ot"));
            let mut map = Tensor::load_multi_with_device(ckpt_path, Device::Cpu).unwrap();
            assert!(map.iter().any(|(k, _)| k == ARCH_TENSOR_NAME));
            map.retain(|(k, _)| k != ARCH_TENSOR_NAME);
            let refs: Vec<(&str, &Tensor)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Tensor::save_multi(&refs, &legacy_path).unwrap();

            assert_eq!(
                PolicyValueNet::detect_checkpoint_arch(&legacy_path).unwrap(),
                arch
            );
            let loaded_legacy = PolicyValueNet::load_auto(&legacy_path, Device::Cpu).unwrap();
            assert_eq!(loaded_legacy.arch, arch);
            assert_params_exact(&net, &loaded_legacy);
        }

        let mut teacher_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::TEACHER_512);
        let err_t = teacher_net.load(&student_ckpt).unwrap_err().to_string();
        assert!(
            err_t.contains("architecture mismatch"),
            "unexpected error for teacher<-student: {err_t}"
        );

        let mut student_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let err_s = student_net.load(&teacher_ckpt).unwrap_err().to_string();
        assert!(
            err_s.contains("architecture mismatch"),
            "unexpected error for student<-teacher: {err_s}"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
