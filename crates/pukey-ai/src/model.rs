use anyhow::{Context, Result};
#[cfg(test)]
use pukey_engine::Val5;
use pukey_engine::cpu_infer::{CpuNet, CpuSwiGluBlock, CpuTrunk, LayerNormW, LinearW};
pub use pukey_engine::{ModelArch, select_greedy_action};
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

/// Numerically stable FP32 binary cross-entropy with logits (unreduced `[B]`),
/// using PyTorch's built-in `binary_cross_entropy_with_logits` so `z = 0` has exact gradient `0.5 - y`.
#[inline]
pub fn bce_with_logits_unreduced(logits: &Tensor, targets: &Tensor) -> Tensor {
    logits
        .to_kind(Kind::Float)
        .binary_cross_entropy_with_logits::<Tensor>(
            &targets.to_kind(Kind::Float),
            None,
            None,
            tch::Reduction::None,
        )
}

/// Maps raw critic logits `[B, 5]` (`[z_c, z_n, z_r, z_w, z_t]`) in FP32 to packed physical
/// `Val5 = [C, N, R, W, M]` with exact structural bounds `0 <= N <= C <= 1`, `N <= W <= 1`,
/// `0 <= R <= 1`, `M >= 0`.
pub fn pack_val5_tensor(logits: &Tensor) -> Tensor {
    let z = logits.to_kind(Kind::Float);
    let c = z.select(1, 0).sigmoid();
    let n = &c * z.select(1, 1).sigmoid();
    let r = z.select(1, 2).sigmoid();
    let w = &n + (1.0 - &n) * z.select(1, 3).sigmoid();
    let m = &w * z.select(1, 4).softplus();
    Tensor::stack(&[&c, &n, &r, &w, &m], -1)
}

/// Pre-Norm Dense SwiGLU Residual Block (`hidden_dim -> 2 * ffn_dim -> hidden_dim`).
#[derive(Debug)]
pub(crate) struct SwiGluResBlock {
    arch: ModelArch,
    pub(crate) ln: nn::LayerNorm,
    pub(crate) gate_up: nn::Linear,
    pub(crate) down: nn::Linear,
}

impl SwiGluResBlock {
    fn new(p: &nn::Path, arch: ModelArch, out_gain: f64) -> Self {
        let hd = arch.hidden_dim;
        let fd = arch.ffn_dim;
        // Fused `gate_up: hidden_dim -> 2 * ffn_dim`, independently orthogonalized.
        let gate_w = nn::init(
            nn::Init::Orthogonal { gain: SQRT_2 },
            &[fd, hd],
            Device::Cpu,
        );
        let up_w = nn::init(
            nn::Init::Orthogonal { gain: SQRT_2 },
            &[fd, hd],
            Device::Cpu,
        );
        let gu_w_cpu = Tensor::cat(&[&gate_w, &up_w], 0);
        let gu_p = p / "gate_up";
        let gate_up = nn::Linear {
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
            ln: no_decay_ln(&(p / "ln"), hd),
            gate_up,
            down: ortho_linear(&(p / "down"), fd, hd, out_gain),
        }
    }

    /// Returns `h_next: [B, hidden_dim]`.
    fn forward(&self, h: &Tensor) -> Tensor {
        let fd = self.arch.ffn_dim;
        let xn = self.ln.forward(h);
        let gu = self.gate_up.forward(&xn);
        let gate = gu.narrow(1, 0, fd);
        let up = gu.narrow(1, fd, fd);
        h + self.down.forward(&(gate.silu() * up))
    }
}

/// 7-Token Masked Pre-Norm Entity Attention (with per-head QK-Norm) + Token FFN + 2-Block Pre-Norm Dense SwiGLU Trunk.
#[derive(Debug)]
pub(crate) struct EquivariantTrunk {
    arch: ModelArch,
    pub(crate) global_enc: nn::Linear,
    pub(crate) slot_enc: nn::Linear,
    pub(crate) offer_enc: nn::Linear,
    pub(crate) attn_ln: nn::LayerNorm,
    pub(crate) attn_qkv: nn::Linear,
    pub(crate) attn_q_ln: nn::LayerNorm,
    pub(crate) attn_k_ln: nn::LayerNorm,
    pub(crate) attn_out: nn::Linear,
    pub(crate) tok_ffn_ln: nn::LayerNorm,
    pub(crate) tok_ffn1: nn::Linear,
    pub(crate) tok_ffn2: nn::Linear,
    pub(crate) in_proj: nn::Linear,
    pub(crate) ffn1: SwiGluResBlock,
    pub(crate) ffn2: SwiGluResBlock,
    pub(crate) final_ln: nn::LayerNorm,
}

impl EquivariantTrunk {
    #[inline]
    pub(crate) const fn arch(&self) -> ModelArch {
        self.arch
    }

    fn new(p: &nn::Path, arch: ModelArch) -> Self {
        let ed = arch.entity_dim;
        let hd = arch.hidden_dim;
        let head_d = arch.head_dim();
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
            attn_q_ln: no_decay_ln(&(p / "attn_q_ln"), head_d),
            attn_k_ln: no_decay_ln(&(p / "attn_k_ln"), head_d),
            attn_out: ortho_linear(&(p / "attn_out"), ed, ed, res_tok_out_gain),
            tok_ffn_ln: no_decay_ln(&(p / "tok_ffn_ln"), ed),
            tok_ffn1: ortho_linear(&(p / "tok_ffn1"), ed, ffn_d, SQRT_2),
            tok_ffn2: ortho_linear(&(p / "tok_ffn2"), ffn_d, ed, res_tok_out_gain),
            in_proj: ortho_linear(&(p / "in_proj"), arch.trunk_in_dim(), hd, 1.0),
            ffn1: SwiGluResBlock::new(&(p / "ffn1"), arch, res_trunk_out_gain),
            ffn2: SwiGluResBlock::new(&(p / "ffn2"), arch, res_trunk_out_gain),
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

        // Masked Pre-Norm Multi-Head Self-Attention with per-head QK-Norm.
        // Manual tiny-L=7 attention is 4-5x faster than PyTorch SDPA on RTX 4090 (18us vs 78us @ B=512).
        let xn = self.attn_ln.forward(&tokens);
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
        let h1 = self.ffn1.forward(&h0);
        let h2 = self.ffn2.forward(&h1);
        let h = self.final_ln.forward(&h2);
        (h, slot_toks, offer_toks)
    }

    /// Inference-only fused CUDA path for `EquivariantTrunk` (`tch::no_grad`), cutting ~50
    /// elementwise/attention/pooling/SwiGLU micro-kernels down to 7 fused CUDA kernels.
    ///
    /// Precision contract: callers executing under an outer BF16/FP16 autocast scope MUST hold
    /// `pukey_cuda::CudaAutocastDisableGuard::enter()` so all linear projections and fused
    /// kernels run strictly in FP32. Parity with eager FP32 is within `--use_fast_math` ulp tolerance.
    fn forward_fused(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor) {
        const _: () = assert!(
            pukey_sim::OBS_DIM == 420
                && GLOBAL_DIM == 198
                && SLOT_DIM == 26
                && SLOT_INTACT_OFFSET == 12
                && OFFER_DIM == 48
                && OFFER_PRESENT_OFFSET == 0
                && pukey_sim::NUM_ACTIONS == 48,
            "pukey-cuda kernels.cu layout constants must match pukey-sim / model.rs"
        );
        let b = obs.size()[0];
        let ed = self.arch.entity_dim;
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
        let ctx = pukey_cuda::fused_attn7(
            &qkv,
            self.attn_q_ln.ws.as_ref().expect("attn_q_ln weight"),
            self.attn_q_ln.bs.as_ref().expect("attn_q_ln bias"),
            self.attn_k_ln.ws.as_ref().expect("attn_k_ln weight"),
            self.attn_k_ln.bs.as_ref().expect("attn_k_ln bias"),
            &tok_valid,
            self.arch.attn_heads,
        );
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

        let xn1 = self.ffn1.ln.forward(&h0);
        let sw1 = pukey_cuda::fused_swiglu(&self.ffn1.gate_up.forward(&xn1), self.arch.ffn_dim);
        let h1 = &h0 + self.ffn1.down.forward(&sw1);

        let xn2 = self.ffn2.ln.forward(&h1);
        let sw2 = pukey_cuda::fused_swiglu(&self.ffn2.gate_up.forward(&xn2), self.arch.ffn_dim);
        let h2 = &h1 + self.ffn2.down.forward(&sw2);

        let h = self.final_ln.forward(&h2);
        let slot_toks = tokens.narrow(1, 1, 3);
        let offer_toks = tokens.narrow(1, 4, 3);
        (h, slot_toks, offer_toks)
    }
}

const ARCH_TENSOR_NAME: &str = "__arch__";
const FORMAT_VERSION_TENSOR_NAME: &str = "__format_version__";
pub const CHECKPOINT_FORMAT_VERSION: i64 = 14;

/// Reads a TorchScript checkpoint archive into a CPU tensor map first (LibTorch reads the archive
/// payload before metadata tensors can be inspected), so callers validate `__format_version__` in
/// [`validate_checkpoint_map`] before decoding `__arch__` or allocating target device parameters.
fn load_checkpoint_map(path: &Path) -> Result<HashMap<String, Tensor>> {
    Ok(Tensor::load_multi_with_device(path, Device::Cpu)
        .with_context(|| format!("Failed loading model checkpoint from {}", path.display()))?
        .into_iter()
        .collect())
}

fn decode_format_version_from_map(loaded: &HashMap<String, Tensor>, path: &Path) -> Result<i64> {
    let ver_t = loaded.get(FORMAT_VERSION_TENSOR_NAME).with_context(|| {
        format!(
            "Missing required '{FORMAT_VERSION_TENSOR_NAME}' metadata tensor in checkpoint {} (expected {CHECKPOINT_FORMAT_VERSION})",
            path.display()
        )
    })?;
    if ver_t.kind() != Kind::Int64 {
        anyhow::bail!(
            "Invalid '{FORMAT_VERSION_TENSOR_NAME}' kind {:?} in checkpoint {} (expected {:?})",
            ver_t.kind(),
            path.display(),
            Kind::Int64
        );
    }
    let sz = ver_t.size();
    if sz != [1] {
        anyhow::bail!(
            "Invalid '{FORMAT_VERSION_TENSOR_NAME}' shape {sz:?} in checkpoint {} (expected [1])",
            path.display()
        );
    }
    let vals = Vec::<i64>::try_from(ver_t).with_context(|| {
        format!(
            "Failed reading '{FORMAT_VERSION_TENSOR_NAME}' value from {}",
            path.display()
        )
    })?;
    let ver = vals[0];
    if ver != CHECKPOINT_FORMAT_VERSION {
        anyhow::bail!(
            "Checkpoint {} '{FORMAT_VERSION_TENSOR_NAME}' mismatch: got {ver}, expected {CHECKPOINT_FORMAT_VERSION}",
            path.display()
        );
    }
    Ok(ver)
}

fn decode_arch_from_map(loaded: &HashMap<String, Tensor>, path: &Path) -> Result<ModelArch> {
    let arch_t = loaded.get(ARCH_TENSOR_NAME).with_context(|| {
        format!(
            "Missing required '{ARCH_TENSOR_NAME}' metadata tensor in checkpoint {}",
            path.display()
        )
    })?;
    if arch_t.kind() != Kind::Int64 {
        anyhow::bail!(
            "Invalid '{ARCH_TENSOR_NAME}' kind {:?} in checkpoint {} (expected {:?})",
            arch_t.kind(),
            path.display(),
            Kind::Int64
        );
    }
    let sz = arch_t.size();
    if sz != [7] {
        anyhow::bail!(
            "Invalid '{ARCH_TENSOR_NAME}' shape {sz:?} in checkpoint {} (expected [7])",
            path.display()
        );
    }
    let vals = Vec::<i64>::try_from(arch_t).with_context(|| {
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
        ffn_dim: vals[6],
    };
    arch.validate().with_context(|| {
        format!(
            "Invalid '{ARCH_TENSOR_NAME}' metadata in {}",
            path.display()
        )
    })?;
    Ok(arch)
}

fn push_linear_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, in_dim: i64, out_dim: i64) {
    specs.push((format!("{prefix}.weight"), vec![out_dim, in_dim]));
    specs.push((format!("{prefix}.bias"), vec![out_dim]));
}

fn push_ln_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, dim: i64) {
    specs.push((format!("{prefix}.weight"), vec![dim]));
    specs.push((format!("{prefix}.bias"), vec![dim]));
}

fn push_swiglu_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, arch: ModelArch) {
    let hd = arch.hidden_dim;
    let fd = arch.ffn_dim;
    push_ln_specs(specs, &format!("{prefix}.ln"), hd);
    push_linear_specs(specs, &format!("{prefix}.gate_up"), hd, 2 * fd);
    push_linear_specs(specs, &format!("{prefix}.down"), fd, hd);
}

fn push_trunk_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, arch: ModelArch) {
    let ed = arch.entity_dim;
    let hd = arch.hidden_dim;
    let head_d = arch.head_dim();
    let ffn_d = arch.token_ffn_dim;
    push_linear_specs(
        specs,
        &format!("{prefix}.global_enc"),
        GLOBAL_DIM as i64,
        ed,
    );
    push_linear_specs(specs, &format!("{prefix}.slot_enc"), SLOT_DIM as i64, ed);
    push_linear_specs(specs, &format!("{prefix}.offer_enc"), OFFER_DIM as i64, ed);
    push_ln_specs(specs, &format!("{prefix}.attn_ln"), ed);
    push_linear_specs(specs, &format!("{prefix}.attn_qkv"), ed, 3 * ed);
    push_ln_specs(specs, &format!("{prefix}.attn_q_ln"), head_d);
    push_ln_specs(specs, &format!("{prefix}.attn_k_ln"), head_d);
    push_linear_specs(specs, &format!("{prefix}.attn_out"), ed, ed);
    push_ln_specs(specs, &format!("{prefix}.tok_ffn_ln"), ed);
    push_linear_specs(specs, &format!("{prefix}.tok_ffn1"), ed, ffn_d);
    push_linear_specs(specs, &format!("{prefix}.tok_ffn2"), ffn_d, ed);
    push_linear_specs(specs, &format!("{prefix}.in_proj"), arch.trunk_in_dim(), hd);
    push_swiglu_specs(specs, &format!("{prefix}.ffn1"), arch);
    push_swiglu_specs(specs, &format!("{prefix}.ffn2"), arch);
    push_ln_specs(specs, &format!("{prefix}.final_ln"), hd);
}

fn expected_checkpoint_tensors(arch: ModelArch) -> Vec<(String, Vec<i64>)> {
    let hd = arch.hidden_dim;
    let ed = arch.entity_dim;
    let eh = arch.entity_head_hidden;
    let ch = arch.critic_head_hidden;
    let ent_in = hd + ed;
    let mut specs = Vec::with_capacity(78);

    push_trunk_specs(&mut specs, "actor.trunk", arch);
    push_linear_specs(&mut specs, "actor.board", hd, 2);
    push_linear_specs(&mut specs, "actor.trick_family", hd, 12);
    push_linear_specs(&mut specs, "actor.slot_fc1", ent_in, eh);
    push_linear_specs(&mut specs, "actor.slot_fc2", eh, 6);
    push_linear_specs(&mut specs, "actor.discard", hd, 15);
    push_linear_specs(&mut specs, "actor.fam_rule", hd, 2);
    push_linear_specs(&mut specs, "actor.shop_decision", hd, 2);
    push_linear_specs(&mut specs, "actor.offer_fc1", ent_in, eh);
    push_linear_specs(&mut specs, "actor.offer_fc2", eh, 1);

    push_trunk_specs(&mut specs, "critic.trunk", arch);
    push_linear_specs(&mut specs, "critic.head_fc1", hd, ch);
    push_linear_specs(&mut specs, "critic.head_fc2", ch, 5);
    specs
}

/// Validates `__format_version__ == 14` before decoding `__arch__`, checking tensor
/// dtypes/shapes/finiteness, or allocating target device `PolicyValueNet` parameters.
fn validate_checkpoint_map(
    loaded: &HashMap<String, Tensor>,
    path: &Path,
    expected_arch: Option<ModelArch>,
) -> Result<ModelArch> {
    decode_format_version_from_map(loaded, path)?;
    let ckpt_arch = decode_arch_from_map(loaded, path)?;
    if let Some(expected) = expected_arch
        && ckpt_arch != expected
    {
        anyhow::bail!(
            "Checkpoint {} architecture mismatch: checkpoint has {:?}, expects {:?}",
            path.display(),
            ckpt_arch,
            expected
        );
    }
    for (name, expected_shape) in expected_checkpoint_tensors(ckpt_arch) {
        let src = loaded
            .get(&name)
            .with_context(|| format!("Missing tensor '{name}' in checkpoint {}", path.display()))?;
        if src.kind() != Kind::Float {
            anyhow::bail!(
                "Kind mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                path.display(),
                src.kind(),
                Kind::Float
            );
        }
        if src.size() != expected_shape {
            anyhow::bail!(
                "Shape mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                path.display(),
                src.size(),
                expected_shape
            );
        }
        let all_finite = tch::no_grad(|| bool::try_from(&src.isfinite().all()).unwrap_or(false));
        if !all_finite {
            anyhow::bail!(
                "Non-finite values in tensor '{name}' in checkpoint {}",
                path.display()
            );
        }
    }
    Ok(ckpt_arch)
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
/// Policy Heads, and an undiscounted 5-head physical Critic `Val5 = (C, N, R, W, M)`.
#[derive(Debug)]
pub struct PolicyValueNet {
    arch: ModelArch,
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
    pub(crate) critic_head_fc1: nn::Linear,
    pub(crate) critic_head_fc2: nn::Linear,
}

impl PolicyValueNet {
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
            critic_head_fc1: ortho_linear(&(&cr / "head_fc1"), hd, ch, SQRT_2),
            critic_head_fc2: ortho_linear(&(&cr / "head_fc2"), ch, 5, 0.01),
            actor_vs,
            critic_vs,
        }
    }

    #[inline]
    pub const fn arch(&self) -> ModelArch {
        self.arch
    }

    pub fn device(&self) -> Device {
        self.actor_vs.device()
    }

    /// Loads a checkpoint archive onto CPU via LibTorch, then enforces `__format_version__ == 14`
    /// before decoding `__arch__`, validating tensor dtypes/shapes/finiteness, or allocating target
    /// device `PolicyValueNet` parameters via `Self::new_with_arch`.
    pub fn load_from_path(
        path: &Path,
        device: Device,
        expected_arch: Option<ModelArch>,
    ) -> Result<Self> {
        let loaded = load_checkpoint_map(path)?;
        let arch = validate_checkpoint_map(&loaded, path, expected_arch)?;
        let mut net = Self::new_with_arch(device, arch);
        net.copy_weights_from_map(&loaded, path)?;
        Ok(net)
    }

    pub fn check_finite(&self) -> Result<()> {
        for (name, t) in self
            .actor_vs
            .variables()
            .into_iter()
            .chain(self.critic_vs.variables())
        {
            let all_finite = tch::no_grad(|| {
                bool::try_from(&t.isfinite().all().to_device(Device::Cpu)).unwrap_or(false)
            });
            if !all_finite {
                anyhow::bail!("Non-finite values in model tensor '{name}'");
            }
        }
        Ok(())
    }

    fn collect_finite_checkpoint_tensors(&self) -> Result<Vec<(String, Tensor)>> {
        let mut owned: Vec<(String, Tensor)> = Vec::new();
        for (name, t) in self
            .actor_vs
            .variables()
            .into_iter()
            .chain(self.critic_vs.variables())
        {
            let cpu_t = t.to_device(Device::Cpu);
            let all_finite =
                tch::no_grad(|| bool::try_from(&cpu_t.isfinite().all()).unwrap_or(false));
            if !all_finite {
                anyhow::bail!("Non-finite values in model tensor '{name}'");
            }
            owned.push((name, cpu_t));
        }
        let arch_vals = [
            self.arch.hidden_dim,
            self.arch.entity_dim,
            self.arch.attn_heads,
            self.arch.token_ffn_dim,
            self.arch.entity_head_hidden,
            self.arch.critic_head_hidden,
            self.arch.ffn_dim,
        ];
        owned.push((ARCH_TENSOR_NAME.to_string(), Tensor::from_slice(&arch_vals)));
        owned.push((
            FORMAT_VERSION_TENSOR_NAME.to_string(),
            Tensor::from_slice(&[CHECKPOINT_FORMAT_VERSION]),
        ));
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(owned)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let owned = self.collect_finite_checkpoint_tensors()?;
        crate::snapshot_bank::ensure_parent_dir(path)?;
        let (tmp_path, file) = crate::snapshot_bank::create_unique_tmp_file(path)?;
        let sync_file = match file.try_clone() {
            Ok(f) => f,
            Err(err) => {
                drop(file);
                let _ = std::fs::remove_file(&tmp_path);
                return Err(err.into());
            }
        };
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let write_res = (|| -> Result<()> {
            Tensor::save_multi_to_stream(&refs, file)
                .with_context(|| format!("Failed saving model checkpoint to {}", path.display()))?;
            sync_file.sync_all()?;
            Ok(())
        })();
        drop(sync_file);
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

    fn copy_weights_from_map(
        &mut self,
        loaded: &HashMap<String, Tensor>,
        path: &Path,
    ) -> Result<()> {
        for vs in [&mut self.actor_vs, &mut self.critic_vs] {
            let dev = vs.device();
            let mut vars = vs.variables_.lock().unwrap();
            for (name, var) in vars.named_variables.iter_mut() {
                let src = loaded.get(name).with_context(|| {
                    format!("Missing tensor '{name}' in checkpoint {}", path.display())
                })?;
                if src.kind() != Kind::Float {
                    anyhow::bail!(
                        "Kind mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                        path.display(),
                        src.kind(),
                        Kind::Float
                    );
                }
                if src.size() != var.size() {
                    anyhow::bail!(
                        "Shape mismatch for tensor '{name}' in {}: checkpoint {:?}, expected {:?}",
                        path.display(),
                        src.size(),
                        var.size()
                    );
                }
                tch::no_grad(|| var.f_copy_(&src.to_device(dev))).with_context(|| {
                    format!("Failed copying tensor '{name}' from {}", path.display())
                })?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn load(&mut self, path: &Path) -> Result<()> {
        let loaded = load_checkpoint_map(path)?;
        validate_checkpoint_map(&loaded, path, Some(self.arch))?;
        self.copy_weights_from_map(&loaded, path)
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
    ///
    /// Precision contract: when `self.device().is_cuda()` and `pukey_cuda::has_fused_kernels()`
    /// are true, acquires `pukey_cuda::CudaAutocastDisableGuard::enter()` so all trunk/head
    /// projections and `fused_actor_heads_lsm` execute strictly in FP32 even inside an outer
    /// `AutocastBf16Guard` scope. Otherwise falls back to eager `forward_actor`.
    pub fn forward_actor_fused_into(&self, obs: &Tensor, mask_bool: &Tensor, out_lp: &Tensor) {
        let dev = self.device();
        assert_eq!(
            obs.device(),
            dev,
            "forward_actor_fused_into: obs device {:?} != model device {dev:?}",
            obs.device()
        );
        assert_eq!(
            mask_bool.device(),
            dev,
            "forward_actor_fused_into: mask_bool device {:?} != model device {dev:?}",
            mask_bool.device()
        );
        assert_eq!(
            out_lp.device(),
            dev,
            "forward_actor_fused_into: out_lp device {:?} != model device {dev:?}",
            out_lp.device()
        );
        if !dev.is_cuda() || !pukey_cuda::has_fused_kernels() {
            let lp = self.forward_actor(obs, mask_bool);
            out_lp.shallow_clone().copy_(&lp);
            return;
        }
        let _fp32_guard = pukey_cuda::CudaAutocastDisableGuard::enter();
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

    /// Fused inference-only CUDA Critic forward writing packed `[B, 5]`
    /// (`[C, N, R, W, M]`) directly into `out_crit`.
    ///
    /// Precision contract: when `self.device().is_cuda()` and `pukey_cuda::has_fused_kernels()`
    /// are true, acquires `pukey_cuda::CudaAutocastDisableGuard::enter()` so all trunk/head
    /// projections and `Val5` packing execute strictly in FP32 even inside an outer
    /// `AutocastBf16Guard` scope. Otherwise falls back to eager `forward_critic_logits`.
    pub fn forward_critic_fused_into(&self, obs: &Tensor, out_crit: &Tensor) {
        let dev = self.device();
        assert_eq!(
            obs.device(),
            dev,
            "forward_critic_fused_into: obs device {:?} != model device {dev:?}",
            obs.device()
        );
        assert_eq!(
            out_crit.device(),
            dev,
            "forward_critic_fused_into: out_crit device {:?} != model device {dev:?}",
            out_crit.device()
        );
        if !dev.is_cuda() || !pukey_cuda::has_fused_kernels() {
            let packed = pack_val5_tensor(&self.forward_critic_logits(obs));
            out_crit.shallow_clone().copy_(&packed);
            return;
        }
        let _fp32_guard = pukey_cuda::CudaAutocastDisableGuard::enter();
        let (h_c, _, _) = self.critic_trunk.forward_fused(obs);
        let logits = self
            .critic_head_fc2
            .forward(&self.critic_head_fc1.forward(&h_c).silu());
        let packed = pack_val5_tensor(&logits);
        out_crit.shallow_clone().copy_(&packed);
    }

    /// Training-oriented Critic forward returning raw logits `[B, 5]` (`[z_c, z_n, z_r, z_w, z_t]`).
    pub fn forward_critic_logits(&self, obs: &Tensor) -> Tensor {
        let (global, slots, offers) = Self::split_obs(obs);
        let (h_c, _, _) = self.critic_trunk.forward(&global, &slots, &offers);
        self.critic_head_fc2
            .forward(&self.critic_head_fc1.forward(&h_c).silu())
    }

    /// Returns `(critic_logits: [B, 5], val5: [B, 5])` where `val5` holds `[C, N, R, W, M]`.
    pub fn forward_critic(&self, obs: &Tensor) -> (Tensor, Tensor) {
        let logits = self.forward_critic_logits(obs);
        let val5 = pack_val5_tensor(&logits);
        (logits, val5)
    }

    /// Returns `(log_probs: [B, 48], critic_logits: [B, 5], val5: [B, 5])`.
    pub fn forward_all(&self, obs: &Tensor, mask_bool: &Tensor) -> (Tensor, Tensor, Tensor) {
        let log_probs = self.forward_actor(obs, mask_bool);
        let (logits, val5) = self.forward_critic(obs);
        (log_probs, logits, val5)
    }

    /// Batched `tch` inference helper under `tch::no_grad`, returning `(log_probs_flat, val5_vec)`.
    #[cfg(test)]
    pub fn infer_batch_full(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
    ) -> (Vec<f32>, Vec<Val5>) {
        use pukey_sim::{NUM_ACTIONS, OBS_DIM};
        if batch == 0 {
            return (Vec::new(), Vec::new());
        }
        let dev = self.device();
        tch::no_grad(|| {
            let obs_t = Tensor::from_slice(obs_flat)
                .view([batch as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(mask_flat)
                .view([batch as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let (lp, _, val5) = self.forward_all(&obs_t, &mask_t);
            let lp_cpu = lp.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let v_cpu = val5.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let v_flat = Vec::<f32>::try_from(&v_cpu).expect("val5 to Vec<f32>");
            let vals = v_flat
                .as_chunks::<5>()
                .0
                .iter()
                .map(|q| Val5 {
                    c: q[0],
                    n: q[1],
                    r: q[2],
                    w: q[3],
                    m: q[4],
                })
                .collect();
            (
                Vec::<f32>::try_from(&lp_cpu).expect("log_probs to Vec<f32>"),
                vals,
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

fn swiglu_from_tch(m: &SwiGluResBlock) -> CpuSwiGluBlock {
    CpuSwiGluBlock::new(
        ln_from_tch(&m.ln),
        linear_from_tch(&m.gate_up),
        linear_from_tch(&m.down),
        m.arch,
    )
    .expect("valid tch swiglu block")
}

fn trunk_from_tch(t: &EquivariantTrunk) -> CpuTrunk {
    CpuTrunk::new(
        linear_from_tch(&t.global_enc),
        linear_from_tch(&t.slot_enc),
        linear_from_tch(&t.offer_enc),
        ln_from_tch(&t.attn_ln),
        linear_from_tch(&t.attn_qkv),
        ln_from_tch(&t.attn_q_ln),
        ln_from_tch(&t.attn_k_ln),
        linear_from_tch(&t.attn_out),
        ln_from_tch(&t.tok_ffn_ln),
        linear_from_tch(&t.tok_ffn1),
        linear_from_tch(&t.tok_ffn2),
        linear_from_tch(&t.in_proj),
        swiglu_from_tch(&t.ffn1),
        swiglu_from_tch(&t.ffn2),
        ln_from_tch(&t.final_ln),
        t.arch(),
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
        linear_from_tch(&net.critic_head_fc1),
        linear_from_tch(&net.critic_head_fc2),
    )
    .expect("valid PolicyValueNet shapes")
}

#[cfg(test)]
pub(crate) const TEST_SMALL_ARCH: ModelArch = ModelArch {
    hidden_dim: 256,
    entity_dim: 64,
    attn_heads: 4,
    token_ffn_dim: 128,
    entity_head_hidden: 64,
    critic_head_hidden: 128,
    ffn_dim: 384,
};

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::{NUM_ACTIONS, OBS_DIM, action::Action};

    #[test]
    fn teacher_512_forward_shapes_finite_and_fused_fallback() {
        tch::manual_seed(101);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::DEFAULT);
        assert_eq!(net.arch(), ModelArch::DEFAULT);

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

        let (lp, c_logits, val5) = tch::no_grad(|| net.forward_all(&obs, &mask_t));
        assert_eq!(lp.size(), [4, NUM_ACTIONS as i64]);
        assert_eq!(c_logits.size(), [4, 5]);
        assert_eq!(val5.size(), [4, 5]);
        for t in [&lp, &c_logits, &val5] {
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
        let out_crit = Tensor::zeros([4, 5], (Kind::Float, Device::Cpu));
        tch::no_grad(|| {
            net.forward_actor_fused_into(&obs, &mask_t, &out_lp);
            net.forward_critic_fused_into(&obs, &out_crit);
        });
        assert!(f32::try_from(&(&lp - &out_lp).abs().max()).unwrap() < 1e-5);
        assert!(f32::try_from(&(&val5 - &out_crit).abs().max()).unwrap() < 1e-5);
    }

    #[test]
    fn fused_cuda_forward_runs_fp32_under_bf16_autocast() {
        if !pukey_cuda::is_available() || !pukey_cuda::has_fused_kernels() {
            return;
        }
        tch::manual_seed(102);
        let dev = Device::Cuda(0);
        let net = PolicyValueNet::new_with_arch(dev, ModelArch::DEFAULT);

        let obs = Tensor::randn([4, OBS_DIM as i64], (Kind::Float, dev));
        let mut mask_raw = [false; 4 * NUM_ACTIONS];
        mask_raw[0] = true;
        mask_raw[1] = true;
        mask_raw[NUM_ACTIONS + 2] = true;
        mask_raw[NUM_ACTIONS + 9] = true;
        mask_raw[2 * NUM_ACTIONS + Action::LeaveSoulShop.to_index()] = true;
        mask_raw[3 * NUM_ACTIONS + 24] = true;
        mask_raw[3 * NUM_ACTIONS + 25] = true;
        let mask_t = Tensor::from_slice(&mask_raw)
            .view([4, NUM_ACTIONS as i64])
            .to_device(dev);

        let (lp, _, expected_crit) = tch::no_grad(|| net.forward_all(&obs, &mask_t));

        let out_lp = Tensor::zeros([4, NUM_ACTIONS as i64], (Kind::Float, dev));
        let out_crit = Tensor::zeros([4, 5], (Kind::Float, dev));
        tch::no_grad(|| {
            let _bf16 = pukey_cuda::AutocastBf16Guard::enter();
            net.forward_actor_fused_into(&obs, &mask_t, &out_lp);
            net.forward_critic_fused_into(&obs, &out_crit);
            let probe = Tensor::ones([2, 4], (Kind::Float, dev));
            assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);
        });

        assert_eq!(out_lp.kind(), Kind::Float);
        assert_eq!(out_crit.kind(), Kind::Float);
        assert!(bool::try_from(&out_lp.isfinite().all()).unwrap());
        assert!(bool::try_from(&out_crit.isfinite().all()).unwrap());
        let lp_diff = f32::try_from(&(&lp - &out_lp).abs().max().to_device(Device::Cpu)).unwrap();
        let crit_diff = f32::try_from(
            &(&expected_crit - &out_crit)
                .abs()
                .max()
                .to_device(Device::Cpu),
        )
        .unwrap();
        assert!(lp_diff < 1e-3, "CUDA fused actor diff={lp_diff}");
        assert!(crit_diff < 1e-3, "CUDA fused critic diff={crit_diff}");
    }

    #[test]
    fn checkpoint_save_load_and_strict_validation() {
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
            ("student", TEST_SMALL_ARCH, &student_ckpt),
            ("teacher", ModelArch::DEFAULT, &teacher_ckpt),
        ] {
            tch::manual_seed(if tag == "student" { 201 } else { 202 });
            let net = PolicyValueNet::new_with_arch(Device::Cpu, arch);

            // Verify pre-allocation expected tensor spec list matches VarStore exactly.
            let mut expected_specs = expected_checkpoint_tensors(arch);
            expected_specs.sort_by(|a, b| a.0.cmp(&b.0));
            let mut actual_specs: Vec<(String, Vec<i64>)> = net
                .actor_vs
                .variables()
                .into_iter()
                .chain(net.critic_vs.variables())
                .map(|(n, t)| (n, t.size()))
                .collect();
            actual_specs.sort_by(|a, b| a.0.cmp(&b.0));
            assert_eq!(expected_specs, actual_specs);

            net.save(ckpt_path).unwrap();

            let loaded = PolicyValueNet::load_from_path(ckpt_path, Device::Cpu, None).unwrap();
            assert_eq!(loaded.arch(), arch);
            assert_params_exact(&net, &loaded);

            let loaded_exp =
                PolicyValueNet::load_from_path(ckpt_path, Device::Cpu, Some(arch)).unwrap();
            assert_eq!(loaded_exp.arch(), arch);
            assert_params_exact(&net, &loaded_exp);

            // Missing `__format_version__` must be rejected cleanly.
            let no_ver_path = tmp_dir.join(format!("{tag}_no_ver.ot"));
            let mut no_ver_map = Tensor::load_multi_with_device(ckpt_path, Device::Cpu).unwrap();
            assert!(
                no_ver_map
                    .iter()
                    .any(|(k, _)| k == FORMAT_VERSION_TENSOR_NAME)
            );
            no_ver_map.retain(|(k, _)| k != FORMAT_VERSION_TENSOR_NAME);
            let refs: Vec<(&str, &Tensor)> =
                no_ver_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Tensor::save_multi(&refs, &no_ver_path).unwrap();
            let err_no_ver = PolicyValueNet::load_from_path(&no_ver_path, Device::Cpu, None)
                .unwrap_err()
                .to_string();
            assert!(
                err_no_ver.contains(FORMAT_VERSION_TENSOR_NAME),
                "expected missing __format_version__ error, got: {err_no_ver}"
            );

            // Missing `__arch__` must be rejected even when all weights and version are valid.
            let no_arch_path = tmp_dir.join(format!("{tag}_no_arch.ot"));
            let mut map = Tensor::load_multi_with_device(ckpt_path, Device::Cpu).unwrap();
            assert!(map.iter().any(|(k, _)| k == ARCH_TENSOR_NAME));
            map.retain(|(k, _)| k != ARCH_TENSOR_NAME);
            let refs: Vec<(&str, &Tensor)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Tensor::save_multi(&refs, &no_arch_path).unwrap();

            let err_missing = PolicyValueNet::load_from_path(&no_arch_path, Device::Cpu, None)
                .unwrap_err()
                .to_string();
            assert!(
                err_missing.contains(ARCH_TENSOR_NAME),
                "expected missing __arch__ error, got: {err_missing}"
            );
        }

        // Wrong `__format_version__` (v13, float, wrong shape [2]) must be rejected without mutating in-place weights.
        let mut student_net_ver = PolicyValueNet::new_with_arch(Device::Cpu, TEST_SMALL_ARCH);
        let before_ver_w = tch::no_grad(|| student_net_ver.actor_board.ws.copy());
        for (label, bad_ver) in [
            ("v13", Tensor::from_slice(&[13i64])),
            ("float", Tensor::from_slice(&[14.0f32])),
            ("shape2", Tensor::from_slice(&[14i64, 0i64])),
        ] {
            let bad_ver_path = tmp_dir.join(format!("bad_ver_{label}.ot"));
            let mut ver_map = Tensor::load_multi_with_device(&student_ckpt, Device::Cpu).unwrap();
            for (k, v) in &mut ver_map {
                if k == FORMAT_VERSION_TENSOR_NAME {
                    *v = bad_ver.shallow_clone();
                }
            }
            let refs: Vec<(&str, &Tensor)> = ver_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Tensor::save_multi(&refs, &bad_ver_path).unwrap();
            assert!(
                PolicyValueNet::load_from_path(&bad_ver_path, Device::Cpu, None)
                    .unwrap_err()
                    .to_string()
                    .contains(FORMAT_VERSION_TENSOR_NAME),
                "expected __format_version__ error for {label}"
            );
            assert!(
                student_net_ver
                    .load(&bad_ver_path)
                    .unwrap_err()
                    .to_string()
                    .contains(FORMAT_VERSION_TENSOR_NAME),
                "expected in-place __format_version__ error for {label}"
            );
            assert_eq!(
                f32::try_from(
                    &(&student_net_ver.actor_board.ws - &before_ver_w)
                        .abs()
                        .max()
                )
                .unwrap(),
                0.0
            );
        }

        // Architecture mismatch via both `load_from_path` and `load`.
        let err_exp =
            PolicyValueNet::load_from_path(&student_ckpt, Device::Cpu, Some(ModelArch::DEFAULT))
                .unwrap_err()
                .to_string();
        assert!(
            err_exp.contains("architecture mismatch"),
            "unexpected expected_arch error: {err_exp}"
        );

        let mut teacher_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::DEFAULT);
        let err_t = teacher_net.load(&student_ckpt).unwrap_err().to_string();
        assert!(
            err_t.contains("architecture mismatch"),
            "unexpected error for teacher<-student: {err_t}"
        );

        let mut student_net = PolicyValueNet::new_with_arch(Device::Cpu, TEST_SMALL_ARCH);
        let err_s = student_net.load(&teacher_ckpt).unwrap_err().to_string();
        assert!(
            err_s.contains("architecture mismatch"),
            "unexpected error for student<-teacher: {err_s}"
        );

        // Non-Int64 `__arch__` (e.g. float with fractional head count) must be rejected.
        let float_arch_path = tmp_dir.join("float_arch.ot");
        let mut float_map = Tensor::load_multi_with_device(&student_ckpt, Device::Cpu).unwrap();
        let float_arch_t = Tensor::from_slice(&[256.0f32, 64.0, 4.9, 128.0, 64.0, 128.0, 384.0]);
        for (k, v) in &mut float_map {
            if k == ARCH_TENSOR_NAME {
                *v = float_arch_t.shallow_clone();
            }
        }
        let refs: Vec<(&str, &Tensor)> = float_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &float_arch_path).unwrap();
        let err_float = PolicyValueNet::load_from_path(&float_arch_path, Device::Cpu, None)
            .unwrap_err()
            .to_string();
        assert!(
            err_float.contains("kind"),
            "expected kind error for float __arch__, got: {err_float}"
        );

        // Oversized `__arch__` in a tiny synthetic `.ot` must fail validation before allocation.
        let oversized_path = tmp_dir.join("oversized_arch.ot");
        let ver_t = Tensor::from_slice(&[CHECKPOINT_FORMAT_VERSION]);
        let oversized_t = Tensor::from_slice(&[256i64, 64, 4, 1_000_000_000, 64, 128, 384]);
        Tensor::save_multi(
            &[
                (FORMAT_VERSION_TENSOR_NAME, &ver_t),
                (ARCH_TENSOR_NAME, &oversized_t),
            ],
            &oversized_path,
        )
        .unwrap();
        let err_oversized = format!(
            "{:#}",
            PolicyValueNet::load_from_path(&oversized_path, Device::Cpu, None).unwrap_err()
        );
        assert!(
            err_oversized.contains("token_ffn_dim"),
            "expected validation error for oversized token_ffn_dim, got: {err_oversized}"
        );

        // Wrong-kind weight tensor (`Kind::Double` with valid shape) must fail without mutating
        // or retyping existing network parameters.
        let bad_kind_path = tmp_dir.join("bad_weight_kind.ot");
        let mut bad_kind_map = Tensor::load_multi_with_device(&student_ckpt, Device::Cpu).unwrap();
        for (k, v) in &mut bad_kind_map {
            if k == "actor.board.weight" {
                *v = v.to_kind(Kind::Double);
            }
        }
        let refs: Vec<(&str, &Tensor)> =
            bad_kind_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &bad_kind_path).unwrap();

        let err_load_new = PolicyValueNet::load_from_path(&bad_kind_path, Device::Cpu, None)
            .unwrap_err()
            .to_string();
        assert!(
            err_load_new.contains("Kind mismatch") && err_load_new.contains("actor.board.weight"),
            "unexpected error for wrong-kind weight in load_from_path: {err_load_new}"
        );

        let before_board_w = tch::no_grad(|| student_net.actor_board.ws.copy());
        let err_load_in_place = student_net.load(&bad_kind_path).unwrap_err().to_string();
        assert!(
            err_load_in_place.contains("Kind mismatch")
                && err_load_in_place.contains("actor.board.weight"),
            "unexpected error for wrong-kind weight in load: {err_load_in_place}"
        );
        assert_eq!(student_net.actor_board.ws.kind(), Kind::Float);
        assert_eq!(
            f32::try_from(&(&student_net.actor_board.ws - &before_board_w).abs().max()).unwrap(),
            0.0
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn checkpoint_rejects_int64_arch_with_wrong_shape_before_allocation() {
        let tmp_dir = std::env::temp_dir().join("pukey_model_neg_arch_shape");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let bad_shape_path = tmp_dir.join("arch_shape_8.ot");
        let ver_t = Tensor::from_slice(&[CHECKPOINT_FORMAT_VERSION]);
        let bad_arch_t = Tensor::from_slice(&[256i64, 64, 4, 128, 64, 128, 384, 64]);
        assert_eq!(bad_arch_t.kind(), Kind::Int64);
        assert_eq!(bad_arch_t.size(), [8]);
        Tensor::save_multi(
            &[
                (FORMAT_VERSION_TENSOR_NAME, &ver_t),
                (ARCH_TENSOR_NAME, &bad_arch_t),
            ],
            &bad_shape_path,
        )
        .unwrap();

        let loaded = load_checkpoint_map(&bad_shape_path).unwrap();
        let err_validate = validate_checkpoint_map(&loaded, &bad_shape_path, None)
            .unwrap_err()
            .to_string();
        assert!(
            err_validate.contains(ARCH_TENSOR_NAME)
                && err_validate.contains("shape")
                && err_validate.contains("[8]"),
            "unexpected validate error for Int64 [8] __arch__: {err_validate}"
        );

        let err_load_new = PolicyValueNet::load_from_path(&bad_shape_path, Device::Cpu, None)
            .unwrap_err()
            .to_string();
        assert!(
            err_load_new.contains(ARCH_TENSOR_NAME)
                && err_load_new.contains("shape")
                && err_load_new.contains("[8]"),
            "unexpected load_from_path error for Int64 [8] __arch__: {err_load_new}"
        );

        let mut net = PolicyValueNet::new_with_arch(Device::Cpu, TEST_SMALL_ARCH);
        let before_board_w = tch::no_grad(|| net.actor_board.ws.copy());
        let err_in_place = net.load(&bad_shape_path).unwrap_err().to_string();
        assert!(
            err_in_place.contains(ARCH_TENSOR_NAME)
                && err_in_place.contains("shape")
                && err_in_place.contains("[8]"),
            "unexpected load error for Int64 [8] __arch__: {err_in_place}"
        );
        assert_eq!(
            f32::try_from(&(&net.actor_board.ws - &before_board_w).abs().max()).unwrap(),
            0.0
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn checkpoint_rejects_missing_and_wrong_shape_late_weight_before_allocation() {
        let tmp_dir = std::env::temp_dir().join("pukey_model_neg_late_weight");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        tch::manual_seed(203);
        let src_net = PolicyValueNet::new_with_arch(Device::Cpu, TEST_SMALL_ARCH);
        let valid_ckpt = tmp_dir.join("student_valid.ot");
        src_net.save(&valid_ckpt).unwrap();

        let mut dst_net = PolicyValueNet::new_with_arch(Device::Cpu, TEST_SMALL_ARCH);
        let before_board_w = tch::no_grad(|| dst_net.actor_board.ws.copy());

        // 1. Missing late parameter `critic.head_fc2.bias` (while shifting an earlier weight).
        let missing_late_path = tmp_dir.join("missing_head_bias.ot");
        let mut missing_map = Tensor::load_multi_with_device(&valid_ckpt, Device::Cpu).unwrap();
        assert!(missing_map.iter().any(|(k, _)| k == "critic.head_fc2.bias"));
        for (k, v) in &mut missing_map {
            if k == "actor.board.weight" {
                *v = &*v + 1.0;
            }
        }
        missing_map.retain(|(k, _)| k != "critic.head_fc2.bias");
        let missing_refs: Vec<(&str, &Tensor)> =
            missing_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&missing_refs, &missing_late_path).unwrap();

        let loaded_missing = load_checkpoint_map(&missing_late_path).unwrap();
        let err_val_missing = format!(
            "{:#}",
            validate_checkpoint_map(&loaded_missing, &missing_late_path, None).unwrap_err()
        );
        assert!(
            err_val_missing.contains("Missing tensor")
                && err_val_missing.contains("critic.head_fc2.bias"),
            "unexpected validate error for missing late weight: {err_val_missing}"
        );

        let err_new_missing = format!(
            "{:#}",
            PolicyValueNet::load_from_path(&missing_late_path, Device::Cpu, None).unwrap_err()
        );
        assert!(
            err_new_missing.contains("Missing tensor")
                && err_new_missing.contains("critic.head_fc2.bias"),
            "unexpected load_from_path error for missing late weight: {err_new_missing}"
        );

        let err_in_place_missing = format!("{:#}", dst_net.load(&missing_late_path).unwrap_err());
        assert!(
            err_in_place_missing.contains("Missing tensor")
                && err_in_place_missing.contains("critic.head_fc2.bias"),
            "unexpected load error for missing late weight: {err_in_place_missing}"
        );
        assert_eq!(
            f32::try_from(&(&dst_net.actor_board.ws - &before_board_w).abs().max()).unwrap(),
            0.0
        );

        // 2. Wrong-shaped late parameter `critic.head_fc2.bias` (`[3]` instead of `[5]`).
        let bad_shape_late_path = tmp_dir.join("bad_shape_head_bias.ot");
        let mut shape_map = Tensor::load_multi_with_device(&valid_ckpt, Device::Cpu).unwrap();
        for (k, v) in &mut shape_map {
            if k == "actor.board.weight" {
                *v = &*v + 1.0;
            } else if k == "critic.head_fc2.bias" {
                *v = Tensor::zeros([3], (Kind::Float, Device::Cpu));
            }
        }
        let shape_refs: Vec<(&str, &Tensor)> =
            shape_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&shape_refs, &bad_shape_late_path).unwrap();

        let loaded_shape = load_checkpoint_map(&bad_shape_late_path).unwrap();
        let err_val_shape = validate_checkpoint_map(&loaded_shape, &bad_shape_late_path, None)
            .unwrap_err()
            .to_string();
        assert!(
            err_val_shape.contains("Shape mismatch")
                && err_val_shape.contains("critic.head_fc2.bias"),
            "unexpected validate error for wrong-shaped late weight: {err_val_shape}"
        );

        let err_new_shape = PolicyValueNet::load_from_path(&bad_shape_late_path, Device::Cpu, None)
            .unwrap_err()
            .to_string();
        assert!(
            err_new_shape.contains("Shape mismatch")
                && err_new_shape.contains("critic.head_fc2.bias"),
            "unexpected load_from_path error for wrong-shaped late weight: {err_new_shape}"
        );

        let err_in_place_shape = dst_net.load(&bad_shape_late_path).unwrap_err().to_string();
        assert!(
            err_in_place_shape.contains("Shape mismatch")
                && err_in_place_shape.contains("critic.head_fc2.bias"),
            "unexpected load error for wrong-shaped late weight: {err_in_place_shape}"
        );
        assert_eq!(
            f32::try_from(&(&dst_net.actor_board.ws - &before_board_w).abs().max()).unwrap(),
            0.0
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn tch_vs_cpu_net_parity_student_and_teacher() {
        for (seed, arch) in [(301, TEST_SMALL_ARCH), (302, ModelArch::DEFAULT)] {
            tch::manual_seed(seed);
            let net = PolicyValueNet::new_with_arch(Device::Cpu, arch);
            let cpu = cpu_net_from_model(&net);
            let mut scratch = pukey_engine::cpu_infer::CpuScratch::new();

            let b = 4usize;
            let mut obs = vec![0.0f32; b * OBS_DIM];
            for (i, v) in obs.iter_mut().enumerate() {
                *v = ((i as f32) * 0.17).sin() * 0.5;
            }
            for row in 0..b {
                obs[row * OBS_DIM + GLOBAL_DIM + SLOT_INTACT_OFFSET] = 1.0;
                obs[row * OBS_DIM + GLOBAL_DIM + SLOT_DIM + SLOT_INTACT_OFFSET] =
                    if row % 2 == 0 { 1.0 } else { 0.0 };
                obs[row * OBS_DIM + GLOBAL_DIM + 3 * SLOT_DIM + OFFER_PRESENT_OFFSET] = 1.0;
            }
            let mut mask = vec![false; b * NUM_ACTIONS];
            mask[0] = true;
            mask[1] = true;
            mask[NUM_ACTIONS + 2] = true;
            mask[NUM_ACTIONS + 9] = true;
            mask[2 * NUM_ACTIONS + Action::LeaveSoulShop.to_index()] = true;
            mask[3 * NUM_ACTIONS + 24] = true;
            mask[3 * NUM_ACTIONS + 25] = true;

            let (t_lp, t_val) = net.infer_batch_full(&obs, &mask, b);
            let mut c_lp = vec![0.0f32; NUM_ACTIONS];
            for row in 0..b {
                let o = &obs[row * OBS_DIM..(row + 1) * OBS_DIM];
                let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let cv = cpu.infer_full_one(o, m, &mut c_lp, &mut scratch);
                let tv = t_val[row];
                assert!((cv.c - tv.c).abs() < 1e-4, "{arch:?} row {row} c diff");
                assert!((cv.n - tv.n).abs() < 1e-4, "{arch:?} row {row} n diff");
                assert!((cv.r - tv.r).abs() < 1e-4, "{arch:?} row {row} r diff");
                assert!((cv.w - tv.w).abs() < 1e-4, "{arch:?} row {row} w diff");
                assert!((cv.m - tv.m).abs() < 1e-4, "{arch:?} row {row} m diff");
                assert!(0.0 <= cv.n && cv.n <= cv.c + 1e-6 && cv.c <= 1.0 + 1e-6);
                assert!(0.0 <= cv.r && cv.r <= 1.0 + 1e-6);
                assert!(cv.n <= cv.w + 1e-6 && cv.w <= 1.0 + 1e-6 && cv.m >= 0.0);
                assert!(0.0 <= tv.n && tv.n <= tv.c + 1e-6 && tv.c <= 1.0 + 1e-6);
                assert!(0.0 <= tv.r && tv.r <= 1.0 + 1e-6);
                assert!(tv.n <= tv.w + 1e-6 && tv.w <= 1.0 + 1e-6 && tv.m >= 0.0);
                for a in 0..NUM_ACTIONS {
                    if m[a] {
                        assert!(
                            (c_lp[a] - t_lp[row * NUM_ACTIONS + a]).abs() < 1e-4,
                            "{arch:?} row {row} act {a} lp diff"
                        );
                    }
                }
            }

            let mut bv = vec![Val5::ZERO; b];
            cpu.infer_batch_critic(&obs, b, &mut bv);
            for row in 0..b {
                assert!((bv[row].c - t_val[row].c).abs() < 1e-4);
                assert!((bv[row].n - t_val[row].n).abs() < 1e-4);
                assert!((bv[row].r - t_val[row].r).abs() < 1e-4);
                assert!((bv[row].w - t_val[row].w).abs() < 1e-4);
                assert!((bv[row].m - t_val[row].m).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn bce_with_logits_exact_gradient_at_zero() {
        let z = Tensor::zeros([3], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let y = Tensor::from_slice(&[1.0f32, 0.0, 0.25]);
        let loss = bce_with_logits_unreduced(&z, &y).sum(Kind::Float);
        loss.backward();
        let grads = Vec::<f32>::try_from(&z.grad()).unwrap();
        for (i, (&g, &yt)) in grads.iter().zip([1.0f32, 0.0, 0.25].iter()).enumerate() {
            let e = 0.5 - yt;
            assert!((g - e).abs() < 1e-6, "bce idx {i}: grad={g}, expected={e}");
        }
    }

    #[test]
    fn checkpoint_save_and_load_reject_non_finite_weights_and_preserve_existing_file() {
        let dir = std::env::temp_dir().join(format!(
            "pukey_model_non_finite_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt_path = dir.join("ckpt.ot");

        let net = PolicyValueNet::new_with_arch(Device::Cpu, TEST_SMALL_ARCH);
        net.save(&ckpt_path).unwrap();
        let orig_bytes = std::fs::read(&ckpt_path).unwrap();

        {
            let mut vars = net.actor_vs.variables_.lock().unwrap();
            let first = vars.named_variables.values_mut().next().unwrap();
            tch::no_grad(|| {
                let _ = first.fill_(f64::NAN);
            });
        }
        assert!(net.check_finite().is_err());
        assert!(net.save(&ckpt_path).is_err());
        assert_eq!(std::fs::read(&ckpt_path).unwrap(), orig_bytes);
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let nan_raw_path = dir.join("nan_raw.ot");
        let mut owned: Vec<(String, Tensor)> = net
            .actor_vs
            .variables()
            .into_iter()
            .chain(net.critic_vs.variables())
            .map(|(k, v)| (k, v.to_device(Device::Cpu)))
            .collect();
        let arch_vals = [
            net.arch.hidden_dim,
            net.arch.entity_dim,
            net.arch.attn_heads,
            net.arch.token_ffn_dim,
            net.arch.entity_head_hidden,
            net.arch.critic_head_hidden,
            net.arch.ffn_dim,
        ];
        owned.push((ARCH_TENSOR_NAME.to_string(), Tensor::from_slice(&arch_vals)));
        owned.push((
            FORMAT_VERSION_TENSOR_NAME.to_string(),
            Tensor::from_slice(&[CHECKPOINT_FORMAT_VERSION]),
        ));
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &nan_raw_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&nan_raw_path, Device::Cpu, None).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
