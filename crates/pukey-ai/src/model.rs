use anyhow::{Context, Result};
use pukey_engine::cpu_infer::{
    CpuEntityTrunk, CpuNet, CpuTransformerBlock, LayerNormW, LinearW, MatrixW,
};
pub use pukey_engine::{
    BIN_WIDTH, HL_GAUSS_SIGMA, ModelArch, NUM_TOKEN_TYPES, NUM_VALUE_BINS, TARGETED_FAM_TO_UNIQUE,
    TARGETED_UNIQUE_TRICKS, VALUE_MAX, VALUE_MIN, select_greedy_action,
};
use pukey_sim::data::NUM_ACTIVE_TRICKS;
use pukey_sim::{
    FAM_RULE_DIM, FAM_RULE_PRESENT_OFFSET, FAM_RULES_OFFSET, OFFER_DIM, OFFER_FOURIER_INDICES,
    OFFER_PRESENT_OFFSET, OFFERS_OFFSET, SLOT_DIM, SLOT_FOURIER_INDICES, SLOT_INTACT_OFFSET,
    SLOTS_OFFSET, STATUS_DIM, STATUS_FOURIER_INDICES, TRICK_DIM, TRICK_PRESENT_OFFSET,
    TRICKS_OFFSET,
};
use std::collections::HashMap;
use std::f64::consts::{SQRT_2, TAU};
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

fn init_periodic_freqs(p: &nn::Path, name: &str, num_scalars: usize, k: i64) -> Tensor {
    let ku = k as usize;
    let mut vals = Vec::with_capacity(num_scalars * ku);
    for _ in 0..num_scalars {
        for j in 0..ku {
            let f = if ku <= 1 {
                0.5f32
            } else {
                (0.25 * 2.0_f64.powf(3.0 * (j as f64) / ((ku - 1) as f64))) as f32
            };
            vals.push(f);
        }
    }
    let init_t = Tensor::from_slice(&vals)
        .view([num_scalars as i64, k])
        .to_device(p.device());
    p.set_group(GROUP_NO_DECAY).var_copy(name, &init_t)
}

fn init_embed_matrix(p: &nn::Path, name: &str, rows: i64, cols: i64) -> Tensor {
    p.set_group(GROUP_NO_DECAY).var(
        name,
        &[rows, cols],
        nn::Init::Randn {
            mean: 0.0,
            stdev: 0.02,
        },
    )
}

#[inline]
fn append_periodic_features(x: &Tensor, indices: &[usize], freqs: &Tensor) -> Tensor {
    let gathered: Vec<Tensor> = indices
        .iter()
        .map(|&col| x.narrow(-1, col as i64, 1))
        .collect();
    let s = Tensor::cat(&gathered, -1).to_kind(Kind::Float);
    let f = freqs.to_kind(Kind::Float);
    let angles = s.unsqueeze(-1) * f * TAU;
    let sin_cos = Tensor::cat(&[&angles.sin(), &angles.cos()], -1);
    let mut out_sz = x.size();
    let last = out_sz.len() - 1;
    out_sz[last] = (indices.len() as i64) * 2 * freqs.size()[1];
    let scale = ((2 * freqs.size()[1]) as f64).sqrt().recip();
    let fourier = (sin_cos * scale).reshape(&out_sz).to_kind(x.kind());
    Tensor::cat(&[x, &fourier], -1)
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

/// Exact conditional negative log-likelihood for `p_nd = p_clear * sigmoid(nd_cond_logits)`:
/// `-y_clear * [ (y_nd / y_clear) log(q) + (1 - y_nd / y_clear) log(1 - q) ]`
/// `= y_nd * softplus(-z) + (y_clear - y_nd) * softplus(z)`, cleanly zeroing loss and gradient
/// whenever `y_clear == 0` while remaining exact for soft targets with `0 <= y_nd <= y_clear`.
pub fn conditional_nd_nll(nd_cond_logits: &Tensor, y_clear: &Tensor, y_nd: &Tensor) -> Tensor {
    let z = nd_cond_logits.to_kind(Kind::Float);
    let yc = y_clear.to_kind(Kind::Float).clamp(0.0, 1.0);
    let ynd = y_nd.to_kind(Kind::Float).clamp(0.0, 1.0).minimum(&yc);
    let sp_pos = z.clamp_min(0.0) + (-z.abs()).exp().log1p();
    let sp_neg = (-&z).clamp_min(0.0) + (-z.abs()).exp().log1p();
    (&ynd * sp_neg + (&yc - &ynd) * sp_pos).mean(Kind::Float)
}

/// Pre-Norm + QK-Norm Multi-Head Self-Attention + Dense SwiGLU Transformer Block.
#[derive(Debug)]
pub(crate) struct PreNormSwiGluBlock {
    arch: ModelArch,
    pub(crate) ln1: nn::LayerNorm,
    pub(crate) attn_qkv: nn::Linear,
    pub(crate) q_norm: nn::LayerNorm,
    pub(crate) k_norm: nn::LayerNorm,
    pub(crate) attn_out: nn::Linear,
    pub(crate) ln2: nn::LayerNorm,
    pub(crate) ffn_w12: nn::Linear,
    pub(crate) ffn_w3: nn::Linear,
}

impl PreNormSwiGluBlock {
    fn new(p: &nn::Path, arch: ModelArch) -> Self {
        let d = arch.d_model;
        let head_d = arch.head_dim();
        let ffn_d = arch.ffn_dim;
        let res_gain = 1.0 / (2.0 * (arch.num_layers as f64)).sqrt();

        let w_gate = nn::init(
            nn::Init::Orthogonal { gain: SQRT_2 },
            &[ffn_d, d],
            Device::Cpu,
        );
        let w_up = nn::init(
            nn::Init::Orthogonal { gain: SQRT_2 },
            &[ffn_d, d],
            Device::Cpu,
        );
        let w12_cpu = Tensor::cat(&[&w_gate, &w_up], 0);
        let w12_p = p / "ffn_w12";
        let ffn_w12 = nn::Linear {
            ws: w12_p
                .set_group(GROUP_DECAY)
                .var_copy("weight", &w12_cpu.to_device(w12_p.device())),
            bs: Some(w12_p.set_group(GROUP_NO_DECAY).var(
                "bias",
                &[2 * ffn_d],
                nn::Init::Const(0.0),
            )),
        };

        Self {
            arch,
            ln1: no_decay_ln(&(p / "ln1"), d),
            attn_qkv: ortho_linear(&(p / "attn_qkv"), d, 3 * d, 1.0),
            q_norm: no_decay_ln(&(p / "q_norm"), head_d),
            k_norm: no_decay_ln(&(p / "k_norm"), head_d),
            attn_out: ortho_linear(&(p / "attn_out"), d, d, res_gain),
            ln2: no_decay_ln(&(p / "ln2"), d),
            ffn_w12,
            ffn_w3: ortho_linear(&(p / "ffn_w3"), ffn_d, d, res_gain),
        }
    }

    fn forward(&self, tokens: &Tensor, key_mask: &Tensor, tok_valid_f: &Tensor) -> Tensor {
        let sz = tokens.size();
        let b = sz[0];
        let l = sz[1];
        let d = self.arch.d_model;
        let ffn_d = self.arch.ffn_dim;
        let heads = self.arch.attn_heads;
        let head_d = self.arch.head_dim();

        let xn_a = self.ln1.forward(tokens);
        let qkv = linear_3d(&self.attn_qkv, &xn_a).view([b, l, 3, heads, head_d]);
        let v = qkv.select(2, 2).transpose(1, 2);
        let q = self
            .q_norm
            .forward(&qkv.select(2, 0).transpose(1, 2))
            .to_kind(v.kind());
        let k = self
            .k_norm
            .forward(&qkv.select(2, 1).transpose(1, 2))
            .to_kind(v.kind());
        let scale = (head_d as f64).sqrt().recip();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let attn = scores
            .where_scalarother(key_mask, NEG_MASK_VAL)
            .softmax(-1, Kind::Float)
            .to_kind(v.kind());
        let ctx = attn.matmul(&v).transpose(1, 2).reshape([b, l, d]);
        let tokens = (tokens + linear_3d(&self.attn_out, &ctx)) * tok_valid_f;

        let xn_f = self.ln2.forward(&tokens);
        let gu = linear_3d(&self.ffn_w12, &xn_f);
        let act = gu.narrow(-1, 0, ffn_d).silu() * gu.narrow(-1, ffn_d, ffn_d);
        (tokens + linear_3d(&self.ffn_w3, &act)) * tok_valid_f
    }
}

/// 19-Token Structured Entity Transformer with Bounded Learned Fourier (`PeriodicEmbeddings`),
/// Input Token LayerNorm, Pre-Norm + QK-Norm Dense SwiGLU Blocks, and Symmetric Entity Mean Readout.
#[derive(Debug)]
pub(crate) struct EntityTransformerTrunk {
    arch: ModelArch,
    pub(crate) status_freqs: Tensor,
    pub(crate) status_enc: nn::Linear,
    pub(crate) slot_freqs: Tensor,
    pub(crate) slot_enc: nn::Linear,
    pub(crate) offer_freqs: Tensor,
    pub(crate) offer_enc: nn::Linear,
    pub(crate) trick_enc: nn::Linear,
    pub(crate) trick_id_emb: Tensor,
    pub(crate) fam_rule_enc: nn::Linear,
    pub(crate) type_emb: Tensor,
    pub(crate) in_ln: nn::LayerNorm,
    pub(crate) layers: Vec<PreNormSwiGluBlock>,
    pub(crate) final_ln: nn::LayerNorm,
    pub(crate) readout_proj: nn::Linear,
}

impl EntityTransformerTrunk {
    #[inline]
    pub(crate) const fn arch(&self) -> ModelArch {
        self.arch
    }

    fn new(p: &nn::Path, arch: ModelArch) -> Self {
        let d = arch.d_model;
        let k = arch.fourier_freqs;
        let layers = (0..arch.num_layers as usize)
            .map(|i| PreNormSwiGluBlock::new(&(p / "layers" / i), arch))
            .collect();
        Self {
            arch,
            status_freqs: init_periodic_freqs(p, "status_freqs", STATUS_FOURIER_INDICES.len(), k),
            status_enc: ortho_linear(&(p / "status_enc"), arch.status_enc_in_dim(), d, 1.0),
            slot_freqs: init_periodic_freqs(p, "slot_freqs", SLOT_FOURIER_INDICES.len(), k),
            slot_enc: ortho_linear(&(p / "slot_enc"), arch.slot_enc_in_dim(), d, 1.0),
            offer_freqs: init_periodic_freqs(p, "offer_freqs", OFFER_FOURIER_INDICES.len(), k),
            offer_enc: ortho_linear(&(p / "offer_enc"), arch.offer_enc_in_dim(), d, 1.0),
            trick_enc: ortho_linear(&(p / "trick_enc"), TRICK_DIM as i64, d, 1.0),
            trick_id_emb: init_embed_matrix(p, "trick_id_emb", NUM_ACTIVE_TRICKS as i64, d),
            fam_rule_enc: ortho_linear(&(p / "fam_rule_enc"), FAM_RULE_DIM as i64, d, 1.0),
            type_emb: init_embed_matrix(p, "type_emb", NUM_TOKEN_TYPES as i64, d),
            in_ln: no_decay_ln(&(p / "in_ln"), d),
            layers,
            final_ln: no_decay_ln(&(p / "final_ln"), d),
            readout_proj: ortho_linear(&(p / "readout_proj"), d, d, 0.5),
        }
    }

    fn forward(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        let b = obs.size()[0];
        let dev = obs.device();

        let status = obs.narrow(1, 0, STATUS_DIM as i64);
        let slots = obs
            .narrow(1, SLOTS_OFFSET as i64, (3 * SLOT_DIM) as i64)
            .view([b, 3, SLOT_DIM as i64]);
        let offers = obs
            .narrow(1, OFFERS_OFFSET as i64, (3 * OFFER_DIM) as i64)
            .view([b, 3, OFFER_DIM as i64]);
        let tricks = obs
            .narrow(
                1,
                TRICKS_OFFSET as i64,
                (NUM_ACTIVE_TRICKS * TRICK_DIM) as i64,
            )
            .view([b, NUM_ACTIVE_TRICKS as i64, TRICK_DIM as i64]);
        let fam_rules = obs
            .narrow(1, FAM_RULES_OFFSET as i64, (2 * FAM_RULE_DIM) as i64)
            .view([b, 2, FAM_RULE_DIM as i64]);

        let status_valid = Tensor::ones([b, 1], (Kind::Bool, dev));
        let slot_valid = slots.select(2, SLOT_INTACT_OFFSET as i64).gt(0.5);
        let offer_valid = offers.select(2, OFFER_PRESENT_OFFSET as i64).gt(0.5);
        let trick_valid = tricks.select(2, TRICK_PRESENT_OFFSET as i64).gt(0.5);
        let fam_valid = fam_rules.select(2, FAM_RULE_PRESENT_OFFSET as i64).gt(0.5);
        let tok_valid = Tensor::cat(
            &[
                &status_valid,
                &slot_valid,
                &offer_valid,
                &trick_valid,
                &fam_valid,
            ],
            1,
        );

        // Sanitize masked-out entity slices BEFORE periodic/linear encoders so garbage/NaN never leaks.
        let status_in =
            append_periodic_features(&status, &STATUS_FOURIER_INDICES, &self.status_freqs);
        let tok_status = self.status_enc.forward(&status_in).unsqueeze(1)
            + self.type_emb.select(0, 0).view([1, 1, -1]);
        let act_kind = tok_status.kind();
        let tok_valid_f = tok_valid.to_kind(act_kind).unsqueeze(-1);

        let slots_clean = slots.where_scalarother(&slot_valid.unsqueeze(-1), 0.0);
        let slots_in =
            append_periodic_features(&slots_clean, &SLOT_FOURIER_INDICES, &self.slot_freqs);
        let tok_slots = (linear_3d(&self.slot_enc, &slots_in)
            + self.type_emb.select(0, 1).view([1, 1, -1]))
            * slot_valid.to_kind(act_kind).unsqueeze(-1);

        let offers_clean = offers.where_scalarother(&offer_valid.unsqueeze(-1), 0.0);
        let offers_in =
            append_periodic_features(&offers_clean, &OFFER_FOURIER_INDICES, &self.offer_freqs);
        let tok_offers = (linear_3d(&self.offer_enc, &offers_in)
            + self.type_emb.select(0, 2).view([1, 1, -1]))
            * offer_valid.to_kind(act_kind).unsqueeze(-1);

        let tricks_clean = tricks.where_scalarother(&trick_valid.unsqueeze(-1), 0.0);
        let tok_tricks = (linear_3d(&self.trick_enc, &tricks_clean)
            + self.trick_id_emb.unsqueeze(0)
            + self.type_emb.select(0, 3).view([1, 1, -1]))
            * trick_valid.to_kind(act_kind).unsqueeze(-1);

        let fams_clean = fam_rules.where_scalarother(&fam_valid.unsqueeze(-1), 0.0);
        let tok_fams = (linear_3d(&self.fam_rule_enc, &fams_clean)
            + self.type_emb.select(0, 4).view([1, 1, -1]))
            * fam_valid.to_kind(act_kind).unsqueeze(-1);

        let tokens = Tensor::cat(
            &[&tok_status, &tok_slots, &tok_offers, &tok_tricks, &tok_fams],
            1,
        );
        let mut tokens = self.in_ln.forward(&tokens) * &tok_valid_f;

        let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
        for blk in &self.layers {
            tokens = blk.forward(&tokens, &key_mask, &tok_valid_f);
        }
        tokens = self.final_ln.forward(&tokens) * &tok_valid_f;

        let out_kind = tokens.kind();
        let h_status = tokens.select(1, 0);
        let ent_toks = tokens.narrow(1, 1, (pukey_sim::NUM_TOKENS - 1) as i64);
        let ent_cnt = tok_valid
            .narrow(1, 1, (pukey_sim::NUM_TOKENS - 1) as i64)
            .to_kind(out_kind)
            .sum_dim_intlist([1].as_slice(), true, out_kind)
            .clamp_min(1.0);
        let ent_mean = ent_toks.sum_dim_intlist([1].as_slice(), false, out_kind) / ent_cnt;
        let h_global = h_status + self.readout_proj.forward(&ent_mean);

        let slot_toks = tokens.narrow(1, 1, 3);
        let offer_toks = tokens.narrow(1, 4, 3);
        let trick_toks = tokens.narrow(1, 7, NUM_ACTIVE_TRICKS as i64);
        let fam_toks = tokens.narrow(1, 17, 2);
        (h_global, slot_toks, offer_toks, trick_toks, fam_toks)
    }
}

const ARCH_TENSOR_NAME: &str = "__arch__";

fn load_checkpoint_map(path: &Path) -> Result<HashMap<String, Tensor>> {
    Ok(Tensor::load_multi_with_device(path, Device::Cpu)
        .with_context(|| format!("Failed loading model checkpoint from {}", path.display()))?
        .into_iter()
        .collect())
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
        d_model: vals[0],
        num_layers: vals[1],
        attn_heads: vals[2],
        ffn_dim: vals[3],
        pair_head_hidden: vals[4],
        critic_head_hidden: vals[5],
        fourier_freqs: vals[6],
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

fn push_trunk_specs(specs: &mut Vec<(String, Vec<i64>)>, prefix: &str, arch: ModelArch) {
    let d = arch.d_model;
    let hd = arch.head_dim();
    let ffn_d = arch.ffn_dim;
    let k = arch.fourier_freqs;
    specs.push((
        format!("{prefix}.status_freqs"),
        vec![STATUS_FOURIER_INDICES.len() as i64, k],
    ));
    push_linear_specs(
        specs,
        &format!("{prefix}.status_enc"),
        arch.status_enc_in_dim(),
        d,
    );
    specs.push((
        format!("{prefix}.slot_freqs"),
        vec![SLOT_FOURIER_INDICES.len() as i64, k],
    ));
    push_linear_specs(
        specs,
        &format!("{prefix}.slot_enc"),
        arch.slot_enc_in_dim(),
        d,
    );
    specs.push((
        format!("{prefix}.offer_freqs"),
        vec![OFFER_FOURIER_INDICES.len() as i64, k],
    ));
    push_linear_specs(
        specs,
        &format!("{prefix}.offer_enc"),
        arch.offer_enc_in_dim(),
        d,
    );
    push_linear_specs(specs, &format!("{prefix}.trick_enc"), TRICK_DIM as i64, d);
    specs.push((
        format!("{prefix}.trick_id_emb"),
        vec![NUM_ACTIVE_TRICKS as i64, d],
    ));
    push_linear_specs(
        specs,
        &format!("{prefix}.fam_rule_enc"),
        FAM_RULE_DIM as i64,
        d,
    );
    specs.push((
        format!("{prefix}.type_emb"),
        vec![NUM_TOKEN_TYPES as i64, d],
    ));
    push_ln_specs(specs, &format!("{prefix}.in_ln"), d);
    for i in 0..arch.num_layers as usize {
        let lp = format!("{prefix}.layers.{i}");
        push_ln_specs(specs, &format!("{lp}.ln1"), d);
        push_linear_specs(specs, &format!("{lp}.attn_qkv"), d, 3 * d);
        push_ln_specs(specs, &format!("{lp}.q_norm"), hd);
        push_ln_specs(specs, &format!("{lp}.k_norm"), hd);
        push_linear_specs(specs, &format!("{lp}.attn_out"), d, d);
        push_ln_specs(specs, &format!("{lp}.ln2"), d);
        push_linear_specs(specs, &format!("{lp}.ffn_w12"), d, 2 * ffn_d);
        push_linear_specs(specs, &format!("{lp}.ffn_w3"), ffn_d, d);
    }
    push_ln_specs(specs, &format!("{prefix}.final_ln"), d);
    push_linear_specs(specs, &format!("{prefix}.readout_proj"), d, d);
}

fn expected_checkpoint_tensors(arch: ModelArch) -> Vec<(String, Vec<i64>)> {
    let d = arch.d_model;
    let ph = arch.pair_head_hidden;
    let ch = arch.critic_head_hidden;
    let mut specs = Vec::with_capacity(160);

    push_trunk_specs(&mut specs, "actor.trunk", arch);
    push_linear_specs(&mut specs, "actor.board", d, 2);
    push_linear_specs(&mut specs, "actor.trick_family", d, 12);
    push_linear_specs(&mut specs, "actor.pair_fc1", 4 * d, ph);
    push_linear_specs(&mut specs, "actor.pair_fc2", ph, 5);
    push_linear_specs(&mut specs, "actor.slot_fc1", 2 * d, ph);
    push_linear_specs(&mut specs, "actor.slot_fc2", ph, 1);
    push_linear_specs(&mut specs, "actor.discard_trick_fc1", 2 * d, ph);
    push_linear_specs(&mut specs, "actor.discard_trick_fc2", ph, 1);
    push_linear_specs(&mut specs, "actor.discard_buff", d, 5);
    push_linear_specs(&mut specs, "actor.fam_rule", 2 * d, 2);
    push_linear_specs(&mut specs, "actor.shop_decision", d, 2);
    push_linear_specs(&mut specs, "actor.offer_fc1", 2 * d, ph);
    push_linear_specs(&mut specs, "actor.offer_fc2", ph, 1);

    push_trunk_specs(&mut specs, "critic.trunk", arch);
    push_linear_specs(&mut specs, "critic.value_fc1", d, ch);
    push_linear_specs(&mut specs, "critic.value_fc2", ch, NUM_VALUE_BINS);
    push_linear_specs(&mut specs, "critic.survival_fc1", d, ch);
    push_linear_specs(&mut specs, "critic.survival_fc2", ch, 3);
    specs
}

fn validate_checkpoint_map(
    loaded: &HashMap<String, Tensor>,
    path: &Path,
    expected_arch: Option<ModelArch>,
) -> Result<ModelArch> {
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
    }
    Ok(ckpt_arch)
}

#[inline]
fn project_entity_head(
    fc1: &nn::Linear,
    h: &Tensor,
    toks: &Tensor,
    b: i64,
    n_ent: i64,
    d: i64,
    ph: i64,
) -> Tensor {
    let wh = fc1.ws.narrow(1, 0, d);
    let wt = fc1.ws.narrow(1, d, d);
    (h.linear(&wh, fc1.bs.as_ref()).unsqueeze(1)
        + toks
            .reshape([b * n_ent, d])
            .linear::<Tensor>(&wt, None)
            .view([b, n_ent, ph]))
    .silu()
}

/// Split Actor/Critic Network with 19-Token Pre-Norm + QK-Norm Entity Transformer,
/// Bounded Learned Fourier Scalar Encoders, Symmetric Entity Mean Readout, Relational
/// Policy Heads, and Conditional Survival Critic (`p_nd = p_clear * sigmoid(nd_cond_logits)`).
#[derive(Debug)]
pub struct PolicyValueNet {
    arch: ModelArch,
    pub actor_vs: nn::VarStore,
    pub critic_vs: nn::VarStore,
    pub(crate) actor_trunk: EntityTransformerTrunk,
    pub(crate) actor_board: nn::Linear,
    pub(crate) actor_trick_family: nn::Linear,
    pub(crate) actor_pair_fc1: nn::Linear,
    pub(crate) actor_pair_fc2: nn::Linear,
    pub(crate) actor_slot_fc1: nn::Linear,
    pub(crate) actor_slot_fc2: nn::Linear,
    pub(crate) actor_discard_trick_fc1: nn::Linear,
    pub(crate) actor_discard_trick_fc2: nn::Linear,
    pub(crate) actor_discard_buff: nn::Linear,
    pub(crate) actor_fam_rule: nn::Linear,
    pub(crate) actor_shop_decision: nn::Linear,
    pub(crate) actor_offer_fc1: nn::Linear,
    pub(crate) actor_offer_fc2: nn::Linear,
    pub(crate) critic_trunk: EntityTransformerTrunk,
    pub(crate) value_fc1: nn::Linear,
    pub(crate) value_fc2: nn::Linear,
    pub(crate) survival_fc1: nn::Linear,
    pub(crate) survival_fc2: nn::Linear,
    bin_centers: Tensor,
}

impl PolicyValueNet {
    pub fn new_with_arch(device: Device, arch: ModelArch) -> Self {
        arch.validate().expect("invalid ModelArch");
        let d = arch.d_model;
        let ph = arch.pair_head_hidden;
        let ch = arch.critic_head_hidden;

        let actor_vs = nn::VarStore::new(device);
        let critic_vs = nn::VarStore::new(device);
        let ar = actor_vs.root() / "actor";
        let cr = critic_vs.root() / "critic";

        Self {
            arch,
            actor_trunk: EntityTransformerTrunk::new(&(&ar / "trunk"), arch),
            actor_board: ortho_linear(&(&ar / "board"), d, 2, 0.01),
            actor_trick_family: ortho_linear(&(&ar / "trick_family"), d, 12, 0.01),
            actor_pair_fc1: ortho_linear(&(&ar / "pair_fc1"), 4 * d, ph, SQRT_2),
            actor_pair_fc2: ortho_linear(&(&ar / "pair_fc2"), ph, 5, 0.01),
            actor_slot_fc1: ortho_linear(&(&ar / "slot_fc1"), 2 * d, ph, SQRT_2),
            actor_slot_fc2: ortho_linear(&(&ar / "slot_fc2"), ph, 1, 0.01),
            actor_discard_trick_fc1: ortho_linear(&(&ar / "discard_trick_fc1"), 2 * d, ph, SQRT_2),
            actor_discard_trick_fc2: ortho_linear(&(&ar / "discard_trick_fc2"), ph, 1, 0.01),
            actor_discard_buff: ortho_linear(&(&ar / "discard_buff"), d, 5, 0.01),
            actor_fam_rule: ortho_linear(&(&ar / "fam_rule"), 2 * d, 2, 0.01),
            actor_shop_decision: ortho_linear(&(&ar / "shop_decision"), d, 2, 0.01),
            actor_offer_fc1: ortho_linear(&(&ar / "offer_fc1"), 2 * d, ph, SQRT_2),
            actor_offer_fc2: ortho_linear(&(&ar / "offer_fc2"), ph, 1, 0.01),
            critic_trunk: EntityTransformerTrunk::new(&(&cr / "trunk"), arch),
            value_fc1: ortho_linear(&(&cr / "value_fc1"), d, ch, SQRT_2),
            value_fc2: ortho_linear(&(&cr / "value_fc2"), ch, NUM_VALUE_BINS, 0.01),
            survival_fc1: ortho_linear(&(&cr / "survival_fc1"), d, ch, SQRT_2),
            survival_fc2: ortho_linear(&(&cr / "survival_fc2"), ch, 3, 0.01),
            bin_centers: make_value_bin_centers(device),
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
            self.arch.d_model,
            self.arch.num_layers,
            self.arch.attn_heads,
            self.arch.ffn_dim,
            self.arch.pair_head_hidden,
            self.arch.critic_head_hidden,
            self.arch.fourier_freqs,
        ];
        owned.push((ARCH_TENSOR_NAME.to_string(), Tensor::from_slice(&arch_vals)));
        owned.sort_by(|a, b| a.0.cmp(&b.0));
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, path)
            .with_context(|| format!("Failed saving model checkpoint to {}", path.display()))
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

    /// Factorized hierarchical actor log-probabilities `[B, 48]`.
    pub fn forward_actor(&self, obs: &Tensor, mask_bool: &Tensor) -> Tensor {
        let b = obs.size()[0];
        let d = self.arch.d_model;
        let ph = self.arch.pair_head_hidden;
        let (h_a, slot_toks, offer_toks, trick_toks, fam_toks) = self.actor_trunk.forward(obs);

        // 1. BoardReroll (0..2)
        let lp_board =
            masked_log_softmax(&self.actor_board.forward(&h_a), &mask_bool.narrow(1, 0, 2));

        // 2. TrickPhase (2..24): log P(family) + log P(slot | family) using Trick x Slot pair head.
        // Stack slices on-device (no CPU->GPU index copy, safe inside CUDA Graph capture).
        let targeted: Vec<Tensor> = TARGETED_UNIQUE_TRICKS
            .iter()
            .map(|&t| trick_toks.select(1, t as i64))
            .collect();
        let t_u = Tensor::stack(&targeted, 1);
        let pw = &self.actor_pair_fc1.ws;
        let wh = pw.narrow(1, 0, d);
        let wt = pw.narrow(1, d, d);
        let ws = pw.narrow(1, 2 * d, d);
        let wp = pw.narrow(1, 3 * d, d);
        let u_h = h_a
            .linear(&wh, self.actor_pair_fc1.bs.as_ref())
            .view([b, 1, 1, ph]);
        let u_t = t_u
            .reshape([b * 4, d])
            .linear::<Tensor>(&wt, None)
            .view([b, 4, 1, ph]);
        let u_s = slot_toks
            .reshape([b * 3, d])
            .linear::<Tensor>(&ws, None)
            .view([b, 1, 3, ph]);
        let prod = t_u.unsqueeze(2) * slot_toks.unsqueeze(1);
        let u_p = prod
            .reshape([b * 12, d])
            .linear::<Tensor>(&wp, None)
            .view([b, 4, 3, ph]);
        let pair_h = (u_h + u_t + u_s + u_p).silu();
        let pair_raw = self
            .actor_pair_fc2
            .forward(&pair_h.view([b * 12, ph]))
            .view([b, 4, 3, 5]);
        let fam_slices: Vec<Tensor> = (0..5)
            .map(|f| {
                pair_raw
                    .select(1, TARGETED_FAM_TO_UNIQUE[f] as i64)
                    .select(2, f as i64)
            })
            .collect();
        let trick_slot_logits = Tensor::stack(&fam_slices, 1);

        let mask_trick_global = mask_bool.narrow(1, 2, 7);
        let mask_trick_slots = mask_bool.narrow(1, 9, 15).view([b, 5, 3]);
        let mask_slot_fam = mask_trick_slots.any_dim(2, false);
        let fam_mask = Tensor::cat(&[&mask_trick_global, &mask_slot_fam], 1);
        let fam_lp = masked_log_softmax(&self.actor_trick_family.forward(&h_a), &fam_mask);
        let within_slot_lp = masked_log_softmax(&trick_slot_logits, &mask_trick_slots);
        let slot_joint_lp =
            (fam_lp.narrow(1, 7, 5).unsqueeze(-1) + within_slot_lp).reshape([b, 15]);

        // 3. SelectGlass (24..27)
        let sg_h = project_entity_head(&self.actor_slot_fc1, &h_a, &slot_toks, b, 3, d, ph);
        let sg_logits = linear_3d(&self.actor_slot_fc2, &sg_h).squeeze_dim(-1);
        let lp_sg = masked_log_softmax(&sg_logits, &mask_bool.narrow(1, 24, 3));

        // 4. DiscardExcess (27..42): 10 trick tokens + 5 buff/debuff logits
        let disc_t_h = project_entity_head(
            &self.actor_discard_trick_fc1,
            &h_a,
            &trick_toks,
            b,
            NUM_ACTIVE_TRICKS as i64,
            d,
            ph,
        );
        let disc_t_logits = linear_3d(&self.actor_discard_trick_fc2, &disc_t_h).squeeze_dim(-1);
        let disc_b_logits = self.actor_discard_buff.forward(&h_a);
        let disc_logits = Tensor::cat(&[&disc_t_logits, &disc_b_logits], 1);
        let lp_disc = masked_log_softmax(&disc_logits, &mask_bool.narrow(1, 27, 15));

        // 5. FamRuleSuggest (42..44): conditioned on [h_global, pending_fam_tok]
        let pending_fam = fam_toks.select(1, 1);
        let fr_in = Tensor::cat(&[&h_a, &pending_fam], 1);
        let lp_fam = masked_log_softmax(
            &self.actor_fam_rule.forward(&fr_in),
            &mask_bool.narrow(1, 42, 2),
        );

        // 6. SoulShop (44..48): log P(Buy/Leave) + log P(offer | Buy)
        let offer_h = project_entity_head(&self.actor_offer_fc1, &h_a, &offer_toks, b, 3, d, ph);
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

    /// Inference-only Actor forward writing `[B, 48]` log-probs directly into `out_lp`.
    /// Acquires `CudaAutocastDisableGuard` on CUDA so inference stays FP32 inside outer BF16 scopes.
    pub fn forward_actor_into(&self, obs: &Tensor, mask_bool: &Tensor, out_lp: &Tensor) {
        let dev = self.device();
        assert_eq!(obs.device(), dev);
        assert_eq!(mask_bool.device(), dev);
        assert_eq!(out_lp.device(), dev);
        let _fp32_guard = dev
            .is_cuda()
            .then(pukey_cuda::CudaAutocastDisableGuard::enter);
        let lp = self.forward_actor(obs, mask_bool);
        out_lp.shallow_clone().copy_(&lp);
    }

    /// Inference-only Critic forward writing packed `[B, 4]`
    /// (`[v_rounds, v_round, p_clear, p_nd]`, with `p_nd = p_clear * sigmoid(nd_cond_logits)`)
    /// directly into `out_crit`.
    pub fn forward_critic_into(&self, obs: &Tensor, out_crit: &Tensor) {
        let dev = self.device();
        assert_eq!(obs.device(), dev);
        assert_eq!(out_crit.device(), dev);
        let _fp32_guard = dev
            .is_cuda()
            .then(pukey_cuda::CudaAutocastDisableGuard::enter);
        let (_, v, rl, cl, nl) = self.forward_critic(obs);
        let pc = cl.sigmoid();
        let pnd = &pc * nl.sigmoid();
        let packed = Tensor::stack(&[&v, &rl.sigmoid(), &pc, &pnd], -1);
        out_crit.shallow_clone().copy_(&packed);
    }

    /// Training-oriented Critic forward returning
    /// `(value_logits: [B, 65], round_logits: [B], clear_logits: [B], nd_cond_logits: [B])`.
    pub fn forward_critic_logits(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor, Tensor) {
        let (h_c, _, _, _, _) = self.critic_trunk.forward(obs);
        let value_logits = self.value_fc2.forward(&self.value_fc1.forward(&h_c).silu());
        let surv_logits = self
            .survival_fc2
            .forward(&self.survival_fc1.forward(&h_c).silu());
        let round_logits = surv_logits.select(1, 0);
        let clear_logits = surv_logits.select(1, 1);
        let nd_cond_logits = surv_logits.select(1, 2);
        (value_logits, round_logits, clear_logits, nd_cond_logits)
    }

    /// Returns `(value_logits: [B, 65], v_rounds: [B], round_logits: [B], clear_logits: [B], nd_cond_logits: [B])`.
    pub fn forward_critic(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        let (value_logits, round_logits, clear_logits, nd_cond_logits) =
            self.forward_critic_logits(obs);
        let values = value_logits
            .softmax(-1, Kind::Float)
            .matmul(&self.bin_centers);
        (
            value_logits,
            values,
            round_logits,
            clear_logits,
            nd_cond_logits,
        )
    }

    /// Returns `(log_probs: [B, 48], value_logits: [B, 65], v_rounds: [B], round_logits: [B], clear_logits: [B], nd_cond_logits: [B])`.
    pub fn forward_all(
        &self,
        obs: &Tensor,
        mask_bool: &Tensor,
    ) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor) {
        let log_probs = self.forward_actor(obs, mask_bool);
        let (value_logits, values, round_logits, clear_logits, nd_cond_logits) =
            self.forward_critic(obs);
        (
            log_probs,
            value_logits,
            values,
            round_logits,
            clear_logits,
            nd_cond_logits,
        )
    }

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
            let (lp, _, v, rnd_l, clr_l, nd_cond_l) = self.forward_all(&obs_t, &mask_t);
            let rnd_p = rnd_l.sigmoid();
            let clr_p = clr_l.sigmoid();
            let nd_p = &clr_p * nd_cond_l.sigmoid();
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

fn matrix_from_tch(t: &Tensor) -> MatrixW {
    let sz = t.size();
    assert_eq!(sz.len(), 2);
    let rows = sz[0] as usize;
    let cols = sz[1] as usize;
    let data = tch::no_grad(|| {
        let cpu = t.to_device(Device::Cpu).contiguous().flatten(0, -1);
        Vec::<f32>::try_from(&cpu).expect("matrix tensor to Vec<f32>")
    });
    MatrixW::new(rows, cols, data).expect("valid tch matrix shapes")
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

fn block_from_tch(b: &PreNormSwiGluBlock) -> CpuTransformerBlock {
    CpuTransformerBlock::new(
        ln_from_tch(&b.ln1),
        linear_from_tch(&b.attn_qkv),
        ln_from_tch(&b.q_norm),
        ln_from_tch(&b.k_norm),
        linear_from_tch(&b.attn_out),
        ln_from_tch(&b.ln2),
        linear_from_tch(&b.ffn_w12),
        linear_from_tch(&b.ffn_w3),
        b.arch,
    )
    .expect("valid tch transformer block")
}

fn trunk_from_tch(t: &EntityTransformerTrunk) -> CpuEntityTrunk {
    let layers = t.layers.iter().map(block_from_tch).collect();
    CpuEntityTrunk::new(
        matrix_from_tch(&t.status_freqs),
        linear_from_tch(&t.status_enc),
        matrix_from_tch(&t.slot_freqs),
        linear_from_tch(&t.slot_enc),
        matrix_from_tch(&t.offer_freqs),
        linear_from_tch(&t.offer_enc),
        linear_from_tch(&t.trick_enc),
        matrix_from_tch(&t.trick_id_emb),
        linear_from_tch(&t.fam_rule_enc),
        matrix_from_tch(&t.type_emb),
        ln_from_tch(&t.in_ln),
        layers,
        ln_from_tch(&t.final_ln),
        linear_from_tch(&t.readout_proj),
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
        linear_from_tch(&net.actor_pair_fc1),
        linear_from_tch(&net.actor_pair_fc2),
        linear_from_tch(&net.actor_slot_fc1),
        linear_from_tch(&net.actor_slot_fc2),
        linear_from_tch(&net.actor_discard_trick_fc1),
        linear_from_tch(&net.actor_discard_trick_fc2),
        linear_from_tch(&net.actor_discard_buff),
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

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::{NUM_ACTIONS, OBS_DIM, SLOT_EXP_ALC_OFFSET, action::Action};

    const SMALL_ARCH: ModelArch = ModelArch {
        d_model: 64,
        num_layers: 2,
        attn_heads: 4,
        ffn_dim: 128,
        pair_head_hidden: 32,
        critic_head_hidden: 64,
        fourier_freqs: 4,
    };

    #[test]
    fn v11_default_forward_shapes_finite_and_into_parity() {
        tch::manual_seed(101);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::V11_DEFAULT);
        assert_eq!(net.arch(), ModelArch::V11_DEFAULT);

        let obs = Tensor::randn([4, OBS_DIM as i64], (Kind::Float, Device::Cpu));
        let mut mask_raw = [false; 4 * NUM_ACTIONS];
        mask_raw[0] = true;
        mask_raw[1] = true;
        mask_raw[NUM_ACTIONS + 2] = true;
        mask_raw[NUM_ACTIONS + 9] = true;
        mask_raw[NUM_ACTIONS + 18] = true;
        mask_raw[NUM_ACTIONS + 21] = true;
        mask_raw[2 * NUM_ACTIONS + Action::LeaveSoulShop.to_index()] = true;
        mask_raw[3 * NUM_ACTIONS + 24] = true;
        mask_raw[3 * NUM_ACTIONS + 25] = true;
        let mask_t = Tensor::from_slice(&mask_raw).view([4, NUM_ACTIONS as i64]);

        let (lp, v_logits, vals, rnd_l, clr_l, nd_cond_l) =
            tch::no_grad(|| net.forward_all(&obs, &mask_t));
        assert_eq!(lp.size(), [4, NUM_ACTIONS as i64]);
        assert_eq!(v_logits.size(), [4, NUM_VALUE_BINS]);
        assert_eq!(vals.size(), [4]);
        assert_eq!(rnd_l.size(), [4]);
        assert_eq!(clr_l.size(), [4]);
        assert_eq!(nd_cond_l.size(), [4]);
        for t in [&lp, &v_logits, &vals, &rnd_l, &clr_l, &nd_cond_l] {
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
            net.forward_actor_into(&obs, &mask_t, &out_lp);
            net.forward_critic_into(&obs, &out_crit);
        });
        assert!(f32::try_from(&(&lp - &out_lp).abs().max()).unwrap() < 1e-5);
        let pc = clr_l.sigmoid();
        let pnd = &pc * nd_cond_l.sigmoid();
        let expected_crit = Tensor::stack(&[&vals, &rnd_l.sigmoid(), &pc, &pnd], -1);
        assert!(f32::try_from(&(&expected_crit - &out_crit).abs().max()).unwrap() < 1e-5);
        let crit_vec = Vec::<f32>::try_from(&out_crit.flatten(0, -1)).unwrap();
        for r in 0..4 {
            let p_clear = crit_vec[r * 4 + 2];
            let p_nd = crit_vec[r * 4 + 3];
            assert!(p_nd >= 0.0 && p_nd <= p_clear + 1e-6 && p_clear <= 1.0);
        }
    }

    #[test]
    fn cuda_into_forward_runs_fp32_under_bf16_autocast() {
        if !pukey_cuda::is_available() {
            return;
        }
        tch::manual_seed(102);
        let dev = Device::Cuda(0);
        let net = PolicyValueNet::new_with_arch(dev, ModelArch::V11_DEFAULT);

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

        let (lp, _, vals, rnd_l, clr_l, nd_cond_l) =
            tch::no_grad(|| net.forward_all(&obs, &mask_t));
        let pc = clr_l.sigmoid();
        let pnd = &pc * nd_cond_l.sigmoid();
        let expected_crit = Tensor::stack(&[&vals, &rnd_l.sigmoid(), &pc, &pnd], -1);

        let out_lp = Tensor::zeros([4, NUM_ACTIONS as i64], (Kind::Float, dev));
        let out_crit = Tensor::zeros([4, 4], (Kind::Float, dev));
        tch::no_grad(|| {
            let _bf16 = pukey_cuda::AutocastBf16Guard::enter();
            net.forward_actor_into(&obs, &mask_t, &out_lp);
            net.forward_critic_into(&obs, &out_crit);
        });
        assert_eq!(out_lp.kind(), Kind::Float);
        assert_eq!(out_crit.kind(), Kind::Float);
        assert!(f32::try_from(&(&lp - &out_lp).abs().max().to_device(Device::Cpu)).unwrap() < 1e-4);
        assert!(
            f32::try_from(
                &(&expected_crit - &out_crit)
                    .abs()
                    .max()
                    .to_device(Device::Cpu)
            )
            .unwrap()
                < 1e-4
        );
    }

    #[test]
    fn conditional_nd_nll_zero_grad_when_not_cleared_and_bayes_optimal() {
        let z = Tensor::from_slice(&[-50.0f32, 0.0, 50.0]).set_requires_grad(true);
        let yc = Tensor::from_slice(&[0.0f32, 0.0, 0.0]);
        let ynd = Tensor::from_slice(&[0.0f32, 0.0, 0.0]);
        let loss0 = conditional_nd_nll(&z, &yc, &ynd);
        assert_eq!(f32::try_from(&loss0).unwrap(), 0.0);
        loss0.backward();
        assert_eq!(f32::try_from(&z.grad().abs().max()).unwrap(), 0.0);

        // Extreme logits stay finite.
        let z_ext = Tensor::from_slice(&[-1.0e4f32, 1.0e4f32]).set_requires_grad(true);
        let yc_ext = Tensor::from_slice(&[1.0f32, 1.0f32]);
        let ynd_ext = Tensor::from_slice(&[0.0f32, 1.0f32]);
        let loss_ext = conditional_nd_nll(&z_ext, &yc_ext, &ynd_ext);
        assert!(bool::try_from(&loss_ext.isfinite()).unwrap());
        loss_ext.backward();
        assert!(bool::try_from(&z_ext.grad().isfinite().all()).unwrap());

        // Soft target stationary point: sigmoid(z*) = y_nd / y_clear = 0.25.
        let mut z_opt = Tensor::zeros([1], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let yc_s = Tensor::from_slice(&[0.8f32]);
        let ynd_s = Tensor::from_slice(&[0.2f32]);
        for _ in 0..400 {
            let l = conditional_nd_nll(&z_opt, &yc_s, &ynd_s);
            z_opt.zero_grad();
            l.backward();
            let g = z_opt.grad();
            tch::no_grad(|| {
                let _ = z_opt.shallow_clone().g_sub_(&(&g * 0.5));
            });
        }
        let p_hat = f32::try_from(&z_opt.sigmoid()).unwrap();
        assert!((p_hat - 0.25).abs() < 1e-3, "p_hat={p_hat}");
    }

    #[test]
    fn pre_norm_qk_norm_step1_gradient_flow_zero_entities_and_stability() {
        tch::manual_seed(301);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, SMALL_ARCH);

        let obs = Tensor::randn([4, OBS_DIM as i64], (Kind::Float, Device::Cpu));
        let mut mask_raw = [false; 4 * NUM_ACTIONS];
        for r in 0..4 {
            mask_raw[r * NUM_ACTIONS + 9] = true;
            mask_raw[r * NUM_ACTIONS + 10] = true;
            mask_raw[r * NUM_ACTIONS + 24] = true;
        }
        let mask_t = Tensor::from_slice(&mask_raw).view([4, NUM_ACTIONS as i64]);

        let assert_trunk_grads = |label: &str, trunk: &EntityTransformerTrunk| {
            for (name, t) in [
                ("in_ln.w", trunk.in_ln.ws.as_ref().unwrap()),
                ("readout_proj.w", &trunk.readout_proj.ws),
                ("final_ln.w", trunk.final_ln.ws.as_ref().unwrap()),
                ("status_freqs", &trunk.status_freqs),
            ] {
                let g = t.grad();
                assert!(
                    g.defined() && bool::try_from(&g.isfinite().all()).unwrap(),
                    "{label} {name} non-finite or undefined grad"
                );
                let mx = f32::try_from(&g.abs().max()).unwrap();
                assert!(mx > 1e-7, "{label} {name} step-1 grad max={mx}");
            }
            for (i, blk) in trunk.layers.iter().enumerate() {
                for (name, t) in [
                    ("ln1.w", blk.ln1.ws.as_ref().unwrap()),
                    ("q_norm.w", blk.q_norm.ws.as_ref().unwrap()),
                    ("k_norm.w", blk.k_norm.ws.as_ref().unwrap()),
                    ("attn_qkv.w", &blk.attn_qkv.ws),
                    ("attn_out.w", &blk.attn_out.ws),
                    ("ln2.w", blk.ln2.ws.as_ref().unwrap()),
                    ("ffn_w12.w", &blk.ffn_w12.ws),
                    ("ffn_w3.w", &blk.ffn_w3.ws),
                ] {
                    let g = t.grad();
                    assert!(
                        g.defined() && bool::try_from(&g.isfinite().all()).unwrap(),
                        "{label} layer {i} {name} non-finite or undefined grad"
                    );
                    let mx = f32::try_from(&g.abs().max()).unwrap();
                    assert!(mx > 1e-7, "{label} layer {i} {name} step-1 grad max={mx}");
                }
            }
        };

        let zero_vs_grads = |vs: &nn::VarStore| {
            let vars = vs.variables_.lock().unwrap();
            for v in &vars.trainable_variables {
                v.tensor.shallow_clone().zero_grad();
            }
        };

        // 1. Step-1 non-zero finite gradients across Actor and Critic trunks.
        let lp = net.forward_actor(&obs, &mask_t);
        let a_loss = lp.select(1, 9).mean(Kind::Float);
        zero_vs_grads(&net.actor_vs);
        a_loss.backward();
        assert_trunk_grads("actor", &net.actor_trunk);

        let (_, v_pred, rl, cl, nl) = net.forward_critic(&obs);
        let c_loss = v_pred.mean(Kind::Float)
            + rl.mean(Kind::Float)
            + cl.mean(Kind::Float)
            + nl.mean(Kind::Float);
        zero_vs_grads(&net.critic_vs);
        c_loss.backward();
        assert_trunk_grads("critic", &net.critic_trunk);

        // 2. Zero-valid-entity edge case (only Status valid; all 18 entity tokens invalid).
        let mut obs_zero_vec = vec![0.0f32; 2 * OBS_DIM];
        obs_zero_vec[0] = 1.0; // BoardReroll
        obs_zero_vec[6] = 0.2;
        obs_zero_vec[OBS_DIM] = 1.0;
        obs_zero_vec[OBS_DIM + 6] = 0.7;
        let obs_zero = Tensor::from_slice(&obs_zero_vec).view([2, OBS_DIM as i64]);
        let mut zmask_raw = [false; 2 * NUM_ACTIONS];
        zmask_raw[0] = true;
        zmask_raw[1] = true;
        zmask_raw[NUM_ACTIONS] = true;
        zmask_raw[NUM_ACTIONS + 1] = true;
        let zmask = Tensor::from_slice(&zmask_raw).view([2, NUM_ACTIONS as i64]);
        zero_vs_grads(&net.actor_vs);
        zero_vs_grads(&net.critic_vs);
        let zlp = net.forward_actor(&obs_zero, &zmask);
        let (_, zv, zrl, zcl, znl) = net.forward_critic(&obs_zero);
        for t in [&zlp, &zv, &zrl, &zcl, &znl] {
            assert!(bool::try_from(&t.isfinite().all()).unwrap());
        }
        zlp.select(1, 0).mean(Kind::Float).backward();
        (zv.mean(Kind::Float)
            + zrl.mean(Kind::Float)
            + zcl.mean(Kind::Float)
            + znl.mean(Kind::Float))
        .backward();
        for (_, v) in net
            .actor_vs
            .variables()
            .into_iter()
            .chain(net.critic_vs.variables())
        {
            let g = v.grad();
            if g.defined() {
                assert!(bool::try_from(&g.isfinite().all()).unwrap());
            }
        }

        // 3. 30 steps of FlatAdamW (lr=3e-4, max_norm=0.5) on V11_DEFAULT stay finite and bounded.
        let stab_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::V11_DEFAULT);
        let mut actor_opt = crate::optim::FlatAdamW::new(&stab_net.actor_vs, 1.0e-4);
        let mut critic_opt = crate::optim::FlatAdamW::new(&stab_net.critic_vs, 1.0e-4);
        let bin_edges = make_value_bin_edges(Device::Cpu);
        let s_obs = Tensor::randn([8, OBS_DIM as i64], (Kind::Float, Device::Cpu));
        let mut s_mask_raw = [false; 8 * NUM_ACTIONS];
        for r in 0..8 {
            s_mask_raw[r * NUM_ACTIONS + 2] = true;
            s_mask_raw[r * NUM_ACTIONS + 9] = true;
            s_mask_raw[r * NUM_ACTIONS + 10] = true;
        }
        let s_mask = Tensor::from_slice(&s_mask_raw).view([8, NUM_ACTIONS as i64]);
        let s_act = Tensor::from_slice(&[2i64, 9, 10, 2, 9, 10, 2, 9]).unsqueeze(-1);
        let s_adv = Tensor::from_slice(&[1.0f32, -0.5, 0.7, -0.8, 1.2, -0.3, 0.4, -1.0]);
        let s_ret = Tensor::from_slice(&[10.0f32, 25.0, 40.0, 55.0, 70.0, 15.0, 35.0, 80.0]);
        let s_target_probs = hl_gauss_targets(&s_ret, &bin_edges);
        let s_rnd_y = Tensor::from_slice(&[1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        let s_clr_y = Tensor::from_slice(&[0.0f32, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        let s_nd_y = Tensor::from_slice(&[0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

        for _ in 0..30 {
            let slp = stab_net.forward_actor(&s_obs, &s_mask);
            let old_lp = slp.detach();
            let ratio = (&slp - &old_lp)
                .gather(1, &s_act, false)
                .squeeze_dim(-1)
                .exp();
            let a_step_loss = -(&ratio * &s_adv).mean(Kind::Float);
            actor_opt.backward_step(&a_step_loss, 3.0e-4, 0.5);

            let (vl, rl, cl, nl) = stab_net.forward_critic_logits(&s_obs);
            let v_loss = -(&s_target_probs * vl.log_softmax(-1, Kind::Float))
                .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                .mean(Kind::Float);
            let r_loss =
                (rl.clamp_min(0.0) - &rl * &s_rnd_y + (-rl.abs()).exp().log1p()).mean(Kind::Float);
            let c_loss =
                (cl.clamp_min(0.0) - &cl * &s_clr_y + (-cl.abs()).exp().log1p()).mean(Kind::Float);
            let n_loss = conditional_nd_nll(&nl, &s_clr_y, &s_nd_y);
            let c_step_loss = v_loss + r_loss + c_loss + n_loss;
            critic_opt.backward_step(&c_step_loss, 3.0e-4, 0.5);
        }

        for (name, t) in stab_net
            .actor_vs
            .variables()
            .into_iter()
            .chain(stab_net.critic_vs.variables())
        {
            assert!(
                bool::try_from(&t.isfinite().all()).unwrap(),
                "non-finite param {name} after 30 FlatAdamW steps"
            );
        }
        let (final_lp, final_vl, final_v, final_rl, final_cl, final_nl) =
            tch::no_grad(|| stab_net.forward_all(&s_obs, &s_mask));
        for (name, t) in [
            ("lp", &final_lp),
            ("vl", &final_vl),
            ("v", &final_v),
            ("rl", &final_rl),
            ("cl", &final_cl),
            ("nl", &final_nl),
        ] {
            assert!(
                bool::try_from(&t.isfinite().all()).unwrap(),
                "non-finite output {name} after 30 FlatAdamW steps"
            );
        }
        let max_valid_lp = f32::try_from(
            &final_lp
                .where_self(&s_mask, &Tensor::zeros([1], (Kind::Float, Device::Cpu)))
                .abs()
                .max(),
        )
        .unwrap();
        let max_vl = f32::try_from(&final_vl.abs().max()).unwrap();
        assert!(
            max_valid_lp < 20.0 && max_vl < 20.0,
            "logits blew up: max_valid_lp={max_valid_lp}, max_vl={max_vl}"
        );
    }

    #[test]
    fn slot_and_offer_permutation_equivariance() {
        tch::manual_seed(401);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, SMALL_ARCH);

        // Permute slots (0, 1, 2) -> (2, 0, 1)
        let mut obs_a = vec![0.0f32; OBS_DIM];
        obs_a[2] = 1.0; // SelectGlass
        obs_a[6] = 0.25;
        let mut obs_b = obs_a.clone();
        let perm = [2usize, 0, 1];
        for s in 0..3 {
            let src = SLOTS_OFFSET + s * SLOT_DIM;
            obs_a[src + SLOT_INTACT_OFFSET] = 1.0;
            obs_a[src + SLOT_EXP_ALC_OFFSET] = 0.1 * (s as f32 + 1.0);
            obs_a[src + 20] = 0.2 * (s as f32);
        }
        for (new_s, &old_s) in perm.iter().enumerate() {
            let src = SLOTS_OFFSET + old_s * SLOT_DIM;
            let dst = SLOTS_OFFSET + new_s * SLOT_DIM;
            obs_b[dst..dst + SLOT_DIM].copy_from_slice(&obs_a[src..src + SLOT_DIM]);
        }
        let mut mask = vec![false; 2 * NUM_ACTIONS];
        for s in 24..27 {
            mask[s] = true;
            mask[NUM_ACTIONS + s] = true;
        }
        let mut pair = Vec::with_capacity(2 * OBS_DIM);
        pair.extend_from_slice(&obs_a);
        pair.extend_from_slice(&obs_b);
        let (lp, v, _, pc, pnd) = net.infer_batch_full(&pair, &mask, 2);
        assert!((v[0] - v[1]).abs() < 1e-4);
        assert!((pc[0] - pc[1]).abs() < 1e-5);
        assert!((pnd[0] - pnd[1]).abs() < 1e-5);
        for (new_s, &old_s) in perm.iter().enumerate() {
            assert!(
                (lp[NUM_ACTIONS + 24 + new_s] - lp[24 + old_s]).abs() < 1e-5,
                "slot permutation equivariance mismatch"
            );
        }

        // Permute offers (0, 1, 2) -> (1, 2, 0)
        let mut shop_a = vec![0.0f32; OBS_DIM];
        shop_a[5] = 1.0;
        let mut shop_b = shop_a.clone();
        let operm = [1usize, 2, 0];
        for k in 0..3 {
            let src = OFFERS_OFFSET + k * OFFER_DIM;
            shop_a[src + OFFER_PRESENT_OFFSET] = 1.0;
            shop_a[src + 2] = 0.25 * (k as f32 + 1.0);
            shop_a[src + 12 + k] = 1.0;
        }
        for (new_k, &old_k) in operm.iter().enumerate() {
            let src = OFFERS_OFFSET + old_k * OFFER_DIM;
            let dst = OFFERS_OFFSET + new_k * OFFER_DIM;
            shop_b[dst..dst + OFFER_DIM].copy_from_slice(&shop_a[src..src + OFFER_DIM]);
        }
        let mut smask = vec![false; 2 * NUM_ACTIONS];
        for a in 44..48 {
            smask[a] = true;
            smask[NUM_ACTIONS + a] = true;
        }
        let mut spair = Vec::with_capacity(2 * OBS_DIM);
        spair.extend_from_slice(&shop_a);
        spair.extend_from_slice(&shop_b);
        let (slp, sv, _, spc, spnd) = net.infer_batch_full(&spair, &smask, 2);
        assert!((sv[0] - sv[1]).abs() < 1e-4);
        assert!((spc[0] - spc[1]).abs() < 1e-5);
        assert!((spnd[0] - spnd[1]).abs() < 1e-5);
        for (new_k, &old_k) in operm.iter().enumerate() {
            assert!(
                (slp[NUM_ACTIONS + 44 + new_k] - slp[44 + old_k]).abs() < 1e-5,
                "offer permutation equivariance mismatch"
            );
        }
    }

    #[test]
    fn checkpoint_save_load_and_strict_validation() {
        let tmp_dir = std::env::temp_dir().join("pukey_v11_model_arch_roundtrip");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let assert_params_exact = |a: &PolicyValueNet, b: &PolicyValueNet| {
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
                assert_eq!(f32::try_from(&(ta - tb).abs().max()).unwrap(), 0.0);
            }
        };

        let small_ckpt = tmp_dir.join("small.ot");
        let def_ckpt = tmp_dir.join("v11_default.ot");

        for (tag, arch, ckpt_path) in [
            ("small", SMALL_ARCH, &small_ckpt),
            ("v11_default", ModelArch::V11_DEFAULT, &def_ckpt),
        ] {
            tch::manual_seed(if tag == "small" { 201 } else { 202 });
            let net = PolicyValueNet::new_with_arch(Device::Cpu, arch);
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

            // Missing `__arch__` rejected.
            let no_arch_path = tmp_dir.join(format!("{tag}_no_arch.ot"));
            let mut map = Tensor::load_multi_with_device(ckpt_path, Device::Cpu).unwrap();
            map.retain(|(k, _)| k != ARCH_TENSOR_NAME);
            let refs: Vec<(&str, &Tensor)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            Tensor::save_multi(&refs, &no_arch_path).unwrap();
            assert!(PolicyValueNet::load_from_path(&no_arch_path, Device::Cpu, None).is_err());
        }

        // Architecture mismatch rejected.
        assert!(
            PolicyValueNet::load_from_path(&small_ckpt, Device::Cpu, Some(ModelArch::V11_DEFAULT))
                .is_err()
        );
        // Wrong shape `[6]` rejected.
        let bad_shape_path = tmp_dir.join("arch_shape_6.ot");
        let bad_arch_t = Tensor::from_slice(&[64i64, 2, 4, 128, 32, 64]);
        Tensor::save_multi(&[(ARCH_TENSOR_NAME, &bad_arch_t)], &bad_shape_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&bad_shape_path, Device::Cpu, None).is_err());

        // Non-Int64 `__arch__` rejected.
        let float_arch_path = tmp_dir.join("float_arch.ot");
        let float_arch_t = Tensor::from_slice(&[64.0f32, 2.0, 4.0, 128.0, 32.0, 64.0, 4.0]);
        Tensor::save_multi(&[(ARCH_TENSOR_NAME, &float_arch_t)], &float_arch_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&float_arch_path, Device::Cpu, None).is_err());

        // Oversized `__arch__` rejected before allocation.
        let oversized_path = tmp_dir.join("oversized_arch.ot");
        let oversized_t = Tensor::from_slice(&[192i64, 4, 6, 1_000_000_000, 96, 192, 6]);
        Tensor::save_multi(&[(ARCH_TENSOR_NAME, &oversized_t)], &oversized_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&oversized_path, Device::Cpu, None).is_err());

        // Wrong-kind weight rejected.
        let bad_kind_path = tmp_dir.join("bad_kind.ot");
        let mut bad_kind_map = Tensor::load_multi_with_device(&small_ckpt, Device::Cpu).unwrap();
        for (k, v) in &mut bad_kind_map {
            if k == "actor.board.weight" {
                *v = v.to_kind(Kind::Double);
            }
        }
        let refs: Vec<(&str, &Tensor)> =
            bad_kind_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &bad_kind_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&bad_kind_path, Device::Cpu, None).is_err());

        // Missing & wrong-shape late parameter rejected.
        let missing_late_path = tmp_dir.join("missing_late.ot");
        let mut missing_map = Tensor::load_multi_with_device(&small_ckpt, Device::Cpu).unwrap();
        missing_map.retain(|(k, _)| k != "critic.survival_fc2.bias");
        let refs: Vec<(&str, &Tensor)> = missing_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &missing_late_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&missing_late_path, Device::Cpu, None).is_err());

        let bad_shape_late_path = tmp_dir.join("bad_shape_late.ot");
        let mut shape_map = Tensor::load_multi_with_device(&small_ckpt, Device::Cpu).unwrap();
        for (k, v) in &mut shape_map {
            if k == "critic.survival_fc2.bias" {
                *v = Tensor::zeros([2], (Kind::Float, Device::Cpu));
            }
        }
        let refs: Vec<(&str, &Tensor)> = shape_map.iter().map(|(k, v)| (k.as_str(), v)).collect();
        Tensor::save_multi(&refs, &bad_shape_late_path).unwrap();
        assert!(PolicyValueNet::load_from_path(&bad_shape_late_path, Device::Cpu, None).is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
