use anyhow::{Context, Result};
use pukey_sim::{GLOBAL_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET};
use std::collections::HashMap;
use std::f64::consts::SQRT_2;
use std::path::Path;
use tch::{Device, Kind, Tensor, nn, nn::Module};

pub const HIDDEN_DIM: i64 = 256;
pub const ENTITY_DIM: i64 = 64;
pub const ATTN_HEADS: i64 = 4;
pub const HEAD_DIM: i64 = ENTITY_DIM / ATTN_HEADS;
pub const TOKEN_FFN_DIM: i64 = 128;
pub const ENTITY_HEAD_HIDDEN: i64 = 64;
pub const CRITIC_HEAD_HIDDEN: i64 = 128;

pub const MOE_EXPERTS: i64 = 4;
pub const MOE_EXPERT_DIM: i64 = 64;
pub const MOE_SPEC_DIM: i64 = MOE_EXPERTS * MOE_EXPERT_DIM;
pub const MOE_TOTAL_DIM: i64 = HIDDEN_DIM + MOE_SPEC_DIM;

pub const NUM_VALUE_BINS: i64 = 65;
pub const VALUE_MIN: f32 = -45.0;
pub const VALUE_MAX: f32 = 83.0;
pub const BIN_WIDTH: f32 = (VALUE_MAX - VALUE_MIN) / ((NUM_VALUE_BINS - 1) as f32);
pub const HL_GAUSS_SIGMA: f32 = 0.75 * BIN_WIDTH;

pub const GROUP_DECAY: usize = 0;
pub const GROUP_NO_DECAY: usize = 1;

const TRUNK_IN_DIM: i64 = GLOBAL_DIM as i64 + 5 * ENTITY_DIM;
const NEG_MASK_VAL: f64 = -1.0e9;

pub fn select_device(spec: &str) -> Result<Device> {
    match spec {
        "auto" => {
            if tch::Cuda::is_available() {
                tch::Cuda::cudnn_set_benchmark(true);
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

/// Precomputes HL-Gauss bin edges `[-46.0, -44.0, ..., 84.0]` of shape `[1, NUM_VALUE_BINS + 1]`.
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

/// Hierarchical 2-stage greedy selection on factorized log-probabilities:
/// picks the highest-probability action family across all active phases (e.g. each
/// `TrickPhase` family or `SoulShop` Buy vs Leave), then picks the best slot/offer within it.
pub fn select_greedy_action(log_probs: &[f32], mask: &[bool]) -> usize {
    let mut best_prob = -1.0f32;
    let mut best_act = 0usize;

    let mut check_group = |start: usize, len: usize| {
        let mut group_prob = 0.0f32;
        let mut group_best = usize::MAX;
        let mut group_best_lp = f32::NEG_INFINITY;
        for offset in 0..len {
            let idx = start + offset;
            if mask[idx] {
                let lp = log_probs[idx];
                group_prob += lp.exp();
                if lp > group_best_lp {
                    group_best_lp = lp;
                    group_best = idx;
                }
            }
        }
        if group_best != usize::MAX && group_prob > best_prob {
            best_prob = group_prob;
            best_act = group_best;
        }
    };

    for idx in 0..9 {
        check_group(idx, 1);
    }
    for fam in 0..5 {
        check_group(9 + fam * 3, 3);
    }
    for idx in 24..44 {
        check_group(idx, 1);
    }
    check_group(44, 3);
    check_group(47, 1);

    best_act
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
        let shared = act.narrow(1, 0, HIDDEN_DIM);
        let spec = act
            .narrow(1, HIDDEN_DIM, MOE_SPEC_DIM)
            .view([b, MOE_EXPERTS, MOE_EXPERT_DIM]);
        let gated_spec = (&spec * &gates.unsqueeze(-1)).view([b, MOE_SPEC_DIM]);
        let combined = Tensor::cat(&[&shared, &gated_spec], 1);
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

        let slot_valid = slots.select(2, SLOT_INTACT_OFFSET as i64).gt(0.5);
        let offer_valid = offers.select(2, OFFER_PRESENT_OFFSET as i64).gt(0.5);
        let slot_valid_f = slot_valid.to_kind(Kind::Float).unsqueeze(-1);
        let offer_valid_f = offer_valid.to_kind(Kind::Float).unsqueeze(-1);

        let g_valid = Tensor::ones([b, 1], (Kind::Bool, dev));
        let tok_valid = Tensor::cat(&[&g_valid, &slot_valid, &offer_valid], 1);
        let tok_valid_f = tok_valid.to_kind(Kind::Float).unsqueeze(-1);

        let tok_g = self.global_enc.forward(global).unsqueeze(1);
        let tok_s = self.slot_enc.forward(slots) * &slot_valid_f;
        let tok_o = self.offer_enc.forward(offers) * &offer_valid_f;
        let tokens = Tensor::cat(&[&tok_g, &tok_s, &tok_o], 1);

        // Masked Pre-Norm Multi-Head Self-Attention (4 heads x 16 dim).
        let xn = self.attn_ln.forward(&tokens);
        let qkv = self
            .attn_qkv
            .forward(&xn)
            .view([b, 7, 3, ATTN_HEADS, HEAD_DIM]);
        let q = qkv.select(2, 0).transpose(1, 2);
        let k = qkv.select(2, 1).transpose(1, 2);
        let v = qkv.select(2, 2).transpose(1, 2);
        let scale = (HEAD_DIM as f64).sqrt().recip();
        let scores = q.matmul(&k.transpose(-2, -1)) * scale;
        let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
        let attn = scores
            .where_scalarother(&key_mask, NEG_MASK_VAL)
            .softmax(-1, Kind::Float);
        let ctx = attn
            .matmul(&v)
            .transpose(1, 2)
            .contiguous()
            .view([b, 7, ENTITY_DIM]);
        let tokens = (&tokens + self.attn_out.forward(&ctx)) * &tok_valid_f;

        // Pre-Norm Token FFN, re-zeroing invalid tokens so LayerNorm bias never leaks.
        let ffn_h = self
            .tok_ffn1
            .forward(&self.tok_ffn_ln.forward(&tokens))
            .silu();
        let tokens = (&tokens + self.tok_ffn2.forward(&ffn_h)) * &tok_valid_f;

        let global_tok = tokens.select(1, 0);
        let slot_toks = tokens.narrow(1, 1, 3);
        let offer_toks = tokens.narrow(1, 4, 3);

        let slot_cnt = slot_valid_f
            .sum_dim_intlist([1].as_slice(), false, Kind::Float)
            .clamp_min(1.0);
        let slot_mean = slot_toks.sum_dim_intlist([1].as_slice(), false, Kind::Float) / &slot_cnt;
        let slot_any = slot_valid.any_dim(1, true).to_kind(Kind::Float);
        let slot_max = slot_toks
            .where_scalarother(&slot_valid.unsqueeze(-1), NEG_MASK_VAL)
            .max_dim(1, false)
            .0
            * &slot_any;

        let offer_cnt = offer_valid_f
            .sum_dim_intlist([1].as_slice(), false, Kind::Float)
            .clamp_min(1.0);
        let offer_mean =
            offer_toks.sum_dim_intlist([1].as_slice(), false, Kind::Float) / &offer_cnt;
        let offer_any = offer_valid.any_dim(1, true).to_kind(Kind::Float);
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
}

/// Split Actor/Critic Network with 7-Token Masked Entity Attention, Hierarchical Factorized
/// Policy Heads, and a Dual-Horizon Critic (HL-Gauss `V_run` + `P_round` + `P_clear`).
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
            survival_fc2: ortho_linear(&(&cr / "survival_fc2"), CRITIC_HEAD_HIDDEN, 2, 0.01),
            bin_centers: make_value_bin_centers(device),
            actor_vs,
            critic_vs,
        }
    }

    #[cfg(test)]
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
        let h_a_3 = h_a.unsqueeze(1).expand([b, 3, HIDDEN_DIM], false);
        let slot_in = Tensor::cat(&[&h_a_3, &slot_toks], -1);
        let slot_all = self
            .actor_slot_fc2
            .forward(&self.actor_slot_fc1.forward(&slot_in).silu())
            .transpose(1, 2);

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
        let lp_trick = Tensor::cat(&[&fam_lp.narrow(1, 0, 7), &slot_joint_lp], 1);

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
        let offer_in = Tensor::cat(&[&h_a_3, &offer_toks], -1);
        let offer_logits = self
            .actor_offer_fc2
            .forward(&self.actor_offer_fc1.forward(&offer_in).silu())
            .squeeze_dim(-1);
        let mask_offers = mask_bool.narrow(1, 44, 3);
        let any_buy = mask_offers.any_dim(1, true);
        let leave_ok = mask_bool.narrow(1, 47, 1);
        let shop_dec_mask = Tensor::cat(&[&any_buy, &leave_ok], 1);
        let shop_dec_lp =
            masked_log_softmax(&self.actor_shop_decision.forward(&h_a), &shop_dec_mask);
        let within_offer_lp = masked_log_softmax(&offer_logits, &mask_offers);
        let buy_joint_lp = shop_dec_lp.narrow(1, 0, 1) + within_offer_lp;
        let lp_shop = Tensor::cat(&[&buy_joint_lp, &shop_dec_lp.narrow(1, 1, 1)], 1);

        Tensor::cat(
            &[&lp_board, &lp_trick, &lp_sg, &lp_disc, &lp_fam, &lp_shop],
            1,
        )
        .where_scalarother(mask_bool, NEG_MASK_VAL)
    }

    /// Returns `(value_logits: [B, 65], values: [B], round_logits: [B], clear_logits: [B])`.
    /// - `round_logits`: logit of `P(clear CURRENT round cleanly with zero further busts)`
    /// - `clear_logits`: logit of `P(eventually clear Round 99)`
    pub fn forward_critic(&self, obs: &Tensor) -> (Tensor, Tensor, Tensor, Tensor) {
        let (global, slots, offers) = Self::split_obs(obs);
        let (h_c, _, _) = self.critic_trunk.forward(&global, &slots, &offers);
        let value_logits = self.value_fc2.forward(&self.value_fc1.forward(&h_c).silu());
        let values = value_logits
            .softmax(-1, Kind::Float)
            .matmul(&self.bin_centers);
        let surv_logits = self
            .survival_fc2
            .forward(&self.survival_fc1.forward(&h_c).silu());
        let round_logits = surv_logits.select(1, 0);
        let clear_logits = surv_logits.select(1, 1);
        (value_logits, values, round_logits, clear_logits)
    }

    /// Returns `(log_probs: [B, 48], value_logits: [B, 65], values: [B], round_logits: [B], clear_logits: [B])`.
    pub fn forward_all(
        &self,
        obs: &Tensor,
        mask_bool: &Tensor,
    ) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
        let log_probs = self.forward_actor(obs, mask_bool);
        let (value_logits, values, round_logits, clear_logits) = self.forward_critic(obs);
        (log_probs, value_logits, values, round_logits, clear_logits)
    }

    /// Batched `tch` inference helper under `tch::no_grad`.
    /// Returns `(log_probs_flat, values, round_probs, clear_probs)`.
    #[cfg(test)]
    pub fn infer_batch_full(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        use pukey_sim::{NUM_ACTIONS, OBS_DIM};
        if batch == 0 {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let dev = self.device();
        tch::no_grad(|| {
            let obs_t = Tensor::from_slice(obs_flat)
                .view([batch as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(mask_flat)
                .view([batch as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let (lp, _, v, rnd_l, clr_l) = self.forward_all(&obs_t, &mask_t);
            let rnd_p = rnd_l.sigmoid();
            let clr_p = clr_l.sigmoid();
            let lp_cpu = lp.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let v_cpu = v.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let rp_cpu = rnd_p.to_device(Device::Cpu).flatten(0, -1).contiguous();
            let cp_cpu = clr_p.to_device(Device::Cpu).flatten(0, -1).contiguous();
            (
                Vec::<f32>::try_from(&lp_cpu).expect("log_probs to Vec<f32>"),
                Vec::<f32>::try_from(&v_cpu).expect("values to Vec<f32>"),
                Vec::<f32>::try_from(&rp_cpu).expect("round_probs to Vec<f32>"),
                Vec::<f32>::try_from(&cp_cpu).expect("clear_probs to Vec<f32>"),
            )
        })
    }
}
