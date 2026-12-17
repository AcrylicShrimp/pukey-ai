pub mod advisor;
pub mod cpu_infer;
pub mod search;

use anyhow::{Result, bail};
use pukey_sim::{GLOBAL_DIM, OFFER_DIM, SLOT_DIM};

pub const MAX_PUKEY_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelArch {
    pub hidden_dim: i64,
    pub entity_dim: i64,
    pub attn_heads: i64,
    pub token_ffn_dim: i64,
    pub entity_head_hidden: i64,
    pub critic_head_hidden: i64,
    pub moe_experts: i64,
    pub moe_expert_dim: i64,
}

impl ModelArch {
    pub const STUDENT_256: Self = Self {
        hidden_dim: 256,
        entity_dim: 64,
        attn_heads: 4,
        token_ffn_dim: 128,
        entity_head_hidden: 64,
        critic_head_hidden: 128,
        moe_experts: 4,
        moe_expert_dim: 64,
    };

    pub const TEACHER_512: Self = Self {
        hidden_dim: 512,
        entity_dim: 128,
        attn_heads: 8,
        token_ffn_dim: 256,
        entity_head_hidden: 128,
        critic_head_hidden: 256,
        moe_experts: 4,
        moe_expert_dim: 128,
    };

    #[inline]
    pub const fn head_dim(self) -> i64 {
        self.entity_dim / self.attn_heads
    }

    #[inline]
    pub const fn moe_spec_dim(self) -> i64 {
        self.moe_experts * self.moe_expert_dim
    }

    #[inline]
    pub const fn moe_total_dim(self) -> i64 {
        self.hidden_dim + self.moe_spec_dim()
    }

    #[inline]
    pub const fn trunk_in_dim(self) -> i64 {
        GLOBAL_DIM as i64 + 5 * self.entity_dim
    }

    pub fn validate(self) -> Result<()> {
        if self.hidden_dim <= 0
            || self.entity_dim <= 0
            || self.attn_heads <= 0
            || self.token_ffn_dim <= 0
            || self.entity_head_hidden <= 0
            || self.critic_head_hidden <= 0
            || self.moe_experts <= 0
            || self.moe_expert_dim <= 0
        {
            bail!("all ModelArch dimensions must be > 0, got {self:?}");
        }
        if self.entity_dim > 512 {
            bail!("entity_dim {} exceeds max 512", self.entity_dim);
        }
        if self.hidden_dim > 2048 {
            bail!("hidden_dim {} exceeds max 2048", self.hidden_dim);
        }
        if self.attn_heads > 16 {
            bail!("attn_heads {} exceeds max 16", self.attn_heads);
        }
        if self.entity_dim % self.attn_heads != 0 {
            bail!(
                "entity_dim {} must be divisible by attn_heads {}",
                self.entity_dim,
                self.attn_heads
            );
        }
        if self.head_dim() > 64 {
            bail!("head_dim {} exceeds max 64", self.head_dim());
        }
        if self.token_ffn_dim > 4096 {
            bail!("token_ffn_dim {} exceeds max 4096", self.token_ffn_dim);
        }
        if self.entity_head_hidden > 1024 {
            bail!(
                "entity_head_hidden {} exceeds max 1024",
                self.entity_head_hidden
            );
        }
        if self.critic_head_hidden > 2048 {
            bail!(
                "critic_head_hidden {} exceeds max 2048",
                self.critic_head_hidden
            );
        }
        if self.moe_experts > 16 {
            bail!("moe_experts {} exceeds max 16", self.moe_experts);
        }
        if self.hidden_dim % self.moe_expert_dim != 0 {
            bail!(
                "hidden_dim {} must be divisible by moe_expert_dim {}",
                self.hidden_dim,
                self.moe_expert_dim
            );
        }
        Ok(())
    }

    pub fn expected_pukey_bytes(self) -> Result<usize> {
        self.validate()?;
        let total = self
            .expected_pukey_bytes_u64()
            .ok_or_else(|| anyhow::anyhow!("expected .pukey size overflow for {self:?}"))?;
        if total > MAX_PUKEY_BYTES {
            bail!(
                "expected .pukey size {total} bytes exceeds max {MAX_PUKEY_BYTES} bytes for {self:?}"
            );
        }
        Ok(usize::try_from(total)?)
    }

    fn expected_pukey_bytes_u64(self) -> Option<u64> {
        let hd = u64::try_from(self.hidden_dim).ok()?;
        let ed = u64::try_from(self.entity_dim).ok()?;
        let ffn_d = u64::try_from(self.token_ffn_dim).ok()?;
        let eh = u64::try_from(self.entity_head_hidden).ok()?;
        let ch = u64::try_from(self.critic_head_hidden).ok()?;
        let n_exp = u64::try_from(self.moe_experts).ok()?;
        let exp_d = u64::try_from(self.moe_expert_dim).ok()?;
        let moe_d = n_exp.checked_mul(exp_d).and_then(|s| hd.checked_add(s))?;
        let cat_d = (GLOBAL_DIM as u64).checked_add(ed.checked_mul(5)?)?;
        let nb = u64::try_from(NUM_VALUE_BINS).ok()?;

        let linear = |in_d: u64, out_d: u64| -> Option<u64> {
            let weights = in_d.checked_mul(out_d)?;
            let elems = weights.checked_add(out_d)?;
            8u64.checked_add(elems.checked_mul(4)?)
        };
        let ln = |d: u64| -> Option<u64> { 4u64.checked_add(d.checked_mul(8)?) };

        let moe_bytes = ln(hd)?
            .checked_add(linear(hd, n_exp)?)?
            .checked_add(linear(hd, moe_d)?)?
            .checked_add(linear(moe_d, hd)?)?;

        let trunk_bytes = linear(GLOBAL_DIM as u64, ed)?
            .checked_add(linear(SLOT_DIM as u64, ed)?)?
            .checked_add(linear(OFFER_DIM as u64, ed)?)?
            .checked_add(ln(ed)?)?
            .checked_add(linear(ed, ed.checked_mul(3)?)?)?
            .checked_add(linear(ed, ed)?)?
            .checked_add(ln(ed)?)?
            .checked_add(linear(ed, ffn_d)?)?
            .checked_add(linear(ffn_d, ed)?)?
            .checked_add(linear(cat_d, hd)?)?
            .checked_add(moe_bytes.checked_mul(2)?)?
            .checked_add(ln(hd)?)?;

        let ent_in = hd.checked_add(ed)?;
        let actor_heads = linear(hd, 2)?
            .checked_add(linear(hd, 12)?)?
            .checked_add(linear(ent_in, eh)?)?
            .checked_add(linear(eh, 6)?)?
            .checked_add(linear(hd, 15)?)?
            .checked_add(linear(hd, 2)?)?
            .checked_add(linear(hd, 2)?)?
            .checked_add(linear(ent_in, eh)?)?
            .checked_add(linear(eh, 1)?)?;

        let critic_heads = linear(hd, ch)?
            .checked_add(linear(ch, nb)?)?
            .checked_add(linear(hd, ch)?)?
            .checked_add(linear(ch, 3)?)?;

        let header_bytes = 8u64 + 4 + 14 * 4;
        let bin_center_bytes = nb.checked_mul(4)?;
        let csum_bytes = 8u64;

        header_bytes
            .checked_add(trunk_bytes.checked_mul(2)?)?
            .checked_add(actor_heads)?
            .checked_add(critic_heads)?
            .checked_add(bin_center_bytes)?
            .checked_add(csum_bytes)
    }
}

pub const NUM_VALUE_BINS: i64 = 65;
pub const VALUE_MIN: f32 = 0.0;
pub const VALUE_MAX: f32 = 99.0;
pub const BIN_WIDTH: f32 = (VALUE_MAX - VALUE_MIN) / ((NUM_VALUE_BINS - 1) as f32);
pub const HL_GAUSS_SIGMA: f32 = 0.75 * BIN_WIDTH;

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
