pub mod advisor;
pub mod cpu_infer;
pub mod search;

use anyhow::{Result, bail};
use pukey_sim::GLOBAL_DIM;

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

    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "student" | "256" => Ok(Self::STUDENT_256),
            "teacher" | "512" => Ok(Self::TEACHER_512),
            other => {
                bail!("unknown model architecture {other:?} (expected student/256 or teacher/512)")
            }
        }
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
