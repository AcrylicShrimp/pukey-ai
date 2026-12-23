pub mod advisor;
pub mod cpu_infer;
pub mod search;

use anyhow::{Result, bail};
use pukey_sim::data::NUM_ACTIVE_TRICKS;
use pukey_sim::{
    FAM_RULE_DIM, OFFER_DIM, OFFER_FOURIER_INDICES, SLOT_DIM, SLOT_FOURIER_INDICES, STATUS_DIM,
    STATUS_FOURIER_INDICES, TRICK_DIM,
};

pub const MAX_PUKEY_BYTES: u64 = 512 * 1024 * 1024;
pub const NUM_TOKEN_TYPES: usize = 5;

/// Unique active trick indices used by the targeted `Trick x Slot` relational pair head:
/// `[Check(0), DemonsBlessing(3), Breakthrough(5), HeavenOrHell(7)]`.
pub const TARGETED_UNIQUE_TRICKS: [usize; 4] = [0, 3, 5, 7];
/// Maps each targeted action family (`Check`, `DemonsBlessing`, `Breakthrough`, `HoH_Water`,
/// `HoH_Hell`) to its index inside [`TARGETED_UNIQUE_TRICKS`].
pub const TARGETED_FAM_TO_UNIQUE: [usize; 5] = [0, 1, 2, 3, 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelArch {
    pub d_model: i64,
    pub num_layers: i64,
    pub attn_heads: i64,
    pub ffn_dim: i64,
    pub pair_head_hidden: i64,
    pub critic_head_hidden: i64,
    pub fourier_freqs: i64,
}

impl ModelArch {
    pub const V11_DEFAULT: Self = Self {
        d_model: 128,
        num_layers: 4,
        attn_heads: 4,
        ffn_dim: 256,
        pair_head_hidden: 64,
        critic_head_hidden: 128,
        fourier_freqs: 4,
    };

    #[inline]
    pub const fn head_dim(self) -> i64 {
        self.d_model / self.attn_heads
    }

    #[inline]
    pub const fn status_enc_in_dim(self) -> i64 {
        STATUS_DIM as i64 + (STATUS_FOURIER_INDICES.len() as i64) * 2 * self.fourier_freqs
    }

    #[inline]
    pub const fn slot_enc_in_dim(self) -> i64 {
        SLOT_DIM as i64 + (SLOT_FOURIER_INDICES.len() as i64) * 2 * self.fourier_freqs
    }

    #[inline]
    pub const fn offer_enc_in_dim(self) -> i64 {
        OFFER_DIM as i64 + (OFFER_FOURIER_INDICES.len() as i64) * 2 * self.fourier_freqs
    }

    pub fn validate(self) -> Result<()> {
        if self.d_model <= 0
            || self.num_layers <= 0
            || self.attn_heads <= 0
            || self.ffn_dim <= 0
            || self.pair_head_hidden <= 0
            || self.critic_head_hidden <= 0
            || self.fourier_freqs <= 0
        {
            bail!("all ModelArch dimensions must be > 0, got {self:?}");
        }
        if self.d_model > 1024 {
            bail!("d_model {} exceeds max 1024", self.d_model);
        }
        if self.num_layers > 24 {
            bail!("num_layers {} exceeds max 24", self.num_layers);
        }
        if self.attn_heads > 32 {
            bail!("attn_heads {} exceeds max 32", self.attn_heads);
        }
        if self.d_model % self.attn_heads != 0 {
            bail!(
                "d_model {} must be divisible by attn_heads {}",
                self.d_model,
                self.attn_heads
            );
        }
        if self.head_dim() > 128 {
            bail!("head_dim {} exceeds max 128", self.head_dim());
        }
        if self.ffn_dim > 4096 {
            bail!("ffn_dim {} exceeds max 4096", self.ffn_dim);
        }
        if self.pair_head_hidden > 1024 {
            bail!(
                "pair_head_hidden {} exceeds max 1024",
                self.pair_head_hidden
            );
        }
        if self.critic_head_hidden > 2048 {
            bail!(
                "critic_head_hidden {} exceeds max 2048",
                self.critic_head_hidden
            );
        }
        if self.fourier_freqs > 32 {
            bail!("fourier_freqs {} exceeds max 32", self.fourier_freqs);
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
        let d = u64::try_from(self.d_model).ok()?;
        let hd = u64::try_from(self.head_dim()).ok()?;
        let nl = u64::try_from(self.num_layers).ok()?;
        let ffn_d = u64::try_from(self.ffn_dim).ok()?;
        let ph = u64::try_from(self.pair_head_hidden).ok()?;
        let ch = u64::try_from(self.critic_head_hidden).ok()?;
        let k = u64::try_from(self.fourier_freqs).ok()?;
        let nb = u64::try_from(NUM_VALUE_BINS).ok()?;

        let status_in = u64::try_from(self.status_enc_in_dim()).ok()?;
        let slot_in = u64::try_from(self.slot_enc_in_dim()).ok()?;
        let offer_in = u64::try_from(self.offer_enc_in_dim()).ok()?;

        let matrix = |rows: u64, cols: u64| -> Option<u64> {
            8u64.checked_add(rows.checked_mul(cols)?.checked_mul(4)?)
        };
        let linear = |in_d: u64, out_d: u64| -> Option<u64> {
            let elems = in_d.checked_mul(out_d)?.checked_add(out_d)?;
            8u64.checked_add(elems.checked_mul(4)?)
        };
        let ln = |dim: u64| -> Option<u64> { 4u64.checked_add(dim.checked_mul(8)?) };

        let block_bytes = ln(d)?
            .checked_add(linear(d, d.checked_mul(3)?)?)?
            .checked_add(ln(hd)?)?
            .checked_add(ln(hd)?)?
            .checked_add(linear(d, d)?)?
            .checked_add(ln(d)?)?
            .checked_add(linear(d, ffn_d.checked_mul(2)?)?)?
            .checked_add(linear(ffn_d, d)?)?;

        let trunk_bytes = matrix(STATUS_FOURIER_INDICES.len() as u64, k)?
            .checked_add(linear(status_in, d)?)?
            .checked_add(matrix(SLOT_FOURIER_INDICES.len() as u64, k)?)?
            .checked_add(linear(slot_in, d)?)?
            .checked_add(matrix(OFFER_FOURIER_INDICES.len() as u64, k)?)?
            .checked_add(linear(offer_in, d)?)?
            .checked_add(linear(TRICK_DIM as u64, d)?)?
            .checked_add(matrix(NUM_ACTIVE_TRICKS as u64, d)?)?
            .checked_add(linear(FAM_RULE_DIM as u64, d)?)?
            .checked_add(matrix(NUM_TOKEN_TYPES as u64, d)?)?
            .checked_add(ln(d)?)?
            .checked_add(block_bytes.checked_mul(nl)?)?
            .checked_add(ln(d)?)?
            .checked_add(linear(d, d)?)?;

        let d2 = d.checked_mul(2)?;
        let d4 = d.checked_mul(4)?;
        let actor_heads = linear(d, 2)?
            .checked_add(linear(d, 12)?)?
            .checked_add(linear(d4, ph)?)?
            .checked_add(linear(ph, 5)?)?
            .checked_add(linear(d2, ph)?)?
            .checked_add(linear(ph, 1)?)?
            .checked_add(linear(d2, ph)?)?
            .checked_add(linear(ph, 1)?)?
            .checked_add(linear(d, 5)?)?
            .checked_add(linear(d2, 2)?)?
            .checked_add(linear(d, 2)?)?
            .checked_add(linear(d2, ph)?)?
            .checked_add(linear(ph, 1)?)?;

        let critic_heads = linear(d, ch)?
            .checked_add(linear(ch, nb)?)?
            .checked_add(linear(d, ch)?)?
            .checked_add(linear(ch, 3)?)?;

        let header_bytes = 8u64 + 4 + 15 * 4;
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
