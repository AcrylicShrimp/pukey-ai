pub mod advisor;
pub mod cpu_infer;
pub mod search;

use anyhow::{Result, bail};
use pukey_sim::{ChallengeState, GLOBAL_DIM, OFFER_DIM, SLOT_DIM};

pub const MAX_PUKEY_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelArch {
    pub hidden_dim: i64,
    pub entity_dim: i64,
    pub attn_heads: i64,
    pub token_ffn_dim: i64,
    pub entity_head_hidden: i64,
    pub critic_head_hidden: i64,
    pub ffn_dim: i64,
}

impl ModelArch {
    pub const STUDENT_256: Self = Self {
        hidden_dim: 256,
        entity_dim: 64,
        attn_heads: 4,
        token_ffn_dim: 128,
        entity_head_hidden: 64,
        critic_head_hidden: 128,
        ffn_dim: 384,
    };

    pub const TEACHER_512: Self = Self {
        hidden_dim: 512,
        entity_dim: 128,
        attn_heads: 8,
        token_ffn_dim: 256,
        entity_head_hidden: 128,
        critic_head_hidden: 256,
        ffn_dim: 768,
    };

    #[inline]
    pub const fn head_dim(self) -> i64 {
        self.entity_dim / self.attn_heads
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
            || self.ffn_dim <= 0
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
        if self.ffn_dim > 4096 {
            bail!("ffn_dim {} exceeds max 4096", self.ffn_dim);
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
        let head_d = u64::try_from(self.head_dim()).ok()?;
        let tok_ffn_d = u64::try_from(self.token_ffn_dim).ok()?;
        let eh = u64::try_from(self.entity_head_hidden).ok()?;
        let ch = u64::try_from(self.critic_head_hidden).ok()?;
        let ffn_d = u64::try_from(self.ffn_dim).ok()?;
        let cat_d = (GLOBAL_DIM as u64).checked_add(ed.checked_mul(5)?)?;
        let nb = u64::try_from(NUM_VALUE_BINS).ok()?;

        let linear = |in_d: u64, out_d: u64| -> Option<u64> {
            let weights = in_d.checked_mul(out_d)?;
            let elems = weights.checked_add(out_d)?;
            8u64.checked_add(elems.checked_mul(4)?)
        };
        let ln = |d: u64| -> Option<u64> { 4u64.checked_add(d.checked_mul(8)?) };

        let swiglu_bytes = ln(hd)?
            .checked_add(linear(hd, ffn_d.checked_mul(2)?)?)?
            .checked_add(linear(ffn_d, hd)?)?;

        let trunk_bytes = linear(GLOBAL_DIM as u64, ed)?
            .checked_add(linear(SLOT_DIM as u64, ed)?)?
            .checked_add(linear(OFFER_DIM as u64, ed)?)?
            .checked_add(ln(ed)?)?
            .checked_add(linear(ed, ed.checked_mul(3)?)?)?
            .checked_add(ln(head_d)?.checked_mul(2)?)?
            .checked_add(linear(ed, ed)?)?
            .checked_add(ln(ed)?)?
            .checked_add(linear(ed, tok_ffn_d)?)?
            .checked_add(linear(tok_ffn_d, ed)?)?
            .checked_add(linear(cat_d, hd)?)?
            .checked_add(swiglu_bytes.checked_mul(2)?)?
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

        let header_bytes = 8u64 + 4 + 13 * 4;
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

type SlotSymClass = (search::SlotSig, f32, usize, f32);

/// Picks the best slot action within `base..base+3`, aggregating probability mass over
/// observationally identical slots (`search::slot_signature`) so split hidden-glass mass
/// beats a lower-mass distinct slot.
fn collect_slot_sym_classes(
    state: &ChallengeState,
    log_probs: &[f32],
    mask: &[bool],
    base: usize,
) -> ([Option<SlotSymClass>; 3], f32) {
    let mut classes: [Option<SlotSymClass>; 3] = [None, None, None];
    let mut total_prob = 0.0f32;
    for s in 0..3 {
        let idx = base + s;
        if !mask[idx] {
            continue;
        }
        let lp = log_probs[idx];
        let p = lp.exp();
        total_prob += p;
        let sig = search::slot_signature(state, s);
        let mut matched = false;
        for c in classes.iter_mut().flatten() {
            if c.0 == sig {
                c.1 += p;
                if lp > c.3 {
                    c.2 = idx;
                    c.3 = lp;
                }
                matched = true;
                break;
            }
        }
        if !matched {
            for slot in &mut classes {
                if slot.is_none() {
                    *slot = Some((sig, p, idx, lp));
                    break;
                }
            }
        }
    }
    (classes, total_prob)
}

fn check_flat_group(
    log_probs: &[f32],
    mask: &[bool],
    start: usize,
    len: usize,
    best_prob: &mut f32,
    best_act: &mut usize,
) {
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
    if group_best != usize::MAX && group_prob > *best_prob {
        *best_prob = group_prob;
        *best_act = group_best;
    }
}

/// Hierarchical 2-stage greedy selection on factorized log-probabilities with symmetry-class
/// probability pooling for `SelectGlass` and targeted `TrickPhase` families.
pub fn select_greedy_action(state: &ChallengeState, log_probs: &[f32], mask: &[bool]) -> usize {
    let mut best_prob = -1.0f32;
    let mut best_act = 0usize;

    for idx in 0..9 {
        check_flat_group(log_probs, mask, idx, 1, &mut best_prob, &mut best_act);
    }
    for fam in 0..5 {
        let base = 9 + fam * 3;
        let (classes, fam_prob) = collect_slot_sym_classes(state, log_probs, mask, base);
        if fam_prob > best_prob {
            let mut best_cls: Option<(f32, usize)> = None;
            for (_, cp, act, _) in classes.into_iter().flatten() {
                if best_cls.is_none_or(|(bp, _)| cp > bp) {
                    best_cls = Some((cp, act));
                }
            }
            if let Some((_, act)) = best_cls {
                best_prob = fam_prob;
                best_act = act;
            }
        }
    }
    let (sg_classes, _) = collect_slot_sym_classes(state, log_probs, mask, 24);
    for (_, cp, act, _) in sg_classes.into_iter().flatten() {
        if cp > best_prob {
            best_prob = cp;
            best_act = act;
        }
    }
    for idx in 27..44 {
        check_flat_group(log_probs, mask, idx, 1, &mut best_prob, &mut best_act);
    }
    check_flat_group(log_probs, mask, 44, 3, &mut best_prob, &mut best_act);
    check_flat_group(log_probs, mask, 47, 1, &mut best_prob, &mut best_act);

    best_act
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::{BoardBelief, GameData, NUM_ACTIONS, Phase};

    #[test]
    fn select_greedy_action_pools_symmetric_hidden_slots() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8;
        let hell = data.hellspirytus_idx as u8;
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, mouth];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([hell, mouth, mouth]);
        st.belief.observe_original_slot(0, hell);

        // SelectGlass: hidden symmetric slots 1 & 2 (0.31 + 0.31 = 0.62) beat known slot 0 (0.38).
        let mut mask = [false; NUM_ACTIONS];
        mask[24] = true;
        mask[25] = true;
        mask[26] = true;
        let mut lp = [-1.0e9f32; NUM_ACTIONS];
        lp[24] = 0.38f32.ln();
        lp[25] = 0.31f32.ln();
        lp[26] = 0.31f32.ln();
        assert_eq!(select_greedy_action(&st, &lp, &mask), 25);

        // Targeted TrickPhase family (e.g., Check: 9..12): same symmetry pooling picks class (1,2).
        st.phase = Phase::TrickPhase;
        let mut mask_tr = [false; NUM_ACTIONS];
        mask_tr[9] = true;
        mask_tr[10] = true;
        mask_tr[11] = true;
        let mut lp_tr = [-1.0e9f32; NUM_ACTIONS];
        lp_tr[9] = 0.38f32.ln();
        lp_tr[10] = 0.30f32.ln();
        lp_tr[11] = 0.32f32.ln();
        assert_eq!(select_greedy_action(&st, &lp_tr, &mask_tr), 11);
    }
}
