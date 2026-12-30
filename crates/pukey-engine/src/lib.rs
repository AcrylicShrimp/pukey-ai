pub mod advisor;
pub mod cpu_infer;
pub mod search;

use anyhow::{Result, bail};
use pukey_sim::{ChallengeState, GLOBAL_DIM, OFFER_DIM, SLOT_DIM};

pub const MAX_PUKEY_BYTES: u64 = 256 * 1024 * 1024;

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
    pub const DEFAULT: Self = Self {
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

        let critic_heads = linear(hd, ch)?.checked_add(linear(ch, 5)?)?;

        let header_bytes = 8u64 + 4 + 12 * 4;
        let csum_bytes = 8u64;

        header_bytes
            .checked_add(trunk_bytes.checked_mul(2)?)?
            .checked_add(actor_heads)?
            .checked_add(critic_heads)?
            .checked_add(csum_bytes)
    }
}

pub const W_CLEAR: f32 = 1.0;
pub const W_ND: f32 = 0.15;
pub const W_REM_ROUNDS: f32 = 0.10;
pub const W_ROUND_WIN: f32 = 0.05;
pub const W_TOAST: f32 = 0.00035;
pub const INV_MAX_ROUNDS: f32 = 1.0 / 99.0;

/// Undiscounted physical 5-component value vector `(C, N, R, W, M)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Val5 {
    /// Probability of clearing Round 99.
    pub c: f32,
    /// Probability of clearing Round 99 with zero further busts.
    pub n: f32,
    /// Normalized expected remaining cleared rounds `E[rem_rounds] / 99.0`.
    pub r: f32,
    /// Undiscounted probability of winning the current attempt.
    pub w: f32,
    /// `W * E[remaining toasts until attempt win | win]`.
    pub m: f32,
}

impl Val5 {
    pub const ZERO: Self = Self {
        c: 0.0,
        n: 0.0,
        r: 0.0,
        w: 0.0,
        m: 0.0,
    };

    #[inline]
    pub fn utility(self) -> f32 {
        W_CLEAR * self.c + W_ND * self.n + W_REM_ROUNDS * self.r + W_ROUND_WIN * self.w
            - W_TOAST * self.m
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.c.is_finite()
            && self.n.is_finite()
            && self.r.is_finite()
            && self.w.is_finite()
            && self.m.is_finite()
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 5] {
        [self.c, self.n, self.r, self.w, self.m]
    }

    #[inline]
    pub const fn from_array(a: [f32; 5]) -> Self {
        Self {
            c: a[0],
            n: a[1],
            r: a[2],
            w: a[3],
            m: a[4],
        }
    }

    #[inline]
    pub fn add_scaled(self, weight: f32, other: Self) -> Self {
        Self {
            c: self.c + weight * other.c,
            n: self.n + weight * other.n,
            r: self.r + weight * other.r,
            w: self.w + weight * other.w,
            m: self.m + weight * other.m,
        }
    }
}

/// Converts raw critic logits `[z_c, z_n, z_r, z_w, z_t]` into structured `Val5`, guaranteeing
/// `0 <= N <= min(C, W) <= 1`, `0 <= R <= 1`, and `M >= 0`.
#[inline]
pub fn pack_val5_logits(logits: [f32; 5]) -> Val5 {
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let softplus = |x: f32| x.max(0.0) + (-x.abs()).exp().ln_1p();
    let c = sigmoid(logits[0]);
    let n = c * sigmoid(logits[1]);
    let r = sigmoid(logits[2]);
    let w = n + (1.0 - n) * sigmoid(logits[3]);
    let m = w * softplus(logits[4]);
    Val5 { c, n, r, w, m }
}

/// Exact swap-invariance predicate over glass slots `a` and `b` (`0..3`).
/// Checks glass flags, multipliers, first-pick state, overrides, and exact integer world-count
/// invariance under swapping `a` and `b` across all surviving belief permutations.
pub fn are_slots_symmetric(st: &ChallengeState, a: usize, b: usize) -> bool {
    if a >= 3 || b >= 3 {
        return false;
    }
    if a == b {
        return true;
    }
    if st.glass_intact[a] != st.glass_intact[b]
        || st.glass_opened[a] != st.glass_opened[b]
        || st.glass_mult[a] != st.glass_mult[b]
        || st.slot_rule_mult(a) != st.slot_rule_mult(b)
        || (st.first_player_pick == Some(a)) != (st.first_player_pick == Some(b))
        || st.belief.overridden[a] != st.belief.overridden[b]
    {
        return false;
    }
    let mut counts = [0u8; 6];
    let mut triples = [[0u8; 3]; 6];
    let mut len = 0usize;
    for (p, perm) in pukey_sim::belief::PERMS.iter().enumerate() {
        if (st.belief.valid_mask & (1 << p)) != 0 {
            let mut drinks = [
                st.belief.multiset_drinks[perm[0]],
                st.belief.multiset_drinks[perm[1]],
                st.belief.multiset_drinks[perm[2]],
            ];
            for (drink, &ov) in drinks.iter_mut().zip(st.belief.overridden.iter()) {
                if let Some(ov) = ov {
                    *drink = ov;
                }
            }
            if let Some(idx) = triples[..len].iter().position(|&t| t == drinks) {
                counts[idx] += 1;
            } else {
                triples[len] = drinks;
                counts[len] = 1;
                len += 1;
            }
        }
    }
    for i in 0..len {
        let mut swapped = triples[i];
        swapped.swap(a, b);
        let sw_count = triples[..len]
            .iter()
            .position(|&t| t == swapped)
            .map_or(0, |idx| counts[idx]);
        if sw_count != counts[i] {
            return false;
        }
    }
    true
}

/// Returns all legal action indices equivalent to `act` under exact slot swap symmetry.
pub fn symmetric_equiv_actions(state: &ChallengeState, mask: &[bool], act: usize) -> Vec<usize> {
    if act >= mask.len() || act >= pukey_sim::NUM_ACTIONS || !mask[act] {
        return Vec::new();
    }
    if !(9..27).contains(&act) {
        return vec![act];
    }
    let base = 9 + ((act - 9) / 3) * 3;
    let slot = act - base;
    let mut out = Vec::with_capacity(3);
    for s in 0..3 {
        let idx = base + s;
        if idx < mask.len() && mask[idx] && are_slots_symmetric(state, slot, s) {
            out.push(idx);
        }
    }
    out
}

/// Encodes equivalent slot actions (`9..27`) as a 3-bit slot mask (`0` for non-slot actions).
#[inline]
pub fn slot_equiv_mask(equiv: &[usize]) -> u8 {
    let mut bits = 0u8;
    for &a in equiv {
        if (9..27).contains(&a) {
            let slot = (a - 9) % 3;
            bits |= 1u8 << slot;
        }
    }
    bits
}

type SlotSymClass = (usize, f32, usize, f32);

#[inline]
fn sanitize_lp(lp: f32) -> f32 {
    if lp.is_nan() { f32::NEG_INFINITY } else { lp }
}

#[inline]
fn logaddexp(a: f32, b: f32) -> f32 {
    let a = sanitize_lp(a);
    let b = sanitize_lp(b);
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi.is_infinite() {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// Picks the best slot action within `base..base+3`, aggregating probability mass in log-space
/// over swap-symmetric slots (`are_slots_symmetric`) so split hidden-glass mass beats a
/// lower-mass distinct slot without `exp()` underflow or `NaN` poisoning.
fn collect_slot_sym_classes(
    state: &ChallengeState,
    log_probs: &[f32],
    mask: &[bool],
    base: usize,
) -> ([Option<SlotSymClass>; 3], f32, bool) {
    let mut classes: [Option<SlotSymClass>; 3] = [None, None, None];
    let mut total_lp = f32::NEG_INFINITY;
    let mut has_any = false;
    for s in 0..3 {
        let idx = base + s;
        if idx >= mask.len() || !mask[idx] {
            continue;
        }
        let lp = sanitize_lp(log_probs[idx]);
        total_lp = logaddexp(total_lp, lp);
        has_any = true;
        let mut matched = false;
        for c in classes.iter_mut().flatten() {
            if are_slots_symmetric(state, c.0, s) {
                c.1 = logaddexp(c.1, lp);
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
                    *slot = Some((s, lp, idx, lp));
                    break;
                }
            }
        }
    }
    (classes, total_lp, has_any)
}

fn check_flat_group(
    log_probs: &[f32],
    mask: &[bool],
    start: usize,
    len: usize,
    best_lp: &mut f32,
    has_best: &mut bool,
    best_act: &mut usize,
) {
    let mut group_lp = f32::NEG_INFINITY;
    let mut group_best = usize::MAX;
    let mut group_best_lp = f32::NEG_INFINITY;
    for offset in 0..len {
        let idx = start + offset;
        if idx < mask.len() && mask[idx] {
            let lp = sanitize_lp(log_probs[idx]);
            group_lp = logaddexp(group_lp, lp);
            if group_best == usize::MAX || lp > group_best_lp {
                group_best_lp = lp;
                group_best = idx;
            }
        }
    }
    if group_best != usize::MAX && (!*has_best || group_lp > *best_lp) {
        *best_lp = group_lp;
        *has_best = true;
        *best_act = group_best;
    }
}

/// Hierarchical 2-stage greedy selection on factorized log-probabilities with log-space
/// symmetry-class probability pooling for `SelectGlass` and targeted `TrickPhase` families.
pub fn select_greedy_action(state: &ChallengeState, log_probs: &[f32], mask: &[bool]) -> usize {
    let valid_len = log_probs.len().min(mask.len()).min(pukey_sim::NUM_ACTIONS);
    let log_probs = &log_probs[..valid_len];
    let mask = &mask[..valid_len];
    let mut best_lp = f32::NEG_INFINITY;
    let mut has_best = false;
    let mut best_act = mask.iter().position(|&m| m).unwrap_or(0);

    for idx in 0..9 {
        check_flat_group(
            log_probs,
            mask,
            idx,
            1,
            &mut best_lp,
            &mut has_best,
            &mut best_act,
        );
    }
    for fam in 0..5 {
        let base = 9 + fam * 3;
        let (classes, fam_lp, fam_has_any) = collect_slot_sym_classes(state, log_probs, mask, base);
        if fam_has_any && (!has_best || fam_lp > best_lp) {
            let mut best_cls: Option<(f32, usize)> = None;
            for (_, cp, act, _) in classes.into_iter().flatten() {
                if best_cls.is_none_or(|(bp, _)| cp > bp) {
                    best_cls = Some((cp, act));
                }
            }
            if let Some((_, act)) = best_cls {
                best_lp = fam_lp;
                has_best = true;
                best_act = act;
            }
        }
    }
    let (sg_classes, _, _) = collect_slot_sym_classes(state, log_probs, mask, 24);
    for (_, cp, act, _) in sg_classes.into_iter().flatten() {
        if !has_best || cp > best_lp {
            best_lp = cp;
            has_best = true;
            best_act = act;
        }
    }
    for idx in 27..44 {
        check_flat_group(
            log_probs,
            mask,
            idx,
            1,
            &mut best_lp,
            &mut has_best,
            &mut best_act,
        );
    }
    check_flat_group(
        log_probs,
        mask,
        44,
        3,
        &mut best_lp,
        &mut has_best,
        &mut best_act,
    );
    check_flat_group(
        log_probs,
        mask,
        47,
        1,
        &mut best_lp,
        &mut has_best,
        &mut best_act,
    );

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

    #[test]
    fn select_greedy_action_handles_underflow_neginf_and_nan_legally() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8;
        let hell = data.hellspirytus_idx as u8;
        let mut st = ChallengeState::new(&data, 2);
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, mouth];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([hell, mouth, mouth]);
        st.belief.observe_original_slot(0, hell);

        // 1. Deeply negative log-probs: logaddexp(-200, -200) = -199.307 beats -199.5 (no exp underflow).
        let mut mask_sg = [false; NUM_ACTIONS];
        mask_sg[24] = true;
        mask_sg[25] = true;
        mask_sg[26] = true;
        let mut lp_under = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp_under[24] = -199.5;
        lp_under[25] = -200.0;
        lp_under[26] = -200.0;
        assert_eq!(select_greedy_action(&st, &lp_under, &mask_sg), 25);

        // 2. All -inf and all NaN legal masks in SoulShop must still return a legal action (never 0).
        st.phase = Phase::SoulShop;
        let mut mask_ss = [false; NUM_ACTIONS];
        mask_ss[44] = true;
        mask_ss[45] = true;
        mask_ss[47] = true;
        let lp_neginf = [f32::NEG_INFINITY; NUM_ACTIONS];
        let act_neginf = select_greedy_action(&st, &lp_neginf, &mask_ss);
        assert!(
            mask_ss[act_neginf],
            "expected legal action, got {act_neginf}"
        );
        let lp_nan = [f32::NAN; NUM_ACTIONS];
        let act_nan = select_greedy_action(&st, &lp_nan, &mask_ss);
        assert!(mask_ss[act_nan], "expected legal action, got {act_nan}");

        // 3. Mixed NaN + finite sibling in SelectGlass and TrickPhase selects the finite sibling.
        st.phase = Phase::SelectGlass;
        let mut lp_mixed_sg = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp_mixed_sg[24] = -5.0;
        lp_mixed_sg[25] = f32::NAN;
        lp_mixed_sg[26] = -1.0;
        assert_eq!(select_greedy_action(&st, &lp_mixed_sg, &mask_sg), 26);

        st.phase = Phase::TrickPhase;
        let mut mask_tr = [false; NUM_ACTIONS];
        mask_tr[2] = true;
        mask_tr[9] = true;
        mask_tr[10] = true;
        mask_tr[11] = true;
        let mut lp_mixed_tr = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp_mixed_tr[2] = -2.0;
        lp_mixed_tr[9] = -5.0;
        lp_mixed_tr[10] = f32::NAN;
        lp_mixed_tr[11] = -0.5;
        assert_eq!(select_greedy_action(&st, &lp_mixed_tr, &mask_tr), 11);
    }

    #[test]
    fn select_greedy_action_handles_truncated_and_oversized_slices() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 3);

        let mut short_mask = [false; 11];
        short_mask[9] = true;
        let short_lp = [0.0f32; 11];
        assert_eq!(select_greedy_action(&st, &short_lp, &short_mask), 9);

        let mut long_mask = [false; NUM_ACTIONS + 1];
        long_mask[NUM_ACTIONS] = true;
        let long_lp = [0.0f32; NUM_ACTIONS + 1];
        assert_eq!(select_greedy_action(&st, &long_lp, &long_mask), 0);
    }
}
