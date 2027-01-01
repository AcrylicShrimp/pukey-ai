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

#[inline]
fn same_slot_equiv_class(state: &ChallengeState, a: usize, b: usize) -> bool {
    if !(9..27).contains(&a) || !(9..27).contains(&b) {
        return false;
    }
    let base_a = 9 + ((a - 9) / 3) * 3;
    let base_b = 9 + ((b - 9) / 3) * 3;
    base_a == base_b && are_slots_symmetric(state, a - base_a, b - base_a)
}

/// Legal action indices belonging to one canonical swap-symmetry equivalence class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActionClassMembers {
    pub members: [usize; 3],
    pub len: u8,
}

impl ActionClassMembers {
    #[inline]
    pub const fn rep(self) -> usize {
        self.members[0]
    }
}

/// Groups legal actions in `eff_mask` into canonical swap-symmetry equivalence classes in
/// ascending representative order (single source of truth for search, root Gumbel, and eval).
pub fn collect_action_class_members(
    state: &ChallengeState,
    eff_mask: &[bool],
) -> Vec<ActionClassMembers> {
    let valid_len = eff_mask.len().min(pukey_sim::NUM_ACTIONS);
    let mut out: Vec<ActionClassMembers> = Vec::with_capacity(16);
    for (act, &ok) in eff_mask[..valid_len].iter().enumerate() {
        if !ok {
            continue;
        }
        if (9..27).contains(&act)
            && let Some(entry) = out
                .iter_mut()
                .find(|entry| same_slot_equiv_class(state, entry.rep(), act))
        {
            let pos = entry.len as usize;
            if pos < 3 {
                entry.members[pos] = act;
                entry.len += 1;
            }
            continue;
        }
        out.push(ActionClassMembers {
            members: [act, 0, 0],
            len: 1,
        });
    }
    out
}

/// Returns `Some(rep)` iff `eff_mask` contains exactly one canonical equivalence class.
pub fn sole_action_class_rep(state: &ChallengeState, eff_mask: &[bool]) -> Option<usize> {
    let valid_len = eff_mask.len().min(pukey_sim::NUM_ACTIONS);
    let mut rep_opt: Option<usize> = None;
    for (act, &ok) in eff_mask[..valid_len].iter().enumerate() {
        if !ok {
            continue;
        }
        match rep_opt {
            None => rep_opt = Some(act),
            Some(rep) if same_slot_equiv_class(state, rep, act) => {}
            Some(_) => return None,
        }
    }
    rep_opt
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

/// Canonical equivalence class and pooled prior for a legal action family.
#[derive(Clone, Copy, Debug)]
pub struct ActionClass {
    pub rep: usize,
    pub members: [usize; 3],
    pub members_len: u8,
    pub equiv_mask: u8,
    pub family_key: usize,
    pub log_prior: f32,
    pub prior: f32,
}

#[inline]
pub fn action_family_key(act: usize) -> usize {
    if (44..47).contains(&act) {
        44
    } else if (9..24).contains(&act) {
        9 + ((act - 9) / 3) * 3
    } else {
        act
    }
}

#[inline]
fn sanitize_lp(lp: f32) -> f32 {
    if lp.is_finite() {
        lp
    } else {
        f32::NEG_INFINITY
    }
}

#[inline]
fn sanitize_lp_f64(lp: f64) -> f64 {
    if lp.is_finite() {
        lp
    } else {
        f64::NEG_INFINITY
    }
}

#[inline]
pub(crate) fn logaddexp_f64(a: f64, b: f64) -> f64 {
    let a = sanitize_lp_f64(a);
    let b = sanitize_lp_f64(b);
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Builds canonical action equivalence classes over `eff_mask` with shifted `f64` log-space priors.
/// - Merges swap-symmetric slots strictly within `9..27` (`TrickPhase` & `SelectGlass`).
/// - Never merges `SoulShop` offers `44..47` (they share only `family_key = 44`).
/// - Representative `rep` is always the smallest legal action index in the class.
/// - Subtracts the maximum finite raw log-prob before `logaddexp_f64` so large offsets never lose
///   precision; falls back to uniform iff no legal action has a finite raw log-prob.
pub fn build_action_classes(
    state: &ChallengeState,
    eff_mask: &[bool],
    log_probs: &[f32],
) -> Vec<ActionClass> {
    let valid_len = log_probs
        .len()
        .min(eff_mask.len())
        .min(pukey_sim::NUM_ACTIONS);
    let groups = collect_action_class_members(state, &eff_mask[..valid_len]);
    if groups.is_empty() {
        return Vec::new();
    }
    let mut raw_max = f64::NEG_INFINITY;
    for g in &groups {
        for &m in &g.members[..g.len as usize] {
            let lp = f64::from(log_probs[m]);
            if lp.is_finite() && lp > raw_max {
                raw_max = lp;
            }
        }
    }
    let n = groups.len();
    if !raw_max.is_finite() {
        let u_lp = -(n as f64).ln() as f32;
        let u_p = (1.0f64 / (n as f64)) as f32;
        return groups
            .into_iter()
            .map(|g| {
                let rep = g.rep();
                ActionClass {
                    rep,
                    members: g.members,
                    members_len: g.len,
                    equiv_mask: slot_equiv_mask(&g.members[..g.len as usize]),
                    family_key: action_family_key(rep),
                    log_prior: u_lp,
                    prior: u_p,
                }
            })
            .collect();
    }

    let mut class_rel_lps = Vec::with_capacity(n);
    let mut log_z_rel = f64::NEG_INFINITY;
    for g in &groups {
        let mut clp_rel = f64::NEG_INFINITY;
        for &m in &g.members[..g.len as usize] {
            let lp = f64::from(log_probs[m]);
            if lp.is_finite() {
                clp_rel = logaddexp_f64(clp_rel, lp - raw_max);
            }
        }
        log_z_rel = logaddexp_f64(log_z_rel, clp_rel);
        class_rel_lps.push(clp_rel);
    }
    let mut out = Vec::with_capacity(n);
    for (g, clp_rel) in groups.into_iter().zip(class_rel_lps) {
        let rep = g.rep();
        let (log_prior, prior) = if clp_rel.is_finite() && log_z_rel.is_finite() {
            let lp = clp_rel - log_z_rel;
            (lp as f32, lp.exp() as f32)
        } else {
            (f32::NEG_INFINITY, 0.0)
        };
        out.push(ActionClass {
            rep,
            members: g.members,
            members_len: g.len,
            equiv_mask: slot_equiv_mask(&g.members[..g.len as usize]),
            family_key: action_family_key(rep),
            log_prior,
            prior,
        });
    }
    out
}

/// Hierarchical clean (`g = 0`) class selection with shifted `f64` log-space family pooling.
/// Picks the family with maximum pooled `log_pi` (tie-break smaller `family_key`), then the
/// member class maximizing `(log_pi desc, action asc)`.
pub(crate) fn select_clean_class_idx(
    actions: &[usize],
    family_keys: &[usize],
    log_pi: &[f32],
) -> usize {
    let n = actions.len();
    assert!(
        n > 0 && family_keys.len() == n && log_pi.len() == n,
        "select_clean_class_idx requires non-empty equal-length slices"
    );
    let mut max_lp = f64::NEG_INFINITY;
    for &lp_raw in log_pi {
        let lp = f64::from(lp_raw);
        if lp.is_finite() && lp > max_lp {
            max_lp = lp;
        }
    }
    let mut fams: Vec<(usize, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let fk = family_keys[i];
        let lp_rel = if max_lp.is_finite() && log_pi[i].is_finite() {
            f64::from(log_pi[i]) - max_lp
        } else {
            f64::NEG_INFINITY
        };
        if let Some((_, flp)) = fams.iter_mut().find(|(k, _)| *k == fk) {
            *flp = logaddexp_f64(*flp, lp_rel);
        } else {
            fams.push((fk, lp_rel));
        }
    }
    let best_fk = fams
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(fk, _)| fk)
        .unwrap_or(family_keys[0]);
    (0..n)
        .filter(|&i| family_keys[i] == best_fk)
        .max_by(|&a, &b| {
            sanitize_lp(log_pi[a])
                .total_cmp(&sanitize_lp(log_pi[b]))
                .then_with(|| actions[b].cmp(&actions[a]))
        })
        .unwrap_or(0)
}

/// Hierarchical 2-stage greedy selection on canonical action classes with log-space
/// symmetry-class and family probability pooling.
pub fn select_greedy_action(state: &ChallengeState, log_probs: &[f32], mask: &[bool]) -> usize {
    let classes = build_action_classes(state, mask, log_probs);
    if classes.is_empty() {
        return 0;
    }
    let n = classes.len();
    let mut actions = Vec::with_capacity(n);
    let mut family_keys = Vec::with_capacity(n);
    let mut log_priors = Vec::with_capacity(n);
    for c in &classes {
        actions.push(c.rep);
        family_keys.push(c.family_key);
        log_priors.push(c.log_prior);
    }
    let idx = select_clean_class_idx(&actions, &family_keys, &log_priors);
    classes[idx].rep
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

        // Targeted TrickPhase family (e.g., Check: 9..12): smallest-index rep (10) represents (10,11).
        st.phase = Phase::TrickPhase;
        let mut mask_tr = [false; NUM_ACTIONS];
        mask_tr[9] = true;
        mask_tr[10] = true;
        mask_tr[11] = true;
        let mut lp_tr = [-1.0e9f32; NUM_ACTIONS];
        lp_tr[9] = 0.38f32.ln();
        lp_tr[10] = 0.30f32.ln();
        lp_tr[11] = 0.32f32.ln();
        assert_eq!(select_greedy_action(&st, &lp_tr, &mask_tr), 10);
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

        // 3. Mixed NaN + finite sibling in SelectGlass and TrickPhase keeps symmetric class mass
        // and returns its smallest-index representative.
        st.phase = Phase::SelectGlass;
        let mut lp_mixed_sg = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp_mixed_sg[24] = -5.0;
        lp_mixed_sg[25] = f32::NAN;
        lp_mixed_sg[26] = -1.0;
        assert_eq!(select_greedy_action(&st, &lp_mixed_sg, &mask_sg), 25);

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
        assert_eq!(select_greedy_action(&st, &lp_mixed_tr, &mask_tr), 10);
    }

    #[test]
    fn select_greedy_action_pools_soul_shop_offers_hierarchically() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 4);
        st.phase = Phase::SoulShop;
        let mut mask = [false; NUM_ACTIONS];
        mask[44] = true;
        mask[45] = true;
        mask[46] = true;
        mask[47] = true;

        // .2/.2/.2/.4: Buy family (0.60) beats Leave (0.40); ties break to smallest offer (44).
        let mut lp_even = [-1.0e9f32; NUM_ACTIONS];
        lp_even[44] = 0.20f32.ln();
        lp_even[45] = 0.20f32.ln();
        lp_even[46] = 0.20f32.ln();
        lp_even[47] = 0.40f32.ln();
        assert_eq!(select_greedy_action(&st, &lp_even, &mask), 44);

        // .55/.03/.02/.40: Buy family (0.60) beats Leave (0.40); highest offer (44) wins.
        let mut lp_skew = [-1.0e9f32; NUM_ACTIONS];
        lp_skew[44] = 0.55f32.ln();
        lp_skew[45] = 0.03f32.ln();
        lp_skew[46] = 0.02f32.ln();
        lp_skew[47] = 0.40f32.ln();
        assert_eq!(select_greedy_action(&st, &lp_skew, &mask), 44);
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

    #[test]
    fn build_action_classes_normalizes_large_negative_logs_and_preserves_ratios() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8;
        let hell = data.hellspirytus_idx as u8;
        let mut st = ChallengeState::new(&data, 11);
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, mouth];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([hell, mouth, mouth]);
        st.belief.observe_original_slot(0, hell);

        // Two non-symmetric legal actions at -1e9 must normalize to [0.5, 0.5] (sum 1.0, never 2.0).
        st.phase = Phase::SoulShop;
        let mut mask_ss = [false; NUM_ACTIONS];
        mask_ss[44] = true;
        mask_ss[47] = true;
        let mut lp_ss = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp_ss[44] = -1.0e9;
        lp_ss[47] = -1.0e9;
        let cls_ss = build_action_classes(&st, &mask_ss, &lp_ss);
        assert_eq!(cls_ss.len(), 2);
        let sum_ss: f32 = cls_ss.iter().map(|c| c.prior).sum();
        assert!((sum_ss - 1.0).abs() < 1e-6, "sum_ss={sum_ss}");
        assert!((cls_ss[0].prior - 0.5).abs() < 1e-6);
        assert!((cls_ss[1].prior - 0.5).abs() < 1e-6);

        // Symmetric 2-slot class vs 1-slot class all at -1e9 must preserve 1/3 vs 2/3 ratio.
        st.phase = Phase::SelectGlass;
        let mut mask_sg = [false; NUM_ACTIONS];
        mask_sg[24] = true;
        mask_sg[25] = true;
        mask_sg[26] = true;
        let mut lp_sg = [f32::NEG_INFINITY; NUM_ACTIONS];
        lp_sg[24] = -1.0e9;
        lp_sg[25] = -1.0e9;
        lp_sg[26] = -1.0e9;
        let cls_sg = build_action_classes(&st, &mask_sg, &lp_sg);
        assert_eq!(cls_sg.len(), 2);
        assert_eq!(cls_sg[0].rep, 24);
        assert_eq!(cls_sg[1].rep, 25);
        assert!(
            (cls_sg[0].prior - (1.0 / 3.0)).abs() < 1e-6,
            "got {}",
            cls_sg[0].prior
        );
        assert!(
            (cls_sg[1].prior - (2.0 / 3.0)).abs() < 1e-6,
            "got {}",
            cls_sg[1].prior
        );
    }

    #[test]
    fn select_clean_class_idx_breaks_ties_by_action_and_sanitizes_nan() {
        // Exact tie picks smaller action index.
        assert_eq!(
            select_clean_class_idx(&[44, 45, 47], &[44, 44, 47], &[-1.0, -1.0, -2.0]),
            0
        );
        // +NaN log_pi never beats finite siblings.
        assert_eq!(
            select_clean_class_idx(&[44, 45, 47], &[44, 44, 47], &[f32::NAN, -5.0, -6.0]),
            1
        );
        // Shifted f64 family pooling at -1e9 still favors 2-member Buy family over 1-member Leave.
        assert_eq!(
            select_clean_class_idx(&[44, 45, 47], &[44, 44, 47], &[-1.0e9, -1.0e9, -1.0e9]),
            0
        );
    }

    #[test]
    fn collect_action_class_members_and_sole_rep_cover_symmetry_and_truncation() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 1);

        let mut short_mask = [false; 12];
        short_mask[9] = true;
        short_mask[10] = true;
        short_mask[11] = true;
        let members = collect_action_class_members(&st, &short_mask);
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].rep(), 9);
        assert_eq!(members[0].len, 3);
        assert_eq!(sole_action_class_rep(&st, &short_mask), Some(9));

        let truncated_10 = [true; 10];
        assert!(sole_action_class_rep(&st, &truncated_10).is_none());

        let mut empty = [false; NUM_ACTIONS];
        assert!(collect_action_class_members(&st, &empty).is_empty());
        assert_eq!(sole_action_class_rep(&st, &empty), None);

        empty[9] = true;
        empty[12] = true;
        assert_eq!(collect_action_class_members(&st, &empty).len(), 2);
        assert_eq!(sole_action_class_rep(&st, &empty), None);
    }
}
