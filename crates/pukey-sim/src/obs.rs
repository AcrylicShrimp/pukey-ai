use crate::action::CardKind;
use crate::data::{GameData, NUM_ACTIVE_TRICKS, NUM_DRINKS, NUM_FAM_SKILLS, SoulCategory};
use crate::state::{
    ChallengeState, FAM_FEMMES_BLESSING, FAM_LAST_CALL, FEMME_BLESSING_MAX_PENALTY, Phase,
    TRICK_BREAKTHROUGH, TRICK_DEMONS_BLESSING, TRICK_DOUBLE_FIST, TRICK_HEAVEN_OR_HELL,
};

pub const GLOBAL_DIM: usize = 198;
pub const SLOT_DIM: usize = 26;
pub const OFFER_DIM: usize = 48;
pub const OBS_DIM: usize = GLOBAL_DIM + 3 * SLOT_DIM + 3 * OFFER_DIM;

pub const SLOT_INTACT_OFFSET: usize = 12;
pub const SLOT_FIRST_PICK_OFFSET: usize = 14;
pub const SLOT_CERTAIN_OFFSET: usize = 15;
pub const SLOT_EXP_ALC_OFFSET: usize = 17;
pub const SLOT_P_BUST_OFFSET: usize = 20;
pub const SLOT_P_FAM_KILL_OFFSET: usize = 21;
pub const SLOT_P_BOTH_BUST_OFFSET: usize = 24;
pub const SLOT_P_PLAYER_OVERKILL_OFFSET: usize = 25;
pub const OFFER_PRESENT_OFFSET: usize = 0;

const LN_125: f32 = 4.828_314;

#[derive(Clone, Copy, Default)]
struct SlotOutcome {
    exp_player_delta: f32,
    exp_fam_net: f32,
    p_player_bust: f32,
    p_player_overkill: f32,
    p_both_bust: f32,
    p_fam_kill: f32,
    p_fam_overkill: f32,
    p_femme_penalty: f32,
}

impl SlotOutcome {
    /// Survival-first lexicographic comparison with `1e-6` tolerance for choosing the
    /// optimal 2nd glass partner during a Double-Fist 1st-pick preview.
    #[inline]
    fn is_better_partner_than(&self, other: &Self) -> bool {
        const EPS: f32 = 1.0e-6;
        if (self.p_player_bust - other.p_player_bust).abs() > EPS {
            return self.p_player_bust < other.p_player_bust;
        }
        if (self.p_player_overkill - other.p_player_overkill).abs() > EPS {
            return self.p_player_overkill < other.p_player_overkill;
        }
        if (self.p_fam_kill - other.p_fam_kill).abs() > EPS {
            return self.p_fam_kill > other.p_fam_kill;
        }
        if (self.p_fam_overkill - other.p_fam_overkill).abs() > EPS {
            return self.p_fam_overkill > other.p_fam_overkill;
        }
        if (self.p_femme_penalty - other.p_femme_penalty).abs() > EPS {
            return self.p_femme_penalty < other.p_femme_penalty;
        }
        (self.exp_fam_net - self.exp_player_delta)
            > (other.exp_fam_net - other.exp_player_delta) + EPS
    }
}

impl ChallengeState {
    /// Writes lossless structured observable features of length [`OBS_DIM`] (`420`) into `out`.
    /// Layout: `global[0..198]`, `slots[198..276] (3 x 26)`, `offers[276..420] (3 x 48)`.
    /// Strictly uses only observable/belief state; hidden pre-shuffle glass identities are never exposed.
    pub fn write_obs(&self, data: &GameData, out: &mut [f32]) {
        assert_eq!(out.len(), OBS_DIM);
        out.fill(0.0);
        let mut i = 0usize;

        let is_board = self.is_board_phase();
        let is_shop = self.phase == Phase::SoulShop;

        // Single pass over hand for counts, offsets, and O(1) usability checks.
        let mut active_counts = [0.0f32; NUM_ACTIVE_TRICKS];
        let mut unsealed_active = [false; NUM_ACTIVE_TRICKS];
        let mut sealed_counts = [0.0f32; NUM_ACTIVE_TRICKS];
        let mut liver_counts = [0.0f32; 4];
        let mut liver_expiring = [0.0f32; 4];
        let mut bad_buzz_count = 0.0f32;
        let mut bad_buzz_expiring = 0.0f32;
        let mut hand_alc_offset = 0i32;
        let mut expiring_alc_offset = 0i32;

        for c in &self.hand {
            let alc = c.kind.alcohol_offset();
            hand_alc_offset += alc;
            if c.remain_turns == 1 {
                expiring_alc_offset += alc;
            }
            match c.kind {
                CardKind::Active(idx) => {
                    let u = idx as usize;
                    active_counts[u] += 1.0;
                    if c.sealed {
                        sealed_counts[u] += 1.0;
                    } else {
                        unsealed_active[u] = true;
                    }
                }
                CardKind::DemonsLiver(lvl) => {
                    let l_idx = (lvl as usize).saturating_sub(1).min(3);
                    liver_counts[l_idx] += 1.0;
                    if c.remain_turns == 1 {
                        liver_expiring[l_idx] += 1.0;
                    }
                }
                CardKind::BadBuzz => {
                    bad_buzz_count += 1.0;
                    if c.remain_turns == 1 {
                        bad_buzz_expiring += 1.0;
                    }
                }
            }
        }

        // 1. Phase one-hot (6)
        let phase_idx = match self.phase {
            Phase::BoardReroll => Some(0),
            Phase::TrickPhase => Some(1),
            Phase::SelectGlass => Some(2),
            Phase::DiscardExcess => Some(3),
            Phase::FamRuleSuggest => Some(4),
            Phase::SoulShop => Some(5),
            Phase::Terminal { .. } => None,
        };
        if let Some(p) = phase_idx {
            out[i + p] = 1.0;
        }
        i += 6;

        // 2. Core round, progression & resource scalars (32)
        let (eff_player_alc, raw_player_max, eff_player_max, eff_fam_alc, eff_fam_max) = if is_shop
        {
            let lvl_max = data.player_level(self.player_level).alcohol_max;
            let raw_pmax = (lvl_max
                + self.passive_alcohol_max_bonus
                + self.persistent_alcohol_max_bonus
                + self.next_round_alc_bonus)
                .clamp(0, data.max_alcohol_max);
            let upcoming_round = if self.shop_is_lose {
                self.round
            } else {
                self.round + 1
            };
            let nxt_fmax = data.challenge_fam_alcohol_max(upcoming_round);
            (0, raw_pmax, raw_pmax.max(1), 0, nxt_fmax)
        } else {
            let raw_pmax = self.player_alcohol_max.max(0);
            (
                self.player_alcohol,
                raw_pmax,
                raw_pmax.max(1),
                self.fam_alcohol,
                self.fam_alcohol_max.max(1),
            )
        };
        let fam_max = eff_fam_max as f32;
        let player_max = eff_player_max as f32;
        let fam_needed = (eff_fam_max - eff_fam_alc).max(0) as f32;
        let player_headroom = (eff_player_max - eff_player_alc).max(0) as f32;
        let overkill_needed =
            ((eff_fam_max + data.overkill_alcohol_margin.max(1)) - eff_fam_alc).max(0) as f32;
        let (_, next_xp) = data.challenge_xp_bounds(self.player_level);
        let unlocked_sp = self.unlocked_special_drink_count(data);

        out[i] = (self.round as f32) / 99.0;
        out[i + 1] = if self.is_level4_milestone(data) {
            1.0
        } else {
            0.0
        };
        out[i + 2] = (self.effective_fam_table_level(data) as f32) / 4.0;
        out[i + 3] = if self.next_round_is_level4_milestone(data) {
            1.0
        } else {
            0.0
        };
        out[i + 4] = (self.next_round_fam_table_level(data) as f32) / 4.0;
        out[i + 5] = if !is_shop {
            (self.turn_in_round as f32 / 80.0).clamp(0.0, 1.5)
        } else {
            0.0
        };
        out[i + 6] = (eff_player_alc as f32 / 99.0).clamp(0.0, 1.5);
        out[i + 7] = (eff_player_alc as f32 / player_max).clamp(0.0, 2.0);
        out[i + 8] = player_max / 99.0;
        out[i + 9] = (self.base_player_alcohol_max as f32) / 99.0;
        out[i + 10] = player_headroom / 99.0;
        out[i + 11] = (eff_fam_alc as f32 / fam_max).clamp(0.0, 2.0);
        let r99_fam_max = data.challenge_fam_alcohol_max(data.challenge.rounds.len()) as f32;
        out[i + 12] = fam_max / r99_fam_max;
        out[i + 13] = fam_needed / r99_fam_max;
        out[i + 14] = (fam_needed / 30.0).clamp(0.0, 2.0);
        out[i + 15] = overkill_needed / r99_fam_max;
        out[i + 16] = (self.lp as f32) / 3.0;
        out[i + 17] = (self.max_lp as f32) / 3.0;
        out[i + 18] = if self.lp == 0 { 1.0 } else { 0.0 };
        out[i + 19] = (self.coins as f32) / 999.0;
        out[i + 20] = (self.persistent_alcohol_max_bonus as f32 / 30.0).clamp(-2.0, 2.0);
        out[i + 21] = if !is_shop {
            (self.fam_rule_gauge as f32) / (data.fam_rule_gauge_max.max(1) as f32)
        } else {
            0.0
        };
        out[i + 22] = if is_board {
            (self.current_board_reroll_cost(data) as f32 / 300.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        out[i + 23] = if !is_shop {
            (self.free_changes_left as f32) / 5.0
        } else {
            0.0
        };
        out[i + 24] = (self.passive_free_change_bonus as f32) / 3.0;
        out[i + 25] = (self.hand.len() as f32) / 7.0;
        out[i + 26] = (self.hand_limit as f32) / 7.0;
        out[i + 27] = (self.player_level as f32) / 20.0;
        out[i + 28] = ((next_xp - self.total_battle_xp).max(0) as f32 / 200.0).clamp(0.0, 1.5);
        out[i + 29] = (self.run_alcohol_consumed as f32 / 100.0).clamp(0.0, 2.0);
        out[i + 30] = (hand_alc_offset as f32 / 30.0).clamp(-2.0, 2.0);
        out[i + 31] = (expiring_alc_offset as f32 / 30.0).clamp(-2.0, 2.0);
        i += 32;

        // 3. Phase-gated turn, round, fam, and shop meta flags (22)
        if is_board {
            out[i] = (self.double_fist_remaining as f32) / 2.0;
            out[i + 1] = (self.double_fist_proc_pct.min(100) as f32) * 0.01;
            out[i + 2] = if self.bell_of_confusion_active {
                1.0
            } else {
                0.0
            };
            out[i + 3] = (self.bell_proc_pct.min(100) as f32) * 0.01;
            out[i + 4] = if self.pukey_kiss_active { 1.0 } else { 0.0 };
            out[i + 6] = (self.req_alcohol_addition as f32) / 20.0;
            out[i + 7] = (self.trick_coin_cost as f32) / 100.0;
        }
        if is_shop && self.shop_is_lose && self.trip_death_pending {
            out[i + 5] = 1.0;
        }
        if !is_shop {
            out[i + 8] = (self.round_req_alcohol_offset as f32) / -6.0;
            out[i + 9] = self.round_coin_multiplier / 2.0;
            out[i + 11] = (self
                .pending_doping_casts
                .iter()
                .map(|&c| c as i32)
                .sum::<i32>() as f32
                / 3.0)
                .clamp(0.0, 2.0);
        } else {
            out[i + 9] = 0.5;
            out[i + 11] = 0.0;
        }
        out[i + 10] = (unlocked_sp as f32) / 7.0;
        out[i + 12] = if self.fam_rule_gauge >= data.fam_rule_gauge_max {
            1.0
        } else {
            0.0
        };
        if self.phase == Phase::FamRuleSuggest {
            out[i + 13] = (self.current_fam_change_cost() as f32 / 500.0).clamp(0.0, 2.0);
            out[i + 14] = ((self.fam_change_count as f32) / 4.0).clamp(0.0, 2.0);
        }
        if self.phase == Phase::SoulShop {
            out[i + 15] = (self.shop_searches_left as f32) / 4.0;
            out[i + 16] = if self.shop_is_lose { 1.0 } else { 0.0 };
        }
        out[i + 17] = (self.next_round_alc_bonus as f32) / 12.0;
        out[i + 18] = (self.next_round_req_offset as f32) / -6.0;
        out[i + 19] = (self.next_round_coin_mult - 1.0).clamp(0.0, 3.0);
        out[i + 20] = (self.next_round_free_change as f32) / 3.0;
        out[i + 21] = (self.next_round_draw_count as f32) / 3.0;
        i += 22;

        // 4. Hand composition, usability, effective & permanent ranks, sealed counts, buff/debuffs (60)
        let any_unopened = if is_board {
            (0..3).any(|s| self.glass_intact[s] && !self.glass_opened[s])
        } else {
            true
        };
        let any_intact = if is_board {
            self.glass_intact.iter().any(|&x| x)
        } else {
            true
        };
        let two_intact = if is_board {
            self.glass_intact.iter().filter(|&&x| x).count() >= 2
        } else {
            true
        };
        let eff_coin_cost = if is_board { self.trick_coin_cost } else { 0 };

        for idx in 0..NUM_ACTIVE_TRICKS {
            let def = &data.active_tricks[idx];
            let usable = def.is_enabled
                && unsealed_active[idx]
                && self.locked_trick_type.is_none_or(|l| l as usize == idx)
                && self.coins >= eff_coin_cost
                && self.player_alcohol >= self.effective_threshold(data, idx, 0)
                && (!def.requires_unopened_glass || any_unopened)
                && (idx != TRICK_DOUBLE_FIST || two_intact)
                && (!matches!(
                    idx,
                    TRICK_DEMONS_BLESSING | TRICK_BREAKTHROUGH | TRICK_HEAVEN_OR_HELL
                ) || any_intact);

            out[i + idx] = active_counts[idx] / 7.0;
            out[i + 10 + idx] = if usable { 1.0 } else { 0.0 };
            out[i + 20 + idx] = if is_shop {
                0.0
            } else {
                (self.effective_rank(data, idx) as f32) / 3.0
            };
            out[i + 30 + idx] = (self.skill_ranks[idx] as f32) / 3.0;
            out[i + 40 + idx] = sealed_counts[idx] / 7.0;
        }
        for b in 0..4 {
            out[i + 50 + b] = (liver_counts[b] / 10.0).clamp(0.0, 3.0);
            out[i + 54 + b] = (liver_expiring[b] / 10.0).clamp(0.0, 3.0);
        }
        out[i + 58] = (bad_buzz_count / 4.0).clamp(0.0, 2.0);
        out[i + 59] = (bad_buzz_expiring / 4.0).clamp(0.0, 2.0);
        i += 60;

        // 5. Active Fam rules multi-hot (19)
        for r in 0..NUM_FAM_SKILLS {
            if self.has_active_fam_rule(r) {
                out[i + r] = 1.0;
            }
        }
        i += NUM_FAM_SKILLS;

        // 6. Pending/Suggested Fam rules multi-hot (19)
        if self.phase == Phase::FamRuleSuggest {
            for &r in self.pending_fam_rules_slice() {
                let ru = r as usize;
                if ru < NUM_FAM_SKILLS {
                    out[i + ru] = 1.0;
                }
            }
        }
        i += NUM_FAM_SKILLS;

        // 7. Unlocked drinks multi-hot (12)
        for d_idx in 0..NUM_DRINKS {
            if self.is_drink_unlocked(d_idx) {
                out[i + d_idx] = 1.0;
            }
        }
        i += NUM_DRINKS;

        // 8. Round / next-round drink boosts (12)
        let boosts = if is_shop {
            &self.next_round_drink_boosts
        } else {
            &self.round_drink_boosts
        };
        for d_idx in 0..NUM_DRINKS {
            out[i + d_idx] = ((boosts[d_idx] - 1.0) / 2.0).clamp(0.0, 2.0);
        }
        i += NUM_DRINKS;

        // 9. Ver.1.0.2 economy, round modifier, safety, XP, shop-pool, and trick-state scalars (16)
        out[i] = if self.phase == Phase::BoardReroll {
            (self.calc_board_accept_bonus(data) as f32 / 200.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        out[i + 1] = if is_board {
            (self.next_paid_board_reroll_cost(data) as f32 / 300.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        out[i + 2] = (self.passive_alcohol_max_bonus as f32 / 60.0).clamp(0.0, 2.0);
        out[i + 3] = if !is_shop {
            (self.round_alc_bonus as f32 / 12.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        out[i + 4] = if !is_shop {
            (self.round_femme_penalty as f32 / 30.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        out[i + 5] = if !is_shop {
            (self.round_free_change_bonus as f32 / 3.0).clamp(0.0, 2.0)
        } else {
            0.0
        };
        out[i + 6] = if is_board && self.cool_off_would_self_destruct(data) {
            1.0
        } else {
            0.0
        };
        out[i + 7] = ((i64::from(raw_player_max) + i64::from(data.overkill_alcohol_margin.max(1))
            - i64::from(eff_player_alc))
        .max(0) as f32
            / 99.0)
            .clamp(0.0, 1.5);
        out[i + 8] = if self.player_level >= data.player_levels.len() {
            0.0
        } else {
            let rem_xp = i64::from(next_xp)
                - i64::from(self.total_battle_xp)
                - i64::from(self.run_alcohol_consumed);
            (rem_xp as f32 / 200.0).clamp(-1.0, 1.5)
        };
        out[i + 9] = ((data.virtue_soul_mask & !self.owned_unique_souls).count_ones() as f32
            / data.total_virtue_souls.max(1) as f32)
            .clamp(0.0, 1.0);
        out[i + 10] = ((data.win_unique_soul_mask & !self.owned_unique_souls).count_ones() as f32
            / data.total_win_unique_souls.max(1) as f32)
            .clamp(0.0, 1.0);
        out[i + 11] = if is_board && self.pukey_kiss_active {
            (self.pukey_kiss_keep_checks as f32 / 3.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for k in 0..4 {
            out[i + 12 + k] = if !is_shop {
                (self.pending_doping_casts[k] as f32 / 3.0).clamp(0.0, 2.0)
            } else {
                0.0
            };
        }
        i += 16;
        debug_assert_eq!(i, GLOBAL_DIM);

        // 10. Structured Slot representations: 3 x 26 = 78 (strictly board-phase gated)
        if is_board {
            let worlds = self.belief.consistent_worlds();
            let femme = self.has_active_fam_rule(FAM_FEMMES_BLESSING);
            let overkill_margin = data.overkill_alcohol_margin.max(1);

            for s in 0..3 {
                if !self.glass_intact[s] {
                    continue;
                }
                let base = GLOBAL_DIM + s * SLOT_DIM;
                let dist = self.belief.slot_drink_distribution(s);
                out[base..base + NUM_DRINKS].copy_from_slice(&dist);

                let gmult = self.glass_mult[s];
                let slot_rmult = self.slot_rule_mult(s);
                out[base + SLOT_INTACT_OFFSET] = 1.0;
                out[base + 13] = if self.glass_opened[s] { 1.0 } else { 0.0 };
                out[base + SLOT_FIRST_PICK_OFFSET] = if self.first_player_pick == Some(s) {
                    1.0
                } else {
                    0.0
                };
                out[base + SLOT_CERTAIN_OFFSET] = if self.belief.is_slot_certain(s) {
                    1.0
                } else {
                    0.0
                };
                out[base + 16] = ((gmult.max(1) as f32).ln() / LN_125).clamp(0.0, 2.0);

                let mut intrinsic_slot_delta = 0.0f32;
                for &(drinks, w_prob) in worlds.as_slice() {
                    let d = data.drink(drinks[s] as usize);
                    intrinsic_slot_delta +=
                        w_prob * (self.preview_fam_drink_delta(d, slot_rmult, gmult) as f32);
                }
                out[base + SLOT_EXP_ALC_OFFSET] = (intrinsic_slot_delta / 99.0).clamp(-1.0, 1.0);

                if self.first_player_pick == Some(s) {
                    continue;
                }

                let first_pick = self.first_player_pick;
                let mut rem = [0usize; 3];
                let mut rem_len = 0usize;
                for (s2, &intact) in self.glass_intact.iter().enumerate() {
                    if intact && s2 != s && first_pick != Some(s2) {
                        rem[rem_len] = s2;
                        rem_len += 1;
                    }
                }
                let is_double_fist_first_pick =
                    self.double_fist_remaining == 2 && first_pick.is_none();
                let p_halve = (self.double_fist_proc_pct.min(100) as f32) * 0.01;
                let p_bell_two = if !is_double_fist_first_pick
                    && self.bell_of_confusion_active
                    && rem_len >= 2
                {
                    (self.bell_proc_pct.min(100) as f32) * 0.01
                } else {
                    0.0
                };
                let p_bell_one = 1.0 - p_bell_two;

                let accumulate_outcome = |acc: &mut SlotOutcome,
                                          drinks: &[u8; 3],
                                          picks_slice: &[usize],
                                          fam_picks: &[usize],
                                          prob: f32| {
                    let defer_last_call =
                        self.pukey_kiss_active && self.has_active_fam_rule(FAM_LAST_CALL);
                    // 1. Fam drinks first (`GA_MainGameState_Cheer` order).
                    let mut fam_turn_raw = 0i32;
                    for &fs in fam_picks {
                        let d = data.drink(drinks[fs] as usize);
                        fam_turn_raw += self.preview_fam_drink_delta_at(
                            d,
                            self.slot_rule_mult(fs),
                            self.glass_mult[fs],
                            self.fam_alcohol,
                        );
                    }
                    let (next_fam, fam_turn_alc_delta, fam_busted_first) = if !fam_picks.is_empty()
                    {
                        let eff_delta = self.preview_fam_drink_effective_delta_opt(
                            data,
                            self.fam_alcohol,
                            fam_turn_raw,
                            !defer_last_call,
                        );
                        let nf = (self.fam_alcohol + eff_delta).max(0);
                        (
                            nf,
                            eff_delta,
                            !defer_last_call && nf >= self.fam_alcohol_max,
                        )
                    } else {
                        (self.fam_alcohol, 0, false)
                    };

                    // 2. Player always drinks second (even when Fam busted first), weighting Double-Fist halve.
                    let mut player_turn_sum = 0i32;
                    for &ps in picks_slice {
                        let d = data.drink(drinks[ps] as usize);
                        let raw_glass = self.preview_fam_drink_delta_at(
                            d,
                            self.slot_rule_mult(ps),
                            self.glass_mult[ps],
                            self.fam_alcohol,
                        );
                        player_turn_sum += self.apply_player_per_glass_effects(d, raw_glass);
                    }
                    let raw_player_delta = player_turn_sum;

                    for (halve, ph) in [(true, p_halve), (false, 1.0 - p_halve)] {
                        if ph <= 0.0 {
                            continue;
                        }
                        let branch_p = prob * ph;
                        let mut delta = raw_player_delta;
                        if halve && delta > 0 {
                            delta /= 2;
                        }

                        let mut fam_killed = fam_busted_first;
                        let mut pl_busted = false;
                        let mut eff_max = self.player_alcohol_max;
                        let final_fam;
                        let next_pl;
                        let player_turn_alc_delta;
                        if self.pukey_kiss_active {
                            player_turn_alc_delta = 0;
                            let shifted = delta.max(0);
                            let eff_shifted = self.preview_fam_drink_effective_delta_opt(
                                data, next_fam, shifted, true,
                            );
                            final_fam = (next_fam + eff_shifted).max(0);
                            next_pl = self.player_alcohol;
                            if final_fam >= self.fam_alcohol_max {
                                fam_killed = true;
                            }
                        } else {
                            player_turn_alc_delta = delta;
                            final_fam = next_fam;
                            next_pl = (self.player_alcohol + delta).max(0);
                            if next_pl >= self.player_alcohol_max {
                                pl_busted = true;
                            }
                        }

                        if femme
                            && !fam_picks.is_empty()
                            && player_turn_alc_delta <= fam_turn_alc_delta
                        {
                            acc.p_femme_penalty += branch_p;
                            eff_max = (self.player_alcohol_max - FEMME_BLESSING_MAX_PENALTY)
                                .clamp(0, data.max_alcohol_max);
                            if next_pl >= eff_max {
                                pl_busted = true;
                            }
                        }

                        acc.exp_player_delta += branch_p * ((next_pl - self.player_alcohol) as f32);
                        acc.exp_fam_net += branch_p * ((final_fam - self.fam_alcohol) as f32);
                        if fam_killed && pl_busted {
                            acc.p_both_bust += branch_p;
                        } else if fam_killed {
                            acc.p_fam_kill += branch_p;
                            if final_fam >= self.fam_alcohol_max + overkill_margin {
                                acc.p_fam_overkill += branch_p;
                            }
                        } else if pl_busted {
                            acc.p_player_bust += branch_p;
                            if next_pl >= eff_max + overkill_margin {
                                acc.p_player_overkill += branch_p;
                            }
                        }
                    }
                };

                let outcome = if is_double_fist_first_pick && rem_len >= 2 {
                    // Fair-Play optimal-partner preview: candidate partner `s2` is fixed across all worlds.
                    let mut best: Option<SlotOutcome> = None;
                    for (p_idx, &s2) in rem[..rem_len].iter().enumerate() {
                        let mut fam_rem = [0usize; 2];
                        let mut fam_len = 0usize;
                        for (r_idx, &fs) in rem[..rem_len].iter().enumerate() {
                            if r_idx != p_idx && fam_len < fam_rem.len() {
                                fam_rem[fam_len] = fs;
                                fam_len += 1;
                            }
                        }
                        let mut cand = SlotOutcome::default();
                        for &(drinks, w_prob) in worlds.as_slice() {
                            accumulate_outcome(
                                &mut cand,
                                &drinks,
                                &[s, s2],
                                &fam_rem[..fam_len],
                                w_prob,
                            );
                        }
                        if best.is_none_or(|b| cand.is_better_partner_than(&b)) {
                            best = Some(cand);
                        }
                    }
                    best.unwrap_or_default()
                } else {
                    let mut acc = SlotOutcome::default();
                    for &(drinks, w_prob) in worlds.as_slice() {
                        if is_double_fist_first_pick {
                            if rem_len == 1 {
                                accumulate_outcome(&mut acc, &drinks, &[s, rem[0]], &[], w_prob);
                            } else {
                                accumulate_outcome(&mut acc, &drinks, &[s], &[], w_prob);
                            }
                        } else {
                            let mut picks = [0usize; 2];
                            let picks_slice: &[usize] = if let Some(first) = first_pick {
                                picks[0] = first;
                                picks[1] = s;
                                &picks[..2]
                            } else {
                                picks[0] = s;
                                &picks[..1]
                            };
                            if p_bell_two > 0.0 {
                                accumulate_outcome(
                                    &mut acc,
                                    &drinks,
                                    picks_slice,
                                    &rem[..rem_len],
                                    w_prob * p_bell_two,
                                );
                            }
                            if p_bell_one > 0.0 {
                                let w_one = w_prob * p_bell_one;
                                if rem_len == 0 {
                                    accumulate_outcome(&mut acc, &drinks, picks_slice, &[], w_one);
                                } else {
                                    let fam_p = w_one / (rem_len as f32);
                                    for &fs in &rem[..rem_len] {
                                        accumulate_outcome(
                                            &mut acc,
                                            &drinks,
                                            picks_slice,
                                            &[fs],
                                            fam_p,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    acc
                };

                out[base + 18] = (outcome.exp_player_delta / 99.0).clamp(-1.0, 1.0);
                out[base + 19] = (outcome.exp_fam_net / 99.0).clamp(-1.0, 1.0);
                out[base + SLOT_P_BUST_OFFSET] = outcome.p_player_bust.clamp(0.0, 1.0);
                out[base + SLOT_P_FAM_KILL_OFFSET] = outcome.p_fam_kill.clamp(0.0, 1.0);
                out[base + 22] = outcome.p_fam_overkill.clamp(0.0, 1.0);
                out[base + 23] = outcome.p_femme_penalty.clamp(0.0, 1.0);
                out[base + SLOT_P_BOTH_BUST_OFFSET] = outcome.p_both_bust.clamp(0.0, 1.0);
                out[base + SLOT_P_PLAYER_OVERKILL_OFFSET] =
                    outcome.p_player_overkill.clamp(0.0, 1.0);
            }
        }
        i += 3 * SLOT_DIM;

        // 11. Structured Soul Shop offer representations: 3 x 48 = 144
        if self.phase == Phase::SoulShop {
            for (k, offer_opt) in self.shop_offers.iter().enumerate() {
                if let Some(s_idx) = offer_opt {
                    let soul = &data.souls[*s_idx];
                    let base = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
                    out[base + OFFER_PRESENT_OFFSET] = 1.0;
                    out[base + 1] = if self.coins >= soul.required_coin {
                        1.0
                    } else {
                        0.0
                    };
                    out[base + 2] = (soul.required_coin as f32) / 100.0;
                    out[base + 3] = if soul.category == SoulCategory::Common {
                        1.0
                    } else {
                        0.0
                    };
                    out[base + 4] = if soul.category == SoulCategory::Unique {
                        1.0
                    } else {
                        0.0
                    };
                    out[base + 5] = (soul.passive_alcohol_max_bonus as f32) / 12.0;
                    out[base + 6] = (soul.passive_free_change_bonus as f32) / 2.0;
                    out[base + 7] = (soul.next_alcohol_max_bonus as f32) / 12.0;
                    out[base + 8] = (soul.next_req_alcohol_offset as f32) / -3.0;
                    out[base + 9] = soul.next_coin_multiplier - 1.0;
                    out[base + 10] = soul.next_free_change_bonus as f32;
                    out[base + 11] = (soul.next_draw_count as f32) / 2.0;

                    let u_base = base + 12;
                    for &d_idx in &soul.unlock_drinks {
                        out[u_base + d_idx] = 1.0;
                    }

                    let b_base = u_base + NUM_DRINKS;
                    for &(d_idx, mult) in &soul.next_drink_boosts {
                        out[b_base + d_idx] = (mult - 1.0).clamp(0.0, 2.0);
                    }

                    let r_base = b_base + NUM_DRINKS;
                    for &sk_idx in &soul.rank_up_skills {
                        out[r_base + sk_idx] = 1.0;
                    }

                    let t_base = r_base + NUM_ACTIVE_TRICKS;
                    out[t_base] = (soul.rank_up_to as f32) / 3.0;
                    out[t_base + 1] = soul
                        .rank_up_skills
                        .first()
                        .map(|&sk| self.skill_ranks[sk] as f32 / 3.0)
                        .unwrap_or(0.0);
                }
            }
        }
        i += 3 * OFFER_DIM;
        debug_assert_eq!(i, OBS_DIM);
    }
}
