use crate::action::CardKind;
use crate::data::{GameData, NUM_ACTIVE_TRICKS, NUM_DRINKS, NUM_FAM_SKILLS, SoulCategory};
use crate::state::{
    ChallengeState, FAM_FEMMES_BLESSING, FEMME_BLESSING_MAX_PENALTY, Phase, TRICK_BREAKTHROUGH,
    TRICK_DEMONS_BLESSING, TRICK_HEAVEN_OR_HELL, TRICK_RESETTING_SHOT,
};

pub const STATUS_DIM: usize = 93;
pub const SLOT_DIM: usize = 26;
pub const OFFER_DIM: usize = 52;
pub const TRICK_DIM: usize = 8;
pub const FAM_RULE_DIM: usize = 23;
pub const NUM_TOKENS: usize = 1 + 3 + 3 + NUM_ACTIVE_TRICKS + 2;

pub const SLOTS_OFFSET: usize = STATUS_DIM;
pub const OFFERS_OFFSET: usize = SLOTS_OFFSET + 3 * SLOT_DIM;
pub const TRICKS_OFFSET: usize = OFFERS_OFFSET + 3 * OFFER_DIM;
pub const FAM_RULES_OFFSET: usize = TRICKS_OFFSET + NUM_ACTIVE_TRICKS * TRICK_DIM;
pub const OBS_DIM: usize = FAM_RULES_OFFSET + 2 * FAM_RULE_DIM;

pub const STATUS_SHOP_IS_LOSE_OFFSET: usize = 53;
pub const STATUS_DRINK_BOOSTS_OFFSET: usize = 81;

pub const SLOT_INTACT_OFFSET: usize = 12;
pub const SLOT_FIRST_PICK_OFFSET: usize = 14;
pub const SLOT_CERTAIN_OFFSET: usize = 15;
pub const SLOT_EXP_ALC_OFFSET: usize = 17;
pub const SLOT_P_BUST_OFFSET: usize = 20;
pub const SLOT_P_FAM_KILL_OFFSET: usize = 21;
pub const SLOT_P_OVERKILL_OFFSET: usize = 24;
pub const SLOT_P_BOTH_BUST_OFFSET: usize = 25;

pub const OFFER_PRESENT_OFFSET: usize = 0;
pub const OFFER_COINS_AFTER_BUY_OFFSET: usize = 48;

pub const TRICK_PRESENT_OFFSET: usize = 0;
pub const FAM_RULE_PRESENT_OFFSET: usize = 0;

/// AdaLN conditioning slice indices extracted from the Status token:
/// `[phase[0..6], round/99, is_level4_milestone, lp==0, shop_is_lose]`.
pub const COND_DIM: usize = 10;
pub const COND_INDICES: [usize; COND_DIM] =
    [0, 1, 2, 3, 4, 5, 6, 7, 24, STATUS_SHOP_IS_LOSE_OFFSET];

/// Learned Fourier (`PeriodicEmbeddings`) scalar indices in the Status token:
/// `[round, turn, eff_player_alc, player_headroom, fam_needed, coins, reroll_cost, xp_gap, player_overkill_headroom]`.
pub const STATUS_FOURIER_INDICES: [usize; 9] = [6, 11, 12, 16, 19, 25, 28, 34, 38];

/// Learned Fourier scalar indices in each Glass Slot token:
/// `[intrinsic_slot_delta, exp_player_delta]`.
pub const SLOT_FOURIER_INDICES: [usize; 2] = [SLOT_EXP_ALC_OFFSET, 18];

/// Learned Fourier scalar indices in each Shop Offer token:
/// `[required_coin, coins_after_buy]`.
pub const OFFER_FOURIER_INDICES: [usize; 2] = [2, OFFER_COINS_AFTER_BUY_OFFSET];

const LN_125: f32 = 4.828_314;

impl ChallengeState {
    /// Writes lossless structured observable features of length [`OBS_DIM`] (`453`) into `out`.
    /// Layout:
    /// - `status[0..93]` (1 token)
    /// - `slots[93..171]` (3 x 26)
    /// - `offers[171..327]` (3 x 52)
    /// - `tricks[327..407]` (10 x 8)
    /// - `fam_rules[407..453]` (2 x 23: active, pending)
    ///
    /// Strictly uses only observable/belief state; hidden pre-shuffle glass identities are never exposed.
    pub fn write_obs(&self, data: &GameData, out: &mut [f32]) {
        assert_eq!(out.len(), OBS_DIM);
        out.fill(0.0);
        let mut i = 0usize;

        let is_board = self.is_board_phase();
        let is_shop = self.phase == Phase::SoulShop;
        let overkill_margin = data.overkill_alcohol_margin.max(1);

        // Single pass over hand for counts, offsets, and O(1) usability checks.
        let mut active_counts = [0.0f32; NUM_ACTIVE_TRICKS];
        let mut unsealed_active = [false; NUM_ACTIVE_TRICKS];
        let mut sealed_counts = [0.0f32; NUM_ACTIVE_TRICKS];
        let mut total_active_count = 0usize;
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
                    total_active_count += 1;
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

        // 1. Status token: Phase one-hot (6)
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

        // 2. Status token: Core round, progression & resource scalars (33)
        let (eff_player_alc, eff_player_max, eff_fam_alc, eff_fam_max) = if is_shop {
            let lvl_max = data.player_level(self.player_level).alcohol_max;
            let nxt_pmax = (lvl_max
                + self.passive_alcohol_max_bonus
                + self.persistent_alcohol_max_bonus
                + self.next_round_alc_bonus)
                .clamp(0, data.max_alcohol_max)
                .max(1);
            let upcoming_round = if self.shop_is_lose {
                self.round
            } else {
                self.round + 1
            };
            let nxt_fmax = data.challenge_fam_alcohol_max(upcoming_round);
            (0, nxt_pmax, 0, nxt_fmax)
        } else {
            (
                self.player_alcohol,
                self.player_alcohol_max.max(1),
                self.fam_alcohol,
                self.fam_alcohol_max.max(1),
            )
        };
        let fam_max = eff_fam_max as f32;
        let player_max = eff_player_max as f32;
        let fam_needed = (eff_fam_max - eff_fam_alc).max(0) as f32;
        let player_headroom = (eff_player_max - eff_player_alc).max(0) as f32;
        let player_overkill_headroom =
            ((eff_player_max + overkill_margin) - eff_player_alc).max(0) as f32;
        let overkill_needed = ((eff_fam_max + overkill_margin) - eff_fam_alc).max(0) as f32;
        let (_, next_xp) = data.challenge_xp_bounds(self.player_level);
        let unlocked_sp = self.unlocked_special_drink_count(data);
        let r99_fam_max = data.challenge_fam_alcohol_max(data.challenge.rounds.len()) as f32;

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
        out[i + 32] = player_overkill_headroom / 99.0;
        i += 33;

        // 3. Status token: Phase-gated turn, round, fam, and shop meta flags (20)
        // (`fam_change_cost` and `fam_change_count` live exclusively in the Pending FamRule token.)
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
        if is_shop {
            out[i + 13] = (self.shop_searches_left as f32) / 4.0;
            out[i + 14] = if self.shop_is_lose { 1.0 } else { 0.0 };
        }
        debug_assert_eq!(i + 14, STATUS_SHOP_IS_LOSE_OFFSET);
        out[i + 15] = (self.next_round_alc_bonus as f32) / 12.0;
        out[i + 16] = (self.next_round_req_offset as f32) / -6.0;
        out[i + 17] = (self.next_round_coin_mult - 1.0).clamp(0.0, 3.0);
        out[i + 18] = (self.next_round_free_change as f32) / 3.0;
        out[i + 19] = (self.next_round_draw_count as f32) / 3.0;
        i += 20;

        // 4. Status token: Hand buff/debuff counts (10)
        for b in 0..4 {
            out[i + b] = (liver_counts[b] / 10.0).clamp(0.0, 3.0);
            out[i + 4 + b] = (liver_expiring[b] / 10.0).clamp(0.0, 3.0);
        }
        out[i + 8] = (bad_buzz_count / 4.0).clamp(0.0, 2.0);
        out[i + 9] = (bad_buzz_expiring / 4.0).clamp(0.0, 2.0);
        i += 10;

        // 5. Status token: Unlocked drinks multi-hot (12)
        for d_idx in 0..NUM_DRINKS {
            if self.is_drink_unlocked(d_idx) {
                out[i + d_idx] = 1.0;
            }
        }
        i += NUM_DRINKS;

        // 6. Status token: Round / next-round drink boosts (12)
        debug_assert_eq!(i, STATUS_DRINK_BOOSTS_OFFSET);
        let boosts = if is_shop {
            &self.next_round_drink_boosts
        } else {
            &self.round_drink_boosts
        };
        for d_idx in 0..NUM_DRINKS {
            out[i + d_idx] = ((boosts[d_idx] - 1.0) / 2.0).clamp(0.0, 2.0);
        }
        i += NUM_DRINKS;
        debug_assert_eq!(i, STATUS_DIM);

        // 7. Structured Glass Slot tokens: 3 x 26 = 78 (strictly board-phase gated)
        if is_board {
            let worlds = self.belief.consistent_worlds();
            let rule_mult = self.glass_alcohol_rule_mult();
            let femme = self.has_active_fam_rule(FAM_FEMMES_BLESSING);

            for s in 0..3 {
                if !self.glass_intact[s] {
                    continue;
                }
                let base = SLOTS_OFFSET + s * SLOT_DIM;
                let dist = self.belief.slot_drink_distribution(s);
                out[base..base + NUM_DRINKS].copy_from_slice(&dist);

                let gmult = self.glass_mult[s];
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
                out[base + 16] = (gmult.max(1) as f32).ln() / LN_125;

                let mut intrinsic_slot_delta = 0.0f32;
                for &(drinks, w_prob) in worlds.as_slice() {
                    let d = data.drink(drinks[s] as usize);
                    intrinsic_slot_delta +=
                        w_prob * (self.preview_fam_drink_delta(d, rule_mult, gmult) as f32);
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

                let mut exp_player_delta = 0.0f32;
                let mut exp_fam_net = 0.0f32;
                let mut p_player_bust = 0.0f32;
                let mut p_fam_kill = 0.0f32;
                let mut p_fam_overkill = 0.0f32;
                let mut p_femme_penalty = 0.0f32;
                let mut p_player_overkill = 0.0f32;
                let mut p_both_bust = 0.0f32;

                for &(drinks, w_prob) in worlds.as_slice() {
                    let mut eval_outcome = |picks_slice: &[usize],
                                            fam_picks: &[usize],
                                            prob: f32| {
                        // 1. Fam drinks first (`GA_MainGameState_Cheer` order).
                        let mut fam_turn_raw = 0i32;
                        for &fs in fam_picks {
                            let d = data.drink(drinks[fs] as usize);
                            fam_turn_raw +=
                                self.preview_fam_drink_delta(d, rule_mult, self.glass_mult[fs]);
                        }
                        let (next_fam, fam_turn_alc_delta, fam_busted_first) =
                            if !fam_picks.is_empty() {
                                let eff_delta = self.preview_fam_drink_effective_delta(
                                    data,
                                    self.fam_alcohol,
                                    fam_turn_raw,
                                );
                                let nf = (self.fam_alcohol + eff_delta).max(0);
                                (nf, eff_delta, nf >= self.fam_alcohol_max)
                            } else {
                                (self.fam_alcohol, 0, false)
                            };

                        // 2. Player always drinks second (even when Fam busted first), weighting Double-Fist halve.
                        let mut player_turn_raw = 0i32;
                        for &ps in picks_slice {
                            let d = data.drink(drinks[ps] as usize);
                            player_turn_raw += self.preview_fam_drink_delta_at(
                                d,
                                rule_mult,
                                self.glass_mult[ps],
                                next_fam,
                            );
                        }
                        let raw_player_delta = player_turn_raw + hand_alc_offset;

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
                            let mut eff_pl_max = self.player_alcohol_max;
                            let final_fam;
                            let next_pl;
                            let player_turn_alc_delta;
                            if self.pukey_kiss_active {
                                player_turn_alc_delta = 0;
                                let shifted = delta.max(0);
                                final_fam =
                                    self.preview_fam_after_drink_from(data, next_fam, shifted);
                                next_pl = self.player_alcohol;
                                if final_fam >= self.fam_alcohol_max {
                                    fam_killed = true;
                                }
                            } else {
                                player_turn_alc_delta = delta;
                                final_fam = next_fam;
                                next_pl = (self.player_alcohol + delta).max(0);
                                if next_pl >= eff_pl_max {
                                    pl_busted = true;
                                }
                            }

                            if femme
                                && !fam_picks.is_empty()
                                && !picks_slice.is_empty()
                                && player_turn_alc_delta <= fam_turn_alc_delta
                            {
                                p_femme_penalty += branch_p;
                                eff_pl_max = (self.player_alcohol_max - FEMME_BLESSING_MAX_PENALTY)
                                    .clamp(0, data.max_alcohol_max);
                                if next_pl >= eff_pl_max {
                                    pl_busted = true;
                                }
                            }

                            exp_player_delta += branch_p * ((next_pl - self.player_alcohol) as f32);
                            exp_fam_net += branch_p * ((final_fam - self.fam_alcohol) as f32);
                            if fam_killed && !pl_busted {
                                p_fam_kill += branch_p;
                                if final_fam >= self.fam_alcohol_max + overkill_margin {
                                    p_fam_overkill += branch_p;
                                }
                            } else if pl_busted && !fam_killed {
                                p_player_bust += branch_p;
                                if next_pl >= eff_pl_max + overkill_margin {
                                    p_player_overkill += branch_p;
                                }
                            } else if pl_busted && fam_killed {
                                p_both_bust += branch_p;
                            }
                        }
                    };

                    if is_double_fist_first_pick {
                        if rem_len >= 2 {
                            let partner_p = w_prob / (rem_len as f32);
                            for (p_idx, &s2) in rem[..rem_len].iter().enumerate() {
                                let mut fam_rem = [0usize; 2];
                                let mut fam_len = 0usize;
                                for (r_idx, &fs) in rem[..rem_len].iter().enumerate() {
                                    if r_idx != p_idx && fam_len < fam_rem.len() {
                                        fam_rem[fam_len] = fs;
                                        fam_len += 1;
                                    }
                                }
                                eval_outcome(&[s, s2], &fam_rem[..fam_len], partner_p);
                            }
                        } else if rem_len == 1 {
                            eval_outcome(&[s, rem[0]], &[], w_prob);
                        } else {
                            eval_outcome(&[s], &[], w_prob);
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
                            eval_outcome(picks_slice, &rem[..rem_len], w_prob * p_bell_two);
                        }
                        if p_bell_one > 0.0 {
                            let w_one = w_prob * p_bell_one;
                            if rem_len == 0 {
                                eval_outcome(picks_slice, &[], w_one);
                            } else {
                                let fam_p = w_one / (rem_len as f32);
                                for &fs in &rem[..rem_len] {
                                    eval_outcome(picks_slice, &[fs], fam_p);
                                }
                            }
                        }
                    }
                }

                out[base + 18] = (exp_player_delta / 99.0).clamp(-1.0, 1.0);
                out[base + 19] = (exp_fam_net / 99.0).clamp(-1.0, 1.0);
                out[base + SLOT_P_BUST_OFFSET] = p_player_bust.clamp(0.0, 1.0);
                out[base + SLOT_P_FAM_KILL_OFFSET] = p_fam_kill.clamp(0.0, 1.0);
                out[base + 22] = p_fam_overkill.clamp(0.0, 1.0);
                out[base + 23] = p_femme_penalty.clamp(0.0, 1.0);
                out[base + SLOT_P_OVERKILL_OFFSET] = p_player_overkill.clamp(0.0, 1.0);
                out[base + SLOT_P_BOTH_BUST_OFFSET] = p_both_bust.clamp(0.0, 1.0);
            }
        }
        i += 3 * SLOT_DIM;
        debug_assert_eq!(i, OFFERS_OFFSET);

        // 8. Structured Soul Shop offer tokens: 3 x 52 = 156
        if is_shop {
            for (k, offer_opt) in self.shop_offers.iter().enumerate() {
                if let Some(s_idx) = offer_opt {
                    let soul = &data.souls[*s_idx];
                    let base = OFFERS_OFFSET + k * OFFER_DIM;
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

                    out[base + OFFER_COINS_AFTER_BUY_OFFSET] =
                        ((self.coins - soul.required_coin) as f32 / 999.0).clamp(-1.0, 2.0);
                    out[base + 49] = if soul
                        .unlock_drinks
                        .iter()
                        .any(|&d| !self.is_drink_unlocked(d))
                    {
                        1.0
                    } else {
                        0.0
                    };
                    out[base + 50] = if soul
                        .next_drink_boosts
                        .iter()
                        .any(|&(d, _)| self.is_drink_unlocked(d))
                    {
                        1.0
                    } else {
                        0.0
                    };
                    out[base + 51] = if soul
                        .rank_up_skills
                        .iter()
                        .any(|&sk| self.skill_ranks[sk] < soul.rank_up_to)
                    {
                        1.0
                    } else {
                        0.0
                    };
                }
            }
        }
        i += 3 * OFFER_DIM;
        debug_assert_eq!(i, TRICKS_OFFSET);

        // 9. Structured Trick tokens: 10 x 8 = 80
        // In SoulShop, all 10 tricks stay active so Offer <-> Trick can attend over permanent ranks.
        // Outside SoulShop, only tricks currently in hand (`count > 0`) are active.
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
        let eff_coin_cost = if is_board { self.trick_coin_cost } else { 0 };

        for idx in 0..NUM_ACTIVE_TRICKS {
            let present = is_shop || active_counts[idx] > 0.0;
            if !present {
                continue;
            }
            let def = &data.active_tricks[idx];
            let thr0 = self.effective_threshold(data, idx, 0);
            let usable = !is_shop
                && def.is_enabled
                && unsealed_active[idx]
                && self.locked_trick_type.is_none_or(|l| l as usize == idx)
                && self.coins >= eff_coin_cost
                && self.player_alcohol >= thr0
                && (idx != TRICK_RESETTING_SHOT || total_active_count > 1)
                && (!def.requires_unopened_glass || any_unopened)
                && (!matches!(
                    idx,
                    TRICK_DEMONS_BLESSING | TRICK_BREAKTHROUGH | TRICK_HEAVEN_OR_HELL
                ) || any_intact);

            let base = TRICKS_OFFSET + idx * TRICK_DIM;
            out[base + TRICK_PRESENT_OFFSET] = 1.0;
            out[base + 1] = active_counts[idx] / 7.0;
            out[base + 2] = if usable { 1.0 } else { 0.0 };
            out[base + 3] = (self.effective_rank(data, idx) as f32) / 3.0;
            out[base + 4] = (self.skill_ranks[idx] as f32) / 3.0;
            out[base + 5] = sealed_counts[idx] / 7.0;
            out[base + 6] = ((eff_player_alc - thr0) as f32 / 15.0).clamp(-2.0, 2.0);
            out[base + 7] = if !is_shop && self.locked_trick_type == Some(idx as u8) {
                1.0
            } else {
                0.0
            };
        }
        i += NUM_ACTIVE_TRICKS * TRICK_DIM;
        debug_assert_eq!(i, FAM_RULES_OFFSET);

        // 10. Structured FamRule tokens: 2 x 23 = 46 (token 0 = active rules, token 1 = pending rules)
        if self.active_fam_rules != 0 {
            let base = FAM_RULES_OFFSET;
            out[base + FAM_RULE_PRESENT_OFFSET] = 1.0;
            for r in 0..NUM_FAM_SKILLS {
                if self.has_active_fam_rule(r) {
                    out[base + 2 + r] = 1.0;
                }
            }
        }
        if self.phase == Phase::FamRuleSuggest {
            let pending = self.pending_fam_rules_slice();
            if !pending.is_empty() {
                let base = FAM_RULES_OFFSET + FAM_RULE_DIM;
                out[base + FAM_RULE_PRESENT_OFFSET] = 1.0;
                out[base + 1] = 1.0;
                for &r in pending {
                    let ru = r as usize;
                    if ru < NUM_FAM_SKILLS {
                        out[base + 2 + ru] = 1.0;
                    }
                }
                out[base + 21] = (self.current_fam_change_cost() as f32 / 500.0).clamp(0.0, 2.0);
                out[base + 22] = (self.fam_change_count as f32 / 4.0).clamp(0.0, 2.0);
            }
        }
        i += 2 * FAM_RULE_DIM;
        debug_assert_eq!(i, OBS_DIM);
    }
}
