use anyhow::Result;
use pukey_engine::Val5;
use pukey_engine::search::{
    TreeSearch, WaveBatch, is_toast_action, run_search_cpu_checked, validate_search_decision,
};
use pukey_engine::{build_action_classes, search::effective_action_mask, sole_action_class_rep};
use pukey_sim::action::CardKind;
use pukey_sim::data::{NUM_ACTIVE_TRICKS, NUM_DRINKS, NUM_FAM_SKILLS, SoulCategory};
use pukey_sim::state::{
    FAM_ARMAGEDDON, FAM_ASTAQUILA, FAM_DOUBLE, FAM_HELLSPIRYTUS, FAM_TRIPLE,
    TRICK_BELL_OF_CONFUSION, TRICK_BREAKTHROUGH, TRICK_CHECK, TRICK_COOL_OFF,
    TRICK_DEMONS_BLESSING, TRICK_DOPING, TRICK_DOUBLE_FIST, TRICK_HEAVEN_OR_HELL, TRICK_PUKEY_KISS,
    TRICK_RESETTING_SHOT,
};
use pukey_sim::{
    Action, ChallengeState, GameData, NUM_ACTIONS, NUM_CARD_TYPES, OBS_DIM, Phase, Rng, StepResult,
};
use rayon::prelude::*;
use serde::Serialize;
use std::time::Instant;
use tch::Device;

use crate::gpu_eval::{CaptureMode, GpuEvalServer, WaveEvaluator};
use crate::model::{PolicyValueNet, cpu_net_from_model, select_greedy_action};
use crate::train::{McReverseAcc, McStepEvent};

/// Catastrophic step safety cap preventing infinite loops; never truncates normal rounds and
/// keeps any incomplete episode inside evaluation denominators.
pub(crate) const MAX_EPISODE_STEPS_SAFETY: usize = 500_000;

/// Returns `Some(action)` iff exactly one surviving equivalence class exists after applying
/// `effective_action_mask` and slot-symmetry deduplication (matching `TreeSearch::new` 100%).
pub fn sole_equiv_class_action(
    data: &GameData,
    state: &ChallengeState,
    legal_mask: &[bool; NUM_ACTIONS],
) -> Option<usize> {
    let eff = effective_action_mask(data, state, legal_mask);
    sole_action_class_rep(state, &eff)
}

pub(crate) fn select_policy_action(
    data: &GameData,
    state: &ChallengeState,
    lp: &[f32],
    mask: &[bool; NUM_ACTIONS],
) -> usize {
    let eff = effective_action_mask(data, state, mask);
    sole_action_class_rep(state, &eff).unwrap_or_else(|| select_greedy_action(state, lp, &eff))
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalSummary {
    pub agent: String,
    pub episodes: usize,
    pub incomplete: usize,
    pub turn80_entries: usize,
    pub episodes_with_turn80: usize,
    pub mean_round: f64,
    pub median_round: f64,
    pub max_round: usize,
    pub clear_rate: f64,
    pub zero_death_rate: f64,
    pub mean_final_level: f64,
    pub mean_final_coins: f64,
    pub mean_lp_remaining: f64,
    pub mean_turns_per_round: f64,
    pub total_steps: usize,
    pub wall_secs: f64,
}

pub(crate) fn is_valid_eval(summary: &EvalSummary) -> bool {
    summary.episodes > 0
        && summary.incomplete == 0
        && summary.clear_rate.is_finite()
        && summary.zero_death_rate.is_finite()
        && summary.mean_round.is_finite()
        && summary.mean_turns_per_round.is_finite()
}

/// Strict lexicographic checkpoint ranking: `(clear_rate, zero_death_rate, mean_round, -mean_turns_per_round)`.
pub fn is_better_eval(cand: &EvalSummary, best: &EvalSummary) -> bool {
    if !is_valid_eval(cand) {
        return false;
    }
    if !is_valid_eval(best) {
        return true;
    }
    if cand.clear_rate != best.clear_rate {
        return cand.clear_rate > best.clear_rate;
    }
    if cand.zero_death_rate != best.zero_death_rate {
        return cand.zero_death_rate > best.zero_death_rate;
    }
    if cand.mean_round != best.mean_round {
        return cand.mean_round > best.mean_round;
    }
    cand.mean_turns_per_round < best.mean_turns_per_round
}

#[derive(Debug, Clone, Copy)]
pub enum AgentMode {
    Random,
    Policy,
    Search(usize),
}

fn agent_label(mode: AgentMode) -> String {
    match mode {
        AgentMode::Random => "random".to_string(),
        AgentMode::Policy => "policy".to_string(),
        AgentMode::Search(sims) => format!("search-{sims}"),
    }
}

#[derive(Debug, Clone)]
pub struct FailureRecord {
    pub seed: u64,
    pub round: usize,
    pub player_level: usize,
    pub is_milestone: bool,
    pub active_fam_rules: Vec<usize>,
    pub player_alc: i32,
    pub player_max: i32,
    pub fam_alc: i32,
    pub fam_max: i32,
    pub coins: i32,
    pub hand_len: usize,
    pub unlocked_sp: i32,
    pub rank_sum: usize,
    pub turn_in_round: u16,
    pub end06_self_destruct: bool,
}

#[derive(Debug, Clone, Default)]
pub struct TacticalDiag {
    pub late_rounds: usize,
    pub r99_turns: usize,
    pub late_turns: usize,
    pub late_lethal_turns: usize,
    pub late_lethal_fam_dmg_sum: i64,
    pub late_nonlethal_turns: usize,
    pub late_nonlethal_fam_dmg_sum: i64,
    pub late_max_turn_fam_dmg: i32,
    pub late_max_glass_mult: i32,
    pub late_overkills: usize,
    pub late_lethal_hand_sum: usize,
    pub late_nonlethal_hand_sum: usize,
    pub late_lethal_tricks_sum: usize,
    pub late_nonlethal_tricks_sum: usize,
    pub late_turn_trick_hist: [usize; 4],

    pub kill_hoh_bless_bell: usize,
    pub kill_bless_bell: usize,
    pub kill_hoh_bless: usize,
    pub kill_bless_only: usize,
    pub kill_bell_only: usize,
    pub kill_hoh_only: usize,
    pub kill_other_or_natural: usize,

    pub kill_multi_bless: usize,
    pub kill_same_slot_multi_bless: usize,
    pub kill_with_fam_mult_rule: usize,
    pub kill_with_breakthrough: usize,
    pub kill_with_double_fist: usize,

    pub late_round_peak_bless_hist: [usize; 4],
    pub late_round_peak_combo_sum: usize,
    pub late_lethal_card_sum: [usize; NUM_ACTIVE_TRICKS],
    pub late_nonlethal_card_sum: [usize; NUM_ACTIVE_TRICKS],
    pub late_player_all_drank: [usize; NUM_DRINKS],
    pub late_player_known_drank: [usize; NUM_DRINKS],

    pub late_trick_uses: [usize; NUM_ACTIVE_TRICKS],
    pub late_trick_eff_lvl_sum: [usize; NUM_ACTIVE_TRICKS],
    pub late_trick_lv4_uses: [usize; NUM_ACTIVE_TRICKS],
    pub late_trick_pl_alc_sum: [i64; NUM_ACTIVE_TRICKS],
    pub late_hoh_hell: usize,
    pub late_hoh_water: usize,

    pub discard_counts: [usize; NUM_CARD_TYPES],
    pub late_board_accepts: usize,
    pub late_board_free_rerolls: usize,
    pub late_board_paid_rerolls: usize,
    pub fam_rule_accepted: [usize; NUM_FAM_SKILLS],
    pub fam_rule_rerolled: [usize; NUM_FAM_SKILLS],
}

#[derive(Debug, Clone)]
pub struct EpisodeDiag {
    #[cfg_attr(not(test), allow(dead_code))]
    pub seed: u64,
    pub cleared: bool,
    pub incomplete: bool,
    pub coins: i32,
    pub lp: i32,
    pub final_level: usize,
    pub total_battle_xp: i32,
    pub total_busts: u16,
    pub level_snapshots: [Option<usize>; 3],
    pub base_alcohol_max: i32,
    pub unlocked_sp: i32,
    pub unlocked_drinks: [bool; NUM_DRINKS],
    pub unlock_round: [Option<usize>; NUM_DRINKS],
    pub sp_snapshots: [Option<i32>; 3],
    pub skill_ranks: [u8; NUM_ACTIVE_TRICKS],
    pub rank_sum: usize,
    pub souls_owned: usize,
    pub shop_unique_buys: usize,
    pub shop_common_buys: usize,
    pub shop_skips: usize,
    pub tac: TacticalDiag,
    pub failure: Option<FailureRecord>,
}

#[derive(Debug, Clone, Default)]
struct EpTracker {
    unlock_round: [Option<usize>; NUM_DRINKS],
    sp_snapshots: [Option<i32>; 3],
    level_snapshots: [Option<usize>; 3],
    shop_unique_buys: usize,
    shop_common_buys: usize,
    shop_skips: usize,
    tac: TacticalDiag,

    cur_round_id: Option<usize>,
    cur_round_peak_bless: usize,
    cur_round_peak_combo: usize,

    turn_hand_snapshotted: bool,
    turn_start_hand_len: usize,
    turn_start_cards: [usize; NUM_ACTIVE_TRICKS],
    turn_tricks_played: usize,
    turn_used_hoh_hell: bool,
    turn_bless_count: usize,
    turn_bless_slots: [u8; 3],
    turn_used_bell: bool,
    turn_used_breakthrough: bool,
    turn_used_double_fist: bool,

    pending_cheer_round: Option<usize>,
    pending_cheer_prev_fam: i32,
    pending_cheer_fam_max: i32,
    pending_cheer_mult_rule: bool,
    pending_cheer_max_glass_mult: i32,
}

impl EpTracker {
    fn reset_turn_local(&mut self) {
        self.turn_hand_snapshotted = false;
        self.turn_start_hand_len = 0;
        self.turn_start_cards = [0; NUM_ACTIVE_TRICKS];
        self.turn_tricks_played = 0;
        self.turn_used_hoh_hell = false;
        self.turn_bless_count = 0;
        self.turn_bless_slots = [0; 3];
        self.turn_used_bell = false;
        self.turn_used_breakthrough = false;
        self.turn_used_double_fist = false;
    }

    fn flush_round_peaks(&mut self) {
        if self.cur_round_id.take().is_some() {
            let b = self.cur_round_peak_bless.min(3);
            self.tac.late_round_peak_bless_hist[b] += 1;
            self.tac.late_round_peak_combo_sum += self.cur_round_peak_combo;
        }
        self.cur_round_peak_bless = 0;
        self.cur_round_peak_combo = 0;
    }

    fn record_trick_use(&mut self, data: &GameData, st: &ChallengeState, trick_idx: usize) {
        if !(81..=99).contains(&st.round) {
            return;
        }
        let eff = st.effective_rank(data, trick_idx) as usize;
        self.tac.late_trick_uses[trick_idx] += 1;
        self.tac.late_trick_eff_lvl_sum[trick_idx] += eff + 1;
        if eff == 3 {
            self.tac.late_trick_lv4_uses[trick_idx] += 1;
        }
        self.tac.late_trick_pl_alc_sum[trick_idx] += st.player_alcohol as i64;
        self.turn_tricks_played += 1;
    }

    fn observe_action(&mut self, data: &GameData, st: &ChallengeState, act: usize) {
        let is_late = (81..=99).contains(&st.round);
        let action = Action::from_index(act);

        match st.phase {
            Phase::BoardReroll if is_late => match action {
                Some(Action::AcceptBoard) => self.tac.late_board_accepts += 1,
                Some(Action::RerollBoard) => {
                    if st.free_changes_left > 0 {
                        self.tac.late_board_free_rerolls += 1;
                    } else {
                        self.tac.late_board_paid_rerolls += 1;
                    }
                }
                _ => {}
            },
            Phase::TrickPhase => {
                if !self.turn_hand_snapshotted {
                    self.turn_hand_snapshotted = true;
                    self.turn_start_hand_len = st.hand.len();
                    for card in &st.hand {
                        if let CardKind::Active(sk) = card.kind
                            && (sk as usize) < NUM_ACTIVE_TRICKS
                        {
                            self.turn_start_cards[sk as usize] += 1;
                        }
                    }
                    if is_late {
                        let bless_cnt = self.turn_start_cards[TRICK_DEMONS_BLESSING];
                        let combo_cnt = bless_cnt
                            + self.turn_start_cards[TRICK_HEAVEN_OR_HELL]
                            + self.turn_start_cards[TRICK_BELL_OF_CONFUSION];
                        self.cur_round_id = Some(st.round);
                        self.cur_round_peak_bless = self.cur_round_peak_bless.max(bless_cnt);
                        self.cur_round_peak_combo = self.cur_round_peak_combo.max(combo_cnt);
                    }
                }

                match action {
                    Some(Action::UseCheck(_)) => self.record_trick_use(data, st, TRICK_CHECK),
                    Some(Action::UseDoubleFist) => {
                        self.record_trick_use(data, st, TRICK_DOUBLE_FIST);
                        if is_late {
                            self.turn_used_double_fist = true;
                        }
                    }
                    Some(Action::UseCoolOff) => {
                        self.record_trick_use(data, st, TRICK_COOL_OFF);
                    }
                    Some(Action::UseDemonsBlessing(slot)) => {
                        self.record_trick_use(data, st, TRICK_DEMONS_BLESSING);
                        if is_late {
                            self.turn_bless_count += 1;
                            if slot < 3 {
                                self.turn_bless_slots[slot] += 1;
                            }
                        }
                    }
                    Some(Action::UseBellOfConfusion) => {
                        self.record_trick_use(data, st, TRICK_BELL_OF_CONFUSION);
                        if is_late {
                            self.turn_used_bell = true;
                        }
                    }
                    Some(Action::UseBreakthrough(_)) => {
                        self.record_trick_use(data, st, TRICK_BREAKTHROUGH);
                        if is_late {
                            self.turn_used_breakthrough = true;
                        }
                    }
                    Some(Action::UseDoping) => self.record_trick_use(data, st, TRICK_DOPING),
                    Some(Action::UseHeavenOrHell { want_hell, .. }) => {
                        self.record_trick_use(data, st, TRICK_HEAVEN_OR_HELL);
                        if is_late {
                            if want_hell {
                                self.turn_used_hoh_hell = true;
                                self.tac.late_hoh_hell += 1;
                            } else {
                                self.tac.late_hoh_water += 1;
                            }
                        }
                    }
                    Some(Action::UsePukeyKiss) => {
                        self.record_trick_use(data, st, TRICK_PUKEY_KISS);
                    }
                    Some(Action::UseResettingShot) => {
                        self.record_trick_use(data, st, TRICK_RESETTING_SHOT);
                    }
                    _ => {}
                }
            }
            Phase::SelectGlass if is_late => {
                if let Some(Action::SelectGlass(slot)) = action
                    && slot < 3
                {
                    let d_idx = st.glass_drinks[slot] as usize;
                    if d_idx < NUM_DRINKS {
                        self.tac.late_player_all_drank[d_idx] += 1;
                        if st.glass_opened[slot] {
                            self.tac.late_player_known_drank[d_idx] += 1;
                        }
                    }
                }
            }
            Phase::DiscardExcess => {
                if let Some(Action::DiscardCardType(kind)) = action {
                    let ti = kind.type_index();
                    if ti < NUM_CARD_TYPES {
                        self.tac.discard_counts[ti] += 1;
                    }
                }
            }
            Phase::FamRuleSuggest => {
                let can_reroll = st.coins >= st.current_fam_change_cost();
                match action {
                    Some(Action::AcceptFamRule) if can_reroll => {
                        for &r in st.pending_fam_rules_slice() {
                            let ru = r as usize;
                            if ru < NUM_FAM_SKILLS {
                                self.tac.fam_rule_accepted[ru] += 1;
                            }
                        }
                    }
                    Some(Action::ChangeFamRule) => {
                        for &r in st.pending_fam_rules_slice() {
                            let ru = r as usize;
                            if ru < NUM_FAM_SKILLS {
                                self.tac.fam_rule_rerolled[ru] += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Phase::SoulShop => match action {
                Some(Action::LeaveSoulShop) => self.shop_skips += 1,
                Some(Action::BuySoulOffer(slot)) => {
                    if let Some(s_idx) = st.shop_offers[slot] {
                        if data.souls[s_idx].category == SoulCategory::Common {
                            self.shop_common_buys += 1;
                        } else {
                            self.shop_unique_buys += 1;
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }

        if is_toast_action(st, act) {
            self.pending_cheer_round = Some(st.round);
            self.pending_cheer_prev_fam = st.fam_alcohol;
            self.pending_cheer_fam_max = st.fam_alcohol_max;
            self.pending_cheer_mult_rule = [
                FAM_DOUBLE,
                FAM_TRIPLE,
                FAM_HELLSPIRYTUS,
                FAM_ASTAQUILA,
                FAM_ARMAGEDDON,
            ]
            .iter()
            .any(|&r| st.has_active_fam_rule(r));
            self.pending_cheer_max_glass_mult = st.glass_mult.iter().copied().max().unwrap_or(1);
        }
    }

    fn observe_step(&mut self, data: &GameData, st: &ChallengeState, res: &StepResult) {
        if let Some(cheer_round) = self.pending_cheer_round.take() {
            let fam_busted = (st.phase == Phase::SoulShop && !st.shop_is_lose)
                || res.cleared
                || (cheer_round < 99 && st.round > cheer_round);
            if (81..=99).contains(&cheer_round) {
                let player_busted = !fam_busted && res.player_busted;
                let dmg = if cheer_round < 99 && st.round > cheer_round {
                    (self.pending_cheer_fam_max - self.pending_cheer_prev_fam).max(0)
                } else if player_busted {
                    0
                } else {
                    (st.fam_alcohol - self.pending_cheer_prev_fam).max(0)
                };
                self.tac.late_turns += 1;
                if cheer_round == 99 {
                    self.tac.r99_turns += 1;
                }
                self.tac.late_max_turn_fam_dmg = self.tac.late_max_turn_fam_dmg.max(dmg);
                self.tac.late_max_glass_mult = self
                    .tac
                    .late_max_glass_mult
                    .max(self.pending_cheer_max_glass_mult);
                self.tac.late_turn_trick_hist[self.turn_tricks_played.min(3)] += 1;

                if fam_busted {
                    self.tac.late_rounds += 1;
                    self.tac.late_lethal_turns += 1;
                    self.tac.late_lethal_fam_dmg_sum += dmg as i64;
                    if !(cheer_round < 99 && st.round > cheer_round)
                        && st.fam_alcohol
                            >= self.pending_cheer_fam_max + data.overkill_alcohol_margin.max(1)
                    {
                        self.tac.late_overkills += 1;
                    }
                    self.tac.late_lethal_hand_sum += self.turn_start_hand_len;
                    self.tac.late_lethal_tricks_sum += self.turn_tricks_played;
                    for (k, &cnt) in self.turn_start_cards.iter().enumerate() {
                        self.tac.late_lethal_card_sum[k] += cnt;
                    }
                    match (
                        self.turn_used_hoh_hell,
                        self.turn_bless_count > 0,
                        self.turn_used_bell,
                    ) {
                        (true, true, true) => self.tac.kill_hoh_bless_bell += 1,
                        (false, true, true) => self.tac.kill_bless_bell += 1,
                        (true, true, false) => self.tac.kill_hoh_bless += 1,
                        (false, true, false) => self.tac.kill_bless_only += 1,
                        (false, false, true) | (true, false, true) => self.tac.kill_bell_only += 1,
                        (true, false, false) => self.tac.kill_hoh_only += 1,
                        (false, false, false) => self.tac.kill_other_or_natural += 1,
                    }
                    if self.turn_bless_count >= 2 {
                        self.tac.kill_multi_bless += 1;
                    }
                    if self.turn_bless_slots.iter().any(|&c| c >= 2) {
                        self.tac.kill_same_slot_multi_bless += 1;
                    }
                    if self.pending_cheer_mult_rule {
                        self.tac.kill_with_fam_mult_rule += 1;
                    }
                    if self.turn_used_breakthrough {
                        self.tac.kill_with_breakthrough += 1;
                    }
                    if self.turn_used_double_fist {
                        self.tac.kill_with_double_fist += 1;
                    }
                    self.flush_round_peaks();
                } else {
                    self.tac.late_nonlethal_turns += 1;
                    self.tac.late_nonlethal_fam_dmg_sum += dmg as i64;
                    self.tac.late_nonlethal_hand_sum += self.turn_start_hand_len;
                    self.tac.late_nonlethal_tricks_sum += self.turn_tricks_played;
                    for (k, &cnt) in self.turn_start_cards.iter().enumerate() {
                        self.tac.late_nonlethal_card_sum[k] += cnt;
                    }
                }
            }
            self.reset_turn_local();
        } else if res.player_busted {
            self.reset_turn_local();
        }

        if !(res.round_advanced || res.done) {
            return;
        }
        let r = if res.round_advanced {
            st.round.saturating_sub(1).max(1)
        } else {
            res.round_reached
        };
        for (d, slot) in self.unlock_round.iter_mut().enumerate() {
            if st.is_drink_unlocked(d) && slot.is_none() {
                *slot = Some(r);
            }
        }
        if res.round_advanced {
            let sp = st.unlocked_special_drink_count(data);
            match st.round {
                26 => {
                    self.sp_snapshots[0] = Some(sp);
                    self.level_snapshots[0] = Some(st.player_level);
                }
                51 => {
                    self.sp_snapshots[1] = Some(sp);
                    self.level_snapshots[1] = Some(st.player_level);
                }
                76 => {
                    self.sp_snapshots[2] = Some(sp);
                    self.level_snapshots[2] = Some(st.player_level);
                }
                _ => {}
            }
        }
    }

    fn into_diag(
        self,
        data: &GameData,
        st: &ChallengeState,
        seed: u64,
        cleared: bool,
        incomplete: bool,
        round_reached: usize,
    ) -> EpisodeDiag {
        let rank_sum: usize = st.skill_ranks.iter().map(|&r| r as usize).sum();
        let sp = st.unlocked_special_drink_count(data);
        EpisodeDiag {
            seed,
            cleared,
            incomplete,
            coins: st.coins,
            lp: st.lp,
            final_level: st.player_level,
            total_battle_xp: st.total_battle_xp,
            total_busts: st.total_busts,
            level_snapshots: self.level_snapshots,
            base_alcohol_max: st.base_player_alcohol_max,
            unlocked_sp: sp,
            unlocked_drinks: st.unlocked_drinks_array(),
            unlock_round: self.unlock_round,
            sp_snapshots: self.sp_snapshots,
            skill_ranks: st.skill_ranks,
            rank_sum,
            souls_owned: st.owned_unique_soul_count(),
            shop_unique_buys: self.shop_unique_buys,
            shop_common_buys: self.shop_common_buys,
            shop_skips: self.shop_skips,
            tac: self.tac,
            failure: (!cleared && !incomplete).then(|| FailureRecord {
                seed,
                round: round_reached,
                player_level: st.player_level,
                is_milestone: st.is_level4_milestone(data),
                active_fam_rules: st.active_fam_rules_vec(),
                player_alc: st.player_alcohol,
                player_max: st.player_alcohol_max,
                fam_alc: st.fam_alcohol,
                fam_max: st.fam_alcohol_max,
                coins: st.coins,
                hand_len: st.hand.len(),
                unlocked_sp: sp,
                rank_sum,
                turn_in_round: st.turn_in_round,
                end06_self_destruct: st.player_alcohol_max <= 0,
            }),
        }
    }
}

#[derive(Clone, Default)]
struct Turn80Tracker {
    in_turn80: bool,
    entries: usize,
    ever_hit: bool,
}

impl Turn80Tracker {
    #[inline]
    fn observe(&mut self, st: &ChallengeState) {
        if st.turn_in_round >= 80 {
            if !self.in_turn80 {
                self.entries += 1;
                self.in_turn80 = true;
                self.ever_hit = true;
            }
        } else {
            self.in_turn80 = false;
        }
    }
}

struct EvalEpOut {
    ep_idx: usize,
    round: usize,
    cleared: bool,
    incomplete: bool,
    turn80_entries: usize,
    hit_turn80: bool,
    coins: i32,
    lp: i32,
    level: usize,
    total_busts: u16,
    steps: usize,
    turns: usize,
    diag: EpisodeDiag,
}

struct EvalEp {
    ep_idx: usize,
    seed: u64,
    st: ChallengeState,
    tracker: EpTracker,
    turn80: Turn80Tracker,
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    turns: usize,
    steps: usize,
    search: Option<TreeSearch>,
    search_active: bool,
    needs_apply: bool,
    local_batch: WaveBatch,
    c_off: usize,
    c_len: usize,
    a_off: usize,
    a_len: usize,
    done: Option<EvalEpOut>,
}

impl EvalEp {
    fn new(data: &GameData, ep_idx: usize, seed: u64) -> Self {
        let st = ChallengeState::new(data, seed);
        let mut turn80 = Turn80Tracker::default();
        turn80.observe(&st);
        Self {
            ep_idx,
            seed,
            st,
            tracker: EpTracker::default(),
            turn80,
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            turns: 0,
            steps: 0,
            search: None,
            search_active: false,
            needs_apply: false,
            local_batch: WaveBatch::new(),
            c_off: 0,
            c_len: 0,
            a_off: 0,
            a_len: 0,
            done: None,
        }
    }

    fn apply_action(&mut self, data: &GameData, act: usize, trace: bool) -> StepResult {
        let (pre_round, pre_fam, pre_pl, pre_cheer) = if trace {
            print_trace_before(data, &self.st, act);
            (
                self.st.round,
                self.st.fam_alcohol,
                self.st.player_alcohol,
                is_toast_action(&self.st, act),
            )
        } else {
            (0, 0, 0, false)
        };
        if is_toast_action(&self.st, act) {
            self.turns += 1;
        }
        self.tracker.observe_action(data, &self.st, act);
        let res = self.st.step(data, act);
        self.tracker.observe_step(data, &self.st, &res);
        self.steps += 1;
        self.turn80.observe(&self.st);
        if trace {
            print_trace_after(&self.st, &res, pre_round, pre_fam, pre_pl, pre_cheer);
        }
        if res.done || self.steps >= MAX_EPISODE_STEPS_SAFETY {
            let cleared = res.done && res.cleared;
            let incomplete = !res.done;
            let round = if res.done {
                res.round_reached
            } else {
                self.st.round
            };
            let diag = self
                .tracker
                .clone()
                .into_diag(data, &self.st, self.seed, cleared, incomplete, round);
            self.done = Some(EvalEpOut {
                ep_idx: self.ep_idx,
                round,
                cleared,
                incomplete,
                turn80_entries: self.turn80.entries,
                hit_turn80: self.turn80.ever_hit,
                coins: self.st.coins,
                lp: self.st.lp,
                level: self.st.player_level,
                total_busts: self.st.total_busts,
                steps: self.steps,
                turns: self.turns,
                diag,
            });
        }
        res
    }

    fn fast_forward_forced(&mut self, data: &GameData, trace_from_round: Option<usize>) {
        while self.done.is_none() {
            if self.st.is_terminal() || self.steps >= MAX_EPISODE_STEPS_SAFETY {
                let cleared = matches!(self.st.phase, Phase::Terminal { cleared: true });
                let incomplete = !self.st.is_terminal();
                let round = self.st.round;
                let diag = self
                    .tracker
                    .clone()
                    .into_diag(data, &self.st, self.seed, cleared, incomplete, round);
                self.done = Some(EvalEpOut {
                    ep_idx: self.ep_idx,
                    round,
                    cleared,
                    incomplete,
                    turn80_entries: self.turn80.entries,
                    hit_turn80: self.turn80.ever_hit,
                    coins: self.st.coins,
                    lp: self.st.lp,
                    level: self.st.player_level,
                    total_busts: self.st.total_busts,
                    steps: self.steps,
                    turns: self.turns,
                    diag,
                });
                return;
            }
            self.st.legal_action_mask(data, &mut self.mask);
            if let Some(act) = sole_equiv_class_action(data, &self.st, &self.mask) {
                let trace =
                    self.ep_idx == 0 && trace_from_round.is_some_and(|r| self.st.round >= r);
                self.apply_action(data, act, trace);
            } else {
                self.st.write_obs(data, &mut self.obs);
                return;
            }
        }
    }
}

fn finalize_eval_outputs(
    agent: &str,
    mut outs: Vec<EvalEpOut>,
    wall_secs: f64,
) -> (EvalSummary, Vec<EpisodeDiag>) {
    outs.sort_unstable_by_key(|r| r.ep_idx);
    let n = outs.len();
    if n == 0 {
        return (
            EvalSummary {
                agent: agent.to_string(),
                episodes: 0,
                incomplete: 0,
                turn80_entries: 0,
                episodes_with_turn80: 0,
                mean_round: 0.0,
                median_round: 0.0,
                max_round: 0,
                clear_rate: 0.0,
                zero_death_rate: 0.0,
                mean_final_level: 0.0,
                mean_final_coins: 0.0,
                mean_lp_remaining: 0.0,
                mean_turns_per_round: 0.0,
                total_steps: 0,
                wall_secs,
            },
            Vec::new(),
        );
    }
    let mut rounds: Vec<usize> = outs.iter().map(|r| r.round).collect();
    rounds.sort_unstable();
    let median_round = if n.is_multiple_of(2) {
        (rounds[n / 2 - 1] + rounds[n / 2]) as f64 / 2.0
    } else {
        rounds[n / 2] as f64
    };
    let total_rounds: usize = outs.iter().map(|r| r.round).sum();
    let total_turns: usize = outs.iter().map(|r| r.turns).sum();
    let total_steps: usize = outs.iter().map(|r| r.steps).sum();
    let incomplete = outs.iter().filter(|r| r.incomplete).count();
    let turn80_entries = outs.iter().map(|r| r.turn80_entries).sum();
    let episodes_with_turn80 = outs.iter().filter(|r| r.hit_turn80).count();
    let clears = outs.iter().filter(|r| r.cleared).count();
    let zero_deaths = outs
        .iter()
        .filter(|r| r.cleared && r.total_busts == 0)
        .count();
    let nf = n as f64;
    let sum_coins: i64 = outs.iter().map(|r| r.coins as i64).sum();
    let sum_lp: i64 = outs.iter().map(|r| r.lp as i64).sum();
    let sum_lvl: usize = outs.iter().map(|r| r.level).sum();
    let diags = outs.into_iter().map(|r| r.diag).collect();
    (
        EvalSummary {
            agent: agent.to_string(),
            episodes: n,
            incomplete,
            turn80_entries,
            episodes_with_turn80,
            mean_round: total_rounds as f64 / nf,
            median_round,
            max_round: *rounds.last().unwrap_or(&0),
            clear_rate: clears as f64 / nf,
            zero_death_rate: zero_deaths as f64 / nf,
            mean_final_level: sum_lvl as f64 / nf,
            mean_final_coins: sum_coins as f64 / nf,
            mean_lp_remaining: sum_lp as f64 / nf,
            mean_turns_per_round: total_turns as f64 / (total_rounds.max(1) as f64),
            total_steps,
            wall_secs,
        },
        diags,
    )
}

/// Evaluates greedy policy across `episodes` using a shared [`WaveEvaluator`].
pub fn eval_greedy_policy_with_evaluator(
    data: &GameData,
    evaluator: &mut WaveEvaluator<'_>,
    episodes: usize,
    base_seed: u64,
    trace_from_round: Option<usize>,
) -> Result<(EvalSummary, Vec<EpisodeDiag>)> {
    let start = Instant::now();
    if episodes == 0 {
        return Ok(finalize_eval_outputs(
            "policy",
            Vec::new(),
            start.elapsed().as_secs_f64(),
        ));
    }

    let slot_cap = if trace_from_round.is_some() {
        1
    } else if evaluator.is_gpu() {
        episodes.min(2048)
    } else {
        episodes.min(256)
    };
    let mut active: Vec<EvalEp> = Vec::with_capacity(slot_cap);
    let mut done_out: Vec<EvalEpOut> = Vec::with_capacity(episodes);
    let mut next_ep = 0usize;
    let mut obs_buf = Vec::new();
    let mut mask_buf = Vec::new();
    let mut lp_buf = Vec::new();

    while !active.is_empty() || next_ep < episodes {
        while active.len() < slot_cap && next_ep < episodes {
            let idx = next_ep;
            next_ep += 1;
            active.push(EvalEp::new(data, idx, base_seed.wrapping_add(idx as u64)));
        }
        if trace_from_round.is_some() || active.len() < 32 {
            for ep in &mut active {
                ep.fast_forward_forced(data, trace_from_round);
            }
        } else {
            active
                .par_iter_mut()
                .for_each(|ep| ep.fast_forward_forced(data, None));
        }
        let mut i = 0usize;
        while i < active.len() {
            if active[i].done.is_some() {
                done_out.push(active.swap_remove(i).done.unwrap());
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            continue;
        }
        let n = active.len();
        obs_buf.resize(n * OBS_DIM, 0.0);
        mask_buf.resize(n * NUM_ACTIONS, false);
        lp_buf.resize(n * NUM_ACTIONS, 0.0);
        for (row, ep) in active.iter().enumerate() {
            obs_buf[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
            mask_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
        }
        evaluator.eval_actor_batch(&obs_buf, &mask_buf, n, &mut lp_buf);
        if lp_buf[..n * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
            anyhow::bail!("non-finite actor output in greedy policy evaluation");
        }
        for (row, ep) in active.iter_mut().enumerate() {
            let lp = &lp_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
            let act = select_policy_action(data, &ep.st, lp, &ep.mask);
            let trace = ep.ep_idx == 0 && trace_from_round.is_some_and(|r| ep.st.round >= r);
            ep.apply_action(data, act, trace);
        }
        let mut j = 0usize;
        while j < active.len() {
            if active[j].done.is_some() {
                done_out.push(active.swap_remove(j).done.unwrap());
            } else {
                j += 1;
            }
        }
    }

    Ok(finalize_eval_outputs(
        "policy",
        done_out,
        start.elapsed().as_secs_f64(),
    ))
}

/// Evaluates deterministic `g = 0` `Gumbel-CBMCTS` across `episodes` using a shared [`WaveEvaluator`].
pub fn eval_search_with_evaluator(
    data: &GameData,
    evaluator: &mut WaveEvaluator<'_>,
    episodes: usize,
    sims: usize,
    base_seed: u64,
    trace_from_round: Option<usize>,
) -> Result<(EvalSummary, Vec<EpisodeDiag>)> {
    let start = Instant::now();
    let label = format!("search-{sims}");
    if episodes == 0 {
        return Ok(finalize_eval_outputs(
            &label,
            Vec::new(),
            start.elapsed().as_secs_f64(),
        ));
    }

    if let WaveEvaluator::Cpu(cpu_net) = evaluator {
        let run_one = |idx: usize, trace_from: Option<usize>| -> Result<EvalEpOut> {
            let mut ep = EvalEp::new(data, idx, base_seed.wrapping_add(idx as u64));
            let mut batch = WaveBatch::new();
            let mut critic_out = Vec::new();
            let mut actor_out = Vec::new();
            while ep.done.is_none() {
                ep.fast_forward_forced(data, trace_from);
                if ep.done.is_some() {
                    break;
                }
                let res = run_search_cpu_checked(
                    data,
                    cpu_net,
                    &ep.st,
                    sims,
                    None,
                    &mut batch,
                    &mut critic_out,
                    &mut actor_out,
                )?;
                let trace = ep.ep_idx == 0 && trace_from.is_some_and(|r| ep.st.round >= r);
                ep.apply_action(data, res.action, trace);
            }
            Ok(ep.done.unwrap())
        };
        let outs: Vec<EvalEpOut> = if trace_from_round.is_some() {
            (0..episodes)
                .map(|idx| run_one(idx, trace_from_round))
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..episodes)
                .into_par_iter()
                .map(|idx| run_one(idx, None))
                .collect::<Result<Vec<_>>>()?
        };
        return Ok(finalize_eval_outputs(
            &label,
            outs,
            start.elapsed().as_secs_f64(),
        ));
    }

    if let WaveEvaluator::Gpu(srv) = evaluator
        && trace_from_round.is_none()
    {
        const PAR_GROUP_THRESHOLD: usize = 24;
        enum PendingEvalGroup {
            Async,
            SyncOverflow,
        }
        fn drain_done(group: &mut Vec<EvalEp>, done_out: &mut Vec<EvalEpOut>) {
            let mut i = 0usize;
            while i < group.len() {
                if group[i].done.is_some() {
                    done_out.push(group.swap_remove(i).done.unwrap());
                } else {
                    i += 1;
                }
            }
        }
        #[allow(clippy::too_many_arguments)]
        fn apply_and_prepare_eval_group(
            data: &GameData,
            group: &mut Vec<EvalEp>,
            critic_out: &[Val5],
            actor_out: &[f32],
            next_ep: &mut usize,
            episodes: usize,
            base_seed: u64,
            sims: usize,
            target_cap: usize,
            done_out: &mut Vec<EvalEpOut>,
        ) -> Result<(usize, usize)> {
            if critic_out.iter().any(|v| !v.is_finite()) {
                anyhow::bail!("non-finite critic output in GPU search evaluation");
            }
            if actor_out.iter().any(|x| !x.is_finite()) {
                anyhow::bail!("non-finite actor output in GPU search evaluation");
            }
            while group.len() < target_cap && *next_ep < episodes {
                let idx = *next_ep;
                *next_ep += 1;
                group.push(EvalEp::new(data, idx, base_seed.wrapping_add(idx as u64)));
            }
            if group.is_empty() {
                return Ok((0, 0));
            }
            let step_ep = |ep: &mut EvalEp| -> Result<()> {
                if ep.needs_apply {
                    ep.needs_apply = false;
                    if ep.search_active {
                        let c_slice = &critic_out[ep.c_off..ep.c_off + ep.c_len];
                        let a_slice =
                            &actor_out[ep.a_off * NUM_ACTIONS..(ep.a_off + ep.a_len) * NUM_ACTIONS];
                        let tree = ep.search.as_mut().unwrap();
                        tree.apply_wave(data, c_slice, a_slice);
                        if tree.is_done() {
                            let res = tree.finish_ref();
                            validate_search_decision(&res)?;
                            ep.search_active = false;
                            ep.apply_action(data, res.action, false);
                        }
                    }
                }
                ep.local_batch.clear();
                ep.c_len = 0;
                ep.a_len = 0;
                loop {
                    if ep.done.is_some() {
                        return Ok(());
                    }
                    if !ep.search_active {
                        ep.fast_forward_forced(data, None);
                        if ep.done.is_some() {
                            return Ok(());
                        }
                        if let Some(tree) = ep.search.as_mut() {
                            tree.reset(data, &ep.st, sims, None);
                        } else {
                            ep.search = Some(TreeSearch::new(data, &ep.st, sims, None));
                        }
                        ep.search_active = true;
                    }
                    let done_now = {
                        let tree = ep.search.as_mut().unwrap();
                        if !tree.is_done() {
                            tree.prepare_wave(data, &mut ep.local_batch);
                        }
                        tree.is_done()
                    };
                    if done_now {
                        let res = ep.search.as_ref().unwrap().finish_ref();
                        validate_search_decision(&res)?;
                        ep.search_active = false;
                        ep.apply_action(data, res.action, false);
                        ep.local_batch.clear();
                        continue;
                    }
                    if ep.local_batch.critic_rows() == 0 && ep.local_batch.actor_rows() == 0 {
                        let finished_now = {
                            let tree = ep.search.as_mut().unwrap();
                            tree.apply_wave(data, &[], &[]);
                            tree.is_done()
                        };
                        if finished_now {
                            let res = ep.search.as_ref().unwrap().finish_ref();
                            validate_search_decision(&res)?;
                            ep.search_active = false;
                            ep.apply_action(data, res.action, false);
                        }
                        ep.local_batch.clear();
                        continue;
                    }
                    ep.c_len = ep.local_batch.critic_rows();
                    ep.a_len = ep.local_batch.actor_rows();
                    ep.needs_apply = true;
                    return Ok(());
                }
            };
            if group.len() >= PAR_GROUP_THRESHOLD {
                group.par_iter_mut().try_for_each(step_ep)?;
            } else {
                for ep in group.iter_mut() {
                    step_ep(ep)?;
                }
            }
            drain_done(group, done_out);
            let mut total_nc = 0usize;
            let mut total_na = 0usize;
            for ep in group.iter_mut() {
                ep.c_off = total_nc;
                total_nc += ep.c_len;
                ep.a_off = total_na;
                total_na += ep.a_len;
            }
            Ok((total_nc, total_na))
        }
        fn submit_eval_group(
            srv: &mut crate::gpu_eval::GpuEvalServer,
            slot: usize,
            group: &[EvalEp],
            total_nc: usize,
            total_na: usize,
            crit_buf: &mut Vec<Val5>,
            act_buf: &mut Vec<f32>,
        ) -> PendingEvalGroup {
            if total_nc <= crate::gpu_eval::MAX_GPU_BATCH
                && total_na <= crate::gpu_eval::MAX_GPU_BATCH
            {
                let (c_dst, a_dst, m_dst) = srv.stage_wave_slot_mut(slot, total_nc, total_na);
                if group.len() >= PAR_GROUP_THRESHOLD && total_nc + total_na >= 256 {
                    let mut c_rem = c_dst;
                    let mut a_rem = a_dst;
                    let mut m_rem = m_dst;
                    let mut jobs = Vec::with_capacity(group.len());
                    for ep in group {
                        let (cs, c_next) = c_rem.split_at_mut(ep.c_len * OBS_DIM);
                        c_rem = c_next;
                        let (as_, a_next) = a_rem.split_at_mut(ep.a_len * OBS_DIM);
                        a_rem = a_next;
                        let (ms, m_next) = m_rem.split_at_mut(ep.a_len * NUM_ACTIONS);
                        m_rem = m_next;
                        jobs.push((ep, cs, as_, ms));
                    }
                    jobs.into_par_iter().for_each(|(ep, cs, as_, ms)| {
                        if ep.c_len > 0 {
                            cs.copy_from_slice(ep.local_batch.critic_obs());
                        }
                        if ep.a_len > 0 {
                            as_.copy_from_slice(ep.local_batch.actor_obs());
                            ms.copy_from_slice(ep.local_batch.actor_masks());
                        }
                    });
                } else {
                    for ep in group {
                        if ep.c_len > 0 {
                            c_dst[ep.c_off * OBS_DIM..(ep.c_off + ep.c_len) * OBS_DIM]
                                .copy_from_slice(ep.local_batch.critic_obs());
                        }
                        if ep.a_len > 0 {
                            a_dst[ep.a_off * OBS_DIM..(ep.a_off + ep.a_len) * OBS_DIM]
                                .copy_from_slice(ep.local_batch.actor_obs());
                            m_dst[ep.a_off * NUM_ACTIONS..(ep.a_off + ep.a_len) * NUM_ACTIONS]
                                .copy_from_slice(ep.local_batch.actor_masks());
                        }
                    }
                }
                srv.submit_wave_slot(slot, total_nc, total_na);
                PendingEvalGroup::Async
            } else {
                srv.sync_wave_slots();
                let mut c_flat = vec![0.0f32; total_nc * OBS_DIM];
                let mut a_flat = vec![0.0f32; total_na * OBS_DIM];
                let mut m_flat = vec![false; total_na * NUM_ACTIONS];
                for ep in group {
                    if ep.c_len > 0 {
                        c_flat[ep.c_off * OBS_DIM..(ep.c_off + ep.c_len) * OBS_DIM]
                            .copy_from_slice(ep.local_batch.critic_obs());
                    }
                    if ep.a_len > 0 {
                        a_flat[ep.a_off * OBS_DIM..(ep.a_off + ep.a_len) * OBS_DIM]
                            .copy_from_slice(ep.local_batch.actor_obs());
                        m_flat[ep.a_off * NUM_ACTIONS..(ep.a_off + ep.a_len) * NUM_ACTIONS]
                            .copy_from_slice(ep.local_batch.actor_masks());
                    }
                }
                crit_buf.resize(total_nc, Val5::ZERO);
                act_buf.resize(total_na * NUM_ACTIONS, 0.0);
                if total_nc > 0 {
                    srv.eval_critic_chunked(&c_flat, total_nc, &mut crit_buf[..total_nc]);
                }
                if total_na > 0 {
                    srv.eval_actor_chunked(
                        &a_flat,
                        &m_flat,
                        total_na,
                        &mut act_buf[..total_na * NUM_ACTIONS],
                    );
                }
                PendingEvalGroup::SyncOverflow
            }
        }
        let slot_cap = episodes.min(1024);
        let target_cap = slot_cap.div_ceil(2).max(1);
        let mut groups: [Vec<EvalEp>; 2] = [
            Vec::with_capacity(target_cap),
            Vec::with_capacity(target_cap),
        ];
        let mut crit_bufs: [Vec<Val5>; 2] = [Vec::new(), Vec::new()];
        let mut act_bufs: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        let mut pending: [Option<PendingEvalGroup>; 2] = [None, None];
        let mut done_out: Vec<EvalEpOut> = Vec::with_capacity(episodes);
        let mut next_ep = 0usize;

        for slot in 0..2 {
            let (nc, na) = match apply_and_prepare_eval_group(
                data,
                &mut groups[slot],
                &[],
                &[],
                &mut next_ep,
                episodes,
                base_seed,
                sims,
                target_cap,
                &mut done_out,
            ) {
                Ok(dims) => dims,
                Err(err) => {
                    srv.discard_wave_slots();
                    return Err(err);
                }
            };
            if !groups[slot].is_empty() {
                debug_assert!(nc > 0 || na > 0);
                pending[slot] = Some(submit_eval_group(
                    srv,
                    slot,
                    &groups[slot],
                    nc,
                    na,
                    &mut crit_bufs[slot],
                    &mut act_bufs[slot],
                ));
            }
        }

        let mut cur = 0usize;
        while pending[0].is_some() || pending[1].is_some() {
            if pending[cur].is_none() {
                cur = 1 - cur;
            }
            let mode = pending[cur].take().unwrap();
            let other = 1 - cur;
            if matches!(mode, PendingEvalGroup::Async) {
                srv.wait_wave_slot(cur, &mut crit_bufs[cur], &mut act_bufs[cur]);
            }
            if next_ep >= episodes
                && groups[0].len() + groups[1].len() <= 32
                && pending[other].is_none()
                && !groups[other].is_empty()
            {
                debug_assert!(groups[other].iter().all(|ep| !ep.needs_apply));
                let tail = std::mem::take(&mut groups[other]);
                groups[cur].extend(tail);
            }
            let (nc, na) = match apply_and_prepare_eval_group(
                data,
                &mut groups[cur],
                &crit_bufs[cur],
                &act_bufs[cur],
                &mut next_ep,
                episodes,
                base_seed,
                sims,
                target_cap,
                &mut done_out,
            ) {
                Ok(dims) => dims,
                Err(err) => {
                    srv.discard_wave_slots();
                    return Err(err);
                }
            };
            if !groups[cur].is_empty() {
                debug_assert!(nc > 0 || na > 0);
                pending[cur] = Some(submit_eval_group(
                    srv,
                    cur,
                    &groups[cur],
                    nc,
                    na,
                    &mut crit_bufs[cur],
                    &mut act_bufs[cur],
                ));
            }
            cur = other;
        }
        assert_eq!(done_out.len(), episodes, "GPU eval dropped episodes");
        return Ok(finalize_eval_outputs(
            &label,
            done_out,
            start.elapsed().as_secs_f64(),
        ));
    }

    let slot_cap = if trace_from_round.is_some() {
        1
    } else {
        episodes.min(256)
    };
    let mut active: Vec<EvalEp> = Vec::with_capacity(slot_cap);
    let mut done_out: Vec<EvalEpOut> = Vec::with_capacity(episodes);
    let mut next_ep = 0usize;
    let mut batch = WaveBatch::new();
    let mut critic_out: Vec<Val5> = Vec::new();
    let mut actor_out: Vec<f32> = Vec::new();
    let mut in_wave: Vec<usize> = Vec::with_capacity(slot_cap);

    while !active.is_empty() || next_ep < episodes {
        while active.len() < slot_cap && next_ep < episodes {
            let idx = next_ep;
            next_ep += 1;
            active.push(EvalEp::new(data, idx, base_seed.wrapping_add(idx as u64)));
        }

        // Fast-forward forced actions and start new trees for choice points.
        for ep in &mut active {
            if ep.search.is_none() && ep.done.is_none() {
                ep.fast_forward_forced(data, trace_from_round);
                if ep.done.is_none() {
                    ep.search = Some(TreeSearch::new(data, &ep.st, sims, None));
                }
            }
        }
        let mut i = 0usize;
        while i < active.len() {
            if active[i].done.is_some() {
                done_out.push(active.swap_remove(i).done.unwrap());
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            continue;
        }

        batch.clear();
        in_wave.clear();
        for (slot_idx, ep) in active.iter_mut().enumerate() {
            if let Some(tree) = ep.search.as_mut() {
                tree.prepare_wave(data, &mut batch);
                in_wave.push(slot_idx);
            }
        }
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        if nc > 0 || na > 0 {
            evaluator.eval_wave_batch(&batch, &mut critic_out, &mut actor_out);
            if critic_out[..nc].iter().any(|v| !v.is_finite()) {
                anyhow::bail!("non-finite critic output in shared search evaluation");
            }
            if actor_out[..na * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
                anyhow::bail!("non-finite actor output in shared search evaluation");
            }
        }
        for &slot_idx in &in_wave {
            let ep = &mut active[slot_idx];
            let finished_act = {
                let tree = ep.search.as_mut().unwrap();
                tree.apply_wave(data, &critic_out[..nc], &actor_out[..na * NUM_ACTIONS]);
                tree.is_done()
            };
            if finished_act {
                let res = ep.search.take().unwrap().finish();
                validate_search_decision(&res)?;
                let trace = ep.ep_idx == 0 && trace_from_round.is_some_and(|r| ep.st.round >= r);
                ep.apply_action(data, res.action, trace);
            }
        }
        let mut j = 0usize;
        while j < active.len() {
            if active[j].done.is_some() {
                done_out.push(active.swap_remove(j).done.unwrap());
            } else {
                j += 1;
            }
        }
    }

    Ok(finalize_eval_outputs(
        &label,
        done_out,
        start.elapsed().as_secs_f64(),
    ))
}

pub fn eval_agent(
    data: &GameData,
    mode: AgentMode,
    net: Option<&PolicyValueNet>,
    episodes: usize,
    base_seed: u64,
    autopsy: bool,
    trace_from_round: Option<usize>,
) -> Result<EvalSummary> {
    match mode {
        AgentMode::Random => {
            let start = Instant::now();
            let outs: Vec<EvalEpOut> = (0..episodes)
                .into_par_iter()
                .map(|idx| {
                    let seed = base_seed.wrapping_add(idx as u64);
                    let mut ep = EvalEp::new(data, idx, seed);
                    let mut rng = Rng::new(
                        base_seed.wrapping_add((idx as u64).wrapping_mul(7919).wrapping_add(17)),
                    );
                    let mut legal = [0usize; NUM_ACTIONS];
                    while ep.done.is_none() {
                        if ep.st.is_terminal() || ep.steps >= MAX_EPISODE_STEPS_SAFETY {
                            ep.fast_forward_forced(data, None);
                            break;
                        }
                        ep.st.legal_action_mask(data, &mut ep.mask);
                        let mut len = 0usize;
                        for (a, &ok) in ep.mask.iter().enumerate() {
                            if ok {
                                legal[len] = a;
                                len += 1;
                            }
                        }
                        let act = legal[rng.gen_range(len)];
                        ep.apply_action(data, act, false);
                    }
                    ep.done.unwrap()
                })
                .collect();
            let (summary, _) = finalize_eval_outputs("random", outs, start.elapsed().as_secs_f64());
            Ok(summary)
        }
        AgentMode::Policy => {
            let model = net.expect("policy mode requires model");
            let (summary, diags) = match model.device() {
                Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
                    let mut srv = GpuEvalServer::capture(dev_idx, model, CaptureMode::ActorOnly);
                    let mut ev = WaveEvaluator::Gpu(&mut srv);
                    eval_greedy_policy_with_evaluator(
                        data,
                        &mut ev,
                        episodes,
                        base_seed,
                        trace_from_round,
                    )?
                }
                _ => {
                    let cpu_net = cpu_net_from_model(model);
                    let mut ev = WaveEvaluator::Cpu(&cpu_net);
                    eval_greedy_policy_with_evaluator(
                        data,
                        &mut ev,
                        episodes,
                        base_seed,
                        trace_from_round,
                    )?
                }
            };
            if autopsy {
                print_autopsy(data, &summary, &diags);
            }
            Ok(summary)
        }
        AgentMode::Search(sims) => {
            let model = net.expect("search mode requires model");
            let (summary, diags) = match model.device() {
                Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
                    let mut srv = GpuEvalServer::capture(dev_idx, model, CaptureMode::ActorCritic);
                    let mut ev = WaveEvaluator::Gpu(&mut srv);
                    eval_search_with_evaluator(
                        data,
                        &mut ev,
                        episodes,
                        sims,
                        base_seed,
                        trace_from_round,
                    )?
                }
                _ => {
                    let cpu_net = cpu_net_from_model(model);
                    let mut ev = WaveEvaluator::Cpu(&cpu_net);
                    eval_search_with_evaluator(
                        data,
                        &mut ev,
                        episodes,
                        sims,
                        base_seed,
                        trace_from_round,
                    )?
                }
            };
            if autopsy {
                print_autopsy(data, &summary, &diags);
            }
            Ok(summary)
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CliffEvalSummary {
    pub agent: String,
    pub snapshots: usize,
    pub incomplete: usize,
    pub turn80_entries: usize,
    pub rescue_clear_rate: f64,
    pub clean_rescue_rate: f64,
    pub round_survival_rate: f64,
    pub mean_rounds_gained: f64,
    pub mean_turns_per_round: f64,
    pub wall_secs: f64,
}

struct CliffEpOut {
    rescue_cleared: bool,
    clean_rescue: bool,
    survived_start_round: bool,
    incomplete: bool,
    turn80_entries: usize,
    rounds_gained: usize,
    rounds_played: usize,
    turns: usize,
}

struct CliffEp {
    st: ChallengeState,
    start_rc: usize,
    start_busts: u16,
    survived_start_round: bool,
    busted_in_start_round: bool,
    turn80: Turn80Tracker,
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    turns: usize,
    steps: usize,
    search: Option<TreeSearch>,
    done: Option<CliffEpOut>,
}

impl CliffEp {
    fn new(orig: &ChallengeState, idx: usize, base_seed: u64) -> Self {
        let mut st = orig.clone();
        st.rng = Rng::new(
            base_seed
                ^ ((idx as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        );
        let start_rc = st.rounds_cleared();
        let start_busts = st.total_busts;
        let mut turn80 = Turn80Tracker::default();
        turn80.observe(&st);
        Self {
            st,
            start_rc,
            start_busts,
            survived_start_round: false,
            busted_in_start_round: false,
            turn80,
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            turns: 0,
            steps: 0,
            search: None,
            done: None,
        }
    }

    fn apply_action(&mut self, data: &GameData, act: usize) {
        if is_toast_action(&self.st, act) {
            self.turns += 1;
        }
        let res = self.st.step(data, act);
        self.steps += 1;
        self.turn80.observe(&self.st);
        if !self.busted_in_start_round
            && self.st.total_busts > self.start_busts
            && self.st.rounds_cleared() == self.start_rc
        {
            self.busted_in_start_round = true;
        }
        if !self.busted_in_start_round && self.st.rounds_cleared() > self.start_rc {
            self.survived_start_round = true;
        }
        if res.done || self.steps >= MAX_EPISODE_STEPS_SAFETY {
            let cleared = res.done && res.cleared;
            let incomplete = !res.done;
            let round_reached = if res.done {
                res.round_reached
            } else {
                self.st.round
            };
            self.done = Some(CliffEpOut {
                rescue_cleared: cleared,
                clean_rescue: cleared && self.st.total_busts == self.start_busts,
                survived_start_round: !incomplete && self.survived_start_round,
                incomplete,
                turn80_entries: self.turn80.entries,
                rounds_gained: self.st.rounds_cleared().saturating_sub(self.start_rc),
                rounds_played: round_reached.saturating_sub(self.start_rc).max(1),
                turns: self.turns,
            });
        }
    }

    fn fast_forward_forced(&mut self, data: &GameData) {
        while self.done.is_none() {
            if self.st.is_terminal() || self.steps >= MAX_EPISODE_STEPS_SAFETY {
                let cleared = matches!(self.st.phase, Phase::Terminal { cleared: true });
                let incomplete = !self.st.is_terminal();
                self.done = Some(CliffEpOut {
                    rescue_cleared: cleared,
                    clean_rescue: cleared && self.st.total_busts == self.start_busts,
                    survived_start_round: !incomplete && self.survived_start_round,
                    incomplete,
                    turn80_entries: self.turn80.entries,
                    rounds_gained: self.st.rounds_cleared().saturating_sub(self.start_rc),
                    rounds_played: self.st.round.saturating_sub(self.start_rc).max(1),
                    turns: self.turns,
                });
                return;
            }
            self.st.legal_action_mask(data, &mut self.mask);
            if let Some(act) = sole_equiv_class_action(data, &self.st, &self.mask) {
                self.apply_action(data, act);
            } else {
                self.st.write_obs(data, &mut self.obs);
                return;
            }
        }
    }
}

fn summarize_cliff(mode: AgentMode, outs: &[CliffEpOut], wall_secs: f64) -> CliffEvalSummary {
    let n = outs.len();
    if n == 0 {
        return CliffEvalSummary {
            agent: agent_label(mode),
            snapshots: 0,
            incomplete: 0,
            turn80_entries: 0,
            rescue_clear_rate: 0.0,
            clean_rescue_rate: 0.0,
            round_survival_rate: 0.0,
            mean_rounds_gained: 0.0,
            mean_turns_per_round: 0.0,
            wall_secs,
        };
    }
    let nf = n as f64;
    let incomplete = outs.iter().filter(|o| o.incomplete).count();
    let turn80_entries = outs.iter().map(|o| o.turn80_entries).sum();
    let rescue_cnt = outs.iter().filter(|o| o.rescue_cleared).count();
    let clean_cnt = outs.iter().filter(|o| o.clean_rescue).count();
    let surv_cnt = outs.iter().filter(|o| o.survived_start_round).count();
    let total_gained: usize = outs.iter().map(|o| o.rounds_gained).sum();
    let total_rounds_finished: usize = outs.iter().map(|o| o.rounds_played).sum();
    let total_turns: usize = outs.iter().map(|o| o.turns).sum();
    CliffEvalSummary {
        agent: agent_label(mode),
        snapshots: n,
        incomplete,
        turn80_entries,
        rescue_clear_rate: rescue_cnt as f64 / nf,
        clean_rescue_rate: clean_cnt as f64 / nf,
        round_survival_rate: surv_cnt as f64 / nf,
        mean_rounds_gained: total_gained as f64 / nf,
        mean_turns_per_round: total_turns as f64 / (total_rounds_finished.max(1) as f64),
        wall_secs,
    }
}

pub fn eval_cliff_with_evaluator(
    data: &GameData,
    evaluator: Option<&mut WaveEvaluator<'_>>,
    snapshots: &[ChallengeState],
    mode: AgentMode,
    base_seed: u64,
) -> Result<CliffEvalSummary> {
    let start = Instant::now();
    let valid: Vec<(usize, &ChallengeState)> = snapshots
        .iter()
        .enumerate()
        .filter(|(_, st)| !st.is_terminal())
        .collect();
    if valid.is_empty() {
        return Ok(summarize_cliff(mode, &[], start.elapsed().as_secs_f64()));
    }

    let outs: Vec<CliffEpOut> = match mode {
        AgentMode::Random => valid
            .par_iter()
            .map(|&(idx, orig)| {
                let mut ep = CliffEp::new(orig, idx, base_seed);
                let mut rng = Rng::new(
                    base_seed.wrapping_add((idx as u64).wrapping_mul(7919).wrapping_add(17)),
                );
                let mut legal = [0usize; NUM_ACTIONS];
                while ep.done.is_none() {
                    if ep.st.is_terminal() || ep.steps >= MAX_EPISODE_STEPS_SAFETY {
                        ep.fast_forward_forced(data);
                        break;
                    }
                    ep.st.legal_action_mask(data, &mut ep.mask);
                    let mut len = 0usize;
                    for (a, &ok) in ep.mask.iter().enumerate() {
                        if ok {
                            legal[len] = a;
                            len += 1;
                        }
                    }
                    let act = legal[rng.gen_range(len)];
                    ep.apply_action(data, act);
                }
                ep.done.unwrap()
            })
            .collect(),
        AgentMode::Policy => {
            let ev = evaluator.expect("policy cliff eval requires evaluator");
            let slot_cap = if ev.is_gpu() {
                valid.len().min(2048)
            } else {
                valid.len().min(256)
            };
            let mut active: Vec<CliffEp> = Vec::with_capacity(slot_cap);
            let mut done_out: Vec<CliffEpOut> = Vec::with_capacity(valid.len());
            let mut next = 0usize;
            let mut obs_buf = Vec::new();
            let mut mask_buf = Vec::new();
            let mut lp_buf = Vec::new();
            while !active.is_empty() || next < valid.len() {
                while active.len() < slot_cap && next < valid.len() {
                    let (idx, orig) = valid[next];
                    next += 1;
                    active.push(CliffEp::new(orig, idx, base_seed));
                }
                for ep in &mut active {
                    ep.fast_forward_forced(data);
                }
                let mut i = 0usize;
                while i < active.len() {
                    if active[i].done.is_some() {
                        done_out.push(active.swap_remove(i).done.unwrap());
                    } else {
                        i += 1;
                    }
                }
                if active.is_empty() {
                    continue;
                }
                let n = active.len();
                obs_buf.resize(n * OBS_DIM, 0.0);
                mask_buf.resize(n * NUM_ACTIONS, false);
                lp_buf.resize(n * NUM_ACTIONS, 0.0);
                for (row, ep) in active.iter().enumerate() {
                    obs_buf[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                    mask_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
                }
                ev.eval_actor_batch(&obs_buf, &mask_buf, n, &mut lp_buf);
                if lp_buf[..n * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
                    anyhow::bail!("non-finite actor output in cliff policy evaluation");
                }
                for (row, ep) in active.iter_mut().enumerate() {
                    let lp = &lp_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let act = select_policy_action(data, &ep.st, lp, &ep.mask);
                    ep.apply_action(data, act);
                }
                let mut j = 0usize;
                while j < active.len() {
                    if active[j].done.is_some() {
                        done_out.push(active.swap_remove(j).done.unwrap());
                    } else {
                        j += 1;
                    }
                }
            }
            done_out
        }
        AgentMode::Search(sims) => {
            let ev = evaluator.expect("search cliff eval requires evaluator");
            if let WaveEvaluator::Cpu(cpu_net) = ev {
                valid
                    .par_iter()
                    .map(|&(idx, orig)| -> Result<CliffEpOut> {
                        let mut ep = CliffEp::new(orig, idx, base_seed);
                        let mut batch = WaveBatch::new();
                        let mut critic_out = Vec::new();
                        let mut actor_out = Vec::new();
                        while ep.done.is_none() {
                            ep.fast_forward_forced(data);
                            if ep.done.is_some() {
                                break;
                            }
                            let res = run_search_cpu_checked(
                                data,
                                cpu_net,
                                &ep.st,
                                sims,
                                None,
                                &mut batch,
                                &mut critic_out,
                                &mut actor_out,
                            )?;
                            ep.apply_action(data, res.action);
                        }
                        Ok(ep.done.unwrap())
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                let slot_cap = valid.len().min(256);
                let mut active: Vec<CliffEp> = Vec::with_capacity(slot_cap);
                let mut done_out: Vec<CliffEpOut> = Vec::with_capacity(valid.len());
                let mut next = 0usize;
                let mut batch = WaveBatch::new();
                let mut critic_out: Vec<Val5> = Vec::new();
                let mut actor_out: Vec<f32> = Vec::new();
                let mut in_wave: Vec<usize> = Vec::with_capacity(slot_cap);

                while !active.is_empty() || next < valid.len() {
                    while active.len() < slot_cap && next < valid.len() {
                        let (idx, orig) = valid[next];
                        next += 1;
                        active.push(CliffEp::new(orig, idx, base_seed));
                    }
                    for ep in &mut active {
                        if ep.search.is_none() && ep.done.is_none() {
                            ep.fast_forward_forced(data);
                            if ep.done.is_none() {
                                ep.search = Some(TreeSearch::new(data, &ep.st, sims, None));
                            }
                        }
                    }
                    let mut i = 0usize;
                    while i < active.len() {
                        if active[i].done.is_some() {
                            done_out.push(active.swap_remove(i).done.unwrap());
                        } else {
                            i += 1;
                        }
                    }
                    if active.is_empty() {
                        continue;
                    }
                    batch.clear();
                    in_wave.clear();
                    for (slot_idx, ep) in active.iter_mut().enumerate() {
                        if let Some(tree) = ep.search.as_mut() {
                            tree.prepare_wave(data, &mut batch);
                            in_wave.push(slot_idx);
                        }
                    }
                    let nc = batch.critic_rows();
                    let na = batch.actor_rows();
                    if nc > 0 || na > 0 {
                        ev.eval_wave_batch(&batch, &mut critic_out, &mut actor_out);
                        if critic_out[..nc].iter().any(|v| !v.is_finite()) {
                            anyhow::bail!("non-finite critic output in cliff search evaluation");
                        }
                        if actor_out[..na * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
                            anyhow::bail!("non-finite actor output in cliff search evaluation");
                        }
                    }
                    for &slot_idx in &in_wave {
                        let ep = &mut active[slot_idx];
                        let finished_act = {
                            let tree = ep.search.as_mut().unwrap();
                            tree.apply_wave(
                                data,
                                &critic_out[..nc],
                                &actor_out[..na * NUM_ACTIONS],
                            );
                            tree.is_done()
                        };
                        if finished_act {
                            let res = ep.search.take().unwrap().finish();
                            validate_search_decision(&res)?;
                            ep.apply_action(data, res.action);
                        }
                    }
                    let mut j = 0usize;
                    while j < active.len() {
                        if active[j].done.is_some() {
                            done_out.push(active.swap_remove(j).done.unwrap());
                        } else {
                            j += 1;
                        }
                    }
                }
                done_out
            }
        }
    };

    Ok(summarize_cliff(mode, &outs, start.elapsed().as_secs_f64()))
}

pub fn eval_cliff_snapshots(
    data: &GameData,
    net: Option<&PolicyValueNet>,
    snapshots: &[ChallengeState],
    mode: AgentMode,
    base_seed: u64,
) -> Result<CliffEvalSummary> {
    if matches!(mode, AgentMode::Random) {
        return eval_cliff_with_evaluator(data, None, snapshots, mode, base_seed);
    }
    if !snapshots.iter().any(|st| !st.is_terminal()) {
        return Ok(summarize_cliff(mode, &[], 0.0));
    }
    let model = net.expect("non-random cliff eval mode requires model");
    match (mode, model.device()) {
        (AgentMode::Policy | AgentMode::Search(_), Device::Cuda(dev_idx))
            if pukey_cuda::is_available() =>
        {
            let cap = if matches!(mode, AgentMode::Policy) {
                CaptureMode::ActorOnly
            } else {
                CaptureMode::ActorCritic
            };
            let mut srv = GpuEvalServer::capture(dev_idx, model, cap);
            let mut ev = WaveEvaluator::Gpu(&mut srv);
            eval_cliff_with_evaluator(data, Some(&mut ev), snapshots, mode, base_seed)
        }
        _ => {
            let cpu_net = cpu_net_from_model(model);
            let mut ev = WaveEvaluator::Cpu(&cpu_net);
            eval_cliff_with_evaluator(data, Some(&mut ev), snapshots, mode, base_seed)
        }
    }
}

pub fn format_cliff_summary(s: &CliffEvalSummary) -> String {
    format!(
        "[cliff:{}] n={} inc={} t80={} cliff_clr={:.1}% cliff_clean={:.1}% cliff_surv={:.1}% cliff_gain={:.2} t/R={:.2} wall={:.2}s",
        s.agent,
        s.snapshots,
        s.incomplete,
        s.turn80_entries,
        100.0 * s.rescue_clear_rate,
        100.0 * s.clean_rescue_rate,
        100.0 * s.round_survival_rate,
        s.mean_rounds_gained,
        s.mean_turns_per_round,
        s.wall_secs,
    )
}

#[derive(Clone, Default)]
struct CalibAgg {
    n: usize,
    sum_c: f64,
    sum_yc: f64,
    sum_brier_c: f64,
    sum_n: f64,
    sum_yn: f64,
    sum_brier_n: f64,
    sum_r: f64,
    sum_yr: f64,
    sum_abs_r: f64,
    sum_w: f64,
    sum_yw: f64,
    sum_brier_w: f64,
    sum_m: f64,
    sum_ym: f64,
    sum_abs_m: f64,
}

impl CalibAgg {
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, pred: Val5, yc: f64, yn: f64, yr: f64, yw: f64, ym: f64) {
        self.n += 1;
        let pc = pred.c as f64;
        let pn = pred.n as f64;
        let pr = pred.r as f64 * 99.0;
        let pw = pred.w as f64;
        let pm = pred.m as f64;
        self.sum_c += pc;
        self.sum_yc += yc;
        self.sum_brier_c += (pc - yc) * (pc - yc);
        self.sum_n += pn;
        self.sum_yn += yn;
        self.sum_brier_n += (pn - yn) * (pn - yn);
        self.sum_r += pr;
        self.sum_yr += yr;
        self.sum_abs_r += (pr - yr).abs();
        self.sum_w += pw;
        self.sum_yw += yw;
        self.sum_brier_w += (pw - yw) * (pw - yw);
        self.sum_m += pm;
        self.sum_ym += ym;
        self.sum_abs_m += (pm - ym).abs();
    }

    fn merge(&mut self, other: &Self) {
        self.n += other.n;
        self.sum_c += other.sum_c;
        self.sum_yc += other.sum_yc;
        self.sum_brier_c += other.sum_brier_c;
        self.sum_n += other.sum_n;
        self.sum_yn += other.sum_yn;
        self.sum_brier_n += other.sum_brier_n;
        self.sum_r += other.sum_r;
        self.sum_yr += other.sum_yr;
        self.sum_abs_r += other.sum_abs_r;
        self.sum_w += other.sum_w;
        self.sum_yw += other.sum_yw;
        self.sum_brier_w += other.sum_brier_w;
        self.sum_m += other.sum_m;
        self.sum_ym += other.sum_ym;
        self.sum_abs_m += other.sum_abs_m;
    }

    fn format_row(&self, label: &str) -> String {
        if self.n == 0 {
            return format!("  {label:7} | n=     0 |");
        }
        let nf = self.n as f64;
        format!(
            "  {label:7} | n={:7} | C:{:.3}/{:.3} br={:.4} | N:{:.3}/{:.3} br={:.4} | R:{:5.2}/{:5.2} mae={:.2} | W:{:.3}/{:.3} br={:.4} | M:{:5.2}/{:5.2} mae={:.2}",
            self.n,
            self.sum_c / nf,
            self.sum_yc / nf,
            self.sum_brier_c / nf,
            self.sum_n / nf,
            self.sum_yn / nf,
            self.sum_brier_n / nf,
            self.sum_r / nf,
            self.sum_yr / nf,
            self.sum_abs_r / nf,
            self.sum_w / nf,
            self.sum_yw / nf,
            self.sum_brier_w / nf,
            self.sum_m / nf,
            self.sum_ym / nf,
            self.sum_abs_m / nf,
        )
    }
}

#[derive(Clone)]
struct CalibStep {
    round: usize,
    pre_lp: i32,
    pred: Val5,
    event: McStepEvent,
}

#[derive(Clone, Copy, Default)]
struct PhaseOracleCell {
    n: usize,
    dis_hier: usize,
    dis_flat: usize,
    hier_vs_flat: usize,
    kl_sum: f64,
    p_star_sum: f64,
}

impl PhaseOracleCell {
    fn merge(&mut self, other: &Self) {
        self.n += other.n;
        self.dis_hier += other.dis_hier;
        self.dis_flat += other.dis_flat;
        self.hier_vs_flat += other.hier_vs_flat;
        self.kl_sum += other.kl_sum;
        self.p_star_sum += other.p_star_sum;
    }

    fn fmt_short(&self) -> String {
        if self.n == 0 {
            return "     - (    0)".to_string();
        }
        let nf = self.n as f64;
        format!(
            "h={:5.1}% f={:5.1}% hf={:4.1}%({:5}) kl={:.3} p*={:.2}",
            (self.dis_hier as f64) * 100.0 / nf,
            (self.dis_flat as f64) * 100.0 / nf,
            (self.hier_vs_flat as f64) * 100.0 / nf,
            self.n,
            self.kl_sum / nf,
            self.p_star_sum / nf,
        )
    }
}

fn accumulate_calib_trace(
    trace: &[CalibStep],
    final_cleared: bool,
    final_busts: u16,
    bins: &mut [CalibAgg; 9],
) {
    let mut acc = McReverseAcc::new(final_cleared, final_busts);
    for s in trace.iter().rev() {
        let t = acc.step_rev(s.event);
        let yc = f64::from(t.y_c);
        let yn = f64::from(t.y_n);
        let rem_rounds = f64::from(t.rem_rounds);
        let yw = f64::from(t.y_w);
        let ym = yw * f64::from(t.y_t);
        let r_bin = match s.round {
            1..=8 => 0,
            9 => 1,
            10..=18 => 2,
            19..=50 => 3,
            51..=80 => 4,
            _ => 5,
        };
        bins[r_bin].push(s.pred, yc, yn, rem_rounds, yw, ym);
        bins[if s.pre_lp == 0 { 6 } else { 7 }].push(s.pred, yc, yn, rem_rounds, yw, ym);
        bins[8].push(s.pred, yc, yn, rem_rounds, yw, ym);
    }
}

fn select_flat_prior_action(
    state: &ChallengeState,
    eff: &[bool; NUM_ACTIONS],
    lp: &[f32],
) -> usize {
    let classes = build_action_classes(state, eff, lp);
    if classes.is_empty() {
        return 0;
    }
    classes
        .into_iter()
        .max_by(|a, b| {
            a.log_prior
                .total_cmp(&b.log_prior)
                .then_with(|| b.rep.cmp(&a.rep))
        })
        .map_or(0, |c| c.rep)
}

#[derive(Default)]
struct ShopAudit {
    regimes: [PhaseOracleCell; 4],
    pol_buy_common_srch_leave: usize,
    pol_buy_unique_srch_leave: usize,
    pol_leave_srch_buy_common: usize,
    pol_leave_srch_buy_unique: usize,
    pol_buy_srch_buy_diff: usize,
    per_soul: Vec<[usize; 2]>,
}

impl ShopAudit {
    fn ensure_len(&mut self, n: usize) {
        if self.per_soul.len() < n {
            self.per_soul.resize(n, [0, 0]);
        }
    }

    fn merge(&mut self, other: &Self) {
        for i in 0..4 {
            self.regimes[i].merge(&other.regimes[i]);
        }
        self.pol_buy_common_srch_leave += other.pol_buy_common_srch_leave;
        self.pol_buy_unique_srch_leave += other.pol_buy_unique_srch_leave;
        self.pol_leave_srch_buy_common += other.pol_leave_srch_buy_common;
        self.pol_leave_srch_buy_unique += other.pol_leave_srch_buy_unique;
        self.pol_buy_srch_buy_diff += other.pol_buy_srch_buy_diff;
        self.ensure_len(other.per_soul.len());
        for (dst, src) in self.per_soul.iter_mut().zip(other.per_soul.iter()) {
            dst[0] += src[0];
            dst[1] += src[1];
        }
    }
}

#[derive(Default)]
struct OracleMatrix {
    cells: [[PhaseOracleCell; 2]; 6],
    early: PhaseOracleCell,
    late: PhaseOracleCell,
    shop: ShopAudit,
}

impl OracleMatrix {
    fn merge(&mut self, other: &Self) {
        for p in 0..6 {
            for z in 0..2 {
                self.cells[p][z].merge(&other.cells[p][z]);
            }
        }
        self.early.merge(&other.early);
        self.late.merge(&other.late);
        self.shop.merge(&other.shop);
    }
}

/// Runs undiscounted `Val5 = (C, N, R, W, M)` calibration plus Policy-vs-`Gumbel-CBMCTS` disagreement diagnostics.
pub fn diagnose_model(
    data: &GameData,
    net: &PolicyValueNet,
    episodes: usize,
    search_episodes: usize,
    sims: usize,
    base_seed: u64,
) -> Result<()> {
    let cpu_net = cpu_net_from_model(net);

    if episodes > 0 {
        let mut states: Vec<ChallengeState> = (0..episodes)
            .map(|e| ChallengeState::new(data, base_seed.wrapping_add(e as u64)))
            .collect();
        let mut traces: Vec<Vec<CalibStep>> = vec![Vec::new(); episodes];
        let mut steps_taken = vec![0usize; episodes];
        let mut turn80 = vec![Turn80Tracker::default(); episodes];
        for (st, t80) in states.iter().zip(turn80.iter_mut()) {
            t80.observe(st);
        }
        let mut active: Vec<usize> = (0..episodes).collect();
        let mut obs_buf = Vec::new();
        let mut mask_buf = Vec::new();
        let mut lp_vec = Vec::new();
        let mut val_vec = Vec::new();
        let mut bins: [CalibAgg; 9] = std::array::from_fn(|_| CalibAgg::default());
        let mut completed_cnt = 0usize;
        let mut incomplete_cnt = 0usize;
        let mut cleared_cnt = 0usize;
        let mut nd_cnt = 0usize;

        while !active.is_empty() {
            let n = active.len();
            obs_buf.resize(n * OBS_DIM, 0.0);
            mask_buf.resize(n * NUM_ACTIONS, false);
            lp_vec.resize(n * NUM_ACTIONS, 0.0);
            val_vec.resize(n, Val5::ZERO);

            obs_buf
                .par_chunks_mut(OBS_DIM)
                .zip(mask_buf.par_chunks_mut(NUM_ACTIONS))
                .zip(active.par_iter())
                .for_each(|((o, m), &ep_idx)| {
                    states[ep_idx].write_obs(data, o);
                    states[ep_idx].legal_action_mask(data, m);
                });
            cpu_net.infer_batch_full(&obs_buf, &mask_buf, n, &mut lp_vec, &mut val_vec);
            if lp_vec[..n * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
                anyhow::bail!("non-finite actor output in diagnose policy calibration");
            }
            if val_vec[..n].iter().any(|v| !v.is_finite()) {
                anyhow::bail!("non-finite critic output in diagnose policy calibration");
            }
            let mut next_active = Vec::with_capacity(n);
            for (row, &ep_idx) in active.iter().enumerate() {
                let st = &states[ep_idx];
                let round = st.round;
                let pre_lp = st.lp;
                let busts_so_far = st.total_busts;
                let mask_arr: &[bool; NUM_ACTIONS] = mask_buf
                    [row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                    .try_into()
                    .unwrap();
                let act = select_policy_action(
                    data,
                    st,
                    &lp_vec[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS],
                    mask_arr,
                );
                let is_toast = is_toast_action(st, act);
                let res = states[ep_idx].step(data, act);
                steps_taken[ep_idx] += 1;
                turn80[ep_idx].observe(&states[ep_idx]);
                traces[ep_idx].push(CalibStep {
                    round,
                    pre_lp,
                    pred: val_vec[row],
                    event: McStepEvent::from_step(busts_so_far, is_toast, &res),
                });
                if res.done {
                    completed_cnt += 1;
                    if res.cleared {
                        cleared_cnt += 1;
                        if states[ep_idx].total_busts == 0 {
                            nd_cnt += 1;
                        }
                    }
                    accumulate_calib_trace(
                        &traces[ep_idx],
                        res.cleared,
                        states[ep_idx].total_busts,
                        &mut bins,
                    );
                    traces[ep_idx].clear();
                } else if steps_taken[ep_idx] >= MAX_EPISODE_STEPS_SAFETY {
                    incomplete_cnt += 1;
                    traces[ep_idx].clear();
                } else {
                    next_active.push(ep_idx);
                }
            }
            active = next_active;
        }

        let t80_entries: usize = turn80.iter().map(|t| t.entries).sum();
        let denom = episodes.max(1) as f64;
        println!(
            "=== VAL5 CRITIC CALIBRATION (eps={completed_cnt}/{episodes}, inc={incomplete_cnt}, t80={t80_entries}, seed={base_seed}, clr={:.1}%, nd={:.1}%) ===",
            (cleared_cnt as f64) * 100.0 / denom,
            (nd_cnt as f64) * 100.0 / denom,
        );
        let labels = [
            "R1-8", "R9*", "R10-18", "R19-50", "R51-80", "R81-99", "LP=0", "LP>=1", "ALL",
        ];
        for (i, label) in labels.iter().enumerate() {
            println!("{}", bins[i].format_row(label));
        }
    }

    if search_episodes > 0 {
        let per_ep: Vec<(OracleMatrix, [CalibAgg; 9], bool, bool, bool, usize)> = (0
            ..search_episodes)
            .into_par_iter()
            .map(
                |e| -> Result<(OracleMatrix, [CalibAgg; 9], bool, bool, bool, usize)> {
                    let mut st = ChallengeState::new(data, base_seed.wrapping_add(e as u64));
                    let mut obs = [0.0f32; OBS_DIM];
                    let mut mask = [false; NUM_ACTIONS];
                    let mut pred_buf = [Val5::ZERO; 1];
                    let mut batch = WaveBatch::new();
                    let mut c_buf = Vec::new();
                    let mut a_buf = Vec::new();
                    let mut trace: Vec<CalibStep> = Vec::with_capacity(256);
                    let mut turn80 = Turn80Tracker::default();
                    turn80.observe(&st);
                    let mut mat = OracleMatrix::default();
                    mat.shop.ensure_len(data.souls.len());
                    let mut steps = 0usize;
                    let mut done = false;
                    let mut cleared = false;
                    while !st.is_terminal() && steps < MAX_EPISODE_STEPS_SAFETY {
                        let round = st.round;
                        let pre_lp = st.lp;
                        let busts_so_far = st.total_busts;
                        st.write_obs(data, &mut obs);
                        st.legal_action_mask(data, &mut mask);
                        cpu_net.infer_batch_critic_seq(&obs, 1, &mut pred_buf);
                        if !pred_buf[0].is_finite() {
                            anyhow::bail!(
                                "non-finite critic output in diagnose clean-search calibration"
                            );
                        }
                        let act = if let Some(forced) = sole_equiv_class_action(data, &st, &mask) {
                            forced
                        } else {
                            let dec = run_search_cpu_checked(
                                data, &cpu_net, &st, sims, None, &mut batch, &mut c_buf, &mut a_buf,
                            )?;
                            let lp_pol = &dec.root_lp;
                            let eff = effective_action_mask(data, &st, &mask);
                            let hier_act = select_greedy_action(&st, lp_pol, &eff);
                            let flat_act = select_flat_prior_action(&st, &eff, lp_pol);
                            let dis_hier = hier_act != dec.action;
                            let dis_flat = flat_act != dec.action;
                            let hier_vs_flat = hier_act != flat_act;
                            let kl = dec
                                .pi_imp
                                .iter()
                                .enumerate()
                                .filter(|&(_, &ps)| ps > 1e-7)
                                .map(|(a, &ps)| {
                                    (ps as f64) * ((ps as f64).ln() - (lp_pol[a] as f64))
                                })
                                .sum::<f64>()
                                .max(0.0);
                            let p_star = lp_pol[dec.action].exp() as f64;
                            let ph_idx = match st.phase {
                                Phase::BoardReroll => 0,
                                Phase::TrickPhase => 1,
                                Phase::SelectGlass => 2,
                                Phase::DiscardExcess => 3,
                                Phase::FamRuleSuggest => 4,
                                Phase::SoulShop => 5,
                                Phase::Terminal { .. } => 0,
                            };
                            let z_idx = usize::from(st.lp != 0);
                            let cell = &mut mat.cells[ph_idx][z_idx];
                            cell.n += 1;
                            cell.dis_hier += usize::from(dis_hier);
                            cell.dis_flat += usize::from(dis_flat);
                            cell.hier_vs_flat += usize::from(hier_vs_flat);
                            cell.kl_sum += kl;
                            cell.p_star_sum += p_star;

                            let regime = if st.round <= 18 {
                                &mut mat.early
                            } else {
                                &mut mat.late
                            };
                            regime.n += 1;
                            regime.dis_hier += usize::from(dis_hier);
                            regime.dis_flat += usize::from(dis_flat);
                            regime.hier_vs_flat += usize::from(hier_vs_flat);
                            regime.kl_sum += kl;
                            regime.p_star_sum += p_star;

                            if st.phase == Phase::SoulShop {
                                let sr_idx = if st.shop_is_lose {
                                    3
                                } else if st.round <= 17 {
                                    0
                                } else if st.round <= 50 {
                                    1
                                } else {
                                    2
                                };
                                let sc = &mut mat.shop.regimes[sr_idx];
                                sc.n += 1;
                                sc.dis_hier += usize::from(dis_hier);
                                sc.dis_flat += usize::from(dis_flat);
                                sc.hier_vs_flat += usize::from(hier_vs_flat);
                                sc.kl_sum += kl;
                                sc.p_star_sum += p_star;
                                if dis_hier {
                                    let leave = Action::LeaveSoulShop.to_index();
                                    let pol_slot =
                                        (44..47).contains(&hier_act).then_some(hier_act - 44);
                                    let srch_slot =
                                        (44..47).contains(&dec.action).then_some(dec.action - 44);
                                    match (pol_slot, srch_slot) {
                                        (Some(ps), None) if dec.action == leave => {
                                            if let Some(s_idx) = st.shop_offers[ps] {
                                                if data.souls[s_idx].category
                                                    == SoulCategory::Common
                                                {
                                                    mat.shop.pol_buy_common_srch_leave += 1;
                                                } else {
                                                    mat.shop.pol_buy_unique_srch_leave += 1;
                                                }
                                                mat.shop.per_soul[s_idx][0] += 1;
                                            }
                                        }
                                        (None, Some(ss)) if hier_act == leave => {
                                            if let Some(s_idx) = st.shop_offers[ss] {
                                                if data.souls[s_idx].category
                                                    == SoulCategory::Common
                                                {
                                                    mat.shop.pol_leave_srch_buy_common += 1;
                                                } else {
                                                    mat.shop.pol_leave_srch_buy_unique += 1;
                                                }
                                                mat.shop.per_soul[s_idx][1] += 1;
                                            }
                                        }
                                        (Some(ps), Some(ss)) => {
                                            mat.shop.pol_buy_srch_buy_diff += 1;
                                            if let Some(s_idx) = st.shop_offers[ps] {
                                                mat.shop.per_soul[s_idx][0] += 1;
                                            }
                                            if let Some(s_idx) = st.shop_offers[ss] {
                                                mat.shop.per_soul[s_idx][1] += 1;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            dec.action
                        };
                        let is_toast = is_toast_action(&st, act);
                        let res = st.step(data, act);
                        steps += 1;
                        turn80.observe(&st);
                        trace.push(CalibStep {
                            round,
                            pre_lp,
                            pred: pred_buf[0],
                            event: McStepEvent::from_step(busts_so_far, is_toast, &res),
                        });
                        if res.done {
                            done = true;
                            cleared = res.cleared;
                            break;
                        }
                    }
                    let mut ep_bins: [CalibAgg; 9] = std::array::from_fn(|_| CalibAgg::default());
                    if done {
                        accumulate_calib_trace(&trace, cleared, st.total_busts, &mut ep_bins);
                    }
                    Ok((
                        mat,
                        ep_bins,
                        done,
                        cleared,
                        cleared && st.total_busts == 0,
                        turn80.entries,
                    ))
                },
            )
            .collect::<Result<Vec<_>>>()?;

        let mut total = OracleMatrix::default();
        let mut s_bins: [CalibAgg; 9] = std::array::from_fn(|_| CalibAgg::default());
        let mut s_completed = 0usize;
        let mut s_cleared = 0usize;
        let mut s_nd = 0usize;
        let mut s_t80 = 0usize;
        for (m, b, done, clr, nd, t80) in &per_ep {
            total.merge(m);
            for i in 0..9 {
                s_bins[i].merge(&b[i]);
            }
            if *done {
                s_completed += 1;
                if *clr {
                    s_cleared += 1;
                }
                if *nd {
                    s_nd += 1;
                }
            }
            s_t80 += *t80;
        }
        let s_inc = search_episodes.saturating_sub(s_completed);
        let s_denom = search_episodes.max(1) as f64;
        println!(
            "=== VAL5 CRITIC CALIBRATION (CLEAN-SEARCH) (sims={sims}, eps={s_completed}/{search_episodes}, inc={s_inc}, t80={s_t80}, seed={base_seed}, clr={:.1}%, nd={:.1}%) ===",
            (s_cleared as f64) * 100.0 / s_denom,
            (s_nd as f64) * 100.0 / s_denom,
        );
        let labels = [
            "R1-8", "R9*", "R10-18", "R19-50", "R51-80", "R81-99", "LP=0", "LP>=1", "ALL",
        ];
        for (i, label) in labels.iter().enumerate() {
            println!("{}", s_bins[i].format_row(label));
        }

        println!(
            "=== POLICY vs GUMBEL-CBMCTS (sims={sims}, eps={search_episodes}, seed={base_seed}; h=search_vs_hier, f=search_vs_flat_prior, hf=hier_vs_flat) ==="
        );
        let phase_names = [
            "BoardReroll",
            "TrickPhase",
            "SelectGlass",
            "DiscardExc",
            "FamSuggest",
            "SoulShop",
        ];
        let mut all_lp0 = PhaseOracleCell::default();
        let mut all_lpp = PhaseOracleCell::default();
        for (p, nm) in phase_names.iter().enumerate() {
            let mut both = total.cells[p][0];
            both.merge(&total.cells[p][1]);
            all_lp0.merge(&total.cells[p][0]);
            all_lpp.merge(&total.cells[p][1]);
            println!(
                "  {nm:11} | LP=0: {} | LP>=1: {} | ALL: {}",
                total.cells[p][0].fmt_short(),
                total.cells[p][1].fmt_short(),
                both.fmt_short(),
            );
        }
        let mut grand = all_lp0;
        grand.merge(&all_lpp);
        println!(
            "  {:11} | LP=0: {} | LP>=1: {} | ALL: {}",
            "TOTAL",
            all_lp0.fmt_short(),
            all_lpp.fmt_short(),
            grand.fmt_short(),
        );
        println!(
            "  REGIMES     | R1-18: {} | R19-99: {}",
            total.early.fmt_short(),
            total.late.fmt_short(),
        );
        let sh = &total.shop;
        let hb_sl = sh.pol_buy_common_srch_leave + sh.pol_buy_unique_srch_leave;
        let hl_sb = sh.pol_leave_srch_buy_common + sh.pol_leave_srch_buy_unique;
        let mut sh_all = PhaseOracleCell::default();
        for r in &sh.regimes {
            sh_all.merge(r);
        }
        println!("=== SOULSHOP DISAGREEMENT BREAKDOWN ===");
        let sh_names = ["Win R1-17", "Win R18-50", "Win R51-99", "Lose Shop"];
        for (i, nm) in sh_names.iter().enumerate() {
            println!("  {nm:11} | {}", sh.regimes[i].fmt_short());
        }
        println!(
            "  Cross-tab   | hB->sL={hb_sl} (com={}, unq={}) | hL->sB={hl_sb} (com={}, unq={}) | BuyA!=BuyB={} | flat_dis={:.1}%({}/{})",
            sh.pol_buy_common_srch_leave,
            sh.pol_buy_unique_srch_leave,
            sh.pol_leave_srch_buy_common,
            sh.pol_leave_srch_buy_unique,
            sh.pol_buy_srch_buy_diff,
            if sh_all.n > 0 {
                (sh_all.dis_flat as f64) * 100.0 / (sh_all.n as f64)
            } else {
                0.0
            },
            sh_all.dis_flat,
            sh_all.n,
        );
        let mut soul_rows: Vec<(usize, usize, usize)> = sh
            .per_soul
            .iter()
            .enumerate()
            .filter_map(|(i, &[pb, sb])| (pb + sb > 0).then_some((pb + sb, i, pb)))
            .collect();
        soul_rows.sort_by_key(|x| std::cmp::Reverse(x.0));
        println!("  Top disagreed souls (pol_bought vs srch_bought):");
        for &(tot, s_idx, pb) in soul_rows.iter().take(12) {
            let sb = tot - pb;
            println!(
                "    {:26} | tot={:4} (pol_buy={:4}, srch_buy={:4})",
                data.souls[s_idx].soul_id, tot, pb, sb
            );
        }
    }
    Ok(())
}

fn print_autopsy(data: &GameData, summary: &EvalSummary, diags: &[EpisodeDiag]) {
    let cleared: Vec<&EpisodeDiag> = diags
        .iter()
        .filter(|d| d.cleared && !d.incomplete)
        .collect();
    let failed: Vec<&FailureRecord> = diags
        .iter()
        .filter_map(|d| (!d.incomplete).then_some(d.failure.as_ref()).flatten())
        .collect();
    println!(
        "=== FAILURE AUTOPSY ({}): cleared={}, failed={}, incomplete={}, turn80_entries={} ===",
        summary.agent,
        cleared.len(),
        failed.len(),
        summary.incomplete,
        summary.turn80_entries,
    );
    if !cleared.is_empty() {
        let nc = cleared.len() as f64;
        let mean_sp = cleared.iter().map(|d| d.unlocked_sp as f64).sum::<f64>() / nc;
        let mean_lv = cleared.iter().map(|d| d.final_level as f64).sum::<f64>() / nc;
        let mean_xp = cleared
            .iter()
            .map(|d| d.total_battle_xp as f64)
            .sum::<f64>()
            / nc;
        println!(
            "  CLEARED avg: coins={:.1}, lp={:.2}, lvl={mean_lv:.2}, unlocked_sp={:.2}, rank_sum={:.2}, souls={:.2}",
            cleared.iter().map(|d| d.coins as f64).sum::<f64>() / nc,
            cleared.iter().map(|d| d.lp as f64).sum::<f64>() / nc,
            mean_sp,
            cleared.iter().map(|d| d.rank_sum as f64).sum::<f64>() / nc,
            cleared.iter().map(|d| d.souls_owned as f64).sum::<f64>() / nc,
        );
        let lvl_snap_mean = |k: usize| -> f64 {
            let vals: Vec<f64> = cleared
                .iter()
                .filter_map(|d| d.level_snapshots[k].map(|v| v as f64))
                .collect();
            if vals.is_empty() {
                0.0
            } else {
                vals.iter().sum::<f64>() / (vals.len() as f64)
            }
        };
        let min_lv = cleared.iter().map(|d| d.final_level).min().unwrap_or(1);
        let max_lv = cleared.iter().map(|d| d.final_level).max().unwrap_or(1);
        let lv20_cnt = cleared.iter().filter(|d| d.final_level >= 20).count();
        println!(
            "  Level timeline: R25={:.2}, R50={:.2}, R75={:.2}, R99={mean_lv:.2} ({min_lv}..{max_lv}, Lv.20={lv20_cnt}/{}, avg_xp={mean_xp:.0})",
            lvl_snap_mean(0),
            lvl_snap_mean(1),
            lvl_snap_mean(2),
            cleared.len(),
        );
        println!(
            "  CLEARED shop/deck: base_alc_max={:.1}, unique_buys={:.2}, common_buys={:.2}, shop_skips={:.2}",
            cleared
                .iter()
                .map(|d| d.base_alcohol_max as f64)
                .sum::<f64>()
                / nc,
            cleared
                .iter()
                .map(|d| d.shop_unique_buys as f64)
                .sum::<f64>()
                / nc,
            cleared
                .iter()
                .map(|d| d.shop_common_buys as f64)
                .sum::<f64>()
                / nc,
            cleared.iter().map(|d| d.shop_skips as f64).sum::<f64>() / nc,
        );
        let snap_mean = |k: usize| -> f64 {
            let vals: Vec<f64> = cleared
                .iter()
                .filter_map(|d| d.sp_snapshots[k].map(|v| v as f64))
                .collect();
            if vals.is_empty() {
                0.0
            } else {
                vals.iter().sum::<f64>() / (vals.len() as f64)
            }
        };
        let mut sp_hist = [0usize; 8];
        for d in &cleared {
            let idx = (d.unlocked_sp as usize).min(7);
            sp_hist[idx] += 1;
        }
        println!(
            "  CLEARED unlocked_sp timeline: R25={:.2}, R50={:.2}, R75={:.2}, R99={mean_sp:.2} | hist(0..=7)={sp_hist:?}",
            snap_mean(0),
            snap_mean(1),
            snap_mean(2),
        );
        println!("  CLEARED special drinks (7 unlockable):");
        for (idx, d) in data.drinks.iter().enumerate() {
            if !d.is_special || d.draw_only_by_transform {
                continue;
            }
            let unlocked_runs = cleared.iter().filter(|ep| ep.unlocked_drinks[idx]).count();
            let pct = (unlocked_runs as f64) * 100.0 / nc;
            let avg_r = if unlocked_runs > 0 {
                let sum_r: usize = cleared
                    .iter()
                    .filter(|ep| ep.unlocked_drinks[idx])
                    .filter_map(|ep| ep.unlock_round[idx])
                    .sum();
                format!("avg_R={:.1}", (sum_r as f64) / (unlocked_runs as f64))
            } else {
                "avg_R=-".to_string()
            };
            let tier = if d.is_strong() {
                "Strong +5"
            } else {
                "Weak +1"
            };
            println!(
                "    ID {:3} {:14} ({tier}): {:5.1}% ({unlocked_runs}/{}) | {avg_r}",
                d.id,
                d.name,
                pct,
                cleared.len(),
            );
        }
        println!("  CLEARED active trick ranks (Lv.1..4):");
        for (idx, t) in data.active_tricks.iter().enumerate() {
            let mean_lvl = 1.0
                + cleared
                    .iter()
                    .map(|ep| ep.skill_ranks[idx] as f64)
                    .sum::<f64>()
                    / nc;
            let lv4_cnt = cleared.iter().filter(|ep| ep.skill_ranks[idx] == 3).count();
            let lv4_pct = (lv4_cnt as f64) * 100.0 / nc;
            println!(
                "    ID {:2} {:18}: avg Lv.{:.2} | Lv.4={:5.1}% ({lv4_cnt}/{})",
                t.id,
                t.name,
                mean_lvl,
                lv4_pct,
                cleared.len(),
            );
        }
        print_tactical_autopsy(data, &cleared);
    }
    if failed.is_empty() {
        return;
    }
    let nf = failed.len() as f64;
    let milestones = failed.iter().filter(|f| f.is_milestone).count();
    let end06_deaths = failed.iter().filter(|f| f.end06_self_destruct).count();
    let b1 = failed.iter().filter(|f| f.round <= 26).count();
    let b2 = failed
        .iter()
        .filter(|f| (27..=53).contains(&f.round))
        .count();
    let b3 = failed
        .iter()
        .filter(|f| (54..=80).contains(&f.round))
        .count();
    let b4 = failed.iter().filter(|f| f.round >= 81).count();
    println!(
        "  FAILED avg: round={:.2}, coins={:.1}, hand_len={:.2}, unlocked_sp={:.2}, rank_sum={:.2}, turn={:.1}",
        failed.iter().map(|f| f.round as f64).sum::<f64>() / nf,
        failed.iter().map(|f| f.coins as f64).sum::<f64>() / nf,
        failed.iter().map(|f| f.hand_len as f64).sum::<f64>() / nf,
        failed.iter().map(|f| f.unlocked_sp as f64).sum::<f64>() / nf,
        failed.iter().map(|f| f.rank_sum as f64).sum::<f64>() / nf,
        failed.iter().map(|f| f.turn_in_round as f64).sum::<f64>() / nf,
    );
    println!(
        "  DEATH BINS: R1-26={b1}, R27-53={b2}, R54-80={b3}, R81-99={b4} | milestones={milestones}/{} | end06={end06_deaths}",
        failed.len()
    );
    let mut fam_counts = [0usize; 19];
    for f in &failed {
        for &r in &f.active_fam_rules {
            if r < 19 {
                fam_counts[r] += 1;
            }
        }
    }
    let mut fam_pairs: Vec<(usize, usize)> = fam_counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, &c)| (i + 1, c))
        .collect();
    fam_pairs.sort_by_key(|a| std::cmp::Reverse(a.1));
    println!("  FAM RULES ON DEATH TURN (1-based ID: count): {fam_pairs:?}");
    for f in failed.iter().take(12) {
        println!(
            "    fail seed={} R{}{} lv={} pl={}/{} fam={}/{} coins={} hand={} sp={} rsum={} turn={} end06={} fam_rules={:?}",
            f.seed,
            f.round,
            if f.is_milestone { "*" } else { "" },
            f.player_level,
            f.player_alc,
            f.player_max,
            f.fam_alc,
            f.fam_max,
            f.coins,
            f.hand_len,
            f.unlocked_sp,
            f.rank_sum,
            f.turn_in_round,
            f.end06_self_destruct,
            f.active_fam_rules
                .iter()
                .map(|&r| r + 1)
                .collect::<Vec<_>>()
        );
    }
}

fn card_type_name(data: &GameData, type_idx: usize) -> String {
    match CardKind::from_type_index(type_idx) {
        Some(CardKind::Active(sk)) => data.active_tricks[sk as usize].name.clone(),
        Some(CardKind::DemonsLiver(lvl)) => format!("Demon's Liver Lv.{lvl}"),
        Some(CardKind::BadBuzz) => "Bad Buzz".to_string(),
        None => format!("Card#{type_idx}"),
    }
}

fn print_tactical_autopsy(data: &GameData, cleared: &[&EpisodeDiag]) {
    let nc = cleared.len() as f64;
    let mut bust_hist = [0usize; 4];
    for ep in cleared {
        bust_hist[(ep.total_busts as usize).min(3)] += 1;
    }
    let no_death_pct = (bust_hist[0] as f64) * 100.0 / nc;

    let sum_u =
        |f: fn(&TacticalDiag) -> usize| -> usize { cleared.iter().map(|ep| f(&ep.tac)).sum() };
    let sum_i64 =
        |f: fn(&TacticalDiag) -> i64| -> i64 { cleared.iter().map(|ep| f(&ep.tac)).sum() };

    let late_rounds = sum_u(|t| t.late_rounds);
    let r99_turns = sum_u(|t| t.r99_turns);
    let late_turns = sum_u(|t| t.late_turns);
    let lethal = sum_u(|t| t.late_lethal_turns);
    let nonlethal = sum_u(|t| t.late_nonlethal_turns);
    let lethal_dmg = sum_i64(|t| t.late_lethal_fam_dmg_sum);
    let nonlethal_dmg = sum_i64(|t| t.late_nonlethal_fam_dmg_sum);
    let max_1turn_dmg = cleared
        .iter()
        .map(|ep| ep.tac.late_max_turn_fam_dmg)
        .max()
        .unwrap_or(0);
    let max_glass_mult = cleared
        .iter()
        .map(|ep| ep.tac.late_max_glass_mult)
        .max()
        .unwrap_or(1);
    let overkills = sum_u(|t| t.late_overkills);

    let mut trick_hist = [0usize; 4];
    let mut peak_bless_hist = [0usize; 4];
    for ep in cleared {
        for (i, h) in trick_hist.iter_mut().enumerate() {
            *h += ep.tac.late_turn_trick_hist[i];
        }
        for (i, h) in peak_bless_hist.iter_mut().enumerate() {
            *h += ep.tac.late_round_peak_bless_hist[i];
        }
    }

    println!(
        "=== TACTICAL PATTERNS (R81-R99 BOSSES, cleared={}) ===",
        cleared.len()
    );
    println!(
        "  Bust hist (0, 1, 2, 3+): {bust_hist:?} | Zero-Death (0 busts): {no_death_pct:.1}% ({}/{})",
        bust_hist[0],
        cleared.len()
    );
    let lr_f = (late_rounds.max(1)) as f64;
    let lt_f = (lethal.max(1)) as f64;
    let nlt_f = (nonlethal.max(1)) as f64;
    println!(
        "  Turn economy: R81-99 avg_turns/R={:.2} | R99 avg_turns={:.2} | overkill={:.1}% ({overkills}/{late_rounds}) | max_1turn_dmg={max_1turn_dmg} | max_glass_mult={max_glass_mult}x",
        (late_turns as f64) / lr_f,
        (r99_turns as f64) / nc,
        (overkills as f64) * 100.0 / lr_f,
    );
    println!(
        "  Burst gap: setup-turn avg_dmg={:.1} ({:.2} tricks, hand {:.2}) vs kill-turn avg_dmg={:.1} ({:.2} tricks, hand {:.2})",
        (nonlethal_dmg as f64) / nlt_f,
        (sum_u(|t| t.late_nonlethal_tricks_sum) as f64) / nlt_f,
        (sum_u(|t| t.late_nonlethal_hand_sum) as f64) / nlt_f,
        (lethal_dmg as f64) / lt_f,
        (sum_u(|t| t.late_lethal_tricks_sum) as f64) / lt_f,
        (sum_u(|t| t.late_lethal_hand_sum) as f64) / lt_f,
    );
    println!("  Tricks played per turn hist (0, 1, 2, 3+): {trick_hist:?}");
    let k_hbb = sum_u(|t| t.kill_hoh_bless_bell);
    let k_bb = sum_u(|t| t.kill_bless_bell);
    let k_hb = sum_u(|t| t.kill_hoh_bless);
    let k_bo = sum_u(|t| t.kill_bless_only);
    let k_bell = sum_u(|t| t.kill_bell_only);
    let k_hoh = sum_u(|t| t.kill_hoh_only);
    let k_oth = sum_u(|t| t.kill_other_or_natural);
    println!("  Kill-turn recipes ({lethal} lethal turns):");
    for (label, cnt) in [
        ("HoH(Hell) + Blessing + Bell", k_hbb),
        ("Blessing + Bell (no HoH)", k_bb),
        ("HoH(Hell) + Blessing (no Bell)", k_hb),
        ("Blessing only", k_bo),
        ("Bell / HoH+Bell (no Blessing)", k_bell),
        ("HoH(Hell) only", k_hoh),
        ("Other / Natural", k_oth),
    ] {
        println!(
            "    {:30}: {:5.1}% ({cnt}/{lethal})",
            label,
            (cnt as f64) * 100.0 / lt_f
        );
    }
    println!(
        "  Hoarding (R81-99 rounds={late_rounds}): peak Blessing/round (0,1,2,3+)={peak_bless_hist:?} | avg peak combo={:.2}",
        (sum_u(|t| t.late_round_peak_combo_sum) as f64) / lr_f,
    );
    let hoh_hell = sum_u(|t| t.late_hoh_hell);
    let hoh_water = sum_u(|t| t.late_hoh_water);
    println!(
        "  Late-game HoH (R81-99): Hell={hoh_hell} vs Water={hoh_water} | BoardReroll accept={} free={} paid={}",
        sum_u(|t| t.late_board_accepts),
        sum_u(|t| t.late_board_free_rerolls),
        sum_u(|t| t.late_board_paid_rerolls),
    );
    let mut discards: Vec<(usize, usize)> = (0..NUM_CARD_TYPES)
        .filter_map(|i| {
            let c: usize = cleared.iter().map(|ep| ep.tac.discard_counts[i]).sum();
            (c > 0).then_some((i, c))
        })
        .collect();
    discards.sort_by_key(|x| std::cmp::Reverse(x.1));
    let top_discards: Vec<String> = discards
        .iter()
        .take(6)
        .map(|&(ti, c)| format!("{}={:.2}/run", card_type_name(data, ti), (c as f64) / nc))
        .collect();
    println!("  Discards top (all rounds): {}", top_discards.join(" | "));
}

fn fmt_hand(data: &GameData, st: &ChallengeState) -> String {
    let parts: Vec<String> = st
        .hand
        .iter()
        .map(|c| {
            let base = card_type_name(data, c.kind.type_index());
            if c.sealed { format!("{base}[S]") } else { base }
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_glasses(data: &GameData, st: &ChallengeState) -> String {
    let parts: Vec<String> = (0..3)
        .map(|s| {
            if !st.glass_intact[s] {
                return format!("{s}:BROKEN");
            }
            let d = data.drink(st.glass_drinks[s] as usize);
            let vis = if st.glass_opened[s] { "open" } else { "hid" };
            format!(
                "{s}:{}({:+})x{}({vis})",
                d.name, d.alcohol, st.glass_mult[s]
            )
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn fmt_action_name(data: &GameData, st: &ChallengeState, act: usize) -> String {
    match Action::from_index(act) {
        Some(Action::AcceptBoard) => "AcceptBoard".to_string(),
        Some(Action::RerollBoard) => {
            if st.free_changes_left > 0 {
                format!("RerollBoard(free={})", st.free_changes_left)
            } else {
                format!("RerollBoard(cost={})", st.current_board_reroll_cost(data))
            }
        }
        Some(Action::EndTrickPhase) => "EndTrickPhase".to_string(),
        Some(Action::UseDoubleFist) => "Use(Double-Fist)".to_string(),
        Some(Action::UseCoolOff) => "Use(Cool Off)".to_string(),
        Some(Action::UseBellOfConfusion) => "Use(Bell of Confusion)".to_string(),
        Some(Action::UseDoping) => "Use(Doping)".to_string(),
        Some(Action::UsePukeyKiss) => "Use(Pukey Kiss)".to_string(),
        Some(Action::UseResettingShot) => "Use(Resetting Shot)".to_string(),
        Some(Action::UseCheck(s)) => format!("Use(Check slot={s})"),
        Some(Action::UseDemonsBlessing(s)) => format!("Use(Demon's Blessing slot={s})"),
        Some(Action::UseBreakthrough(s)) => format!("Use(Breakthrough slot={s})"),
        Some(Action::UseHeavenOrHell { slot, want_hell }) => {
            format!(
                "Use(HoH slot={slot} want={})",
                if want_hell { "Hell" } else { "Water" }
            )
        }
        Some(Action::SelectGlass(s)) => {
            let d = data.drink(st.glass_drinks[s] as usize);
            let vis = if st.glass_opened[s] { "open" } else { "hid" };
            format!("SelectGlass({s}: {} x{}, {vis})", d.name, st.glass_mult[s])
        }
        Some(Action::DiscardCardType(k)) => {
            format!("Discard({})", card_type_name(data, k.type_index()))
        }
        Some(Action::AcceptFamRule) => {
            let names: Vec<_> = st
                .pending_fam_rules_slice()
                .iter()
                .map(|&r| data.fam_skills[r as usize].name.as_str())
                .collect();
            format!("AcceptFamRule({names:?})")
        }
        Some(Action::ChangeFamRule) => {
            let names: Vec<_> = st
                .pending_fam_rules_slice()
                .iter()
                .map(|&r| data.fam_skills[r as usize].name.as_str())
                .collect();
            format!(
                "ChangeFamRule({names:?}, cost={})",
                st.current_fam_change_cost()
            )
        }
        Some(Action::BuySoulOffer(k)) => {
            let name = st.shop_offers[k]
                .map(|idx| data.souls[idx].soul_id.as_str())
                .unwrap_or("None");
            format!("BuySoul({k}: {name})")
        }
        Some(Action::LeaveSoulShop) => "LeaveSoulShop".to_string(),
        None => format!("Unknown({act})"),
    }
}

fn print_trace_before(data: &GameData, st: &ChallengeState, act: usize) {
    let rules: Vec<&str> = st
        .active_fam_rules_vec()
        .into_iter()
        .map(|r| data.fam_skills[r].name.as_str())
        .collect();
    let extra = match st.phase {
        Phase::BoardReroll | Phase::TrickPhase | Phase::SelectGlass => {
            format!(" glasses={}", fmt_glasses(data, st))
        }
        _ => String::new(),
    };
    println!(
        "  R{:2} T{:2} [{:?}] lv={} pl={}/{} fam={}/{} lp={}/{} coins={} rules={rules:?} hand={}{extra} | -> {}",
        st.round,
        st.turn_in_round,
        st.phase,
        st.player_level,
        st.player_alcohol,
        st.player_alcohol_max,
        st.fam_alcohol,
        st.fam_alcohol_max,
        st.lp,
        st.max_lp,
        st.coins,
        fmt_hand(data, st),
        fmt_action_name(data, st, act),
    );
}

fn print_trace_after(
    st: &ChallengeState,
    res: &StepResult,
    pre_round: usize,
    pre_fam: i32,
    pre_pl: i32,
    was_cheer: bool,
) {
    if was_cheer || st.round != pre_round || res.player_busted || res.done {
        println!(
            "    => POST: fam={}/{} (d={:+}) pl={}/{} (d={:+}) lv={} lp={}/{} coins={} phase={:?} cleared={}",
            st.fam_alcohol,
            st.fam_alcohol_max,
            st.fam_alcohol - pre_fam,
            st.player_alcohol,
            st.player_alcohol_max,
            st.player_alcohol - pre_pl,
            st.player_level,
            st.lp,
            st.max_lp,
            st.coins,
            st.phase,
            res.cleared,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::belief::BoardBelief;
    use pukey_sim::state::{HandBuf, HandCard};

    #[test]
    fn is_better_eval_strict_lexicographic_and_empty_guard() {
        let base = EvalSummary {
            agent: "search-4".to_string(),
            episodes: 10,
            incomplete: 0,
            turn80_entries: 0,
            episodes_with_turn80: 0,
            mean_round: 90.0,
            median_round: 99.0,
            max_round: 99,
            clear_rate: 0.90,
            zero_death_rate: 0.60,
            mean_final_level: 19.0,
            mean_final_coins: 100.0,
            mean_lp_remaining: 2.0,
            mean_turns_per_round: 12.0,
            total_steps: 1000,
            wall_secs: 1.0,
        };
        let empty = EvalSummary {
            episodes: 0,
            clear_rate: 1.0,
            ..base.clone()
        };
        assert!(!is_better_eval(&empty, &base));
        assert!(is_better_eval(&base, &empty));

        // Higher clear_rate strictly beats higher zero_death_rate.
        let higher_clear = EvalSummary {
            clear_rate: 0.91,
            zero_death_rate: 0.0,
            ..base.clone()
        };
        assert!(is_better_eval(&higher_clear, &base));

        // Equal clear_rate -> higher zero_death_rate strictly beats higher mean_round.
        let higher_nd = EvalSummary {
            zero_death_rate: 0.61,
            mean_round: 50.0,
            ..base.clone()
        };
        assert!(is_better_eval(&higher_nd, &base));

        // Equal C and N -> higher mean_round wins.
        let higher_round = EvalSummary {
            mean_round: 91.0,
            mean_turns_per_round: 30.0,
            ..base.clone()
        };
        assert!(is_better_eval(&higher_round, &base));

        // Equal C, N, mean_round -> fewer turns/round wins.
        let faster = EvalSummary {
            mean_turns_per_round: 11.5,
            ..base.clone()
        };
        assert!(is_better_eval(&faster, &base));
        assert!(!is_better_eval(&base, &faster));

        // Exact tie is strictly false.
        assert!(!is_better_eval(&base, &base));

        // Sub-1e-9 differences remain strictly lexicographic.
        let slightly_worse_clear = EvalSummary {
            clear_rate: base.clear_rate - 5e-10,
            zero_death_rate: 1.0,
            ..base.clone()
        };
        assert!(!is_better_eval(&slightly_worse_clear, &base));
        let slightly_better_clear = EvalSummary {
            clear_rate: base.clear_rate + 5e-10,
            zero_death_rate: 0.0,
            ..base.clone()
        };
        assert!(is_better_eval(&slightly_better_clear, &base));
        let non_finite = EvalSummary {
            clear_rate: f64::NAN,
            ..base.clone()
        };
        assert!(!is_better_eval(&non_finite, &base));
        assert!(is_better_eval(&base, &non_finite));
        assert!(!is_better_eval(&non_finite, &empty));
        assert!(!is_better_eval(&empty, &non_finite));
        for inf_cand in [
            EvalSummary {
                clear_rate: f64::INFINITY,
                ..base.clone()
            },
            EvalSummary {
                zero_death_rate: f64::INFINITY,
                ..base.clone()
            },
            EvalSummary {
                mean_round: f64::INFINITY,
                ..base.clone()
            },
            EvalSummary {
                mean_turns_per_round: f64::NEG_INFINITY,
                ..base.clone()
            },
        ] {
            assert!(!is_better_eval(&inf_cand, &empty));
        }
    }

    #[test]
    fn cliff_eval_empty_and_terminal_snapshots_are_zeroed_and_finite() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);

        let empty_rand = eval_cliff_snapshots(&data, None, &[], AgentMode::Random, 42).unwrap();
        assert_eq!(empty_rand.agent, "random");
        assert_eq!(empty_rand.snapshots, 0);
        assert_eq!(empty_rand.rescue_clear_rate, 0.0);
        assert!(empty_rand.wall_secs.is_finite());

        let empty_pol =
            eval_cliff_snapshots(&data, Some(&net), &[], AgentMode::Policy, 42).unwrap();
        assert_eq!(empty_pol.snapshots, 0);

        let mut term = ChallengeState::new(&data, 1);
        term.phase = Phase::Terminal { cleared: false };
        let only_term = eval_cliff_snapshots(
            &data,
            Some(&net),
            &[term],
            AgentMode::Search(pukey_engine::search::MIN_SEARCH_SIMS),
            42,
        )
        .unwrap();
        assert_eq!(only_term.agent, "search-25");
        assert_eq!(only_term.snapshots, 0);

        let line = format_cliff_summary(&empty_rand);
        assert!(line.contains("n=0"));
        assert!(line.contains("inc=0"));
        assert!(line.contains("t80=0"));
        assert!(line.contains("cliff_clr="));
    }

    #[test]
    fn cliff_eval_policy_and_search_are_deterministic_and_bounded() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let snaps: Vec<ChallengeState> = (0..4)
            .map(|i| {
                let mut st = ChallengeState::new(&data, 100 + i as u64);
                st.lp = 0;
                st
            })
            .collect();

        let p1 = eval_cliff_snapshots(&data, Some(&net), &snaps, AgentMode::Policy, 12345).unwrap();
        let p2 = eval_cliff_snapshots(&data, Some(&net), &snaps, AgentMode::Policy, 12345).unwrap();
        assert_eq!(p1.snapshots, snaps.len());
        assert_eq!(p1.rescue_clear_rate, p2.rescue_clear_rate);
        assert_eq!(p1.clean_rescue_rate, p2.clean_rescue_rate);
        assert_eq!(p1.round_survival_rate, p2.round_survival_rate);
        assert_eq!(p1.mean_rounds_gained, p2.mean_rounds_gained);

        let s1 = eval_cliff_snapshots(
            &data,
            Some(&net),
            &snaps,
            AgentMode::Search(pukey_engine::search::MIN_SEARCH_SIMS),
            12345,
        )
        .unwrap();
        let s2 = eval_cliff_snapshots(
            &data,
            Some(&net),
            &snaps,
            AgentMode::Search(pukey_engine::search::MIN_SEARCH_SIMS),
            12345,
        )
        .unwrap();
        assert_eq!(s1.snapshots, snaps.len());
        assert_eq!(s1.rescue_clear_rate, s2.rescue_clear_rate);
        assert_eq!(s1.clean_rescue_rate, s2.clean_rescue_rate);
        assert_eq!(s1.round_survival_rate, s2.round_survival_rate);
        assert!(s1.clean_rescue_rate <= s1.rescue_clear_rate);
    }

    #[test]
    fn cliff_eval_round_survival_distinguishes_start_round_clear_vs_bust() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;

        let mut snap_clear = ChallengeState::new(&data, 7);
        snap_clear.phase = Phase::SelectGlass;
        snap_clear.hand = HandBuf::new();
        snap_clear.glass_drinks = [hell, hell, hell];
        snap_clear.glass_intact = [true; 3];
        snap_clear.glass_opened = [true; 3];
        snap_clear.belief = BoardBelief::from_dealt([hell, hell, hell]);
        snap_clear.fam_alcohol = snap_clear.fam_alcohol_max - 1;
        snap_clear.player_alcohol = 0;
        snap_clear.player_alcohol_max = 10_000;
        snap_clear.lp = 0;

        let mut snap_bust = ChallengeState::new(&data, 8);
        snap_bust.phase = Phase::SelectGlass;
        snap_bust.hand = HandBuf::new();
        snap_bust.glass_drinks = [hell, hell, hell];
        snap_bust.glass_intact = [true; 3];
        snap_bust.glass_opened = [true; 3];
        snap_bust.belief = BoardBelief::from_dealt([hell, hell, hell]);
        snap_bust.fam_alcohol = 0;
        snap_bust.fam_alcohol_max = 10_000;
        snap_bust.player_alcohol = snap_bust.player_alcohol_max - 1;
        snap_bust.lp = 1;

        let clear_only = eval_cliff_snapshots(
            &data,
            None,
            std::slice::from_ref(&snap_clear),
            AgentMode::Random,
            77,
        )
        .unwrap();
        assert_eq!(clear_only.snapshots, 1);
        assert_eq!(clear_only.round_survival_rate, 1.0);
        assert!(clear_only.mean_rounds_gained >= 1.0);

        let bust_only = eval_cliff_snapshots(
            &data,
            None,
            std::slice::from_ref(&snap_bust),
            AgentMode::Random,
            77,
        )
        .unwrap();
        assert_eq!(bust_only.snapshots, 1);
        assert_eq!(bust_only.round_survival_rate, 0.0);

        let mixed =
            eval_cliff_snapshots(&data, None, &[snap_clear, snap_bust], AgentMode::Random, 77)
                .unwrap();
        assert_eq!(mixed.snapshots, 2);
        assert!((mixed.round_survival_rate - 0.5).abs() < 1e-12);
    }

    #[test]
    fn turn80_is_tracked_as_telemetry_without_stopping_or_dropping_denominator() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);

        let mut st_79 = ChallengeState::new(&data, 20);
        st_79.phase = Phase::DiscardExcess;
        st_79.turn_in_round = 79;
        st_79.hand_limit = 2;
        st_79.hand = HandBuf::from_slice(
            &[HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            }; 3],
        );
        let mut st_80 = ChallengeState::new(&data, 21);
        st_80.turn_in_round = 80;

        for mode in [
            AgentMode::Random,
            AgentMode::Policy,
            AgentMode::Search(pukey_engine::search::DEFAULT_SEARCH_SIMS),
        ] {
            let s =
                eval_cliff_snapshots(&data, Some(&net), &[st_79.clone(), st_80.clone()], mode, 11)
                    .unwrap();
            assert_eq!(s.snapshots, 2, "turn>=80 must remain inside denominator");
            assert_eq!(s.incomplete, 0);
            assert!(
                s.turn80_entries >= 2,
                "expected turn80_entries >= 2, got {}",
                s.turn80_entries
            );
            assert!(format_cliff_summary(&s).contains("inc=0"));
        }
    }

    #[test]
    fn eval_greedy_policy_batched_matches_unbatched_and_traced() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu_net = cpu_net_from_model(&net);
        let mut ev = WaveEvaluator::Cpu(&cpu_net);
        let (batched8, b8_diags) =
            eval_greedy_policy_with_evaluator(&data, &mut ev, 8, 777, None).unwrap();
        let (unbatched7, u7_diags) =
            eval_greedy_policy_with_evaluator(&data, &mut ev, 7, 777, None).unwrap();
        let (traced, _) =
            eval_greedy_policy_with_evaluator(&data, &mut ev, 1, 777, Some(999)).unwrap();
        let (single0, s0_diags) =
            eval_greedy_policy_with_evaluator(&data, &mut ev, 1, 777, None).unwrap();
        assert_eq!(batched8.episodes, 8);
        assert_eq!(unbatched7.episodes, 7);
        for d7 in &u7_diags {
            let d8 = b8_diags
                .iter()
                .find(|d| d.seed == d7.seed)
                .expect("matching seed in batched8");
            assert_eq!(d8.coins, d7.coins);
            assert_eq!(d8.lp, d7.lp);
        }
        assert_eq!(traced.episodes, single0.episodes);
        assert_eq!(traced.clear_rate, single0.clear_rate);
        assert_eq!(traced.mean_round, single0.mean_round);
        assert_eq!(b8_diags[0].coins, s0_diags[0].coins);
        assert_eq!(b8_diags[0].lp, s0_diags[0].lp);
    }

    #[test]
    fn select_policy_action_forces_sole_equiv_class_on_zero_info_check_board() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 3);
        st.phase = Phase::TrickPhase;
        st.active_fam_rules = 0;
        st.player_alcohol = 6;
        st.player_alcohol_max = 100;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.glass_drinks = [d10, d10, d10];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1, 1, 1];
        st.belief = BoardBelief::from_dealt([d10, d10, d10]);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_CHECK as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        let end_act = Action::EndTrickPhase.to_index();
        assert!(mask[end_act]);
        assert!(mask[9] && mask[10] && mask[11]);

        let mut lp = [-1.0e9f32; NUM_ACTIONS];
        lp[end_act] = 0.1f32.ln();
        lp[9] = 0.3f32.ln();
        lp[10] = 0.3f32.ln();
        lp[11] = 0.3f32.ln();
        assert_eq!(select_policy_action(&data, &st, &lp, &mask), end_act);
    }

    #[test]
    fn incomplete_episode_excluded_from_cleared_and_death_diagnostics_but_kept_in_denominator() {
        let data = GameData::load_default().unwrap();
        let make_out = |ep_idx: usize, cleared: bool, incomplete: bool, round: usize| {
            let mut st = ChallengeState::new(&data, 50 + ep_idx as u64);
            st.round = round;
            let diag = EpTracker::default().into_diag(
                &data,
                &st,
                50 + ep_idx as u64,
                cleared,
                incomplete,
                round,
            );
            EvalEpOut {
                ep_idx,
                round,
                cleared,
                incomplete,
                turn80_entries: 0,
                hit_turn80: false,
                coins: st.coins,
                lp: st.lp,
                level: st.player_level,
                total_busts: st.total_busts,
                steps: 10,
                turns: 2,
                diag,
            }
        };
        let outs = vec![
            make_out(0, true, false, 99),
            make_out(1, false, false, 15),
            make_out(2, false, true, 12),
        ];
        let (summary, diags) = finalize_eval_outputs("search-1", outs, 0.1);
        assert_eq!(summary.episodes, 3);
        assert_eq!(summary.incomplete, 1);
        assert!((summary.clear_rate - (1.0 / 3.0)).abs() < 1e-12);
        assert_eq!(
            diags.iter().filter(|d| d.cleared && !d.incomplete).count(),
            1
        );
        assert_eq!(
            diags
                .iter()
                .filter(|d| !d.incomplete && d.failure.is_some())
                .count(),
            1
        );
        assert_eq!(
            diags
                .iter()
                .filter(|d| d.incomplete && !d.cleared && d.failure.is_none())
                .count(),
            1
        );
    }

    #[test]
    fn eval_near_u64_max_seed_wraps_without_overflow() {
        let data = GameData::load_default().unwrap();
        let rand_sum =
            eval_agent(&data, AgentMode::Random, None, 2, u64::MAX, false, None).unwrap();
        assert_eq!(rand_sum.episodes, 2);

        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        let cpu_net = cpu_net_from_model(&net);
        let mut ev = WaveEvaluator::Cpu(&cpu_net);
        let (pol_sum, _) =
            eval_greedy_policy_with_evaluator(&data, &mut ev, 2, u64::MAX, None).unwrap();
        assert_eq!(pol_sum.episodes, 2);
        let (srch_sum, _) = eval_search_with_evaluator(
            &data,
            &mut ev,
            2,
            pukey_engine::search::MIN_SEARCH_SIMS,
            u64::MAX,
            None,
        )
        .unwrap();
        assert_eq!(srch_sum.episodes, 2);
    }

    #[test]
    fn cliff_jsonl_single_intact_glass_trick_phase_never_exposes_double_fist() {
        let data = GameData::load_default().unwrap();
        let dir = std::env::temp_dir().join(format!(
            "pukey_cliff_df_single_glass_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("df_single.jsonl");

        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::TrickPhase;
        st.glass_intact = [true, false, false];
        st.player_alcohol = 2;
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        let line = serde_json::to_string(&st).unwrap();
        std::fs::write(&path, format!("{line}\n")).unwrap();

        let loaded = crate::snapshot_bank::load_cliff_bench_jsonl(&path, &data).unwrap();
        assert_eq!(loaded.len(), 1);
        let mut mask = [false; NUM_ACTIONS];
        loaded[0].legal_action_mask(&data, &mut mask);
        assert!(!mask[Action::UseDoubleFist.to_index()]);

        let summary = eval_cliff_snapshots(&data, None, &loaded, AgentMode::Random, 1).unwrap();
        assert_eq!(summary.snapshots, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_policy_action_rejects_zero_info_check_on_multi_action_board() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 3);
        st.phase = Phase::TrickPhase;
        st.active_fam_rules = 0;
        st.player_alcohol = 10;
        st.player_alcohol_max = 100;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.glass_drinks = [d10, d10, d10];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1, 1, 1];
        st.belief = BoardBelief::from_dealt([d10, d10, d10]);
        assert!(!pukey_engine::search::fam_limit_in_round_table(&data, &st));
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        let check0 = Action::UseCheck(0).to_index();
        assert!(mask[check0]);
        assert!(mask[Action::UseCoolOff.to_index()]);
        assert!(mask[Action::EndTrickPhase.to_index()]);
        assert!(pukey_engine::search::is_zero_info_check(&data, &st, check0));
        assert!(sole_equiv_class_action(&data, &st, &mask).is_none());

        let mut lp = [-5.0f32; NUM_ACTIONS];
        lp[check0] = 0.0;
        lp[Action::UseCoolOff.to_index()] = -1.0;
        lp[Action::EndTrickPhase.to_index()] = -2.0;

        let chosen = select_policy_action(&data, &st, &lp, &mask);
        assert!(
            !pukey_engine::search::is_zero_info_check(&data, &st, chosen),
            "select_policy_action picked zero-info Check action {chosen}"
        );
        assert_eq!(chosen, Action::UseCoolOff.to_index());
    }

    #[test]
    fn incomplete_summary_with_higher_score_rejected_by_validity_and_ranking() {
        let base = EvalSummary {
            agent: "search-32".to_string(),
            episodes: 10,
            incomplete: 0,
            turn80_entries: 0,
            episodes_with_turn80: 0,
            mean_round: 50.0,
            median_round: 50.0,
            max_round: 99,
            clear_rate: 0.5,
            zero_death_rate: 0.2,
            mean_final_level: 10.0,
            mean_final_coins: 100.0,
            mean_lp_remaining: 1.0,
            mean_turns_per_round: 10.0,
            total_steps: 500,
            wall_secs: 1.0,
        };
        let inc_higher = EvalSummary {
            incomplete: 1,
            clear_rate: 0.9,
            zero_death_rate: 0.9,
            mean_round: 99.0,
            ..base.clone()
        };
        assert!(!is_valid_eval(&inc_higher));
        assert!(!is_better_eval(&inc_higher, &base));
        assert!(is_better_eval(&base, &inc_higher));
    }

    #[test]
    fn eval_cliff_and_diagnose_reject_non_finite_finite_weight_models() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        {
            let mut vars_a = net.actor_vs.variables_.lock().unwrap();
            let mut vars_c = net.critic_vs.variables_.lock().unwrap();
            tch::no_grad(|| {
                for var in vars_a
                    .named_variables
                    .values_mut()
                    .chain(vars_c.named_variables.values_mut())
                {
                    let _ = var.fill_(0.0);
                }
                let b = vars_a.named_variables.get_mut("actor.board.bias").unwrap();
                let _ = b.narrow(0, 0, 1).fill_(f32::MAX as f64);
                let _ = b.narrow(0, 1, 1).fill_(-(f32::MAX as f64));
            });
        }
        assert!(net.check_finite().is_ok());
        let cpu = cpu_net_from_model(&net);
        let mut ev = WaveEvaluator::Cpu(&cpu);
        let snap = ChallengeState::new(&data, 1);

        assert!(eval_greedy_policy_with_evaluator(&data, &mut ev, 1, 1, None).is_err());
        assert!(
            eval_search_with_evaluator(
                &data,
                &mut ev,
                1,
                pukey_engine::search::MIN_SEARCH_SIMS,
                1,
                None
            )
            .is_err()
        );
        assert!(
            eval_search_with_evaluator(
                &data,
                &mut ev,
                1,
                pukey_engine::search::MIN_SEARCH_SIMS,
                1,
                Some(1)
            )
            .is_err()
        );
        assert!(
            eval_cliff_with_evaluator(
                &data,
                Some(&mut ev),
                std::slice::from_ref(&snap),
                AgentMode::Policy,
                1
            )
            .is_err()
        );
        assert!(
            eval_cliff_with_evaluator(
                &data,
                Some(&mut ev),
                std::slice::from_ref(&snap),
                AgentMode::Search(pukey_engine::search::MIN_SEARCH_SIMS),
                1
            )
            .is_err()
        );
        assert!(
            diagnose_model(&data, &net, 1, 0, pukey_engine::search::MIN_SEARCH_SIMS, 1).is_err()
        );
        assert!(
            diagnose_model(&data, &net, 0, 1, pukey_engine::search::MIN_SEARCH_SIMS, 1).is_err()
        );

        // Finite-weight Critic overflow model must also be rejected across search, cliff, and diagnose.
        let ov_net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        {
            let mut vars_c = ov_net.critic_vs.variables_.lock().unwrap();
            tch::no_grad(|| {
                for var in vars_c.named_variables.values_mut() {
                    let _ = var.fill_(0.0);
                }
                let _ = vars_c
                    .named_variables
                    .get_mut("critic.trunk.final_ln.bias")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .fill_(2.0);
                let _ = vars_c
                    .named_variables
                    .get_mut("critic.head_fc1.weight")
                    .unwrap()
                    .narrow(0, 0, 1)
                    .narrow(1, 0, 1)
                    .fill_(f32::MAX as f64);
            });
        }
        assert!(ov_net.check_finite().is_ok());
        let ov_cpu = cpu_net_from_model(&ov_net);
        let mut ov_ev = WaveEvaluator::Cpu(&ov_cpu);
        assert!(
            eval_search_with_evaluator(
                &data,
                &mut ov_ev,
                1,
                pukey_engine::search::MIN_SEARCH_SIMS,
                1,
                None
            )
            .is_err()
        );
        assert!(
            eval_search_with_evaluator(
                &data,
                &mut ov_ev,
                1,
                pukey_engine::search::MIN_SEARCH_SIMS,
                1,
                Some(1)
            )
            .is_err()
        );
        assert!(
            eval_cliff_with_evaluator(
                &data,
                Some(&mut ov_ev),
                std::slice::from_ref(&snap),
                AgentMode::Search(pukey_engine::search::MIN_SEARCH_SIMS),
                1
            )
            .is_err()
        );
        assert!(
            diagnose_model(
                &data,
                &ov_net,
                1,
                0,
                pukey_engine::search::MIN_SEARCH_SIMS,
                1
            )
            .is_err()
        );
        assert!(
            diagnose_model(
                &data,
                &ov_net,
                0,
                1,
                pukey_engine::search::MIN_SEARCH_SIMS,
                1
            )
            .is_err()
        );
    }

    #[test]
    fn accumulate_calib_trace_matches_shared_mc_targets_and_diagnose_smokes() {
        let data = GameData::load_default().unwrap();
        let mut trace = Vec::with_capacity(98);
        let mut events = Vec::with_capacity(98);
        for i in 0..98 {
            let ev = McStepEvent::from_step(
                0,
                true,
                &StepResult {
                    round_cleared: true,
                    round_advanced: i < 97,
                    player_busted: false,
                    done: i == 97,
                    cleared: i == 97,
                    round_reached: i + 1,
                    reward: 0.0,
                },
            );
            events.push(ev);
            trace.push(CalibStep {
                round: i + 1,
                pre_lp: 1,
                pred: Val5::ZERO,
                event: ev,
            });
        }
        let mut bins: [CalibAgg; 9] = std::array::from_fn(|_| CalibAgg::default());
        accumulate_calib_trace(&trace, true, 0, &mut bins);
        let mut res_obs = vec![crate::train::ReservoirObs {
            step_idx: 0,
            weight: 1.0,
            obs: [0.0; OBS_DIM],
        }];
        let mut mc_out = Vec::new();
        crate::train::compute_episode_mc_targets(&events, &mut res_obs, true, 0, &mut mc_out);
        assert_eq!(bins[8].n, 98);
        assert_eq!(mc_out.len(), 1);
        assert_eq!(mc_out[0].y_r, (98.0f64 / 99.0) as f32);
        // Sum of remaining rounds 1..=98 is 98*99/2 = 4851.
        assert!((bins[8].sum_yr - 4851.0).abs() < 1e-9);

        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::TEST_SMALL_ARCH);
        diagnose_model(&data, &net, 1, 1, pukey_engine::search::MIN_SEARCH_SIMS, 42).unwrap();
    }
}
