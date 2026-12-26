use anyhow::Result;
use pukey_sim::action::CardKind;
use pukey_sim::data::{NUM_ACTIVE_TRICKS, NUM_DRINKS, NUM_FAM_SKILLS, SoulCategory};
use pukey_sim::state::{
    FAM_ARMAGEDDON, FAM_ASTAQUILA, FAM_DOUBLE, FAM_HELLSPIRYTUS, FAM_TRIPLE,
    TRICK_BELL_OF_CONFUSION, TRICK_BREAKTHROUGH, TRICK_CHECK, TRICK_COOL_OFF,
    TRICK_DEMONS_BLESSING, TRICK_DOPING, TRICK_DOUBLE_FIST, TRICK_HEAVEN_OR_HELL, TRICK_PUKEY_KISS,
    TRICK_RESETTING_SHOT,
};
use pukey_sim::{
    Action, ChallengeState, GameData, NUM_ACTIONS, NUM_CARD_TYPES, OBS_DIM, Phase,
    ROUND_TURN_GAMMA, Rng, StepResult,
};
use rayon::prelude::*;
use serde::Serialize;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tch::Device;

use pukey_engine::search::{
    LeafCache, select_action_for_distill_cached, select_best_action_cached,
};

use crate::gpu_eval::{CaptureMode, EvalBackend, GpuEvalServer, MAX_GPU_BATCH};
use crate::mcts::select_action_mcts;
use crate::model::{PolicyValueNet, cpu_net_from_model, select_greedy_action};

/// Outer rollout guard stopping on entering `turn_in_round >= 80` without mutating
/// `pukey-sim`'s pure Ver.1.0.2 state or fabricating defeat outcomes.
pub(crate) const MAX_ROLLOUT_TURNS_PER_ROUND: u16 = 80;

#[inline]
pub(crate) fn is_rollout_stalled(st: &ChallengeState) -> bool {
    !st.is_terminal() && st.turn_in_round >= MAX_ROLLOUT_TURNS_PER_ROUND
}

#[inline]
pub(crate) fn is_rollout_stopped(st: &ChallengeState) -> bool {
    st.is_terminal() || st.turn_in_round >= MAX_ROLLOUT_TURNS_PER_ROUND
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalSummary {
    pub agent: String,
    pub episodes: usize,
    #[serde(default)]
    pub stalled: usize,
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

/// Primary checkpoint ranking rule: maximizes 99-round clear rate with a secondary
/// cleanliness bonus for zero-death runs, breaking ties on `mean_round` then `mean_lp`.
/// Zero-completed (all-stalled or empty) evaluations never beat a valid checkpoint.
pub fn is_better_eval(cand: &EvalSummary, best: &EvalSummary) -> bool {
    if cand.episodes == 0 {
        return false;
    }
    if best.episodes == 0 {
        return true;
    }
    let eps = 1e-9;
    let sc_c = cand.clear_rate + 0.15 * cand.zero_death_rate;
    let sc_b = best.clear_rate + 0.15 * best.zero_death_rate;
    if sc_c > sc_b + eps {
        return true;
    }
    if (sc_c - sc_b).abs() <= eps {
        if cand.mean_round > best.mean_round + eps {
            return true;
        }
        if (cand.mean_round - best.mean_round).abs() <= eps {
            return cand.mean_lp_remaining >= best.mean_lp_remaining;
        }
    }
    false
}

#[derive(Debug, Clone, Copy)]
pub enum AgentMode {
    Random,
    Policy,
    Search,
    Mcts(usize),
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

    // Mutually exclusive R81-R99 lethal-turn recipes
    pub kill_hoh_bless_bell: usize,
    pub kill_bless_bell: usize,
    pub kill_hoh_bless: usize,
    pub kill_bless_only: usize,
    pub kill_bell_only: usize,
    pub kill_hoh_only: usize,
    pub kill_other_or_natural: usize,

    // Overlapping lethal-turn modifiers
    pub kill_multi_bless: usize,
    pub kill_same_slot_multi_bless: usize,
    pub kill_with_fam_mult_rule: usize,
    pub kill_with_breakthrough: usize,
    pub kill_with_double_fist: usize,

    // Multi-turn setup, card hoarding & intentional drinking (R81-R99)
    pub late_round_peak_bless_hist: [usize; 4],
    pub late_round_peak_combo_sum: usize,
    pub late_lethal_card_sum: [usize; NUM_ACTIVE_TRICKS],
    pub late_nonlethal_card_sum: [usize; NUM_ACTIVE_TRICKS],
    pub late_player_all_drank: [usize; NUM_DRINKS],
    pub late_player_known_drank: [usize; NUM_DRINKS],

    // Late-game trick usage & effective-rank discipline (R81-R99)
    pub late_trick_uses: [usize; NUM_ACTIVE_TRICKS],
    pub late_trick_eff_lvl_sum: [usize; NUM_ACTIVE_TRICKS],
    pub late_trick_lv4_uses: [usize; NUM_ACTIVE_TRICKS],
    pub late_trick_pl_alc_sum: [i64; NUM_ACTIVE_TRICKS],
    pub late_hoh_hell: usize,
    pub late_hoh_water: usize,

    // Discards, board rerolls & Fam rule accept/reroll
    pub discard_counts: [usize; NUM_CARD_TYPES],
    pub late_board_accepts: usize,
    pub late_board_free_rerolls: usize,
    pub late_board_paid_rerolls: usize,
    pub fam_rule_accepted: [usize; NUM_FAM_SKILLS],
    pub fam_rule_rerolled: [usize; NUM_FAM_SKILLS],
}

#[derive(Debug, Clone)]
pub struct EpisodeDiag {
    pub seed: u64,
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

        if will_cheer(st, act) {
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
        res: &StepResult,
    ) -> EpisodeDiag {
        let rank_sum: usize = st.skill_ranks.iter().map(|&r| r as usize).sum();
        let sp = st.unlocked_special_drink_count(data);
        EpisodeDiag {
            seed,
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
            failure: (!res.cleared).then(|| FailureRecord {
                seed,
                round: res.round_reached,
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

fn will_cheer(st: &ChallengeState, act: usize) -> bool {
    match (st.phase, Action::from_index(act)) {
        (Phase::TrickPhase, Some(Action::UseBreakthrough(_))) => true,
        (Phase::SelectGlass, Some(Action::SelectGlass(_))) => st.double_fist_remaining != 2,
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum EpOutcome {
    Completed(StepResult),
    Stalled,
}

struct EvalEp {
    ep_idx: usize,
    st: ChallengeState,
    tracker: EpTracker,
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    turns: usize,
    steps: usize,
    outcome: Option<EpOutcome>,
}

struct EvalEpOut {
    ep_idx: usize,
    round: usize,
    cleared: bool,
    coins: i32,
    lp: i32,
    level: usize,
    total_busts: u16,
    steps: usize,
    turns: usize,
    diag: EpisodeDiag,
}

#[inline]
fn fast_forward_eval_ep(data: &GameData, ep: &mut EvalEp) {
    if ep.outcome.is_some() {
        return;
    }
    loop {
        if is_rollout_stalled(&ep.st) {
            ep.outcome = Some(EpOutcome::Stalled);
            return;
        }
        ep.st.legal_action_mask(data, &mut ep.mask);
        let mut legal_cnt = 0usize;
        let mut single_act = 0usize;
        for (a, &ok) in ep.mask.iter().enumerate() {
            if ok {
                single_act = a;
                legal_cnt += 1;
                if legal_cnt > 1 {
                    break;
                }
            }
        }
        if legal_cnt > 1 {
            ep.st.write_obs(data, &mut ep.obs);
            return;
        }
        if will_cheer(&ep.st, single_act) {
            ep.turns += 1;
        }
        ep.tracker.observe_action(data, &ep.st, single_act);
        let res = ep.st.step(data, single_act);
        ep.tracker.observe_step(data, &ep.st, &res);
        ep.steps += 1;
        if res.done {
            ep.outcome = Some(EpOutcome::Completed(res));
            return;
        }
        if is_rollout_stalled(&ep.st) {
            ep.outcome = Some(EpOutcome::Stalled);
            return;
        }
    }
}

fn finalize_eval_outputs(
    mut outs: Vec<EvalEpOut>,
    stalled: usize,
    wall_secs: f64,
) -> (EvalSummary, Vec<EpisodeDiag>) {
    outs.sort_unstable_by_key(|r| r.ep_idx);
    let n = outs.len();
    let mut final_coins = Vec::with_capacity(n);
    let mut final_lp = Vec::with_capacity(n);
    let mut final_levels = Vec::with_capacity(n);
    let mut total_busts = Vec::with_capacity(n);
    let mut cleared = Vec::with_capacity(n);
    let mut rounds = Vec::with_capacity(n);
    let mut diags = Vec::with_capacity(n);
    let mut total_steps = 0usize;
    let mut total_turns = 0usize;

    for r in outs {
        total_steps += r.steps;
        total_turns += r.turns;
        rounds.push(r.round);
        cleared.push(r.cleared);
        final_coins.push(r.coins);
        final_lp.push(r.lp);
        final_levels.push(r.level);
        total_busts.push(r.total_busts);
        diags.push(r.diag);
    }

    let summary = summarize(
        "policy",
        &rounds,
        &cleared,
        &final_coins,
        &final_lp,
        &final_levels,
        &total_busts,
        stalled,
        total_turns,
        total_steps,
        wall_secs,
    );
    (summary, diags)
}

/// Synchronous main-thread lockstep GPU greedy policy evaluator writing observations directly into
/// `GpuEvalServer` pinned staging buffers with zero queues, mutexes, or worker thread wakeups.
pub fn eval_greedy_policy_gpu(
    data: &GameData,
    server: &mut GpuEvalServer,
    episodes: usize,
    base_seed: u64,
    trace_from_round: Option<usize>,
) -> (EvalSummary, Vec<EpisodeDiag>) {
    let start = Instant::now();
    if episodes == 0 {
        return finalize_eval_outputs(Vec::new(), 0, start.elapsed().as_secs_f64());
    }
    if trace_from_round.is_some() {
        let mut outs = Vec::with_capacity(episodes);
        let mut stalled = 0usize;
        for e in 0..episodes {
            let seed = base_seed + e as u64;
            let mut st = ChallengeState::new(data, seed);
            let mut mask = [false; NUM_ACTIONS];
            let mut tracker = EpTracker::default();
            let mut steps = 0usize;
            let mut turns = 0usize;
            let mut res = StepResult {
                reward: 0.0,
                done: false,
                cleared: false,
                round_reached: 1,
                round_advanced: false,
                round_cleared: false,
                player_busted: false,
            };
            while !is_rollout_stopped(&st) {
                st.legal_action_mask(data, &mut mask);
                {
                    let (o, m) = server.stage_inputs_mut(1);
                    st.write_obs(data, o);
                    m.copy_from_slice(&mask);
                }
                let lp = server.run_actor_staged(1);
                let act = select_greedy_action(&st, lp, &mask);
                let do_trace = e == 0 && trace_from_round.is_some_and(|r| st.round >= r);
                let (pre_round, pre_fam, pre_pl, pre_cheer) = if do_trace {
                    print_trace_before(data, &st, act);
                    (
                        st.round,
                        st.fam_alcohol,
                        st.player_alcohol,
                        will_cheer(&st, act),
                    )
                } else {
                    (0, 0, 0, false)
                };
                if will_cheer(&st, act) {
                    turns += 1;
                }
                tracker.observe_action(data, &st, act);
                res = st.step(data, act);
                tracker.observe_step(data, &st, &res);
                if do_trace {
                    print_trace_after(&st, &res, pre_round, pre_fam, pre_pl, pre_cheer);
                }
                steps += 1;
            }
            if st.is_terminal() {
                outs.push(EvalEpOut {
                    ep_idx: e,
                    round: res.round_reached,
                    cleared: res.cleared,
                    coins: st.coins,
                    lp: st.lp,
                    level: st.player_level,
                    total_busts: st.total_busts,
                    steps,
                    turns,
                    diag: tracker.into_diag(data, &st, seed, &res),
                });
            } else {
                stalled += 1;
            }
        }
        return finalize_eval_outputs(outs, stalled, start.elapsed().as_secs_f64());
    }

    let slot_cap = episodes.min(MAX_GPU_BATCH);
    let mut active: Vec<EvalEp> = Vec::with_capacity(slot_cap);
    let mut done_out: Vec<EvalEpOut> = Vec::with_capacity(episodes);
    let mut stalled = 0usize;
    let mut next_ep = 0usize;

    let refill_and_prep = |eps: &mut Vec<EvalEp>,
                           done: &mut Vec<EvalEpOut>,
                           stalled_cnt: &mut usize,
                           next: &mut usize| {
        while eps.len() < slot_cap && *next < episodes {
            let idx = *next;
            *next += 1;
            let mut ep = EvalEp {
                ep_idx: idx,
                st: ChallengeState::new(data, base_seed + idx as u64),
                tracker: EpTracker::default(),
                obs: [0.0; OBS_DIM],
                mask: [false; NUM_ACTIONS],
                turns: 0,
                steps: 0,
                outcome: None,
            };
            fast_forward_eval_ep(data, &mut ep);
            match ep.outcome {
                Some(EpOutcome::Completed(res)) => {
                    done.push(EvalEpOut {
                        ep_idx: idx,
                        round: res.round_reached,
                        cleared: res.cleared,
                        coins: ep.st.coins,
                        lp: ep.st.lp,
                        level: ep.st.player_level,
                        total_busts: ep.st.total_busts,
                        steps: ep.steps,
                        turns: ep.turns,
                        diag: ep
                            .tracker
                            .into_diag(data, &ep.st, base_seed + idx as u64, &res),
                    });
                }
                Some(EpOutcome::Stalled) => {
                    *stalled_cnt += 1;
                }
                None => eps.push(ep),
            }
        }
    };
    let sweep_done = |eps: &mut Vec<EvalEp>,
                      done: &mut Vec<EvalEpOut>,
                      stalled_cnt: &mut usize|
     -> bool {
        let mut any = false;
        let mut i = 0usize;
        while i < eps.len() {
            if eps[i].outcome.is_some() {
                any = true;
                let ep = eps.swap_remove(i);
                match ep.outcome.unwrap() {
                    EpOutcome::Completed(res) => {
                        let idx = ep.ep_idx;
                        done.push(EvalEpOut {
                            ep_idx: idx,
                            round: res.round_reached,
                            cleared: res.cleared,
                            coins: ep.st.coins,
                            lp: ep.st.lp,
                            level: ep.st.player_level,
                            total_busts: ep.st.total_busts,
                            steps: ep.steps,
                            turns: ep.turns,
                            diag: ep
                                .tracker
                                .into_diag(data, &ep.st, base_seed + idx as u64, &res),
                        });
                    }
                    EpOutcome::Stalled => {
                        *stalled_cnt += 1;
                    }
                }
            } else {
                i += 1;
            }
        }
        any
    };

    // Initial refill + fast-forward + obs preparation (parallelized for large initial batch).
    while active.len() < slot_cap && next_ep < episodes {
        let idx = next_ep;
        next_ep += 1;
        active.push(EvalEp {
            ep_idx: idx,
            st: ChallengeState::new(data, base_seed + idx as u64),
            tracker: EpTracker::default(),
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            turns: 0,
            steps: 0,
            outcome: None,
        });
    }
    active
        .par_iter_mut()
        .with_min_len(64)
        .for_each(|ep| fast_forward_eval_ep(data, ep));
    if sweep_done(&mut active, &mut done_out, &mut stalled) {
        refill_and_prep(&mut active, &mut done_out, &mut stalled, &mut next_ep);
    }

    // Main lockstep loop: 1 single-CCD Rayon pass per round (step + fast-forward + write_obs).
    while !active.is_empty() {
        let n = active.len();
        {
            let (obs_dst, mask_dst) = server.stage_inputs_mut(n);
            if n >= 64 {
                active
                    .par_iter()
                    .zip(obs_dst.par_chunks_mut(OBS_DIM))
                    .zip(mask_dst.par_chunks_mut(NUM_ACTIONS))
                    .with_min_len(32)
                    .for_each(|((ep, o), m)| {
                        o.copy_from_slice(&ep.obs);
                        m.copy_from_slice(&ep.mask);
                    });
            } else {
                for (row, ep) in active.iter().enumerate() {
                    obs_dst[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                    mask_dst[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
                }
            }
        }
        let lp_src = server.run_actor_staged(n);
        let step_and_prep = |ep: &mut EvalEp, lp: &[f32]| {
            let act = select_greedy_action(&ep.st, lp, &ep.mask);
            if will_cheer(&ep.st, act) {
                ep.turns += 1;
            }
            ep.tracker.observe_action(data, &ep.st, act);
            let res = ep.st.step(data, act);
            ep.tracker.observe_step(data, &ep.st, &res);
            ep.steps += 1;
            if res.done {
                ep.outcome = Some(EpOutcome::Completed(res));
            } else if is_rollout_stalled(&ep.st) {
                ep.outcome = Some(EpOutcome::Stalled);
            } else {
                fast_forward_eval_ep(data, ep);
            }
        };
        if n >= 64 {
            active
                .par_iter_mut()
                .zip(lp_src.par_chunks(NUM_ACTIONS))
                .with_min_len(32)
                .for_each(|(ep, lp)| step_and_prep(ep, lp));
        } else {
            for (row, ep) in active.iter_mut().enumerate() {
                step_and_prep(ep, &lp_src[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]);
            }
        }
        if sweep_done(&mut active, &mut done_out, &mut stalled) {
            refill_and_prep(&mut active, &mut done_out, &mut stalled, &mut next_ep);
        }
    }

    finalize_eval_outputs(done_out, stalled, start.elapsed().as_secs_f64())
}

pub fn eval_greedy_policy(
    data: &GameData,
    backend: EvalBackend<'_>,
    episodes: usize,
    base_seed: u64,
    trace_from_round: Option<usize>,
) -> (EvalSummary, Vec<EpisodeDiag>) {
    let start = Instant::now();
    if episodes >= 8 && trace_from_round.is_none() {
        // Dynamic-refill worker-local batching for CPU/MPS evaluation.
        let n_workers = rayon::current_num_threads()
            .min(episodes.div_ceil(8))
            .max(1);
        let slot_cap = episodes.div_ceil(n_workers).clamp(8, 32);
        let next_ep = AtomicUsize::new(0);
        let run_worker = || -> (Vec<EvalEpOut>, usize) {
            let mut active: Vec<EvalEp> = Vec::with_capacity(slot_cap);
            let mut done_out: Vec<EvalEpOut> = Vec::new();
            let mut stalled_cnt = 0usize;
            let mut obs_buf = vec![0.0f32; slot_cap * OBS_DIM];
            let mut mask_buf = vec![false; slot_cap * NUM_ACTIONS];
            let mut lp_buf = vec![0.0f32; slot_cap * NUM_ACTIONS];

            let refill = |eps: &mut Vec<EvalEp>| {
                while eps.len() < slot_cap {
                    let idx = next_ep.fetch_add(1, Ordering::Relaxed);
                    if idx >= episodes {
                        break;
                    }
                    eps.push(EvalEp {
                        ep_idx: idx,
                        st: ChallengeState::new(data, base_seed + idx as u64),
                        tracker: EpTracker::default(),
                        obs: [0.0; OBS_DIM],
                        mask: [false; NUM_ACTIONS],
                        turns: 0,
                        steps: 0,
                        outcome: None,
                    });
                }
            };
            let mut finish_done = |eps: &mut Vec<EvalEp>| -> bool {
                let mut any = false;
                let mut i = 0usize;
                while i < eps.len() {
                    if eps[i].outcome.is_some() {
                        any = true;
                        let ep = eps.swap_remove(i);
                        match ep.outcome.unwrap() {
                            EpOutcome::Completed(res) => {
                                let idx = ep.ep_idx;
                                done_out.push(EvalEpOut {
                                    ep_idx: idx,
                                    round: res.round_reached,
                                    cleared: res.cleared,
                                    coins: ep.st.coins,
                                    lp: ep.st.lp,
                                    level: ep.st.player_level,
                                    total_busts: ep.st.total_busts,
                                    steps: ep.steps,
                                    turns: ep.turns,
                                    diag: ep.tracker.into_diag(
                                        data,
                                        &ep.st,
                                        base_seed + idx as u64,
                                        &res,
                                    ),
                                });
                            }
                            EpOutcome::Stalled => {
                                stalled_cnt += 1;
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
                any
            };

            refill(&mut active);
            while !active.is_empty() {
                loop {
                    for ep in &mut active {
                        fast_forward_eval_ep(data, ep);
                    }
                    if finish_done(&mut active) {
                        refill(&mut active);
                        if active.is_empty() {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if active.is_empty() {
                    break;
                }

                let n = active.len();
                for (row, ep) in active.iter().enumerate() {
                    obs_buf[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                    mask_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS].copy_from_slice(&ep.mask);
                }
                backend.infer_batch_actor_seq(&obs_buf, &mask_buf, n, &mut lp_buf);

                for (row, ep) in active.iter_mut().enumerate() {
                    let lp = &lp_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let act = select_greedy_action(&ep.st, lp, &ep.mask);
                    if will_cheer(&ep.st, act) {
                        ep.turns += 1;
                    }
                    ep.tracker.observe_action(data, &ep.st, act);
                    let res = ep.st.step(data, act);
                    ep.tracker.observe_step(data, &ep.st, &res);
                    ep.steps += 1;
                    if res.done {
                        ep.outcome = Some(EpOutcome::Completed(res));
                    } else if is_rollout_stalled(&ep.st) {
                        ep.outcome = Some(EpOutcome::Stalled);
                    }
                }
                if finish_done(&mut active) {
                    refill(&mut active);
                }
            }
            (done_out, stalled_cnt)
        };

        let worker_res: Vec<(Vec<EvalEpOut>, usize)> = (0..n_workers)
            .into_par_iter()
            .map(|_| run_worker())
            .collect();
        let mut outs = Vec::with_capacity(episodes);
        let mut stalled = 0usize;
        for (mut w_outs, w_stalled) in worker_res {
            outs.append(&mut w_outs);
            stalled += w_stalled;
        }
        return finalize_eval_outputs(outs, stalled, start.elapsed().as_secs_f64());
    }

    let run_one = |e: usize| -> Option<_> {
        let seed = base_seed + e as u64;
        let mut st = ChallengeState::new(data, seed);
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        let mut lp = [0.0f32; NUM_ACTIONS];
        let mut tracker = EpTracker::default();
        let mut steps = 0usize;
        let mut turns = 0usize;
        let mut res = StepResult {
            reward: 0.0,
            done: false,
            cleared: false,
            round_reached: 1,
            round_advanced: false,
            round_cleared: false,
            player_busted: false,
        };
        while !is_rollout_stopped(&st) {
            st.write_obs(data, &mut obs);
            st.legal_action_mask(data, &mut mask);
            backend.infer_actor_one_tls(&obs, &mask, &mut lp);
            let act = select_greedy_action(&st, &lp, &mask);
            let do_trace = e == 0 && trace_from_round.is_some_and(|r| st.round >= r);
            let (pre_round, pre_fam, pre_pl, pre_cheer) = if do_trace {
                print_trace_before(data, &st, act);
                (
                    st.round,
                    st.fam_alcohol,
                    st.player_alcohol,
                    will_cheer(&st, act),
                )
            } else {
                (0, 0, 0, false)
            };
            if will_cheer(&st, act) {
                turns += 1;
            }
            tracker.observe_action(data, &st, act);
            res = st.step(data, act);
            tracker.observe_step(data, &st, &res);
            if do_trace {
                print_trace_after(&st, &res, pre_round, pre_fam, pre_pl, pre_cheer);
            }
            steps += 1;
        }
        if !st.is_terminal() {
            return None;
        }
        let diag = tracker.into_diag(data, &st, seed, &res);
        Some((
            res.round_reached,
            res.cleared,
            st.coins,
            st.lp,
            st.player_level,
            st.total_busts,
            turns,
            steps,
            diag,
        ))
    };

    let raw_outcomes: Vec<_> = if episodes > 1 && trace_from_round.is_none() {
        (0..episodes).into_par_iter().map(run_one).collect()
    } else {
        (0..episodes).map(run_one).collect()
    };
    let mut stalled = 0usize;
    let mut outcomes = Vec::with_capacity(raw_outcomes.len());
    for item in raw_outcomes {
        match item {
            Some(o) => outcomes.push(o),
            None => stalled += 1,
        }
    }

    let rounds: Vec<_> = outcomes.iter().map(|x| x.0).collect();
    let cleared: Vec<_> = outcomes.iter().map(|x| x.1).collect();
    let final_coins: Vec<_> = outcomes.iter().map(|x| x.2).collect();
    let final_lp: Vec<_> = outcomes.iter().map(|x| x.3).collect();
    let final_levels: Vec<_> = outcomes.iter().map(|x| x.4).collect();
    let total_busts: Vec<_> = outcomes.iter().map(|x| x.5).collect();
    let total_turns: usize = outcomes.iter().map(|x| x.6).sum();
    let total_steps: usize = outcomes.iter().map(|x| x.7).sum();
    let diags: Vec<_> = outcomes.into_iter().map(|x| x.8).collect();

    let summary = summarize(
        "policy",
        &rounds,
        &cleared,
        &final_coins,
        &final_lp,
        &final_levels,
        &total_busts,
        stalled,
        total_turns,
        total_steps,
        start.elapsed().as_secs_f64(),
    );
    (summary, diags)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_agent(
    data: &GameData,
    mode: AgentMode,
    net: Option<&PolicyValueNet>,
    episodes: usize,
    base_seed: u64,
    autopsy: bool,
    trace_from_round: Option<usize>,
) -> EvalSummary {
    match mode {
        AgentMode::Policy => {
            let model = net.expect("policy mode requires model");
            let (summary, diags) = match model.device() {
                Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
                    let mut srv = GpuEvalServer::capture(dev_idx, model, CaptureMode::ActorOnly);
                    eval_greedy_policy_gpu(data, &mut srv, episodes, base_seed, trace_from_round)
                }
                _ => {
                    let cpu_net = cpu_net_from_model(model);
                    eval_greedy_policy(
                        data,
                        EvalBackend::Cpu(&cpu_net),
                        episodes,
                        base_seed,
                        trace_from_round,
                    )
                }
            };
            if autopsy {
                print_autopsy(data, &summary.agent, &diags, summary.stalled);
            }
            summary
        }
        AgentMode::Random => {
            let start = Instant::now();
            let raw_outcomes: Vec<_> = (0..episodes)
                .into_par_iter()
                .map(|e| {
                    let mut st = ChallengeState::new(data, base_seed + e as u64);
                    let mut rng = Rng::new(base_seed.wrapping_add((e as u64) * 7919 + 17));
                    let mut mask = [false; NUM_ACTIONS];
                    let mut steps = 0usize;
                    let mut turns = 0usize;
                    let mut res = pukey_sim::StepResult {
                        reward: 0.0,
                        done: false,
                        cleared: false,
                        round_reached: 1,
                        round_advanced: false,
                        round_cleared: false,
                        player_busted: false,
                    };
                    while !is_rollout_stopped(&st) {
                        st.legal_action_mask(data, &mut mask);
                        let legal: Vec<usize> = mask
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &ok)| ok.then_some(i))
                            .collect();
                        let act = legal[rng.gen_range(legal.len())];
                        if will_cheer(&st, act) {
                            turns += 1;
                        }
                        res = st.step(data, act);
                        steps += 1;
                    }
                    st.is_terminal().then_some((
                        res.round_reached,
                        res.cleared,
                        st.coins,
                        st.lp,
                        st.player_level,
                        st.total_busts,
                        turns,
                        steps,
                    ))
                })
                .collect();
            let mut stalled = 0usize;
            let mut outcomes = Vec::with_capacity(raw_outcomes.len());
            for item in raw_outcomes {
                match item {
                    Some(o) => outcomes.push(o),
                    None => stalled += 1,
                }
            }

            let rounds: Vec<_> = outcomes.iter().map(|x| x.0).collect();
            let cleared: Vec<_> = outcomes.iter().map(|x| x.1).collect();
            let coins: Vec<_> = outcomes.iter().map(|x| x.2).collect();
            let lps: Vec<_> = outcomes.iter().map(|x| x.3).collect();
            let levels: Vec<_> = outcomes.iter().map(|x| x.4).collect();
            let busts: Vec<_> = outcomes.iter().map(|x| x.5).collect();
            let turns: usize = outcomes.iter().map(|x| x.6).sum();
            let steps: usize = outcomes.iter().map(|x| x.7).sum();
            summarize(
                "random",
                &rounds,
                &cleared,
                &coins,
                &lps,
                &levels,
                &busts,
                stalled,
                turns,
                steps,
                start.elapsed().as_secs_f64(),
            )
        }
        AgentMode::Search => {
            let start = Instant::now();
            let model = net.expect("search mode requires model");

            let run_search = |backend: EvalBackend<'_>| {
                let next_ep = AtomicUsize::new(0);
                let n_workers = if episodes <= 1 || trace_from_round.is_some() {
                    1
                } else if backend.is_gpu() {
                    episodes.min(48)
                } else {
                    rayon::current_num_threads().min(episodes).max(1)
                };
                let run_worker = || {
                    let _wg = backend.register_worker();
                    let mut leaf_cache = LeafCache::new();
                    let mut out = Vec::new();
                    let mut stalled_cnt = 0usize;
                    loop {
                        let e = next_ep.fetch_add(1, Ordering::Relaxed);
                        if e >= episodes {
                            break;
                        }
                        let seed = base_seed + e as u64;
                        let mut st = ChallengeState::new(data, seed);
                        let mut res = pukey_sim::StepResult {
                            reward: 0.0,
                            done: false,
                            cleared: false,
                            round_reached: 1,
                            round_advanced: false,
                            round_cleared: false,
                            player_busted: false,
                        };
                        let mut tracker = EpTracker::default();
                        let mut steps = 0usize;
                        let mut turns = 0usize;
                        while !is_rollout_stopped(&st) {
                            let act =
                                select_best_action_cached(data, backend, &st, &mut leaf_cache);
                            if will_cheer(&st, act) {
                                turns += 1;
                            }
                            let do_trace =
                                e == 0 && trace_from_round.is_some_and(|r| st.round >= r);
                            let (pre_round, pre_fam, pre_pl, pre_cheer) = if do_trace {
                                print_trace_before(data, &st, act);
                                (
                                    st.round,
                                    st.fam_alcohol,
                                    st.player_alcohol,
                                    will_cheer(&st, act),
                                )
                            } else {
                                (0, 0, 0, false)
                            };
                            tracker.observe_action(data, &st, act);
                            res = st.step(data, act);
                            tracker.observe_step(data, &st, &res);
                            if do_trace {
                                print_trace_after(&st, &res, pre_round, pre_fam, pre_pl, pre_cheer);
                            }
                            steps += 1;
                        }
                        if st.is_terminal() {
                            let diag = tracker.into_diag(data, &st, seed, &res);
                            out.push((
                                e,
                                res.round_reached,
                                res.cleared,
                                st.coins,
                                st.lp,
                                st.player_level,
                                st.total_busts,
                                turns,
                                steps,
                                diag,
                            ));
                        } else {
                            stalled_cnt += 1;
                        }
                    }
                    (out, stalled_cnt)
                };
                let parts: Vec<_> = if n_workers <= 1 {
                    vec![run_worker()]
                } else if backend.is_gpu() {
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (0..n_workers).map(|_| s.spawn(run_worker)).collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    })
                } else {
                    (0..n_workers)
                        .into_par_iter()
                        .map(|_| run_worker())
                        .collect()
                };
                let mut flat = Vec::with_capacity(episodes);
                let mut stalled = 0usize;
                for (mut w_out, w_stalled) in parts {
                    flat.append(&mut w_out);
                    stalled += w_stalled;
                }
                flat.sort_unstable_by_key(|x| x.0);
                (flat, stalled)
            };

            let (outcomes, stalled) = match model.device() {
                Device::Cuda(dev_idx) if pukey_cuda::is_available() => {
                    let mut srv = GpuEvalServer::capture(dev_idx, model, CaptureMode::ActorCritic);
                    srv.serve_while(|client| run_search(EvalBackend::Gpu(client)))
                }
                _ => {
                    let cpu_net = cpu_net_from_model(model);
                    run_search(EvalBackend::Cpu(&cpu_net))
                }
            };

            let rounds: Vec<_> = outcomes.iter().map(|x| x.1).collect();
            let cleared: Vec<_> = outcomes.iter().map(|x| x.2).collect();
            let coins: Vec<_> = outcomes.iter().map(|x| x.3).collect();
            let lps: Vec<_> = outcomes.iter().map(|x| x.4).collect();
            let levels: Vec<_> = outcomes.iter().map(|x| x.5).collect();
            let busts: Vec<_> = outcomes.iter().map(|x| x.6).collect();
            let turns: usize = outcomes.iter().map(|x| x.7).sum();
            let steps: usize = outcomes.iter().map(|x| x.8).sum();
            let diags: Vec<EpisodeDiag> = outcomes.into_iter().map(|x| x.9).collect();
            let summary = summarize(
                "search",
                &rounds,
                &cleared,
                &coins,
                &lps,
                &levels,
                &busts,
                stalled,
                turns,
                steps,
                start.elapsed().as_secs_f64(),
            );
            if autopsy {
                print_autopsy(data, &summary.agent, &diags, summary.stalled);
            }
            summary
        }
        AgentMode::Mcts(sims) => {
            let start = Instant::now();
            let agent_label = format!("mcts-{sims}");
            let cpu_net = cpu_net_from_model(net.expect("mcts mode requires model"));

            let run_one = |e: usize| -> Option<_> {
                let seed = base_seed + e as u64;
                let mut st = ChallengeState::new(data, seed);
                let mut res = pukey_sim::StepResult {
                    reward: 0.0,
                    done: false,
                    cleared: false,
                    round_reached: 1,
                    round_advanced: false,
                    round_cleared: false,
                    player_busted: false,
                };
                let mut tracker = EpTracker::default();
                let mut steps = 0usize;
                let mut turns = 0usize;
                while !is_rollout_stopped(&st) {
                    let act = select_action_mcts(data, &cpu_net, &st, sims);
                    if will_cheer(&st, act) {
                        turns += 1;
                    }
                    let do_trace = e == 0 && trace_from_round.is_some_and(|r| st.round >= r);
                    let (pre_round, pre_fam, pre_pl, pre_cheer) = if do_trace {
                        print_trace_before(data, &st, act);
                        (
                            st.round,
                            st.fam_alcohol,
                            st.player_alcohol,
                            will_cheer(&st, act),
                        )
                    } else {
                        (0, 0, 0, false)
                    };
                    tracker.observe_action(data, &st, act);
                    res = st.step(data, act);
                    tracker.observe_step(data, &st, &res);
                    if do_trace {
                        print_trace_after(&st, &res, pre_round, pre_fam, pre_pl, pre_cheer);
                    }
                    steps += 1;
                }
                if !st.is_terminal() {
                    return None;
                }
                let diag = tracker.into_diag(data, &st, seed, &res);
                Some((
                    res.round_reached,
                    res.cleared,
                    st.coins,
                    st.lp,
                    st.player_level,
                    st.total_busts,
                    turns,
                    steps,
                    diag,
                ))
            };

            let raw_outcomes: Vec<_> = if episodes > 1 && trace_from_round.is_none() {
                (0..episodes).into_par_iter().map(run_one).collect()
            } else {
                (0..episodes).map(run_one).collect()
            };
            let mut stalled = 0usize;
            let mut outcomes = Vec::with_capacity(raw_outcomes.len());
            for item in raw_outcomes {
                match item {
                    Some(o) => outcomes.push(o),
                    None => stalled += 1,
                }
            }

            let rounds: Vec<_> = outcomes.iter().map(|x| x.0).collect();
            let cleared: Vec<_> = outcomes.iter().map(|x| x.1).collect();
            let coins: Vec<_> = outcomes.iter().map(|x| x.2).collect();
            let lps: Vec<_> = outcomes.iter().map(|x| x.3).collect();
            let levels: Vec<_> = outcomes.iter().map(|x| x.4).collect();
            let busts: Vec<_> = outcomes.iter().map(|x| x.5).collect();
            let total_turns: usize = outcomes.iter().map(|x| x.6).sum();
            let total_steps: usize = outcomes.iter().map(|x| x.7).sum();
            let diags: Vec<_> = outcomes.into_iter().map(|x| x.8).collect();

            let summary = summarize(
                &agent_label,
                &rounds,
                &cleared,
                &coins,
                &lps,
                &levels,
                &busts,
                stalled,
                total_turns,
                total_steps,
                start.elapsed().as_secs_f64(),
            );
            if autopsy {
                print_autopsy(data, &summary.agent, &diags, summary.stalled);
            }
            summary
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn summarize(
    agent: &str,
    rounds: &[usize],
    cleared: &[bool],
    coins: &[i32],
    lps: &[i32],
    final_levels: &[usize],
    busts: &[u16],
    stalled: usize,
    total_turns: usize,
    total_steps: usize,
    wall_secs: f64,
) -> EvalSummary {
    if rounds.is_empty() {
        return EvalSummary {
            agent: agent.to_string(),
            episodes: 0,
            stalled,
            mean_round: 0.0,
            median_round: 0.0,
            max_round: 0,
            clear_rate: 0.0,
            zero_death_rate: 0.0,
            mean_final_level: 0.0,
            mean_final_coins: 0.0,
            mean_lp_remaining: 0.0,
            mean_turns_per_round: 0.0,
            total_steps,
            wall_secs,
        };
    }
    let n = rounds.len();
    let mut sorted = rounds.to_vec();
    sorted.sort_unstable();
    let median_round = if sorted.len().is_multiple_of(2) {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) as f64 / 2.0
    } else {
        sorted[sorted.len() / 2] as f64
    };
    let total_rounds: usize = rounds.iter().sum();
    let mean_round = total_rounds as f64 / (n as f64);
    let mean_turns_per_round = (total_turns as f64) / (total_rounds.max(1) as f64);
    let max_round = *sorted.last().unwrap_or(&0);
    let clear_rate = cleared.iter().filter(|&&c| c).count() as f64 / (n as f64);
    let zero_death_rate = cleared
        .iter()
        .zip(busts.iter())
        .filter(|&(&c, &b)| c && b == 0)
        .count() as f64
        / (n as f64);
    let mean_final_level = final_levels.iter().sum::<usize>() as f64 / (n as f64);
    let mean_final_coins = coins.iter().sum::<i32>() as f64 / (n as f64);
    let mean_lp_remaining = lps.iter().sum::<i32>() as f64 / (n as f64);
    EvalSummary {
        agent: agent.to_string(),
        episodes: rounds.len(),
        stalled,
        mean_round,
        median_round,
        max_round,
        clear_rate,
        zero_death_rate,
        mean_final_level,
        mean_final_coins,
        mean_lp_remaining,
        mean_turns_per_round,
        total_steps,
        wall_secs,
    }
}

pub fn write_metrics_json(path: &Path, summary: &EvalSummary) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(summary)?)?;
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct CliffEvalSummary {
    pub agent: String,
    pub snapshots: usize,
    #[serde(default)]
    pub stalled: usize,
    pub rescue_clear_rate: f64,
    pub clean_rescue_rate: f64,
    pub round_survival_rate: f64,
    pub mean_rounds_gained: f64,
    pub mean_turns_per_round: f64,
    pub wall_secs: f64,
}

fn agent_label(mode: AgentMode) -> String {
    match mode {
        AgentMode::Random => "random".to_string(),
        AgentMode::Policy => "policy".to_string(),
        AgentMode::Search => "search".to_string(),
        AgentMode::Mcts(sims) => format!("mcts-{sims}"),
    }
}

struct CliffEp {
    st: ChallengeState,
    start_rc: usize,
    start_busts: u16,
    survived_start_round: bool,
    busted_in_start_round: bool,
    obs: [f32; OBS_DIM],
    mask: [bool; NUM_ACTIONS],
    turns: usize,
    outcome: Option<EpOutcome>,
}

struct CliffEpOut {
    rescue_cleared: bool,
    clean_rescue: bool,
    survived_start_round: bool,
    rounds_gained: usize,
    rounds_played: usize,
    turns: usize,
}

impl CliffEp {
    fn new(orig: &ChallengeState, idx: usize, base_seed: u64) -> Self {
        let mut st = orig.clone();
        st.rng = Rng::new(base_seed ^ ((idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let start_rc = st.rounds_cleared();
        let start_busts = st.total_busts;
        Self {
            st,
            start_rc,
            start_busts,
            survived_start_round: false,
            busted_in_start_round: false,
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            turns: 0,
            outcome: None,
        }
    }

    #[inline]
    fn step_cliff(&mut self, data: &GameData, act: usize) -> StepResult {
        if will_cheer(&self.st, act) {
            self.turns += 1;
        }
        let res = self.st.step(data, act);
        if !self.busted_in_start_round
            && self.st.total_busts > self.start_busts
            && self.st.rounds_cleared() == self.start_rc
        {
            self.busted_in_start_round = true;
        }
        if !self.busted_in_start_round && self.st.rounds_cleared() > self.start_rc {
            self.survived_start_round = true;
        }
        if res.done {
            self.outcome = Some(EpOutcome::Completed(res));
        } else if is_rollout_stalled(&self.st) {
            self.outcome = Some(EpOutcome::Stalled);
        }
        res
    }

    fn into_out(self) -> Option<CliffEpOut> {
        let Some(EpOutcome::Completed(res)) = self.outcome else {
            return None;
        };
        Some(CliffEpOut {
            rescue_cleared: res.cleared,
            clean_rescue: res.cleared && self.st.total_busts == self.start_busts,
            survived_start_round: self.survived_start_round,
            rounds_gained: self.st.rounds_cleared().saturating_sub(self.start_rc),
            rounds_played: res.round_reached.saturating_sub(self.start_rc).max(1),
            turns: self.turns,
        })
    }
}

#[inline]
fn fast_forward_cliff_ep(data: &GameData, ep: &mut CliffEp) {
    if ep.outcome.is_some() {
        return;
    }
    loop {
        if ep.st.is_terminal() {
            ep.outcome = Some(EpOutcome::Completed(StepResult {
                reward: 0.0,
                done: true,
                cleared: matches!(ep.st.phase, Phase::Terminal { cleared: true }),
                round_reached: ep.st.round,
                round_advanced: false,
                round_cleared: false,
                player_busted: false,
            }));
            return;
        }
        if is_rollout_stalled(&ep.st) {
            ep.outcome = Some(EpOutcome::Stalled);
            return;
        }
        ep.st.legal_action_mask(data, &mut ep.mask);
        let mut legal_cnt = 0usize;
        let mut single_act = 0usize;
        for (a, &ok) in ep.mask.iter().enumerate() {
            if ok {
                single_act = a;
                legal_cnt += 1;
                if legal_cnt > 1 {
                    break;
                }
            }
        }
        if legal_cnt > 1 {
            ep.st.write_obs(data, &mut ep.obs);
            return;
        }
        ep.step_cliff(data, single_act);
        if ep.outcome.is_some() {
            return;
        }
    }
}

fn run_workers_for_backend<T, F>(backend: Option<EvalBackend<'_>>, n_workers: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn() -> Vec<T> + Sync,
{
    if n_workers <= 1 {
        f()
    } else if backend.is_some_and(|b| b.is_gpu()) {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..n_workers).map(|_| s.spawn(&f)).collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("cliff eval worker panicked"))
                .collect()
        })
    } else {
        (0..n_workers).into_par_iter().flat_map(|_| f()).collect()
    }
}

fn summarize_cliff(
    mode: AgentMode,
    outs: &[CliffEpOut],
    stalled: usize,
    wall_secs: f64,
) -> CliffEvalSummary {
    let n = outs.len();
    if n == 0 {
        return CliffEvalSummary {
            agent: agent_label(mode),
            snapshots: 0,
            stalled,
            rescue_clear_rate: 0.0,
            clean_rescue_rate: 0.0,
            round_survival_rate: 0.0,
            mean_rounds_gained: 0.0,
            mean_turns_per_round: 0.0,
            wall_secs,
        };
    }
    let nf = n as f64;
    let mut rescue_cnt = 0usize;
    let mut clean_cnt = 0usize;
    let mut surv_cnt = 0usize;
    let mut total_gained = 0usize;
    let mut total_rounds_finished = 0usize;
    let mut total_turns = 0usize;
    for o in outs {
        rescue_cnt += usize::from(o.rescue_cleared);
        clean_cnt += usize::from(o.clean_rescue);
        surv_cnt += usize::from(o.survived_start_round);
        total_gained += o.rounds_gained;
        total_rounds_finished += o.rounds_played;
        total_turns += o.turns;
    }
    CliffEvalSummary {
        agent: agent_label(mode),
        snapshots: n,
        stalled,
        rescue_clear_rate: rescue_cnt as f64 / nf,
        clean_rescue_rate: clean_cnt as f64 / nf,
        round_survival_rate: surv_cnt as f64 / nf,
        mean_rounds_gained: total_gained as f64 / nf,
        mean_turns_per_round: total_turns as f64 / (total_rounds_finished.max(1) as f64),
        wall_secs,
    }
}

fn eval_cliff_snapshots_inner(
    data: &GameData,
    backend: Option<EvalBackend<'_>>,
    snapshots: &[ChallengeState],
    mode: AgentMode,
    base_seed: u64,
) -> CliffEvalSummary {
    let start = Instant::now();
    let pre_stalled = snapshots.iter().filter(|st| is_rollout_stalled(st)).count();
    let valid: Vec<(usize, &ChallengeState)> = snapshots
        .iter()
        .enumerate()
        .filter(|(_, st)| !is_rollout_stopped(st))
        .collect();
    let eval_n = valid.len();
    if eval_n == 0 {
        return summarize_cliff(mode, &[], pre_stalled, start.elapsed().as_secs_f64());
    }

    let raw_outs: Vec<Option<CliffEpOut>> = match mode {
        AgentMode::Random => {
            let next_idx = AtomicUsize::new(0);
            let n_workers = if eval_n <= 1 {
                1
            } else {
                rayon::current_num_threads().min(eval_n).max(1)
            };
            run_workers_for_backend(None, n_workers, || {
                let mut out = Vec::new();
                let mut mask = [false; NUM_ACTIONS];
                loop {
                    let k = next_idx.fetch_add(1, Ordering::Relaxed);
                    if k >= eval_n {
                        break;
                    }
                    let (idx, orig) = valid[k];
                    let mut ep = CliffEp::new(orig, idx, base_seed);
                    let mut action_rng = Rng::new(base_seed.wrapping_add((idx as u64) * 7919 + 17));
                    while !is_rollout_stopped(&ep.st) {
                        ep.st.legal_action_mask(data, &mut mask);
                        let legal: Vec<usize> = mask
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &ok)| ok.then_some(i))
                            .collect();
                        let act = legal[action_rng.gen_range(legal.len())];
                        ep.step_cliff(data, act);
                    }
                    out.push(ep.into_out());
                }
                out
            })
        }
        AgentMode::Policy => {
            let b = backend.expect("policy cliff eval requires backend");
            let n_workers = if eval_n < 8 {
                1
            } else if b.is_gpu() {
                eval_n.div_ceil(32).clamp(1, 16)
            } else {
                rayon::current_num_threads().min(eval_n.div_ceil(8)).max(1)
            };
            let slot_cap = eval_n.div_ceil(n_workers).clamp(1, 64);
            let next_idx = AtomicUsize::new(0);
            run_workers_for_backend(Some(b), n_workers, || {
                let _wg = b.register_worker();
                let mut active: Vec<CliffEp> = Vec::with_capacity(slot_cap);
                let mut done_out: Vec<Option<CliffEpOut>> = Vec::new();
                let mut obs_buf = vec![0.0f32; slot_cap * OBS_DIM];
                let mut mask_buf = vec![false; slot_cap * NUM_ACTIONS];
                let mut lp_buf = vec![0.0f32; slot_cap * NUM_ACTIONS];

                let refill = |eps: &mut Vec<CliffEp>| {
                    while eps.len() < slot_cap {
                        let k = next_idx.fetch_add(1, Ordering::Relaxed);
                        if k >= eval_n {
                            break;
                        }
                        let (idx, orig) = valid[k];
                        eps.push(CliffEp::new(orig, idx, base_seed));
                    }
                };
                let finish_done =
                    |eps: &mut Vec<CliffEp>, out: &mut Vec<Option<CliffEpOut>>| -> bool {
                        let mut any = false;
                        let mut i = 0usize;
                        while i < eps.len() {
                            if eps[i].outcome.is_some() {
                                any = true;
                                out.push(eps.swap_remove(i).into_out());
                            } else {
                                i += 1;
                            }
                        }
                        any
                    };

                refill(&mut active);
                while !active.is_empty() {
                    loop {
                        for ep in &mut active {
                            fast_forward_cliff_ep(data, ep);
                        }
                        if finish_done(&mut active, &mut done_out) {
                            refill(&mut active);
                            if active.is_empty() {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    if active.is_empty() {
                        break;
                    }

                    let n = active.len();
                    for (row, ep) in active.iter().enumerate() {
                        obs_buf[row * OBS_DIM..(row + 1) * OBS_DIM].copy_from_slice(&ep.obs);
                        mask_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                            .copy_from_slice(&ep.mask);
                    }
                    b.infer_batch_actor_seq(&obs_buf, &mask_buf, n, &mut lp_buf);

                    for (row, ep) in active.iter_mut().enumerate() {
                        let lp = &lp_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        let act = select_greedy_action(&ep.st, lp, &ep.mask);
                        ep.step_cliff(data, act);
                    }
                    if finish_done(&mut active, &mut done_out) {
                        refill(&mut active);
                    }
                }
                done_out
            })
        }
        AgentMode::Search => {
            let b = backend.expect("search cliff eval requires backend");
            let next_idx = AtomicUsize::new(0);
            let n_workers = if eval_n <= 1 {
                1
            } else if b.is_gpu() {
                eval_n.min(48)
            } else {
                rayon::current_num_threads().min(eval_n).max(1)
            };
            run_workers_for_backend(Some(b), n_workers, || {
                let _wg = b.register_worker();
                let mut leaf_cache = LeafCache::new();
                let mut out = Vec::new();
                loop {
                    let k = next_idx.fetch_add(1, Ordering::Relaxed);
                    if k >= eval_n {
                        break;
                    }
                    let (idx, orig) = valid[k];
                    let mut ep = CliffEp::new(orig, idx, base_seed);
                    while !is_rollout_stopped(&ep.st) {
                        let act = select_best_action_cached(data, b, &ep.st, &mut leaf_cache);
                        ep.step_cliff(data, act);
                    }
                    out.push(ep.into_out());
                }
                out
            })
        }
        AgentMode::Mcts(sims) => {
            let EvalBackend::Cpu(cpu_net) = backend.expect("mcts cliff eval requires backend")
            else {
                panic!("AgentMode::Mcts requires EvalBackend::Cpu");
            };
            let next_idx = AtomicUsize::new(0);
            let n_workers = if eval_n <= 1 {
                1
            } else {
                rayon::current_num_threads().min(eval_n).max(1)
            };
            run_workers_for_backend(None, n_workers, || {
                let mut out = Vec::new();
                loop {
                    let k = next_idx.fetch_add(1, Ordering::Relaxed);
                    if k >= eval_n {
                        break;
                    }
                    let (idx, orig) = valid[k];
                    let mut ep = CliffEp::new(orig, idx, base_seed);
                    while !is_rollout_stopped(&ep.st) {
                        let act = select_action_mcts(data, cpu_net, &ep.st, sims);
                        ep.step_cliff(data, act);
                    }
                    out.push(ep.into_out());
                }
                out
            })
        }
    };

    let mut outs = Vec::with_capacity(raw_outs.len());
    let mut mid_stalled = 0usize;
    for item in raw_outs {
        match item {
            Some(o) => outs.push(o),
            None => mid_stalled += 1,
        }
    }
    summarize_cliff(
        mode,
        &outs,
        pre_stalled + mid_stalled,
        start.elapsed().as_secs_f64(),
    )
}

pub fn eval_cliff_snapshots_gpu<'a>(
    data: &GameData,
    backend: EvalBackend<'a>,
    snapshots: &[ChallengeState],
    mode: AgentMode,
    base_seed: u64,
) -> CliffEvalSummary {
    eval_cliff_snapshots_inner(data, Some(backend), snapshots, mode, base_seed)
}

pub fn eval_cliff_snapshots(
    data: &GameData,
    net: Option<&PolicyValueNet>,
    snapshots: &[ChallengeState],
    mode: AgentMode,
    base_seed: u64,
) -> CliffEvalSummary {
    if matches!(mode, AgentMode::Random) {
        return eval_cliff_snapshots_inner(data, None, snapshots, mode, base_seed);
    }
    if !snapshots.iter().any(|st| !is_rollout_stopped(st)) {
        let pre_stalled = snapshots.iter().filter(|st| is_rollout_stalled(st)).count();
        return summarize_cliff(mode, &[], pre_stalled, 0.0);
    }
    let model = net.expect("non-random cliff eval mode requires model");
    match (mode, model.device()) {
        (AgentMode::Policy | AgentMode::Search, Device::Cuda(dev_idx))
            if pukey_cuda::is_available() =>
        {
            let cap = if matches!(mode, AgentMode::Policy) {
                CaptureMode::ActorOnly
            } else {
                CaptureMode::ActorCritic
            };
            let mut srv = GpuEvalServer::capture(dev_idx, model, cap);
            srv.serve_while(|client| {
                eval_cliff_snapshots_gpu(data, EvalBackend::Gpu(client), snapshots, mode, base_seed)
            })
        }
        _ => {
            let cpu_net = cpu_net_from_model(model);
            eval_cliff_snapshots_gpu(data, EvalBackend::Cpu(&cpu_net), snapshots, mode, base_seed)
        }
    }
}

pub fn format_cliff_summary(s: &CliffEvalSummary) -> String {
    format!(
        "[cliff:{}] n={} stalled={} cliff_clr={:.1}% cliff_clean={:.1}% cliff_surv={:.1}% cliff_gain={:.2} t/R={:.2} wall={:.2}s",
        s.agent,
        s.snapshots,
        s.stalled,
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
    sum_pr: f64,
    sum_yr: f64,
    sum_brier_r: f64,
    sum_pc: f64,
    sum_yc: f64,
    sum_brier_c: f64,
    sum_pnd: f64,
    sum_ynd: f64,
    sum_brier_nd: f64,
    sum_v: f64,
    sum_g: f64,
    sum_g2: f64,
    sum_vg_err2: f64,
    sum_vg_abs: f64,
}

impl CalibAgg {
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, pr: f64, yr: f64, pc: f64, yc: f64, pnd: f64, ynd: f64, v: f64, g: f64) {
        self.n += 1;
        self.sum_pr += pr;
        self.sum_yr += yr;
        let dr = pr - yr;
        self.sum_brier_r += dr * dr;
        self.sum_pc += pc;
        self.sum_yc += yc;
        let dc = pc - yc;
        self.sum_brier_c += dc * dc;
        self.sum_pnd += pnd;
        self.sum_ynd += ynd;
        let dnd = pnd - ynd;
        self.sum_brier_nd += dnd * dnd;
        self.sum_v += v;
        self.sum_g += g;
        self.sum_g2 += g * g;
        let dv = v - g;
        self.sum_vg_err2 += dv * dv;
        self.sum_vg_abs += dv.abs();
    }

    fn format_row(&self, label: &str) -> String {
        if self.n == 0 {
            return format!("  {label:7} | n=     0 |");
        }
        let nf = self.n as f64;
        let mean_pr = self.sum_pr / nf;
        let emp_r = self.sum_yr / nf;
        let brier_r = self.sum_brier_r / nf;
        let mean_pc = self.sum_pc / nf;
        let emp_c = self.sum_yc / nf;
        let brier_c = self.sum_brier_c / nf;
        let mean_pnd = self.sum_pnd / nf;
        let emp_nd = self.sum_ynd / nf;
        let brier_nd = self.sum_brier_nd / nf;
        let mean_v = self.sum_v / nf;
        let mean_g = self.sum_g / nf;
        let mae_v = self.sum_vg_abs / nf;
        let var_g = (self.sum_g2 / nf - mean_g * mean_g).max(0.0);
        let mean_err = mean_v - mean_g;
        let var_err = (self.sum_vg_err2 / nf - mean_err * mean_err).max(0.0);
        let ev = if var_g > 1e-8 {
            1.0 - var_err / var_g
        } else {
            0.0
        };
        format!(
            "  {label:7} | n={:7} | R:{mean_pr:.3}/{emp_r:.3} br={brier_r:.4} | C:{mean_pc:.3}/{emp_c:.3} br={brier_c:.4} | ND:{mean_pnd:.3}/{emp_nd:.3} br={brier_nd:.4} | RemR={mean_v:5.2}/{mean_g:5.2} mae={mae_v:.2} ev={ev:+.3}",
            self.n,
        )
    }
}

#[derive(Clone)]
struct CalibStep {
    round: usize,
    pre_lp: i32,
    eff_turn: u16,
    win_turn: u16,
    rounds_cleared: usize,
    busts_so_far: u16,
    v_pred: f32,
    pr_pred: f32,
    pc_pred: f32,
    pnd_pred: f32,
    round_cleared: bool,
    player_busted: bool,
    done: bool,
    cleared: bool,
}

#[derive(Clone, Copy, Default)]
struct PhaseOracleCell {
    n: usize,
    dis: usize,
    kl_sum: f64,
    p_star_sum: f64,
}

impl PhaseOracleCell {
    fn merge(&mut self, other: &Self) {
        self.n += other.n;
        self.dis += other.dis;
        self.kl_sum += other.kl_sum;
        self.p_star_sum += other.p_star_sum;
    }

    fn fmt_short(&self) -> String {
        if self.n == 0 {
            return "     - (    0)".to_string();
        }
        let nf = self.n as f64;
        format!(
            "{:5.1}%({:5}) kl={:.3} p*={:.2}",
            (self.dis as f64) * 100.0 / nf,
            self.n,
            self.kl_sum / nf,
            self.p_star_sum / nf,
        )
    }
}

#[derive(Default)]
struct ShopAudit {
    /// [Win R1-17, Win R18-50, Win R51-99, Lose]
    regimes: [PhaseOracleCell; 4],
    pol_buy_common_srch_leave: usize,
    pol_buy_unique_srch_leave: usize,
    pol_leave_srch_buy_common: usize,
    pol_leave_srch_buy_unique: usize,
    pol_buy_srch_buy_diff: usize,
    /// Per-soul disagreement counts: [pol_bought_srch_skipped, srch_bought_pol_skipped]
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

/// Runs Inner/Outer Critic calibration (`v_rounds`, `v_round`, `p_clear`, `p_nd` vs empirical
/// returns/outcomes) plus Policy-vs-Search disagreement matrix.
pub fn diagnose_model(
    data: &GameData,
    net: &PolicyValueNet,
    episodes: usize,
    search_episodes: usize,
    base_seed: u64,
) {
    let cpu_net = cpu_net_from_model(net);

    if episodes > 0 {
        let mut states: Vec<ChallengeState> = (0..episodes)
            .map(|e| ChallengeState::new(data, base_seed + e as u64))
            .collect();
        let mut traces: Vec<Vec<CalibStep>> = vec![Vec::new(); episodes];
        let mut active: Vec<usize> = (0..episodes).collect();
        let mut obs_buf = Vec::new();
        let mut mask_buf = Vec::new();
        let mut lp_vec = Vec::new();
        let mut v_vec = Vec::new();
        let mut pr_vec = Vec::new();
        let mut pc_vec = Vec::new();
        let mut pnd_vec = Vec::new();
        let mut bins: Vec<CalibAgg> = vec![CalibAgg::default(); 9];
        let mut completed_cnt = 0usize;
        let mut stalled_cnt = 0usize;
        let mut cleared_cnt = 0usize;
        let mut nd_cnt = 0usize;

        while !active.is_empty() {
            let n = active.len();
            obs_buf.resize(n * OBS_DIM, 0.0);
            mask_buf.resize(n * NUM_ACTIONS, false);
            lp_vec.resize(n * NUM_ACTIONS, 0.0);
            v_vec.resize(n, 0.0);
            pr_vec.resize(n, 0.0);
            pc_vec.resize(n, 0.0);
            pnd_vec.resize(n, 0.0);

            obs_buf
                .par_chunks_mut(OBS_DIM)
                .zip(mask_buf.par_chunks_mut(NUM_ACTIONS))
                .zip(active.par_iter())
                .for_each(|((o, m), &ep_idx)| {
                    states[ep_idx].write_obs(data, o);
                    states[ep_idx].legal_action_mask(data, m);
                });
            cpu_net.infer_batch_full(
                &obs_buf,
                &mask_buf,
                n,
                &mut lp_vec,
                &mut v_vec,
                &mut pr_vec,
                &mut pc_vec,
                &mut pnd_vec,
            );
            let mut next_active = Vec::with_capacity(n);
            for (row, &ep_idx) in active.iter().enumerate() {
                let st = &states[ep_idx];
                let round = st.round;
                let pre_lp = st.lp;
                let eff_turn = st.effective_turn_in_round();
                let win_turn = eff_turn;
                let rounds_cleared = st.rounds_cleared();
                let busts_so_far = st.total_busts;
                let act = select_greedy_action(
                    st,
                    &lp_vec[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS],
                    &mask_buf[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS],
                );
                let res = states[ep_idx].step(data, act);
                traces[ep_idx].push(CalibStep {
                    round,
                    pre_lp,
                    eff_turn,
                    win_turn,
                    rounds_cleared,
                    busts_so_far,
                    v_pred: v_vec[row],
                    pr_pred: pr_vec[row],
                    pc_pred: pc_vec[row],
                    pnd_pred: pnd_vec[row],
                    round_cleared: res.round_cleared,
                    player_busted: res.player_busted,
                    done: res.done,
                    cleared: res.cleared,
                });
                if res.done {
                    completed_cnt += 1;
                    if res.cleared {
                        cleared_cnt += 1;
                        if states[ep_idx].total_busts == 0 {
                            nd_cnt += 1;
                        }
                    }
                    let final_rounds_cleared = states[ep_idx].rounds_cleared();
                    let final_busts = states[ep_idx].total_busts;
                    let y_clear = if res.cleared { 1.0f64 } else { 0.0f64 };
                    let mut round_win_turn: Option<u16> = None;
                    for s in traces[ep_idx].iter().rev() {
                        if s.cleared || s.round_cleared {
                            round_win_turn = Some(s.win_turn);
                        } else if s.player_busted || s.done {
                            round_win_turn = None;
                        }
                        let yr = match round_win_turn {
                            Some(wt) => {
                                (ROUND_TURN_GAMMA.powi(wt.saturating_sub(s.eff_turn) as i32)) as f64
                            }
                            None => 0.0,
                        };
                        let ynd = if res.cleared && final_busts == s.busts_so_far {
                            1.0f64
                        } else {
                            0.0f64
                        };
                        let g = final_rounds_cleared.saturating_sub(s.rounds_cleared) as f64;
                        let pr = s.pr_pred as f64;
                        let pc = s.pc_pred as f64;
                        let pnd = s.pnd_pred as f64;
                        let v = s.v_pred as f64;
                        let r_bin = match s.round {
                            1..=8 => 0,
                            9 => 1,
                            10..=18 => 2,
                            19..=50 => 3,
                            51..=80 => 4,
                            _ => 5,
                        };
                        bins[r_bin].push(pr, yr, pc, y_clear, pnd, ynd, v, g);
                        bins[if s.pre_lp == 0 { 6 } else { 7 }]
                            .push(pr, yr, pc, y_clear, pnd, ynd, v, g);
                        bins[8].push(pr, yr, pc, y_clear, pnd, ynd, v, g);
                    }
                    traces[ep_idx].clear();
                } else if is_rollout_stalled(&states[ep_idx]) {
                    stalled_cnt += 1;
                    traces[ep_idx].clear();
                } else {
                    next_active.push(ep_idx);
                }
            }
            active = next_active;
        }

        let denom = completed_cnt.max(1) as f64;
        println!(
            "=== INNER/OUTER CRITIC CALIBRATION (eps={completed_cnt}/{episodes}, stalled={stalled_cnt}, seed={base_seed}, clr={:.1}%, nd={:.1}%) ===",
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
        let run_one = |backend: EvalBackend<'_>, e: usize| -> OracleMatrix {
            let mut st = ChallengeState::new(data, base_seed + e as u64);
            let mut mask = [false; NUM_ACTIONS];
            let mut mat = OracleMatrix::default();
            mat.shop.ensure_len(data.souls.len());
            let mut cache = LeafCache::new();
            while !is_rollout_stopped(&st) {
                st.legal_action_mask(data, &mut mask);
                let mut legal_count = 0usize;
                let mut first_act = 0usize;
                for (i, &ok) in mask.iter().enumerate() {
                    if ok {
                        if legal_count == 0 {
                            first_act = i;
                        }
                        legal_count += 1;
                    }
                }

                let pol_act = if legal_count <= 1 {
                    first_act
                } else {
                    let dec = select_action_for_distill_cached(data, backend, &st, &mut cache);
                    let lp_pol = &dec.root_lp;
                    let pol_act = select_greedy_action(&st, lp_pol, &mask);
                    let kl = dec
                        .pi
                        .iter()
                        .enumerate()
                        .filter(|&(_, &ps)| ps > 1e-7)
                        .map(|(a, &ps)| (ps as f64) * ((ps as f64).ln() - (lp_pol[a] as f64)))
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
                    if dec.disagreed {
                        cell.dis += 1;
                    }
                    cell.kl_sum += kl;
                    cell.p_star_sum += p_star;

                    let regime = if st.round <= 18 {
                        &mut mat.early
                    } else {
                        &mut mat.late
                    };
                    regime.n += 1;
                    if dec.disagreed {
                        regime.dis += 1;
                    }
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
                        if dec.disagreed {
                            sc.dis += 1;
                        }
                        sc.kl_sum += kl;
                        sc.p_star_sum += p_star;
                        if dec.disagreed {
                            let leave = Action::LeaveSoulShop.to_index();
                            let pol_slot = (44..47).contains(&pol_act).then_some(pol_act - 44);
                            let srch_slot =
                                (44..47).contains(&dec.action).then_some(dec.action - 44);
                            match (pol_slot, srch_slot) {
                                (Some(ps), None) if dec.action == leave => {
                                    if let Some(s_idx) = st.shop_offers[ps] {
                                        if data.souls[s_idx].category == SoulCategory::Common {
                                            mat.shop.pol_buy_common_srch_leave += 1;
                                        } else {
                                            mat.shop.pol_buy_unique_srch_leave += 1;
                                        }
                                        mat.shop.per_soul[s_idx][0] += 1;
                                    }
                                }
                                (None, Some(ss)) if pol_act == leave => {
                                    if let Some(s_idx) = st.shop_offers[ss] {
                                        if data.souls[s_idx].category == SoulCategory::Common {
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
                    pol_act
                };
                st.step(data, pol_act);
            }
            mat
        };

        let per_ep: Vec<OracleMatrix> = match net.device() {
            Device::Cuda(dev_idx) if pukey_cuda::is_available() && search_episodes > 1 => {
                let mut srv = GpuEvalServer::capture(dev_idx, net, CaptureMode::ActorCritic);
                srv.serve_while(|client| {
                    let next = AtomicUsize::new(0);
                    let n_workers = search_episodes.clamp(1, 48);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = (0..n_workers)
                            .map(|_| {
                                s.spawn(|| {
                                    let backend = EvalBackend::Gpu(client);
                                    let _wg = backend.register_worker();
                                    let mut out = Vec::new();
                                    loop {
                                        let e = next.fetch_add(1, Ordering::Relaxed);
                                        if e >= search_episodes {
                                            break;
                                        }
                                        out.push(run_one(backend, e));
                                    }
                                    out
                                })
                            })
                            .collect();
                        handles
                            .into_iter()
                            .flat_map(|h| h.join().unwrap())
                            .collect()
                    })
                })
            }
            _ => {
                if search_episodes > 1 {
                    (0..search_episodes)
                        .into_par_iter()
                        .map(|e| run_one(EvalBackend::Cpu(&cpu_net), e))
                        .collect()
                } else {
                    (0..search_episodes)
                        .map(|e| run_one(EvalBackend::Cpu(&cpu_net), e))
                        .collect()
                }
            }
        };

        let mut total = OracleMatrix::default();
        for m in &per_ep {
            total.merge(m);
        }

        println!(
            "=== POLICY vs SEARCH ORACLE DISAGREEMENT (eps={search_episodes}, seed={base_seed}) ==="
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
        println!("=== SOULSHOP DISAGREEMENT BREAKDOWN ===");
        let sh_names = ["Win R1-17", "Win R18-50", "Win R51-99", "Lose Shop"];
        for (i, nm) in sh_names.iter().enumerate() {
            println!("  {nm:11} | {}", sh.regimes[i].fmt_short());
        }
        println!(
            "  Error types | Pol=BuyCom/Srch=Leave={} | Pol=BuyUnq/Srch=Leave={} | Pol=Leave/Srch=BuyCom={} | Pol=Leave/Srch=BuyUnq={} | BuyA!=BuyB={}",
            sh.pol_buy_common_srch_leave,
            sh.pol_buy_unique_srch_leave,
            sh.pol_leave_srch_buy_common,
            sh.pol_leave_srch_buy_unique,
            sh.pol_buy_srch_buy_diff,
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
}

fn print_autopsy(data: &GameData, agent: &str, diags: &[EpisodeDiag], stalled: usize) {
    let cleared: Vec<&EpisodeDiag> = diags.iter().filter(|d| d.failure.is_none()).collect();
    let failed: Vec<&FailureRecord> = diags.iter().filter_map(|d| d.failure.as_ref()).collect();
    println!(
        "=== FAILURE AUTOPSY ({agent}): cleared={}, failed={}, stalled={stalled} ===",
        cleared.len(),
        failed.len()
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
    let bust_eps: Vec<(u64, u16, i32, usize)> = cleared
        .iter()
        .filter(|ep| ep.total_busts > 0)
        .map(|ep| (ep.seed, ep.total_busts, ep.lp, ep.final_level))
        .collect();
    if !bust_eps.is_empty() {
        let shown: Vec<(u64, u16, i32, usize)> = bust_eps.iter().copied().take(16).collect();
        println!("  Bust seeds ({}): {:?}", bust_eps.len(), shown);
    }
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
    let recipe_rows = [
        ("HoH(Hell) + Blessing + Bell", k_hbb),
        ("Blessing + Bell (no HoH)", k_bb),
        ("HoH(Hell) + Blessing (no Bell)", k_hb),
        ("Blessing only", k_bo),
        ("Bell / HoH+Bell (no Blessing)", k_bell),
        ("HoH(Hell) only", k_hoh),
        ("Other / Natural", k_oth),
    ];
    for (label, cnt) in recipe_rows {
        println!(
            "    {:30}: {:5.1}% ({cnt}/{lethal})",
            label,
            (cnt as f64) * 100.0 / lt_f
        );
    }
    let k_mb = sum_u(|t| t.kill_multi_bless);
    let k_ssb = sum_u(|t| t.kill_same_slot_multi_bless);
    let k_frule = sum_u(|t| t.kill_with_fam_mult_rule);
    let k_brk = sum_u(|t| t.kill_with_breakthrough);
    let k_df = sum_u(|t| t.kill_with_double_fist);
    println!(
        "  Kill-turn modifiers: multi-Bless={:.1}% (same-slot={:.1}%), w/ Fam offense rule={:.1}%, w/ Breakthrough={:.1}%, w/ Double-Fist={:.1}%",
        (k_mb as f64) * 100.0 / lt_f,
        (k_ssb as f64) * 100.0 / lt_f,
        (k_frule as f64) * 100.0 / lt_f,
        (k_brk as f64) * 100.0 / lt_f,
        (k_df as f64) * 100.0 / lt_f,
    );

    println!(
        "  Hoarding (R81-99 rounds={late_rounds}): peak Blessing/round (0,1,2,3+)={peak_bless_hist:?} | avg peak combo (Bless+HoH+Bell)={:.2}",
        (sum_u(|t| t.late_round_peak_combo_sum) as f64) / lr_f,
    );
    let focus_tricks = [
        ("Check", TRICK_CHECK),
        ("Blessing", TRICK_DEMONS_BLESSING),
        ("Bell", TRICK_BELL_OF_CONFUSION),
        ("HoH", TRICK_HEAVEN_OR_HELL),
        ("Breakthrough", TRICK_BREAKTHROUGH),
        ("Doping", TRICK_DOPING),
    ];
    let hand_cmp: Vec<String> = focus_tricks
        .iter()
        .map(|&(nm, idx)| {
            let s_avg = cleared
                .iter()
                .map(|ep| ep.tac.late_nonlethal_card_sum[idx])
                .sum::<usize>() as f64
                / nlt_f;
            let k_avg = cleared
                .iter()
                .map(|ep| ep.tac.late_lethal_card_sum[idx])
                .sum::<usize>() as f64
                / lt_f;
            format!("{nm}={s_avg:.2}->{k_avg:.2}")
        })
        .collect();
    println!(
        "  Start-of-turn hand (setup -> kill): {}",
        hand_cmp.join(" | ")
    );

    let total_drank: usize = (0..NUM_DRINKS)
        .map(|d| {
            cleared
                .iter()
                .map(|ep| ep.tac.late_player_all_drank[d])
                .sum::<usize>()
        })
        .sum();
    let total_known_drank: usize = (0..NUM_DRINKS)
        .map(|d| {
            cleared
                .iter()
                .map(|ep| ep.tac.late_player_known_drank[d])
                .sum::<usize>()
        })
        .sum();
    println!(
        "  Player drinks chosen in R81-99 (all={total_drank}, known/opened={total_known_drank}):"
    );
    for (idx, d) in data.drinks.iter().enumerate() {
        let all_cnt: usize = cleared
            .iter()
            .map(|ep| ep.tac.late_player_all_drank[idx])
            .sum();
        let kn_cnt: usize = cleared
            .iter()
            .map(|ep| ep.tac.late_player_known_drank[idx])
            .sum();
        if all_cnt == 0 {
            continue;
        }
        println!(
            "    ID {:3} {:14} (Alc {:+}): all={:5.1}% ({all_cnt}) | known={:5.1}% ({kn_cnt})",
            d.id,
            d.name,
            d.alcohol,
            (all_cnt as f64) * 100.0 / (total_drank.max(1) as f64),
            (kn_cnt as f64) * 100.0 / (total_known_drank.max(1) as f64),
        );
    }

    let hoh_hell = sum_u(|t| t.late_hoh_hell);
    let hoh_water = sum_u(|t| t.late_hoh_water);
    println!(
        "  Late-game trick uses (R81-99, per run | HoH Hell={hoh_hell} vs Water={hoh_water}):"
    );
    for (idx, t) in data.active_tricks.iter().enumerate() {
        let uses: usize = cleared.iter().map(|ep| ep.tac.late_trick_uses[idx]).sum();
        if uses == 0 {
            continue;
        }
        let eff_sum: usize = cleared
            .iter()
            .map(|ep| ep.tac.late_trick_eff_lvl_sum[idx])
            .sum();
        let lv4: usize = cleared
            .iter()
            .map(|ep| ep.tac.late_trick_lv4_uses[idx])
            .sum();
        let pl_sum: i64 = cleared
            .iter()
            .map(|ep| ep.tac.late_trick_pl_alc_sum[idx])
            .sum();
        let u_f = uses as f64;
        println!(
            "    ID {:2} {:18}: {:.2}/run ({uses}) | eff Lv.{:.2} | Lv.4={:5.1}% | avg_pl={:.1}",
            t.id,
            t.name,
            u_f / nc,
            (eff_sum as f64) / u_f,
            (lv4 as f64) * 100.0 / u_f,
            (pl_sum as f64) / u_f,
        );
    }

    let b_acc = sum_u(|t| t.late_board_accepts);
    let b_free = sum_u(|t| t.late_board_free_rerolls);
    let b_paid = sum_u(|t| t.late_board_paid_rerolls);
    let b_tot = (b_acc + b_free + b_paid).max(1) as f64;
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
    println!(
        "  BoardReroll R81-99: accept={:.1}% ({b_acc}), free={:.1}% ({b_free}), paid={:.1}% ({b_paid})",
        (b_acc as f64) * 100.0 / b_tot,
        (b_free as f64) * 100.0 / b_tot,
        (b_paid as f64) * 100.0 / b_tot,
    );
    println!("  Discards top (all rounds): {}", top_discards.join(" | "));

    let mut fam_rows: Vec<(f64, usize, usize, i32, &str)> = data
        .fam_skills
        .iter()
        .enumerate()
        .filter_map(|(i, def)| {
            if !def.is_enabled {
                return None;
            }
            let acc: usize = cleared.iter().map(|ep| ep.tac.fam_rule_accepted[i]).sum();
            let rer: usize = cleared.iter().map(|ep| ep.tac.fam_rule_rerolled[i]).sum();
            let tot = acc + rer;
            if tot == 0 {
                return None;
            }
            Some((
                (rer as f64) * 100.0 / (tot as f64),
                rer,
                tot,
                def.id,
                def.name.as_str(),
            ))
        })
        .collect();
    fam_rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("  Fam rule reroll % (when rerollable, sorted desc):");
    for (pct, rer, tot, id, name) in fam_rows {
        println!(
            "    ID {:2} {:16}: reroll={:5.1}% ({rer}/{tot})",
            id, name, pct
        );
    }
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
        Phase::FamRuleSuggest => {
            let pending: Vec<&str> = st
                .pending_fam_rules_slice()
                .iter()
                .map(|&r| data.fam_skills[r as usize].name.as_str())
                .collect();
            format!(" pending={pending:?}")
        }
        Phase::SoulShop => {
            let offers: Vec<String> = st
                .shop_offers
                .iter()
                .filter_map(|o| {
                    o.map(|idx| {
                        format!(
                            "{}({}c)",
                            data.souls[idx].soul_id, data.souls[idx].required_coin
                        )
                    })
                })
                .collect();
            format!(" offers=[{}]", offers.join(", "))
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
    use crate::model::ModelArch;
    use pukey_sim::belief::BoardBelief;
    use pukey_sim::state::HandBuf;

    #[test]
    fn cliff_eval_empty_and_terminal_snapshots_are_zeroed_and_finite() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);

        let empty_rand = eval_cliff_snapshots(&data, None, &[], AgentMode::Random, 42);
        assert_eq!(empty_rand.agent, "random");
        assert_eq!(empty_rand.snapshots, 0);
        assert_eq!(empty_rand.rescue_clear_rate, 0.0);
        assert_eq!(empty_rand.clean_rescue_rate, 0.0);
        assert_eq!(empty_rand.round_survival_rate, 0.0);
        assert_eq!(empty_rand.mean_rounds_gained, 0.0);
        assert_eq!(empty_rand.mean_turns_per_round, 0.0);
        assert!(empty_rand.wall_secs.is_finite());

        let empty_pol = eval_cliff_snapshots(&data, Some(&net), &[], AgentMode::Policy, 42);
        assert_eq!(empty_pol.agent, "policy");
        assert_eq!(empty_pol.snapshots, 0);
        assert_eq!(empty_pol.rescue_clear_rate, 0.0);
        assert_eq!(empty_pol.clean_rescue_rate, 0.0);
        assert_eq!(empty_pol.round_survival_rate, 0.0);
        assert_eq!(empty_pol.mean_rounds_gained, 0.0);
        assert_eq!(empty_pol.mean_turns_per_round, 0.0);

        let mut term = ChallengeState::new(&data, 1);
        term.phase = Phase::Terminal { cleared: false };
        let only_term = eval_cliff_snapshots(&data, Some(&net), &[term], AgentMode::Search, 42);
        assert_eq!(only_term.agent, "search");
        assert_eq!(only_term.snapshots, 0);
        assert!(only_term.rescue_clear_rate.is_finite());
        assert!(only_term.mean_rounds_gained.is_finite());
        assert!(only_term.mean_turns_per_round.is_finite());

        let line = format_cliff_summary(&empty_rand);
        assert!(line.contains("n=0"));
        assert!(line.contains("cliff_clr="));
        assert!(line.contains("cliff_clean="));
        assert!(line.contains("cliff_surv="));
        assert!(line.contains("cliff_gain="));
        assert!(line.contains("t/R="));
        assert!(line.contains("wall="));
    }

    #[test]
    fn cliff_eval_policy_and_search_are_deterministic_and_bounded() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let cpu_net = cpu_net_from_model(&net);

        let snaps: Vec<ChallengeState> = (0..4)
            .map(|i| {
                let mut st = ChallengeState::new(&data, 100 + i as u64);
                st.lp = 0;
                if i % 2 == 1 {
                    let mut mask = [false; NUM_ACTIONS];
                    st.legal_action_mask(&data, &mut mask);
                    if let Some(act) = mask.iter().position(|&ok| ok) {
                        st.step(&data, act);
                    }
                }
                st
            })
            .collect();

        let p1 = eval_cliff_snapshots(&data, Some(&net), &snaps, AgentMode::Policy, 12345);
        let p2 = eval_cliff_snapshots(&data, Some(&net), &snaps, AgentMode::Policy, 12345);
        let p_gpu = eval_cliff_snapshots_gpu(
            &data,
            EvalBackend::Cpu(&cpu_net),
            &snaps,
            AgentMode::Policy,
            12345,
        );
        for s in [&p1, &p2, &p_gpu] {
            assert_eq!(s.agent, "policy");
            assert_eq!(s.snapshots, snaps.len());
            assert!((0.0..=1.0).contains(&s.rescue_clear_rate));
            assert!((0.0..=1.0).contains(&s.clean_rescue_rate));
            assert!((0.0..=1.0).contains(&s.round_survival_rate));
            assert!(s.clean_rescue_rate <= s.rescue_clear_rate);
            assert!(s.mean_rounds_gained.is_finite());
            assert!(s.mean_turns_per_round.is_finite());
        }
        assert_eq!(p1.rescue_clear_rate, p2.rescue_clear_rate);
        assert_eq!(p1.clean_rescue_rate, p2.clean_rescue_rate);
        assert_eq!(p1.round_survival_rate, p2.round_survival_rate);
        assert_eq!(p1.mean_rounds_gained, p2.mean_rounds_gained);
        assert_eq!(p1.mean_turns_per_round, p2.mean_turns_per_round);
        assert_eq!(p1.round_survival_rate, p_gpu.round_survival_rate);
        assert_eq!(p1.mean_rounds_gained, p_gpu.mean_rounds_gained);

        let s1 = eval_cliff_snapshots(&data, Some(&net), &snaps, AgentMode::Search, 12345);
        let s2 = eval_cliff_snapshots(&data, Some(&net), &snaps, AgentMode::Search, 12345);
        for s in [&s1, &s2] {
            assert_eq!(s.agent, "search");
            assert_eq!(s.snapshots, snaps.len());
            assert!((0.0..=1.0).contains(&s.rescue_clear_rate));
            assert!((0.0..=1.0).contains(&s.clean_rescue_rate));
            assert!((0.0..=1.0).contains(&s.round_survival_rate));
            assert!(s.clean_rescue_rate <= s.rescue_clear_rate);
            assert!(s.mean_rounds_gained.is_finite());
            assert!(s.mean_turns_per_round.is_finite());
        }
        assert_eq!(s1.rescue_clear_rate, s2.rescue_clear_rate);
        assert_eq!(s1.clean_rescue_rate, s2.clean_rescue_rate);
        assert_eq!(s1.round_survival_rate, s2.round_survival_rate);
        assert_eq!(s1.mean_rounds_gained, s2.mean_rounds_gained);
        assert_eq!(s1.mean_turns_per_round, s2.mean_turns_per_round);
    }

    #[test]
    fn cliff_eval_round_survival_distinguishes_start_round_clear_vs_bust() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;

        // Snapshot 1: guaranteed to clear Round 1 on the first glass selection, even with lp=0
        // so any subsequent bust occurs in Round 2+ and must still count as surviving Round 1.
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

        // Snapshot 2: guaranteed to bust in Round 1 on the first glass selection, even with lp=1
        // allowing a retry of Round 1 afterwards; busting in Round 1 must yield survival = 0.0.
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
        );
        assert_eq!(clear_only.snapshots, 1);
        assert_eq!(clear_only.round_survival_rate, 1.0);
        assert!(clear_only.mean_rounds_gained >= 1.0);

        let bust_only = eval_cliff_snapshots(
            &data,
            None,
            std::slice::from_ref(&snap_bust),
            AgentMode::Random,
            77,
        );
        assert_eq!(bust_only.snapshots, 1);
        assert_eq!(bust_only.round_survival_rate, 0.0);

        let mixed =
            eval_cliff_snapshots(&data, None, &[snap_clear, snap_bust], AgentMode::Random, 77);
        assert_eq!(mixed.snapshots, 2);
        assert!((mixed.round_survival_rate - 0.5).abs() < 1e-12);
    }

    #[test]
    fn cliff_eval_stalled_snapshots_never_panic_and_are_separated() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);

        let mut st_79 = ChallengeState::new(&data, 20);
        st_79.phase = Phase::DiscardExcess;
        st_79.turn_in_round = 79;
        st_79.hand_limit = 2;
        st_79.hand = HandBuf::from_slice(
            &[pukey_sim::state::HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            }; 3],
        );
        let mut st_80 = ChallengeState::new(&data, 21);
        st_80.turn_in_round = 80;
        let mut st_81 = ChallengeState::new(&data, 22);
        st_81.turn_in_round = 81;

        let all_stalled = [st_80.clone(), st_81.clone()];
        for mode in [
            AgentMode::Random,
            AgentMode::Policy,
            AgentMode::Search,
            AgentMode::Mcts(4),
        ] {
            let s = eval_cliff_snapshots(&data, Some(&net), &all_stalled, mode, 11);
            assert_eq!(s.snapshots, 0);
            assert_eq!(s.stalled, 2);
            assert_eq!(s.rescue_clear_rate, 0.0);
        }

        let mid_and_pre = [st_79, st_80, st_81];
        for mode in [
            AgentMode::Random,
            AgentMode::Policy,
            AgentMode::Search,
            AgentMode::Mcts(4),
        ] {
            let s = eval_cliff_snapshots(&data, Some(&net), &mid_and_pre, mode, 11);
            assert_eq!(s.snapshots, 0);
            assert_eq!(s.stalled, 3);
            assert!(format_cliff_summary(&s).contains("stalled=3"));
        }

        let valid_sum = EvalSummary {
            agent: "policy".to_string(),
            episodes: 1,
            stalled: 1,
            mean_round: 1.0,
            median_round: 1.0,
            max_round: 1,
            clear_rate: 0.0,
            zero_death_rate: 0.0,
            mean_final_level: 1.0,
            mean_final_coins: 0.0,
            mean_lp_remaining: 0.0,
            mean_turns_per_round: 1.0,
            total_steps: 1,
            wall_secs: 0.0,
        };
        let empty_sum = EvalSummary {
            episodes: 0,
            stalled: 2,
            clear_rate: 1.0,
            ..valid_sum.clone()
        };
        assert!(!is_better_eval(&empty_sum, &valid_sum));
        assert!(is_better_eval(&valid_sum, &empty_sum));
    }

    #[test]
    fn eval_greedy_policy_batched_matches_unbatched_and_traced() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let cpu_net = cpu_net_from_model(&net);
        let (batched8, b8_diags) =
            eval_greedy_policy(&data, EvalBackend::Cpu(&cpu_net), 8, 777, None);
        let (unbatched7, u7_diags) =
            eval_greedy_policy(&data, EvalBackend::Cpu(&cpu_net), 7, 777, None);
        let (traced, _) = eval_greedy_policy(&data, EvalBackend::Cpu(&cpu_net), 1, 777, Some(999));
        let (single0, s0_diags) =
            eval_greedy_policy(&data, EvalBackend::Cpu(&cpu_net), 1, 777, None);
        assert_eq!(batched8.episodes + batched8.stalled, 8);
        assert_eq!(unbatched7.episodes + unbatched7.stalled, 7);
        for d7 in &u7_diags {
            let d8 = b8_diags
                .iter()
                .find(|d| d.seed == d7.seed)
                .expect("matching seed in batched8");
            assert_eq!(d8.coins, d7.coins);
            assert_eq!(d8.lp, d7.lp);
        }
        assert_eq!(traced.episodes, single0.episodes);
        assert_eq!(traced.stalled, single0.stalled);
        assert_eq!(traced.clear_rate, single0.clear_rate);
        assert_eq!(traced.mean_round, single0.mean_round);
        if single0.episodes == 1 {
            assert_eq!(b8_diags[0].coins, s0_diags[0].coins);
            assert_eq!(b8_diags[0].lp, s0_diags[0].lp);
        }

        // Direct check: fast_forward_eval_ep stops with Stalled when forced discard enters turn 80.
        let mut st_79 = ChallengeState::new(&data, 20);
        st_79.phase = Phase::DiscardExcess;
        st_79.turn_in_round = 79;
        st_79.hand_limit = 2;
        st_79.hand = HandBuf::from_slice(
            &[pukey_sim::state::HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            }; 3],
        );
        let mut ep = EvalEp {
            ep_idx: 0,
            st: st_79,
            tracker: EpTracker::default(),
            obs: [0.0; OBS_DIM],
            mask: [false; NUM_ACTIONS],
            turns: 0,
            steps: 0,
            outcome: None,
        };
        fast_forward_eval_ep(&data, &mut ep);
        assert_eq!(ep.st.turn_in_round, 80);
        assert!(matches!(ep.outcome, Some(EpOutcome::Stalled)));
    }
}
