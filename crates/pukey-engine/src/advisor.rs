//! Strictly Fair-Play advisor session bridging public game snapshots to Expectimax Search.
//! Never accepts hidden post-shuffle glass identities; maintains exact Bayesian `BoardBelief`
//! from the pre-shuffle sorted multiset plus player-visible reveals/overrides only.

use anyhow::{Context, Result, bail};
use pukey_sim::action::CardKind;
use pukey_sim::belief::BoardBelief;
use pukey_sim::data::{NUM_ACTIVE_TRICKS, NUM_DRINKS, SoulCategory};
use pukey_sim::obs::{
    GLOBAL_DIM, OBS_DIM, SLOT_CERTAIN_OFFSET, SLOT_DIM, SLOT_EXP_ALC_OFFSET,
    SLOT_FIRST_PICK_OFFSET, SLOT_INTACT_OFFSET, SLOT_P_BUST_OFFSET, SLOT_P_FAM_KILL_OFFSET,
};
use pukey_sim::state::{
    ChallengeState, HandBuf, HandCard, TRICK_BELL_OF_CONFUSION, TRICK_DOUBLE_FIST, TRICK_PUKEY_KISS,
};
use pukey_sim::{Action, GameData, Phase, Rng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::search::{LeafCache, SearchAdvice, SearchBackend, advise_cached};

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct LiveHandCard {
    pub skill_id: i32,
    #[serde(default = "default_remain_turns")]
    pub remain_turns: i8,
    #[serde(default)]
    pub sealed: bool,
    #[serde(default)]
    pub selected: bool,
}

fn default_remain_turns() -> i8 {
    -1
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct LiveGlass {
    pub intact: bool,
    pub opened: bool,
    #[serde(default = "default_one_i32")]
    pub mult: i32,
    /// Set ONLY when revealed to player by Check / Cheer (original pre-override identity).
    #[serde(default)]
    pub known_drink_id: Option<i32>,
    /// Set ONLY when replaced in-place by Heaven or Hell (replaces slot without revealing old card).
    #[serde(default)]
    pub overridden_drink_id: Option<i32>,
}

fn default_one_i32() -> i32 {
    1
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct LiveRoundModifiers {
    #[serde(default)]
    pub alcohol_max_bonus: i32,
    #[serde(default)]
    pub free_change_bonus: i32,
    #[serde(default)]
    pub hand_limit_bonus: i32,
    #[serde(default)]
    pub req_alcohol_offset: i32,
    #[serde(default = "default_one_f32")]
    pub coin_multiplier: f32,
    #[serde(default)]
    pub drink_boosts: BTreeMap<i32, f32>,
}

impl Default for LiveRoundModifiers {
    fn default() -> Self {
        Self {
            alcohol_max_bonus: 0,
            free_change_bonus: 0,
            hand_limit_bonus: 0,
            req_alcohol_offset: 0,
            coin_multiplier: 1.0,
            drink_boosts: BTreeMap::new(),
        }
    }
}

fn default_one_f32() -> f32 {
    1.0
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayMode {
    #[default]
    Full,
    WinRate,
    Off,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct LiveStateSnapshot {
    pub seq: u64,
    #[serde(default)]
    pub overlay_mode: OverlayMode,
    pub phase: String,
    pub board_gen: u64,
    pub round: usize,
    #[serde(default)]
    pub turn_in_round: u16,
    #[serde(default = "default_one_usize")]
    pub player_level: usize,
    #[serde(default)]
    pub total_battle_xp: i32,
    #[serde(default)]
    pub run_alcohol_consumed: i32,
    pub player_alcohol: i32,
    pub player_alcohol_max: i32,
    #[serde(default)]
    pub persistent_alcohol_max_bonus: i32,
    pub fam_alcohol: i32,
    #[serde(default)]
    pub fam_alcohol_max: Option<i32>,
    pub lp: i32,
    #[serde(default)]
    pub max_lp: Option<i32>,
    #[serde(default)]
    pub ui_reroll_cost: Option<i32>,
    #[serde(default)]
    pub hook_events: Vec<String>,
    #[serde(default)]
    pub total_busts: Option<u16>,
    pub coins: i32,
    #[serde(default)]
    pub hand_limit: Option<i32>,
    #[serde(default)]
    pub fam_rule_gauge: i32,
    #[serde(default)]
    pub fam_rule_gauge_known: Option<bool>,
    #[serde(default)]
    pub reroll_count: i32,
    #[serde(default)]
    pub free_changes_left: i32,
    #[serde(default)]
    pub double_fist_remaining: u8,
    #[serde(default)]
    pub double_fist_proc_pct: u8,
    #[serde(default)]
    pub first_player_pick: Option<usize>,
    #[serde(default)]
    pub bell_of_confusion_active: bool,
    #[serde(default)]
    pub bell_proc_pct: u8,
    #[serde(default)]
    pub skip_player_pick: bool,
    #[serde(default)]
    pub pukey_kiss_active: bool,
    #[serde(default)]
    pub pukey_kiss_keep_checks: i32,
    #[serde(default)]
    pub pending_draw_checks: i32,
    #[serde(default)]
    pub pending_doping_casts: [u8; 4],
    #[serde(default)]
    pub locked_trick_skill_id: Option<i32>,
    #[serde(default)]
    pub req_alcohol_addition: i32,
    #[serde(default)]
    pub trick_coin_cost: i32,
    #[serde(default)]
    pub fam_change_count: u8,
    #[serde(default)]
    pub pending_fam_base_cost: Option<i32>,
    #[serde(default)]
    pub round_femme_penalty: Option<i32>,
    #[serde(default)]
    pub challenge_level4_battle: Option<bool>,
    #[serde(default)]
    pub unlocked_drink_ids: Vec<i32>,
    #[serde(default)]
    pub skill_ranks: BTreeMap<i32, u8>,
    #[serde(default)]
    pub owned_unique_soul_ids: Vec<String>,
    #[serde(default)]
    pub active_fam_rule_ids: Vec<i32>,
    #[serde(default)]
    pub pending_fam_rule_ids: Vec<i32>,
    #[serde(default)]
    pub hand: Vec<LiveHandCard>,
    #[serde(default)]
    pub discard_selection_uncertain: bool,
    #[serde(default)]
    pub dealt_drink_ids: [Option<i32>; 3],
    #[serde(default)]
    pub glasses: [LiveGlass; 3],
    #[serde(default)]
    pub shop_is_lose: bool,
    #[serde(default)]
    pub trip_death_pending: Option<bool>,
    #[serde(default)]
    pub hoh_attribution_ambiguous: bool,
    #[serde(default)]
    pub hoh_board_unattributed: bool,
    #[serde(default)]
    pub shop_searches_left: i32,
    #[serde(default)]
    pub shop_total_offers: Option<usize>,
    #[serde(default)]
    pub shop_scanned_soul_ids: Vec<Option<String>>,
    #[serde(default)]
    pub force_shop_advise: bool,
    #[serde(default)]
    pub passive_totals: Option<LiveRoundModifiers>,
    #[serde(default)]
    pub round_mods: LiveRoundModifiers,
    #[serde(default)]
    pub next_round_mods: LiveRoundModifiers,
    #[serde(default)]
    pub pending_next_round_soul_ids: Vec<String>,
    #[serde(default)]
    pub next_round_draw_soul_id: Option<String>,
    #[serde(default)]
    pub next_round_draw_count: usize,
}

impl LiveStateSnapshot {
    pub fn has_missing_opened_glass_id(&self) -> bool {
        matches!(self.phase.as_str(), "TrickPhase" | "SelectGlass")
            && self.glasses.iter().any(|g| {
                g.intact
                    && g.opened
                    && g.known_drink_id.is_none()
                    && g.overridden_drink_id.is_none()
            })
    }
}

fn default_one_usize() -> usize {
    1
}

#[derive(Debug, Clone, Serialize)]
pub struct EvalSnapshot {
    pub p_clear: f32,
    pub p_nd: f32,
    pub v_round: f32,
    pub v_rounds: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct DrinkProb {
    pub drink_id: i32,
    pub name: String,
    pub alcohol: i32,
    pub prob: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct SlotBeliefSummary {
    pub slot: usize,
    pub intact: bool,
    pub opened: bool,
    pub first_pick: bool,
    pub mult: i32,
    pub certain: bool,
    pub expected_alc: f32,
    pub p_player_bust: f32,
    pub p_fam_kill: f32,
    pub top_drinks: Vec<DrinkProb>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActionRecommendation {
    pub action: usize,
    pub label: String,
    pub slot: Option<usize>,
    #[serde(default)]
    pub equiv_slots: Vec<usize>,
    pub prob: f32,
    pub utility: f32,
    pub delta_p_clear: f32,
    pub p_clear: f32,
    pub p_nd: f32,
    pub v_round: f32,
    pub bust: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShopOfferSummary {
    pub slot: usize,
    pub soul_id: String,
    pub name: String,
    pub category: String,
    pub cost: i32,
    pub buy_recommended: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShopSummary {
    pub scanned: usize,
    pub total: usize,
    pub searches_left: i32,
    pub headline: String,
    pub offers: Vec<ShopOfferSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdviceOutput {
    pub seq: u64,
    pub status: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    pub round: usize,
    pub phase: String,
    pub eval: Option<EvalSnapshot>,
    pub best_action: Option<ActionRecommendation>,
    pub recommendations: Vec<ActionRecommendation>,
    pub slots: Vec<SlotBeliefSummary>,
    pub shop: Option<ShopSummary>,
    pub search_ms: f64,
}

/// Stateful Fair-Play advisor session tracking `BoardBelief` and `LeafCache` across live turns.
pub struct AdvisorSession {
    last_seq: u64,
    board_gen: u64,
    belief: BoardBelief,
    belief_locked: bool,
    cache: LeafCache,
}

impl Default for AdvisorSession {
    fn default() -> Self {
        Self::new()
    }
}

impl AdvisorSession {
    pub fn new() -> Self {
        Self {
            last_seq: 0,
            board_gen: u64::MAX,
            belief: BoardBelief::from_dealt([0; 3]),
            belief_locked: false,
            cache: LeafCache::new(),
        }
    }

    pub fn process_snapshot<B: SearchBackend>(
        &mut self,
        data: &GameData,
        backend: B,
        snap: &LiveStateSnapshot,
    ) -> AdviceOutput {
        let start = std::time::Instant::now();
        match self.process_inner(data, backend, snap, start) {
            Ok(out) => out,
            Err(err) => AdviceOutput {
                seq: snap.seq,
                status: "error".to_string(),
                message: format!("{err:#}"),
                warning: None,
                round: snap.round,
                phase: snap.phase.clone(),
                eval: None,
                best_action: None,
                recommendations: Vec::new(),
                slots: Vec::new(),
                shop: None,
                search_ms: start.elapsed().as_secs_f64() * 1000.0,
            },
        }
    }

    fn process_inner<B: SearchBackend>(
        &mut self,
        data: &GameData,
        backend: B,
        snap: &LiveStateSnapshot,
        start: std::time::Instant,
    ) -> Result<AdviceOutput> {
        if snap.seq < self.last_seq {
            self.board_gen = u64::MAX;
            self.belief_locked = false;
        }
        self.last_seq = snap.seq;

        if let Some(wait_msg) = waiting_phase_message(&snap.phase) {
            if snap.phase == "Idle" {
                self.belief_locked = false;
            }
            return Ok(waiting_output(snap, wait_msg, start));
        }

        let phase = parse_phase(&snap.phase)?;
        if matches!(phase, Phase::Terminal { .. }) {
            self.belief_locked = false;
            let cleared = matches!(phase, Phase::Terminal { cleared: true });
            return Ok(AdviceOutput {
                seq: snap.seq,
                status: "terminal".to_string(),
                message: if cleared {
                    "Round 99 Cleared!".to_string()
                } else {
                    "Run Ended".to_string()
                },
                warning: None,
                round: snap.round,
                phase: snap.phase.clone(),
                eval: Some(EvalSnapshot {
                    p_clear: if cleared { 1.0 } else { 0.0 },
                    p_nd: if cleared && snap.total_busts == Some(0) {
                        1.0
                    } else {
                        0.0
                    },
                    v_round: if cleared { 1.0 } else { 0.0 },
                    v_rounds: 0.0,
                }),
                best_action: None,
                recommendations: Vec::new(),
                slots: Vec::new(),
                shop: None,
                search_ms: start.elapsed().as_secs_f64() * 1000.0,
            });
        }

        let is_board = matches!(
            phase,
            Phase::BoardReroll | Phase::TrickPhase | Phase::SelectGlass
        );
        if is_board {
            if snap.hoh_attribution_ambiguous || snap.hoh_board_unattributed {
                return Ok(AdviceOutput {
                    seq: snap.seq,
                    status: "waiting".to_string(),
                    message:
                        "Ambiguous Heaven or Hell slot attribution; holding advice for this board"
                            .to_string(),
                    warning: Some("WARN: Ambiguous Heaven or Hell slot attribution".to_string()),
                    round: snap.round,
                    phase: snap.phase.clone(),
                    eval: None,
                    best_action: None,
                    recommendations: Vec::new(),
                    slots: Vec::new(),
                    shop: None,
                    search_ms: start.elapsed().as_secs_f64() * 1000.0,
                });
            }
            if snap.has_missing_opened_glass_id() {
                return Ok(waiting_output(
                    snap,
                    "Waiting for opened glass drink data...",
                    start,
                ));
            }
            self.update_belief(data, snap, phase);
            if !self.belief_locked {
                return Ok(waiting_output(
                    snap,
                    "Waiting for next board deal to lock pre-shuffle drinks",
                    start,
                ));
            }
            if phase != Phase::BoardReroll && !snap.glasses.iter().any(|g| g.intact) {
                return Ok(waiting_output(
                    snap,
                    "Waiting for active board glasses...",
                    start,
                ));
            }
        }

        if phase == Phase::SoulShop {
            self.belief_locked = false;
            let total = expected_shop_offers(snap);
            let scanned = snap
                .shop_scanned_soul_ids
                .iter()
                .flatten()
                .filter(|id| !id.is_empty())
                .count();
            if snap.shop_searches_left > 0 && scanned < total && !snap.force_shop_advise {
                let warning = live_state_warning(snap, phase);
                let message = if warning.is_some()
                    && snap.shop_is_lose
                    && snap.trip_death_pending.is_none()
                {
                    format!(
                        "Inspect all Souls in room ({scanned}/{total}) [F7: advise now] | WARN: END05 TripDeath unknown"
                    )
                } else {
                    format!("Inspect all Souls in room ({scanned}/{total}) [F7: advise now]")
                };
                return Ok(AdviceOutput {
                    seq: snap.seq,
                    status: "scanning".to_string(),
                    message,
                    warning,
                    round: snap.round,
                    phase: snap.phase.clone(),
                    eval: None,
                    best_action: None,
                    recommendations: Vec::new(),
                    slots: Vec::new(),
                    shop: Some(build_scanning_shop_summary(data, snap, scanned, total)),
                    search_ms: start.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }

        if phase == Phase::DiscardExcess && snap.discard_selection_uncertain {
            return Ok(waiting_output(
                snap,
                "Waiting for discard selection...",
                start,
            ));
        }

        let st = self.reconstruct_state(data, snap, phase)?;
        if phase == Phase::SelectGlass
            && (st.skip_player_pick
                || !(0..3).any(|s| st.glass_intact[s] && st.first_player_pick != Some(s)))
        {
            return Ok(waiting_output(
                snap,
                "Waiting for Cheer resolution...",
                start,
            ));
        }
        if phase == Phase::DiscardExcess && st.hand.len() <= st.hand_limit as usize {
            let msg = if snap.hand.iter().any(|c| c.selected) {
                "Waiting for discard confirmation..."
            } else {
                "Hand within limit; waiting for next phase..."
            };
            return Ok(waiting_output(snap, msg, start));
        }
        if phase == Phase::FamRuleSuggest && st.pending_fam_rules_len == 0 {
            return Ok(waiting_output(
                snap,
                "Waiting for Fam rule suggestion...",
                start,
            ));
        }

        let advice = advise_cached(data, backend, &st, &mut self.cache);
        Ok(self.format_advice(
            data,
            snap,
            &st,
            &advice,
            start.elapsed().as_secs_f64() * 1000.0,
        ))
    }

    fn update_belief(&mut self, data: &GameData, snap: &LiveStateSnapshot, phase: Phase) {
        if snap.board_gen != self.board_gen {
            self.board_gen = snap.board_gen;
            self.belief_locked = false;
        }

        let dealt_res: Option<[u8; 3]> = (|| {
            let d0 = data.find_drink_index_by_id(snap.dealt_drink_ids[0]?)? as u8;
            let d1 = data.find_drink_index_by_id(snap.dealt_drink_ids[1]?)? as u8;
            let d2 = data.find_drink_index_by_id(snap.dealt_drink_ids[2]?)? as u8;
            Some([d0, d1, d2])
        })();

        if let Some(dealt) = dealt_res {
            let fresh = BoardBelief::from_dealt(dealt);
            if phase == Phase::BoardReroll
                || !self.belief_locked
                || fresh.multiset_drinks != self.belief.multiset_drinks
            {
                self.belief = fresh;
                self.belief_locked = true;
            }
        } else if !self.belief_locked {
            // Mid-board attachment: lock only if every slot was already explicitly revealed.
            let full_revealed: Option<[u8; 3]> = (|| {
                let g0 = snap.glasses[0]
                    .known_drink_id
                    .or(snap.glasses[0].overridden_drink_id)?;
                let g1 = snap.glasses[1]
                    .known_drink_id
                    .or(snap.glasses[1].overridden_drink_id)?;
                let g2 = snap.glasses[2]
                    .known_drink_id
                    .or(snap.glasses[2].overridden_drink_id)?;
                Some([
                    data.find_drink_index_by_id(g0)? as u8,
                    data.find_drink_index_by_id(g1)? as u8,
                    data.find_drink_index_by_id(g2)? as u8,
                ])
            })();
            if let Some(rev) = full_revealed {
                self.belief = BoardBelief::from_dealt(rev);
                if phase != Phase::BoardReroll {
                    for (s, &d_idx) in rev.iter().enumerate() {
                        self.belief.observe_original_slot(s, d_idx);
                    }
                }
                self.belief_locked = true;
            }
        }

        if !self.belief_locked || phase == Phase::BoardReroll {
            return;
        }
        for (s, g) in snap.glasses.iter().enumerate() {
            if let Some(known_id) = g.known_drink_id
                && let Some(d_idx) = data.find_drink_index_by_id(known_id)
            {
                let d = d_idx as u8;
                if self.belief.can_observe_original_slot(s, d) {
                    self.belief.observe_original_slot(s, d);
                } else {
                    self.belief.set_override(s, d);
                }
            }
            if let Some(ovr_id) = g.overridden_drink_id
                && let Some(d_idx) = data.find_drink_index_by_id(ovr_id)
            {
                self.belief.set_override(s, d_idx as u8);
            }
        }
    }

    fn reconstruct_state(
        &self,
        data: &GameData,
        snap: &LiveStateSnapshot,
        phase: Phase,
    ) -> Result<ChallengeState> {
        let mut st = ChallengeState::new(data, 1);
        st.rng = Rng::new(snap.seq.wrapping_add(1));
        st.phase = phase;
        st.round = snap.round.clamp(1, data.challenge.rounds.len());
        st.milestone_retry_cleared = match snap.challenge_level4_battle {
            Some(false) => st.is_level4_milestone(data),
            Some(true) | None => false,
        };
        st.turn_in_round = snap.turn_in_round;
        st.player_level = snap.player_level.clamp(1, data.player_levels.len());
        st.total_battle_xp = snap.total_battle_xp.max(0);
        st.run_alcohol_consumed = snap.run_alcohol_consumed.max(0);
        st.persistent_alcohol_max_bonus = snap.persistent_alcohol_max_bonus;
        st.player_alcohol = snap.player_alcohol.max(0);
        st.fam_alcohol = snap.fam_alcohol.max(0);
        st.fam_alcohol_max = snap
            .fam_alcohol_max
            .unwrap_or_else(|| data.challenge_fam_alcohol_max(st.round))
            .max(1);
        st.max_lp = snap
            .max_lp
            .unwrap_or_else(|| data.player_level(st.player_level).lp)
            .clamp(0, 5);
        st.lp = snap.lp.clamp(0, st.max_lp);
        st.total_busts = snap
            .total_busts
            .unwrap_or_else(|| (st.max_lp - st.lp).max(0) as u16);
        st.coins = snap.coins.clamp(0, data.max_coins);

        st.unlocked_drinks = 0;
        for &d_id in &snap.unlocked_drink_ids {
            if let Some(d_idx) = data.find_drink_index_by_id(d_id) {
                st.set_drink_unlocked(d_idx);
            }
        }
        if st.unlocked_drinks == 0 {
            for &d_idx in &data.initial_unlocked_drinks {
                st.set_drink_unlocked(d_idx);
            }
        }

        st.skill_ranks = [0; NUM_ACTIVE_TRICKS];
        for (&sk_id, &rk) in &snap.skill_ranks {
            if let Some(sk_idx) = find_active_trick_idx(data, sk_id) {
                st.skill_ranks[sk_idx] = rk.min(3);
            }
        }

        let mut passive_alc_bonus = 0i32;
        let mut passive_hand_bonus = 0i32;
        let mut passive_fc_bonus = 0i32;
        st.owned_unique_souls = 0;
        for soul_id in &snap.owned_unique_soul_ids {
            if let Some(s_idx) = data.find_soul_index_by_id(soul_id) {
                let s = &data.souls[s_idx];
                if s.category != SoulCategory::Common {
                    if s_idx < 64 {
                        st.insert_owned_soul(s_idx);
                    }
                    passive_alc_bonus += s.passive_alcohol_max_bonus;
                    passive_hand_bonus += s.passive_hand_limit_bonus;
                    passive_fc_bonus += s.passive_free_change_bonus;
                }
            }
        }
        if let Some(pt) = &snap.passive_totals {
            st.passive_alcohol_max_bonus = pt.alcohol_max_bonus;
            st.passive_hand_limit_bonus = pt.hand_limit_bonus;
            st.passive_free_change_bonus = pt.free_change_bonus;
        } else {
            st.passive_alcohol_max_bonus = passive_alc_bonus;
            st.passive_hand_limit_bonus = passive_hand_bonus;
            st.passive_free_change_bonus = passive_fc_bonus;
        }

        let lvl_def = data.player_level(st.player_level);
        st.round_alc_bonus = snap.round_mods.alcohol_max_bonus;
        st.round_free_change_bonus = snap.round_mods.free_change_bonus;
        st.round_req_alcohol_offset = snap.round_mods.req_alcohol_offset;
        st.round_coin_multiplier = snap.round_mods.coin_multiplier.max(1.0);
        st.round_drink_boosts = [1.0; NUM_DRINKS];
        for (&d_id, &mult) in &snap.round_mods.drink_boosts {
            if let Some(d_idx) = data.find_drink_index_by_id(d_id) {
                st.round_drink_boosts[d_idx] = mult.max(1.0);
            }
        }

        if !snap.pending_next_round_soul_ids.is_empty() {
            st.next_round_alc_bonus = 0;
            st.next_round_req_offset = 0;
            st.next_round_coin_mult = 1.0;
            st.next_round_free_change = 0;
            st.next_round_draw_count = 0;
            st.next_round_draw_soul = None;
            st.next_round_drink_boosts = [1.0; NUM_DRINKS];
            for soul_id in &snap.pending_next_round_soul_ids {
                if let Some(s_idx) = data.find_soul_index_by_id(soul_id) {
                    let s = &data.souls[s_idx];
                    st.next_round_alc_bonus += s.next_alcohol_max_bonus;
                    st.next_round_req_offset += s.next_req_alcohol_offset;
                    if s.next_coin_multiplier != 1.0 {
                        st.next_round_coin_mult *= s.next_coin_multiplier;
                    }
                    st.next_round_free_change += s.next_free_change_bonus;
                    if !s.next_draw_candidates.is_empty() && s.next_draw_count > 0 {
                        st.next_round_draw_soul = Some(s_idx as u8);
                        st.next_round_draw_count += s.next_draw_count;
                    }
                    for &(d_idx, mult) in &s.next_drink_boosts {
                        if d_idx < NUM_DRINKS {
                            st.next_round_drink_boosts[d_idx] *= mult;
                        }
                    }
                }
            }
        } else {
            st.next_round_alc_bonus = snap.next_round_mods.alcohol_max_bonus;
            st.next_round_req_offset = snap.next_round_mods.req_alcohol_offset;
            st.next_round_coin_mult = snap.next_round_mods.coin_multiplier.max(1.0);
            st.next_round_free_change = snap.next_round_mods.free_change_bonus;
            st.next_round_draw_count = snap.next_round_draw_count;
            st.next_round_draw_soul = snap
                .next_round_draw_soul_id
                .as_deref()
                .and_then(|id| data.find_soul_index_by_id(id))
                .map(|idx| idx as u8);
            st.next_round_drink_boosts = [1.0; NUM_DRINKS];
            for (&d_id, &mult) in &snap.next_round_mods.drink_boosts {
                if let Some(d_idx) = data.find_drink_index_by_id(d_id) {
                    st.next_round_drink_boosts[d_idx] = mult.max(1.0);
                }
            }
        }

        let base_alc_max =
            (lvl_def.alcohol_max + st.passive_alcohol_max_bonus + st.persistent_alcohol_max_bonus)
                .clamp(0, data.max_alcohol_max);
        let pre_femme = (lvl_def.alcohol_max
            + st.passive_alcohol_max_bonus
            + st.persistent_alcohol_max_bonus
            + st.round_alc_bonus)
            .clamp(0, data.max_alcohol_max);
        st.base_player_alcohol_max = base_alc_max;
        st.round_femme_penalty = snap
            .round_femme_penalty
            .unwrap_or_else(|| (pre_femme - snap.player_alcohol_max).max(0));
        st.player_alcohol_max = snap.player_alcohol_max.clamp(0, data.max_alcohol_max);

        st.hand_limit = snap
            .hand_limit
            .unwrap_or_else(|| {
                lvl_def.hand_limit + st.passive_hand_limit_bonus + snap.round_mods.hand_limit_bonus
            })
            .clamp(1, 10);

        st.fam_rule_gauge = snap.fam_rule_gauge.max(0);
        st.reroll_count = snap.reroll_count.max(0);
        st.free_changes_left = snap.free_changes_left.max(0);

        st.clear_active_fam_rules();
        for &r_id in &snap.active_fam_rule_ids {
            if let Some(r_idx) = find_fam_skill_idx(data, r_id) {
                st.add_active_fam_rule(r_idx);
            }
        }

        let mut pending = Vec::with_capacity(2);
        for &r_id in snap.pending_fam_rule_ids.iter().take(2) {
            if let Some(r_idx) = find_fam_skill_idx(data, r_id) {
                pending.push(r_idx);
            }
        }
        st.set_pending_fam_rules(&pending);
        st.fam_change_count = snap.fam_change_count;
        st.pending_fam_base_cost = snap
            .pending_fam_base_cost
            .unwrap_or_else(|| infer_fam_base_cost(data, &st, &pending));

        st.hand = HandBuf::new();
        if phase != Phase::SoulShop {
            for hc in &snap.hand {
                if let Some(kind) = card_kind_from_skill_id(data, hc.skill_id) {
                    if phase == Phase::DiscardExcess && hc.selected {
                        let gain = st.scaled_coin_gain(data.hand_discard_coin_per_card);
                        st.coins = st.coins.saturating_add(gain).clamp(0, data.max_coins);
                        continue;
                    }
                    st.hand.push(HandCard {
                        kind,
                        remain_turns: hc.remain_turns,
                        sealed: hc.sealed,
                    });
                }
            }
        }

        st.locked_trick_type = snap
            .locked_trick_skill_id
            .and_then(|id| find_active_trick_idx(data, id))
            .map(|idx| idx as u8);
        if st.has_active_fam_rule(pukey_sim::state::FAM_LIMIT) && st.locked_trick_type.is_none() {
            let mut unique_unsealed: Option<u8> = None;
            let mut multiple = false;
            for card in st.hand.iter() {
                if !card.sealed
                    && let CardKind::Active(idx) = card.kind
                {
                    match unique_unsealed {
                        None => unique_unsealed = Some(idx),
                        Some(prev) if prev == idx => {}
                        Some(_) => {
                            multiple = true;
                            break;
                        }
                    }
                }
            }
            if !multiple {
                st.locked_trick_type = unique_unsealed;
            }
        }
        st.req_alcohol_addition = snap.req_alcohol_addition;
        st.trick_coin_cost = snap.trick_coin_cost;

        st.first_player_pick = snap.first_player_pick.filter(|&s| s < 3);
        st.double_fist_remaining = if st.first_player_pick.is_some() {
            1
        } else {
            snap.double_fist_remaining.min(2)
        };
        st.double_fist_proc_pct = if st.double_fist_remaining > 0 && snap.double_fist_proc_pct == 0
        {
            let r = st.effective_rank(data, TRICK_DOUBLE_FIST) as usize;
            data.active_tricks[TRICK_DOUBLE_FIST].proc_percent[r].clamp(0, 100) as u8
        } else {
            snap.double_fist_proc_pct
        };
        st.bell_of_confusion_active = snap.bell_of_confusion_active;
        st.bell_proc_pct = if st.bell_of_confusion_active && snap.bell_proc_pct == 0 {
            let r = st.effective_rank(data, TRICK_BELL_OF_CONFUSION) as usize;
            data.active_tricks[TRICK_BELL_OF_CONFUSION].proc_percent[r].clamp(0, 100) as u8
        } else {
            snap.bell_proc_pct
        };
        st.skip_player_pick = snap.skip_player_pick;
        st.pukey_kiss_active = snap.pukey_kiss_active;
        st.pukey_kiss_keep_checks = if st.pukey_kiss_active && snap.pukey_kiss_keep_checks == 0 {
            let r = st.effective_rank(data, TRICK_PUKEY_KISS) as usize;
            data.active_tricks[TRICK_PUKEY_KISS].secondary_value[r]
        } else {
            snap.pukey_kiss_keep_checks
        };
        st.pending_draw_checks = snap.pending_draw_checks;
        st.pending_doping_casts = snap.pending_doping_casts;

        if matches!(
            phase,
            Phase::BoardReroll | Phase::TrickPhase | Phase::SelectGlass
        ) {
            st.belief = self.belief;
            let worlds = st.belief.consistent_worlds();
            let rep = worlds
                .as_slice()
                .first()
                .map(|w| w.0)
                .unwrap_or(self.belief.multiset_drinks);
            st.glass_drinks = rep;
            if phase == Phase::BoardReroll {
                st.glass_intact = [true; 3];
                st.glass_opened = [false; 3];
                st.glass_mult = [1; 3];
            } else {
                for (s, g) in snap.glasses.iter().enumerate() {
                    st.glass_intact[s] = g.intact;
                    st.glass_opened[s] = g.opened;
                    st.glass_mult[s] = g.mult.max(1);
                }
                if let Some(fp) = st.first_player_pick {
                    st.glass_intact[fp] = true;
                }
            }
        } else {
            st.belief = BoardBelief::from_dealt([0; 3]);
            st.glass_intact = [false; 3];
            st.glass_opened = [false; 3];
            st.glass_mult = [1; 3];
        }

        st.shop_is_lose = snap.shop_is_lose;
        st.shop_searches_left = snap.shop_searches_left.max(0);
        st.shop_offers = [None; 3];
        st.trip_death_pending =
            snap.trip_death_pending.unwrap_or(false) && phase == Phase::SoulShop && st.shop_is_lose;
        if phase == Phase::SoulShop {
            for (k, id_opt) in snap.shop_scanned_soul_ids.iter().take(3).enumerate() {
                if let Some(id) = id_opt
                    && !id.is_empty()
                {
                    let s_idx = data
                        .find_soul_index_by_id(id)
                        .with_context(|| format!("Unknown soul ID '{id}'"))?;
                    if data.souls[s_idx].category != SoulCategory::Common && st.owns_soul(s_idx) {
                        continue;
                    }
                    st.shop_offers[k] = Some(s_idx);
                }
            }
        }

        Ok(st)
    }

    fn format_advice(
        &self,
        data: &GameData,
        snap: &LiveStateSnapshot,
        st: &ChallengeState,
        advice: &SearchAdvice,
        search_ms: f64,
    ) -> AdviceOutput {
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(data, &mut obs);

        let baseline_pc = advice.root_p_clear;
        let recs: Vec<ActionRecommendation> = advice
            .candidates
            .iter()
            .map(|c| {
                let act_enum = Action::from_index(c.action);
                let equiv_slots: Vec<usize> = (0..3)
                    .filter(|&s| (c.equiv_mask & (1u8 << s)) != 0)
                    .collect();
                ActionRecommendation {
                    action: c.action,
                    label: format_action_label(data, st, act_enum, &equiv_slots),
                    slot: action_target_slot(act_enum),
                    equiv_slots,
                    prob: c.prob,
                    utility: c.utility,
                    delta_p_clear: c.p_clear - baseline_pc,
                    p_clear: c.p_clear,
                    p_nd: c.p_nd,
                    v_round: c.v_round,
                    bust: c.bust,
                }
            })
            .collect();

        let slots = if st.is_board_phase() {
            (0..3)
                .map(|s| {
                    let base = GLOBAL_DIM + s * SLOT_DIM;
                    let intact = obs[base + SLOT_INTACT_OFFSET] > 0.5;
                    let first_pick = obs[base + SLOT_FIRST_PICK_OFFSET] > 0.5;
                    let dist = &obs[base..base + NUM_DRINKS];
                    let mut top_drinks: Vec<DrinkProb> = dist
                        .iter()
                        .enumerate()
                        .filter(|&(_, &p)| p > 0.005)
                        .map(|(d_idx, &p)| DrinkProb {
                            drink_id: data.drinks[d_idx].id,
                            name: data.drinks[d_idx].name.clone(),
                            alcohol: data.drinks[d_idx].alcohol,
                            prob: p,
                        })
                        .collect();
                    top_drinks.sort_by(|a, b| b.prob.total_cmp(&a.prob));
                    SlotBeliefSummary {
                        slot: s,
                        intact,
                        opened: st.glass_opened[s],
                        first_pick,
                        mult: st.glass_mult[s],
                        certain: obs[base + SLOT_CERTAIN_OFFSET] > 0.5,
                        expected_alc: obs[base + SLOT_EXP_ALC_OFFSET] * 99.0,
                        p_player_bust: obs[base + SLOT_P_BUST_OFFSET],
                        p_fam_kill: obs[base + SLOT_P_FAM_KILL_OFFSET],
                        top_drinks,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let shop = if st.phase == Phase::SoulShop {
            let total = expected_shop_offers(snap);
            let scanned = snap
                .shop_scanned_soul_ids
                .iter()
                .flatten()
                .filter(|id| !id.is_empty())
                .count();
            let buy_slots: Vec<usize> = advice.shop_best_subset.clone().unwrap_or_default();
            let selected_mask: u8 = buy_slots
                .iter()
                .fold(0u8, |acc, &s| if s < 3 { acc | (1u8 << s) } else { acc });
            let mut offers = Vec::new();
            for (k, s_opt) in st.shop_offers.iter().enumerate() {
                if let Some(s_idx) = s_opt {
                    let s = &data.souls[*s_idx];
                    offers.push(ShopOfferSummary {
                        slot: k,
                        soul_id: s.soul_id.clone(),
                        name: s.name.clone(),
                        category: match s.category {
                            SoulCategory::Unique => "Unique".to_string(),
                            SoulCategory::Common => "Common".to_string(),
                            SoulCategory::Special => "Special".to_string(),
                        },
                        cost: s.required_coin,
                        buy_recommended: buy_slots.contains(&k),
                    });
                }
            }
            let best_u = advice
                .shop_subsets
                .iter()
                .find(|(m, _)| *m == selected_mask)
                .map(|(_, ev)| ev);
            let skip_u = advice
                .shop_subsets
                .iter()
                .find(|(m, _)| *m == 0)
                .map(|(_, ev)| ev);
            let headline = if buy_slots.is_empty() {
                "SKIP ALL -> LEAVE SHOP".to_string()
            } else {
                let names: Vec<String> = offers
                    .iter()
                    .filter(|o| o.buy_recommended)
                    .map(|o| format!("{} ({}c)", o.name, o.cost))
                    .collect();
                let delta_str = match (best_u, skip_u) {
                    (Some(b), Some(s)) => {
                        format!(" ({:+.2}% Clear)", (b.p_clear - s.p_clear) * 100.0)
                    }
                    _ => String::new(),
                };
                format!("BUY {}{}", names.join(" + "), delta_str)
            };
            Some(ShopSummary {
                scanned,
                total,
                searches_left: st.shop_searches_left,
                headline,
                offers,
            })
        } else {
            None
        };

        let warning = live_state_warning(snap, st.phase);
        let message = if st.phase == Phase::SoulShop
            && st.shop_is_lose
            && snap.trip_death_pending.is_none()
        {
            "END05 TripDeath status unknown (assuming no overkill)".to_string()
        } else {
            recs.first()
                .map(|r| r.label.clone())
                .unwrap_or_else(|| "Ready".to_string())
        };

        AdviceOutput {
            seq: snap.seq,
            status: "ok".to_string(),
            message,
            warning,
            round: st.round,
            phase: snap.phase.clone(),
            eval: Some(EvalSnapshot {
                p_clear: advice.root_p_clear,
                p_nd: advice.root_p_nd,
                v_round: advice.root_v_round,
                v_rounds: advice.root_v_rounds,
            }),
            best_action: recs.first().cloned(),
            recommendations: recs,
            slots,
            shop,
            search_ms,
        }
    }
}

fn waiting_phase_message(phase: &str) -> Option<&'static str> {
    match phase {
        "Idle" => Some("Waiting for Challenge Mode turn..."),
        "Resolving" => Some("Resolving turn animation..."),
        _ => None,
    }
}

fn live_state_warning(snap: &LiveStateSnapshot, phase: Phase) -> Option<String> {
    if phase == Phase::SoulShop && snap.shop_is_lose && snap.trip_death_pending.is_none() {
        Some("WARN: END05 TripDeath unknown (assuming no overkill)".to_string())
    } else if phase != Phase::SoulShop && snap.fam_rule_gauge_known == Some(false) {
        Some("WARN: Fam rule gauge overflow unknown (hook unsynced)".to_string())
    } else {
        None
    }
}

fn waiting_output(snap: &LiveStateSnapshot, msg: &str, start: std::time::Instant) -> AdviceOutput {
    AdviceOutput {
        seq: snap.seq,
        status: "waiting".to_string(),
        message: msg.to_string(),
        warning: None,
        round: snap.round,
        phase: snap.phase.clone(),
        eval: None,
        best_action: None,
        recommendations: Vec::new(),
        slots: Vec::new(),
        shop: None,
        search_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

fn parse_phase(s: &str) -> Result<Phase> {
    match s {
        "BoardReroll" => Ok(Phase::BoardReroll),
        "TrickPhase" => Ok(Phase::TrickPhase),
        "SelectGlass" => Ok(Phase::SelectGlass),
        "DiscardExcess" => Ok(Phase::DiscardExcess),
        "FamRuleSuggest" => Ok(Phase::FamRuleSuggest),
        "SoulShop" => Ok(Phase::SoulShop),
        "TerminalCleared" => Ok(Phase::Terminal { cleared: true }),
        "TerminalFailed" => Ok(Phase::Terminal { cleared: false }),
        other => bail!("Unknown phase '{other}'"),
    }
}

fn expected_shop_offers(snap: &LiveStateSnapshot) -> usize {
    snap.shop_total_offers
        .unwrap_or(if snap.shop_is_lose { 1 } else { 3 })
        .min(3)
}

fn find_active_trick_idx(data: &GameData, skill_id: i32) -> Option<usize> {
    data.active_tricks.iter().position(|t| t.id == skill_id)
}

fn find_fam_skill_idx(data: &GameData, fam_skill_id: i32) -> Option<usize> {
    data.fam_skills.iter().position(|f| f.id == fam_skill_id)
}

fn card_kind_from_skill_id(data: &GameData, skill_id: i32) -> Option<CardKind> {
    if let Some(idx) = find_active_trick_idx(data, skill_id) {
        Some(CardKind::Active(idx as u8))
    } else if (101..=104).contains(&skill_id) {
        Some(CardKind::DemonsLiver((skill_id - 100) as u8))
    } else if (201..=204).contains(&skill_id) {
        Some(CardKind::BadBuzz)
    } else {
        None
    }
}

fn infer_fam_base_cost(data: &GameData, st: &ChallengeState, pending: &[usize]) -> i32 {
    if pending.is_empty() {
        return 0;
    }
    let lvl = st.effective_fam_table_level(data);
    let table = &data.fam_tables[(lvl - 1).min(3)];
    if pending.len() == 1 {
        let r0 = pending[0];
        return table
            .skills
            .iter()
            .find(|e| e.skill_idx == r0)
            .map(|e| e.change_cost)
            .unwrap_or(100);
    }
    let (r0, r1) = (pending[0], pending[1]);
    if let Some(c) = table.combos.iter().find(|c| {
        !c.random_pair
            && ((c.skill_a == Some(r0) && c.skill_b == Some(r1))
                || (c.skill_a == Some(r1) && c.skill_b == Some(r0)))
    }) {
        return c.change_cost;
    }
    let c0 = table
        .skills
        .iter()
        .find(|e| e.skill_idx == r0)
        .map(|e| e.change_cost)
        .unwrap_or(100);
    let c1 = table
        .skills
        .iter()
        .find(|e| e.skill_idx == r1)
        .map(|e| e.change_cost)
        .unwrap_or(100);
    ((c0 + c1) * table.random_pair_cost_pct) / 100
}

fn build_scanning_shop_summary(
    data: &GameData,
    snap: &LiveStateSnapshot,
    scanned: usize,
    total: usize,
) -> ShopSummary {
    let mut offers = Vec::new();
    for (k, id_opt) in snap.shop_scanned_soul_ids.iter().take(3).enumerate() {
        if let Some(id) = id_opt
            && !id.is_empty()
            && let Some(s_idx) = data.find_soul_index_by_id(id)
        {
            let s = &data.souls[s_idx];
            offers.push(ShopOfferSummary {
                slot: k,
                soul_id: s.soul_id.clone(),
                name: s.name.clone(),
                category: match s.category {
                    SoulCategory::Unique => "Unique".to_string(),
                    SoulCategory::Common => "Common".to_string(),
                    SoulCategory::Special => "Special".to_string(),
                },
                cost: s.required_coin,
                buy_recommended: false,
            });
        }
    }
    ShopSummary {
        scanned,
        total,
        searches_left: snap.shop_searches_left,
        headline: format!("Scanning Souls ({scanned}/{total})..."),
        offers,
    }
}

fn action_target_slot(act: Option<Action>) -> Option<usize> {
    match act {
        Some(
            Action::UseCheck(s)
            | Action::UseDemonsBlessing(s)
            | Action::UseBreakthrough(s)
            | Action::UseHeavenOrHell { slot: s, .. }
            | Action::SelectGlass(s)
            | Action::BuySoulOffer(s),
        ) => Some(s),
        _ => None,
    }
}

fn format_glass_target(slot: usize, equiv_slots: &[usize]) -> String {
    match equiv_slots {
        [_, _, _] => "Any Glass".to_string(),
        [a, b] => format!("Glass {} or {}", a + 1, b + 1),
        _ => format!("Glass {}", slot + 1),
    }
}

fn format_hoh_target(slot: usize, equiv_slots: &[usize]) -> String {
    match equiv_slots {
        [_, _, _] => "Any".to_string(),
        [a, b] => format!("{} or {}", a + 1, b + 1),
        _ => format!("{}", slot + 1),
    }
}

fn format_action_label(
    data: &GameData,
    st: &ChallengeState,
    act: Option<Action>,
    equiv_slots: &[usize],
) -> String {
    match act {
        Some(Action::AcceptBoard) => "Accept Board".to_string(),
        Some(Action::RerollBoard) => {
            let cost = st.current_board_reroll_cost(data);
            if cost == 0 {
                "Reroll Board (Free)".to_string()
            } else {
                format!("Reroll Board ({cost}c)")
            }
        }
        Some(Action::EndTrickPhase) => "Pass to Drink".to_string(),
        Some(Action::UseDoubleFist) => "Use Double-Fist".to_string(),
        Some(Action::UseCoolOff) => "Use Cool Off".to_string(),
        Some(Action::UseBellOfConfusion) => "Use Bell of Confusion".to_string(),
        Some(Action::UseDoping) => "Use Doping".to_string(),
        Some(Action::UsePukeyKiss) => "Use Pukey Kiss".to_string(),
        Some(Action::UseResettingShot) => "Use Resetting Shot".to_string(),
        Some(Action::UseCheck(s)) => format!("Check {}", format_glass_target(s, equiv_slots)),
        Some(Action::UseDemonsBlessing(s)) => {
            format!("Bless {}", format_glass_target(s, equiv_slots))
        }
        Some(Action::UseBreakthrough(s)) => {
            format!("Breakthrough {}", format_glass_target(s, equiv_slots))
        }
        Some(Action::UseHeavenOrHell { slot, want_hell }) => {
            if want_hell {
                format!(
                    "Heaven or Hell -> Hell {}",
                    format_hoh_target(slot, equiv_slots)
                )
            } else {
                format!(
                    "Heaven or Hell -> Heaven {}",
                    format_hoh_target(slot, equiv_slots)
                )
            }
        }
        Some(Action::SelectGlass(s)) => format!("Drink {}", format_glass_target(s, equiv_slots)),
        Some(Action::DiscardCardType(kind)) => {
            let name = match kind {
                CardKind::Active(idx) => data.active_tricks[idx as usize].name.as_str(),
                CardKind::DemonsLiver(1) => "Demon's Liver Lv.1",
                CardKind::DemonsLiver(2) => "Demon's Liver Lv.2",
                CardKind::DemonsLiver(3) => "Demon's Liver Lv.3",
                CardKind::DemonsLiver(_) => "Demon's Liver Lv.4",
                CardKind::BadBuzz => "Bad Buzz",
            };
            format!("Discard {name}")
        }
        Some(Action::AcceptFamRule) => "Accept Fam Rule".to_string(),
        Some(Action::ChangeFamRule) => {
            format!("Change Fam Rule ({}c)", st.current_fam_change_cost())
        }
        Some(Action::BuySoulOffer(k)) => {
            if let Some(Some(s_idx)) = st.shop_offers.get(k) {
                let s = &data.souls[*s_idx];
                format!("Buy {} ({}c)", s.name, s.required_coin)
            } else {
                format!("Buy Offer {}", k + 1)
            }
        }
        Some(Action::LeaveSoulShop) => "Leave Shop".to_string(),
        None => "Unknown".to_string(),
    }
}

/// Converts a live `ChallengeState` into a strictly Fair-Play `LiveStateSnapshot` (stripping
/// hidden glass drinks and unrevealed secrets) for verification and replay tests.
pub fn snapshot_from_challenge_state(
    data: &GameData,
    st: &ChallengeState,
    seq: u64,
    board_gen: u64,
) -> LiveStateSnapshot {
    let phase = match st.phase {
        Phase::BoardReroll => "BoardReroll",
        Phase::TrickPhase => "TrickPhase",
        Phase::SelectGlass => "SelectGlass",
        Phase::DiscardExcess => "DiscardExcess",
        Phase::FamRuleSuggest => "FamRuleSuggest",
        Phase::SoulShop => "SoulShop",
        Phase::Terminal { cleared: true } => "TerminalCleared",
        Phase::Terminal { cleared: false } => "TerminalFailed",
    }
    .to_string();

    let unlocked_drink_ids: Vec<i32> = (0..NUM_DRINKS)
        .filter(|&d| st.is_drink_unlocked(d))
        .map(|d| data.drinks[d].id)
        .collect();

    let mut skill_ranks = BTreeMap::new();
    for (idx, &rk) in st.skill_ranks.iter().enumerate() {
        if rk > 0 {
            skill_ranks.insert(data.active_tricks[idx].id, rk);
        }
    }

    let owned_unique_soul_ids: Vec<String> = (0..data.souls.len().min(64))
        .filter(|&i| st.owns_soul(i))
        .map(|i| data.souls[i].soul_id.clone())
        .collect();

    let active_fam_rule_ids: Vec<i32> = st
        .active_fam_rules_vec()
        .into_iter()
        .map(|r| data.fam_skills[r].id)
        .collect();

    let pending_fam_rule_ids: Vec<i32> = st
        .pending_fam_rules_slice()
        .iter()
        .map(|&r| data.fam_skills[r as usize].id)
        .collect();

    let hand: Vec<LiveHandCard> = st
        .hand
        .iter()
        .map(|c| LiveHandCard {
            skill_id: match c.kind {
                CardKind::Active(idx) => data.active_tricks[idx as usize].id,
                CardKind::DemonsLiver(lvl) => 100 + lvl as i32,
                CardKind::BadBuzz => 201,
            },
            remain_turns: c.remain_turns,
            sealed: c.sealed,
            selected: false,
        })
        .collect();

    let dealt_drink_ids = if st.is_board_phase() {
        [
            Some(data.drinks[st.belief.multiset_drinks[0] as usize].id),
            Some(data.drinks[st.belief.multiset_drinks[1] as usize].id),
            Some(data.drinks[st.belief.multiset_drinks[2] as usize].id),
        ]
    } else {
        [None; 3]
    };

    let mut glasses: [LiveGlass; 3] = Default::default();
    if st.is_board_phase() {
        for (s, slot) in glasses.iter_mut().enumerate() {
            let ovr = st.belief.overridden[s].map(|d| data.drinks[d as usize].id);
            let known = if ovr.is_none() && st.belief.is_slot_certain(s) && st.glass_opened[s] {
                let dist = st.belief.slot_drink_distribution(s);
                dist.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(d_idx, _)| data.drinks[d_idx].id)
            } else {
                None
            };
            *slot = LiveGlass {
                intact: st.glass_intact[s],
                opened: st.glass_opened[s],
                mult: st.glass_mult[s],
                known_drink_id: known,
                overridden_drink_id: ovr,
            };
        }
    }

    let mut round_boosts = BTreeMap::new();
    for (d_idx, &m) in st.round_drink_boosts.iter().enumerate() {
        if (m - 1.0).abs() > 1e-4 {
            round_boosts.insert(data.drinks[d_idx].id, m);
        }
    }
    let mut next_boosts = BTreeMap::new();
    for (d_idx, &m) in st.next_round_drink_boosts.iter().enumerate() {
        if (m - 1.0).abs() > 1e-4 {
            next_boosts.insert(data.drinks[d_idx].id, m);
        }
    }

    let shop_scanned_soul_ids: Vec<Option<String>> = if st.phase == Phase::SoulShop {
        st.shop_offers
            .iter()
            .map(|opt| opt.map(|idx| data.souls[idx].soul_id.clone()))
            .collect()
    } else {
        Vec::new()
    };
    let shop_total_offers =
        (st.phase == Phase::SoulShop).then(|| st.shop_offers.iter().flatten().count());

    LiveStateSnapshot {
        seq,
        overlay_mode: OverlayMode::Full,
        phase,
        board_gen,
        round: st.round,
        turn_in_round: st.turn_in_round,
        player_level: st.player_level,
        total_battle_xp: st.total_battle_xp,
        run_alcohol_consumed: st.run_alcohol_consumed,
        player_alcohol: st.player_alcohol,
        player_alcohol_max: st.player_alcohol_max,
        persistent_alcohol_max_bonus: st.persistent_alcohol_max_bonus,
        fam_alcohol: st.fam_alcohol,
        fam_alcohol_max: Some(st.fam_alcohol_max),
        lp: st.lp,
        max_lp: Some(st.max_lp),
        ui_reroll_cost: Some(st.current_board_reroll_cost(data)),
        hook_events: Vec::new(),
        total_busts: Some(st.total_busts),
        coins: st.coins,
        hand_limit: Some(st.hand_limit),
        fam_rule_gauge: st.fam_rule_gauge,
        fam_rule_gauge_known: Some(true),
        reroll_count: st.reroll_count,
        free_changes_left: st.free_changes_left,
        double_fist_remaining: st.double_fist_remaining,
        double_fist_proc_pct: st.double_fist_proc_pct,
        first_player_pick: st.first_player_pick,
        bell_of_confusion_active: st.bell_of_confusion_active,
        bell_proc_pct: st.bell_proc_pct,
        skip_player_pick: st.skip_player_pick,
        pukey_kiss_active: st.pukey_kiss_active,
        pukey_kiss_keep_checks: st.pukey_kiss_keep_checks,
        pending_draw_checks: st.pending_draw_checks,
        pending_doping_casts: st.pending_doping_casts,
        locked_trick_skill_id: st
            .locked_trick_type
            .map(|idx| data.active_tricks[idx as usize].id),
        req_alcohol_addition: st.req_alcohol_addition,
        trick_coin_cost: st.trick_coin_cost,
        fam_change_count: st.fam_change_count,
        pending_fam_base_cost: Some(st.pending_fam_base_cost),
        round_femme_penalty: Some(st.round_femme_penalty),
        challenge_level4_battle: Some(st.is_level4_milestone(data)),
        unlocked_drink_ids,
        skill_ranks,
        owned_unique_soul_ids,
        active_fam_rule_ids,
        pending_fam_rule_ids,
        hand,
        discard_selection_uncertain: false,
        dealt_drink_ids,
        glasses,
        shop_is_lose: st.shop_is_lose,
        trip_death_pending: Some(st.trip_death_pending),
        hoh_attribution_ambiguous: false,
        hoh_board_unattributed: false,
        shop_searches_left: st.shop_searches_left,
        shop_total_offers,
        shop_scanned_soul_ids,
        force_shop_advise: false,
        passive_totals: Some(LiveRoundModifiers {
            alcohol_max_bonus: st.passive_alcohol_max_bonus,
            free_change_bonus: st.passive_free_change_bonus,
            hand_limit_bonus: st.passive_hand_limit_bonus,
            req_alcohol_offset: 0,
            coin_multiplier: 1.0,
            drink_boosts: BTreeMap::new(),
        }),
        round_mods: LiveRoundModifiers {
            alcohol_max_bonus: st.round_alc_bonus,
            free_change_bonus: st.round_free_change_bonus,
            hand_limit_bonus: 0,
            req_alcohol_offset: st.round_req_alcohol_offset,
            coin_multiplier: st.round_coin_multiplier,
            drink_boosts: round_boosts,
        },
        next_round_mods: LiveRoundModifiers {
            alcohol_max_bonus: st.next_round_alc_bonus,
            free_change_bonus: st.next_round_free_change,
            hand_limit_bonus: 0,
            req_alcohol_offset: st.next_round_req_offset,
            coin_multiplier: st.next_round_coin_mult,
            drink_boosts: next_boosts,
        },
        pending_next_round_soul_ids: Vec::new(),
        next_round_draw_soul_id: st
            .next_round_draw_soul
            .map(|idx| data.souls[idx as usize].soul_id.clone()),
        next_round_draw_count: st.next_round_draw_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_infer::CpuNet;
    use crate::search::{LeafCache, select_action_for_distill_cached};

    #[test]
    fn fair_play_belief_tracking_check_and_hoh_override() {
        let data = GameData::load_default().expect("local GameData in data/");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        // Start a board with pre-shuffle [10 (Hellmouth), 20 (Hellquila), 40 (Hellspirytus)] hidden on slots.
        let mut snap = LiveStateSnapshot {
            seq: 1,
            overlay_mode: OverlayMode::Full,
            phase: "TrickPhase".to_string(),
            board_gen: 1,
            round: 10,
            turn_in_round: 1,
            player_level: 4,
            total_battle_xp: 120,
            run_alcohol_consumed: 0,
            player_alcohol: 2,
            player_alcohol_max: 20,
            persistent_alcohol_max_bonus: 0,
            fam_alcohol: 0,
            fam_alcohol_max: Some(25),
            lp: 1,
            max_lp: Some(1),
            ui_reroll_cost: None,
            hook_events: Vec::new(),
            total_busts: Some(0),
            coins: 100,
            hand_limit: Some(4),
            fam_rule_gauge: 0,
            fam_rule_gauge_known: Some(true),
            reroll_count: 0,
            free_changes_left: 0,
            double_fist_remaining: 0,
            double_fist_proc_pct: 0,
            first_player_pick: None,
            bell_of_confusion_active: false,
            bell_proc_pct: 0,
            skip_player_pick: false,
            pukey_kiss_active: false,
            pukey_kiss_keep_checks: 0,
            pending_draw_checks: 0,
            pending_doping_casts: [0; 4],
            locked_trick_skill_id: None,
            req_alcohol_addition: 0,
            trick_coin_cost: 0,
            fam_change_count: 0,
            pending_fam_base_cost: None,
            round_femme_penalty: None,
            challenge_level4_battle: None,
            unlocked_drink_ids: vec![10, 20],
            skill_ranks: BTreeMap::new(),
            owned_unique_soul_ids: Vec::new(),
            active_fam_rule_ids: Vec::new(),
            pending_fam_rule_ids: Vec::new(),
            hand: vec![
                LiveHandCard {
                    skill_id: 1,
                    remain_turns: -1,
                    sealed: false,
                    selected: false,
                },
                LiveHandCard {
                    skill_id: 8,
                    remain_turns: -1,
                    sealed: false,
                    selected: false,
                },
            ],
            discard_selection_uncertain: false,
            dealt_drink_ids: [Some(10), Some(20), Some(40)],
            glasses: [
                LiveGlass {
                    intact: true,
                    opened: false,
                    mult: 1,
                    known_drink_id: None,
                    overridden_drink_id: None,
                },
                LiveGlass {
                    intact: true,
                    opened: false,
                    mult: 1,
                    known_drink_id: None,
                    overridden_drink_id: None,
                },
                LiveGlass {
                    intact: true,
                    opened: false,
                    mult: 1,
                    known_drink_id: None,
                    overridden_drink_id: None,
                },
            ],
            shop_is_lose: false,
            trip_death_pending: Some(false),
            hoh_attribution_ambiguous: false,
            hoh_board_unattributed: false,
            shop_searches_left: 0,
            shop_total_offers: None,
            shop_scanned_soul_ids: Vec::new(),
            force_shop_advise: false,
            passive_totals: None,
            round_mods: LiveRoundModifiers::default(),
            next_round_mods: LiveRoundModifiers::default(),
            pending_next_round_soul_ids: Vec::new(),
            next_round_draw_soul_id: None,
            next_round_draw_count: 0,
        };

        let out1 = session.process_snapshot(&data, &net, &snap);
        assert_eq!(out1.status, "ok");
        assert_eq!(out1.slots.len(), 3);
        assert!(!out1.slots[0].certain);

        // Reveal slot 0 via Check = 40 (+9): slot 0 becomes certain (+9), slots 1 & 2 become 50/50 (+1 / +5).
        snap.seq = 2;
        snap.glasses[0].opened = true;
        snap.glasses[0].known_drink_id = Some(40);
        let out2 = session.process_snapshot(&data, &net, &snap);
        assert_eq!(out2.status, "ok");
        assert!(out2.slots[0].certain);
        assert!((out2.slots[0].expected_alc - 9.0).abs() < 1e-4);
        assert!(!out2.slots[1].certain);
        assert!((out2.slots[1].expected_alc - 3.0).abs() < 1e-4);

        // Now Heaven or Hell turns slot 0 into Water (30): slot 0 is Water (-3), while slots 1 & 2 stay 50/50 (+1 / +5)!
        snap.seq = 3;
        snap.glasses[0].known_drink_id = None;
        snap.glasses[0].overridden_drink_id = Some(30);
        let out3 = session.process_snapshot(&data, &net, &snap);
        assert_eq!(out3.status, "ok");
        assert!(out3.slots[0].certain);
        assert!((out3.slots[0].expected_alc - (-3.0)).abs() < 1e-4);
        assert!(!out3.slots[1].certain);
        assert!((out3.slots[1].expected_alc - 3.0).abs() < 1e-4);
    }

    #[test]
    fn soul_shop_scan_gating_prevents_spoilers_and_recommends_bundle() {
        let data = GameData::load_default().expect("local GameData in data/");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        let mut st = ChallengeState::new(&data, 42);
        // Advance quickly to a SoulShop state or set one up cleanly.
        while st.phase != Phase::SoulShop && !st.is_terminal() {
            let mut mask = [false; pukey_sim::NUM_ACTIONS];
            st.legal_action_mask(&data, &mut mask);
            let act = mask.iter().position(|&b| b).unwrap();
            st.step(&data, act);
        }
        if st.phase != Phase::SoulShop {
            return;
        }
        let mut snap = snapshot_from_challenge_state(&data, &st, 1, 1);
        snap.shop_total_offers = Some(3);
        let full_offers = snap.shop_scanned_soul_ids.clone();
        assert_eq!(full_offers.len(), 3);

        // Only 1 of 3 scanned -> must stay in "scanning" (zero spoiler search!).
        snap.shop_scanned_soul_ids = vec![full_offers[0].clone(), None, None];
        let partial = session.process_snapshot(&data, &net, &snap);
        assert_eq!(partial.status, "scanning");
        assert!(partial.best_action.is_none());
        assert_eq!(partial.shop.as_ref().unwrap().scanned, 1);

        // All 3 scanned -> runs SoulShop Expectimax and recommends exact subset.
        snap.seq = 2;
        snap.shop_scanned_soul_ids = full_offers;
        let full = session.process_snapshot(&data, &net, &snap);
        assert_eq!(full.status, "ok");
        assert!(full.best_action.is_some());
        assert!(full.shop.as_ref().unwrap().scanned == 3);
    }

    #[test]
    fn reconstructed_snapshot_matches_direct_search_action() {
        let data = GameData::load_default().expect("local GameData in data/");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();
        let mut cache = LeafCache::new();

        let mut st = ChallengeState::new(&data, 777);
        let mut board_gen = 1u64;
        let mut prev_phase = st.phase;
        let mut prev_reroll = st.reroll_count;
        let mut prev_multiset = st.belief.multiset_drinks;
        let mut checked = 0usize;

        for seq in 1..=80u64 {
            if st.is_terminal() {
                break;
            }
            if st.phase == Phase::BoardReroll
                && (prev_phase != Phase::BoardReroll
                    || st.reroll_count != prev_reroll
                    || st.belief.multiset_drinks != prev_multiset)
            {
                board_gen += 1;
            }
            let snap = snapshot_from_challenge_state(&data, &st, seq, board_gen);
            let advised = session.process_snapshot(&data, &net, &snap);
            assert_eq!(advised.status, "ok", "seq={seq} phase={:?}", st.phase);
            let direct = select_action_for_distill_cached(&data, &net, &st, &mut cache);
            assert_eq!(
                advised.best_action.as_ref().unwrap().action,
                direct.action,
                "action mismatch at seq={seq} phase={:?}",
                st.phase
            );
            checked += 1;
            prev_phase = st.phase;
            prev_reroll = st.reroll_count;
            prev_multiset = st.belief.multiset_drinks;
            st.step(&data, direct.action);
        }
        assert!(checked >= 15);
    }

    #[test]
    fn advisor_handles_async_deals_reload_pre_shuffle_and_edge_guards() {
        let data = GameData::load_embedded().expect("embedded GameData");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        // 1. Idle / Resolving / TerminalCleared guards.
        let mut base = snapshot_from_challenge_state(&data, &ChallengeState::new(&data, 5), 1, 1);
        base.phase = "Idle".to_string();
        assert_eq!(
            session.process_snapshot(&data, &net, &base).status,
            "waiting"
        );
        base.seq = 2;
        base.phase = "Resolving".to_string();
        assert_eq!(
            session.process_snapshot(&data, &net, &base).status,
            "waiting"
        );

        // 2. Async board_gen bump arriving BEFORE dealt_drink_ids must NOT lock out the turn!
        base.seq = 3;
        base.board_gen = 2;
        base.phase = "BoardReroll".to_string();
        base.dealt_drink_ids = [None, None, None];
        assert_eq!(
            session.process_snapshot(&data, &net, &base).status,
            "waiting"
        );

        // Next tick delivers dealt_drink_ids on same board_gen=2, plus pre-shuffle opened=true.
        base.seq = 4;
        base.dealt_drink_ids = [Some(10), Some(20), Some(40)];
        for (i, &id) in [40, 10, 20].iter().enumerate() {
            base.glasses[i].opened = true;
            base.glasses[i].known_drink_id = Some(id);
        }
        let pre = session.process_snapshot(&data, &net, &base);
        assert_eq!(pre.status, "ok");
        // Pre-shuffle glasses must remain uncertain and uncollapsed in BoardReroll!
        assert!(!pre.slots[0].opened);
        assert!(!pre.slots[0].certain);

        // Post-shuffle: reveal slot 0 is Hellmouth(10) (different from pre-shuffle 40!).
        base.seq = 5;
        base.phase = "TrickPhase".to_string();
        base.glasses[0].opened = true;
        base.glasses[0].known_drink_id = Some(10);
        base.glasses[1].opened = false;
        base.glasses[1].known_drink_id = None;
        base.glasses[2].opened = false;
        base.glasses[2].known_drink_id = None;
        let post = session.process_snapshot(&data, &net, &base);
        assert_eq!(post.status, "ok");
        assert!(post.slots[0].certain);
        assert!((post.slots[0].expected_alc - 1.0).abs() < 1e-4);
        assert!(!post.slots[1].certain);

        // 3. Hot reload (seq resets backwards to 1, board_gen resets to 1) clears stale belief!
        base.seq = 1;
        base.board_gen = 1;
        base.phase = "BoardReroll".to_string();
        base.dealt_drink_ids = [Some(30), Some(30), Some(30)];
        for g in &mut base.glasses {
            g.opened = false;
            g.known_drink_id = None;
        }
        let reloaded = session.process_snapshot(&data, &net, &base);
        assert_eq!(reloaded.status, "ok");
        assert!((reloaded.slots[0].expected_alc - (-3.0)).abs() < 1e-4);

        // 4. Empty intact glasses in SelectGlass returns "waiting" instead of panicking.
        base.seq = 2;
        base.phase = "SelectGlass".to_string();
        for g in &mut base.glasses {
            g.intact = false;
        }
        assert_eq!(
            session.process_snapshot(&data, &net, &base).status,
            "waiting"
        );

        // 5. Sticky DiscardExcess with hand <= limit returns "waiting".
        base.seq = 3;
        base.phase = "DiscardExcess".to_string();
        base.hand = vec![LiveHandCard {
            skill_id: 1,
            remain_turns: -1,
            sealed: false,
            selected: false,
        }];
        base.hand_limit = Some(2);
        assert_eq!(
            session.process_snapshot(&data, &net, &base).status,
            "waiting"
        );

        // 6. FamRuleSuggest with empty pending_fam_rule_ids returns "waiting".
        base.seq = 4;
        base.phase = "FamRuleSuggest".to_string();
        base.pending_fam_rule_ids.clear();
        assert_eq!(
            session.process_snapshot(&data, &net, &base).status,
            "waiting"
        );

        // 7. TerminalCleared reports p_nd == 1.0 when total_busts == Some(0).
        base.seq = 5;
        base.phase = "TerminalCleared".to_string();
        base.total_busts = Some(0);
        let term = session.process_snapshot(&data, &net, &base);
        assert_eq!(term.status, "terminal");
        assert_eq!(term.eval.as_ref().unwrap().p_nd, 1.0);
    }

    #[test]
    fn advisor_combat_edge_states_and_shop_contracts() {
        let data = GameData::load_embedded().expect("embedded GameData");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        // Double-Fist Pick 2 with slot 0 intact forced even if Lua marked it non-intact,
        // plus auto proc% from GameData and Common-only filtering on owned souls.
        let mut st = ChallengeState::new(&data, 99);
        st.round = 10;
        st.skill_ranks[TRICK_DOUBLE_FIST] = 2;
        st.step(&data, Action::AcceptBoard.to_index());
        let mut snap = snapshot_from_challenge_state(&data, &st, 10, 1);
        snap.player_alcohol = 26;
        snap.player_alcohol_max = 40;
        snap.phase = "SelectGlass".to_string();
        snap.double_fist_remaining = 1;
        snap.double_fist_proc_pct = 0; // force auto-resolve
        snap.first_player_pick = Some(0);
        snap.glasses[0].intact = false; // simulate Lua SelectedBy == player quirk
        snap.owned_unique_soul_ids = vec![
            "SOULS_COMMON_DRUNKARD01".to_string(),
            "SOULS_UNIQUE_CHARITY01".to_string(),
        ];

        let recon = session
            .reconstruct_state(&data, &snap, Phase::SelectGlass)
            .unwrap();
        assert!(recon.glass_intact[0]);
        assert!(recon.double_fist_proc_pct > 0);
        let charity_idx = data
            .find_soul_index_by_id("SOULS_UNIQUE_CHARITY01")
            .unwrap();
        let drunkard_idx = data
            .find_soul_index_by_id("SOULS_COMMON_DRUNKARD01")
            .unwrap();
        assert!(recon.owns_soul(charity_idx));
        assert!(!recon.owns_soul(drunkard_idx));

        let adv = session.process_snapshot(&data, &net, &snap);
        assert_eq!(adv.status, "ok");
        let best_act = Action::from_index(adv.best_action.unwrap().action);
        assert!(matches!(best_act, Some(Action::SelectGlass(1 | 2))));

        // Shop contract: pending_next_round_soul_ids folds Common souls cleanly, filters already-owned Unique soul,
        // and keeps shop_best_subset aligned with best_action.
        snap.seq = 11;
        snap.phase = "SoulShop".to_string();
        snap.coins = 300;
        snap.shop_searches_left = 2;
        snap.shop_total_offers = Some(3);
        snap.shop_scanned_soul_ids = vec![
            Some("SOULS_UNIQUE_CHARITY01".to_string()), // already owned -> filtered
            Some("SOULS_COMMON_DRUNKARD01".to_string()),
            Some("SOULS_COMMON_BLESSED01".to_string()),
        ];
        snap.pending_next_round_soul_ids = vec![
            "SOULS_COMMON_MISER01".to_string(),
            "SOULS_COMMON_BLESSED01".to_string(),
        ];
        let shop_st = session
            .reconstruct_state(&data, &snap, Phase::SoulShop)
            .unwrap();
        assert!(shop_st.shop_offers[0].is_none());
        assert!(shop_st.shop_offers[1].is_some());
        assert!(shop_st.shop_offers[2].is_some());
        assert!((shop_st.next_round_coin_mult - 2.0).abs() < 1e-4);
        assert_eq!(shop_st.next_round_draw_count, 1);

        let shop_adv = session.process_snapshot(&data, &net, &snap);
        assert_eq!(shop_adv.status, "ok");
        let shop_summary = shop_adv.shop.as_ref().unwrap();
        let best_shop_act = Action::from_index(shop_adv.best_action.as_ref().unwrap().action);
        match best_shop_act {
            Some(Action::LeaveSoulShop) => {
                assert!(shop_summary.offers.iter().all(|o| !o.buy_recommended));
            }
            Some(Action::BuySoulOffer(k)) => {
                assert!(
                    shop_summary
                        .offers
                        .iter()
                        .any(|o| o.slot == k && o.buy_recommended)
                );
            }
            other => panic!("unexpected shop best action {other:?}"),
        }
    }

    #[test]
    fn advisor_resets_belief_on_soul_shop_reload_and_guards_exhausted_select_glass() {
        let data = GameData::load_embedded().expect("embedded GameData");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        // 1. Lock belief in round 1 with board_gen = 1 and advance seq to 15.
        let mut st = ChallengeState::new(&data, 77);
        let mut snap1 = snapshot_from_challenge_state(&data, &st, 15, 1);
        snap1.phase = "BoardReroll".to_string();
        snap1.dealt_drink_ids = [Some(10), Some(10), Some(20)];
        let adv1 = session.process_snapshot(&data, &net, &snap1);
        assert_eq!(adv1.status, "ok");

        // 2. Simulate Lua hot-reload during SoulShop (seq resets to 1, then climbs past 15 to 21).
        snap1.phase = "SoulShop".to_string();
        snap1.shop_searches_left = 0;
        snap1.shop_total_offers = Some(0);
        snap1.shop_scanned_soul_ids = vec![None, None, None];
        for seq in [1u64, 21] {
            snap1.seq = seq;
            let _ = session.process_snapshot(&data, &net, &snap1);
        }

        // 3. Re-enter BoardReroll with the SAME board_gen = 1 and seq = 22 > old last_seq (15),
        //    but a different dealt multiset; advisor must lock onto the new multiset.
        st.step(&data, Action::AcceptBoard.to_index());
        let mut snap2 = snapshot_from_challenge_state(&data, &st, 22, 1);
        snap2.phase = "BoardReroll".to_string();
        snap2.dealt_drink_ids = [Some(30), Some(30), Some(40)];
        let adv2 = session.process_snapshot(&data, &net, &snap2);
        assert_eq!(adv2.status, "ok");
        assert!(
            adv2.slots[0]
                .top_drinks
                .iter()
                .all(|d| d.drink_id == 30 || d.drink_id == 40)
        );

        // 4. SelectGlass where only intact slot equals first_player_pick must wait cleanly,
        //    and SelectGlass with Breakthrough skip_player_pick active must also wait cleanly.
        snap2.seq = 23;
        snap2.phase = "SelectGlass".to_string();
        snap2.first_player_pick = Some(0);
        snap2.glasses[0].intact = true;
        snap2.glasses[1].intact = false;
        snap2.glasses[2].intact = false;
        let waiting = session.process_snapshot(&data, &net, &snap2);
        assert_eq!(waiting.status, "waiting");

        snap2.seq = 24;
        snap2.first_player_pick = None;
        snap2.skip_player_pick = true;
        snap2.glasses[0].intact = true;
        snap2.glasses[1].intact = true;
        snap2.glasses[2].intact = false;
        let skip_waiting = session.process_snapshot(&data, &net, &snap2);
        assert_eq!(skip_waiting.status, "waiting");
    }

    #[test]
    fn advisor_resolves_ranks_with_brain_fog_and_resets_same_multiset_board_reroll() {
        let data = GameData::load_embedded().expect("embedded GameData");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        // 1. Brain Fog (+20 threshold) must downgrade Double-Fist & Bell auto-resolved ranks.
        let mut st = ChallengeState::new(&data, 88);
        st.round = 10;
        st.skill_ranks[TRICK_DOUBLE_FIST] = 2;
        st.skill_ranks[TRICK_BELL_OF_CONFUSION] = 2;
        st.step(&data, Action::AcceptBoard.to_index());
        let mut snap = snapshot_from_challenge_state(&data, &st, 1, 1);
        snap.phase = "SelectGlass".to_string();
        snap.player_alcohol = 26;
        snap.player_alcohol_max = 45;
        snap.req_alcohol_addition = 20;
        snap.double_fist_remaining = 2;
        snap.double_fist_proc_pct = 0;
        snap.bell_of_confusion_active = true;
        snap.bell_proc_pct = 0;

        let recon = session
            .reconstruct_state(&data, &snap, Phase::SelectGlass)
            .unwrap();
        let exp_df = recon.effective_rank(&data, TRICK_DOUBLE_FIST) as usize;
        let exp_bell = recon.effective_rank(&data, TRICK_BELL_OF_CONFUSION) as usize;
        assert_eq!(exp_df, 0);
        assert_eq!(
            recon.double_fist_proc_pct,
            data.active_tricks[TRICK_DOUBLE_FIST].proc_percent[0] as u8
        );
        assert!(exp_bell < 2);
        assert_eq!(
            recon.bell_proc_pct,
            data.active_tricks[TRICK_BELL_OF_CONFUSION].proc_percent[exp_bell] as u8
        );

        // 2. Check + HoH override reduces belief valid_mask & sets overridden; returning to
        //    BoardReroll with SAME board_gen=1 and SAME dealt multiset must clear both cleanly.
        let mut board_snap = snapshot_from_challenge_state(&data, &st, 2, 1);
        board_snap.phase = "BoardReroll".to_string();
        board_snap.dealt_drink_ids = [Some(10), Some(20), Some(30)];
        let _ = session.process_snapshot(&data, &net, &board_snap);

        board_snap.seq = 3;
        board_snap.phase = "TrickPhase".to_string();
        board_snap.glasses[0].opened = true;
        board_snap.glasses[0].known_drink_id = Some(10);
        board_snap.glasses[1].opened = true;
        board_snap.glasses[1].overridden_drink_id = Some(40);
        let _ = session.process_snapshot(&data, &net, &board_snap);
        assert_ne!(session.belief.valid_mask, 0b0011_1111);
        assert!(session.belief.overridden[1].is_some());

        board_snap.seq = 4;
        board_snap.phase = "BoardReroll".to_string();
        board_snap.glasses = Default::default();
        let _ = session.process_snapshot(&data, &net, &board_snap);
        assert_eq!(session.belief.valid_mask, 0b0011_1111);
        assert_eq!(session.belief.overridden, [None; 3]);

        // 3. Both Win and Lose SoulShop clear stale carried-over hand.
        let mut shop_snap = snapshot_from_challenge_state(&data, &st, 5, 1);
        shop_snap.phase = "SoulShop".to_string();
        shop_snap.hand = vec![LiveHandCard {
            skill_id: 1,
            remain_turns: -1,
            sealed: false,
            selected: false,
        }];
        shop_snap.shop_is_lose = false;
        let win_shop = session
            .reconstruct_state(&data, &shop_snap, Phase::SoulShop)
            .unwrap();
        assert!(win_shop.hand.is_empty());

        shop_snap.shop_is_lose = true;
        let lose_shop = session
            .reconstruct_state(&data, &shop_snap, Phase::SoulShop)
            .unwrap();
        assert!(lose_shop.hand.is_empty());
    }

    #[test]
    fn advisor_handles_exhausted_shop_fast_reroll_multiset_and_canonical_phases() {
        let data = GameData::load_embedded().expect("embedded GameData");
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();

        // 1. Exhausted Soul Shop with remaining uninspected offers advises LEAVE Shop instead of scanning.
        let st = ChallengeState::new(&data, 101);
        let mut shop_snap = snapshot_from_challenge_state(&data, &st, 1, 1);
        shop_snap.phase = "SoulShop".to_string();
        shop_snap.shop_searches_left = 0;
        shop_snap.shop_total_offers = Some(2);
        shop_snap.shop_scanned_soul_ids = vec![None, None, None];
        shop_snap.force_shop_advise = false;
        let shop_adv = session.process_snapshot(&data, &net, &shop_snap);
        assert_eq!(shop_adv.status, "ok");
        assert_eq!(
            Action::from_index(shop_adv.best_action.unwrap().action),
            Some(Action::LeaveSoulShop)
        );

        // 2. Fast post-reroll shuffle arriving in TrickPhase with same board_gen=5
        //    must replace stale locked belief when dealt multiset changes.
        let mut board_snap = snapshot_from_challenge_state(&data, &st, 2, 5);
        board_snap.phase = "BoardReroll".to_string();
        board_snap.dealt_drink_ids = [Some(10), Some(10), Some(20)];
        assert_eq!(
            session.process_snapshot(&data, &net, &board_snap).status,
            "ok"
        );

        board_snap.seq = 3;
        board_snap.phase = "TrickPhase".to_string();
        board_snap.dealt_drink_ids = [Some(30), Some(30), Some(40)];
        board_snap.glasses = [
            LiveGlass {
                intact: true,
                opened: true,
                known_drink_id: Some(30),
                overridden_drink_id: None,
                mult: 1,
            },
            LiveGlass::default(),
            LiveGlass::default(),
        ];
        board_snap.glasses[1].intact = true;
        board_snap.glasses[2].intact = true;
        let post_reroll = session.process_snapshot(&data, &net, &board_snap);
        assert_eq!(post_reroll.status, "ok");
        assert_eq!(session.belief.overridden, [None; 3]);
        let mut expected_multiset = [
            data.find_drink_index_by_id(30).unwrap() as u8,
            data.find_drink_index_by_id(30).unwrap() as u8,
            data.find_drink_index_by_id(40).unwrap() as u8,
        ];
        expected_multiset.sort_unstable();
        assert_eq!(session.belief.multiset_drinks, expected_multiset);
        assert!(post_reroll.slots[0].certain);
        assert!((post_reroll.slots[0].expected_alc - (-3.0)).abs() < 1e-4);

        // 3. Legacy phase aliases are rejected cleanly.
        for (i, legacy) in ["Waiting", "SearchMode", "SelectTrickCard"]
            .iter()
            .enumerate()
        {
            let mut bad_snap = snapshot_from_challenge_state(&data, &st, 10 + i as u64, 5);
            bad_snap.phase = (*legacy).to_string();
            let err_out = session.process_snapshot(&data, &net, &bad_snap);
            assert_eq!(err_out.status, "error", "legacy alias {legacy} must fail");
        }

        // 4. Live FamRuleSuggest cost stays flat across fam_change_count >= 1 and scales by Double/Triple.
        let mut fam_snap = snapshot_from_challenge_state(&data, &st, 20, 5);
        fam_snap.phase = "FamRuleSuggest".to_string();
        fam_snap.coins = 140;
        fam_snap.fam_change_count = 2;
        fam_snap.pending_fam_base_cost = Some(140);
        fam_snap.pending_fam_rule_ids = vec![8, 7];
        fam_snap.active_fam_rule_ids.clear();
        let flat_fam = session
            .reconstruct_state(&data, &fam_snap, Phase::FamRuleSuggest)
            .unwrap();
        assert_eq!(flat_fam.current_fam_change_cost(), 140);
        let mut mask = [false; pukey_sim::NUM_ACTIONS];
        flat_fam.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::ChangeFamRule.to_index()]);

        fam_snap.active_fam_rule_ids = vec![1]; // Double
        let doubled_fam = session
            .reconstruct_state(&data, &fam_snap, Phase::FamRuleSuggest)
            .unwrap();
        assert_eq!(doubled_fam.current_fam_change_cost(), 280);
        doubled_fam.legal_action_mask(&data, &mut mask);
        assert!(!mask[Action::ChangeFamRule.to_index()]);
    }

    #[test]
    fn snapshot_infers_missing_limits_and_respects_live_values() {
        let data = GameData::load_default().unwrap();
        let session = AdvisorSession::new();
        let st = ChallengeState::new(&data, 1);
        let mut snap = snapshot_from_challenge_state(&data, &st, 1, 1);
        assert_eq!(snap.ui_reroll_cost, Some(0));
        assert!(snap.hook_events.is_empty());
        assert_eq!(snap.max_lp, Some(0));
        snap.max_lp = None;
        snap.fam_alcohol_max = Some(9);
        let restored = session.reconstruct_state(&data, &snap, st.phase).unwrap();
        assert_eq!((restored.max_lp, restored.fam_alcohol_max), (0, 9));
        snap.round = 2;
        snap.fam_alcohol_max = None;
        snap.max_lp = Some(2);
        let restored = session.reconstruct_state(&data, &snap, st.phase).unwrap();
        assert_eq!((restored.max_lp, restored.fam_alcohol_max), (2, 10));
    }

    #[test]
    fn live_json_lose_shop_trip_death_pending_reconstructs_and_penalizes_search() {
        #[derive(Clone, Copy)]
        struct ConstBackend;

        impl SearchBackend for ConstBackend {
            fn infer_actor_one_tls(self, _obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
                let n = mask.iter().filter(|&&b| b).count().max(1) as f32;
                let lp = -(n.ln());
                for (&ok, dst) in mask.iter().zip(out_lp.iter_mut()) {
                    *dst = if ok { lp } else { -1.0e9 };
                }
            }

            fn infer_batch_actor_seq(
                self,
                _obs_flat: &[f32],
                mask_flat: &[bool],
                batch: usize,
                out_lp: &mut [f32],
            ) {
                for row in 0..batch {
                    let m = &mask_flat
                        [row * pukey_sim::NUM_ACTIONS..(row + 1) * pukey_sim::NUM_ACTIONS];
                    let out = &mut out_lp
                        [row * pukey_sim::NUM_ACTIONS..(row + 1) * pukey_sim::NUM_ACTIONS];
                    self.infer_actor_one_tls(&[], m, out);
                }
            }

            fn infer_batch_critic_seq(
                self,
                _obs_flat: &[f32],
                batch: usize,
                out_v: &mut [f32],
                out_pr: &mut [f32],
                out_pc: &mut [f32],
                out_pnd: &mut [f32],
            ) {
                for i in 0..batch {
                    out_v[i] = 10.0;
                    out_pr[i] = 0.5;
                    out_pc[i] = 0.8;
                    out_pnd[i] = 0.6;
                }
            }
        }

        let data = GameData::load_default().unwrap();
        let session = AdvisorSession::new();
        let common_idx = data
            .souls
            .iter()
            .position(|s| s.category == SoulCategory::Common)
            .expect("common soul exists");
        let mut base = ChallengeState::new(&data, 7);
        base.phase = Phase::SoulShop;
        base.shop_is_lose = true;
        base.coins = 500;
        base.shop_searches_left = 1;
        base.shop_offers = [Some(common_idx), None, None];
        let snap = snapshot_from_challenge_state(&data, &base, 1, 1);

        let mut omitted_val = serde_json::to_value(&snap).unwrap();
        omitted_val
            .as_object_mut()
            .unwrap()
            .remove("trip_death_pending");
        let omitted_snap: LiveStateSnapshot = serde_json::from_value(omitted_val).unwrap();
        let normal_st = session
            .reconstruct_state(&data, &omitted_snap, Phase::SoulShop)
            .unwrap();
        assert!(!normal_st.trip_death_pending);

        let mut overkill_val = serde_json::to_value(&snap).unwrap();
        overkill_val["trip_death_pending"] = serde_json::Value::Bool(true);
        let overkill_snap: LiveStateSnapshot = serde_json::from_value(overkill_val).unwrap();
        let overkill_st = session
            .reconstruct_state(&data, &overkill_snap, Phase::SoulShop)
            .unwrap();
        assert!(overkill_st.trip_death_pending);

        let mut cache_n = LeafCache::new();
        let mut cache_o = LeafCache::new();
        let normal_adv =
            crate::search::advise_cached(&data, ConstBackend, &normal_st, &mut cache_n);
        let overkill_adv =
            crate::search::advise_cached(&data, ConstBackend, &overkill_st, &mut cache_o);
        let n_score = normal_adv.candidates[0].utility;
        let o_score = overkill_adv.candidates[0].utility;
        assert!(
            o_score < n_score - 1.0,
            "expected overkill Lose-Shop utility ({o_score}) well below normal ({n_score})"
        );
    }

    #[test]
    fn advisor_respects_challenge_level4_battle_flag_on_milestone_retry() {
        let data = GameData::load_default().unwrap();
        let session = AdvisorSession::new();
        let mut base = ChallengeState::new(&data, 9);
        base.round = 9;
        assert_eq!(base.effective_fam_table_level(&data), 4);

        let mut snap_l4 = snapshot_from_challenge_state(&data, &base, 1, 1);
        snap_l4.challenge_level4_battle = Some(true);
        let st_l4 = session
            .reconstruct_state(&data, &snap_l4, Phase::BoardReroll)
            .unwrap();
        assert!(!st_l4.milestone_retry_cleared);
        assert_eq!(st_l4.effective_fam_table_level(&data), 4);

        let mut snap_retry = snap_l4.clone();
        snap_retry.challenge_level4_battle = Some(false);
        let st_retry = session
            .reconstruct_state(&data, &snap_retry, Phase::BoardReroll)
            .unwrap();
        assert!(st_retry.milestone_retry_cleared);
        assert_eq!(st_retry.effective_fam_table_level(&data), 1);

        let mut snap_none = snap_l4;
        snap_none.challenge_level4_battle = None;
        let st_none = session
            .reconstruct_state(&data, &snap_none, Phase::BoardReroll)
            .unwrap();
        assert!(!st_none.milestone_retry_cleared);
        assert_eq!(st_none.effective_fam_table_level(&data), 4);

        // JSON true / false / null round-trip and unknown trip_death_pending warning.
        let j_false: LiveStateSnapshot = serde_json::from_value({
            let mut v = serde_json::to_value(&snap_retry).unwrap();
            v["challenge_level4_battle"] = serde_json::json!(false);
            v
        })
        .unwrap();
        assert_eq!(j_false.challenge_level4_battle, Some(false));

        let j_null: LiveStateSnapshot = serde_json::from_value({
            let mut v = serde_json::to_value(&snap_retry).unwrap();
            v["challenge_level4_battle"] = serde_json::Value::Null;
            v
        })
        .unwrap();
        assert_eq!(j_null.challenge_level4_battle, None);

        // Blessed Soul (-3) does not boost Pukey Kiss effective rank or keep_checks.
        let mut kiss_base = ChallengeState::new(&data, 10);
        kiss_base.phase = Phase::TrickPhase;
        kiss_base.player_alcohol_max = 20;
        kiss_base.player_alcohol = 16;
        kiss_base.round_req_alcohol_offset = -3;
        kiss_base.skill_ranks[pukey_sim::state::TRICK_PUKEY_KISS] = 3;
        let kiss_snap = snapshot_from_challenge_state(&data, &kiss_base, 2, 1);
        let kiss_st = session
            .reconstruct_state(&data, &kiss_snap, Phase::TrickPhase)
            .unwrap();
        assert_eq!(
            kiss_st.effective_rank(&data, pukey_sim::state::TRICK_PUKEY_KISS),
            0
        );

        // Unknown trip_death_pending inside LoseShop surfaces an explicit warning message.
        let common_idx = data
            .souls
            .iter()
            .position(|s| s.category == SoulCategory::Common)
            .expect("common soul");
        let mut lose = ChallengeState::new(&data, 11);
        lose.phase = Phase::SoulShop;
        lose.shop_is_lose = true;
        lose.shop_searches_left = 1;
        lose.shop_offers = [Some(common_idx), None, None];
        let mut lose_snap = snapshot_from_challenge_state(&data, &lose, 3, 1);
        lose_snap.trip_death_pending = None;
        let net = crate::cpu_infer::CpuNet::new_deterministic_for_test();
        let mut sess2 = AdvisorSession::new();
        let out = sess2.process_snapshot(&data, &net, &lose_snap);
        assert!(
            out.message.contains("END05 TripDeath status unknown"),
            "unexpected message: {}",
            out.message
        );
        assert!(
            out.warning
                .as_deref()
                .is_some_and(|w| w.contains("END05 TripDeath unknown")),
            "expected warning in ok response, got {:?}",
            out.warning
        );

        // Scanning LoseShop with unknown END05 also surfaces `warning`.
        let mut scan_lose = lose_snap.clone();
        scan_lose.shop_total_offers = Some(3);
        scan_lose.shop_scanned_soul_ids = vec![Some(data.souls[common_idx].soul_id.clone())];
        let scan_out = sess2.process_snapshot(&data, &net, &scan_lose);
        assert_eq!(scan_out.status, "scanning");
        assert!(
            scan_out
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("END05 TripDeath unknown"))
        );

        // Unsynced Fam rule gauge surfaces `warning` during combat.
        let mut unsynced_snap = snapshot_from_challenge_state(&data, &kiss_base, 4, 1);
        unsynced_snap.fam_rule_gauge_known = Some(false);
        let unsynced_out = sess2.process_snapshot(&data, &net, &unsynced_snap);
        assert!(
            unsynced_out
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("Fam rule gauge overflow unknown"))
        );

        // Limit with locked_trick_skill_id=None and sole unsealed Rank 3 Resetting Shot infers lock
        // and seals the bonus Check generated by Resetting Shot.
        let mut lim = ChallengeState::new(&data, 12);
        lim.phase = Phase::TrickPhase;
        lim.add_active_fam_rule(pukey_sim::state::FAM_LIMIT);
        lim.locked_trick_type = None;
        lim.player_alcohol = 50;
        lim.player_alcohol_max = 80;
        lim.skill_ranks[pukey_sim::state::TRICK_RESETTING_SHOT] = 3;
        lim.hand = HandBuf::from_slice(&[pukey_sim::state::HandCard {
            kind: CardKind::Active(pukey_sim::state::TRICK_RESETTING_SHOT as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        let mut lim_snap = snapshot_from_challenge_state(&data, &lim, 5, 1);
        lim_snap.locked_trick_skill_id = None;
        let mut lim_st = session
            .reconstruct_state(&data, &lim_snap, Phase::TrickPhase)
            .unwrap();
        assert_eq!(
            lim_st.locked_trick_type,
            Some(pukey_sim::state::TRICK_RESETTING_SHOT as u8)
        );
        lim_st.step(&data, Action::UseResettingShot.to_index());
        assert_eq!(lim_st.hand.len(), 1);
        assert!(lim_st.hand[0].sealed);

        // Ambiguous HoH attribution holds advice without updating belief, then resumes cleanly.
        let mut amb_base = ChallengeState::new(&data, 13);
        amb_base.phase = Phase::SelectGlass;
        amb_base.glass_intact = [true; 3];
        amb_base.glass_opened = [false; 3];
        let mut amb_sess = AdvisorSession::new();
        let mut amb_snap = snapshot_from_challenge_state(&data, &amb_base, 1, 1);
        let init_out = amb_sess.process_snapshot(&data, &net, &amb_snap);
        assert_eq!(init_out.status, "ok");
        let saved_belief = amb_sess.belief;
        amb_snap.seq = 2;
        amb_snap.hoh_attribution_ambiguous = true;
        amb_snap.glasses[0].opened = true;
        amb_snap.glasses[0].known_drink_id = Some(30);
        let amb_out = amb_sess.process_snapshot(&data, &net, &amb_snap);
        assert_eq!(amb_out.status, "waiting");
        assert!(
            amb_out
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("Ambiguous Heaven or Hell"))
        );
        assert_eq!(
            amb_sess.belief.consistent_worlds().len,
            saved_belief.consistent_worlds().len
        );
        amb_snap.seq = 3;
        amb_snap.hoh_attribution_ambiguous = false;
        amb_snap.glasses[0].opened = false;
        amb_snap.glasses[0].known_drink_id = None;
        let resumed = amb_sess.process_snapshot(&data, &net, &amb_snap);
        assert_eq!(resumed.status, "ok");
        assert!(resumed.warning.is_none());

        // Opened intact glass missing both IDs waits without reusing stale override or altering belief.
        let mut ovr_snap = amb_snap.clone();
        ovr_snap.seq = 4;
        ovr_snap.glasses[1].opened = true;
        ovr_snap.glasses[1].overridden_drink_id = Some(30);
        let ovr_out = amb_sess.process_snapshot(&data, &net, &ovr_snap);
        assert_eq!(ovr_out.status, "ok");
        let ovr_belief = amb_sess.belief;
        let mut missing_id_snap = ovr_snap.clone();
        missing_id_snap.seq = 5;
        missing_id_snap.glasses[1].known_drink_id = None;
        missing_id_snap.glasses[1].overridden_drink_id = None;
        let missing_out = amb_sess.process_snapshot(&data, &net, &missing_id_snap);
        assert_eq!(missing_out.status, "waiting");
        assert!(missing_out.best_action.is_none());
        assert_eq!(
            amb_sess.belief.consistent_worlds().len,
            ovr_belief.consistent_worlds().len
        );
        let mut rec_snap = ovr_snap;
        rec_snap.seq = 6;
        rec_snap.glasses[1].overridden_drink_id = Some(40);
        let rec_out = amb_sess.process_snapshot(&data, &net, &rec_snap);
        assert_eq!(rec_out.status, "ok");

        // hoh_board_unattributed alone holds advice with HoH warning even if hoh_attribution_ambiguous is false.
        let mut unattr_snap = rec_snap;
        unattr_snap.seq = 7;
        unattr_snap.hoh_attribution_ambiguous = false;
        unattr_snap.hoh_board_unattributed = true;
        let unattr_out = amb_sess.process_snapshot(&data, &net, &unattr_snap);
        assert_eq!(unattr_out.status, "waiting");
        assert!(
            unattr_out
                .warning
                .as_deref()
                .is_some_and(|w| w.contains("Ambiguous Heaven or Hell"))
        );
    }

    #[test]
    fn overlay_mode_serde_roundtrip_and_default() {
        for (mode, expected) in [
            (OverlayMode::Full, "\"full\""),
            (OverlayMode::WinRate, "\"win_rate\""),
            (OverlayMode::Off, "\"off\""),
        ] {
            let encoded = serde_json::to_string(&mode).unwrap();
            assert_eq!(encoded, expected);
            let decoded: OverlayMode = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, mode);
        }

        let minimal = r#"{
            "seq": 1,
            "phase": "TrickPhase",
            "board_gen": 1,
            "round": 1,
            "player_alcohol": 0,
            "player_alcohol_max": 15,
            "fam_alcohol": 0,
            "lp": 5,
            "coins": 0
        }"#;
        let snap: LiveStateSnapshot = serde_json::from_str(minimal).unwrap();
        assert_eq!(snap.overlay_mode, OverlayMode::Full);
    }

    #[test]
    fn symmetric_and_hoh_labels_use_plain_english() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 7);
        assert_eq!(
            format_action_label(&data, &st, Some(Action::AcceptBoard), &[]),
            "Accept Board"
        );
        assert_eq!(
            format_action_label(&data, &st, Some(Action::EndTrickPhase), &[]),
            "Pass to Drink"
        );
        assert_eq!(
            format_action_label(&data, &st, Some(Action::SelectGlass(0)), &[0, 1, 2]),
            "Drink Any Glass"
        );
        assert_eq!(
            format_action_label(&data, &st, Some(Action::UseCheck(0)), &[0, 2]),
            "Check Glass 1 or 3"
        );
        assert_eq!(
            format_action_label(
                &data,
                &st,
                Some(Action::UseHeavenOrHell {
                    slot: 1,
                    want_hell: false,
                }),
                &[0, 1, 2]
            ),
            "Heaven or Hell -> Heaven Any"
        );
        assert_eq!(
            format_action_label(
                &data,
                &st,
                Some(Action::UseHeavenOrHell {
                    slot: 2,
                    want_hell: true,
                }),
                &[2]
            ),
            "Heaven or Hell -> Hell 3"
        );
    }

    #[test]
    fn discard_excess_excludes_selected_cards_credits_coins_and_waits_when_ready() {
        let data = GameData::load_default().unwrap();
        let net = crate::cpu_infer::CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();
        let st_base = ChallengeState::new(&data, 7);
        let mut snap = snapshot_from_challenge_state(&data, &st_base, 1, 1);
        snap.phase = "DiscardExcess".to_string();
        snap.hand_limit = Some(2);
        snap.coins = 100;
        snap.round_mods.coin_multiplier = 2.0;
        // Demon's Blessing (4), Cool Off (3, selected), Breakthrough (6), Check (1)
        snap.hand = vec![
            LiveHandCard {
                skill_id: 4,
                remain_turns: -1,
                sealed: false,
                selected: false,
            },
            LiveHandCard {
                skill_id: 3,
                remain_turns: -1,
                sealed: false,
                selected: true,
            },
            LiveHandCard {
                skill_id: 6,
                remain_turns: -1,
                sealed: false,
                selected: false,
            },
            LiveHandCard {
                skill_id: 1,
                remain_turns: -1,
                sealed: false,
                selected: false,
            },
        ];

        let rec = session
            .reconstruct_state(&data, &snap, Phase::DiscardExcess)
            .unwrap();
        assert_eq!(rec.hand.len(), 3);
        assert!(
            rec.hand
                .iter()
                .all(|c| c.kind != CardKind::Active(pukey_sim::state::TRICK_COOL_OFF as u8))
        );
        let expected_gain = rec.scaled_coin_gain(data.hand_discard_coin_per_card);
        assert!(expected_gain > data.hand_discard_coin_per_card);
        assert_eq!(rec.coins, (100 + expected_gain).clamp(0, data.max_coins));

        let out = session.process_snapshot(&data, &net, &snap);
        assert_eq!(out.status, "ok");
        let cool_off_act =
            Action::DiscardCardType(CardKind::Active(pukey_sim::state::TRICK_COOL_OFF as u8))
                .to_index();
        assert_ne!(out.best_action.as_ref().unwrap().action, cool_off_act);
        assert!(out.recommendations.iter().all(|r| r.action != cool_off_act));

        // Selecting a second card brings remaining hand down to hand_limit (2) -> wait for confirm.
        snap.seq = 2;
        snap.hand[2].selected = true;
        let ready = session.process_snapshot(&data, &net, &snap);
        assert_eq!(ready.status, "waiting");
        assert_eq!(ready.message, "Waiting for discard confirmation...");

        // Uncertain discard selection holds advice instead of recommending extra discards.
        snap.seq = 3;
        snap.discard_selection_uncertain = true;
        let unc = session.process_snapshot(&data, &net, &snap);
        assert_eq!(unc.status, "waiting");
        assert_eq!(unc.message, "Waiting for discard selection...");

        // Near max_coins and huge finite coin_multiplier saturate cleanly without overflow.
        snap.discard_selection_uncertain = false;
        snap.hand[2].selected = false;
        snap.coins = data.max_coins - 10;
        snap.round_mods.coin_multiplier = 2.0;
        let near_cap = session
            .reconstruct_state(&data, &snap, Phase::DiscardExcess)
            .unwrap();
        assert_eq!(near_cap.coins, data.max_coins);

        snap.coins = 1;
        snap.round_mods.coin_multiplier = 200_000_000.0;
        let huge_rec = session
            .reconstruct_state(&data, &snap, Phase::DiscardExcess)
            .unwrap();
        assert_eq!(huge_rec.coins, data.max_coins);

        let mut step_st = ChallengeState::new(&data, 7);
        step_st.phase = Phase::DiscardExcess;
        step_st.hand_limit = 1;
        step_st.coins = 1;
        step_st.round_coin_multiplier = 200_000_000.0;
        step_st.hand.push(HandCard {
            kind: CardKind::Active(pukey_sim::state::TRICK_CHECK as u8),
            remain_turns: -1,
            sealed: false,
        });
        step_st.hand.push(HandCard {
            kind: CardKind::Active(pukey_sim::state::TRICK_COOL_OFF as u8),
            remain_turns: -1,
            sealed: false,
        });
        step_st.step(
            &data,
            Action::DiscardCardType(CardKind::Active(pukey_sim::state::TRICK_CHECK as u8))
                .to_index(),
        );
        assert_eq!(step_st.coins, data.max_coins);
    }
}
