//! Strictly Fair-Play advisor session bridging public game snapshots to Expectimax Search.
//! Never accepts hidden post-shuffle glass identities; maintains exact Bayesian `BoardBelief`
//! from the pre-shuffle sorted multiset plus player-visible reveals/overrides only.

use anyhow::{Context, Result, bail};
use pukey_sim::action::CardKind;
use pukey_sim::belief::BoardBelief;
use pukey_sim::data::{NUM_ACTIVE_TRICKS, NUM_DRINKS, SoulCategory};
use pukey_sim::obs::{
    GLOBAL_DIM, OBS_DIM, SLOT_DIM, SLOT_FIRST_PICK_OFFSET, SLOT_INTACT_OFFSET, SLOT_P_BUST_OFFSET,
};
use pukey_sim::state::{ChallengeState, HandBuf, HandCard};
use pukey_sim::{Action, GameData, Phase, Rng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::search::{LeafCache, SearchAdvice, SearchBackend, advise_cached, w_bust_for_lp};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LiveHandCard {
    pub skill_id: i32,
    #[serde(default = "default_remain_turns")]
    pub remain_turns: i8,
    #[serde(default)]
    pub sealed: bool,
}

fn default_remain_turns() -> i8 {
    -1
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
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

#[derive(Debug, Clone, Deserialize, Serialize)]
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

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LiveStateSnapshot {
    pub seq: u64,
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
    #[serde(default = "default_max_lp")]
    pub max_lp: i32,
    #[serde(default)]
    pub total_busts: Option<u16>,
    pub coins: i32,
    #[serde(default)]
    pub hand_limit: Option<i32>,
    #[serde(default)]
    pub fam_rule_gauge: i32,
    #[serde(default)]
    pub reroll_count: i32,
    #[serde(default)]
    pub free_changes_left: i32,
    #[serde(default)]
    pub player_drinks_drunk_round: i32,
    #[serde(default)]
    pub cool_off_uses: u8,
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
    pub pending_doping_livers: [u8; 4],
    #[serde(default)]
    pub locked_trick_skill_id: Option<i32>,
    #[serde(default)]
    pub req_alcohol_addition: i32,
    #[serde(default)]
    pub trick_coin_cost: i32,
    #[serde(default)]
    pub fam_triple_forced_next: bool,
    #[serde(default)]
    pub fam_change_count: u8,
    #[serde(default)]
    pub pending_fam_base_cost: Option<i32>,
    #[serde(default)]
    pub round_femme_penalty: Option<i32>,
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
    pub dealt_drink_ids: [Option<i32>; 3],
    #[serde(default)]
    pub glasses: [LiveGlass; 3],
    #[serde(default)]
    pub shop_is_lose: bool,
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
    pub next_round_draw_soul_id: Option<String>,
    #[serde(default)]
    pub next_round_draw_count: usize,
}

fn default_one_usize() -> usize {
    1
}

fn default_max_lp() -> i32 {
    3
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
        let phase = parse_phase(&snap.phase)?;
        if matches!(phase, Phase::Terminal { .. }) {
            let cleared = matches!(phase, Phase::Terminal { cleared: true });
            return Ok(AdviceOutput {
                seq: snap.seq,
                status: "terminal".to_string(),
                message: if cleared {
                    "Round 99 Cleared!".to_string()
                } else {
                    "Run Ended".to_string()
                },
                round: snap.round,
                phase: snap.phase.clone(),
                eval: Some(EvalSnapshot {
                    p_clear: if cleared { 1.0 } else { 0.0 },
                    p_nd: 0.0,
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
            self.update_belief(data, snap);
            if !self.belief_locked {
                return Ok(AdviceOutput {
                    seq: snap.seq,
                    status: "waiting".to_string(),
                    message: "Waiting for next board deal to lock pre-shuffle drinks".to_string(),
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
        }

        if phase == Phase::SoulShop {
            let total = expected_shop_offers(snap);
            let scanned = snap
                .shop_scanned_soul_ids
                .iter()
                .flatten()
                .filter(|id| !id.is_empty())
                .count();
            if scanned < total && !snap.force_shop_advise {
                return Ok(AdviceOutput {
                    seq: snap.seq,
                    status: "scanning".to_string(),
                    message: format!(
                        "Inspect all Souls in room ({scanned}/{total}) [F7: advise now]"
                    ),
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

        let st = self.reconstruct_state(data, snap, phase)?;
        let advice = advise_cached(data, backend, &st, &mut self.cache);
        Ok(self.format_advice(
            data,
            snap,
            &st,
            &advice,
            start.elapsed().as_secs_f64() * 1000.0,
        ))
    }

    fn update_belief(&mut self, data: &GameData, snap: &LiveStateSnapshot) {
        if snap.board_gen != self.board_gen {
            self.board_gen = snap.board_gen;
            self.belief_locked = false;
            let dealt_res: Option<[u8; 3]> = (|| {
                let d0 = data.find_drink_index_by_id(snap.dealt_drink_ids[0]?)? as u8;
                let d1 = data.find_drink_index_by_id(snap.dealt_drink_ids[1]?)? as u8;
                let d2 = data.find_drink_index_by_id(snap.dealt_drink_ids[2]?)? as u8;
                Some([d0, d1, d2])
            })();
            if let Some(dealt) = dealt_res {
                self.belief = BoardBelief::from_dealt(dealt);
                self.belief_locked = true;
            } else {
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
                    for (s, &d_idx) in rev.iter().enumerate() {
                        self.belief.observe_original_slot(s, d_idx);
                    }
                    self.belief_locked = true;
                }
            }
        }

        if !self.belief_locked {
            return;
        }
        for (s, g) in snap.glasses.iter().enumerate() {
            if let Some(known_id) = g.known_drink_id
                && let Some(d_idx) = data.find_drink_index_by_id(known_id)
            {
                self.belief.observe_original_slot(s, d_idx as u8);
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
        st.turn_in_round = snap.turn_in_round;
        st.player_level = snap.player_level.clamp(1, data.player_levels.len());
        st.total_battle_xp = snap.total_battle_xp.max(0);
        st.run_alcohol_consumed = snap.run_alcohol_consumed.max(0);
        st.persistent_alcohol_max_bonus = snap.persistent_alcohol_max_bonus;
        st.player_alcohol = snap.player_alcohol.max(0);
        st.fam_alcohol = snap.fam_alcohol.max(0);
        st.fam_alcohol_max = snap
            .fam_alcohol_max
            .unwrap_or_else(|| data.challenge.rounds[st.round - 1].fam_alcohol_max)
            .max(1);
        st.max_lp = snap.max_lp.clamp(0, 5);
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
                if s_idx < 64 {
                    st.insert_owned_soul(s_idx);
                }
                let s = &data.souls[s_idx];
                if s.category != SoulCategory::Common {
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

        let base_alc_max =
            (lvl_def.alcohol_max + st.passive_alcohol_max_bonus + st.persistent_alcohol_max_bonus)
                .clamp(1, data.max_alcohol_max);
        let pre_femme = (lvl_def.alcohol_max
            + st.passive_alcohol_max_bonus
            + st.persistent_alcohol_max_bonus
            + st.round_alc_bonus)
            .clamp(1, data.max_alcohol_max);
        st.base_player_alcohol_max = base_alc_max;
        st.round_femme_penalty = snap
            .round_femme_penalty
            .unwrap_or_else(|| (pre_femme - snap.player_alcohol_max).max(0));
        st.player_alcohol_max = snap.player_alcohol_max.clamp(1, data.max_alcohol_max);

        st.hand_limit = snap.hand_limit.unwrap_or_else(|| {
            (lvl_def.hand_limit + st.passive_hand_limit_bonus + snap.round_mods.hand_limit_bonus)
                .clamp(1, 10)
        });

        st.fam_rule_gauge = snap.fam_rule_gauge.max(0);
        st.reroll_count = snap.reroll_count.max(0);
        st.free_changes_left = snap.free_changes_left.max(0);
        st.player_drinks_drunk_round = snap.player_drinks_drunk_round.max(0);
        st.cool_off_uses = snap.cool_off_uses;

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
        st.fam_triple_forced_next = snap.fam_triple_forced_next;
        st.fam_change_count = snap.fam_change_count;
        st.pending_fam_base_cost = snap
            .pending_fam_base_cost
            .unwrap_or_else(|| infer_fam_base_cost(data, &st, &pending));

        st.hand = HandBuf::new();
        for hc in &snap.hand {
            if let Some(kind) = card_kind_from_skill_id(data, hc.skill_id) {
                st.hand.push(HandCard {
                    kind,
                    remain_turns: hc.remain_turns,
                    sealed: hc.sealed,
                });
            }
        }

        st.double_fist_remaining = snap.double_fist_remaining;
        st.double_fist_proc_pct = snap.double_fist_proc_pct;
        st.first_player_pick = snap.first_player_pick.filter(|&s| s < 3);
        st.bell_of_confusion_active = snap.bell_of_confusion_active;
        st.bell_proc_pct = snap.bell_proc_pct;
        st.skip_player_pick = snap.skip_player_pick;
        st.pukey_kiss_active = snap.pukey_kiss_active;
        st.pukey_kiss_keep_checks = snap.pukey_kiss_keep_checks;
        st.pending_draw_checks = snap.pending_draw_checks;
        st.pending_doping_livers = snap.pending_doping_livers;
        st.locked_trick_type = snap
            .locked_trick_skill_id
            .and_then(|id| find_active_trick_idx(data, id))
            .map(|idx| idx as u8);
        st.req_alcohol_addition = snap.req_alcohol_addition;
        st.trick_coin_cost = snap.trick_coin_cost;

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
            for (s, g) in snap.glasses.iter().enumerate() {
                st.glass_intact[s] = g.intact;
                st.glass_opened[s] = g.opened;
                st.glass_mult[s] = g.mult.max(1);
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
        if phase == Phase::SoulShop {
            for (k, id_opt) in snap.shop_scanned_soul_ids.iter().take(3).enumerate() {
                if let Some(id) = id_opt {
                    st.shop_offers[k] = data
                        .find_soul_index_by_id(id)
                        .with_context(|| format!("Unknown soul ID '{id}'"))?
                        .into();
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

        let w_bust = w_bust_for_lp(st.lp);
        let baseline_pc = advice.root_p_clear;
        let recs: Vec<ActionRecommendation> = advice
            .candidates
            .iter()
            .take(5)
            .map(|c| {
                let act_enum = Action::from_index(c.action);
                ActionRecommendation {
                    action: c.action,
                    label: format_action_label(data, st, act_enum),
                    slot: action_target_slot(act_enum),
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
                        certain: obs[base + 15] > 0.5,
                        expected_alc: obs[base + 17] * 99.0,
                        p_player_bust: obs[base + SLOT_P_BUST_OFFSET],
                        p_fam_kill: obs[base + 21],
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
                .max_by(|a, b| a.1.utility(w_bust).total_cmp(&b.1.utility(w_bust)))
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

        let message = recs
            .first()
            .map(|r| r.label.clone())
            .unwrap_or_else(|| "Ready".to_string());

        AdviceOutput {
            seq: snap.seq,
            status: "ok".to_string(),
            message,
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

fn parse_phase(s: &str) -> Result<Phase> {
    match s {
        "BoardReroll" | "PlayDrinkToBoard" => Ok(Phase::BoardReroll),
        "TrickPhase" | "SelectTrickCard" => Ok(Phase::TrickPhase),
        "SelectGlass" | "SelectGlassPlayer" => Ok(Phase::SelectGlass),
        "DiscardExcess" | "DrawCard" => Ok(Phase::DiscardExcess),
        "FamRuleSuggest" | "SuggestChangeRules" => Ok(Phase::FamRuleSuggest),
        "SoulShop" | "SearchMode" => Ok(Phase::SoulShop),
        "TerminalCleared" | "Cleared" => Ok(Phase::Terminal { cleared: true }),
        "TerminalFailed" | "GameOver" => Ok(Phase::Terminal { cleared: false }),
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

fn format_action_label(data: &GameData, st: &ChallengeState, act: Option<Action>) -> String {
    match act {
        Some(Action::AcceptBoard) => "ACCEPT Board".to_string(),
        Some(Action::RerollBoard) => {
            let cost = st.current_board_reroll_cost(data);
            if cost == 0 {
                "REROLL Board (FREE)".to_string()
            } else {
                format!("REROLL Board ({cost}c)")
            }
        }
        Some(Action::EndTrickPhase) => "END Tricks -> Select Glass".to_string(),
        Some(Action::UseDoubleFist) => "USE Double-Fist".to_string(),
        Some(Action::UseCoolOff) => "USE Cool Off".to_string(),
        Some(Action::UseBellOfConfusion) => "USE Bell of Confusion".to_string(),
        Some(Action::UseDoping) => "USE Doping".to_string(),
        Some(Action::UsePukeyKiss) => "USE Pukey Kiss".to_string(),
        Some(Action::UseResettingShot) => "USE Resetting Shot".to_string(),
        Some(Action::UseCheck(s)) => format!("CHECK Glass {}", s + 1),
        Some(Action::UseDemonsBlessing(s)) => format!("BLESS Glass {}", s + 1),
        Some(Action::UseBreakthrough(s)) => format!("SMASH Glass {} (Breakthrough)", s + 1),
        Some(Action::UseHeavenOrHell { slot, want_hell }) => {
            if want_hell {
                format!("HoH -> HELL Glass {}", slot + 1)
            } else {
                format!("HoH -> WATER Glass {}", slot + 1)
            }
        }
        Some(Action::SelectGlass(s)) => format!("DRINK Glass {}", s + 1),
        Some(Action::DiscardCardType(kind)) => {
            let name = match kind {
                CardKind::Active(idx) => data.active_tricks[idx as usize].name.as_str(),
                CardKind::DemonsLiver(1) => "Demon's Liver Lv.1",
                CardKind::DemonsLiver(2) => "Demon's Liver Lv.2",
                CardKind::DemonsLiver(3) => "Demon's Liver Lv.3",
                CardKind::DemonsLiver(_) => "Demon's Liver Lv.4",
                CardKind::BadBuzz => "Bad Buzz",
            };
            format!("DISCARD {name}")
        }
        Some(Action::AcceptFamRule) => "ACCEPT Fam Rule".to_string(),
        Some(Action::ChangeFamRule) => {
            format!("REROLL Fam Rule ({}c)", st.current_fam_change_cost())
        }
        Some(Action::BuySoulOffer(k)) => {
            if let Some(Some(s_idx)) = st.shop_offers.get(k) {
                let s = &data.souls[*s_idx];
                format!("BUY {} ({}c)", s.name, s.required_coin)
            } else {
                format!("BUY Offer {}", k + 1)
            }
        }
        Some(Action::LeaveSoulShop) => "LEAVE Shop".to_string(),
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
        for s in 0..3 {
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
            glasses[s] = LiveGlass {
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
        max_lp: st.max_lp,
        total_busts: Some(st.total_busts),
        coins: st.coins,
        hand_limit: Some(st.hand_limit),
        fam_rule_gauge: st.fam_rule_gauge,
        reroll_count: st.reroll_count,
        free_changes_left: st.free_changes_left,
        player_drinks_drunk_round: st.player_drinks_drunk_round,
        cool_off_uses: st.cool_off_uses,
        double_fist_remaining: st.double_fist_remaining,
        double_fist_proc_pct: st.double_fist_proc_pct,
        first_player_pick: st.first_player_pick,
        bell_of_confusion_active: st.bell_of_confusion_active,
        bell_proc_pct: st.bell_proc_pct,
        skip_player_pick: st.skip_player_pick,
        pukey_kiss_active: st.pukey_kiss_active,
        pukey_kiss_keep_checks: st.pukey_kiss_keep_checks,
        pending_draw_checks: st.pending_draw_checks,
        pending_doping_livers: st.pending_doping_livers,
        locked_trick_skill_id: st
            .locked_trick_type
            .map(|idx| data.active_tricks[idx as usize].id),
        req_alcohol_addition: st.req_alcohol_addition,
        trick_coin_cost: st.trick_coin_cost,
        fam_triple_forced_next: st.fam_triple_forced_next,
        fam_change_count: st.fam_change_count,
        pending_fam_base_cost: Some(st.pending_fam_base_cost),
        round_femme_penalty: Some(st.round_femme_penalty),
        unlocked_drink_ids,
        skill_ranks,
        owned_unique_soul_ids,
        active_fam_rule_ids,
        pending_fam_rule_ids,
        hand,
        dealt_drink_ids,
        glasses,
        shop_is_lose: st.shop_is_lose,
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
            max_lp: 1,
            total_busts: Some(0),
            coins: 100,
            hand_limit: Some(4),
            fam_rule_gauge: 0,
            reroll_count: 0,
            free_changes_left: 0,
            player_drinks_drunk_round: 0,
            cool_off_uses: 0,
            double_fist_remaining: 0,
            double_fist_proc_pct: 0,
            first_player_pick: None,
            bell_of_confusion_active: false,
            bell_proc_pct: 0,
            skip_player_pick: false,
            pukey_kiss_active: false,
            pukey_kiss_keep_checks: 0,
            pending_draw_checks: 0,
            pending_doping_livers: [0; 4],
            locked_trick_skill_id: None,
            req_alcohol_addition: 0,
            trick_coin_cost: 0,
            fam_triple_forced_next: false,
            fam_change_count: 0,
            pending_fam_base_cost: None,
            round_femme_penalty: None,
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
                },
                LiveHandCard {
                    skill_id: 8,
                    remain_turns: -1,
                    sealed: false,
                },
            ],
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
            shop_searches_left: 0,
            shop_total_offers: None,
            shop_scanned_soul_ids: Vec::new(),
            force_shop_advise: false,
            passive_totals: None,
            round_mods: LiveRoundModifiers::default(),
            next_round_mods: LiveRoundModifiers::default(),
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
}
