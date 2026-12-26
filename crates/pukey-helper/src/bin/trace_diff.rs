//! Verify observable challenge state without reconstructing hidden choices.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use pukey_sim::{
    ChallengeState, GameData, action::CardKind, data::SoulCategory,
    state::FEMME_BLESSING_MAX_PENALTY,
};
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::ExitCode,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    trace: PathBuf,
    #[arg(long)]
    data: Option<PathBuf>,
    #[arg(long, default_value_t = 50)]
    max_reports: usize,
    #[arg(long)]
    strict: bool,
}

#[derive(Clone, Default, Deserialize)]
struct Modifiers {
    #[serde(default)]
    alcohol_max_bonus: i32,
    coin_multiplier: Option<f32>,
}

#[derive(Clone, Deserialize)]
struct Card {
    #[serde(default)]
    skill_id: u8,
}

#[derive(Clone, Deserialize)]
struct Glass {
    intact: bool,
    known_drink_id: Option<i32>,
    overridden_drink_id: Option<i32>,
    mult: i32,
}

#[derive(Clone, Deserialize, Default)]
#[serde(default)]
struct TraceSnapshot {
    seq: u64,
    phase: String,
    round: usize,
    turn_in_round: u32,
    board_gen: u32,
    player_level: usize,
    total_battle_xp: i32,
    lp: i32,
    max_lp: Option<i32>,
    coins: i32,
    player_alcohol: i32,
    player_alcohol_max: i32,
    persistent_alcohol_max_bonus: i32,
    fam_alcohol: i32,
    fam_alcohol_max: Option<i32>,
    passive_totals: Option<Modifiers>,
    round_mods: Modifiers,
    active_fam_rule_ids: Vec<usize>,
    free_changes_left: i32,
    reroll_count: i32,
    ui_reroll_cost: Option<i32>,
    trick_coin_cost: i32,
    req_alcohol_addition: i32,
    dealt_drink_ids: Vec<Option<i32>>,
    glasses: Vec<Glass>,
    hand: Vec<Card>,
    shop_is_lose: bool,
    shop_searches_left: i32,
    owned_unique_soul_ids: Vec<String>,
    hook_events: Vec<String>,
    skip_player_pick: bool,
    pukey_kiss_active: bool,
    double_fist_remaining: u8,
}

impl TraceSnapshot {
    fn mult(&self) -> i32 {
        if self.active_fam_rule_ids.contains(&2) {
            3
        } else if self.active_fam_rule_ids.contains(&1) {
            2
        } else {
            1
        }
    }

    fn gain(&self, base: i32) -> i32 {
        let m = self
            .round_mods
            .coin_multiplier
            .filter(|m| *m >= 0.0)
            .unwrap_or(1.0);
        let mult = f64::from(m) * f64::from(self.mult());
        (f64::from(base.max(0)) * mult).floor() as i32
    }

    fn paid_base(&self, data: &GameData) -> i32 {
        let cost = data.challenge.rounds[self.round - 1].reroll_cost_override;
        (if cost > 0 {
            cost
        } else {
            data.challenge.reroll_cost_base
        }) * self.mult()
    }

    fn sim_state(&self, data: &GameData) -> ChallengeState {
        let mut st = ChallengeState::new(data, 1);
        st.round = self.round.clamp(1, data.challenge.rounds.len());
        st.free_changes_left = self.free_changes_left.max(0);
        st.reroll_count = self.reroll_count.max(0);
        st.fam_alcohol = self.fam_alcohol.max(0);
        st.round_coin_multiplier = self
            .round_mods
            .coin_multiplier
            .filter(|m| *m >= 0.0)
            .unwrap_or(1.0);
        st.clear_active_fam_rules();
        for &id in &self.active_fam_rule_ids {
            if id >= 1 {
                st.add_active_fam_rule(id - 1);
            }
        }
        st
    }

    fn expected_reroll_cost(&self, data: &GameData) -> i32 {
        self.sim_state(data).current_board_reroll_cost(data)
    }

    fn calc_accept_bonus(&self, data: &GameData) -> Option<i32> {
        if self.dealt_drink_ids.len() != 3 {
            return None;
        }
        let mut st = self.sim_state(data);
        for (slot, id_opt) in self.dealt_drink_ids.iter().enumerate() {
            st.glass_drinks[slot] = data.find_drink_index_by_id((*id_opt)?)? as u8;
        }
        Some(st.calc_board_accept_bonus(data))
    }

    fn searches(&self, data: &GameData) -> (i32, i32) {
        let count =
            |alc: i32| (1 + alc / data.search_count_denom.max(1)).clamp(1, data.max_search_count);
        let current = count(self.player_alcohol);
        if self.skip_player_pick
            || self.pukey_kiss_active
            || self
                .hook_events
                .iter()
                .any(|e| matches!(e.as_str(), "BP:Cheer" | "BP:BustBartender"))
        {
            return (current, current);
        }
        let offsets: Vec<i32> = self
            .hand
            .iter()
            .filter_map(|c| match c.skill_id {
                101..=104 => Some(CardKind::DemonsLiver(c.skill_id - 100).alcohol_offset()),
                201..=204 => Some(CardKind::BadBuzz.alcohol_offset()),
                _ => None,
            })
            .filter(|&off| off != 0)
            .collect();
        let apply_per_glass = |ignore_per_glass: bool, raw: i32| -> i32 {
            let mut val = raw.clamp(-99, 99);
            if ignore_per_glass {
                for &off in &offsets {
                    let cur = val.clamp(-99, 99);
                    let next = cur + off;
                    if next > cur {
                        val = next;
                    }
                }
                val.clamp(-99, 99)
            } else {
                for &off in &offsets {
                    val = val.clamp(-99, 99) + off;
                }
                if !offsets.is_empty() && val < 0 {
                    val = 0;
                }
                val.clamp(-99, 99)
            }
        };
        // Consider every public candidate, using the dealt multiset for unopened slots.
        let mut low = Vec::new();
        let mut high = Vec::new();
        for g in self.glasses.iter().filter(|g| g.intact) {
            let known = g.overridden_drink_id.or(g.known_drink_id);
            let slot_mult = if g.overridden_drink_id.is_some() {
                1
            } else {
                self.mult()
            };
            let mut min = i32::MAX;
            let mut max = i32::MIN;
            for d in &data.drinks {
                if let Some(id) = known {
                    if id != d.id {
                        continue;
                    }
                } else if self.dealt_drink_ids.len() == 3
                    && self.dealt_drink_ids.iter().all(Option::is_some)
                    && !self.dealt_drink_ids.contains(&Some(d.id))
                {
                    continue;
                }
                let (lo_base, hi_base) = if d.alcohol_follows_bartender {
                    if self.phase != "Resolving" && self.fam_alcohol >= 0 {
                        let locked = self.fam_alcohol.clamp(0, 99);
                        (locked, locked)
                    } else {
                        (0, 99)
                    }
                } else {
                    (d.alcohol, d.alcohol)
                };
                let eval_glass = |base: i32| -> i32 {
                    let raw = base
                        .saturating_mul(slot_mult)
                        .clamp(-99, 99)
                        .saturating_mul(g.mult)
                        .clamp(-99, 99);
                    apply_per_glass(d.ignore_per_glass_effects, raw)
                };
                let lo = eval_glass(lo_base);
                let hi = eval_glass(hi_base);
                min = min.min(lo.min(hi));
                max = max.max(lo.max(hi));
            }
            if min > max {
                return (1, data.max_search_count);
            }
            low.push(min);
            high.push(max);
        }
        if low.is_empty() {
            return (current, current);
        }
        low.sort_unstable();
        high.sort_unstable();
        let picks = if self.double_fist_remaining > 0 { 2 } else { 1 };
        let mut min = low.iter().take(picks).sum::<i32>();
        let mut max = high.iter().rev().take(picks).sum::<i32>();
        if picks == 2 && min > 0 {
            min /= 2;
        }
        if self.phase == "Resolving" {
            // The last poll may have already included the player's drink.
            min = min.min(0);
            max = max.max(0);
        }
        (
            count(self.player_alcohol + min),
            count(self.player_alcohol + max),
        )
    }
}

// Challenge Fam max lookup uses GameData::challenge_fam_alcohol_max directly.

#[derive(Default)]
struct Stats {
    snapshots: usize,
    active_snapshots: usize,
    rounds: usize,
    invariant_checks: usize,
    transition_checks: usize,
    mismatches: usize,
    reports: Vec<String>,
    max_reports: usize,
    femme_active_turn: Option<u32>,
    femme_counted_turn: Option<u32>,
    femme_resolutions: i32,
    round_started_mid_round: bool,
}

impl Stats {
    fn check(&mut self, s: &TraceSnapshot, field: &str, actual: i32, expected: i32) {
        self.range(s, field, actual, expected, expected);
    }
    fn range(&mut self, s: &TraceSnapshot, field: &str, actual: i32, min: i32, max: i32) {
        if !(min..=max).contains(&actual) {
            self.mismatches += 1;
            if self.reports.len() < self.max_reports {
                let expected = if min == max {
                    min.to_string()
                } else {
                    format!("{min}..={max}")
                };
                self.reports.push(format!(
                    "seq={} round={} turn={} {} {field}: expected {expected}, got {actual}",
                    s.seq, s.round, s.turn_in_round, s.phase
                ));
            }
        }
    }

    fn invariants(&mut self, data: &GameData, s: &TraceSnapshot) {
        let mut checks = 0;
        if let Some(v) = s.fam_alcohol_max {
            self.check(
                s,
                "fam_alcohol_max",
                v,
                data.challenge_fam_alcohol_max(s.round),
            );
            checks += 1;
        }
        if s.phase == "BoardReroll"
            && let Some(v) = s.ui_reroll_cost
        {
            self.check(s, "ui_reroll_cost", v, s.expected_reroll_cost(data));
            checks += 1;
        }
        self.check(
            s,
            "player_level",
            s.player_level as i32,
            data.level_for_challenge_xp(s.total_battle_xp) as i32,
        );
        checks += 1;
        let level = data.player_level(s.player_level);
        if let Some(v) = s.max_lp {
            self.check(s, "max_lp", v, level.lp);
            checks += 1;
        }
        if let Some(p) = &s.passive_totals
            && (s.phase != "SoulShop" || s.shop_is_lose)
        {
            let base = (level.alcohol_max
                + p.alcohol_max_bonus
                + s.persistent_alcohol_max_bonus
                + s.round_mods.alcohol_max_bonus)
                .clamp(0, data.max_alcohol_max);
            let delta = base - s.player_alcohol_max;
            let step_ok = s.player_alcohol_max >= 0
                && (s.player_alcohol_max == 0 || delta % FEMME_BLESSING_MAX_PENALTY == 0);
            if !(self.round_started_mid_round && delta > 0 && step_ok) {
                let max_penalty = self.femme_resolutions * FEMME_BLESSING_MAX_PENALTY;
                if !(delta >= 0 && delta <= max_penalty && step_ok) {
                    self.check(s, "player_alcohol_max", s.player_alcohol_max, base);
                }
                checks += 1;
            }
        }
        if matches!(
            s.phase.as_str(),
            "BoardReroll" | "TrickPhase" | "SelectGlass"
        ) {
            self.check(
                s,
                "trick_coin_cost",
                s.trick_coin_cost,
                if s.active_fam_rule_ids.contains(&19) {
                    100 * s.mult()
                } else {
                    0
                },
            );
            self.check(
                s,
                "req_alcohol_addition",
                s.req_alcohol_addition,
                if s.active_fam_rule_ids.contains(&9) {
                    20
                } else {
                    0
                },
            );
            checks += 2;
        }
        self.invariant_checks += checks;
    }

    fn transition(
        &mut self,
        data: &GameData,
        p: &TraceSnapshot,
        s: &TraceSnapshot,
        pre_resolving: Option<&TraceSnapshot>,
    ) {
        let same_turn = p.turn_in_round == s.turn_in_round;
        let credited = |gain| p.coins.saturating_add(gain).clamp(0, data.max_coins);
        match (p.phase.as_str(), s.phase.as_str()) {
            ("BoardReroll", "BoardReroll") if same_turn && s.board_gen > p.board_gen => {
                let steps = (s.board_gen - p.board_gen) as i32;
                let free = (p.free_changes_left - steps).max(0);
                let paid = (steps - p.free_changes_left).max(0);
                self.check(s, "free_changes_left", s.free_changes_left, free);
                self.check(s, "reroll_count", s.reroll_count, p.reroll_count + paid);
                let cost = i64::from(p.paid_base(data))
                    * i64::from(paid)
                    * (2 * i64::from(p.reroll_count) + i64::from(paid) + 1)
                    / 2;
                self.check(
                    s,
                    "BoardReroll.coins",
                    s.coins,
                    (i64::from(p.coins) - cost).max(0) as i32,
                );
                self.transition_checks += 3;
            }
            ("SoulShop", "SoulShop") if s.shop_is_lose == p.shop_is_lose => {
                let mut added = s
                    .owned_unique_soul_ids
                    .iter()
                    .filter(|id| !p.owned_unique_soul_ids.contains(id));
                let removed = p
                    .owned_unique_soul_ids
                    .iter()
                    .any(|id| !s.owned_unique_soul_ids.contains(id));
                if !removed
                    && let Some(id) = added.next()
                    && added.next().is_none()
                    && let Some(index) = data.find_soul_index_by_id(id)
                    && data.souls[index].category != SoulCategory::Common
                {
                    self.check(
                        s,
                        "SoulShop.shop_searches_left",
                        s.shop_searches_left,
                        p.shop_searches_left,
                    );
                    self.check(
                        s,
                        "SoulShop.required_coin",
                        p.coins - s.coins,
                        data.souls[index].required_coin,
                    );
                    self.transition_checks += 2;
                }
            }
            (phase, "SoulShop") if phase != "SoulShop" => {
                if s.shop_is_lose {
                    self.check(s, "LoseShop.shop_searches_left", s.shop_searches_left, 1);
                    let ref_snap = if p.phase != "Resolving" {
                        Some(p)
                    } else {
                        pre_resolving
                    };
                    if let Some(pre) = ref_snap {
                        let delta_lp = (data.player_level(s.player_level).lp
                            - data.player_level(pre.player_level).lp)
                            .max(0);
                        self.check(s, "lp", s.lp, pre.lp - 1 + delta_lp);
                    } else {
                        let delta_lp = (data.player_level(s.player_level).lp
                            - data.player_level(p.player_level).lp)
                            .max(0);
                        self.range(s, "lp", s.lp, p.lp - 1 + delta_lp, p.lp + delta_lp);
                    }
                    self.transition_checks += 2;
                    if p.hook_events
                        .iter()
                        .any(|e| matches!(e.as_str(), "BP:Cheer" | "BP:BustPlayer"))
                        || (p.phase == "Resolving" && p.fam_alcohol > 0)
                    {
                        self.check(s, "LoseShop.fam_alcohol", s.fam_alcohol, p.fam_alcohol / 10);
                        self.transition_checks += 1;
                    }
                } else {
                    let (min, max) = p.searches(data);
                    self.range(
                        s,
                        "WinShop.shop_searches_left",
                        s.shop_searches_left,
                        min,
                        max,
                    );
                    self.range(
                        s,
                        "total_battle_xp",
                        s.total_battle_xp,
                        p.total_battle_xp,
                        i32::MAX,
                    );
                    self.transition_checks += 2;
                }
            }
            ("DiscardExcess", phase)
                if same_turn
                    && !phase.starts_with("Terminal")
                    && s.hand.len() < p.hand.len()
                    && !s
                        .hook_events
                        .iter()
                        .any(|e| e.starts_with("BP:Bust") || e.starts_with("Shop")) =>
            {
                let k = (p.hand.len() - s.hand.len()) as i32;
                self.check(
                    s,
                    "DiscardExcess.coins",
                    s.coins,
                    credited(p.gain(data.hand_discard_coin_per_card) * k),
                );
                self.transition_checks += 1;
            }
            _ => {}
        }
    }
}

fn verify(data: &GameData, reader: impl BufRead, max_reports: usize) -> Result<Stats> {
    let mut stats = Stats {
        max_reports,
        ..Default::default()
    };
    let mut prev: Option<TraceSnapshot> = None;
    let mut board_entry: Option<TraceSnapshot> = None;
    let mut pre_resolving: Option<TraceSnapshot> = None;
    for (i, line) in reader.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let s: TraceSnapshot = serde_json::from_str(&line)
            .with_context(|| format!("invalid snapshot at line {}", i + 1))?;
        stats.snapshots += 1;
        if s.phase == "Idle" {
            prev = None;
            board_entry = None;
            pre_resolving = None;
            continue;
        }
        ensure!(
            !s.phase.is_empty() && (1..=data.challenge.rounds.len()).contains(&s.round),
            "invalid phase or round at line {}",
            i + 1
        );
        stats.active_snapshots += 1;
        let same_run = prev.as_ref().is_some_and(|p| {
            p.round == s.round
                && s.seq > p.seq
                && !(s.round == 1
                    && s.hook_events
                        .iter()
                        .any(|e| e == "Start" || e == "BP:Start"))
        });
        if same_run {
            let p = prev.as_ref().unwrap();
            stats.transition(data, p, &s, pre_resolving.as_ref());
            if matches!(s.phase.as_str(), "TrickPhase" | "SelectGlass")
                && let Some(entry) = board_entry.take()
                && entry.round == s.round
                && entry.turn_in_round == s.turn_in_round
                && entry.board_gen == s.board_gen
                && (s.trick_coin_cost == 0 || s.hand.len() == entry.hand.len())
                && let Some(gain) = entry.calc_accept_bonus(data)
            {
                let expected = entry.coins.saturating_add(gain).clamp(0, data.max_coins);
                stats.check(&s, "AcceptBoard.coins", s.coins, expected);
                stats.transition_checks += 1;
            }
            if stats.femme_active_turn == Some(p.turn_in_round)
                && stats.femme_counted_turn != Some(p.turn_in_round)
                && (s.turn_in_round > p.turn_in_round
                    || matches!(s.phase.as_str(), "Resolving" | "DiscardExcess" | "SoulShop"))
            {
                stats.femme_resolutions += 1;
                stats.femme_counted_turn = Some(p.turn_in_round);
            }
        } else {
            stats.rounds += 1;
            stats.femme_active_turn = None;
            stats.femme_counted_turn = None;
            stats.femme_resolutions = 0;
            stats.round_started_mid_round = s.turn_in_round > 1;
            board_entry = None;
            pre_resolving = None;
        }
        if s.active_fam_rule_ids.contains(&17)
            && matches!(
                s.phase.as_str(),
                "BoardReroll" | "TrickPhase" | "SelectGlass" | "Resolving"
            )
        {
            stats.femme_active_turn = Some(s.turn_in_round);
        }
        if s.phase == "BoardReroll"
            && s.dealt_drink_ids.len() == 3
            && s.dealt_drink_ids.iter().all(Option::is_some)
        {
            let same_deal = board_entry.as_ref().is_some_and(|e| {
                e.round == s.round
                    && e.turn_in_round == s.turn_in_round
                    && e.board_gen == s.board_gen
            });
            if !same_deal {
                board_entry = Some(s.clone());
            }
        } else if !matches!(s.phase.as_str(), "BoardReroll" | "Resolving") {
            board_entry = None;
        }
        stats.invariants(data, &s);
        if matches!(
            s.phase.as_str(),
            "BoardReroll" | "TrickPhase" | "SelectGlass"
        ) {
            pre_resolving = Some(s.clone());
        } else if s.phase == "SoulShop" {
            pre_resolving = None;
        }
        prev = Some(s);
    }
    Ok(stats)
}

fn main() -> Result<ExitCode> {
    let args = Args::parse();
    let data = args
        .data
        .as_deref()
        .map_or_else(GameData::load_default, GameData::load)?;
    let stats = verify(
        &data,
        BufReader::new(File::open(&args.trace).with_context(|| args.trace.display().to_string())?),
        args.max_reports,
    )?;
    for report in stats.reports {
        println!("{report}");
    }
    println!(
        "snapshots={} active_snapshots={} rounds={} invariant_checks={} transition_checks={} mismatches={}",
        stats.snapshots,
        stats.active_snapshots,
        stats.rounds,
        stats.invariant_checks,
        stats.transition_checks,
        stats.mismatches
    );
    Ok(if args.strict && stats.mismatches > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn fixture(data: &GameData) -> Vec<Value> {
        let soul = data
            .souls
            .iter()
            .find(|s| s.category == SoulCategory::Unique && s.required_coin > 0)
            .unwrap();
        let level = data.player_level(1);
        let mut frames = Vec::new();
        let ids = [10, 10, 2].map(|i| data.drink(i).id);
        let mut state = json!({"round":1,"turn_in_round":1,"player_level":1,"max_lp":level.lp,"lp":level.lp,
            "player_alcohol":6,"player_alcohol_max":level.alcohol_max,"passive_totals":{},
            "fam_alcohol_max":data.challenge_fam_alcohol_max(1),"active_fam_rule_ids":[1],
            "dealt_drink_ids":ids,"phase":"BoardReroll","board_gen":1,"free_changes_left":1,"ui_reroll_cost":0,"coins":500});
        for patch in [
            json!({}),
            json!({"board_gen":2,"free_changes_left":0,"ui_reroll_cost":100}),
            json!({"board_gen":4,"reroll_count":2,"ui_reroll_cost":300,"coins":200}),
            json!({"phase":"TrickPhase","coins":272}),
            json!({"phase":"DiscardExcess","hand":[{},{},{},{}]}),
            json!({"phase":"Resolving","hand":[{},{}],"coins":352,"active_fam_rule_ids":[]}),
            json!({"phase":"SoulShop","shop_searches_left":2}),
            json!({"owned_unique_soul_ids":[soul.soul_id],"coins":352-soul.required_coin,"shop_searches_left":2}),
            json!({"phase":"Resolving","round":2,"fam_alcohol_max":data.challenge_fam_alcohol_max(2),"fam_alcohol":23}),
            json!({"phase":"SoulShop","shop_is_lose":true,"shop_searches_left":1,"lp":level.lp-1,"fam_alcohol":2}),
        ] {
            state
                .as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            state["seq"] = json!(frames.len() + 1);
            frames.push(state.clone());
        }
        frames
    }

    fn run(data: &GameData, frames: &[Value], limit: usize) -> Stats {
        let lines = frames
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        verify(data, lines.as_bytes(), limit).unwrap()
    }

    #[test]
    fn clean_run_with_free_and_rapid_paid_rerolls() {
        let data = GameData::load_default().unwrap();
        let stats = run(&data, &fixture(&data), 50);
        assert_eq!(stats.mismatches, 0, "{:?}", stats.reports);
        assert_eq!(
            (
                stats.rounds,
                stats.active_snapshots,
                stats.transition_checks
            ),
            (2, 10, 15)
        );
    }

    #[test]
    fn win_bounds_use_visible_deal_and_opened_glass() {
        let data = GameData::load_default().unwrap();
        let mut s: TraceSnapshot = serde_json::from_value(json!({
            "phase":"SelectGlass","player_alcohol":6,"dealt_drink_ids":[10,20,30],
            "glasses":[{"intact":true,"mult":1}],"hand":[{"skill_id":101}]
        }))
        .unwrap();
        assert_eq!(s.searches(&data), (1, 3));
        s.glasses[0].known_drink_id = Some(20);
        assert_eq!(s.searches(&data), (3, 3));
        s.hook_events.push("BP:Cheer".into());
        assert_eq!(s.searches(&data), (2, 2));
    }

    #[test]
    fn reports_each_corrupted_field() {
        let data = GameData::load_default().unwrap();
        for (i, field, diagnostic) in [
            (0, "fam_alcohol_max", "fam_alcohol_max"),
            (3, "coins", "AcceptBoard.coins"),
            (1, "ui_reroll_cost", "ui_reroll_cost"),
            (5, "coins", "DiscardExcess.coins"),
            (2, "max_lp", "max_lp"),
            (7, "coins", "SoulShop.required_coin"),
            (9, "shop_searches_left", "LoseShop.shop_searches_left"),
            (6, "shop_searches_left", "WinShop.shop_searches_left"),
            (9, "fam_alcohol", "LoseShop.fam_alcohol"),
            (2, "reroll_count", "reroll_count"),
            (3, "trick_coin_cost", "trick_coin_cost"),
            (0, "req_alcohol_addition", "req_alcohol_addition"),
            (4, "player_alcohol_max", "player_alcohol_max"),
            (4, "player_level", "player_level"),
        ] {
            let mut frames = fixture(&data);
            frames[i][field] = json!(999);
            let stats = run(&data, &frames, 50);
            assert!(
                stats.reports.iter().any(|r| r.contains(diagnostic)),
                "{diagnostic}: {:?}",
                stats.reports
            );
        }
    }

    #[test]
    fn accept_board_checks_across_intermediate_resolving_frame() {
        let data = GameData::load_default().unwrap();
        let ids = [10, 10, 2].map(|i| data.drink(i).id);
        let mk = |seq: u64, phase: &str, coins: i32| {
            json!({
                "seq": seq, "round": 1, "turn_in_round": 1, "board_gen": 2,
                "player_level": 1, "fam_alcohol_max": data.challenge_fam_alcohol_max(1),
                "active_fam_rule_ids": [1], "dealt_drink_ids": ids,
                "phase": phase, "coins": coins
            })
        };
        let settled_after_resolving = run(
            &data,
            &[
                mk(1, "BoardReroll", 200),
                mk(2, "Resolving", 200),
                mk(3, "TrickPhase", 272),
            ],
            50,
        );
        assert_eq!(
            settled_after_resolving.mismatches, 0,
            "{:?}",
            settled_after_resolving.reports
        );
        assert_eq!(settled_after_resolving.transition_checks, 1);

        let settled_before_resolving = run(
            &data,
            &[
                mk(1, "BoardReroll", 200),
                mk(2, "BoardReroll", 272),
                mk(3, "Resolving", 272),
                mk(4, "TrickPhase", 272),
            ],
            50,
        );
        assert_eq!(
            settled_before_resolving.mismatches, 0,
            "{:?}",
            settled_before_resolving.reports
        );
        assert_eq!(settled_before_resolving.transition_checks, 1);

        let bad = run(
            &data,
            &[
                mk(1, "BoardReroll", 200),
                mk(2, "Resolving", 272),
                mk(3, "TrickPhase", 271),
            ],
            50,
        );
        assert_eq!(bad.mismatches, 1);
        assert!(bad.reports[0].contains("AcceptBoard.coins"));
    }

    #[test]
    fn lose_and_win_shop_handle_resolving_frames_and_fam_cap() {
        let data = GameData::load_default().unwrap();
        let fam_max = data.challenge_fam_alcohol_max(2);
        let xp3 = data.challenge_xp_bounds(3).0;
        let max_lp3 = data.player_level(3).lp;

        // LoseShop: LP already debited in Resolving (`1 -> 1`), using pre-resolving `lp=2` passes.
        let lose_ok = run(
            &data,
            &[
                json!({
                    "seq": 1, "round": 2, "turn_in_round": 1, "player_level": 3,
                    "total_battle_xp": xp3, "max_lp": max_lp3, "lp": 2,
                    "fam_alcohol": 23, "fam_alcohol_max": fam_max, "phase": "SelectGlass"
                }),
                json!({
                    "seq": 2, "round": 2, "turn_in_round": 1, "player_level": 3,
                    "total_battle_xp": xp3, "max_lp": max_lp3, "lp": 1,
                    "fam_alcohol": 23, "fam_alcohol_max": fam_max, "phase": "Resolving"
                }),
                json!({
                    "seq": 3, "round": 2, "turn_in_round": 1, "player_level": 3,
                    "total_battle_xp": xp3, "max_lp": max_lp3, "lp": 1,
                    "fam_alcohol": 2, "fam_alcohol_max": fam_max,
                    "phase": "SoulShop", "shop_is_lose": true, "shop_searches_left": 1
                }),
            ],
            50,
        );
        assert_eq!(lose_ok.mismatches, 0, "{:?}", lose_ok.reports);

        // LoseShop: wrong `fam_alcohol = 0` when `p.fam_alcohol = 23` is caught.
        let lose_bad = run(
            &data,
            &[
                json!({
                    "seq": 1, "round": 2, "turn_in_round": 1, "player_level": 3,
                    "total_battle_xp": xp3, "max_lp": max_lp3, "lp": 2,
                    "fam_alcohol": 23, "fam_alcohol_max": fam_max, "phase": "SelectGlass"
                }),
                json!({
                    "seq": 2, "round": 2, "turn_in_round": 1, "player_level": 3,
                    "total_battle_xp": xp3, "max_lp": max_lp3, "lp": 1,
                    "fam_alcohol": 23, "fam_alcohol_max": fam_max, "phase": "Resolving"
                }),
                json!({
                    "seq": 3, "round": 2, "turn_in_round": 1, "player_level": 3,
                    "total_battle_xp": xp3, "max_lp": max_lp3, "lp": 1,
                    "fam_alcohol": 0, "fam_alcohol_max": fam_max,
                    "phase": "SoulShop", "shop_is_lose": true, "shop_searches_left": 1
                }),
            ],
            50,
        );
        assert_eq!(lose_bad.mismatches, 1);
        assert!(lose_bad.reports[0].contains("LoseShop.fam_alcohol"));

        // WinShop from Resolving with 1 intact glass already-settled alcohol (0 delta allowed)
        // and Fam already over cap still admits player drink searches.
        let win_res_one_glass: TraceSnapshot = serde_json::from_value(json!({
            "phase": "Resolving",
            "player_alcohol": 6,
            "fam_alcohol": fam_max,
            "fam_alcohol_max": fam_max,
            "glasses": [{"intact": true, "overridden_drink_id": 20, "mult": 1}]
        }))
        .unwrap();
        // Alcohol=6 already gives 2 searches; +4 if not settled gives 3 searches; 0 delta keeps 2.
        assert_eq!(win_res_one_glass.searches(&data), (2, 3));

        // Fam already >= fam_alcohol_max before player drinks still includes player's drink range.
        let win_fam_cap: TraceSnapshot = serde_json::from_value(json!({
            "phase": "SelectGlass",
            "player_alcohol": 4,
            "fam_alcohol": fam_max,
            "fam_alcohol_max": fam_max,
            "glasses": [{"intact": true, "known_drink_id": 20, "mult": 1}]
        }))
        .unwrap();
        assert_eq!(win_fam_cap.searches(&data), (2, 2));
    }

    #[test]
    fn searches_handles_multiplied_water_and_per_glass_liver_bad_buzz() {
        let data = GameData::load_default().unwrap();

        // Water (-3) blessed x4 under Double (-3 * 2 * 4 = -24), starting at 26 -> 2 (1 search).
        let blessed_water: TraceSnapshot = serde_json::from_value(json!({
            "phase": "SelectGlass",
            "player_alcohol": 26,
            "active_fam_rule_ids": [1],
            "dealt_drink_ids": [30, 30, 30],
            "glasses": [
                {"intact": true, "known_drink_id": 30, "mult": 4},
                {"intact": true, "known_drink_id": 30, "mult": 4},
                {"intact": true, "known_drink_id": 30, "mult": 4}
            ]
        }))
        .unwrap();
        assert_eq!(blessed_water.searches(&data), (1, 1));

        // HoH-overridden Water ignores Double (-3 * 4 = -12), starting at 26 -> 14 (3 searches).
        let hoh_water: TraceSnapshot = serde_json::from_value(json!({
            "phase": "SelectGlass",
            "player_alcohol": 26,
            "active_fam_rule_ids": [1],
            "dealt_drink_ids": [10, 10, 10],
            "glasses": [
                {"intact": true, "overridden_drink_id": 30, "mult": 4},
                {"intact": true, "overridden_drink_id": 30, "mult": 4},
                {"intact": true, "overridden_drink_id": 30, "mult": 4}
            ]
        }))
        .unwrap();
        assert_eq!(hoh_water.searches(&data), (3, 3));

        // Double-Fist with Bad Buzz (+1) applies per glass: two +1 glasses -> +4 total (7 -> 11).
        let buzz_df: TraceSnapshot = serde_json::from_value(json!({
            "phase": "SelectGlass",
            "player_alcohol": 7,
            "double_fist_remaining": 2,
            "hand": [{"skill_id": 201}],
            "dealt_drink_ids": [10, 10, 10],
            "glasses": [
                {"intact": true, "known_drink_id": 10, "mult": 1},
                {"intact": true, "known_drink_id": 10, "mult": 1},
                {"intact": true, "known_drink_id": 10, "mult": 1}
            ]
        }))
        .unwrap();
        // Without halve: 7 + 4 = 11 -> searches = 1 + 11/5 = 3; with halve: 7 + 2 = 9 -> 2.
        assert_eq!(buzz_df.searches(&data), (2, 3));

        // Astaquila applies both `slot_mult` and `g.mult` to the locked Fam alcohol (or 0..=99 while Resolving).
        let astaq_mult: TraceSnapshot = serde_json::from_value(json!({
            "phase": "SelectGlass",
            "fam_alcohol": 8,
            "player_alcohol": 0,
            "dealt_drink_ids": [120, 120, 120],
            "glasses": [
                {"intact": true, "known_drink_id": 120, "mult": 2},
                {"intact": true, "known_drink_id": 120, "mult": 2},
                {"intact": true, "known_drink_id": 120, "mult": 2}
            ]
        }))
        .unwrap();
        assert_eq!(astaq_mult.searches(&data), (4, 4));

        let astaq_double: TraceSnapshot = serde_json::from_value(json!({
            "phase": "SelectGlass",
            "fam_alcohol": 2,
            "player_alcohol": 10,
            "active_fam_rule_ids": [1],
            "dealt_drink_ids": [120, 120, 120],
            "glasses": [
                {"intact": true, "known_drink_id": 120, "mult": 2},
                {"intact": true, "known_drink_id": 120, "mult": 2},
                {"intact": true, "known_drink_id": 120, "mult": 2}
            ]
        }))
        .unwrap();
        assert_eq!(astaq_double.searches(&data), (4, 4));

        let astaq_resolving: TraceSnapshot = serde_json::from_value(json!({
            "phase": "Resolving",
            "fam_alcohol": 4,
            "player_alcohol": 10,
            "dealt_drink_ids": [120, 120, 120],
            "glasses": [
                {"intact": true, "known_drink_id": 120, "mult": 2},
                {"intact": true, "known_drink_id": 120, "mult": 2},
                {"intact": true, "known_drink_id": 120, "mult": 2}
            ]
        }))
        .unwrap();
        assert_eq!(astaq_resolving.searches(&data), (3, 4));

        // Bogus search decrement (2 -> 1) on a single unique-soul purchase must be flagged.
        let mut frames = fixture(&data);
        frames[7]["shop_searches_left"] = json!(1);
        let stats = run(&data, &frames, 50);
        assert!(
            stats
                .reports
                .iter()
                .any(|r| r.contains("SoulShop.shop_searches_left")),
            "expected search decrement mismatch, got {:?}",
            stats.reports
        );
    }

    #[test]
    fn femmes_blessing_bounds_penalties_by_resolutions() {
        let data = GameData::load_default().unwrap();
        let base_max = data.player_level(1).alcohol_max;
        let fam_max = data.challenge_fam_alcohol_max(1);
        let mk = |seq: u64, turn: u32, phase: &str, rules: &[i32], alc_max: i32| {
            json!({
                "seq": seq, "round": 1, "turn_in_round": turn, "player_level": 1,
                "passive_totals": {}, "player_alcohol_max": alc_max,
                "fam_alcohol_max": fam_max, "active_fam_rule_ids": rules,
                "phase": phase
            })
        };

        // Impossible -10 penalty before any Femme resolution fails.
        let before_res = run(&data, &[mk(1, 1, "BoardReroll", &[17], base_max - 10)], 50);
        assert_eq!(before_res.mismatches, 1);
        assert!(before_res.reports[0].contains("player_alcohol_max"));

        // -10 after 1 resolution passes.
        let one_ok = run(
            &data,
            &[
                mk(1, 1, "BoardReroll", &[17], base_max),
                mk(2, 1, "Resolving", &[17], base_max - 10),
            ],
            50,
        );
        assert_eq!(one_ok.mismatches, 0, "{:?}", one_ok.reports);

        // -20 after only 1 resolution fails.
        let over_penalty = run(
            &data,
            &[
                mk(1, 1, "BoardReroll", &[17], base_max),
                mk(2, 1, "Resolving", &[17], base_max - 20),
            ],
            50,
        );
        assert_eq!(over_penalty.mismatches, 1);
        assert!(over_penalty.reports[0].contains("player_alcohol_max"));
    }

    #[test]
    fn idle_and_sequence_reset_break_transitions_and_clear_femme() {
        let data = GameData::load_default().unwrap();
        let mut frames = fixture(&data);
        frames.truncate(2);
        frames[0]["active_fam_rule_ids"] = json!([17]);
        frames[1]["seq"] = json!(1);
        frames[1]["player_alcohol_max"] = json!(data.player_level(1).alcohol_max - 10);
        frames.push(json!({"phase":"Idle"}));
        frames.push(frames[1].clone());
        frames[3]["seq"] = json!(2);
        let stats = run(&data, &frames, 1);
        assert_eq!(
            (stats.snapshots, stats.active_snapshots, stats.rounds),
            (4, 3, 3)
        );
        assert_eq!(
            (
                stats.transition_checks,
                stats.mismatches,
                stats.reports.len()
            ),
            (0, 2, 1)
        );
    }
}
