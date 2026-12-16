//! Verify observable challenge state without reconstructing hidden choices.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use pukey_sim::{
    GameData, action::CardKind, data::SoulCategory, state::FEMME_BLESSING_MAX_PENALTY,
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

#[derive(Default, Deserialize)]
struct Modifiers {
    #[serde(default)]
    alcohol_max_bonus: i32,
    coin_multiplier: Option<f32>,
}

#[derive(Deserialize)]
struct Card {
    #[serde(default)]
    skill_id: u8,
}

#[derive(Deserialize)]
struct Glass {
    intact: bool,
    known_drink_id: Option<i32>,
    overridden_drink_id: Option<i32>,
    mult: i32,
}

#[derive(Deserialize, Default)]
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
            .filter(|m| *m >= 0.)
            .unwrap_or(1.);
        (base as f32 * m * self.mult() as f32).floor().max(0.) as i32
    }

    fn paid_base(&self, data: &GameData) -> i32 {
        let cost = data.challenge.rounds[self.round - 1].reroll_cost_override;
        (if cost > 0 {
            cost
        } else {
            data.challenge.reroll_cost_base
        }) * self.mult()
    }

    fn expected_reroll_cost(&self, data: &GameData) -> i32 {
        if self.free_changes_left > 0 {
            0
        } else {
            self.paid_base(data) * (self.reroll_count + 1)
        }
    }

    // TODO(post-merge): use ChallengeState::calc_board_accept_bonus.
    fn calc_accept_bonus(&self, data: &GameData) -> Option<i32> {
        let mut values = [0; 3];
        let mut total = 0;
        if self.dealt_drink_ids.len() != 3 {
            return None;
        }
        for (value, id) in values.iter_mut().zip(&self.dealt_drink_ids) {
            let d = data.drink(data.find_drink_index_by_id((*id)?)?);
            *value = if d.ignore_per_glass_effects {
                d.alcohol
            } else {
                (d.alcohol * self.mult()).clamp(-99, 99)
            };
            total += *value + 5 * i32::from(d.is_special);
        }
        let [a, b, c] = values;
        Some(self.gain(if a == b && b == c {
            total * 2
        } else if a == b || b == c || a == c {
            total * 3 / 2
        } else {
            total
        }))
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
            || self
                .fam_alcohol_max
                .is_some_and(|limit| self.fam_alcohol >= limit)
        {
            return (current, current);
        }
        let offset: i32 = self
            .hand
            .iter()
            .map(|c| match c.skill_id {
                101..=104 => CardKind::DemonsLiver(c.skill_id - 100).alcohol_offset(),
                201..=204 => CardKind::BadBuzz.alcohol_offset(),
                _ => 0,
            })
            .sum();
        // Consider every public candidate, using the dealt multiset for unopened slots.
        let mut low = Vec::new();
        let mut high = Vec::new();
        for g in self.glasses.iter().filter(|g| g.intact) {
            let known = g.overridden_drink_id.or(g.known_drink_id);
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
                if d.alcohol_follows_bartender {
                    min = min.min(0);
                    max = max.max(99);
                } else {
                    let delta = if d.ignore_per_glass_effects {
                        d.alcohol
                    } else {
                        (d.alcohol * self.mult() * g.mult).clamp(-99, 99)
                    };
                    min = min.min(delta);
                    max = max.max(delta);
                }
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
        let mut min = low.iter().take(picks).sum::<i32>() + offset;
        let mut max = high.iter().rev().take(picks).sum::<i32>() + offset;
        if picks == 2 && min > 0 {
            min /= 2;
        }
        if self.phase == "Resolving" && low.len() > 1 {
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

// TODO(post-merge): use data.challenge_fam_alcohol_max.
fn expected_challenge_fam_max(data: &GameData, round: usize) -> i32 {
    (data.challenge.rounds[round - 1].fam_alcohol_max * 3 / 2).max(1)
}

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
    saw_femme: bool,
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
        self.saw_femme |= s.active_fam_rule_ids.contains(&17);
        if let Some(v) = s.fam_alcohol_max {
            self.check(
                s,
                "fam_alcohol_max",
                v,
                expected_challenge_fam_max(data, s.round),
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
                .clamp(1, data.max_alcohol_max);
            let delta = base - s.player_alcohol_max;
            let applies = self.saw_femme
                && delta >= 0
                && (s.player_alcohol_max == 1 || delta % FEMME_BLESSING_MAX_PENALTY == 0);
            if !applies || s.player_alcohol_max < 1 {
                self.check(s, "player_alcohol_max", s.player_alcohol_max, base);
            }
            checks += 1;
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

    fn transition(&mut self, data: &GameData, p: &TraceSnapshot, s: &TraceSnapshot) {
        let same_turn = p.turn_in_round == s.turn_in_round;
        let credited = |gain| p.coins.saturating_add(gain).clamp(0, data.max_coins);
        match (p.phase.as_str(), s.phase.as_str()) {
            ("BoardReroll", "TrickPhase") if same_turn && p.board_gen == s.board_gen => {
                if let Some(gain) = p.calc_accept_bonus(data) {
                    self.check(s, "AcceptBoard.coins", s.coins, credited(gain));
                    self.transition_checks += 1;
                }
            }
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
            ("SoulShop", "SoulShop") if s.shop_searches_left + 1 == p.shop_searches_left => {
                let mut added = s
                    .owned_unique_soul_ids
                    .iter()
                    .filter(|id| !p.owned_unique_soul_ids.contains(id));
                if let Some(id) = added.next()
                    && added.next().is_none()
                    && let Some(index) = data.find_soul_index_by_id(id)
                    && data.souls[index].category != SoulCategory::Common
                {
                    self.check(
                        s,
                        "SoulShop.required_coin",
                        p.coins - s.coins,
                        data.souls[index].required_coin,
                    );
                    self.transition_checks += 1;
                }
            }
            (phase, "SoulShop") if phase != "SoulShop" => {
                if s.shop_is_lose {
                    self.check(s, "LoseShop.shop_searches_left", s.shop_searches_left, 1);
                    self.check(s, "lp", s.lp, p.lp - 1);
                    if s.fam_alcohol > 0 {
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
                }
                self.transition_checks += 2;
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
                    credited(p.gain(data.hand_discard_coin_per_card * k)),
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
            continue;
        }
        ensure!(
            !s.phase.is_empty() && (1..=data.challenge.rounds.len()).contains(&s.round),
            "invalid phase or round at line {}",
            i + 1
        );
        stats.active_snapshots += 1;
        if let Some(p) = prev.as_ref()
            && p.round == s.round
            && s.seq > p.seq
            && !(s.round == 1
                && s.hook_events
                    .iter()
                    .any(|e| e == "Start" || e == "BP:Start"))
        {
            stats.transition(data, p, &s);
        } else {
            stats.rounds += 1;
            stats.saw_femme = false;
        }
        stats.invariants(data, &s);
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
            "fam_alcohol_max":expected_challenge_fam_max(data,1),"active_fam_rule_ids":[1],
            "dealt_drink_ids":ids,"phase":"BoardReroll","board_gen":1,"free_changes_left":1,"ui_reroll_cost":0,"coins":500});
        for patch in [
            json!({}),
            json!({"board_gen":2,"free_changes_left":0,"ui_reroll_cost":100}),
            json!({"board_gen":4,"reroll_count":2,"ui_reroll_cost":300,"coins":200}),
            json!({"phase":"TrickPhase","coins":280}),
            json!({"phase":"DiscardExcess","hand":[{},{},{},{}]}),
            json!({"phase":"Resolving","hand":[{},{}],"coins":360,"active_fam_rule_ids":[]}),
            json!({"phase":"SoulShop","shop_searches_left":2}),
            json!({"owned_unique_soul_ids":[soul.soul_id],"coins":360-soul.required_coin,"shop_searches_left":1}),
            json!({"phase":"Resolving","round":2,"fam_alcohol_max":expected_challenge_fam_max(data,2),"fam_alcohol":23}),
            json!({"phase":"SoulShop","shop_is_lose":true,"lp":level.lp-1,"fam_alcohol":2}),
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
            (2, 10, 14)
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
