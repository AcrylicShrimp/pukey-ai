use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const NUM_DRINKS: usize = 12;
pub const NUM_ACTIVE_TRICKS: usize = 10;
pub const NUM_FAM_SKILLS: usize = 19;

pub const WATER_DRINK_ID: i32 = 30;
pub const HELLSPIRYTUS_DRINK_ID: i32 = 40;
pub const ASTAQUILA_DRINK_ID: i32 = 120;

/// User-approved pessimistic timing model for `Heaven or Hell` (`WB_CoinFlip`),
/// mapping effective ranks `0..3` (`RotateSpeedPercent` 100/50/25/10%) to desired-face hit probability.
pub const HEAVEN_OR_HELL_HIT_PROB: [f32; 4] = [0.50, 0.70, 1.00, 1.00];

#[derive(Debug, Clone)]
pub struct DrinkDef {
    pub id: i32,
    pub index: usize,
    pub name: String,
    pub alcohol: i32,
    pub tp: i32,
    pub is_special: bool,
    pub draw_only_by_transform: bool,
    pub ignore_per_glass_effects: bool,
    pub alcohol_follows_bartender: bool,
    pub is_enabled: bool,
    pub additional_skills: Vec<(usize, i32)>,
    pub additional_special_skill: Option<usize>,
}

impl DrinkDef {
    #[inline]
    pub fn is_strong(&self) -> bool {
        self.alcohol >= 4
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankReqMode {
    Fixed,
    OffsetFromAlcoholMax,
}

#[derive(Debug, Clone)]
pub struct TrickDef {
    pub id: i32,
    pub index: usize,
    pub name: String,
    pub is_enabled: bool,
    pub is_special: bool,
    pub requires_unopened_glass: bool,
    pub hand_count_draw_decay: f32,
    pub random_draw_rate: i32,
    pub rank_mode: RankReqMode,
    pub rank_required_alcohol: [i32; 4],
    pub force_move_to_select_glass: bool,
    /// Check extra reveal % per rank (0, 30, 60, 90) or Double-Fist halve % (0, 10, 25, 50)
    /// or Bell of Confusion success % (50, 70, 90, 100) or Breakthrough/ResettingShot Check %
    pub proc_percent: [i32; 4],
    /// Cool Off player alcohol delta per rank (-8, -8, -8, -10) or Demon's Blessing mult (2, 3, 4, 5)
    pub primary_value: [i32; 4],
    /// Cool Off max alcohol delta per rank (-3, -2, -1, -1) or Breakthrough/PukeyKiss check count (0..3)
    pub secondary_value: [i32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightScaling {
    None,
    FamAlcoholRatio,
    FamAlcoholHalfDouble,
}

#[derive(Debug, Clone)]
pub struct FamSkillDef {
    pub id: i32,
    pub name: String,
    pub is_enabled: bool,
    pub req_fam_alcohol_pct: i32,
    pub req_unlocked_special_count: i32,
    pub req_unlocked_drinks: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct FamTableEntry {
    pub skill_idx: usize,
    pub weight: f32,
    pub scaling: WeightScaling,
    pub change_cost: i32,
}

#[derive(Debug, Clone)]
pub struct FamComboEntry {
    pub skill_a: Option<usize>,
    pub skill_b: Option<usize>,
    pub random_pair: bool,
    pub weight: f32,
    pub scaling: WeightScaling,
    pub change_cost: i32,
}

#[derive(Debug, Clone)]
pub struct FamTableDef {
    pub level_index: i32,
    pub combo_base_chance: f32,
    pub random_pair_cost_pct: i32,
    pub skills: Vec<FamTableEntry>,
    pub combos: Vec<FamComboEntry>,
}

#[derive(Debug, Clone)]
pub struct ChallengeRoundDef {
    pub fam_alcohol_max: i32,
    pub fam_table_level: i32,
    pub internal_level: i32,
    pub reroll_cost_override: i32,
}

#[derive(Debug, Clone)]
pub struct ChallengeDef {
    pub rounds: Vec<ChallengeRoundDef>,
    pub reroll_cost_base: i32,
    pub soul_drop_count: usize,
    pub unique_soul_draw_rate: i32,
    pub victory_coin_multiplier: i32,
}

#[derive(Debug, Clone)]
pub struct DrinkDeckPattern {
    pub strong_count: usize,
    pub weak_count: usize,
    pub weight: i32,
}

#[derive(Debug, Clone)]
pub struct DrinkTransformRule {
    pub rate: i32,
    pub source_drink_idx: Option<usize>,
    pub target_drink_idx: usize,
    pub require_target_unlocked: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PlayerLevelDef {
    #[serde(rename = "Level")]
    pub level: i32,
    #[serde(rename = "AlcoholMax")]
    pub alcohol_max: i32,
    #[serde(rename = "HandLimit")]
    pub hand_limit: i32,
    #[serde(rename = "LP")]
    pub lp: i32,
    #[serde(rename = "SoulCapacity")]
    pub soul_capacity: i32,
    #[serde(rename = "SoulVariety")]
    pub soul_variety: i32,
    #[serde(rename = "TrickCount")]
    pub trick_count: i32,
    #[serde(rename = "XPToThisLevel")]
    pub xp_to_this_level: i32,
    #[serde(rename = "XPToThisLevelHard")]
    pub xp_to_this_level_hard: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoulCategory {
    Common,
    Unique,
    Special,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoulAppearOn {
    Win,
    Lose,
    Always,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoulTechTree {
    pub appear_on: SoulAppearOn,
    pub soul_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct SoulDef {
    pub index: usize,
    pub soul_id: String,
    pub name: String,
    pub category: SoulCategory,
    pub appear_on: SoulAppearOn,
    pub draw_series_id: Option<String>,
    pub draw_weight: i32,
    pub required_coin: i32,
    pub is_enabled: bool,
    pub has_grant_key_items: bool,
    pub required_souls: Vec<usize>,
    pub required_unlocked_special_count: i32,
    pub unlock_drinks: Vec<usize>,
    pub rank_up_skills: Vec<usize>,
    pub rank_up_to: u8,
    pub passive_alcohol_max_bonus: i32,
    pub passive_hand_limit_bonus: i32,
    pub passive_free_change_bonus: i32,
    pub next_draw_candidates: Vec<(usize, i32)>,
    pub next_draw_count: usize,
    pub next_req_alcohol_offset: i32,
    pub next_alcohol_max_bonus: i32,
    pub next_coin_multiplier: f32,
    pub next_free_change_bonus: i32,
    pub next_drink_boosts: Vec<(usize, f32)>,
}

#[derive(Debug, Clone)]
pub struct GameData {
    pub drinks: [DrinkDef; NUM_DRINKS],
    pub water_idx: usize,
    pub hellspirytus_idx: usize,
    pub astaquila_idx: usize,
    pub active_tricks: [TrickDef; NUM_ACTIVE_TRICKS],
    pub fam_skills: [FamSkillDef; NUM_FAM_SKILLS],
    pub fam_tables: [FamTableDef; 4],
    pub challenge: ChallengeDef,
    pub player_levels: Vec<PlayerLevelDef>,
    pub souls: Vec<SoulDef>,
    pub soul_tech_trees: Vec<SoulTechTree>,
    pub base_drink_min_rate: i32,
    pub challenge_initial_coins: i32,
    pub fam_rule_gauge_max: i32,
    pub hard_fam_alcohol_max_multiplier: f32,
    pub hand_discard_coin_per_card: i32,
    pub max_alcohol_max: i32,
    pub max_coins: i32,
    pub max_search_count: i32,
    pub overkill_alcohol_margin: i32,
    pub overkill_coin_per_alcohol: i32,
    pub search_count_denom: i32,
    pub self_destruct_trick_idx: usize,
    pub self_destruct_use_count: u8,
    pub strong_special_drink_weight: i32,
    pub weak_special_drink_weight: i32,
    pub special_drink_rate_per_kind: i32,
    pub initial_unlocked_drinks: Vec<usize>,
    pub deck_patterns: Vec<DrinkDeckPattern>,
    pub transform_rules: Vec<DrinkTransformRule>,
    pub special_drink_mask: u16,
    pub xp_bounds_by_level: Vec<(i32, i32)>,
    pub hoh_hit_prob: [f32; 4],
}

impl GameData {
    /// Effective Challenge Mode FamAlcoholMax, matching native 0x144df0ee0.
    #[inline]
    pub fn challenge_fam_alcohol_max(&self, round: usize) -> i32 {
        let idx = round
            .saturating_sub(1)
            .min(self.challenge.rounds.len().saturating_sub(1));
        let raw = self.challenge.rounds[idx].fam_alcohol_max;
        (raw as f64 * self.hard_fam_alcohol_max_multiplier as f64)
            .floor()
            .max(1.0) as i32
    }

    pub fn load_default() -> Result<Self> {
        let local = PathBuf::from("data");
        if local.join("main_game_rule.json").exists() {
            return Self::load(&local);
        }
        let manifest_data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        if manifest_data.join("main_game_rule.json").exists() {
            return Self::load(&manifest_data);
        }
        Self::load_embedded()
    }

    pub fn load_embedded() -> Result<Self> {
        Self::load_from_strs(
            include_str!("../../../data/main_game_rule.json"),
            include_str!("../../../data/drinks.json"),
            include_str!("../../../data/tricks.json"),
            include_str!("../../../data/fam_ai.json"),
            include_str!("../../../data/decks.json"),
            include_str!("../../../data/souls.json"),
        )
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let rule = fs::read_to_string(dir.join("main_game_rule.json"))?;
        let drinks = fs::read_to_string(dir.join("drinks.json"))?;
        let tricks = fs::read_to_string(dir.join("tricks.json"))?;
        let fam = fs::read_to_string(dir.join("fam_ai.json"))?;
        let decks = fs::read_to_string(dir.join("decks.json"))?;
        let souls = fs::read_to_string(dir.join("souls.json"))?;
        Self::load_from_strs(&rule, &drinks, &tricks, &fam, &decks, &souls)
    }

    fn load_from_strs(
        rule_str: &str,
        drinks_str: &str,
        tricks_str: &str,
        fam_str: &str,
        decks_str: &str,
        souls_str: &str,
    ) -> Result<Self> {
        let rule_raw: MainGameRuleFile = serde_json::from_str(rule_str)?;
        let drinks_raw: DrinksFile = serde_json::from_str(drinks_str)?;
        let tricks_raw: TricksFile = serde_json::from_str(tricks_str)?;
        let fam_raw: FamAiFile = serde_json::from_str(fam_str)?;
        let decks_raw: DecksFile = serde_json::from_str(decks_str)?;
        let souls_raw: SoulsFile = serde_json::from_str(souls_str)?;

        let mut drink_by_id = HashMap::new();
        let mut drinks_vec: Vec<DrinkDef> = Vec::with_capacity(NUM_DRINKS);
        let mut raw_drinks = drinks_raw.drinks;
        raw_drinks.sort_by_key(|d| d.drink_id);
        if raw_drinks.len() != NUM_DRINKS {
            bail!("Expected {NUM_DRINKS} drinks, got {}", raw_drinks.len());
        }
        for (idx, rd) in raw_drinks.into_iter().enumerate() {
            drink_by_id.insert(rd.drink_id, idx);
            let additional_skills = rd
                .additional_skills
                .into_iter()
                .map(|w| {
                    Ok((
                        resolve_skill_idx(w.skill_id, NUM_ACTIVE_TRICKS as i32, "drink skill")?,
                        w.weight,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let additional_special_skill = rd
                .additional_special_skill_id
                .map(|sid| resolve_skill_idx(sid, NUM_ACTIVE_TRICKS as i32, "special skill"))
                .transpose()?;
            drinks_vec.push(DrinkDef {
                id: rd.drink_id,
                index: idx,
                name: rd.name,
                alcohol: rd.alcohol,
                tp: rd.tp,
                is_special: rd.is_special,
                draw_only_by_transform: rd.draw_only_by_transform,
                ignore_per_glass_effects: rd.ignore_per_glass_effects,
                alcohol_follows_bartender: rd.alcohol_follows_bartender,
                is_enabled: rd.is_enabled,
                additional_skills,
                additional_special_skill,
            });
        }
        let drinks: [DrinkDef; NUM_DRINKS] = drinks_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("Failed to pack drinks array"))?;
        let water_idx = resolve_drink_id(&drink_by_id, WATER_DRINK_ID)?;
        let hellspirytus_idx = resolve_drink_id(&drink_by_id, HELLSPIRYTUS_DRINK_ID)?;
        let astaquila_idx = resolve_drink_id(&drink_by_id, ASTAQUILA_DRINK_ID)?;

        let mut raw_active_tricks: Vec<_> = tricks_raw
            .tricks
            .into_iter()
            .filter(|t| (1..=NUM_ACTIVE_TRICKS as i32).contains(&t.skill_item_id))
            .collect();
        raw_active_tricks.sort_by_key(|t| t.skill_item_id);
        if raw_active_tricks.len() != NUM_ACTIVE_TRICKS {
            bail!(
                "Expected {NUM_ACTIVE_TRICKS} active tricks, got {}",
                raw_active_tricks.len()
            );
        }
        let active_tricks_vec = raw_active_tricks
            .into_iter()
            .enumerate()
            .map(|(idx, rt)| {
                let rank_mode = match rt.rank_required_alcohol_mode.as_str() {
                    "Fixed" => RankReqMode::Fixed,
                    "OffsetFromAlcoholMax" => RankReqMode::OffsetFromAlcoholMax,
                    other => bail!("Unknown RankRequiredAlcoholMode: {other}"),
                };
                Ok(TrickDef {
                    id: rt.skill_item_id,
                    index: idx,
                    name: rt.name,
                    is_enabled: rt.is_enabled,
                    is_special: rt.is_special,
                    requires_unopened_glass: rt.requires_unopened_glass,
                    hand_count_draw_decay: rt.hand_count_draw_decay,
                    random_draw_rate: rt.random_draw_rate,
                    rank_mode,
                    rank_required_alcohol: rt.rank_required_alcohol,
                    force_move_to_select_glass: rt.force_move_to_select_glass,
                    proc_percent: rt.proc_percent,
                    primary_value: rt.primary_value,
                    secondary_value: rt.secondary_value,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let active_tricks: [TrickDef; NUM_ACTIVE_TRICKS] = active_tricks_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("Failed to pack active_tricks array"))?;

        let mut raw_fam = fam_raw.fam_skills;
        raw_fam.sort_by_key(|f| f.skill_item_id);
        if raw_fam.len() != NUM_FAM_SKILLS {
            bail!(
                "Expected {NUM_FAM_SKILLS} fam skills, got {}",
                raw_fam.len()
            );
        }
        let fam_skills_vec = raw_fam
            .into_iter()
            .map(|rf| {
                let req_drinks = rf
                    .required_unlocked_drink_ids
                    .into_iter()
                    .map(|id| resolve_drink_id(&drink_by_id, id))
                    .collect::<Result<Vec<_>>>()?;
                Ok(FamSkillDef {
                    id: rf.skill_item_id,
                    name: rf.name,
                    is_enabled: rf.is_enabled,
                    req_fam_alcohol_pct: rf.required_fam_alcohol_percent,
                    req_unlocked_special_count: rf.required_unlocked_special_drink_count,
                    req_unlocked_drinks: req_drinks,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let fam_skills: [FamSkillDef; NUM_FAM_SKILLS] = fam_skills_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("Failed to pack fam_skills array"))?;

        let mut fam_tables_vec: Vec<FamTableDef> = Vec::with_capacity(4);
        let mut challenge_opt: Option<ChallengeDef> = None;
        let mut game_levels = decks_raw.game_levels;
        game_levels.sort_by_key(|g| g.level_index);
        for gl in game_levels {
            if (1..=4).contains(&gl.level_index) {
                let skills = gl
                    .fam_skill_items
                    .into_iter()
                    .map(|e| {
                        Ok(FamTableEntry {
                            skill_idx: resolve_skill_idx(
                                e.skill_id,
                                NUM_FAM_SKILLS as i32,
                                "fam table skill",
                            )?,
                            weight: e.weight,
                            scaling: parse_scaling(&e.weight_scaling)?,
                            change_cost: e.change_cost,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let combos = gl
                    .fam_skill_combos
                    .into_iter()
                    .map(|c| {
                        let a = c
                            .skill_id
                            .map(|id| {
                                resolve_skill_idx(id, NUM_FAM_SKILLS as i32, "fam combo skill")
                            })
                            .transpose()?;
                        let b = c
                            .partner_skill_id
                            .map(|id| {
                                resolve_skill_idx(id, NUM_FAM_SKILLS as i32, "fam combo partner")
                            })
                            .transpose()?;
                        Ok(FamComboEntry {
                            skill_a: a,
                            skill_b: b,
                            random_pair: c.random_pair,
                            weight: c.weight,
                            scaling: parse_scaling(&c.weight_scaling)?,
                            change_cost: c.change_cost,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                fam_tables_vec.push(FamTableDef {
                    level_index: gl.level_index,
                    combo_base_chance: gl.fam_skill_combo_base_chance,
                    random_pair_cost_pct: gl.random_fam_skill_pair_cost_percent,
                    skills,
                    combos,
                });
            } else if gl.level_index == 5 {
                let rounds = gl
                    .rounds
                    .into_iter()
                    .map(|r| ChallengeRoundDef {
                        fam_alcohol_max: r.fam_alcohol_max,
                        fam_table_level: r.fam_table_level,
                        internal_level: r.internal_level,
                        reroll_cost_override: r.reroll_cost_base_override,
                    })
                    .collect();
                challenge_opt = Some(ChallengeDef {
                    rounds,
                    reroll_cost_base: gl.reroll_cost_base,
                    soul_drop_count: gl.soul_drop_count,
                    unique_soul_draw_rate: gl.unique_soul_draw_rate,
                    victory_coin_multiplier: gl.victory_coin_multiplier,
                });
            }
        }
        let fam_tables: [FamTableDef; 4] = fam_tables_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("Expected 4 Fam tables (LevelIndex 1..=4)"))?;
        let challenge = challenge_opt.context("Missing LevelIndex 5 (Challenge Mode)")?;

        let mut soul_idx_by_id = HashMap::new();
        for (idx, rs) in souls_raw.souls.iter().enumerate() {
            soul_idx_by_id.insert(rs.soul_id.clone(), idx);
        }
        let mut souls = Vec::with_capacity(souls_raw.souls.len());
        for (idx, rs) in souls_raw.souls.into_iter().enumerate() {
            let category = match rs.category.as_str() {
                "Common" => SoulCategory::Common,
                "Unique" => SoulCategory::Unique,
                "Special" => SoulCategory::Special,
                other => bail!("Unknown Soul category: {other}"),
            };
            let appear_on = match rs.appear_on.as_str() {
                "Win" => SoulAppearOn::Win,
                "Lose" => SoulAppearOn::Lose,
                "Always" => SoulAppearOn::Always,
                other => bail!("Unknown Soul appear_on: {other}"),
            };
            let required_souls = rs
                .required_soul_ids
                .into_iter()
                .map(|id| {
                    soul_idx_by_id
                        .get(&id)
                        .copied()
                        .with_context(|| format!("Unknown required soul ID {id}"))
                })
                .collect::<Result<Vec<_>>>()?;
            let unlock_drinks = rs
                .unlock_drink_ids
                .into_iter()
                .map(|id| resolve_drink_id(&drink_by_id, id))
                .collect::<Result<Vec<_>>>()?;
            let rank_up_skills = rs
                .rank_up_skill_ids
                .into_iter()
                .map(|id| resolve_skill_idx(id, NUM_ACTIVE_TRICKS as i32, "soul rank-up skill"))
                .collect::<Result<Vec<_>>>()?;
            let next_draw_candidates = rs
                .next_draw_candidates
                .into_iter()
                .map(|w| {
                    Ok((
                        resolve_skill_idx(w.skill_id, NUM_ACTIVE_TRICKS as i32, "soul draw skill")?,
                        w.weight,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let next_drink_boosts = rs
                .next_drink_boosts
                .into_iter()
                .map(|b| {
                    Ok((
                        resolve_drink_id(&drink_by_id, b.drink_id)?,
                        b.rate_multiplier,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;

            souls.push(SoulDef {
                index: idx,
                soul_id: rs.soul_id,
                name: rs.name,
                category,
                appear_on,
                draw_series_id: rs.draw_series_id,
                draw_weight: rs.draw_weight,
                required_coin: rs.required_coin,
                is_enabled: rs.is_enabled,
                has_grant_key_items: rs.has_grant_key_items,
                required_souls,
                required_unlocked_special_count: rs.required_unlocked_special_drink_count,
                unlock_drinks,
                rank_up_skills,
                rank_up_to: rs.rank_up_to.min(3),
                passive_alcohol_max_bonus: rs.passive_alcohol_max_bonus,
                passive_hand_limit_bonus: rs.passive_hand_limit_bonus,
                passive_free_change_bonus: rs.passive_free_change_count_bonus,
                next_draw_candidates,
                next_draw_count: rs.next_draw_count,
                next_req_alcohol_offset: rs.next_required_alcohol_offset,
                next_alcohol_max_bonus: rs.next_alcohol_max_bonus,
                next_coin_multiplier: rs.next_coin_multiplier,
                next_free_change_bonus: rs.next_free_change_count_bonus,
                next_drink_boosts,
            });
        }

        let mgr = rule_raw.main_game_rule;
        let initial_unlocked_drinks = mgr
            .initial_unlocked_drink_ids
            .into_iter()
            .map(|id| resolve_drink_id(&drink_by_id, id))
            .collect::<Result<Vec<_>>>()?;
        let deck_patterns = mgr
            .drink_deck_patterns
            .into_iter()
            .map(|p| DrinkDeckPattern {
                strong_count: p.strong_drink_count,
                weak_count: p.weak_drink_count,
                weight: p.weight,
            })
            .collect();
        let transform_rules = mgr
            .drink_transform_rules
            .into_iter()
            .map(|r| {
                let src = r
                    .source_drink_id
                    .map(|id| resolve_drink_id(&drink_by_id, id))
                    .transpose()?;
                let dst = resolve_drink_id(&drink_by_id, r.target_drink_id)?;
                Ok(DrinkTransformRule {
                    rate: r.rate,
                    source_drink_idx: src,
                    target_drink_idx: dst,
                    require_target_unlocked: r.require_target_unlocked,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let self_destruct_trick_idx = resolve_skill_idx(
            mgr.self_destruct_trick_id,
            NUM_ACTIVE_TRICKS as i32,
            "self-destruct trick",
        )?;
        let mut player_levels = rule_raw.player_level_status;
        player_levels.sort_by_key(|p| p.level);

        let mut special_drink_mask = 0u16;
        for (idx, d) in drinks.iter().enumerate() {
            if d.is_special && !d.draw_only_by_transform {
                special_drink_mask |= 1u16 << idx;
            }
        }

        let mut cum_by_lv = Vec::with_capacity(player_levels.len());
        let mut cum_xp = 0i32;
        for row in &player_levels {
            cum_xp = cum_xp.saturating_add(challenge_row_xp(row));
            cum_by_lv.push(cum_xp);
        }
        let max_lv = cum_by_lv.len();
        let xp_bounds_by_level: Vec<(i32, i32)> = (0..max_lv)
            .map(|idx| {
                let at_lv = cum_by_lv[idx];
                let next_lv = if idx + 1 >= max_lv {
                    at_lv
                } else {
                    cum_by_lv[idx + 1]
                };
                (at_lv, next_lv)
            })
            .collect();

        Ok(Self {
            drinks,
            water_idx,
            hellspirytus_idx,
            astaquila_idx,
            active_tricks,
            fam_skills,
            fam_tables,
            challenge,
            player_levels,
            soul_tech_trees: derive_soul_tech_trees(&souls),
            souls,
            base_drink_min_rate: mgr.base_drink_min_rate,
            challenge_initial_coins: mgr.challenge_initial_coins,
            fam_rule_gauge_max: mgr.fam_rule_gauge_max,
            hard_fam_alcohol_max_multiplier: mgr.hard_fam_alcohol_max_multiplier,
            hand_discard_coin_per_card: mgr.hand_discard_coin_per_card,
            max_alcohol_max: mgr.max_alcohol_max,
            max_coins: mgr.max_coins,
            max_search_count: mgr.max_search_available_count,
            overkill_alcohol_margin: mgr.overkill_alcohol_margin,
            overkill_coin_per_alcohol: mgr.overkill_coin_per_alcohol,
            search_count_denom: mgr.search_available_count_denominator,
            self_destruct_trick_idx,
            self_destruct_use_count: mgr.self_destruct_use_count as u8,
            strong_special_drink_weight: mgr.strong_special_drink_weight,
            weak_special_drink_weight: mgr.weak_special_drink_weight,
            special_drink_rate_per_kind: mgr.special_drink_rate_per_kind,
            initial_unlocked_drinks,
            deck_patterns,
            transform_rules,
            special_drink_mask,
            xp_bounds_by_level,
            hoh_hit_prob: HEAVEN_OR_HELL_HIT_PROB,
        })
    }

    #[inline]
    pub fn drink(&self, idx: usize) -> &DrinkDef {
        &self.drinks[idx]
    }

    #[inline]
    pub fn find_drink_index_by_id(&self, drink_id: i32) -> Option<usize> {
        self.drinks.iter().position(|d| d.id == drink_id)
    }

    #[inline]
    pub fn find_soul_index_by_id(&self, soul_id: &str) -> Option<usize> {
        self.souls.iter().position(|s| s.soul_id == soul_id)
    }

    pub fn player_level(&self, level: usize) -> &PlayerLevelDef {
        let clamped = level.clamp(1, self.player_levels.len());
        &self.player_levels[clamped - 1]
    }

    /// Computes player level (`1..=20`) from cumulative `TotalBattleXP` using the
    /// Challenge Mode (`UseHardXPTable = true`) `XPToThisLevelHard` schedule.
    pub fn level_for_challenge_xp(&self, total_xp: i32) -> usize {
        let xp = total_xp.max(0);
        let mut cum = 0i32;
        let mut lvl = 1usize;
        for row in &self.player_levels {
            cum = cum.saturating_add(challenge_row_xp(row));
            if cum <= xp {
                lvl = row.level as usize;
            } else {
                break;
            }
        }
        lvl.clamp(1, self.player_levels.len())
    }

    /// Returns `(cum_xp_at_level, cum_xp_at_next_level)` for `level` under the Challenge Mode
    /// `XPToThisLevelHard` schedule (at max level returns `(cum_max, cum_max)`).
    #[inline]
    pub fn challenge_xp_bounds(&self, level: usize) -> (i32, i32) {
        let clamped = level.clamp(1, self.xp_bounds_by_level.len());
        self.xp_bounds_by_level[clamped - 1]
    }
}

fn derive_soul_tech_trees(souls: &[SoulDef]) -> Vec<SoulTechTree> {
    fn dfs(
        node: usize,
        souls: &[SoulDef],
        children: &[Vec<usize>],
        path: &mut Vec<usize>,
        on_path: &mut [bool],
        trees: &mut Vec<SoulTechTree>,
    ) {
        on_path[node] = true;
        path.push(node);

        let mut extended = false;
        for &child in &children[node] {
            if !on_path[child] {
                extended = true;
                dfs(child, souls, children, path, on_path, trees);
            }
        }
        if !extended && path.len() >= 2 {
            trees.push(SoulTechTree {
                appear_on: souls[path[0]].appear_on,
                soul_indices: path.clone(),
            });
        }

        path.pop();
        on_path[node] = false;
    }

    let n = souls.len();
    let is_upgradable: Vec<bool> = souls
        .iter()
        .map(|s| s.is_enabled && !s.has_grant_key_items && s.category == SoulCategory::Unique)
        .collect();
    let mut children = vec![Vec::<usize>::new(); n];
    let mut has_parent = vec![false; n];
    for (child_idx, soul) in souls.iter().enumerate() {
        if !is_upgradable[child_idx] {
            continue;
        }
        for &req in &soul.required_souls {
            if req < n && is_upgradable[req] {
                children[req].push(child_idx);
                has_parent[child_idx] = true;
            }
        }
    }
    for adj in &mut children {
        adj.sort_unstable();
        adj.dedup();
    }

    let mut trees = Vec::new();
    let mut path = Vec::new();
    let mut on_path = vec![false; n];
    for root in 0..n {
        if is_upgradable[root] && !has_parent[root] {
            dfs(root, souls, &children, &mut path, &mut on_path, &mut trees);
        }
    }
    trees
}

#[inline]
fn challenge_row_xp(row: &PlayerLevelDef) -> i32 {
    let req = if row.xp_to_this_level_hard >= 0 {
        row.xp_to_this_level_hard
    } else {
        row.xp_to_this_level
    };
    req.max(0)
}

fn resolve_drink_id(map: &HashMap<i32, usize>, id: i32) -> Result<usize> {
    map.get(&id)
        .copied()
        .with_context(|| format!("Unknown drink ID {id}"))
}

fn resolve_skill_idx(id: i32, max_id: i32, kind: &str) -> Result<usize> {
    if !(1..=max_id).contains(&id) {
        bail!("Unexpected {kind} ID {id} (expected 1..={max_id})");
    }
    Ok((id - 1) as usize)
}

fn parse_scaling(raw: &str) -> Result<WeightScaling> {
    match raw {
        "None" => Ok(WeightScaling::None),
        "FamAlcoholRatio" => Ok(WeightScaling::FamAlcoholRatio),
        "FamAlcoholHalfDouble" => Ok(WeightScaling::FamAlcoholHalfDouble),
        other => bail!("Unknown WeightScaling: {other}"),
    }
}

#[derive(Deserialize)]
struct MainGameRuleFile {
    main_game_rule: CleanMainGameRule,
    player_level_status: Vec<PlayerLevelDef>,
}

#[derive(Deserialize)]
struct CleanMainGameRule {
    #[serde(rename = "HardFamAlcoholMaxMultiplier")]
    hard_fam_alcohol_max_multiplier: f32,
    #[serde(rename = "BaseDrinkMinRate")]
    base_drink_min_rate: i32,
    #[serde(rename = "ChallengeInitialCoins")]
    challenge_initial_coins: i32,
    #[serde(rename = "DrinkDeckPatterns")]
    drink_deck_patterns: Vec<CleanDrinkDeckPattern>,
    #[serde(rename = "DrinkTransformRules")]
    drink_transform_rules: Vec<CleanDrinkTransformRule>,
    #[serde(rename = "FamRuleGaugeMax")]
    fam_rule_gauge_max: i32,
    #[serde(rename = "HandDiscardCoinPerCard")]
    hand_discard_coin_per_card: i32,
    #[serde(rename = "InitialUnlockedDrinkIDs")]
    initial_unlocked_drink_ids: Vec<i32>,
    #[serde(rename = "MaxAlcoholMax")]
    max_alcohol_max: i32,
    #[serde(rename = "MaxCoins")]
    max_coins: i32,
    #[serde(rename = "MaxSearchAvailableCount")]
    max_search_available_count: i32,
    #[serde(rename = "OverkillAlcoholMargin")]
    overkill_alcohol_margin: i32,
    #[serde(rename = "OverkillCoinPerAlcohol")]
    overkill_coin_per_alcohol: i32,
    #[serde(rename = "SearchAvailableCountDenominator")]
    search_available_count_denominator: i32,
    #[serde(rename = "SelfDestructTrickID")]
    self_destruct_trick_id: i32,
    #[serde(rename = "SelfDestructUseCount")]
    self_destruct_use_count: i32,
    #[serde(rename = "SpecialDrinkRatePerKind")]
    special_drink_rate_per_kind: i32,
    #[serde(rename = "StrongSpecialDrinkWeight")]
    strong_special_drink_weight: i32,
    #[serde(rename = "WeakSpecialDrinkWeight")]
    weak_special_drink_weight: i32,
}

#[derive(Deserialize)]
struct CleanDrinkDeckPattern {
    #[serde(rename = "StrongDrinkCount")]
    strong_drink_count: usize,
    #[serde(rename = "WeakDrinkCount")]
    weak_drink_count: usize,
    #[serde(rename = "Weight")]
    weight: i32,
}

#[derive(Deserialize)]
struct CleanDrinkTransformRule {
    #[serde(rename = "Rate")]
    rate: i32,
    #[serde(rename = "SourceDrinkID")]
    source_drink_id: Option<i32>,
    #[serde(rename = "TargetDrinkID")]
    target_drink_id: i32,
    #[serde(rename = "bRequireTargetUnlocked")]
    require_target_unlocked: bool,
}

#[derive(Deserialize)]
struct DrinksFile {
    drinks: Vec<CleanDrink>,
}

#[derive(Deserialize)]
struct CleanDrink {
    #[serde(rename = "DrinkID")]
    drink_id: i32,
    #[serde(rename = "Name")]
    name: String,
    #[serde(rename = "Alcohol")]
    alcohol: i32,
    #[serde(rename = "TP")]
    tp: i32,
    #[serde(rename = "bIsSpecial")]
    is_special: bool,
    #[serde(rename = "bDrawOnlyByTransform")]
    draw_only_by_transform: bool,
    #[serde(rename = "bIgnorePerGlassAlcoholEffects")]
    ignore_per_glass_effects: bool,
    #[serde(rename = "bAlcoholFollowsBartender")]
    alcohol_follows_bartender: bool,
    #[serde(rename = "bIsEnabled")]
    is_enabled: bool,
    #[serde(rename = "AdditionalSkills")]
    additional_skills: Vec<CleanSkillWeight>,
    #[serde(rename = "AdditionalSpecialSkillID")]
    additional_special_skill_id: Option<i32>,
}

#[derive(Deserialize)]
struct CleanSkillWeight {
    #[serde(rename = "SkillID")]
    skill_id: i32,
    #[serde(rename = "Weight")]
    weight: i32,
}

#[derive(Deserialize)]
struct TricksFile {
    tricks: Vec<CleanTrick>,
}

#[derive(Deserialize)]
struct CleanTrick {
    #[serde(rename = "SkillItemID")]
    skill_item_id: i32,
    #[serde(rename = "Name")]
    name: String,
    #[serde(rename = "bIsEnabled")]
    is_enabled: bool,
    #[serde(rename = "bIsSpecial")]
    is_special: bool,
    #[serde(rename = "bRequiresUnopenedGlass")]
    requires_unopened_glass: bool,
    #[serde(rename = "HandCountDrawDecay")]
    hand_count_draw_decay: f32,
    #[serde(rename = "RandomDrawRate")]
    random_draw_rate: i32,
    #[serde(rename = "RankRequiredAlcoholMode")]
    rank_required_alcohol_mode: String,
    #[serde(rename = "RankRequiredAlcohol")]
    rank_required_alcohol: [i32; 4],
    #[serde(rename = "ForceMoveToSelectGlass")]
    force_move_to_select_glass: bool,
    #[serde(rename = "ProcPercent")]
    proc_percent: [i32; 4],
    #[serde(rename = "PrimaryValue")]
    primary_value: [i32; 4],
    #[serde(rename = "SecondaryValue")]
    secondary_value: [i32; 4],
}

#[derive(Deserialize)]
struct FamAiFile {
    fam_skills: Vec<CleanFamSkill>,
}

#[derive(Deserialize)]
struct CleanFamSkill {
    #[serde(rename = "SkillItemID")]
    skill_item_id: i32,
    #[serde(rename = "Name")]
    name: String,
    #[serde(rename = "bIsEnabled")]
    is_enabled: bool,
    #[serde(rename = "RequiredFamAlcoholPercent")]
    required_fam_alcohol_percent: i32,
    #[serde(rename = "RequiredUnlockedSpecialDrinkCount")]
    required_unlocked_special_drink_count: i32,
    #[serde(rename = "RequiredUnlockedDrinkIDs")]
    required_unlocked_drink_ids: Vec<i32>,
}

#[derive(Deserialize)]
struct DecksFile {
    game_levels: Vec<CleanGameLevel>,
}

#[derive(Deserialize)]
struct CleanGameLevel {
    #[serde(rename = "LevelIndex")]
    level_index: i32,
    #[serde(rename = "FamSkillComboBaseChance")]
    fam_skill_combo_base_chance: f32,
    #[serde(rename = "RandomFamSkillPairCostPercent")]
    random_fam_skill_pair_cost_percent: i32,
    #[serde(rename = "FamSkillItems")]
    fam_skill_items: Vec<CleanFamTableEntry>,
    #[serde(rename = "FamSkillCombos")]
    fam_skill_combos: Vec<CleanFamComboEntry>,
    #[serde(rename = "RerollCostBase")]
    reroll_cost_base: i32,
    #[serde(rename = "SoulDropCount")]
    soul_drop_count: usize,
    #[serde(rename = "UniqueSoulDrawRate")]
    unique_soul_draw_rate: i32,
    #[serde(rename = "VictoryCoinMultiplier")]
    victory_coin_multiplier: i32,
    #[serde(rename = "Rounds")]
    rounds: Vec<CleanChallengeRound>,
}

#[derive(Deserialize)]
struct CleanFamTableEntry {
    #[serde(rename = "SkillID")]
    skill_id: i32,
    #[serde(rename = "Weight")]
    weight: f32,
    #[serde(rename = "WeightScaling")]
    weight_scaling: String,
    #[serde(rename = "ChangeCost")]
    change_cost: i32,
}

#[derive(Deserialize)]
struct CleanFamComboEntry {
    #[serde(rename = "SkillID")]
    skill_id: Option<i32>,
    #[serde(rename = "PartnerSkillID")]
    partner_skill_id: Option<i32>,
    #[serde(rename = "bRandomPair")]
    random_pair: bool,
    #[serde(rename = "Weight")]
    weight: f32,
    #[serde(rename = "WeightScaling")]
    weight_scaling: String,
    #[serde(rename = "ChangeCost")]
    change_cost: i32,
}

#[derive(Deserialize)]
struct CleanChallengeRound {
    #[serde(rename = "FamAlcoholMax")]
    fam_alcohol_max: i32,
    #[serde(rename = "FamTableLevel")]
    fam_table_level: i32,
    #[serde(rename = "InternalLevel")]
    internal_level: i32,
    #[serde(rename = "RerollCostBaseOverride")]
    reroll_cost_base_override: i32,
}

#[derive(Deserialize)]
struct SoulsFile {
    souls: Vec<CleanSoul>,
}

#[derive(Deserialize)]
struct CleanSoul {
    #[serde(rename = "SoulID")]
    soul_id: String,
    #[serde(rename = "Name")]
    name: String,
    #[serde(rename = "Category")]
    category: String,
    #[serde(rename = "AppearOn")]
    appear_on: String,
    #[serde(rename = "DrawSeriesID")]
    draw_series_id: Option<String>,
    #[serde(rename = "DrawWeight")]
    draw_weight: i32,
    #[serde(rename = "RequiredCoin")]
    required_coin: i32,
    #[serde(rename = "bIsEnabled")]
    is_enabled: bool,
    #[serde(rename = "HasGrantKeyItems")]
    has_grant_key_items: bool,
    #[serde(rename = "RequiredSoulIDs")]
    required_soul_ids: Vec<String>,
    #[serde(rename = "RequiredUnlockedSpecialDrinkCount")]
    required_unlocked_special_drink_count: i32,
    #[serde(rename = "UnlockDrinkIDs")]
    unlock_drink_ids: Vec<i32>,
    #[serde(rename = "RankUpSkillIDs")]
    rank_up_skill_ids: Vec<i32>,
    #[serde(rename = "RankUpTo")]
    rank_up_to: u8,
    #[serde(rename = "PassiveAlcoholMaxBonus")]
    passive_alcohol_max_bonus: i32,
    #[serde(rename = "PassiveHandLimitBonus")]
    passive_hand_limit_bonus: i32,
    #[serde(rename = "PassiveFreeChangeCountBonus")]
    passive_free_change_count_bonus: i32,
    #[serde(rename = "NextDrawCandidates")]
    next_draw_candidates: Vec<CleanSkillWeight>,
    #[serde(rename = "NextDrawCount")]
    next_draw_count: usize,
    #[serde(rename = "NextRequiredAlcoholOffset")]
    next_required_alcohol_offset: i32,
    #[serde(rename = "NextAlcoholMaxBonus")]
    next_alcohol_max_bonus: i32,
    #[serde(rename = "NextCoinMultiplier")]
    next_coin_multiplier: f32,
    #[serde(rename = "NextFreeChangeCountBonus")]
    next_free_change_count_bonus: i32,
    #[serde(rename = "NextDrinkBoosts")]
    next_drink_boosts: Vec<CleanDrinkBoost>,
}

#[derive(Deserialize)]
struct CleanDrinkBoost {
    #[serde(rename = "DrinkID")]
    drink_id: i32,
    #[serde(rename = "RateMultiplier")]
    rate_multiplier: f32,
}
