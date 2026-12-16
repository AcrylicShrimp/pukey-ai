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
        self.alcohol >= 5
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
    pub base_drink_min_rate: i32,
    pub challenge_initial_coins: i32,
    pub fam_rule_gauge_max: i32,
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
        let rule_raw = fs::read_to_string(dir.join("main_game_rule.json"))?;
        let drinks_raw = fs::read_to_string(dir.join("drinks.json"))?;
        let tricks_raw = fs::read_to_string(dir.join("tricks.json"))?;
        let fam_raw = fs::read_to_string(dir.join("fam_ai.json"))?;
        let decks_raw = fs::read_to_string(dir.join("decks.json"))?;
        let souls_raw = fs::read_to_string(dir.join("souls.json"))?;
        Self::load_from_strs(
            &rule_raw,
            &drinks_raw,
            &tricks_raw,
            &fam_raw,
            &decks_raw,
            &souls_raw,
        )
    }

    pub fn load_from_strs(
        main_game_rule_json: &str,
        drinks_json: &str,
        tricks_json: &str,
        fam_ai_json: &str,
        decks_json: &str,
        souls_json: &str,
    ) -> Result<Self> {
        let rule_raw: RawMainGameRuleFile = serde_json::from_str(main_game_rule_json)?;
        let drinks_raw: RawDrinksFile = serde_json::from_str(drinks_json)?;
        let tricks_raw: RawTricksFile = serde_json::from_str(tricks_json)?;
        let fam_raw: RawFamAiFile = serde_json::from_str(fam_ai_json)?;
        let decks_raw: RawDecksFile = serde_json::from_str(decks_json)?;
        let souls_raw: RawSoulsFile = serde_json::from_str(souls_json)?;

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
                    let sid = parse_trailing_int(&w.skill)?;
                    if !(1..=10).contains(&sid) {
                        bail!("Unexpected additional skill ID {sid}");
                    }
                    Ok(((sid - 1) as usize, w.weight))
                })
                .collect::<Result<Vec<_>>>()?;
            let additional_special_skill = match rd.additional_special_skill {
                Some(p) => {
                    let sid = parse_trailing_int(&p)?;
                    if !(1..=10).contains(&sid) {
                        bail!("Unexpected special skill ID {sid}");
                    }
                    Some((sid - 1) as usize)
                }
                None => None,
            };
            drinks_vec.push(DrinkDef {
                id: rd.drink_id,
                index: idx,
                name: rd.drink_name.en,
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
        let water_idx = *drink_by_id.get(&WATER_DRINK_ID).context("Missing Water")?;
        let hellspirytus_idx = *drink_by_id
            .get(&HELLSPIRYTUS_DRINK_ID)
            .context("Missing Hellspirytus")?;
        let astaquila_idx = *drink_by_id
            .get(&ASTAQUILA_DRINK_ID)
            .context("Missing Astaquila")?;

        let mut active_tricks_vec: Vec<TrickDef> = Vec::with_capacity(NUM_ACTIVE_TRICKS);
        let mut raw_active_tricks: Vec<_> = tricks_raw
            .tricks
            .into_iter()
            .filter(|t| (1..=10).contains(&t.skill_item_id))
            .collect();
        raw_active_tricks.sort_by_key(|t| t.skill_item_id);
        if raw_active_tricks.len() != NUM_ACTIVE_TRICKS {
            bail!(
                "Expected {NUM_ACTIVE_TRICKS} active tricks, got {}",
                raw_active_tricks.len()
            );
        }
        for (idx, rt) in raw_active_tricks.into_iter().enumerate() {
            active_tricks_vec.push(parse_trick_def(idx, rt)?);
        }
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
        let mut fam_skills_vec = Vec::with_capacity(NUM_FAM_SKILLS);
        for rf in raw_fam {
            let req_drinks = rf
                .required_unlocked_drinks
                .into_iter()
                .map(|p| resolve_drink_path(&drink_by_id, &p))
                .collect::<Result<Vec<_>>>()?;
            fam_skills_vec.push(FamSkillDef {
                id: rf.skill_item_id,
                name: rf.item_name.en,
                is_enabled: rf.is_enabled,
                req_fam_alcohol_pct: rf.required_fam_alcohol_percent,
                req_unlocked_special_count: rf.required_unlocked_special_drink_count,
                req_unlocked_drinks: req_drinks,
            });
        }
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
                        let sid = parse_trailing_int(&e.skill_item)?;
                        Ok(FamTableEntry {
                            skill_idx: (sid - 1) as usize,
                            weight: e.weight,
                            scaling: parse_scaling(&e.weight_scaling),
                            change_cost: e.change_cost,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let combos = gl
                    .fam_skill_combos
                    .into_iter()
                    .map(|c| {
                        let a = c
                            .skill_item
                            .as_deref()
                            .map(parse_trailing_int)
                            .transpose()?
                            .map(|id| (id - 1) as usize);
                        let b = c
                            .partner_skill_item
                            .as_deref()
                            .map(parse_trailing_int)
                            .transpose()?
                            .map(|id| (id - 1) as usize);
                        Ok(FamComboEntry {
                            skill_a: a,
                            skill_b: b,
                            random_pair: c.random_pair,
                            weight: c.weight,
                            scaling: parse_scaling(&c.weight_scaling),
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
                "EBCS_SoulCategory::Common" => SoulCategory::Common,
                "EBCS_SoulCategory::Unique" => SoulCategory::Unique,
                "EBCS_SoulCategory::Special" => SoulCategory::Special,
                other => bail!("Unknown Soul category: {other}"),
            };
            let appear_on = match rs.appear_on.as_str() {
                "EBCS_SoulSearchResult::Win" => SoulAppearOn::Win,
                "EBCS_SoulSearchResult::Lose" => SoulAppearOn::Lose,
                "EBCS_SoulSearchResult::Always" => SoulAppearOn::Always,
                other => bail!("Unknown Soul appear_on: {other}"),
            };
            let cond = rs.appear_condition.unwrap_or_default();
            let required_souls = cond
                .required_soul_ids
                .into_iter()
                .map(|id| {
                    soul_idx_by_id
                        .get(&id)
                        .copied()
                        .with_context(|| format!("Unknown required soul ID {id}"))
                })
                .collect::<Result<Vec<_>>>()?;

            let acq = rs.acquire_effect.unwrap_or_default();
            let has_grant_key_items = !acq.grant_key_items.is_empty();
            let unlock_drinks = acq
                .unlock_drinks
                .into_iter()
                .map(|p| resolve_drink_path(&drink_by_id, &p))
                .collect::<Result<Vec<_>>>()?;
            let rank_up_skills = acq
                .rank_up_skill_items
                .into_iter()
                .map(|p| {
                    let id = parse_trailing_int(&p)?;
                    Ok((id - 1) as usize)
                })
                .collect::<Result<Vec<_>>>()?;

            let pas = rs.passive_effect.unwrap_or_default();
            let nxt = rs.next_round_effect.unwrap_or_default();
            let next_draw_candidates = nxt
                .draw_skill_item_candidates
                .into_iter()
                .map(|w| {
                    let id = parse_trailing_int(&w.skill_item)?;
                    Ok(((id - 1) as usize, w.weight))
                })
                .collect::<Result<Vec<_>>>()?;
            let next_drink_boosts = nxt
                .special_drink_rate_boosts
                .into_iter()
                .map(|b| {
                    let d = resolve_drink_path(&drink_by_id, &b.drink)?;
                    Ok((d, b.rate_multiplier))
                })
                .collect::<Result<Vec<_>>>()?;

            let name = if rs.soul_name.en.is_empty() {
                rs.soul_id.clone()
            } else {
                rs.soul_name.en
            };
            souls.push(SoulDef {
                index: idx,
                soul_id: rs.soul_id,
                name,
                category,
                appear_on,
                draw_series_id: rs.draw_series_id,
                draw_weight: rs.draw_weight,
                required_coin: rs.required_coin,
                is_enabled: rs.is_enabled,
                has_grant_key_items,
                required_souls,
                required_unlocked_special_count: cond.required_unlocked_special_drink_count,
                unlock_drinks,
                rank_up_skills,
                rank_up_to: acq.rank_up_to.clamp(0, 3) as u8,
                passive_alcohol_max_bonus: pas.alcohol_max_bonus,
                passive_hand_limit_bonus: pas.hand_limit_bonus,
                passive_free_change_bonus: pas.free_change_count_bonus,
                next_draw_candidates,
                next_draw_count: nxt.draw_skill_item_count,
                next_req_alcohol_offset: nxt.required_alcohol_offset,
                next_alcohol_max_bonus: nxt.alcohol_max_bonus,
                next_coin_multiplier: nxt.coin_gained_multiplier.unwrap_or(1.0),
                next_free_change_bonus: nxt.free_change_count_bonus,
                next_drink_boosts,
            });
        }

        let mgr = rule_raw.main_game_rule;
        let initial_unlocked_drinks = mgr
            .initial_unlocked_drinks
            .into_iter()
            .map(|p| resolve_drink_path(&drink_by_id, &p))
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
                let src = match r.source_drink {
                    Some(p) => Some(resolve_drink_path(&drink_by_id, &p)?),
                    None => None,
                };
                let dst = resolve_drink_path(&drink_by_id, &r.target_drink)?;
                Ok(DrinkTransformRule {
                    rate: r.rate,
                    source_drink_idx: src,
                    target_drink_idx: dst,
                    require_target_unlocked: r.require_target_unlocked,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let self_destruct_id = parse_trailing_int(&mgr.self_destruct_trick)?;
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
            souls,
            base_drink_min_rate: mgr.base_drink_min_rate,
            challenge_initial_coins: mgr.challenge_initial_coins,
            fam_rule_gauge_max: mgr.fam_rule_gauge_max,
            hand_discard_coin_per_card: mgr.hand_discard_coin_per_card,
            max_alcohol_max: mgr.max_alcohol_max,
            max_coins: mgr.max_coins,
            max_search_count: mgr.max_search_available_count,
            overkill_alcohol_margin: mgr.overkill_alcohol_margin,
            overkill_coin_per_alcohol: mgr.overkill_coin_per_alcohol,
            search_count_denom: mgr.search_available_count_denominator,
            self_destruct_trick_idx: (self_destruct_id - 1) as usize,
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

#[inline]
fn challenge_row_xp(row: &PlayerLevelDef) -> i32 {
    let req = if row.xp_to_this_level_hard >= 0 {
        row.xp_to_this_level_hard
    } else {
        row.xp_to_this_level
    };
    req.max(0)
}

fn parse_trailing_int(path: &str) -> Result<i32> {
    let base = path.rsplit('/').next().unwrap_or(path);
    let digits = base.rsplit('_').next().unwrap_or(base);
    digits
        .parse::<i32>()
        .with_context(|| format!("Cannot parse trailing ID from '{path}'"))
}

fn resolve_drink_path(map: &HashMap<i32, usize>, path: &str) -> Result<usize> {
    let id = parse_trailing_int(path)?;
    map.get(&id)
        .copied()
        .with_context(|| format!("Unknown drink ID {id} from '{path}'"))
}

fn parse_scaling(raw: &str) -> WeightScaling {
    match raw {
        "EBCS_FamSkillWeightScaling::FamAlcoholRatio" => WeightScaling::FamAlcoholRatio,
        "EBCS_FamSkillWeightScaling::FamAlcoholHalfDouble" => WeightScaling::FamAlcoholHalfDouble,
        _ => WeightScaling::None,
    }
}

fn parse_trick_def(index: usize, rt: RawTrick) -> Result<TrickDef> {
    let rank_mode = match rt.rank_required_alcohol_mode.as_str() {
        "EBCS_RankRequiredAlcoholMode::OffsetFromAlcoholMax" => RankReqMode::OffsetFromAlcoholMax,
        _ => RankReqMode::Fixed,
    };
    let mut rank_req = [rt.required_alcohol; 4];
    for (i, v) in rt.rank_required_alcohol.into_iter().take(4).enumerate() {
        rank_req[i] = v;
    }
    let active_data = &rt
        .skill_data_map
        .first()
        .context("Missing SkillDataMap entry")?
        .value;

    let mut proc_percent = [0i32; 4];
    let mut primary_value = [0i32; 4];
    let mut secondary_value = [0i32; 4];

    for rank_entry in &active_data.rank_data_map {
        let r = rank_entry.key as usize;
        if r >= 4 {
            continue;
        }
        for eff in &rank_entry.value.skill_effects {
            let cls = eff.class.rsplit('/').next().unwrap_or(&eff.class);
            let props = &eff.properties;
            match (rt.skill_item_id, cls) {
                (1, "BP_SkillEffect_SelectGlass_CheckGlassAlcohol") => {
                    proc_percent[r] = props
                        .get("RandomAdditionlalChance")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0) as i32;
                }
                (2, "BP_SkillEffect_ReduceAlcoholResultRandom") => {
                    proc_percent[r] = props
                        .get("RandomPercent")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0) as i32;
                }
                (3, "BP_SkillEffect_AddAlcoholToPlayer") => {
                    primary_value[r] =
                        props.get("Value").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                }
                (3, "BP_SkillEffect_AddAlcoholMax") => {
                    secondary_value[r] =
                        props.get("Value").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                }
                (4, "BP_SkillEffect_SelectGlass_MultiplyAlcohol") => {
                    primary_value[r] =
                        props.get("Multiply").and_then(|v| v.as_i64()).unwrap_or(2) as i32;
                }
                (5, "BP_SkillEffect_SelectGlassTwice_Fam") => {
                    proc_percent[r] = props
                        .get("RandomPercent")
                        .and_then(|v| v.as_i64())
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "Missing RandomPercent for Bell of Confusion rank {r} in tricks.json"
                            )
                        })? as i32;
                }
                (6, "BP_SkillEffect_AddDrawCard") => {
                    proc_percent[r] = props
                        .get("RandomPercent")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0) as i32;
                    secondary_value[r] = props
                        .get("Additional Skill Item Data Assets")
                        .and_then(|v| v.as_array())
                        .map(|a| a.len() as i32)
                        .unwrap_or(0);
                }
                (9, "BP_SkillEffect_ClearCards") => {
                    secondary_value[r] = props
                        .get("ReplacementSkillItems")
                        .and_then(|v| v.as_array())
                        .map(|a| a.len() as i32)
                        .unwrap_or(0);
                }
                (10, "BP_SkillEffect_AddDrawCard") => {
                    proc_percent[r] = props
                        .get("RandomPercent")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0) as i32;
                    secondary_value[r] = props
                        .get("Additional Skill Item Data Assets")
                        .and_then(|v| v.as_array())
                        .map(|a| a.len() as i32)
                        .unwrap_or(0);
                }
                _ => {}
            }
        }
    }

    Ok(TrickDef {
        id: rt.skill_item_id,
        index,
        name: rt.item_name.en,
        is_enabled: rt.is_enabled,
        is_special: rt.is_special,
        requires_unopened_glass: rt.requires_unopened_glass,
        hand_count_draw_decay: rt.hand_count_draw_decay,
        random_draw_rate: rt.random_draw_rate,
        rank_mode,
        rank_required_alcohol: rank_req,
        force_move_to_select_glass: active_data.force_move_to_select_glass,
        proc_percent,
        primary_value,
        secondary_value,
    })
}

fn default_true() -> bool {
    true
}
fn default_one_i32() -> i32 {
    1
}
fn default_one_f32() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct RawMainGameRuleFile {
    main_game_rule: RawMainGameRule,
    player_level_status: Vec<PlayerLevelDef>,
}

#[derive(Deserialize)]
struct RawMainGameRule {
    #[serde(rename = "BaseDrinkMinRate")]
    base_drink_min_rate: i32,
    #[serde(rename = "ChallengeInitialCoins")]
    challenge_initial_coins: i32,
    #[serde(rename = "DrinkDeckPatterns")]
    drink_deck_patterns: Vec<RawDrinkDeckPattern>,
    #[serde(rename = "DrinkTransformRules")]
    drink_transform_rules: Vec<RawDrinkTransformRule>,
    #[serde(rename = "FamRuleGaugeMax")]
    fam_rule_gauge_max: i32,
    #[serde(rename = "HandDiscardCoinPerCard")]
    hand_discard_coin_per_card: i32,
    #[serde(rename = "InitialUnlockedDrinks")]
    initial_unlocked_drinks: Vec<String>,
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
    #[serde(rename = "SelfDestructTrick")]
    self_destruct_trick: String,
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
struct RawDrinkDeckPattern {
    #[serde(rename = "StrongDrinkCount")]
    strong_drink_count: usize,
    #[serde(rename = "WeakDrinkCount")]
    weak_drink_count: usize,
    #[serde(rename = "Weight")]
    weight: i32,
}

#[derive(Deserialize)]
struct RawDrinkTransformRule {
    #[serde(rename = "Rate")]
    rate: i32,
    #[serde(rename = "SourceDrink")]
    source_drink: Option<String>,
    #[serde(rename = "TargetDrink")]
    target_drink: String,
    #[serde(rename = "bRequireTargetUnlocked", default)]
    require_target_unlocked: bool,
}

#[derive(Deserialize)]
struct RawDrinksFile {
    drinks: Vec<RawDrink>,
}

#[derive(Deserialize, Default)]
struct RawLocalizedName {
    #[serde(default)]
    en: String,
}

#[derive(Deserialize)]
struct RawDrink {
    #[serde(rename = "DrinkID")]
    drink_id: i32,
    #[serde(rename = "DrinkName", default)]
    drink_name: RawLocalizedName,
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
    #[serde(rename = "bIsEnabled", default = "default_true")]
    is_enabled: bool,
    #[serde(rename = "AdditionalSkills", default)]
    additional_skills: Vec<RawSkillWeight>,
    #[serde(rename = "AdditionalSpecialSkill", default)]
    additional_special_skill: Option<String>,
}

#[derive(Deserialize)]
struct RawSkillWeight {
    #[serde(rename = "Skill")]
    skill: String,
    #[serde(rename = "Weight")]
    weight: i32,
}

#[derive(Deserialize)]
struct RawTricksFile {
    tricks: Vec<RawTrick>,
}

#[derive(Deserialize)]
struct RawTrick {
    #[serde(rename = "SkillItemID")]
    skill_item_id: i32,
    #[serde(rename = "ItemName", default)]
    item_name: RawLocalizedName,
    #[serde(rename = "bIsEnabled", default = "default_true")]
    is_enabled: bool,
    #[serde(rename = "bIsSpecial", default)]
    is_special: bool,
    #[serde(rename = "bRequiresUnopenedGlass", default)]
    requires_unopened_glass: bool,
    #[serde(rename = "HandCountDrawDecay", default = "default_one_f32")]
    hand_count_draw_decay: f32,
    #[serde(rename = "RandomDrawRate", default)]
    random_draw_rate: i32,
    #[serde(rename = "RankRequiredAlcoholMode", default)]
    rank_required_alcohol_mode: String,
    #[serde(rename = "RankRequiredAlcohol", default)]
    rank_required_alcohol: Vec<i32>,
    #[serde(rename = "RequiredAlcohol", default)]
    required_alcohol: i32,
    #[serde(rename = "SkillDataMap", default)]
    skill_data_map: Vec<RawSkillMapEntry>,
}

#[derive(Deserialize)]
struct RawSkillMapEntry {
    value: RawSkillData,
}

#[derive(Deserialize)]
struct RawSkillData {
    #[serde(rename = "bForceMoveToSelectGlass", default)]
    force_move_to_select_glass: bool,
    #[serde(rename = "RankDataMap", default)]
    rank_data_map: Vec<RawRankEntry>,
}

#[derive(Deserialize)]
struct RawRankEntry {
    key: i32,
    value: RawRankValue,
}

#[derive(Deserialize)]
struct RawRankValue {
    #[serde(rename = "SkillEffects", default)]
    skill_effects: Vec<RawSkillEffect>,
}

#[derive(Deserialize)]
struct RawSkillEffect {
    class: String,
    #[serde(default)]
    properties: serde_json::Value,
}

#[derive(Deserialize)]
struct RawFamAiFile {
    fam_skills: Vec<RawFamSkill>,
}

#[derive(Deserialize)]
struct RawFamSkill {
    #[serde(rename = "SkillItemID")]
    skill_item_id: i32,
    #[serde(rename = "ItemName", default)]
    item_name: RawLocalizedName,
    #[serde(rename = "bIsEnabled", default = "default_true")]
    is_enabled: bool,
    #[serde(rename = "RequiredFamAlcoholPercent", default)]
    required_fam_alcohol_percent: i32,
    #[serde(rename = "RequiredUnlockedSpecialDrinkCount", default)]
    required_unlocked_special_drink_count: i32,
    #[serde(rename = "RequiredUnlockedDrinks", default)]
    required_unlocked_drinks: Vec<String>,
}

#[derive(Deserialize)]
struct RawDecksFile {
    game_levels: Vec<RawGameLevel>,
}

#[derive(Deserialize)]
struct RawGameLevel {
    #[serde(rename = "LevelIndex")]
    level_index: i32,
    #[serde(rename = "FamSkillComboBaseChance", default)]
    fam_skill_combo_base_chance: f32,
    #[serde(rename = "RandomFamSkillPairCostPercent", default)]
    random_fam_skill_pair_cost_percent: i32,
    #[serde(rename = "FamSkillItems", default)]
    fam_skill_items: Vec<RawFamTableEntry>,
    #[serde(rename = "FamSkillCombos", default)]
    fam_skill_combos: Vec<RawFamComboEntry>,
    #[serde(rename = "RerollCostBase", default)]
    reroll_cost_base: i32,
    #[serde(rename = "SoulDropCount", default)]
    soul_drop_count: usize,
    #[serde(rename = "UniqueSoulDrawRate", default)]
    unique_soul_draw_rate: i32,
    #[serde(rename = "VictoryCoinMultiplier", default)]
    victory_coin_multiplier: i32,
    #[serde(rename = "Rounds", default)]
    rounds: Vec<RawChallengeRound>,
}

#[derive(Deserialize)]
struct RawFamTableEntry {
    #[serde(rename = "SkillItem")]
    skill_item: String,
    #[serde(rename = "Weight", default = "default_one_f32")]
    weight: f32,
    #[serde(rename = "WeightScaling", default)]
    weight_scaling: String,
    #[serde(rename = "ChangeCost", default)]
    change_cost: i32,
}

#[derive(Deserialize)]
struct RawFamComboEntry {
    #[serde(rename = "SkillItem")]
    skill_item: Option<String>,
    #[serde(rename = "PartnerSkillItem")]
    partner_skill_item: Option<String>,
    #[serde(rename = "bRandomPair", default)]
    random_pair: bool,
    #[serde(rename = "Weight", default = "default_one_f32")]
    weight: f32,
    #[serde(rename = "WeightScaling", default)]
    weight_scaling: String,
    #[serde(rename = "ChangeCost", default)]
    change_cost: i32,
}

#[derive(Deserialize)]
struct RawChallengeRound {
    #[serde(rename = "FamAlcoholMax")]
    fam_alcohol_max: i32,
    #[serde(rename = "FamTableLevel")]
    fam_table_level: i32,
    #[serde(rename = "InternalLevel")]
    internal_level: i32,
    #[serde(rename = "RerollCostBaseOverride", default)]
    reroll_cost_base_override: i32,
}

#[derive(Deserialize)]
struct RawSoulsFile {
    souls: Vec<RawSoul>,
}

#[derive(Deserialize)]
struct RawSoul {
    #[serde(rename = "SoulID")]
    soul_id: String,
    #[serde(rename = "SoulName", default)]
    soul_name: RawLocalizedName,
    #[serde(rename = "Category")]
    category: String,
    #[serde(rename = "AppearOn")]
    appear_on: String,
    #[serde(rename = "DrawSeriesID", default)]
    draw_series_id: Option<String>,
    #[serde(rename = "DrawWeight", default = "default_one_i32")]
    draw_weight: i32,
    #[serde(rename = "RequiredCoin", default)]
    required_coin: i32,
    #[serde(rename = "bIsEnabled", default = "default_true")]
    is_enabled: bool,
    #[serde(rename = "AppearCondition")]
    appear_condition: Option<RawAppearCondition>,
    #[serde(rename = "AcquireEffect")]
    acquire_effect: Option<RawAcquireEffect>,
    #[serde(rename = "PassiveEffect")]
    passive_effect: Option<RawPassiveEffect>,
    #[serde(rename = "NextRoundEffect")]
    next_round_effect: Option<RawNextRoundEffect>,
}

#[derive(Deserialize, Default)]
struct RawAppearCondition {
    #[serde(rename = "RequiredSoulIDs", default)]
    required_soul_ids: Vec<String>,
    #[serde(rename = "RequiredUnlockedSpecialDrinkCount", default)]
    required_unlocked_special_drink_count: i32,
}

#[derive(Deserialize, Default)]
struct RawAcquireEffect {
    #[serde(rename = "GrantKeyItems", default)]
    grant_key_items: Vec<String>,
    #[serde(rename = "UnlockDrinks", default)]
    unlock_drinks: Vec<String>,
    #[serde(rename = "RankUpSkillItems", default)]
    rank_up_skill_items: Vec<String>,
    #[serde(rename = "RankUpTo", default)]
    rank_up_to: i32,
}

#[derive(Deserialize, Default)]
struct RawPassiveEffect {
    #[serde(rename = "AlcoholMaxBonus", default)]
    alcohol_max_bonus: i32,
    #[serde(rename = "HandLimitBonus", default)]
    hand_limit_bonus: i32,
    #[serde(rename = "FreeChangeCountBonus", default)]
    free_change_count_bonus: i32,
}

#[derive(Deserialize, Default)]
struct RawNextRoundEffect {
    #[serde(rename = "DrawSkillItemCandidates", default)]
    draw_skill_item_candidates: Vec<RawSoulSkillCandidate>,
    #[serde(rename = "DrawSkillItemCount", default)]
    draw_skill_item_count: usize,
    #[serde(rename = "RequiredAlcoholOffset", default)]
    required_alcohol_offset: i32,
    #[serde(rename = "AlcoholMaxBonus", default)]
    alcohol_max_bonus: i32,
    #[serde(rename = "CoinGainedMultiplier", default)]
    coin_gained_multiplier: Option<f32>,
    #[serde(rename = "FreeChangeCountBonus", default)]
    free_change_count_bonus: i32,
    #[serde(rename = "SpecialDrinkRateBoosts", default)]
    special_drink_rate_boosts: Vec<RawDrinkBoost>,
}

#[derive(Deserialize)]
struct RawSoulSkillCandidate {
    #[serde(rename = "SkillItem")]
    skill_item: String,
    #[serde(rename = "Weight", default = "default_one_i32")]
    weight: i32,
}

#[derive(Deserialize)]
struct RawDrinkBoost {
    #[serde(rename = "Drink")]
    drink: String,
    #[serde(rename = "RateMultiplier")]
    rate_multiplier: f32,
}
