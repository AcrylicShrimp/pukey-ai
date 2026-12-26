use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

type EnNameIndex = HashMap<String, HashMap<String, String>>;

const LOCALIZE_TABLES: [&str; 4] = [
    "Bacchus/Text/DA_LocalizeTextData_Drink.uasset",
    "Bacchus/Text/DA_LocalizeTextData_FamRule.uasset",
    "Bacchus/Text/DA_LocalizeTextData_SoulsSkill.uasset",
    "Bacchus/Text/DA_LocalizeTextData_Trick.uasset",
];

const FORBIDDEN_KEYS: [&str; 20] = [
    "ja",
    "ko",
    "en",
    "table",
    "key",
    "AssetPath",
    "Icon",
    "IconFlipbook",
    "MenuIconFlipbook",
    "Description",
    "DescriptionMain",
    "DescriptionSub",
    "DescriptionImage",
    "AcceptDescription",
    "ChoiceAcceptText",
    "ChoiceRejectText",
    "AcquireScript",
    "SkillDataMap",
    "BattleBGMByAlcohol",
    "SearchBGM",
];

/// Transforms decoded UE5 gameplay assets into clean, self-contained,
/// ASCII-only numerical balance tables under `data/*.json`.
pub fn write_game_data(decoded_by_path: &BTreeMap<String, Value>, data_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(data_dir)?;
    let en_names = build_en_name_index(decoded_by_path);

    write_main_game_rule(decoded_by_path, &data_dir.join("main_game_rule.json"))?;
    write_drinks(decoded_by_path, &en_names, &data_dir.join("drinks.json"))?;
    write_decks(decoded_by_path, &data_dir.join("decks.json"))?;
    write_tricks(decoded_by_path, &en_names, &data_dir.join("tricks.json"))?;
    write_fam_ai(decoded_by_path, &en_names, &data_dir.join("fam_ai.json"))?;
    write_souls(decoded_by_path, &en_names, &data_dir.join("souls.json"))?;
    Ok(())
}

/// Validates that an exported JSON document contains strictly ASCII text,
/// zero prose/localization keys, and zero UE5 asset or Blueprint paths.
pub fn validate_clean_json(value: &Value, ctx: &str) -> Result<()> {
    match value {
        Value::String(s) => {
            if !s.is_ascii() {
                bail!("non-ASCII string at {ctx}: {s:?}");
            }
            if s.contains("/Game/")
                || s.contains("/Script/")
                || s.contains("BP_")
                || s.starts_with("export:")
            {
                bail!("forbidden internal/asset reference at {ctx}: {s:?}");
            }
        }
        Value::Array(arr) => {
            for (i, v) in arr.iter().enumerate() {
                validate_clean_json(v, &format!("{ctx}[{i}]"))?;
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if !k.is_ascii() {
                    bail!("non-ASCII key at {ctx}.{k}");
                }
                if FORBIDDEN_KEYS.contains(&k.as_str()) || k == "GrantKeyItems" {
                    bail!("forbidden key '{k}' at {ctx}");
                }
                validate_clean_json(v, &format!("{ctx}.{k}"))?;
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    Ok(())
}

fn normalize_en_label(s: &str) -> String {
    s.replace('\u{2160}', "I")
        .replace('\u{2161}', "II")
        .replace('\u{2162}', "III")
        .replace('\u{2163}', "IV")
        .replace('\u{2164}', "V")
        .trim()
        .to_string()
}

fn build_en_name_index(decoded_by_path: &BTreeMap<String, Value>) -> EnNameIndex {
    let mut index = EnNameIndex::new();
    for rel in LOCALIZE_TABLES {
        let Some(pkg) = decoded_by_path.get(rel) else {
            continue;
        };
        let table_name = Path::new(rel)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let Some(props) = pkg
            .get("exports")
            .and_then(|e| e.get(0))
            .and_then(|e| e.get("properties"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        let Some(langs) = props.get("Languages").and_then(Value::as_array) else {
            continue;
        };
        let Some(en_idx) = langs.iter().position(|v| v.as_str() == Some("en")) else {
            continue;
        };

        let mut rows = HashMap::new();
        if let Some(entries) = props.get("LocalizeTexts").and_then(Value::as_array) {
            for entry in entries {
                let Some(key) = entry.get("Key").and_then(Value::as_str) else {
                    continue;
                };
                let Some(texts) = entry.get("Texts").and_then(Value::as_array) else {
                    continue;
                };
                let en = texts
                    .get(en_idx)
                    .and_then(Value::as_str)
                    .map(normalize_en_label)
                    .unwrap_or_default();
                rows.insert(key.to_string(), en);
            }
        }
        index.insert(table_name, rows);
    }
    index
}

fn lookup_en_name(props: &Map<String, Value>, field: &str, en_names: &EnNameIndex) -> String {
    let Some(obj) = props.get(field).and_then(Value::as_object) else {
        return String::new();
    };
    if obj.get("type").and_then(Value::as_str) != Some("string_table") {
        return String::new();
    }
    let table = obj.get("table").and_then(Value::as_str).unwrap_or("");
    let key = obj.get("key").and_then(Value::as_str).unwrap_or("");
    en_names
        .get(table)
        .and_then(|t| t.get(key))
        .cloned()
        .unwrap_or_default()
}

fn clean_asset_ref(s: &str) -> &str {
    let no_idx = s.split('#').next().unwrap_or(s);
    if !no_idx.starts_with("/Game/") {
        return no_idx;
    }
    if let Some((pkg, obj)) = no_idx.rsplit_once('.')
        && pkg.rsplit('/').next() == Some(obj)
    {
        return pkg;
    }
    no_idx
}

fn parse_trailing_int(asset_ref: &str) -> Result<i32> {
    let clean = clean_asset_ref(asset_ref);
    let base = clean.rsplit('/').next().unwrap_or(clean);
    let digits = base.rsplit('_').next().unwrap_or(base);
    digits
        .parse::<i32>()
        .with_context(|| format!("cannot parse trailing ID from '{asset_ref}'"))
}

fn strip_enum_prefix(raw: &str) -> String {
    raw.rsplit_once("::")
        .map_or(raw, |(_, variant)| variant)
        .to_string()
}

fn opt_enum_str(map: &Map<String, Value>, key: &str, default: &str) -> Result<String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default.to_string()),
        Some(Value::String(s)) => Ok(strip_enum_prefix(s)),
        Some(other) => bail!("expected enum string for '{key}', got {other}"),
    }
}

fn root_props(pkg: &Value) -> Result<&Map<String, Value>> {
    pkg.get("exports")
        .and_then(|e| e.get(0))
        .and_then(|e| e.get("properties"))
        .and_then(Value::as_object)
        .context("package missing exports[0].properties object")
}

fn resolve_exports_only(
    val: &Value,
    exports_by_name: &HashMap<&str, &Value>,
    depth: usize,
) -> Value {
    match val {
        Value::String(s) => {
            if let Some(exp_name) = s.strip_prefix("export:")
                && depth < 8
                && let Some(exp) = exports_by_name.get(exp_name)
            {
                let class = exp
                    .get("class")
                    .and_then(Value::as_str)
                    .map(clean_asset_ref)
                    .unwrap_or_default();
                let props = exp.get("properties").cloned().unwrap_or(Value::Null);
                let mut m = Map::new();
                m.insert("class".into(), Value::String(class.to_string()));
                m.insert(
                    "properties".into(),
                    resolve_exports_only(&props, exports_by_name, depth + 1),
                );
                return Value::Object(m);
            }
            val.clone()
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| resolve_exports_only(v, exports_by_name, depth))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), resolve_exports_only(v, exports_by_name, depth));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn resolve_main_exports_only(pkg: &Value) -> Result<Map<String, Value>> {
    let exports = pkg
        .get("exports")
        .and_then(Value::as_array)
        .context("package missing exports array")?;
    let mut by_name: HashMap<&str, &Value> = HashMap::new();
    for exp in exports {
        if let Some(name) = exp.get("name").and_then(Value::as_str) {
            by_name.insert(name, exp);
        }
    }
    let props = exports
        .first()
        .and_then(|e| e.get("properties"))
        .context("package missing exports[0].properties")?;
    Ok(resolve_exports_only(props, &by_name, 0)
        .as_object()
        .cloned()
        .unwrap_or_default())
}

fn require_asset<'a>(decoded: &'a BTreeMap<String, Value>, rel: &str) -> Result<&'a Value> {
    decoded
        .get(rel)
        .with_context(|| format!("missing decoded asset: {rel}"))
}

fn opt_i32(map: &Map<String, Value>, key: &str, default: i32) -> i32 {
    map.get(key)
        .and_then(Value::as_i64)
        .map_or(default, |v| v as i32)
}

fn req_i32(map: &Map<String, Value>, key: &str) -> Result<i32> {
    map.get(key)
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .with_context(|| format!("missing integer field '{key}'"))
}

fn opt_usize(map: &Map<String, Value>, key: &str, default: usize) -> usize {
    map.get(key)
        .and_then(Value::as_u64)
        .map_or(default, |v| v as usize)
}

fn opt_f32(map: &Map<String, Value>, key: &str, default: f32) -> f32 {
    map.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |v| v as f32)
}

fn opt_bool(map: &Map<String, Value>, key: &str, default: bool) -> bool {
    map.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn opt_array<'a>(map: &'a Map<String, Value>, key: &str) -> &'a [Value] {
    map.get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn opt_object_strict<'a>(
    map: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a Map<String, Value>>> {
    let Some(val) = map.get(key) else {
        return Ok(None);
    };
    val.as_object()
        .map(Some)
        .with_context(|| format!("expected JSON object for '{key}', got {val}"))
}

fn opt_array_strict<'a>(map: &'a Map<String, Value>, key: &str) -> Result<&'a [Value]> {
    let Some(val) = map.get(key) else {
        return Ok(&[]);
    };
    val.as_array()
        .map(Vec::as_slice)
        .with_context(|| format!("expected JSON array for '{key}', got {val}"))
}

fn opt_f32_strict(map: &Map<String, Value>, key: &str, default: f32) -> Result<f32> {
    let Some(val) = map.get(key) else {
        return Ok(default);
    };
    let n = val
        .as_f64()
        .with_context(|| format!("expected finite number for '{key}', got {val}"))?;
    let f = n as f32;
    if !f.is_finite() {
        bail!("non-finite f32 for '{key}': {n}");
    }
    Ok(f)
}

fn parse_id_list(map: &Map<String, Value>, key: &str) -> Result<Vec<i32>> {
    opt_array(map, key)
        .iter()
        .map(|v| {
            let s = v
                .as_str()
                .with_context(|| format!("expected string entry in '{key}'"))?;
            parse_trailing_int(s)
        })
        .collect()
}

fn parse_id_list_strict(map: &Map<String, Value>, key: &str) -> Result<Vec<i32>> {
    opt_array_strict(map, key)?
        .iter()
        .map(|v| {
            let s = v
                .as_str()
                .with_context(|| format!("expected string entry in '{key}', got {v}"))?;
            parse_trailing_int(s)
        })
        .collect()
}

fn write_json<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    let json_val = serde_json::to_value(val)?;
    validate_clean_json(&json_val, &path.display().to_string())?;
    let mut bytes = serde_json::to_vec_pretty(val)?;
    bytes.push(b'\n');
    std::fs::write(path, bytes)?;
    Ok(())
}

#[derive(Serialize)]
struct MainGameRuleFile {
    main_game_rule: CleanMainGameRule,
    player_level_status: Vec<CleanPlayerLevelRow>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanMainGameRule {
    BaseDrinkMinRate: i32,
    ChallengeInitialCoins: i32,
    DrinkDeckPatterns: Vec<CleanDrinkDeckPattern>,
    DrinkTransformRules: Vec<CleanDrinkTransformRule>,
    FamRuleGaugeMax: i32,
    HandDiscardCoinPerCard: i32,
    HardFamAlcoholMaxMultiplier: f32,
    HardFamSkillComboWeightMultipliers: Vec<CleanFamSkillWeightMultiplier>,
    HardFamSkillWeightMultipliers: Vec<CleanFamSkillWeightMultiplier>,
    HardFamSkillsIgnoringFamAlcoholCondition: Vec<i32>,
    InitialAlcoholMax: i32,
    InitialUnlockedDrinkIDs: Vec<i32>,
    MaxAlcoholMax: i32,
    MaxCoins: i32,
    MaxSearchAvailableCount: i32,
    OverkillAlcoholMargin: i32,
    OverkillCoinPerAlcohol: i32,
    SearchAvailableCountDenominator: i32,
    SelfDestructTrickID: i32,
    SpecialDrinkRatePerKind: i32,
    StrongSpecialDrinkWeight: i32,
    TripDeathChance: f32,
    WeakSpecialDrinkWeight: i32,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanFamSkillWeightMultiplier {
    SkillID: i32,
    Multiplier: f32,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanDrinkDeckPattern {
    StrongDrinkCount: usize,
    WeakDrinkCount: usize,
    Weight: i32,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanDrinkTransformRule {
    Rate: i32,
    SourceDrinkID: Option<i32>,
    TargetDrinkID: i32,
    bRequireTargetUnlocked: bool,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanPlayerLevelRow {
    Level: i32,
    AlcoholMax: i32,
    HandLimit: i32,
    LP: i32,
    SoulCapacity: i32,
    SoulVariety: i32,
    TrickCount: i32,
    XPToThisLevel: i32,
    XPToThisLevelHard: i32,
}

struct ParsedHardModifiers {
    fam_alcohol_max_multiplier: f32,
    fam_skill_combo_weight_multipliers: Vec<CleanFamSkillWeightMultiplier>,
    fam_skill_weight_multipliers: Vec<CleanFamSkillWeightMultiplier>,
    fam_skills_ignoring_fam_alcohol_condition: Vec<i32>,
}

fn parse_hard_skill_weight_mults(
    hard_mods: Option<&Map<String, Value>>,
    key: &str,
) -> Result<Vec<CleanFamSkillWeightMultiplier>> {
    let Some(m) = hard_mods else {
        return Ok(Vec::new());
    };
    opt_array_strict(m, key)?
        .iter()
        .map(|entry| {
            let obj = entry
                .as_object()
                .with_context(|| format!("{key} entry must be an object, got {entry}"))?;
            let skill_ref = obj
                .get("SkillItem")
                .and_then(Value::as_str)
                .with_context(|| format!("{key} missing SkillItem"))?;
            let mult = opt_f32_strict(obj, "Multiplier", 1.0)?;
            if mult < 0.0 {
                bail!("invalid {key} Multiplier {mult}");
            }
            Ok(CleanFamSkillWeightMultiplier {
                SkillID: parse_trailing_int(skill_ref)?,
                Multiplier: mult,
            })
        })
        .collect()
}

fn parse_hard_modifiers(mgr: &Map<String, Value>) -> Result<ParsedHardModifiers> {
    let hard_mods = opt_object_strict(mgr, "HardModifiers")?;
    let fam_alcohol_max_multiplier = match hard_mods {
        Some(m) => opt_f32_strict(m, "FamAlcoholMaxMultiplier", 1.0)?,
        None => 1.0,
    };
    if fam_alcohol_max_multiplier <= 0.0 {
        bail!("invalid HardModifiers.FamAlcoholMaxMultiplier {fam_alcohol_max_multiplier}");
    }
    let fam_skill_combo_weight_multipliers =
        parse_hard_skill_weight_mults(hard_mods, "FamSkillComboWeightMultipliers")?;
    let fam_skill_weight_multipliers =
        parse_hard_skill_weight_mults(hard_mods, "FamSkillWeightMultipliers")?;
    let fam_skills_ignoring_fam_alcohol_condition = match hard_mods {
        Some(m) => parse_id_list_strict(m, "FamSkillsIgnoringFamAlcoholCondition")?,
        None => Vec::new(),
    };
    Ok(ParsedHardModifiers {
        fam_alcohol_max_multiplier,
        fam_skill_combo_weight_multipliers,
        fam_skill_weight_multipliers,
        fam_skills_ignoring_fam_alcohol_condition,
    })
}

fn write_main_game_rule(decoded: &BTreeMap<String, Value>, out: &Path) -> Result<()> {
    let mgr = root_props(require_asset(
        decoded,
        "Bacchus/Gameplay/MainGame/DA_MainGameRule.uasset",
    )?)?;

    // Verified CDO defaults from BCS_MainGameRuleDataAsset constructor (0x144de7ff0).
    let deck_patterns = opt_array(mgr, "DrinkDeckPatterns")
        .iter()
        .map(|entry| {
            let obj = entry.as_object().context("DrinkDeckPatterns entry")?;
            Ok(CleanDrinkDeckPattern {
                StrongDrinkCount: opt_usize(obj, "StrongDrinkCount", 0),
                WeakDrinkCount: opt_usize(obj, "WeakDrinkCount", 0),
                Weight: req_i32(obj, "Weight")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let transform_rules = opt_array(mgr, "DrinkTransformRules")
        .iter()
        .map(|entry| {
            let obj = entry.as_object().context("DrinkTransformRules entry")?;
            let source_drink_id = match obj.get("SourceDrink").and_then(Value::as_str) {
                Some(s) => Some(parse_trailing_int(s)?),
                None => None,
            };
            let target_str = obj
                .get("TargetDrink")
                .and_then(Value::as_str)
                .context("DrinkTransformRules missing TargetDrink")?;
            Ok(CleanDrinkTransformRule {
                Rate: req_i32(obj, "Rate")?,
                SourceDrinkID: source_drink_id,
                TargetDrinkID: parse_trailing_int(target_str)?,
                bRequireTargetUnlocked: opt_bool(obj, "bRequireTargetUnlocked", false),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let self_destruct_str = mgr
        .get("SelfDestructTrick")
        .and_then(Value::as_str)
        .context("DA_MainGameRule missing SelfDestructTrick")?;
    let parsed_hard_mods = parse_hard_modifiers(mgr)?;
    let trip_death_chance = opt_f32_strict(mgr, "TripDeathChance", 0.5)?;
    if !(0.0..=1.0).contains(&trip_death_chance) {
        bail!("invalid TripDeathChance {trip_death_chance} (expected 0.0..=1.0)");
    }

    let main_game_rule = CleanMainGameRule {
        BaseDrinkMinRate: opt_i32(mgr, "BaseDrinkMinRate", 60),
        ChallengeInitialCoins: opt_i32(mgr, "ChallengeInitialCoins", 300),
        DrinkDeckPatterns: deck_patterns,
        DrinkTransformRules: transform_rules,
        FamRuleGaugeMax: opt_i32(mgr, "FamRuleGaugeMax", 3),
        HardFamAlcoholMaxMultiplier: parsed_hard_mods.fam_alcohol_max_multiplier,
        HardFamSkillComboWeightMultipliers: parsed_hard_mods.fam_skill_combo_weight_multipliers,
        HardFamSkillWeightMultipliers: parsed_hard_mods.fam_skill_weight_multipliers,
        HardFamSkillsIgnoringFamAlcoholCondition: parsed_hard_mods
            .fam_skills_ignoring_fam_alcohol_condition,
        HandDiscardCoinPerCard: opt_i32(mgr, "HandDiscardCoinPerCard", 20),
        InitialAlcoholMax: opt_i32(mgr, "InitialAlcoholMax", 10),
        InitialUnlockedDrinkIDs: parse_id_list(mgr, "InitialUnlockedDrinks")?,
        MaxAlcoholMax: opt_i32(mgr, "MaxAlcoholMax", 99),
        MaxCoins: opt_i32(mgr, "MaxCoins", 999),
        MaxSearchAvailableCount: opt_i32(mgr, "MaxSearchAvailableCount", 5),
        OverkillAlcoholMargin: opt_i32(mgr, "OverkillAlcoholMargin", 10),
        OverkillCoinPerAlcohol: opt_i32(mgr, "OverkillCoinPerAlcohol", 5),
        SearchAvailableCountDenominator: opt_i32(mgr, "SearchAvailableCountDenominator", 3),
        SelfDestructTrickID: parse_trailing_int(self_destruct_str)?,
        SpecialDrinkRatePerKind: opt_i32(mgr, "SpecialDrinkRatePerKind", 10),
        StrongSpecialDrinkWeight: opt_i32(mgr, "StrongSpecialDrinkWeight", 50),
        TripDeathChance: trip_death_chance,
        WeakSpecialDrinkWeight: opt_i32(mgr, "WeakSpecialDrinkWeight", 50),
    };

    let dt_pkg = require_asset(
        decoded,
        "Bacchus/Gameplay/MainGame/DT_PlayerLevelStatus.uasset",
    )?;
    let rows_obj = dt_pkg
        .pointer("/exports/0/extra/rows")
        .and_then(Value::as_object)
        .context("DT_PlayerLevelStatus missing rows")?;
    let mut player_level_status = rows_obj
        .iter()
        .filter_map(|(k, v)| {
            let lvl = k.parse::<i32>().ok()?;
            let row = v.as_object()?;
            Some((lvl, row))
        })
        .map(|(lvl, row)| {
            Ok(CleanPlayerLevelRow {
                Level: lvl,
                AlcoholMax: req_i32(row, "AlcoholMax")?,
                HandLimit: req_i32(row, "HandLimit")?,
                LP: req_i32(row, "LP")?,
                SoulCapacity: req_i32(row, "SoulCapacity")?,
                SoulVariety: req_i32(row, "SoulVariety")?,
                TrickCount: req_i32(row, "TrickCount")?,
                XPToThisLevel: req_i32(row, "XPToThisLevel")?,
                XPToThisLevelHard: req_i32(row, "XPToThisLevelHard")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    player_level_status.sort_by_key(|r| r.Level);

    write_json(
        out,
        &MainGameRuleFile {
            main_game_rule,
            player_level_status,
        },
    )
}

#[derive(Serialize)]
struct DrinksFile {
    drinks: Vec<CleanDrink>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanDrink {
    DrinkID: i32,
    Name: String,
    Alcohol: i32,
    TP: i32,
    bIsSpecial: bool,
    bDrawOnlyByTransform: bool,
    bIgnorePerGlassAlcoholEffects: bool,
    bAlcoholFollowsBartender: bool,
    bIsEnabled: bool,
    AdditionalSkills: Vec<CleanSkillWeight>,
    AdditionalSpecialSkillID: Option<i32>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanSkillWeight {
    SkillID: i32,
    Weight: i32,
}

fn write_drinks(
    decoded: &BTreeMap<String, Value>,
    en_names: &EnNameIndex,
    out: &Path,
) -> Result<()> {
    let mut drinks = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/Drink/DA_Drink_") {
            continue;
        }
        let props = root_props(pkg)?;
        let additional_skills = opt_array(props, "AdditionalSkills")
            .iter()
            .map(|entry| {
                let obj = entry.as_object().context("AdditionalSkills entry")?;
                let skill_ref = obj
                    .get("Skill")
                    .and_then(Value::as_str)
                    .context("AdditionalSkills missing Skill")?;
                Ok(CleanSkillWeight {
                    SkillID: parse_trailing_int(skill_ref)?,
                    Weight: req_i32(obj, "Weight")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let additional_special_skill_id =
            match props.get("AdditionalSpecialSkill").and_then(Value::as_str) {
                Some(s) => Some(parse_trailing_int(s)?),
                None => None,
            };
        drinks.push(CleanDrink {
            DrinkID: req_i32(props, "DrinkID")?,
            Name: lookup_en_name(props, "DrinkName", en_names),
            Alcohol: opt_i32(props, "Alcohol", 0),
            TP: opt_i32(props, "TP", 0),
            bIsSpecial: opt_bool(props, "bIsSpecial", false),
            bDrawOnlyByTransform: opt_bool(props, "bDrawOnlyByTransform", false),
            bIgnorePerGlassAlcoholEffects: opt_bool(props, "bIgnorePerGlassAlcoholEffects", false),
            bAlcoholFollowsBartender: opt_bool(props, "bAlcoholFollowsBartender", false),
            bIsEnabled: opt_bool(props, "bIsEnabled", true),
            AdditionalSkills: additional_skills,
            AdditionalSpecialSkillID: additional_special_skill_id,
        });
    }
    drinks.sort_by_key(|d| d.DrinkID);
    write_json(out, &DrinksFile { drinks })
}

#[derive(Serialize)]
struct DecksFile {
    game_levels: Vec<CleanGameLevel>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanGameLevel {
    LevelIndex: i32,
    FamSkillComboBaseChance: f32,
    RandomFamSkillPairCostPercent: i32,
    RerollCostBase: i32,
    SoulDropCount: usize,
    UniqueSoulDrawRate: i32,
    VictoryCoinMultiplier: i32,
    FamSkillItems: Vec<CleanFamTableEntry>,
    FamSkillCombos: Vec<CleanFamComboEntry>,
    Rounds: Vec<CleanChallengeRound>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanFamTableEntry {
    SkillID: i32,
    Weight: f32,
    WeightScaling: String,
    ChangeCost: i32,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanFamComboEntry {
    SkillID: Option<i32>,
    PartnerSkillID: Option<i32>,
    bRandomPair: bool,
    Weight: f32,
    WeightScaling: String,
    ChangeCost: i32,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanChallengeRound {
    FamAlcoholMax: i32,
    FamTableLevel: i32,
    InternalLevel: i32,
    RerollCostBaseOverride: i32,
}

fn write_decks(decoded: &BTreeMap<String, Value>, out: &Path) -> Result<()> {
    let mut game_levels = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/Level/DA_GameLevel_") {
            continue;
        }
        let props = root_props(pkg)?;
        // Verified CDO defaults from BCS_GameLevelDataAsset constructor (0x144de6a20).
        let level_index = opt_i32(props, "LevelIndex", 1);

        let (fam_skill_items, fam_skill_combos, rounds) = if (1..=4).contains(&level_index) {
            let items = opt_array(props, "FamSkillItems")
                .iter()
                .map(|entry| {
                    let obj = entry.as_object().context("FamSkillItems entry")?;
                    let skill_ref = obj
                        .get("SkillItem")
                        .and_then(Value::as_str)
                        .context("FamSkillItems missing SkillItem")?;
                    let scaling = opt_enum_str(obj, "WeightScaling", "None")?;
                    Ok(CleanFamTableEntry {
                        SkillID: parse_trailing_int(skill_ref)?,
                        Weight: opt_f32(obj, "Weight", 1.0),
                        WeightScaling: scaling,
                        ChangeCost: opt_i32(obj, "ChangeCost", 0),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let combos = opt_array(props, "FamSkillCombos")
                .iter()
                .map(|entry| {
                    let obj = entry.as_object().context("FamSkillCombos entry")?;
                    let skill_id = match obj.get("SkillItem").and_then(Value::as_str) {
                        Some(s) => Some(parse_trailing_int(s)?),
                        None => None,
                    };
                    let partner_skill_id = match obj.get("PartnerSkillItem").and_then(Value::as_str)
                    {
                        Some(s) => Some(parse_trailing_int(s)?),
                        None => None,
                    };
                    let scaling = opt_enum_str(obj, "WeightScaling", "None")?;
                    Ok(CleanFamComboEntry {
                        SkillID: skill_id,
                        PartnerSkillID: partner_skill_id,
                        bRandomPair: opt_bool(obj, "bRandomPair", false),
                        Weight: opt_f32(obj, "Weight", 1.0),
                        WeightScaling: scaling,
                        ChangeCost: opt_i32(obj, "ChangeCost", 0),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (items, combos, Vec::new())
        } else if level_index == 5 {
            let rounds = opt_array(props, "Rounds")
                .iter()
                .map(|entry| {
                    let obj = entry.as_object().context("Rounds entry")?;
                    Ok(CleanChallengeRound {
                        FamAlcoholMax: req_i32(obj, "FamAlcoholMax")?,
                        FamTableLevel: req_i32(obj, "FamTableLevel")?,
                        InternalLevel: req_i32(obj, "InternalLevel")?,
                        RerollCostBaseOverride: opt_i32(obj, "RerollCostBaseOverride", 0),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (Vec::new(), Vec::new(), rounds)
        } else {
            bail!("unexpected DA_GameLevel LevelIndex {level_index}");
        };

        game_levels.push(CleanGameLevel {
            LevelIndex: level_index,
            FamSkillComboBaseChance: opt_f32(props, "FamSkillComboBaseChance", 0.0),
            RandomFamSkillPairCostPercent: opt_i32(props, "RandomFamSkillPairCostPercent", 70),
            RerollCostBase: opt_i32(props, "RerollCostBase", 10),
            SoulDropCount: opt_usize(props, "SoulDropCount", 3),
            UniqueSoulDrawRate: opt_i32(props, "UniqueSoulDrawRate", 80),
            VictoryCoinMultiplier: opt_i32(props, "VictoryCoinMultiplier", 2),
            FamSkillItems: fam_skill_items,
            FamSkillCombos: fam_skill_combos,
            Rounds: rounds,
        });
    }
    game_levels.sort_by_key(|l| l.LevelIndex);
    write_json(out, &DecksFile { game_levels })
}

#[derive(Serialize)]
struct TricksFile {
    tricks: Vec<CleanTrick>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanTrick {
    SkillItemID: i32,
    Name: String,
    bIsEnabled: bool,
    bIsSpecial: bool,
    bRequiresUnopenedGlass: bool,
    HandCountDrawDecay: f32,
    RandomDrawRate: i32,
    RankRequiredAlcoholMode: String,
    RankRequiredAlcohol: [i32; 4],
    ForceMoveToSelectGlass: bool,
    ProcPercent: [i32; 4],
    PrimaryValue: [i32; 4],
    SecondaryValue: [i32; 4],
}

fn write_tricks(
    decoded: &BTreeMap<String, Value>,
    en_names: &EnNameIndex,
    out: &Path,
) -> Result<()> {
    let mut tricks = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/SkillItem/DA_SkillItemV2_") {
            continue;
        }
        let raw_props = root_props(pkg)?;
        let skill_id = req_i32(raw_props, "SkillItemID")?;
        if !(1..=10).contains(&skill_id) {
            continue;
        }
        let props = resolve_main_exports_only(pkg)?;

        let required_alcohol = opt_i32(&props, "RequiredAlcohol", 0);
        let mut rank_req = [required_alcohol; 4];
        for (i, v) in opt_array(&props, "RankRequiredAlcohol")
            .iter()
            .take(4)
            .enumerate()
        {
            rank_req[i] =
                v.as_i64()
                    .context("RankRequiredAlcohol entry must be integer")? as i32;
        }
        let rank_mode = opt_enum_str(&props, "RankRequiredAlcoholMode", "Fixed")?;

        let active_data = opt_array(&props, "SkillDataMap")
            .first()
            .and_then(|e| e.get("value"))
            .and_then(Value::as_object)
            .with_context(|| format!("trick {skill_id} missing SkillDataMap[0].value"))?;
        let force_move = opt_bool(active_data, "bForceMoveToSelectGlass", false);

        let mut proc_percent = [0i32; 4];
        let mut primary_value = [0i32; 4];
        let mut secondary_value = [0i32; 4];

        for rank_entry in opt_array(active_data, "RankDataMap") {
            let rank_obj = rank_entry
                .as_object()
                .context("RankDataMap entry must be object")?;
            let r = rank_obj
                .get("key")
                .and_then(Value::as_u64)
                .context("RankDataMap entry missing integer key")? as usize;
            if r >= 4 {
                continue;
            }
            let Some(rank_val) = rank_obj.get("value").and_then(Value::as_object) else {
                continue;
            };
            for eff in opt_array(rank_val, "SkillEffects") {
                let Some(eff_obj) = eff.as_object() else {
                    continue;
                };
                let cls_full = eff_obj
                    .get("class")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let cls = cls_full.rsplit('/').next().unwrap_or(cls_full);
                let Some(ep) = eff_obj.get("properties").and_then(Value::as_object) else {
                    continue;
                };
                match (skill_id, cls) {
                    (1, "BP_SkillEffect_SelectGlass_CheckGlassAlcohol") => {
                        // Upstream UE5 asset property literally uses "RandomAdditionlalChance".
                        proc_percent[r] = opt_i32(ep, "RandomAdditionlalChance", 0);
                    }
                    (2, "BP_SkillEffect_ReduceAlcoholResultRandom") => {
                        proc_percent[r] = opt_i32(ep, "RandomPercent", 0);
                    }
                    (3, "BP_SkillEffect_AddAlcoholToPlayer") => {
                        primary_value[r] = opt_i32(ep, "Value", 0);
                    }
                    (3, "BP_SkillEffect_AddAlcoholMax") => {
                        secondary_value[r] = opt_i32(ep, "Value", 0);
                    }
                    (4, "BP_SkillEffect_SelectGlass_MultiplyAlcohol") => {
                        primary_value[r] = opt_i32(ep, "Multiply", 2);
                    }
                    (5, "BP_SkillEffect_SelectGlassTwice_Fam") => {
                        proc_percent[r] = req_i32(ep, "RandomPercent").with_context(|| {
                            format!("missing RandomPercent for Bell of Confusion rank {r}")
                        })?;
                    }
                    (6, "BP_SkillEffect_AddDrawCard") => {
                        proc_percent[r] = opt_i32(ep, "RandomPercent", 0);
                        secondary_value[r] =
                            opt_array(ep, "Additional Skill Item Data Assets").len() as i32;
                    }
                    (9, "BP_SkillEffect_ClearCards") => {
                        secondary_value[r] = opt_array(ep, "ReplacementSkillItems").len() as i32;
                    }
                    (10, "BP_SkillEffect_AddDrawCard") => {
                        proc_percent[r] = opt_i32(ep, "RandomPercent", 0);
                        secondary_value[r] =
                            opt_array(ep, "Additional Skill Item Data Assets").len() as i32;
                    }
                    _ => {}
                }
            }
        }

        tricks.push(CleanTrick {
            SkillItemID: skill_id,
            Name: lookup_en_name(raw_props, "ItemName", en_names),
            bIsEnabled: opt_bool(&props, "bIsEnabled", true),
            bIsSpecial: opt_bool(&props, "bIsSpecial", false),
            bRequiresUnopenedGlass: opt_bool(&props, "bRequiresUnopenedGlass", false),
            HandCountDrawDecay: opt_f32(&props, "HandCountDrawDecay", 1.0),
            RandomDrawRate: opt_i32(&props, "RandomDrawRate", 0),
            RankRequiredAlcoholMode: rank_mode,
            RankRequiredAlcohol: rank_req,
            ForceMoveToSelectGlass: force_move,
            ProcPercent: proc_percent,
            PrimaryValue: primary_value,
            SecondaryValue: secondary_value,
        });
    }
    tricks.sort_by_key(|t| t.SkillItemID);
    write_json(out, &TricksFile { tricks })
}

#[derive(Serialize)]
struct FamAiFile {
    fam_skills: Vec<CleanFamSkill>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanFamSkill {
    SkillItemID: i32,
    Name: String,
    bIsEnabled: bool,
    RequiredFamAlcoholPercent: i32,
    RequiredUnlockedSpecialDrinkCount: i32,
    RequiredUnlockedDrinkIDs: Vec<i32>,
}

fn write_fam_ai(
    decoded: &BTreeMap<String, Value>,
    en_names: &EnNameIndex,
    out: &Path,
) -> Result<()> {
    let mut fam_skills = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/SkillItem/FamSkill/DA_FamSkillItem_0") {
            continue;
        }
        let props = root_props(pkg)?;
        fam_skills.push(CleanFamSkill {
            SkillItemID: req_i32(props, "SkillItemID")?,
            Name: lookup_en_name(props, "ItemName", en_names),
            bIsEnabled: opt_bool(props, "bIsEnabled", true),
            RequiredFamAlcoholPercent: opt_i32(props, "RequiredFamAlcoholPercent", 0),
            RequiredUnlockedSpecialDrinkCount: opt_i32(
                props,
                "RequiredUnlockedSpecialDrinkCount",
                0,
            ),
            RequiredUnlockedDrinkIDs: parse_id_list(props, "RequiredUnlockedDrinks")?,
        });
    }
    fam_skills.sort_by_key(|s| s.SkillItemID);
    write_json(out, &FamAiFile { fam_skills })
}

#[derive(Serialize)]
struct SoulsFile {
    souls: Vec<CleanSoul>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanSoul {
    SoulID: String,
    Name: String,
    Category: String,
    AppearOn: String,
    DrawSeriesID: Option<String>,
    DrawWeight: i32,
    RequiredCoin: i32,
    bIsEnabled: bool,
    HasGrantKeyItems: bool,
    RequiredSoulIDs: Vec<String>,
    RequiredUnlockedSpecialDrinkCount: i32,
    UnlockDrinkIDs: Vec<i32>,
    RankUpSkillIDs: Vec<i32>,
    RankUpTo: u8,
    PassiveAlcoholMaxBonus: i32,
    PassiveHandLimitBonus: i32,
    PassiveFreeChangeCountBonus: i32,
    NextDrawCandidates: Vec<CleanSkillWeight>,
    NextDrawCount: usize,
    NextRequiredAlcoholOffset: i32,
    NextAlcoholMaxBonus: i32,
    NextCoinMultiplier: f32,
    NextFreeChangeCountBonus: i32,
    NextDrinkBoosts: Vec<CleanDrinkBoost>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct CleanDrinkBoost {
    DrinkID: i32,
    RateMultiplier: f32,
}

fn write_souls(
    decoded: &BTreeMap<String, Value>,
    en_names: &EnNameIndex,
    out: &Path,
) -> Result<()> {
    let mut souls = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/Soul/DA_Soul_") {
            continue;
        }
        let props = root_props(pkg)?;
        let soul_id = props
            .get("SoulID")
            .and_then(Value::as_str)
            .context("DA_Soul missing SoulID")?
            .to_string();
        let looked_up = lookup_en_name(props, "SoulName", en_names);
        let name = if looked_up.is_empty() {
            soul_id.clone()
        } else {
            looked_up
        };

        // Verified CDO defaults from BCS_SoulDataAsset constructor (0x144d11fa0; Common=1 at 0x144d11fcb).
        let category = opt_enum_str(props, "Category", "Common")?;
        let appear_on = opt_enum_str(props, "AppearOn", "Win")?;
        let draw_series_id = props
            .get("DrawSeriesID")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        let appear_cond = props.get("AppearCondition").and_then(Value::as_object);
        let required_soul_ids = appear_cond
            .map(|c| {
                opt_array(c, "RequiredSoulIDs")
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(ToOwned::to_owned)
                            .context("RequiredSoulIDs entry must be string")
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        let required_unlocked_special = appear_cond
            .map(|c| opt_i32(c, "RequiredUnlockedSpecialDrinkCount", 0))
            .unwrap_or(0);

        let acq = props.get("AcquireEffect").and_then(Value::as_object);
        let has_grant_key_items = acq.is_some_and(|a| !opt_array(a, "GrantKeyItems").is_empty());
        let unlock_drink_ids = acq
            .map(|a| parse_id_list(a, "UnlockDrinks"))
            .transpose()?
            .unwrap_or_default();
        let rank_up_skill_ids = acq
            .map(|a| parse_id_list(a, "RankUpSkillItems"))
            .transpose()?
            .unwrap_or_default();
        let rank_up_to = acq
            .map(|a| opt_i32(a, "RankUpTo", 0).clamp(0, 3) as u8)
            .unwrap_or(0);

        let pas = props.get("PassiveEffect").and_then(Value::as_object);
        let passive_alc = pas.map(|p| opt_i32(p, "AlcoholMaxBonus", 0)).unwrap_or(0);
        let passive_hand = pas.map(|p| opt_i32(p, "HandLimitBonus", 0)).unwrap_or(0);
        let passive_free = pas
            .map(|p| opt_i32(p, "FreeChangeCountBonus", 0))
            .unwrap_or(0);

        let nxt = props.get("NextRoundEffect").and_then(Value::as_object);
        let next_draw_candidates = nxt
            .map(|n| {
                opt_array(n, "DrawSkillItemCandidates")
                    .iter()
                    .map(|entry| {
                        let obj = entry.as_object().context("DrawSkillItemCandidates entry")?;
                        let skill_ref = obj
                            .get("SkillItem")
                            .and_then(Value::as_str)
                            .context("DrawSkillItemCandidates missing SkillItem")?;
                        Ok(CleanSkillWeight {
                            SkillID: parse_trailing_int(skill_ref)?,
                            Weight: opt_i32(obj, "Weight", 1),
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        let next_draw_count = nxt
            .map(|n| opt_usize(n, "DrawSkillItemCount", 0))
            .unwrap_or(0);
        let next_req_alc_offset = nxt
            .map(|n| opt_i32(n, "RequiredAlcoholOffset", 0))
            .unwrap_or(0);
        let next_alc_bonus = nxt.map(|n| opt_i32(n, "AlcoholMaxBonus", 0)).unwrap_or(0);
        let next_coin_mult = nxt
            .map(|n| opt_f32(n, "CoinGainedMultiplier", 1.0))
            .unwrap_or(1.0);
        let next_free_change = nxt
            .map(|n| opt_i32(n, "FreeChangeCountBonus", 0))
            .unwrap_or(0);
        let next_drink_boosts = nxt
            .map(|n| {
                opt_array(n, "SpecialDrinkRateBoosts")
                    .iter()
                    .map(|entry| {
                        let obj = entry.as_object().context("SpecialDrinkRateBoosts entry")?;
                        let drink_ref = obj
                            .get("Drink")
                            .and_then(Value::as_str)
                            .context("SpecialDrinkRateBoosts missing Drink")?;
                        let rate = obj
                            .get("RateMultiplier")
                            .and_then(Value::as_f64)
                            .context("SpecialDrinkRateBoosts missing RateMultiplier")?
                            as f32;
                        Ok(CleanDrinkBoost {
                            DrinkID: parse_trailing_int(drink_ref)?,
                            RateMultiplier: rate,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();

        souls.push(CleanSoul {
            SoulID: soul_id,
            Name: name,
            Category: category,
            AppearOn: appear_on,
            DrawSeriesID: draw_series_id,
            DrawWeight: opt_i32(props, "DrawWeight", 1),
            RequiredCoin: opt_i32(props, "RequiredCoin", 0),
            bIsEnabled: opt_bool(props, "bIsEnabled", true),
            HasGrantKeyItems: has_grant_key_items,
            RequiredSoulIDs: required_soul_ids,
            RequiredUnlockedSpecialDrinkCount: required_unlocked_special,
            UnlockDrinkIDs: unlock_drink_ids,
            RankUpSkillIDs: rank_up_skill_ids,
            RankUpTo: rank_up_to,
            PassiveAlcoholMaxBonus: passive_alc,
            PassiveHandLimitBonus: passive_hand,
            PassiveFreeChangeCountBonus: passive_free,
            NextDrawCandidates: next_draw_candidates,
            NextDrawCount: next_draw_count,
            NextRequiredAlcoholOffset: next_req_alc_offset,
            NextAlcoholMaxBonus: next_alc_bonus,
            NextCoinMultiplier: next_coin_mult,
            NextFreeChangeCountBonus: next_free_change,
            NextDrinkBoosts: next_drink_boosts,
        });
    }
    souls.sort_by(|a, b| a.SoulID.cmp(&b.SoulID));
    write_json(out, &SoulsFile { souls })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn opt_enum_str_fails_closed_on_non_string_values() {
        let mut map = Map::new();
        assert_eq!(opt_enum_str(&map, "Mode", "Fixed").unwrap(), "Fixed");
        map.insert("Mode".into(), Value::Null);
        assert_eq!(opt_enum_str(&map, "Mode", "Fixed").unwrap(), "Fixed");
        map.insert("Mode".into(), json!("EBCS_Mode::OffsetFromAlcoholMax"));
        assert_eq!(
            opt_enum_str(&map, "Mode", "Fixed").unwrap(),
            "OffsetFromAlcoholMax"
        );
        map.insert("Mode".into(), json!(1));
        assert!(opt_enum_str(&map, "Mode", "Fixed").is_err());
    }

    #[test]
    fn parse_hard_modifiers_uses_omitted_defaults_only_when_absent() {
        let omitted = Map::new();
        let parsed = parse_hard_modifiers(&omitted).expect("omitted HardModifiers defaults");
        assert_eq!(parsed.fam_alcohol_max_multiplier, 1.0);
        assert!(parsed.fam_skill_combo_weight_multipliers.is_empty());
        assert!(parsed.fam_skill_weight_multipliers.is_empty());
        assert!(parsed.fam_skills_ignoring_fam_alcohol_condition.is_empty());

        let mut empty_hard = Map::new();
        empty_hard.insert("HardModifiers".into(), json!({}));
        let parsed_empty =
            parse_hard_modifiers(&empty_hard).expect("empty HardModifiers fields default");
        assert_eq!(parsed_empty.fam_alcohol_max_multiplier, 1.0);
        assert!(parsed_empty.fam_skill_combo_weight_multipliers.is_empty());
        assert!(parsed_empty.fam_skill_weight_multipliers.is_empty());
        assert!(
            parsed_empty
                .fam_skills_ignoring_fam_alcohol_condition
                .is_empty()
        );

        let mut omitted_mult = Map::new();
        omitted_mult.insert(
            "HardModifiers".into(),
            json!({
                "FamSkillComboWeightMultipliers": [
                    { "SkillItem": "DA_SkillItem_6.DA_SkillItem_6" }
                ]
            }),
        );
        let parsed_mult = parse_hard_modifiers(&omitted_mult).expect("omitted Multiplier defaults");
        assert_eq!(parsed_mult.fam_skill_combo_weight_multipliers.len(), 1);
        assert_eq!(
            parsed_mult.fam_skill_combo_weight_multipliers[0].Multiplier,
            1.0
        );
    }

    #[test]
    fn parse_hard_modifiers_fails_closed_on_null_or_wrong_json_types() {
        for bad_hard in [Value::Null, json!(42), json!([])] {
            let mut mgr = Map::new();
            mgr.insert("HardModifiers".into(), bad_hard);
            assert!(parse_hard_modifiers(&mgr).is_err());
        }

        for bad_alc in [Value::Null, json!("1.5"), json!(0.0), json!(-1.0)] {
            let mut mgr = Map::new();
            mgr.insert(
                "HardModifiers".into(),
                json!({ "FamAlcoholMaxMultiplier": bad_alc }),
            );
            assert!(parse_hard_modifiers(&mgr).is_err());
        }

        for key in [
            "FamSkillComboWeightMultipliers",
            "FamSkillWeightMultipliers",
            "FamSkillsIgnoringFamAlcoholCondition",
        ] {
            for bad_arr in [Value::Null, json!(123), json!({})] {
                let mut hard = Map::new();
                hard.insert(key.into(), bad_arr);
                let mut mgr = Map::new();
                mgr.insert("HardModifiers".into(), Value::Object(hard));
                assert!(parse_hard_modifiers(&mgr).is_err(), "{key}");
            }
        }

        for bad_elem in [Value::Null, json!(6)] {
            let mut mgr = Map::new();
            mgr.insert(
                "HardModifiers".into(),
                json!({ "FamSkillsIgnoringFamAlcoholCondition": [bad_elem] }),
            );
            assert!(parse_hard_modifiers(&mgr).is_err());
        }

        for key in [
            "FamSkillComboWeightMultipliers",
            "FamSkillWeightMultipliers",
        ] {
            for bad_mult in [
                json!(f32::NAN),
                json!(f32::INFINITY),
                Value::Null,
                json!("2.0"),
                json!(-0.5),
            ] {
                let mut hard = Map::new();
                hard.insert(
                    key.into(),
                    json!([{
                        "SkillItem": "DA_SkillItem_6.DA_SkillItem_6",
                        "Multiplier": bad_mult,
                    }]),
                );
                let mut mgr = Map::new();
                mgr.insert("HardModifiers".into(), Value::Object(hard));
                assert!(parse_hard_modifiers(&mgr).is_err(), "{key}: {bad_mult}");
            }
        }
    }
}
