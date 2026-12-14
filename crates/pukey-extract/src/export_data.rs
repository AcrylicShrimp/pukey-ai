use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

type LocIndex = HashMap<String, HashMap<String, Value>>;

/// Transforms decoded UE5 gameplay and localization assets into clean, self-contained `data/*.json` tables.
pub fn write_game_data(decoded_by_path: &BTreeMap<String, Value>, data_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(data_dir)?;
    let loc = build_loc_index(decoded_by_path);

    write_main_game_rule(decoded_by_path, &loc, &data_dir.join("main_game_rule.json"))?;
    write_drinks(decoded_by_path, &loc, &data_dir.join("drinks.json"))?;
    write_decks(decoded_by_path, &loc, &data_dir.join("decks.json"))?;
    write_tricks(decoded_by_path, &loc, &data_dir.join("tricks.json"))?;
    write_fam_ai(decoded_by_path, &loc, &data_dir.join("fam_ai.json"))?;
    write_souls(decoded_by_path, &loc, &data_dir.join("souls.json"))?;
    Ok(())
}

fn build_loc_index(decoded_by_path: &BTreeMap<String, Value>) -> LocIndex {
    let mut index = LocIndex::new();
    for (rel, pkg) in decoded_by_path {
        if !rel.starts_with("Bacchus/Text/DA_LocalizeTextData_") {
            continue;
        }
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
        let find_lang = |code: &str| langs.iter().position(|v| v.as_str() == Some(code));
        let (ja_i, en_i, ko_i) = (find_lang("ja"), find_lang("en"), find_lang("ko"));

        let mut rows = HashMap::new();
        if let Some(entries) = props.get("LocalizeTexts").and_then(Value::as_array) {
            for entry in entries {
                let Some(key) = entry.get("Key").and_then(Value::as_str) else {
                    continue;
                };
                let Some(texts) = entry.get("Texts").and_then(Value::as_array) else {
                    continue;
                };
                let pick = |idx: Option<usize>| -> String {
                    idx.and_then(|i| texts.get(i))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string()
                };
                rows.insert(
                    key.to_string(),
                    json!({
                        "ja": pick(ja_i),
                        "en": pick(en_i),
                        "ko": pick(ko_i),
                    }),
                );
            }
        }
        index.insert(table_name, rows);
    }
    index
}

fn clean_asset_ref(s: &str) -> String {
    let no_idx = s.split('#').next().unwrap_or(s);
    if !no_idx.starts_with("/Game/") {
        return no_idx.to_string();
    }
    if let Some((pkg, obj)) = no_idx.rsplit_once('.')
        && pkg.rsplit('/').next() == Some(obj)
    {
        return pkg.to_string();
    }
    no_idx.to_string()
}

fn resolve_value(
    val: &Value,
    exports_by_name: &HashMap<&str, &Value>,
    loc: &LocIndex,
    depth: usize,
) -> Value {
    match val {
        Value::String(s) => {
            if let Some(exp_name) = s.strip_prefix("export:")
                && depth < 8
                && let Some(exp) = exports_by_name.get(exp_name)
            {
                let name = exp.get("name").and_then(Value::as_str).unwrap_or(exp_name);
                let class = exp
                    .get("class")
                    .and_then(Value::as_str)
                    .map(clean_asset_ref)
                    .unwrap_or_default();
                let props = exp.get("properties").cloned().unwrap_or_else(|| json!({}));
                return json!({
                    "name": name,
                    "class": class,
                    "properties": resolve_value(&props, exports_by_name, loc, depth + 1),
                });
            }
            Value::String(clean_asset_ref(s))
        }
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| resolve_value(v, exports_by_name, loc, depth))
                .collect(),
        ),
        Value::Object(map) => {
            if map.get("type").and_then(Value::as_str) == Some("string_table") {
                let table = map.get("table").and_then(Value::as_str).unwrap_or("");
                let key = map.get("key").and_then(Value::as_str).unwrap_or("");
                if let Some(entry) = loc.get(table).and_then(|t| t.get(key)) {
                    let mut out = entry.as_object().cloned().unwrap_or_default();
                    out.insert("table".into(), Value::String(table.to_string()));
                    out.insert("key".into(), Value::String(key.to_string()));
                    return Value::Object(out);
                }
            }
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), resolve_value(v, exports_by_name, loc, depth));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn resolve_main_asset(pkg: &Value, loc: &LocIndex) -> Result<Map<String, Value>> {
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
        .cloned()
        .unwrap_or_else(|| json!({}));
    let resolved = resolve_value(&props, &by_name, loc, 0);
    Ok(resolved.as_object().cloned().unwrap_or_default())
}

fn require_asset<'a>(decoded: &'a BTreeMap<String, Value>, rel: &str) -> Result<&'a Value> {
    decoded
        .get(rel)
        .with_context(|| format!("missing decoded asset: {rel}"))
}

fn set_default(map: &mut Map<String, Value>, key: &str, default: Value) {
    if !map.contains_key(key) {
        map.insert(key.to_string(), default);
    }
}

fn write_json(path: &Path, val: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(val)?;
    bytes.push(b'\n');
    std::fs::write(path, bytes)?;
    Ok(())
}

fn write_main_game_rule(
    decoded: &BTreeMap<String, Value>,
    loc: &LocIndex,
    out: &Path,
) -> Result<()> {
    let mut mgr = resolve_main_asset(
        require_asset(decoded, "Bacchus/Gameplay/MainGame/DA_MainGameRule.uasset")?,
        loc,
    )?;
    // Apply verified C++ CDO defaults from BCS_MainGameRuleDataAsset constructor (0x144de7ff0).
    for (k, v) in [
        ("InitialCoins", json!(100)),
        ("ChallengeInitialCoins", json!(300)),
        ("MaxCoins", json!(999)),
        ("HandDiscardCoinPerCard", json!(20)),
        ("OverkillAlcoholMargin", json!(10)),
        ("OverkillCoinPerAlcohol", json!(5)),
        ("InitialAlcoholMax", json!(10)),
        ("MaxAlcoholMax", json!(99)),
        ("InitialCurrentSkillItemCount", json!(3)),
        ("SpecialDrinkRatePerKind", json!(10)),
        ("WeakSpecialDrinkWeight", json!(50)),
        ("StrongSpecialDrinkWeight", json!(50)),
        ("BaseDrinkMinRate", json!(60)),
        ("FamRuleGaugeMax", json!(3)),
        ("MaxSearchAvailableCount", json!(5)),
        ("SearchAvailableCountDenominator", json!(3)),
        ("RabbitAppearChance", json!(0.3)),
        ("CoinRabbitChance", json!(0.5)),
        ("ChallengeUnlockEndingID", json!(10)),
        ("TripDeathChance", json!(0.5)),
        ("TripDeathChanceAfterAchieved", json!(0.1)),
        ("TripDeathEndingID", json!(5)),
        ("FamRoomRetreatMinGameLevel", json!(3)),
        ("OneNightEndingCount", json!(3)),
        (
            "AlcoholUpdateEffectDuration",
            json!({ "Min": 0.5, "Max": 1.0 }),
        ),
        (
            "AlcoholUpdateEffectChangeAmountRange",
            json!({ "Min": 1, "Max": 5 }),
        ),
    ] {
        set_default(&mut mgr, k, v);
    }
    if let Some(Value::Object(hm)) = mgr.get_mut("HardModifiers") {
        for (k, v) in [
            ("FamSkillWeightMultipliers", json!([])),
            ("SpecialDrinkRateMultiplier", json!(1.0)),
            ("DrinkRerollCostMultiplier", json!(1.0)),
            ("FamRuleChangeCostMultiplier", json!(1.0)),
            ("TrickUseCoinCostMultiplier", json!(1.0)),
            ("SoulCostMultiplier", json!(1.0)),
            ("XPMultiplier", json!(1.0)),
            ("FamAlcoholMaxMultiplier", json!(1.0)),
        ] {
            set_default(hm, k, v);
        }
    }

    let mut player_init = resolve_main_asset(
        require_asset(
            decoded,
            "Bacchus/Gameplay/Character/Player/Data_Initialize_Player.uasset",
        )?,
        loc,
    )?;
    set_default(&mut player_init, "AlcoholMax", json!(10));
    set_default(&mut player_init, "LevelUpThreshold", json!(3));

    let mut fam_init = resolve_main_asset(
        require_asset(
            decoded,
            "Bacchus/Gameplay/Character/Fam/Data_Initialize_Fam.uasset",
        )?,
        loc,
    )?;
    set_default(&mut fam_init, "AlcoholMax", json!(10));
    set_default(&mut fam_init, "LevelUpThreshold", json!(3));

    let dt_pkg = require_asset(
        decoded,
        "Bacchus/Gameplay/MainGame/DT_PlayerLevelStatus.uasset",
    )?;
    let rows_obj = dt_pkg
        .pointer("/exports/0/extra/rows")
        .and_then(Value::as_object)
        .context("DT_PlayerLevelStatus missing rows")?;
    let mut levels: Vec<(i32, Map<String, Value>)> = rows_obj
        .iter()
        .filter_map(|(k, v)| {
            let lvl = k.parse::<i32>().ok()?;
            let mut row = v.as_object()?.clone();
            row.insert("Level".into(), json!(lvl));
            Some((lvl, row))
        })
        .collect();
    levels.sort_by_key(|(lvl, _)| *lvl);
    let level_rows: Vec<Value> = levels.into_iter().map(|(_, r)| Value::Object(r)).collect();

    write_json(
        out,
        &json!({
            "main_game_rule": Value::Object(mgr),
            "player_init": Value::Object(player_init),
            "fam_init": Value::Object(fam_init),
            "player_level_status": level_rows,
        }),
    )
}

fn write_drinks(decoded: &BTreeMap<String, Value>, loc: &LocIndex, out: &Path) -> Result<()> {
    let mut drinks = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/Drink/DA_Drink_") {
            continue;
        }
        let mut props = resolve_main_asset(pkg, loc)?;
        for (k, v) in [
            ("bIsEnabled", json!(true)),
            ("bIsSpecial", json!(false)),
            ("bDrawOnlyByTransform", json!(false)),
            ("bIgnorePerGlassAlcoholEffects", json!(false)),
            ("bAlcoholFollowsBartender", json!(false)),
            ("Alcohol", json!(0)),
            ("TP", json!(0)),
        ] {
            set_default(&mut props, k, v);
        }
        props.insert(
            "AssetPath".into(),
            json!(format!("/Game/{}", rel.trim_end_matches(".uasset"))),
        );
        drinks.push(Value::Object(props));
    }
    drinks.sort_by_key(|d| d.get("DrinkID").and_then(Value::as_i64).unwrap_or(i64::MAX));
    write_json(out, &json!({ "drinks": drinks }))
}

fn write_decks(decoded: &BTreeMap<String, Value>, loc: &LocIndex, out: &Path) -> Result<()> {
    let mut deck_templates = Vec::new();
    let mut game_levels = Vec::new();
    for (rel, pkg) in decoded {
        if rel.starts_with("Bacchus/Gameplay/MainGame/Deck/DA_DeckTemplate") {
            let mut props = resolve_main_asset(pkg, loc)?;
            let name = Path::new(rel)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            props.insert("Name".into(), json!(name));
            deck_templates.push(Value::Object(props));
        } else if rel.starts_with("Bacchus/Gameplay/MainGame/Level/DA_GameLevel_") {
            let mut props = resolve_main_asset(pkg, loc)?;
            // Apply verified C++ CDO defaults from BCS_GameLevelDataAsset constructor (0x144de6a20).
            for (k, v) in [
                ("LevelIndex", json!(1)),
                ("RerollCostBase", json!(10)),
                ("VictoryCoinMultiplier", json!(2)),
                ("SoulDropCount", json!(3)),
                ("UniqueSoulDrawRate", json!(80)),
                ("FamSkillComboBaseChance", json!(0.0)),
                ("RandomFamSkillPairCostPercent", json!(70)),
                (
                    "ChallengeSkipOptions",
                    json!([
                        { "SkipCount": 5, "Cost": 400 },
                        { "SkipCount": 10, "Cost": 800 }
                    ]),
                ),
            ] {
                set_default(&mut props, k, v);
            }
            game_levels.push(Value::Object(props));
        }
    }
    deck_templates.sort_by(|a, b| {
        a.get("Name")
            .and_then(Value::as_str)
            .cmp(&b.get("Name").and_then(Value::as_str))
    });
    game_levels.sort_by_key(|l| {
        l.get("LevelIndex")
            .and_then(Value::as_i64)
            .unwrap_or(i64::MAX)
    });
    write_json(
        out,
        &json!({
            "deck_templates": deck_templates,
            "game_levels": game_levels,
        }),
    )
}

fn write_tricks(decoded: &BTreeMap<String, Value>, loc: &LocIndex, out: &Path) -> Result<()> {
    let mut tricks = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/SkillItem/DA_SkillItemV2_") {
            continue;
        }
        let mut props = resolve_main_asset(pkg, loc)?;
        for (k, v) in [
            ("bIsEnabled", json!(true)),
            ("bIsSpecial", json!(false)),
            ("DescriptionImageScale", json!(1.0)),
            ("RandomDrawRate", json!(0)),
            ("HandCountDrawDecay", json!(1.0)),
            ("RequiredAlcohol", json!(0)),
            ("bRequiredAlcoholIsPercentage", json!(false)),
            (
                "RankRequiredAlcoholMode",
                json!("EBCS_RankRequiredAlcoholMode::Fixed"),
            ),
            ("bCanSelect", json!(true)),
            ("bRequiresUnopenedGlass", json!(false)),
            ("bAutoRemove", json!(false)),
            ("AutoRemoveRemainTurn", json!(-1)),
        ] {
            set_default(&mut props, k, v);
        }
        props.insert(
            "AssetPath".into(),
            json!(format!("/Game/{}", rel.trim_end_matches(".uasset"))),
        );
        tricks.push(Value::Object(props));
    }
    tricks.sort_by_key(|t| {
        t.get("SkillItemID")
            .and_then(Value::as_i64)
            .unwrap_or(i64::MAX)
    });
    write_json(out, &json!({ "tricks": tricks }))
}

fn write_fam_ai(decoded: &BTreeMap<String, Value>, loc: &LocIndex, out: &Path) -> Result<()> {
    let mut algo = resolve_main_asset(
        require_asset(
            decoded,
            "Bacchus/Gameplay/Character/Fam/DA_Fam_SelectGrassAlgorithm.uasset",
        )?,
        loc,
    )?;
    // Apply verified C++ CDO defaults from BCS_BartenderSelectGlassAlgorithmDataAsset (0x144cc9450).
    for (k, v) in [
        ("AmarettoPickChance", json!(1.0)),
        ("CenterGlassLowDegreePickChance", json!(0.5)),
        ("CenterGlassDegreeThreshold", json!(1)),
        ("PlayerIntoxicationThreshold", json!(3)),
        ("FamLimitMargin", json!(5)),
        ("FamLimitPercentThreshold", json!(0.2)),
    ] {
        set_default(&mut algo, k, v);
    }

    let mut fam_skills = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/SkillItem/FamSkill/DA_FamSkillItem_0") {
            continue;
        }
        let mut props = resolve_main_asset(pkg, loc)?;
        for (k, v) in [
            ("bIsEnabled", json!(true)),
            ("RequiredUnlockedSpecialDrinkCount", json!(0)),
            ("RequiredFamAlcoholPercent", json!(0)),
            ("CutInCategory", json!("EBCS_FamTrickCategory::None")),
        ] {
            set_default(&mut props, k, v);
        }
        props.insert(
            "AssetPath".into(),
            json!(format!("/Game/{}", rel.trim_end_matches(".uasset"))),
        );
        fam_skills.push(Value::Object(props));
    }
    fam_skills.sort_by_key(|s| {
        s.get("SkillItemID")
            .and_then(Value::as_i64)
            .unwrap_or(i64::MAX)
    });

    write_json(
        out,
        &json!({
            "select_glass_algorithm": Value::Object(algo),
            "fam_skills": fam_skills,
        }),
    )
}

fn write_souls(decoded: &BTreeMap<String, Value>, loc: &LocIndex, out: &Path) -> Result<()> {
    let mut souls = Vec::new();
    for (rel, pkg) in decoded {
        if !rel.starts_with("Bacchus/Gameplay/MainGame/Soul/DA_Soul_") {
            continue;
        }
        let mut props = resolve_main_asset(pkg, loc)?;
        // Verified CDO defaults from BCS_SoulDataAsset constructor (0x144d122f0).
        for (k, v) in [
            ("bIsEnabled", json!(true)),
            ("Category", json!("EBCS_SoulCategory::Common")),
            ("RequiredCoin", json!(0)),
            ("DrawWeight", json!(1)),
            ("AppearOn", json!("EBCS_SoulSearchResult::Win")),
            ("bGuaranteedWhenAvailable", json!(false)),
        ] {
            set_default(&mut props, k, v);
        }
        props.insert(
            "AssetPath".into(),
            json!(format!("/Game/{}", rel.trim_end_matches(".uasset"))),
        );
        souls.push(Value::Object(props));
    }
    souls.sort_by(|a, b| {
        a.get("SoulID")
            .and_then(Value::as_str)
            .cmp(&b.get("SoulID").and_then(Value::as_str))
    });
    write_json(out, &json!({ "souls": souls }))
}
