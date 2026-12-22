mod export_data;
mod iostore;
mod pe_reflection;
mod zen;

use crate::iostore::{GlobalScriptObjects, IoStoreArchive};
use crate::zen::{BlueprintCache, ZenPackage};
use anyhow::Result;
use clap::Parser;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "pukey-extract")]
#[command(about = "Extract clean numeric game balance tables from bin/ into data/")]
struct Cli {
    #[arg(
        long,
        default_value = "bin/PUKEY_GODDESS_SHOT_TRICK/PUKEY_GODDESS_SHOT_TRICK/Content/Paks"
    )]
    paks_dir: PathBuf,
    #[arg(
        long,
        default_value = "bin/PUKEY_GODDESS_SHOT_TRICK/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe"
    )]
    exe: PathBuf,
    #[arg(long, default_value = "data")]
    data_dir: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    export_all_data(&cli.paks_dir, &cli.exe, &cli.data_dir)
}

fn is_target_asset(rel: &str) -> bool {
    if !rel.ends_with(".uasset") {
        return false;
    }
    if matches!(
        rel,
        "Bacchus/Gameplay/MainGame/DA_MainGameRule.uasset"
            | "Bacchus/Gameplay/MainGame/DT_PlayerLevelStatus.uasset"
            | "Bacchus/Text/DA_LocalizeTextData_Drink.uasset"
            | "Bacchus/Text/DA_LocalizeTextData_FamRule.uasset"
            | "Bacchus/Text/DA_LocalizeTextData_SoulsSkill.uasset"
            | "Bacchus/Text/DA_LocalizeTextData_Trick.uasset"
    ) {
        return true;
    }
    if rel.starts_with("Bacchus/Gameplay/MainGame/Drink/DA_Drink_")
        || rel.starts_with("Bacchus/Gameplay/MainGame/Level/DA_GameLevel_")
        || rel.starts_with("Bacchus/Gameplay/MainGame/SkillItem/FamSkill/DA_FamSkillItem_0")
        || rel.starts_with("Bacchus/Gameplay/MainGame/Soul/DA_Soul_")
    {
        return true;
    }
    if let Some(stem) = rel
        .strip_prefix("Bacchus/Gameplay/MainGame/SkillItem/DA_SkillItemV2_")
        .and_then(|s| s.strip_suffix(".uasset"))
    {
        return stem.parse::<i32>().is_ok_and(|id| (1..=10).contains(&id));
    }
    false
}

fn export_all_data(paks_dir: &Path, exe: &Path, data_dir: &Path) -> Result<()> {
    let schema = pe_reflection::extract_schema(exe)?;
    let globals = GlobalScriptObjects::load(&paks_dir.join("global.ucas"))?;
    let mut archive = IoStoreArchive::open(
        &paks_dir.join("PUKEY_GODDESS_SHOT_TRICK-Windows.utoc"),
        &paks_dir.join("PUKEY_GODDESS_SHOT_TRICK-Windows.ucas"),
    )?;

    let mut decoded_by_path: BTreeMap<String, Value> = BTreeMap::new();
    let targets: Vec<(String, String)> = archive
        .files
        .keys()
        .filter_map(|p| {
            let rel = p.strip_prefix("PUKEY_GODDESS_SHOT_TRICK/Content/")?;
            is_target_asset(rel).then(|| (p.clone(), rel.to_string()))
        })
        .collect();

    let mut bp_cache = BlueprintCache::new();
    for (path, rel) in &targets {
        let raw = archive.read_asset(path)?;
        let pkg = ZenPackage::parse(raw)?;
        let decoded = pkg.decode_package(&schema, &globals, &mut bp_cache, &mut archive)?;
        decoded_by_path.insert(rel.clone(), decoded);
    }

    export_data::write_game_data(&decoded_by_path, data_dir)?;
    println!(
        "Exported {} packages -> {}",
        targets.len(),
        data_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("canonicalize repo root")
    }

    fn read_json(path: &Path) -> Value {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
    }

    #[test]
    fn data_json_tables_are_valid() {
        let root = repo_root();
        let data = root.join("data");

        let drinks = read_json(&data.join("drinks.json"));
        assert_eq!(drinks["drinks"].as_array().map(Vec::len), Some(12));
        export_data::validate_clean_json(&drinks, "drinks.json").expect("clean drinks.json");

        let decks = read_json(&data.join("decks.json"));
        assert!(decks.get("deck_templates").is_none());
        let levels = decks["game_levels"].as_array().expect("game_levels array");
        assert_eq!(levels.len(), 5);
        assert_eq!(levels[4]["LevelIndex"], json!(5));
        assert_eq!(levels[4]["Rounds"].as_array().map(Vec::len), Some(99));
        export_data::validate_clean_json(&decks, "decks.json").expect("clean decks.json");

        let rule = read_json(&data.join("main_game_rule.json"));
        assert_eq!(
            rule["player_level_status"].as_array().map(Vec::len),
            Some(20)
        );
        assert_eq!(rule["main_game_rule"]["InitialAlcoholMax"], json!(14));
        assert_eq!(
            rule["main_game_rule"]["HardFamSkillComboWeightMultipliers"],
            json!([{"SkillID": 6, "Multiplier": 2.0}])
        );
        assert_eq!(
            rule["main_game_rule"]["HardFamSkillWeightMultipliers"],
            json!([])
        );
        assert_eq!(
            rule["main_game_rule"]["HardFamSkillsIgnoringFamAlcoholCondition"],
            json!([6])
        );
        assert_eq!(rule["main_game_rule"]["TripDeathChance"], json!(0.5));
        assert!(rule["main_game_rule"].get("SelfDestructUseCount").is_none());
        export_data::validate_clean_json(&rule, "main_game_rule.json")
            .expect("clean main_game_rule.json");

        let tricks = read_json(&data.join("tricks.json"));
        let tricks_arr = tricks["tricks"].as_array().expect("tricks array");
        assert_eq!(tricks_arr.len(), 10);
        let trick_ids: Vec<i64> = tricks_arr
            .iter()
            .map(|t| t["SkillItemID"].as_i64().unwrap())
            .collect();
        assert_eq!(trick_ids, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        export_data::validate_clean_json(&tricks, "tricks.json").expect("clean tricks.json");

        let fam = read_json(&data.join("fam_ai.json"));
        assert!(fam.get("select_glass_algorithm").is_none());
        assert_eq!(fam["fam_skills"].as_array().map(Vec::len), Some(19));
        export_data::validate_clean_json(&fam, "fam_ai.json").expect("clean fam_ai.json");

        let souls = read_json(&data.join("souls.json"));
        let souls_arr = souls["souls"].as_array().expect("souls array");
        assert_eq!(souls_arr.len(), 54);
        let common_count = souls_arr
            .iter()
            .filter(|s| s["Category"].as_str() == Some("Common"))
            .count();
        let special_count = souls_arr
            .iter()
            .filter(|s| s["Category"].as_str() == Some("Special"))
            .count();
        let unique_count = souls_arr
            .iter()
            .filter(|s| s["Category"].as_str() == Some("Unique"))
            .count();
        assert_eq!((common_count, special_count, unique_count), (11, 2, 41));
        export_data::validate_clean_json(&souls, "souls.json").expect("clean souls.json");
    }

    #[test]
    fn decode_main_game_rule_from_bin() {
        let root = repo_root();
        let paks_dir =
            root.join("bin/PUKEY_GODDESS_SHOT_TRICK/PUKEY_GODDESS_SHOT_TRICK/Content/Paks");
        let exe = root.join(
            "bin/PUKEY_GODDESS_SHOT_TRICK/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe",
        );
        if !paks_dir.exists() || !exe.exists() {
            return;
        }

        let schema = pe_reflection::extract_schema(&exe).expect("extract PE schema");
        let globals =
            GlobalScriptObjects::load(&paks_dir.join("global.ucas")).expect("load global.ucas");
        let mut archive = IoStoreArchive::open(
            &paks_dir.join("PUKEY_GODDESS_SHOT_TRICK-Windows.utoc"),
            &paks_dir.join("PUKEY_GODDESS_SHOT_TRICK-Windows.ucas"),
        )
        .expect("open IoStore archive");

        let path =
            "PUKEY_GODDESS_SHOT_TRICK/Content/Bacchus/Gameplay/MainGame/DA_MainGameRule.uasset";
        let raw = archive
            .read_asset(path)
            .expect("read DA_MainGameRule.uasset");
        let pkg = ZenPackage::parse(raw).expect("parse DA_MainGameRule");
        let mut bp_cache = BlueprintCache::new();
        let decoded = pkg
            .decode_package(&schema, &globals, &mut bp_cache, &mut archive)
            .expect("decode DA_MainGameRule");

        assert_eq!(
            decoded["exports"][0]["properties"]["InitialAlcoholMax"],
            json!(14)
        );
    }
}
