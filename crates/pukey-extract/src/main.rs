mod export_data;
mod iostore;
mod pe_reflection;
mod zen;

use crate::iostore::{GlobalScriptObjects, IoStoreArchive};
use crate::pe_reflection::ReflectionSchema;
use crate::zen::{BlueprintCache, ZenPackage};
use anyhow::Result;
use clap::Parser;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "pukey-extract")]
#[command(about = "Extract UE5.8 game data tables from bin/ into data/")]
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
    /// Optional directory to dump raw decoded assets and schema_bacchus.json for inspection.
    #[arg(long)]
    decoded_dir: Option<PathBuf>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    export_all_data(
        &cli.paks_dir,
        &cli.exe,
        &cli.data_dir,
        cli.decoded_dir.as_deref(),
    )
}

fn export_all_data(
    paks_dir: &Path,
    exe: &Path,
    data_dir: &Path,
    decoded_dir: Option<&Path>,
) -> Result<()> {
    let schema = pe_reflection::extract_schema(exe)?;
    if let Some(dir) = decoded_dir {
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join("schema_bacchus.json"),
            serde_json::to_vec_pretty(&filter_bacchus_schema(&schema))?,
        )?;
    }

    let globals = GlobalScriptObjects::load(&paks_dir.join("global.ucas"))?;
    let mut archive = IoStoreArchive::open(
        &paks_dir.join("PUKEY_GODDESS_SHOT_TRICK-Windows.utoc"),
        &paks_dir.join("PUKEY_GODDESS_SHOT_TRICK-Windows.ucas"),
    )?;

    let mut decoded_by_path: BTreeMap<String, Value> = BTreeMap::new();
    let targets: Vec<String> = archive
        .files
        .keys()
        .filter(|p| {
            p.ends_with(".uasset")
                && (p.contains("Bacchus/Gameplay/")
                    || p.contains("Bacchus/Text/")
                    || p.contains("Bacchus/EventScript/Battle/")
                    || p.contains("Bacchus/EventScript/Trick/"))
        })
        .cloned()
        .collect();

    let mut bp_cache = BlueprintCache::new();
    for path in &targets {
        let raw = archive.read_asset(path)?;
        let pkg = ZenPackage::parse(raw)?;
        let decoded = pkg.decode_package(&schema, &globals, &mut bp_cache, &mut archive)?;
        let rel = path
            .strip_prefix("PUKEY_GODDESS_SHOT_TRICK/Content/")
            .unwrap_or(path);
        if let Some(dir) = decoded_dir {
            let dest = dir.join(rel).with_extension("json");
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&dest, serde_json::to_vec_pretty(&decoded)?)?;
        }
        decoded_by_path.insert(rel.to_string(), decoded);
    }

    export_data::write_game_data(&decoded_by_path, data_dir)?;
    match decoded_dir {
        Some(dir) => println!(
            "Exported {} packages -> {} (decoded -> {})",
            targets.len(),
            data_dir.display(),
            dir.display()
        ),
        None => println!(
            "Exported {} packages -> {}",
            targets.len(),
            data_dir.display()
        ),
    }
    Ok(())
}

fn filter_bacchus_schema(schema: &ReflectionSchema) -> Value {
    let classes: BTreeMap<_, _> = schema
        .classes
        .iter()
        .filter(|(_, c)| c.package == "/Script/Bacchus")
        .collect();
    let structs: BTreeMap<_, _> = schema
        .structs
        .iter()
        .filter(|(_, s)| s.package == "/Script/Bacchus")
        .collect();
    let enums: BTreeMap<_, _> = schema
        .enums
        .iter()
        .filter(|(_, e)| e.package == "/Script/Bacchus")
        .collect();
    let mut m = Map::new();
    m.insert("classes".into(), json!(classes));
    m.insert("structs".into(), json!(structs));
    m.insert("enums".into(), json!(enums));
    Value::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;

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

    fn assert_no_unresolved_exports_and_valid_locs(value: &Value, ctx: &str) {
        match value {
            Value::String(s) => {
                assert!(
                    !s.starts_with("export:"),
                    "unresolved export reference at {ctx}: {s}"
                );
            }
            Value::Array(arr) => {
                for (i, v) in arr.iter().enumerate() {
                    assert_no_unresolved_exports_and_valid_locs(v, &format!("{ctx}[{i}]"));
                }
            }
            Value::Object(map) => {
                if map.contains_key("ja") || map.contains_key("en") || map.contains_key("ko") {
                    for lang in ["ja", "en", "ko"] {
                        let txt = map
                            .get(lang)
                            .and_then(Value::as_str)
                            .unwrap_or_else(|| panic!("missing {lang} localization at {ctx}"));
                        assert!(!txt.is_empty(), "empty {lang} localization at {ctx}");
                    }
                }
                for (k, v) in map {
                    assert_no_unresolved_exports_and_valid_locs(v, &format!("{ctx}.{k}"));
                }
            }
            _ => {}
        }
    }

    #[test]
    fn data_json_tables_are_valid() {
        let root = repo_root();
        let data = root.join("data");

        let drinks = read_json(&data.join("drinks.json"));
        assert_eq!(drinks["drinks"].as_array().map(Vec::len), Some(12));
        assert_no_unresolved_exports_and_valid_locs(&drinks, "drinks.json");

        let decks = read_json(&data.join("decks.json"));
        assert_eq!(decks["deck_templates"].as_array().map(Vec::len), Some(4));
        assert_eq!(decks["game_levels"].as_array().map(Vec::len), Some(5));
        assert_no_unresolved_exports_and_valid_locs(&decks, "decks.json");

        let rule = read_json(&data.join("main_game_rule.json"));
        assert_eq!(
            rule["player_level_status"].as_array().map(Vec::len),
            Some(20)
        );
        assert_eq!(rule["main_game_rule"]["InitialAlcoholMax"], json!(14));
        assert_no_unresolved_exports_and_valid_locs(&rule, "main_game_rule.json");

        let tricks = read_json(&data.join("tricks.json"));
        assert_eq!(tricks["tricks"].as_array().map(Vec::len), Some(18));
        assert_no_unresolved_exports_and_valid_locs(&tricks, "tricks.json");

        let fam = read_json(&data.join("fam_ai.json"));
        assert_eq!(fam["fam_skills"].as_array().map(Vec::len), Some(19));
        assert_eq!(
            fam["select_glass_algorithm"].as_object().map(|o| o.len()),
            Some(6)
        );
        assert_no_unresolved_exports_and_valid_locs(&fam, "fam_ai.json");

        let souls = read_json(&data.join("souls.json"));
        let souls_arr = souls["souls"].as_array().expect("souls array");
        assert_eq!(souls_arr.len(), 54);
        let common_count = souls_arr
            .iter()
            .filter(|s| s["Category"].as_str() == Some("EBCS_SoulCategory::Common"))
            .count();
        let special_count = souls_arr
            .iter()
            .filter(|s| s["Category"].as_str() == Some("EBCS_SoulCategory::Special"))
            .count();
        let unique_count = souls_arr
            .iter()
            .filter(|s| s["Category"].as_str() == Some("EBCS_SoulCategory::Unique"))
            .count();
        assert_eq!((common_count, special_count, unique_count), (11, 2, 41));
        assert_no_unresolved_exports_and_valid_locs(&souls, "souls.json");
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
