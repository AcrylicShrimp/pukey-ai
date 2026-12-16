use anyhow::{Context, Result};
use pukey_engine::advisor::{AdviceOutput, AdvisorSession, LiveStateSnapshot};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::GameData;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HelperConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_poll_ms")]
    pub poll_ms: u64,
    #[serde(default)]
    pub hoh_hit_prob: Option<[f32; 4]>,
}

fn default_true() -> bool {
    true
}

fn default_poll_ms() -> u64 {
    20
}

impl Default for HelperConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_ms: 20,
            hoh_hit_prob: None,
        }
    }
}

pub fn load_config(mod_root: &Path) -> HelperConfig {
    let cfg_path = mod_root.join("config.json");
    match fs::read_to_string(&cfg_path) {
        Ok(raw) => serde_json::from_str::<HelperConfig>(&raw).unwrap_or_default(),
        Err(_) => HelperConfig::default(),
    }
}

pub fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    let json = serde_json::to_string_pretty(val)?;
    fs::write(&tmp, json.as_bytes()).with_context(|| format!("write {}", tmp.display()))?;
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(_) => {
            // Windows rejects rename-over-existing-file unless removed first.
            let _ = fs::remove_file(path);
            fs::rename(&tmp, path)
                .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))
        }
    }
}

fn append_log(log_path: &Path, msg: &str) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "[{secs}] {msg}");
    }
}

fn make_status_advice(seq: u64, status: &str, message: impl Into<String>) -> AdviceOutput {
    AdviceOutput {
        seq,
        status: status.to_string(),
        message: message.into(),
        round: 0,
        phase: String::new(),
        eval: None,
        best_action: None,
        recommendations: Vec::new(),
        slots: Vec::new(),
        shop: None,
        search_ms: 0.0,
    }
}

fn resolve_model_path(mod_root: &Path) -> Option<PathBuf> {
    let primary = mod_root.join("model.pukey");
    if primary.is_file() {
        return Some(primary);
    }
    let secondary = mod_root.join("v8_champion.pukey");
    if secondary.is_file() {
        return Some(secondary);
    }
    None
}

/// Processes a single JSON `LiveStateSnapshot` string through `AdvisorSession`.
pub fn process_state_str(
    session: &mut AdvisorSession,
    data: &GameData,
    net: &CpuNet,
    raw_state_json: &str,
) -> std::result::Result<AdviceOutput, serde_json::Error> {
    let snap: LiveStateSnapshot = serde_json::from_str(raw_state_json)?;
    Ok(session.process_snapshot(data, net, &snap))
}

/// Background worker loop polling `runtime/state.json` and atomically writing `runtime/advice.json`.
pub fn run_worker_loop(mod_root: PathBuf) {
    let runtime_dir = mod_root.join("runtime");
    let _ = fs::create_dir_all(&runtime_dir);
    let log_path = runtime_dir.join("engine.log");
    let state_path = runtime_dir.join("state.json");
    let advice_path = runtime_dir.join("advice.json");

    append_log(
        &log_path,
        &format!("PukeyHelper engine started at {}", mod_root.display()),
    );

    let cfg = load_config(&mod_root);
    if !cfg.enabled {
        let out = make_status_advice(0, "disabled", "PukeyHelper disabled in config.json");
        let _ = write_json_atomic(&advice_path, &out);
        append_log(&log_path, "Disabled by config.json; exiting worker loop.");
        return;
    }

    let mut data =
        match GameData::load(&mod_root.join("data")).or_else(|_| GameData::load_default()) {
            Ok(d) => d,
            Err(err) => {
                let msg = format!(
                    "Missing GameData under {} or ./data: {err:#}",
                    mod_root.join("data").display()
                );
                append_log(&log_path, &msg);
                let _ = write_json_atomic(&advice_path, &make_status_advice(0, "error", msg));
                return;
            }
        };
    if let Some(hoh) = cfg.hoh_hit_prob {
        data.hoh_hit_prob = hoh;
    }

    let net = loop {
        if let Some(model_path) = resolve_model_path(&mod_root) {
            match CpuNet::load_pukey(&model_path) {
                Ok(n) => {
                    append_log(
                        &log_path,
                        &format!("Loaded weights from {}", model_path.display()),
                    );
                    break n;
                }
                Err(err) => {
                    let msg = format!(
                        "Failed to load {}: {err:#}. Replace model.pukey with valid v8_champion.pukey.",
                        model_path.display()
                    );
                    append_log(&log_path, &msg);
                    let _ = write_json_atomic(&advice_path, &make_status_advice(0, "error", msg));
                }
            }
        } else {
            let msg = "Missing model weights: place v8_champion.pukey as ue4ss/Mods/PukeyHelper/model.pukey";
            append_log(&log_path, msg);
            let _ = write_json_atomic(&advice_path, &make_status_advice(0, "error", msg));
        }
        std::thread::sleep(Duration::from_secs(2));
    };

    let poll_dur = Duration::from_millis(cfg.poll_ms.clamp(5, 250));
    let mut session = AdvisorSession::new();
    let mut last_raw = String::new();
    let _ = write_json_atomic(
        &advice_path,
        &make_status_advice(0, "waiting", "Engine ready; waiting for live match state"),
    );

    loop {
        if let Ok(raw) = fs::read_to_string(&state_path)
            && !raw.is_empty()
            && raw != last_raw
        {
            match process_state_str(&mut session, &data, &net, &raw) {
                Ok(out) => {
                    if let Err(err) = write_json_atomic(&advice_path, &out) {
                        append_log(&log_path, &format!("write advice failed: {err:#}"));
                    } else {
                        last_raw = raw;
                    }
                }
                Err(_) => {
                    // Ignore transient partial/torn writes from Lua; retry next poll tick.
                }
            }
        }
        std::thread::sleep(poll_dur);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::ChallengeState;

    #[test]
    fn write_json_atomic_and_process_state_roundtrip() {
        let dir = std::env::temp_dir().join("pukey_helper_worker_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let data = GameData::load_default().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();
        let st = ChallengeState::new(&data, 123);
        let snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        let state_path = dir.join("state.json");
        write_json_atomic(&state_path, &snap).unwrap();
        let raw = fs::read_to_string(&state_path).unwrap();

        let out = process_state_str(&mut session, &data, &net, &raw).unwrap();
        assert_eq!(out.status, "ok");
        assert!(out.best_action.is_some());

        let advice_path = dir.join("advice.json");
        write_json_atomic(&advice_path, &out).unwrap();
        // Second atomic overwrite exercises replacement behavior.
        write_json_atomic(&advice_path, &out).unwrap();
        let written = fs::read_to_string(&advice_path).unwrap();
        assert!(written.contains("\"status\": \"ok\""));

        let _ = fs::remove_dir_all(&dir);
    }
}
