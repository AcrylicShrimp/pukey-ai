#![forbid(unsafe_code)]
use crate::{
    overlay::{OverlayContext, target},
    screen::ScreenLayout,
};
use anyhow::{Context, Result};
use pukey_engine::advisor::{AdviceOutput, AdvisorSession, LiveStateSnapshot};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::Action;
use pukey_sim::GameData;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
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

pub fn load_config_checked(mod_root: &Path, log_path: &Path) -> HelperConfig {
    let cfg_path = mod_root.join("config.json");
    let raw = match fs::read_to_string(&cfg_path) {
        Ok(s) => s,
        Err(_) => return HelperConfig::default(),
    };
    let mut cfg = match serde_json::from_str::<HelperConfig>(&raw) {
        Ok(c) => c,
        Err(err) => {
            append_log(
                log_path,
                &format!("Invalid {} ({err}); using defaults", cfg_path.display()),
            );
            return HelperConfig::default();
        }
    };
    if let Some(ref mut probs) = cfg.hoh_hit_prob {
        if probs.iter().all(|p| p.is_finite()) {
            for p in probs.iter_mut() {
                *p = p.clamp(0.0, 1.0);
            }
        } else {
            append_log(
                log_path,
                "Ignoring non-finite hoh_hit_prob in config.json; using defaults",
            );
            cfg.hoh_hit_prob = None;
        }
    }
    cfg
}

pub fn write_json_atomic<T: Serialize>(path: &Path, val: &T) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    let json = serde_json::to_string_pretty(val)?;
    fs::write(&tmp, json.as_bytes()).with_context(|| format!("write {}", tmp.display()))?;
    #[cfg(target_os = "windows")]
    {
        crate::win_entry::replace_file_atomic(&tmp, path)
            .with_context(|| format!("replace {} -> {}", tmp.display(), path.display()))
    }

    #[cfg(not(target_os = "windows"))]
    {
        fs::rename(&tmp, path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))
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

fn show_startup_error(message: &str) {
    let advice = make_status_advice(0, "error", message);
    render(
        true,
        &OverlayContext {
            advice: &advice,
            screen: None,
            latched_targeted: None,
        },
    );
}

fn render(visible: bool, ctx: &OverlayContext<'_>) {
    #[cfg(target_os = "windows")]
    crate::win_entry::update_overlay(&crate::overlay::build_overlay_model(visible, ctx));
    #[cfg(not(target_os = "windows"))]
    let _ = (visible, ctx);
}

fn update_latch(
    latch: &mut Option<(u64, Action)>,
    board: u64,
    phase: &str,
    ok: bool,
    best: Option<Action>,
    flight: bool,
    screen_synced: bool,
) {
    if latch.is_some_and(|(gen_id, _)| gen_id != board) {
        *latch = None
    }
    if !matches!(phase, "TrickPhase" | "Resolving") {
        *latch = None;
        return;
    }
    // Hold any active target latch until screen geometry reflects `advice.seq` and flight ends.
    if !ok || (latch.is_some() && (flight || !screen_synced)) {
        return;
    }
    if let Some(act) = best.filter(|&act| target(act).is_some()) {
        *latch = Some((board, act))
    } else if phase == "TrickPhase" {
        *latch = None
    }
}

fn ingest_screen_raw(
    raw: &str,
    last_screen: &mut String,
    screen_errors: &mut JsonErrTracker,
    screen: &mut Option<ScreenLayout>,
    log_path: &Path,
) -> bool {
    match serde_json::from_str::<ScreenLayout>(raw) {
        Ok(layout) => {
            *screen = Some(layout);
            last_screen.clear();
            last_screen.push_str(raw);
            screen_errors.reset();
            true
        }
        Err(err) if screen_errors.record_error(raw) => {
            append_log(log_path, &format!("Malformed screen.json: {err}"));
            last_screen.clear();
            last_screen.push_str(raw);
            screen_errors.reset();
            screen.take().is_some()
        }
        Err(_) => false,
    }
}

#[derive(Default)]
struct JsonErrTracker {
    last_raw: String,
    streak: usize,
}

impl JsonErrTracker {
    fn record_error(&mut self, raw: &str) -> bool {
        if self.last_raw == raw {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.last_raw.clear();
            self.last_raw.push_str(raw);
            self.streak = 1;
        }
        self.streak >= 3
    }

    fn reset(&mut self) {
        self.last_raw.clear();
        self.streak = 0;
    }
}

enum StateProcessOutcome {
    Ok(Box<AdviceOutput>, bool, u64),
    ParseErr(serde_json::Error),
    Panic(String),
}

fn process_state_guarded(
    session: &mut AdvisorSession,
    data: &GameData,
    net: &CpuNet,
    raw_state_json: &str,
) -> StateProcessOutcome {
    let snap: LiveStateSnapshot = match serde_json::from_str(raw_state_json) {
        Ok(s) => s,
        Err(err) => return StateProcessOutcome::ParseErr(err),
    };
    let hud_visible = snap.hud_visible;
    match catch_unwind(AssertUnwindSafe(|| {
        session.process_snapshot(data, net, &snap)
    })) {
        Ok(out) => StateProcessOutcome::Ok(Box::new(out), hud_visible, snap.board_gen),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            StateProcessOutcome::Panic(msg)
        }
    }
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

    let cfg = load_config_checked(&mod_root, &log_path);
    if !cfg.enabled {
        append_log(&log_path, "Disabled by config.json; exiting worker loop.");
        return;
    }

    let mut data = match GameData::load_embedded() {
        Ok(d) => d,
        Err(err) => {
            let msg = format!("Failed to load embedded GameData: {err:#}");
            append_log(&log_path, &msg);
            show_startup_error(&msg);
            return;
        }
    };
    if let Some(hoh) = cfg.hoh_hit_prob {
        data.hoh_hit_prob = hoh;
    }

    let mut last_model_err: Option<String> = None;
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
                    if last_model_err.as_deref() != Some(msg.as_str()) {
                        append_log(&log_path, &msg);
                        show_startup_error(&msg);
                        last_model_err = Some(msg);
                    }
                }
            }
        } else {
            let msg = "Missing model weights: place v8_champion.pukey as ue4ss/Mods/PukeyHelper/model.pukey";
            if last_model_err.as_deref() != Some(msg) {
                append_log(&log_path, msg);
                show_startup_error(msg);
                last_model_err = Some(msg.to_string());
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    };

    let poll_dur = Duration::from_millis(cfg.poll_ms.clamp(5, 250));
    let mut session = AdvisorSession::new();
    let mut last_raw = String::new();
    let mut err_tracker = JsonErrTracker::default();
    let waiting = make_status_advice(0, "waiting", "Engine ready; waiting for live match state");

    let screen_path = runtime_dir.join("screen.json");
    let mut last_screen = String::new();
    let mut screen_errors = JsonErrTracker::default();
    let mut screen = None;
    let mut advice = Box::new(waiting);
    let mut visible = false;
    let mut board = 0;
    let mut latch = None;
    loop {
        let mut dirty = false;
        if let Ok(raw) = fs::read_to_string(&screen_path)
            && raw != last_screen
            && ingest_screen_raw(
                &raw,
                &mut last_screen,
                &mut screen_errors,
                &mut screen,
                &log_path,
            )
        {
            dirty = true;
        }
        if let Ok(raw) = fs::read_to_string(&state_path)
            && !raw.is_empty()
            && raw != last_raw
        {
            let result = match process_state_guarded(&mut session, &data, &net, &raw) {
                StateProcessOutcome::Ok(out, vis, generation) => Some((out, vis, generation)),
                StateProcessOutcome::ParseErr(err) if err_tracker.record_error(&raw) => Some((
                    Box::new(make_status_advice(
                        0,
                        "error",
                        format!("Malformed state.json: {err}"),
                    )),
                    true,
                    board,
                )),
                StateProcessOutcome::ParseErr(_) => None,
                StateProcessOutcome::Panic(msg) => Some((
                    Box::new(make_status_advice(
                        0,
                        "error",
                        format!("Internal advisor panic: {msg}"),
                    )),
                    true,
                    board,
                )),
            };
            if let Some(result) = result {
                (advice, visible, board) = result;
                if advice.status == "error" {
                    append_log(&log_path, &advice.message)
                }
                err_tracker.reset();
                last_raw = raw;
                if let Err(err) = write_json_atomic(&advice_path, &advice) {
                    append_log(&log_path, &format!("write advice failed: {err:#}"))
                }
                dirty = true;
            }
        }
        if dirty {
            let flight = screen
                .as_ref()
                .is_some_and(|s| s.waiting_glass_select || s.hoh_coinflip_open);
            let screen_synced = screen.as_ref().is_some_and(|s| s.state_seq >= advice.seq);
            update_latch(
                &mut latch,
                board,
                &advice.phase,
                advice.status == "ok",
                advice
                    .best_action
                    .as_ref()
                    .and_then(|r| Action::from_index(r.action)),
                flight,
                screen_synced,
            );
            render(
                visible,
                &OverlayContext {
                    advice: &advice,
                    screen: screen.as_ref(),
                    latched_targeted: latch.map(|(_, act)| act),
                },
            );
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

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let mut session = AdvisorSession::new();
        let st = ChallengeState::new(&data, 123);
        let snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        let state_path = dir.join("state.json");
        write_json_atomic(&state_path, &snap).unwrap();
        let raw = fs::read_to_string(&state_path).unwrap();

        let (out, hud_visible) = match process_state_guarded(&mut session, &data, &net, &raw) {
            StateProcessOutcome::Ok(out, vis, _) => (*out, vis),
            StateProcessOutcome::ParseErr(err) => panic!("unexpected parse error: {err}"),
            StateProcessOutcome::Panic(msg) => panic!("unexpected panic: {msg}"),
        };
        assert_eq!(out.status, "ok");
        assert!(out.best_action.is_some());
        assert!(hud_visible);
        assert!(matches!(
            process_state_guarded(&mut session, &data, &net, "{invalid"),
            StateProcessOutcome::ParseErr(_)
        ));

        let advice_path = dir.join("advice.json");
        write_json_atomic(&advice_path, &out).unwrap();
        write_json_atomic(&advice_path, &out).unwrap();
        let written = fs::read_to_string(&advice_path).unwrap();
        assert!(written.contains("\"status\": \"ok\""));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_error_tracker_and_config_clamping_work() {
        let mut tr = JsonErrTracker::default();
        assert!(!tr.record_error("{bad"));
        assert!(!tr.record_error("{bad"));
        assert!(tr.record_error("{bad"));
        tr.reset();
        assert!(!tr.record_error("{other"));

        let dir = std::env::temp_dir().join("pukey_helper_cfg_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");

        fs::write(
            dir.join("config.json"),
            r#"{"enabled":true,"poll_ms":20,"hoh_hit_prob":[-0.5,0.6,1.5,1.0]}"#,
        )
        .unwrap();
        let cfg = load_config_checked(&dir, &log_path);
        assert_eq!(cfg.hoh_hit_prob, Some([0.0, 0.6, 1.0, 1.0]));

        fs::write(dir.join("config.json"), "{invalid json").unwrap();
        let cfg_bad = load_config_checked(&dir, &log_path);
        assert!(cfg_bad.enabled);
        assert!(fs::read_to_string(&log_path).unwrap().contains("Invalid"));

        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn latch_tracks_board_and_pending_selection() {
    let act = Action::UseCheck(1);
    let hoh = Action::UseHeavenOrHell {
        slot: 0,
        want_hell: false,
    };
    let mut l = None;
    update_latch(&mut l, 1, "TrickPhase", true, Some(act), false, true);
    update_latch(&mut l, 1, "Resolving", false, None, true, true);
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some(Action::EndTrickPhase),
        true,
        true,
    );
    assert_eq!(l, Some((1, act)));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some(Action::EndTrickPhase),
        false,
        true,
    );
    assert_eq!(l, None);

    // State-first and screen-first poll order must both keep a latched HoH until `screen_synced`
    // matches `advice.seq` and clears flight.
    l = Some((1, hoh));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some(Action::EndTrickPhase),
        false,
        false,
    );
    assert_eq!(l, Some((1, hoh)));
    update_latch(&mut l, 1, "TrickPhase", true, Some(act), false, false);
    assert_eq!(l, Some((1, hoh)));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some(Action::EndTrickPhase),
        true,
        true,
    );
    assert_eq!(l, Some((1, hoh)));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some(Action::EndTrickPhase),
        false,
        true,
    );
    assert_eq!(l, None);

    l = Some((1, act));
    update_latch(&mut l, 2, "Resolving", false, None, true, false);
    assert_eq!(l, None);
    l = Some((1, act));
    update_latch(&mut l, 1, "SelectGlass", true, None, false, false);
    assert_eq!(l, None);
}

#[test]
fn malformed_screen_invalidates_stale_coinflip_layout() {
    let dir = std::env::temp_dir().join("pukey_helper_bad_screen_test");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let log_path = dir.join("engine.log");

    let mut last_screen = String::new();
    let mut screen_errors = JsonErrTracker::default();
    let mut screen = Some(ScreenLayout {
        hoh_coinflip_open: true,
        ..Default::default()
    });

    assert!(!ingest_screen_raw(
        "{bad",
        &mut last_screen,
        &mut screen_errors,
        &mut screen,
        &log_path,
    ));
    assert!(screen.as_ref().is_some_and(|s| s.hoh_coinflip_open));
    assert!(!ingest_screen_raw(
        "{bad",
        &mut last_screen,
        &mut screen_errors,
        &mut screen,
        &log_path,
    ));
    assert!(screen.as_ref().is_some_and(|s| s.hoh_coinflip_open));
    assert!(ingest_screen_raw(
        "{bad",
        &mut last_screen,
        &mut screen_errors,
        &mut screen,
        &log_path,
    ));
    assert!(screen.is_none());
    assert!(
        fs::read_to_string(&log_path)
            .unwrap()
            .contains("Malformed screen.json")
    );

    let _ = fs::remove_dir_all(&dir);
}
