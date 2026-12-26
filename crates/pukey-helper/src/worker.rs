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
use std::io::{Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static WORKER_WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
static RELOAD_TRACKER: ReloadTracker = ReloadTracker::new();

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileRead {
    raw: String,
    stamp: Option<(u64, SystemTime)>,
}

fn stamp_from_meta(meta: fs::Metadata) -> Option<(u64, SystemTime)> {
    Some((meta.len(), meta.modified().ok()?))
}

fn read_file_with_stamp(path: &Path) -> std::io::Result<FileRead> {
    let mut file = fs::File::open(path)?;
    let mut raw = String::new();
    file.read_to_string(&mut raw)?;
    let stamp = file.metadata().ok().and_then(stamp_from_meta);
    Ok(FileRead { raw, stamp })
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum StaleFile {
    Known {
        raw: Option<String>,
        stamp: Option<(u64, SystemTime)>,
    },
    Unknown {
        reload_at: SystemTime,
    },
}

impl StaleFile {
    fn capture(path: &Path, reload_at: SystemTime) -> Self {
        if let Ok(read) = read_file_with_stamp(path) {
            return Self::Known {
                raw: Some(read.raw),
                stamp: read.stamp,
            };
        }
        if let Some(stamp) = fs::metadata(path).ok().and_then(stamp_from_meta) {
            return Self::Known {
                raw: None,
                stamp: Some(stamp),
            };
        }
        Self::Unknown { reload_at }
    }

    fn matches(&self, read: &FileRead) -> bool {
        match self {
            Self::Known { raw, stamp } => {
                if let Some(old_raw) = raw.as_deref()
                    && old_raw != read.raw
                {
                    return false;
                }
                if let Some(old_stamp) = stamp
                    && let Some(cur_stamp) = read.stamp
                    && cur_stamp != *old_stamp
                {
                    return false;
                }
                true
            }
            Self::Unknown { reload_at } => !read
                .stamp
                .is_some_and(|(_, modified)| modified > *reload_at),
        }
    }
}

fn clear_or_capture_stale(path: &Path) -> Option<StaleFile> {
    match fs::remove_file(path) {
        Ok(()) => None,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => match fs::write(path, b"") {
            Ok(()) => None,
            Err(_) => Some(StaleFile::capture(path, SystemTime::now())),
        },
    }
}

#[derive(Clone)]
struct ReloadSnapshot {
    gen_id: u64,
    stale_state: Option<StaleFile>,
    stale_screen: Option<StaleFile>,
}

struct ReloadTracker {
    gen_id: AtomicU64,
    mu: Mutex<ReloadSnapshot>,
}

impl ReloadTracker {
    const fn new() -> Self {
        Self {
            gen_id: AtomicU64::new(0),
            mu: Mutex::new(ReloadSnapshot {
                gen_id: 0,
                stale_state: None,
                stale_screen: None,
            }),
        }
    }

    fn current_gen(&self) -> u64 {
        self.gen_id.load(Ordering::Acquire)
    }

    fn snapshot(&self) -> ReloadSnapshot {
        self.mu.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn begin_reload(&self, runtime_dir: &Path, on_clear: impl FnOnce()) {
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        let _ = fs::create_dir_all(runtime_dir);
        for name in [
            "screen_req.json",
            "screen_req.tmp",
            "screen.tmp",
            "state.tmp",
            "advice.json",
            "advice.tmp",
        ] {
            let _ = fs::remove_file(runtime_dir.join(name));
        }
        let stale_state = clear_or_capture_stale(&runtime_dir.join("state.json"));
        let stale_screen = clear_or_capture_stale(&runtime_dir.join("screen.json"));
        let next_gen = guard.gen_id.wrapping_add(1);
        *guard = ReloadSnapshot {
            gen_id: next_gen,
            stale_state,
            stale_screen,
        };
        self.gen_id.store(next_gen, Ordering::Release);
        on_clear();
    }
}

/// Wakes the advisor worker loop immediately after new runtime state or screen data is published.
pub fn wake_worker() {
    let mut pending = WORKER_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
    *pending = true;
    WORKER_WAKE.1.notify_one();
}

/// Clears stale runtime state/screen files on Lua start/reload, advances the generation, and wakes the loop.
pub fn reset_worker_session(runtime_dir: &Path) {
    RELOAD_TRACKER.begin_reload(runtime_dir, || {
        let waiting =
            make_status_advice(0, "waiting", "Engine ready; waiting for live match state");
        render(
            false,
            &OverlayContext {
                advice: &waiting,
                screen: None,
                latched_targeted: None,
            },
        );
    });
    wake_worker();
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HelperConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_poll_ms")]
    pub poll_ms: u64,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default)]
    pub hoh_hit_prob: Option<[f32; 4]>,
}

fn default_true() -> bool {
    true
}

fn default_poll_ms() -> u64 {
    20
}

fn default_model() -> String {
    "model.pukey".to_string()
}

impl Default for HelperConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_ms: 20,
            model: default_model(),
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
    let trimmed = cfg.model.trim();
    if trimmed.is_empty() {
        append_log(
            log_path,
            "Ignoring empty model in config.json; using default model.pukey",
        );
        cfg.model = default_model();
    } else {
        cfg.model = trimmed.to_string();
    }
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
        warning: None,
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

fn resolve_model_path(mod_root: &Path, configured_model: &str) -> PathBuf {
    let p = Path::new(configured_model);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        mod_root.join(p)
    }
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

fn synced_screen(screen: Option<&ScreenLayout>, advice_seq: u64) -> Option<&ScreenLayout> {
    screen.filter(|s| s.state_seq == advice_seq)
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
    Ok(Box<AdviceOutput>, bool, u64, bool),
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
    let clear_latch = snap.hoh_board_unattributed
        || (!snap.hoh_attribution_ambiguous && snap.has_missing_opened_glass_id());
    match catch_unwind(AssertUnwindSafe(|| {
        session.process_snapshot(data, net, &snap)
    })) {
        Ok(out) => StateProcessOutcome::Ok(Box::new(out), hud_visible, snap.board_gen, clear_latch),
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

struct WorkerEnv<'a> {
    data: &'a GameData,
    net: &'a CpuNet,
    screen_path: &'a Path,
    advice_path: &'a Path,
    log_path: &'a Path,
    reload: &'a ReloadTracker,
}

struct PendingStateCommit {
    raw: String,
    advice: Box<AdviceOutput>,
    visible: bool,
    board: u64,
    clear_latch: bool,
}

struct WorkerState {
    session: AdvisorSession,
    last_raw: String,
    err_tracker: JsonErrTracker,
    last_screen: String,
    screen_errors: JsonErrTracker,
    screen: Option<ScreenLayout>,
    advice: Box<AdviceOutput>,
    last_logged_warning: Option<String>,
    visible: bool,
    board: u64,
    clear_latch: bool,
    latch: Option<(u64, Action)>,
    seen_reload: u64,
    stale_state: Option<StaleFile>,
    stale_screen: Option<StaleFile>,
}

impl WorkerState {
    fn new(
        seen_reload: u64,
        stale_state: Option<StaleFile>,
        stale_screen: Option<StaleFile>,
    ) -> Self {
        Self {
            session: AdvisorSession::new(),
            last_raw: String::new(),
            err_tracker: JsonErrTracker::default(),
            last_screen: String::new(),
            screen_errors: JsonErrTracker::default(),
            screen: None,
            advice: Box::new(make_status_advice(
                0,
                "waiting",
                "Engine ready; waiting for live match state",
            )),
            last_logged_warning: None,
            visible: false,
            board: 0,
            clear_latch: false,
            latch: None,
            seen_reload,
            stale_state,
            stale_screen,
        }
    }

    fn reset_for_reload(
        &mut self,
        reload_gen: u64,
        stale_state: Option<StaleFile>,
        stale_screen: Option<StaleFile>,
    ) {
        *self = Self::new(reload_gen, stale_state, stale_screen);
    }

    fn poll_screen(&mut self, env: &WorkerEnv<'_>) -> bool {
        match read_file_with_stamp(env.screen_path) {
            Ok(read) if read.raw.is_empty() => {
                self.stale_screen = None;
                self.last_screen.clear();
                self.screen_errors.reset();
                self.screen.take().is_some()
            }
            Ok(read) => {
                if self
                    .stale_screen
                    .as_ref()
                    .is_some_and(|stale| stale.matches(&read))
                {
                    return false;
                }
                self.stale_screen = None;
                if read.raw != self.last_screen {
                    ingest_screen_raw(
                        &read.raw,
                        &mut self.last_screen,
                        &mut self.screen_errors,
                        &mut self.screen,
                        env.log_path,
                    )
                } else {
                    false
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.stale_screen = None;
                self.last_screen.clear();
                self.screen_errors.reset();
                self.screen.take().is_some()
            }
            Err(_) => false,
        }
    }

    fn commit_and_render<FRender>(
        &mut self,
        env: &WorkerEnv<'_>,
        dirty: bool,
        pending_commit: Option<PendingStateCommit>,
        mut on_render: FRender,
    ) -> bool
    where
        FRender: FnMut(bool, &OverlayContext<'_>),
    {
        if !dirty {
            return false;
        }
        let guard = env.reload.mu.lock().unwrap_or_else(|e| e.into_inner());
        if guard.gen_id != self.seen_reload {
            return true;
        }
        if let Some(commit) = pending_commit {
            self.advice = commit.advice;
            self.visible = commit.visible;
            self.board = commit.board;
            self.clear_latch = commit.clear_latch;
            if self.advice.status == "error" {
                append_log(env.log_path, &self.advice.message)
            }
            if self.advice.warning != self.last_logged_warning {
                if let Some(ref warn) = self.advice.warning {
                    append_log(env.log_path, warn);
                }
                self.last_logged_warning = self.advice.warning.clone();
            }
            self.err_tracker.reset();
            self.last_raw = commit.raw;
            if let Err(err) = write_json_atomic(env.advice_path, &self.advice) {
                append_log(env.log_path, &format!("write advice failed: {err:#}"))
            }
        }
        let active_screen = synced_screen(self.screen.as_ref(), self.advice.seq);
        let screen_synced = active_screen.is_some();
        let flight = active_screen.is_some_and(|s| s.waiting_glass_select || s.hoh_coinflip_open);
        if self.clear_latch {
            self.latch = None;
        } else {
            update_latch(
                &mut self.latch,
                self.board,
                &self.advice.phase,
                self.advice.status == "ok",
                self.advice
                    .best_action
                    .as_ref()
                    .and_then(|r| Action::from_index(r.action)),
                flight,
                screen_synced,
            );
        }
        on_render(
            self.visible,
            &OverlayContext {
                advice: &self.advice,
                screen: active_screen,
                latched_targeted: self.latch.map(|(_, act)| act),
            },
        );
        false
    }

    fn poll_once<FReadState, FRender>(
        &mut self,
        env: &WorkerEnv<'_>,
        read_state: FReadState,
        on_render: FRender,
    ) -> bool
    where
        FReadState: FnOnce() -> std::io::Result<FileRead>,
        FRender: FnMut(bool, &OverlayContext<'_>),
    {
        let mut dirty = false;
        if env.reload.current_gen() != self.seen_reload {
            let snap = env.reload.snapshot();
            self.reset_for_reload(snap.gen_id, snap.stale_state, snap.stale_screen);
            dirty = true;
        }
        if self.poll_screen(env) {
            dirty = true;
        }
        let state_read = read_state();
        if env.reload.current_gen() != self.seen_reload {
            return true;
        }
        let mut pending_commit = None;
        match state_read {
            Ok(read) if !read.raw.is_empty() => {
                let is_stale = self
                    .stale_state
                    .as_ref()
                    .is_some_and(|stale| stale.matches(&read));
                if !is_stale {
                    self.stale_state = None;
                    if read.raw != self.last_raw {
                        let result = match process_state_guarded(
                            &mut self.session,
                            env.data,
                            env.net,
                            &read.raw,
                        ) {
                            StateProcessOutcome::Ok(advice, visible, board, clear_latch) => {
                                Some((advice, visible, board, clear_latch))
                            }
                            StateProcessOutcome::ParseErr(err)
                                if self.err_tracker.record_error(&read.raw) =>
                            {
                                Some((
                                    Box::new(make_status_advice(
                                        0,
                                        "error",
                                        format!("Malformed state.json: {err}"),
                                    )),
                                    true,
                                    self.board,
                                    true,
                                ))
                            }
                            StateProcessOutcome::ParseErr(_) => None,
                            StateProcessOutcome::Panic(msg) => Some((
                                Box::new(make_status_advice(
                                    0,
                                    "error",
                                    format!("Internal advisor panic: {msg}"),
                                )),
                                true,
                                self.board,
                                true,
                            )),
                        };
                        if env.reload.current_gen() != self.seen_reload {
                            return true;
                        }
                        if let Some((advice, visible, board, clear_latch)) = result {
                            pending_commit = Some(PendingStateCommit {
                                raw: read.raw,
                                advice,
                                visible,
                                board,
                                clear_latch,
                            });
                            dirty = true;
                        }
                    }
                }
            }
            Ok(_) => self.stale_state = None,
            Err(ref err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.stale_state = None;
            }
            Err(_) => {}
        }
        self.commit_and_render(env, dirty, pending_commit, on_render)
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

    let model_path = resolve_model_path(&mod_root, &cfg.model);
    let mut last_model_err: Option<String> = None;
    let net = loop {
        if model_path.is_file() {
            match CpuNet::load_pukey(&model_path) {
                Ok(n) => {
                    append_log(
                        &log_path,
                        &format!(
                            "Loaded weights from {} ({:?})",
                            model_path.display(),
                            n.arch()
                        ),
                    );
                    break n;
                }
                Err(err) => {
                    let msg = format!(
                        "Failed to load {}: {err:#}. Place a valid v12 .pukey model file there or update `model` in config.json.",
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
            let msg = format!(
                "Missing model weights: place a v12 .pukey file at {} (or set `model` in config.json)",
                model_path.display()
            );
            if last_model_err.as_deref() != Some(msg.as_str()) {
                append_log(&log_path, &msg);
                show_startup_error(&msg);
                last_model_err = Some(msg);
            }
        }
        std::thread::sleep(Duration::from_secs(2));
    };

    let poll_dur = Duration::from_millis(cfg.poll_ms.clamp(5, 250));
    let screen_path = runtime_dir.join("screen.json");
    let env = WorkerEnv {
        data: &data,
        net: &net,
        screen_path: &screen_path,
        advice_path: &advice_path,
        log_path: &log_path,
        reload: &RELOAD_TRACKER,
    };
    let init = RELOAD_TRACKER.snapshot();
    let mut ws = WorkerState::new(init.gen_id, init.stale_state, init.stale_screen);
    loop {
        if ws.poll_once(&env, || read_file_with_stamp(&state_path), render) {
            continue;
        }
        let mut pending = WORKER_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        if !*pending && RELOAD_TRACKER.current_gen() == ws.seen_reload {
            pending = WORKER_WAKE
                .1
                .wait_timeout(pending, poll_dur)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        *pending = false;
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
            StateProcessOutcome::Ok(out, vis, _, _) => (*out, vis),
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

    #[test]
    fn config_model_path_resolution_and_sanitization() {
        let dir = std::env::temp_dir().join("pukey_helper_model_cfg_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");

        // Missing `model` defaults to `model.pukey` even when a legacy `v8_champion.pukey` exists.
        fs::write(dir.join("v8_champion.pukey"), b"legacy").unwrap();
        fs::write(dir.join("config.json"), r#"{"enabled":true,"poll_ms":20}"#).unwrap();
        let cfg_default = load_config_checked(&dir, &log_path);
        assert_eq!(cfg_default.model, "model.pukey");
        assert_eq!(
            resolve_model_path(&dir, &cfg_default.model),
            dir.join("model.pukey")
        );

        // Relative model name is trimmed and resolved under `mod_root`.
        fs::write(
            dir.join("config.json"),
            r#"{"enabled":true,"poll_ms":20,"model":"  pukey_v12_teacher.pukey  "}"#,
        )
        .unwrap();
        let cfg_rel = load_config_checked(&dir, &log_path);
        assert_eq!(cfg_rel.model, "pukey_v12_teacher.pukey");
        assert_eq!(
            resolve_model_path(&dir, &cfg_rel.model),
            dir.join("pukey_v12_teacher.pukey")
        );

        // Absolute model path is preserved directly.
        let abs_path = dir.join("abs_model.pukey");
        let cfg_json = serde_json::json!({
            "enabled": true,
            "poll_ms": 20,
            "model": abs_path.to_str().unwrap(),
        });
        fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
        let cfg_abs = load_config_checked(&dir, &log_path);
        assert_eq!(resolve_model_path(&dir, &cfg_abs.model), abs_path);

        // Blank `model` falls back to `model.pukey` and logs the sanitization.
        fs::write(
            dir.join("config.json"),
            r#"{"enabled":true,"poll_ms":20,"model":"   "}"#,
        )
        .unwrap();
        let cfg_blank = load_config_checked(&dir, &log_path);
        assert_eq!(cfg_blank.model, "model.pukey");
        assert!(
            fs::read_to_string(&log_path)
                .unwrap()
                .contains("Ignoring empty model")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_between_screen_and_state_reads_discards_stale_screen() {
        let dir = std::env::temp_dir().join("pukey_helper_reload_interleave_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let st = ChallengeState::new(&data, 123);
        let snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        assert_eq!(snap.seq, 1);
        let new_state_raw = serde_json::to_string(&snap).unwrap();

        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(0, None, None);
        let mut renders: Vec<(u64, Option<i32>)> = Vec::new();

        // Step 1: Worker reads old screen (state_seq=1, 1920), then Lua reloads before read_state finishes.
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":1920,"viewport_h":1080}"#,
        )
        .unwrap();
        let state_step1 = new_state_raw.clone();
        let interrupted = ws.poll_once(
            &env,
            || {
                reload.begin_reload(&dir, || {});
                Ok(FileRead {
                    raw: state_step1,
                    stamp: None,
                })
            },
            |_, ctx| renders.push((ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        );
        assert!(interrupted);
        assert!(renders.is_empty());
        assert!(!advice_path.exists());

        // Step 2: Next iteration resets state and renders post-reload state(seq=1) with screen=None.
        let state_step2 = new_state_raw.clone();
        let interrupted = ws.poll_once(
            &env,
            || {
                Ok(FileRead {
                    raw: state_step2,
                    stamp: None,
                })
            },
            |_, ctx| renders.push((ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        );
        assert!(!interrupted);
        assert_eq!(ws.seen_reload, 1);
        assert!(ws.screen.is_none());
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(1, None)]);

        // Step 3: Fresh post-reload screen(state_seq=1, 3840) pairs cleanly with state(seq=1).
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":3840,"viewport_h":2160}"#,
        )
        .unwrap();
        let state_step3 = new_state_raw;
        let interrupted = ws.poll_once(
            &env,
            || {
                Ok(FileRead {
                    raw: state_step3,
                    stamp: None,
                })
            },
            |_, ctx| renders.push((ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        );
        assert!(!interrupted);
        assert_eq!(renders, vec![(1, None), (1, Some(3840))]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_cleans_stale_state_and_waits_for_fresh_publish() {
        let dir = std::env::temp_dir().join("pukey_helper_reload_cleans_state_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let state_path = dir.join("state.json");
        let state_tmp = dir.join("state.tmp");
        let screen_path = dir.join("screen.json");
        let screen_tmp = dir.join("screen.tmp");
        let req_path = dir.join("screen_req.json");
        let req_tmp = dir.join("screen_req.tmp");
        let advice_path = dir.join("advice.json");
        let advice_tmp = dir.join("advice.tmp");
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let st = ChallengeState::new(&data, 123);
        let snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        let state_raw = serde_json::to_string(&snap).unwrap();

        for (path, content) in [
            (&state_path, state_raw.as_str()),
            (&state_tmp, "{}"),
            (
                &screen_path,
                r#"{"state_seq":1,"viewport_w":1920,"viewport_h":1080}"#,
            ),
            (&screen_tmp, "{}"),
            (&req_path, "{}"),
            (&req_tmp, "{}"),
        ] {
            fs::write(path, content).unwrap();
        }

        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(0, None, None);
        let mut renders: Vec<(bool, u64, Option<i32>)> = Vec::new();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(true, 1, Some(1920))]);

        renders.clear();
        fs::write(&advice_tmp, "{}").unwrap();

        reload.begin_reload(&dir, || {});
        for path in [
            &state_path,
            &state_tmp,
            &screen_path,
            &screen_tmp,
            &req_path,
            &req_tmp,
            &advice_path,
            &advice_tmp,
        ] {
            assert!(!path.exists(), "expected {} to be deleted", path.display());
        }

        // Two polls while post-reload state.json is still delayed keep worker hidden & waiting.
        for _ in 0..2 {
            assert!(!ws.poll_once(
                &env,
                || read_file_with_stamp(&state_path),
                |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
            ));
        }
        assert_eq!(ws.seen_reload, 1);
        assert!(!ws.visible);
        assert_eq!(ws.advice.seq, 0);
        assert_eq!(ws.advice.status, "waiting");
        assert!(ws.screen.is_none());
        assert!(!advice_path.exists());
        assert_eq!(renders, vec![(false, 0, None)]);

        // Publishing fresh state.json (even with repeated seq=1) activates the new session.
        fs::write(&state_path, &state_raw).unwrap();
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(false, 0, None), (true, 1, None)]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_file_guard_suppresses_surviving_files_until_replaced() {
        let dir = std::env::temp_dir().join("pukey_helper_stale_guard_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let state_path = dir.join("state.json");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let old_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 123),
            1,
            1,
        );
        let new_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 456),
            1,
            1,
        );
        let old_state_raw = serde_json::to_string(&old_snap).unwrap();
        let new_state_raw = serde_json::to_string(&new_snap).unwrap();
        assert_ne!(old_state_raw, new_state_raw);

        fs::write(&state_path, &old_state_raw).unwrap();
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":1920,"viewport_h":1080}"#,
        )
        .unwrap();

        let now = SystemTime::now();
        let stale_state = Some(StaleFile::capture(&state_path, now));
        let stale_screen = Some(StaleFile::capture(&screen_path, now));

        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(reload.current_gen(), stale_state, stale_screen);
        let mut renders: Vec<(bool, u64, Option<i32>)> = Vec::new();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(!ws.visible);
        assert_eq!(ws.advice.seq, 0);
        assert!(ws.screen.is_none());
        assert!(!advice_path.exists());
        assert!(renders.is_empty());

        fs::write(&state_path, &new_state_raw).unwrap();
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":3840,"viewport_h":2160}"#,
        )
        .unwrap();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(ws.visible);
        assert_eq!(ws.advice.seq, 1);
        assert!(ws.stale_state.is_none());
        assert!(ws.stale_screen.is_none());
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(true, 1, Some(3840))]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_stale_file_requires_post_reload_mtime_or_cleanup() {
        let reload_at = UNIX_EPOCH + Duration::from_secs(100);
        let guard = StaleFile::Unknown { reload_at };
        assert!(guard.matches(&FileRead {
            raw: "anything".to_string(),
            stamp: None,
        }));
        assert!(guard.matches(&FileRead {
            raw: "anything".to_string(),
            stamp: Some((10, reload_at)),
        }));
        assert!(!guard.matches(&FileRead {
            raw: "anything".to_string(),
            stamp: Some((10, reload_at + Duration::from_millis(1))),
        }));
    }

    #[cfg(unix)]
    #[test]
    fn reload_handles_inaccessible_directory_capture_failure() {
        use std::os::unix::fs::PermissionsExt;

        struct DirCleanup<'a> {
            dir: &'a Path,
            files: [&'a Path; 2],
        }

        impl Drop for DirCleanup<'_> {
            fn drop(&mut self) {
                let _ = fs::set_permissions(self.dir, fs::Permissions::from_mode(0o755));
                for path in self.files {
                    if path.exists() {
                        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o644));
                    }
                }
                let _ = fs::remove_dir_all(self.dir);
            }
        }

        let dir = std::env::temp_dir().join("pukey_helper_inaccessible_dir_test");
        if dir.exists() {
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
        }
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let state_path = dir.join("state.json");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let _cleanup = DirCleanup {
            dir: &dir,
            files: [&state_path, &screen_path],
        };
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let old_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 123),
            1,
            1,
        );
        let new_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 456),
            1,
            1,
        );
        let old_state_raw = serde_json::to_string(&old_snap).unwrap();
        let new_state_raw = serde_json::to_string(&new_snap).unwrap();

        fs::write(&state_path, &old_state_raw).unwrap();
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":1920,"viewport_h":1080}"#,
        )
        .unwrap();
        std::thread::sleep(Duration::from_millis(20));

        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(0, None, None);
        let mut renders: Vec<(bool, u64, Option<i32>)> = Vec::new();
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(renders, vec![(true, 1, Some(1920))]);
        fs::remove_file(&advice_path).unwrap();
        renders.clear();

        // Deny directory search + read during reload so delete, truncate, read, and stat all fail.
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o000)).unwrap();
        reload.begin_reload(&dir, || {});
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();

        if state_path.exists() {
            let snap = reload.snapshot();
            assert!(matches!(snap.stale_state, Some(StaleFile::Unknown { .. })));
            assert!(matches!(snap.stale_screen, Some(StaleFile::Unknown { .. })));

            assert!(!ws.poll_once(
                &env,
                || read_file_with_stamp(&state_path),
                |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
            ));
            assert!(!ws.visible);
            assert_eq!(ws.advice.seq, 0);
            assert!(ws.screen.is_none());
            assert!(!advice_path.exists());
            assert_eq!(renders, vec![(false, 0, None)]);
        }

        std::thread::sleep(Duration::from_millis(20));
        fs::write(&state_path, &new_state_raw).unwrap();
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":3840,"viewport_h":2160}"#,
        )
        .unwrap();
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(ws.visible);
        assert_eq!(ws.advice.seq, 1);
        assert!(advice_path.exists());
        assert_eq!(*renders.last().unwrap(), (true, 1, Some(3840)));
    }

    #[test]
    fn same_handle_read_suppresses_old_bytes_after_concurrent_replace() {
        let dir = std::env::temp_dir().join("pukey_helper_same_handle_read_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let state_path = dir.join("state.json");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let old_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 123),
            1,
            1,
        );
        let new_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 456),
            1,
            1,
        );
        let old_state_raw = serde_json::to_string(&old_snap).unwrap();
        let new_state_raw = serde_json::to_string(&new_snap).unwrap();
        assert_ne!(old_state_raw, new_state_raw);

        fs::write(&state_path, &old_state_raw).unwrap();
        let stale_state = StaleFile::capture(&state_path, SystemTime::now());
        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(0, Some(stale_state), None);
        let mut renders: Vec<(bool, u64, Option<i32>)> = Vec::new();

        // Worker opens and reads old file A, then Lua replaces state.json on disk with B before
        // poll_once evaluates staleness on read_a. Same-handle stamp must still suppress A.
        assert!(!ws.poll_once(
            &env,
            || {
                let read_a = read_file_with_stamp(&state_path)?;
                fs::write(&state_path, &new_state_raw)?;
                Ok(read_a)
            },
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(!ws.visible);
        assert_eq!(ws.advice.seq, 0);
        assert!(!advice_path.exists());
        assert!(renders.is_empty());

        // Next poll reads new file B and processes it cleanly.
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(ws.visible);
        assert_eq!(ws.advice.seq, 1);
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(true, 1, None)]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_and_render_aborts_if_reload_finished_before_lock() {
        let dir = std::env::temp_dir().join("pukey_helper_commit_abort_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let st = ChallengeState::new(&data, 123);
        let snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        let state_raw = serde_json::to_string(&snap).unwrap();

        let mut ws = WorkerState::new(0, None, None);
        let StateProcessOutcome::Ok(advice, visible, board, clear_latch) =
            process_state_guarded(&mut ws.session, &data, &net, &state_raw)
        else {
            panic!("expected valid processed state");
        };
        let commit = PendingStateCommit {
            raw: state_raw,
            advice,
            visible,
            board,
            clear_latch,
        };
        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };

        reload.begin_reload(&dir, || {});

        let mut renders = Vec::new();
        let interrupted = ws.commit_and_render(&env, true, Some(commit), |vis, ctx| {
            renders.push((vis, ctx.advice.seq));
        });
        assert!(interrupted);
        assert!(!advice_path.exists());
        assert!(renders.is_empty());
        assert_eq!(ws.advice.seq, 0);
        assert!(ws.last_raw.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn commit_and_render_serializes_with_begin_reload() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        let dir = std::env::temp_dir().join("pukey_helper_commit_serialize_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let state_path = dir.join("state.json");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let st = ChallengeState::new(&data, 123);
        let snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        let state_raw = serde_json::to_string(&snap).unwrap();
        fs::write(&state_path, &state_raw).unwrap();

        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(0, None, None);
        let entered_render = Barrier::new(2);
        let clear_called = AtomicBool::new(false);

        let interrupted = std::thread::scope(|s| {
            s.spawn(|| {
                entered_render.wait();
                reload.begin_reload(&dir, || {
                    clear_called.store(true, Ordering::Release);
                });
            });
            ws.poll_once(
                &env,
                || read_file_with_stamp(&state_path),
                |_, _| {
                    entered_render.wait();
                    std::thread::sleep(Duration::from_millis(20));
                    assert_eq!(reload.current_gen(), 0);
                    assert!(!clear_called.load(Ordering::Acquire));
                    assert!(advice_path.exists());
                },
            )
        });

        assert!(!interrupted);
        assert_eq!(reload.current_gen(), 1);
        assert!(clear_called.load(Ordering::Acquire));
        assert!(!advice_path.exists());
        assert!(!state_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn reload_handles_undeletable_state_and_screen_files() {
        use std::os::unix::fs::PermissionsExt;

        struct PermCleanup<'a> {
            dir: &'a Path,
            files: [&'a Path; 2],
        }

        impl Drop for PermCleanup<'_> {
            fn drop(&mut self) {
                let _ = fs::set_permissions(self.dir, fs::Permissions::from_mode(0o755));
                for path in self.files {
                    if path.exists() {
                        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o644));
                    }
                }
                let _ = fs::remove_dir_all(self.dir);
            }
        }

        let dir = std::env::temp_dir().join("pukey_helper_undeletable_reload_test");
        if dir.exists() {
            let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o755));
        }
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let log_path = dir.join("engine.log");
        let state_path = dir.join("state.json");
        let screen_path = dir.join("screen.json");
        let advice_path = dir.join("advice.json");
        let _cleanup = PermCleanup {
            dir: &dir,
            files: [&state_path, &screen_path],
        };
        let reload = ReloadTracker::new();

        let data = GameData::load_embedded().unwrap();
        let net = CpuNet::new_deterministic_for_test();
        let old_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 123),
            1,
            1,
        );
        let new_snap = pukey_engine::advisor::snapshot_from_challenge_state(
            &data,
            &ChallengeState::new(&data, 456),
            1,
            1,
        );
        let old_state_raw = serde_json::to_string(&old_snap).unwrap();
        let new_state_raw = serde_json::to_string(&new_snap).unwrap();

        fs::write(&state_path, &old_state_raw).unwrap();
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":1920,"viewport_h":1080}"#,
        )
        .unwrap();

        let env = WorkerEnv {
            data: &data,
            net: &net,
            screen_path: &screen_path,
            advice_path: &advice_path,
            log_path: &log_path,
            reload: &reload,
        };
        let mut ws = WorkerState::new(0, None, None);
        let mut renders: Vec<(bool, u64, Option<i32>)> = Vec::new();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(renders, vec![(true, 1, Some(1920))]);
        fs::remove_file(&advice_path).unwrap();
        renders.clear();

        fs::set_permissions(&state_path, fs::Permissions::from_mode(0o444)).unwrap();
        fs::set_permissions(&screen_path, fs::Permissions::from_mode(0o444)).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();

        reload.begin_reload(&dir, || {});
        assert_eq!(reload.current_gen(), 1);
        if state_path.exists() {
            assert!(screen_path.exists());
            assert!(!ws.poll_once(
                &env,
                || read_file_with_stamp(&state_path),
                |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
            ));
            assert!(!ws.visible);
            assert_eq!(ws.advice.seq, 0);
            assert_eq!(ws.advice.status, "waiting");
            assert!(ws.screen.is_none());
            assert!(!advice_path.exists());
            assert_eq!(renders, vec![(false, 0, None)]);
        }

        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        if state_path.exists() {
            fs::set_permissions(&state_path, fs::Permissions::from_mode(0o644)).unwrap();
        }
        if screen_path.exists() {
            fs::set_permissions(&screen_path, fs::Permissions::from_mode(0o644)).unwrap();
        }

        fs::write(&state_path, &new_state_raw).unwrap();
        fs::write(
            &screen_path,
            r#"{"state_seq":1,"viewport_w":3840,"viewport_h":2160}"#,
        )
        .unwrap();
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |vis, ctx| renders.push((vis, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(advice_path.exists());
        assert!(ws.visible);
        assert_eq!(ws.advice.seq, 1);
        assert_eq!(*renders.last().unwrap(), (true, 1, Some(3840)));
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

    // Active HoH cast pending preserves latch during flight, while `hoh_board_unattributed`
    // or a post-match opened glass missing both drink IDs clears it via process_state_guarded + commit_and_render.
    let dir = std::env::temp_dir().join("pukey_helper_clear_latch_test");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let data = GameData::load_embedded().unwrap();
    let net = CpuNet::new_deterministic_for_test();
    let reload = ReloadTracker::new();
    let env = WorkerEnv {
        data: &data,
        net: &net,
        screen_path: &dir.join("screen.json"),
        advice_path: &dir.join("advice.json"),
        log_path: &dir.join("engine.log"),
        reload: &reload,
    };
    let mut ws = WorkerState::new(0, None, None);
    ws.board = 1;
    ws.latch = Some((1, hoh));
    let mut st = pukey_sim::ChallengeState::new(&data, 123);
    st.phase = pukey_sim::Phase::TrickPhase;
    st.glass_intact = [true; 3];
    st.glass_opened = [false; 3];
    let mut snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 10, 1);
    snap.hoh_attribution_ambiguous = true;
    snap.hoh_board_unattributed = false;
    snap.glasses[0].opened = true;
    snap.glasses[0].known_drink_id = None;
    snap.glasses[0].overridden_drink_id = None;
    let pending_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(pending_adv, vis1, board1, clear1) =
        process_state_guarded(&mut ws.session, &data, &net, &pending_raw)
    else {
        panic!("expected Ok outcome for active HoH pending snapshot");
    };
    assert_eq!(pending_adv.status, "waiting");
    assert!(!clear1);
    ws.screen = Some(ScreenLayout {
        state_seq: 10,
        waiting_glass_select: true,
        ..Default::default()
    });
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: pending_raw,
            advice: pending_adv,
            visible: vis1,
            board: board1,
            clear_latch: clear1,
        }),
        |_, _| {},
    );
    assert_eq!(ws.latch, Some((1, hoh)));

    snap.seq = 11;
    snap.hoh_attribution_ambiguous = false;
    snap.hoh_board_unattributed = false;
    let missing_id_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(missing_adv, vis2, board2, clear2) =
        process_state_guarded(&mut ws.session, &data, &net, &missing_id_raw)
    else {
        panic!("expected Ok outcome for missing-ID snapshot");
    };
    assert_eq!(missing_adv.status, "waiting");
    assert!(clear2);
    ws.screen = Some(ScreenLayout {
        state_seq: 11,
        waiting_glass_select: true,
        ..Default::default()
    });
    let mut captured_model = None;
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: missing_id_raw,
            advice: missing_adv,
            visible: vis2,
            board: board2,
            clear_latch: clear2,
        }),
        |vis, ctx| {
            captured_model = Some(crate::overlay::build_overlay_model(vis, ctx));
        },
    );
    assert_eq!(ws.latch, None);
    let model = captured_model.unwrap();
    assert!(model.banner.is_none());
    assert!(model.boxes.is_empty());

    // Standalone `hoh_board_unattributed = true` also clears latch immediately.
    ws.latch = Some((1, hoh));
    snap.seq = 12;
    snap.glasses[0].opened = false;
    snap.hoh_board_unattributed = true;
    let unattr_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(unattr_adv, vis3, board3, clear3) =
        process_state_guarded(&mut ws.session, &data, &net, &unattr_raw)
    else {
        panic!("expected Ok outcome for unattributed snapshot");
    };
    assert!(clear3);
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: unattr_raw,
            advice: unattr_adv,
            visible: vis3,
            board: board3,
            clear_latch: clear3,
        }),
        |_, _| {},
    );
    assert_eq!(ws.latch, None);
    let _ = fs::remove_dir_all(&dir);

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

#[test]
fn synced_screen_gates_on_equal_state_seq() {
    let layout = ScreenLayout {
        state_seq: 12,
        ..Default::default()
    };
    assert!(synced_screen(Some(&layout), 11).is_none());
    assert!(synced_screen(Some(&layout), 13).is_none());
    assert_eq!(synced_screen(Some(&layout), 12), Some(&layout));
    assert!(synced_screen(None, 12).is_none());
}

#[test]
fn reload_and_missing_screen_drop_stale_geometry_at_repeated_seq() {
    let dir = std::env::temp_dir().join("pukey_helper_reload_reset_test");
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let log_path = dir.join("engine.log");
    let screen_path = dir.join("screen.json");
    let advice_path = dir.join("advice.json");
    let reload = ReloadTracker::new();
    let data = GameData::load_embedded().unwrap();
    let net = CpuNet::new_deterministic_for_test();
    let env = WorkerEnv {
        data: &data,
        net: &net,
        screen_path: &screen_path,
        advice_path: &advice_path,
        log_path: &log_path,
        reload: &reload,
    };

    let mut ws = WorkerState::new(0, None, None);

    fs::write(
        &screen_path,
        r#"{"state_seq":1,"viewport_w":1920,"viewport_h":1080}"#,
    )
    .unwrap();
    assert!(ws.poll_screen(&env));
    assert_eq!(
        synced_screen(ws.screen.as_ref(), 1).unwrap().viewport_w,
        1920
    );

    // Deleting screen.json on reload must invalidate cached screen at repeated seq=1.
    fs::remove_file(&screen_path).unwrap();
    assert!(ws.poll_screen(&env));
    assert!(synced_screen(ws.screen.as_ref(), 1).is_none());

    // Simulate reload reset when cached screen, state, latch, and advice existed in memory.
    ws.screen = Some(ScreenLayout {
        state_seq: 1,
        viewport_w: 3840,
        viewport_h: 2160,
        ..Default::default()
    });
    ws.last_screen = r#"{"state_seq":1}"#.into();
    ws.last_raw = r#"{"seq":1}"#.into();
    ws.latch = Some((1, Action::UseCheck(0)));
    ws.visible = true;
    ws.board = 9;
    *ws.advice = make_status_advice(1, "ok", "active");
    ws.reset_for_reload(1, None, None);
    assert_eq!(ws.seen_reload, 1);
    assert!(ws.screen.is_none());
    assert!(ws.last_screen.is_empty());
    assert!(ws.last_raw.is_empty());
    assert!(ws.latch.is_none());
    assert_eq!(ws.advice.seq, 0);
    assert!(!ws.visible);
    assert_eq!(ws.board, 0);
    assert!(synced_screen(ws.screen.as_ref(), 1).is_none());

    let _ = fs::remove_dir_all(&dir);
}
