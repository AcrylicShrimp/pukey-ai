#![forbid(unsafe_code)]
use crate::{
    overlay::{OverlayContext, WinRateSnapshot, target},
    screen::ScreenLayout,
};
use anyhow::{Context, Result};
use pukey_engine::advisor::{AdviceOutput, AdvisorSession, LiveStateSnapshot, OverlayMode};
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
        let next_gen = guard.gen_id.wrapping_add(1);
        self.gen_id.store(next_gen, Ordering::Release);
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
        *guard = ReloadSnapshot {
            gen_id: next_gen,
            stale_state,
            stale_screen,
        };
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
            OverlayMode::Off,
            &OverlayContext {
                advice: &waiting,
                screen: None,
                latched_targeted: None,
                latched_equiv_slots: &[],
                win_rate: None,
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
        OverlayMode::Full,
        &OverlayContext {
            advice: &advice,
            screen: None,
            latched_targeted: None,
            latched_equiv_slots: &[],
            win_rate: None,
        },
    );
}

fn synced_screen(screen: Option<&ScreenLayout>, advice_seq: u64) -> Option<&ScreenLayout> {
    screen.filter(|s| s.state_seq == advice_seq)
}

fn render(mode: OverlayMode, ctx: &OverlayContext<'_>) {
    #[cfg(target_os = "windows")]
    crate::win_entry::update_overlay(&crate::overlay::build_overlay_model(mode, ctx));
    #[cfg(not(target_os = "windows"))]
    let _ = (mode, ctx);
}

#[allow(clippy::too_many_arguments)]
fn update_latch(
    latch: &mut Option<(u64, Action, Vec<usize>)>,
    board: u64,
    phase: &str,
    ok: bool,
    best: Option<(Action, &[usize])>,
    flight: bool,
    screen_synced: bool,
    preserve_hoh_latch: bool,
) {
    if latch
        .as_ref()
        .is_some_and(|(gen_id, _, _)| *gen_id != board)
    {
        *latch = None
    }
    if phase == "SelectGlass" && preserve_hoh_latch {
        if !matches!(latch, Some((_, Action::UseHeavenOrHell { .. }, _))) {
            *latch = None;
        }
        return;
    }
    if !matches!(phase, "TrickPhase" | "Resolving") {
        *latch = None;
        return;
    }
    // Hold any active target latch until screen geometry reflects `advice.seq` and flight ends.
    if !ok || (latch.is_some() && (flight || !screen_synced)) {
        return;
    }
    if let Some((act, equiv)) = best.filter(|&(act, _)| target(act).is_some()) {
        *latch = Some((board, act, equiv.to_vec()))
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

#[derive(Debug, Clone, Default)]
struct WinRateTracker {
    current: Option<WinRateSnapshot>,
    last_real_seq: u64,
    last_round: usize,
    last_in_shop: bool,
    crossed_shop_boundary: bool,
    last_was_terminal: bool,
    last_total_busts: Option<u16>,
    last_lp: Option<i32>,
    last_eval_key: Option<LiveStateSnapshot>,
}

impl WinRateTracker {
    fn current(&self) -> Option<WinRateSnapshot> {
        self.current
    }

    fn observe(&mut self, advice: &AdviceOutput, eval_key: &LiveStateSnapshot) {
        let is_terminal = advice.status == "terminal";
        let seq_regressed =
            advice.seq > 0 && self.last_real_seq > 0 && advice.seq < self.last_real_seq;
        let left_terminal = self.last_was_terminal && !is_terminal && advice.phase != "Idle";
        let round_regressed =
            self.current.is_some() && advice.round > 0 && advice.round < self.last_round;
        if advice.phase == "Idle" || seq_regressed || left_terminal || round_regressed {
            *self = Self::default();
            if advice.phase == "Idle" {
                if advice.seq > 0 {
                    self.last_real_seq = advice.seq;
                }
                return;
            }
        }
        if advice.seq > 0 {
            self.last_real_seq = advice.seq;
        }
        let in_shop = advice.phase == "SoulShop";
        let is_real_combat = matches!(
            advice.phase.as_str(),
            "BoardReroll" | "TrickPhase" | "SelectGlass" | "DiscardExcess" | "FamRuleSuggest"
        );
        if self.current.is_some()
            && ((in_shop && !self.last_in_shop) || (is_real_combat && self.last_in_shop))
        {
            self.crossed_shop_boundary = true;
        }
        let Some(ev) = &advice.eval else {
            return;
        };
        let Some(fresh) = WinRateSnapshot::from_eval(ev, advice.round) else {
            return;
        };
        if self.last_eval_key.as_ref() == Some(eval_key) {
            return;
        }
        let (delta_round_win, delta_clear) = if let Some(prev) = self.current {
            let bust_changed = match (self.last_total_busts, eval_key.total_busts) {
                (Some(prev_b), Some(cur_b)) => cur_b != prev_b,
                _ => self.last_lp.is_some_and(|prev_lp| eval_key.lp < prev_lp),
            };
            let same_round_ctx = advice.round == self.last_round
                && in_shop == self.last_in_shop
                && !self.crossed_shop_boundary
                && !bust_changed;
            (
                same_round_ctx.then_some(fresh.round_win - prev.round_win),
                Some(fresh.clear - prev.clear),
            )
        } else {
            (None, None)
        };
        self.current = Some(WinRateSnapshot {
            round_win: fresh.round_win,
            clear: fresh.clear,
            delta_round_win,
            delta_clear,
            round: advice.round,
        });
        self.last_round = advice.round;
        self.last_in_shop = in_shop;
        self.crossed_shop_boundary = false;
        self.last_was_terminal = is_terminal;
        self.last_total_busts = eval_key.total_busts;
        self.last_lp = Some(eval_key.lp);
        self.last_eval_key = Some(eval_key.clone());
    }
}

fn normalize_eval_key(data: &GameData, snap: &LiveStateSnapshot) -> LiveStateSnapshot {
    let mut key = snap.clone();
    key.seq = 0;
    key.overlay_mode = OverlayMode::Full;
    key.hook_events.clear();
    key.force_shop_advise = false;
    key.ui_reroll_cost = None;
    key.fam_rule_gauge_known = None;
    if key.phase == "BoardReroll" {
        key.dealt_drink_ids =
            match pukey_engine::advisor::resolved_board_reroll_deal_ids(data, snap) {
                Some([a, b, c]) => [Some(a), Some(b), Some(c)],
                None => [None; 3],
            };
        key.glasses = Default::default();
    }
    if key.phase != "DiscardExcess" {
        for hc in &mut key.hand {
            hc.selected = false;
        }
        key.discard_selection_uncertain = false;
    }
    key.unlocked_drink_ids.sort_unstable();
    key.owned_unique_soul_ids.sort();
    key.active_fam_rule_ids.sort_unstable();
    key
}

struct ProcessedState {
    advice: Box<AdviceOutput>,
    overlay_mode: OverlayMode,
    board: u64,
    clear_latch: bool,
    preserve_hoh_latch: bool,
    game_key: Box<LiveStateSnapshot>,
}

enum StateProcessOutcome {
    Ok(ProcessedState),
    ParseErr(serde_json::Error),
    Panic(OverlayMode, String),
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
    let overlay_mode = snap.overlay_mode;
    let clear_latch = snap.hoh_board_unattributed
        || (!snap.hoh_attribution_ambiguous && snap.has_missing_opened_glass_id());
    let preserve_hoh_latch = snap.phase == "SelectGlass"
        && snap.hoh_attribution_ambiguous
        && !snap.hoh_board_unattributed;
    let game_key = Box::new(normalize_eval_key(data, &snap));
    match catch_unwind(AssertUnwindSafe(|| {
        session.process_snapshot(data, net, &snap)
    })) {
        Ok(out) => StateProcessOutcome::Ok(ProcessedState {
            advice: Box::new(out),
            overlay_mode,
            board: snap.board_gen,
            clear_latch,
            preserve_hoh_latch,
            game_key,
        }),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic".to_string()
            };
            StateProcessOutcome::Panic(overlay_mode, msg)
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
    overlay_mode: OverlayMode,
    board: u64,
    clear_latch: bool,
    preserve_hoh_latch: bool,
    game_key: Option<Box<LiveStateSnapshot>>,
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
    overlay_mode: OverlayMode,
    win_rate: WinRateTracker,
    board: u64,
    clear_latch: bool,
    preserve_hoh_latch: bool,
    latch: Option<(u64, Action, Vec<usize>)>,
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
            overlay_mode: OverlayMode::Off,
            win_rate: WinRateTracker::default(),
            board: 0,
            clear_latch: false,
            preserve_hoh_latch: false,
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
        FRender: FnMut(OverlayMode, &OverlayContext<'_>),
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
            self.overlay_mode = commit.overlay_mode;
            self.board = commit.board;
            self.clear_latch = commit.clear_latch;
            self.preserve_hoh_latch = commit.preserve_hoh_latch;
            if let Some(eval_key) = commit.game_key {
                self.win_rate.observe(&self.advice, &eval_key);
            }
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
            let best_target = self
                .advice
                .best_action
                .as_ref()
                .and_then(|r| Some((Action::from_index(r.action)?, r.equiv_slots.as_slice())));
            update_latch(
                &mut self.latch,
                self.board,
                &self.advice.phase,
                self.advice.status == "ok",
                best_target,
                flight,
                screen_synced,
                self.preserve_hoh_latch,
            );
        }
        on_render(
            self.overlay_mode,
            &OverlayContext {
                advice: &self.advice,
                screen: active_screen,
                latched_targeted: self.latch.as_ref().map(|(_, act, _)| *act),
                latched_equiv_slots: self.latch.as_ref().map_or(&[], |(_, _, eq)| eq.as_slice()),
                win_rate: self.win_rate.current(),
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
        FRender: FnMut(OverlayMode, &OverlayContext<'_>),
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
                            StateProcessOutcome::Ok(processed) => Some((
                                processed.advice,
                                processed.overlay_mode,
                                processed.board,
                                processed.clear_latch,
                                processed.preserve_hoh_latch,
                                Some(processed.game_key),
                            )),
                            StateProcessOutcome::ParseErr(err)
                                if self.err_tracker.record_error(&read.raw) =>
                            {
                                Some((
                                    Box::new(make_status_advice(
                                        0,
                                        "error",
                                        format!("Malformed state.json: {err}"),
                                    )),
                                    self.overlay_mode,
                                    self.board,
                                    true,
                                    false,
                                    None,
                                ))
                            }
                            StateProcessOutcome::ParseErr(_) => None,
                            StateProcessOutcome::Panic(mode, msg) => {
                                self.session = AdvisorSession::new();
                                Some((
                                    Box::new(make_status_advice(
                                        0,
                                        "error",
                                        format!("Internal advisor panic: {msg}"),
                                    )),
                                    mode,
                                    self.board,
                                    true,
                                    false,
                                    None,
                                ))
                            }
                        };
                        if env.reload.current_gen() != self.seen_reload {
                            return true;
                        }
                        if let Some((
                            advice,
                            overlay_mode,
                            board,
                            clear_latch,
                            preserve_hoh_latch,
                            game_key,
                        )) = result
                        {
                            pending_commit = Some(PendingStateCommit {
                                raw: read.raw,
                                advice,
                                overlay_mode,
                                board,
                                clear_latch,
                                preserve_hoh_latch,
                                game_key,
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
                    let log_msg = format!(
                        "Failed to load {}: {err:#}. Place a valid v14 .pukey model file there or update `model` in config.json.",
                        model_path.display()
                    );
                    if last_model_err.as_deref() != Some(log_msg.as_str()) {
                        append_log(&log_path, &log_msg);
                        show_startup_error("Failed to load v14 model (see engine.log)");
                        last_model_err = Some(log_msg);
                    }
                }
            }
        } else {
            let log_msg = format!(
                "Missing model weights: place a v14 .pukey file at {} (or set `model` in config.json)",
                model_path.display()
            );
            if last_model_err.as_deref() != Some(log_msg.as_str()) {
                append_log(&log_path, &log_msg);
                show_startup_error("Missing v14 model.pukey (see engine.log)");
                last_model_err = Some(log_msg);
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

        let (out, overlay_mode) = match process_state_guarded(&mut session, &data, &net, &raw) {
            StateProcessOutcome::Ok(p) => (*p.advice, p.overlay_mode),
            StateProcessOutcome::ParseErr(err) => panic!("unexpected parse error: {err}"),
            StateProcessOutcome::Panic(_, msg) => panic!("unexpected panic: {msg}"),
        };
        assert_eq!(out.status, "ok");
        assert!(out.best_action.is_some());
        assert_eq!(overlay_mode, OverlayMode::Full);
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
        let mut renders: Vec<(OverlayMode, u64, Option<i32>)> = Vec::new();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(OverlayMode::Full, 1, Some(1920))]);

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
                |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
            ));
        }
        assert_eq!(ws.seen_reload, 1);
        assert_eq!(ws.overlay_mode, OverlayMode::Off);
        assert_eq!(ws.advice.seq, 0);
        assert_eq!(ws.advice.status, "waiting");
        assert!(ws.screen.is_none());
        assert!(!advice_path.exists());
        assert_eq!(renders, vec![(OverlayMode::Off, 0, None)]);

        // Publishing fresh state.json (even with repeated seq=1) activates the new session.
        fs::write(&state_path, &state_raw).unwrap();
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(advice_path.exists());
        assert_eq!(
            renders,
            vec![(OverlayMode::Off, 0, None), (OverlayMode::Full, 1, None)]
        );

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
        let mut renders: Vec<(OverlayMode, u64, Option<i32>)> = Vec::new();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(ws.overlay_mode, OverlayMode::Off);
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
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(ws.overlay_mode, OverlayMode::Full);
        assert_eq!(ws.advice.seq, 1);
        assert!(ws.stale_state.is_none());
        assert!(ws.stale_screen.is_none());
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(OverlayMode::Full, 1, Some(3840))]);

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
        let mut renders: Vec<(OverlayMode, u64, Option<i32>)> = Vec::new();
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(renders, vec![(OverlayMode::Full, 1, Some(1920))]);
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
                |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
            ));
            assert_eq!(ws.overlay_mode, OverlayMode::Off);
            assert_eq!(ws.advice.seq, 0);
            assert!(ws.screen.is_none());
            assert!(!advice_path.exists());
            assert_eq!(renders, vec![(OverlayMode::Off, 0, None)]);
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
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(ws.overlay_mode, OverlayMode::Full);
        assert_eq!(ws.advice.seq, 1);
        assert!(advice_path.exists());
        assert_eq!(*renders.last().unwrap(), (OverlayMode::Full, 1, Some(3840)));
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
        let mut renders: Vec<(OverlayMode, u64, Option<i32>)> = Vec::new();

        // Worker opens and reads old file A, then Lua replaces state.json on disk with B before
        // poll_once evaluates staleness on read_a. Same-handle stamp must still suppress A.
        assert!(!ws.poll_once(
            &env,
            || {
                let read_a = read_file_with_stamp(&state_path)?;
                fs::write(&state_path, &new_state_raw)?;
                Ok(read_a)
            },
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(ws.overlay_mode, OverlayMode::Off);
        assert_eq!(ws.advice.seq, 0);
        assert!(!advice_path.exists());
        assert!(renders.is_empty());

        // Next poll reads new file B and processes it cleanly.
        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(ws.overlay_mode, OverlayMode::Full);
        assert_eq!(ws.advice.seq, 1);
        assert!(advice_path.exists());
        assert_eq!(renders, vec![(OverlayMode::Full, 1, None)]);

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
        let StateProcessOutcome::Ok(p) =
            process_state_guarded(&mut ws.session, &data, &net, &state_raw)
        else {
            panic!("expected valid processed state");
        };
        let commit = PendingStateCommit {
            raw: state_raw,
            advice: p.advice,
            overlay_mode: p.overlay_mode,
            board: p.board,
            clear_latch: p.clear_latch,
            preserve_hoh_latch: p.preserve_hoh_latch,
            game_key: Some(p.game_key),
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
        let mut renders: Vec<(OverlayMode, u64, Option<i32>)> = Vec::new();

        assert!(!ws.poll_once(
            &env,
            || read_file_with_stamp(&state_path),
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert_eq!(renders, vec![(OverlayMode::Full, 1, Some(1920))]);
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
                |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
            ));
            assert_eq!(ws.overlay_mode, OverlayMode::Off);
            assert_eq!(ws.advice.seq, 0);
            assert_eq!(ws.advice.status, "waiting");
            assert!(ws.screen.is_none());
            assert!(!advice_path.exists());
            assert_eq!(renders, vec![(OverlayMode::Off, 0, None)]);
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
            |mode, ctx| renders.push((mode, ctx.advice.seq, ctx.screen.map(|s| s.viewport_w))),
        ));
        assert!(advice_path.exists());
        assert_eq!(ws.overlay_mode, OverlayMode::Full);
        assert_eq!(ws.advice.seq, 1);
        assert_eq!(*renders.last().unwrap(), (OverlayMode::Full, 1, Some(3840)));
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
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((act, &[1])),
        false,
        true,
        false,
    );
    update_latch(&mut l, 1, "Resolving", false, None, true, true, false);
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((Action::EndTrickPhase, &[])),
        true,
        true,
        false,
    );
    assert_eq!(l, Some((1, act, vec![1])));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((Action::EndTrickPhase, &[])),
        false,
        true,
        false,
    );
    assert_eq!(l, None);

    // State-first and screen-first poll order must both keep a latched HoH until `screen_synced`
    // matches `advice.seq` and clears flight.
    l = Some((1, hoh, vec![0, 2]));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((Action::EndTrickPhase, &[])),
        false,
        false,
        false,
    );
    assert_eq!(l, Some((1, hoh, vec![0, 2])));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((act, &[1])),
        false,
        false,
        false,
    );
    assert_eq!(l, Some((1, hoh, vec![0, 2])));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((Action::EndTrickPhase, &[])),
        true,
        true,
        false,
    );
    assert_eq!(l, Some((1, hoh, vec![0, 2])));
    update_latch(
        &mut l,
        1,
        "TrickPhase",
        true,
        Some((Action::EndTrickPhase, &[])),
        false,
        true,
        false,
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
    ws.latch = Some((1, hoh, vec![0]));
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
    let StateProcessOutcome::Ok(p1) =
        process_state_guarded(&mut ws.session, &data, &net, &pending_raw)
    else {
        panic!("expected Ok outcome for active HoH pending snapshot");
    };
    assert_eq!(p1.advice.status, "waiting");
    assert!(!p1.clear_latch);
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
            advice: p1.advice,
            overlay_mode: p1.overlay_mode,
            board: p1.board,
            clear_latch: p1.clear_latch,
            preserve_hoh_latch: p1.preserve_hoh_latch,
            game_key: Some(p1.game_key),
        }),
        |_, _| {},
    );
    assert_eq!(ws.latch, Some((1, hoh, vec![0])));

    snap.seq = 11;
    snap.hoh_attribution_ambiguous = false;
    snap.hoh_board_unattributed = false;
    let missing_id_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(p2) =
        process_state_guarded(&mut ws.session, &data, &net, &missing_id_raw)
    else {
        panic!("expected Ok outcome for missing-ID snapshot");
    };
    assert_eq!(p2.advice.status, "waiting");
    assert!(p2.clear_latch);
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
            advice: p2.advice,
            overlay_mode: p2.overlay_mode,
            board: p2.board,
            clear_latch: p2.clear_latch,
            preserve_hoh_latch: p2.preserve_hoh_latch,
            game_key: Some(p2.game_key),
        }),
        |mode, ctx| {
            captured_model = Some(crate::overlay::build_overlay_model(mode, ctx));
        },
    );
    assert_eq!(ws.latch, None);
    let model = captured_model.unwrap();
    assert!(model.banner.is_none());
    assert!(model.boxes.is_empty());

    // Standalone `hoh_board_unattributed = true` also clears latch immediately.
    ws.latch = Some((1, hoh, vec![0]));
    snap.seq = 12;
    snap.glasses[0].opened = false;
    snap.hoh_board_unattributed = true;
    let unattr_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(p3) =
        process_state_guarded(&mut ws.session, &data, &net, &unattr_raw)
    else {
        panic!("expected Ok outcome for unattributed snapshot");
    };
    assert!(p3.clear_latch);
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: unattr_raw,
            advice: p3.advice,
            overlay_mode: p3.overlay_mode,
            board: p3.board,
            clear_latch: p3.clear_latch,
            preserve_hoh_latch: p3.preserve_hoh_latch,
            game_key: Some(p3.game_key),
        }),
        |_, _| {},
    );
    assert_eq!(ws.latch, None);

    // Last-card HoH entering SelectGlass with hoh_attribution_ambiguous=true keeps the HoH latch
    // and renders STOP ON HEAVEN + GLASS 1 OR 3 (L/R) on the coinflip banner, then clears once
    // attribution resolves or fails or the board changes.
    ws.latch = Some((1, hoh, vec![0, 2]));
    snap.seq = 13;
    snap.phase = "SelectGlass".to_string();
    snap.hoh_attribution_ambiguous = true;
    snap.hoh_board_unattributed = false;
    let sel_hoh_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(p4) =
        process_state_guarded(&mut ws.session, &data, &net, &sel_hoh_raw)
    else {
        panic!("expected Ok outcome for ambiguous SelectGlass HoH snapshot");
    };
    assert!(p4.preserve_hoh_latch);
    assert!(!p4.clear_latch);
    ws.screen = Some(ScreenLayout {
        state_seq: 13,
        hoh_coinflip_open: true,
        ..Default::default()
    });
    let mut hoh_model = None;
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: sel_hoh_raw,
            advice: p4.advice,
            overlay_mode: p4.overlay_mode,
            board: p4.board,
            clear_latch: p4.clear_latch,
            preserve_hoh_latch: p4.preserve_hoh_latch,
            game_key: Some(p4.game_key),
        }),
        |mode, ctx| {
            hoh_model = Some(crate::overlay::build_overlay_model(mode, ctx));
        },
    );
    assert_eq!(ws.latch, Some((1, hoh, vec![0, 2])));
    let banner = hoh_model.unwrap().banner.unwrap();
    assert_eq!(banner.headline, "STOP ON HEAVEN  (WATER -3)");
    assert_eq!(
        banner.subline.as_deref(),
        Some("Target: GLASS 1 OR 3 (L/R)")
    );

    // Attribution resolved (`ambiguous=false`) clears the HoH latch.
    snap.seq = 14;
    snap.hoh_attribution_ambiguous = false;
    let resolved_raw = serde_json::to_string(&snap).unwrap();
    let StateProcessOutcome::Ok(p5) =
        process_state_guarded(&mut ws.session, &data, &net, &resolved_raw)
    else {
        panic!("expected Ok outcome for resolved SelectGlass snapshot");
    };
    assert!(!p5.preserve_hoh_latch);
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: resolved_raw,
            advice: p5.advice,
            overlay_mode: p5.overlay_mode,
            board: p5.board,
            clear_latch: p5.clear_latch,
            preserve_hoh_latch: p5.preserve_hoh_latch,
            game_key: Some(p5.game_key),
        }),
        |_, _| {},
    );
    assert_eq!(ws.latch, None);

    // Non-HoH latch is NOT preserved under preserve_hoh_latch=true.
    l = Some((1, act, vec![1]));
    update_latch(&mut l, 1, "SelectGlass", true, None, true, true, true);
    assert_eq!(l, None);
    let _ = fs::remove_dir_all(&dir);

    l = Some((1, act, vec![1]));
    update_latch(&mut l, 2, "Resolving", false, None, true, false, false);
    assert_eq!(l, None);
    l = Some((1, act, vec![1]));
    update_latch(&mut l, 1, "SelectGlass", true, None, false, false, false);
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
    ws.latch = Some((1, Action::UseCheck(0), vec![0]));
    ws.overlay_mode = OverlayMode::Full;
    let data = GameData::load_embedded().unwrap();
    let st = pukey_sim::ChallengeState::new(&data, 1);
    let key = normalize_eval_key(
        &data,
        &pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1),
    );
    ws.win_rate.observe(
        &AdviceOutput {
            eval: Some(pukey_engine::advisor::EvalSnapshot {
                p_clear: 0.9,
                p_nd: 0.6,
                p_win_round: 0.95,
                expected_toasts: 1.0,
            }),
            ..make_status_advice(1, "ok", "active")
        },
        &key,
    );
    ws.board = 9;
    *ws.advice = make_status_advice(1, "ok", "active");
    ws.reset_for_reload(1, None, None);
    assert_eq!(ws.seen_reload, 1);
    assert!(ws.screen.is_none());
    assert!(ws.last_screen.is_empty());
    assert!(ws.last_raw.is_empty());
    assert!(ws.latch.is_none());
    assert_eq!(ws.advice.seq, 0);
    assert_eq!(ws.overlay_mode, OverlayMode::Off);
    assert!(ws.win_rate.current().is_none());
    assert!(ws.win_rate.last_eval_key.is_none());
    assert_eq!(ws.board, 0);
    assert!(synced_screen(ws.screen.as_ref(), 1).is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn win_rate_tracker_handles_waits_non_eval_fields_shop_retry_and_terminal_reset() {
    use pukey_engine::advisor::EvalSnapshot;

    let data = GameData::load_embedded().unwrap();
    let make_key = |round: usize, phase: &str, alc: i32| {
        let mut st = pukey_sim::ChallengeState::new(&data, 123);
        st.round = round;
        st.player_alcohol = alc;
        let mut snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
        snap.phase = phase.to_string();
        normalize_eval_key(&data, &snap)
    };
    let make_adv = |seq: u64, round: usize, phase: &str, eval: Option<(f32, f32)>| AdviceOutput {
        seq,
        status: if phase == "TerminalCleared" || phase == "TerminalFailed" {
            "terminal"
        } else if eval.is_some() {
            "ok"
        } else {
            "waiting"
        }
        .to_string(),
        message: String::new(),
        warning: None,
        round,
        phase: phase.to_string(),
        eval: eval.map(|(p_win_round, p_clear)| EvalSnapshot {
            p_win_round,
            p_clear,
            p_nd: 0.5,
            expected_toasts: 1.0,
        }),
        best_action: None,
        recommendations: Vec::new(),
        slots: Vec::new(),
        shop: None,
        search_ms: 0.0,
    };

    let mut tr = WinRateTracker::default();
    assert!(tr.current().is_none());

    let key_a = make_key(3, "TrickPhase", 0);
    let key_b = make_key(3, "SelectGlass", 2);
    let key_c = make_key(3, "TrickPhase", 4);
    let key_wait = make_key(3, "Resolving", 2);

    // Baseline -> B creates non-zero deltas.
    tr.observe(&make_adv(1, 3, "TrickPhase", Some((0.80, 0.90))), &key_a);
    assert_eq!(
        tr.current(),
        Some(WinRateSnapshot {
            round_win: 0.80,
            clear: 0.90,
            delta_round_win: None,
            delta_clear: None,
            round: 3,
        })
    );
    tr.observe(&make_adv(2, 3, "SelectGlass", Some((0.65, 0.86))), &key_b);
    let after_b = tr.current().unwrap();
    assert!((after_b.delta_round_win.unwrap() - (-0.15)).abs() < 1e-5);
    assert!((after_b.delta_clear.unwrap() - (-0.04)).abs() < 1e-5);

    // A -> B -> Resolving -> B preserves B's deltas (not zeroed).
    tr.observe(&make_adv(3, 3, "Resolving", None), &key_wait);
    assert_eq!(tr.current(), Some(after_b));
    tr.observe(&make_adv(4, 3, "SelectGlass", Some((0.65, 0.86))), &key_b);
    assert_eq!(tr.current(), Some(after_b));

    // Non-finite eval does not replace last valid snapshot or eval key.
    tr.observe(
        &make_adv(5, 3, "SelectGlass", Some((f32::NAN, 0.5))),
        &key_c,
    );
    assert_eq!(tr.current(), Some(after_b));

    // A -> B -> Resolving -> C computes C - B.
    tr.observe(&make_adv(6, 3, "TrickPhase", Some((0.75, 0.88))), &key_c);
    let after_c = tr.current().unwrap();
    assert!((after_c.delta_round_win.unwrap() - 0.10).abs() < 1e-5);
    assert!((after_c.delta_clear.unwrap() - 0.02).abs() < 1e-5);

    // R9 combat -> LoseShop scanning (no eval) -> R9 combat retry clears delta_round_win, keeps delta_clear.
    let key_r9_a = make_key(9, "TrickPhase", 1);
    let key_r9_shop = make_key(9, "SoulShop", 1);
    let key_r9_retry = make_key(9, "BoardReroll", 0);
    tr.observe(
        &make_adv(10, 9, "TrickPhase", Some((0.50, 0.80))),
        &key_r9_a,
    );
    tr.observe(&make_adv(11, 9, "SoulShop", None), &key_r9_shop);
    assert_eq!(tr.current().unwrap().round, 9);
    tr.observe(
        &make_adv(12, 9, "BoardReroll", Some((0.70, 0.72))),
        &key_r9_retry,
    );
    let after_retry = tr.current().unwrap();
    assert!(after_retry.delta_round_win.is_none());
    assert!((after_retry.delta_clear.unwrap() - (-0.08)).abs() < 1e-5);

    // Seq regression 10 (eval) -> 12 (mode toggle / wait) -> 11 (same key) resets tracker cleanly.
    let key_s10 = make_key(10, "BoardReroll", 0);
    tr.observe(
        &make_adv(10, 10, "BoardReroll", Some((0.90, 0.90))),
        &key_s10,
    );
    tr.observe(&make_adv(12, 10, "BoardReroll", None), &key_s10);
    tr.observe(
        &make_adv(11, 10, "BoardReroll", Some((0.88, 0.85))),
        &key_s10,
    );
    let after_seq_reg = tr.current().unwrap();
    assert_eq!(after_seq_reg.round_win, 0.88);
    assert_eq!(after_seq_reg.clear, 0.85);
    assert!(after_seq_reg.delta_round_win.is_none());
    assert!(after_seq_reg.delta_clear.is_none());

    // Transient Resolving inside SoulShop does NOT clear Round Win delta on recovery or next eval.
    let key_shop_b = make_key(9, "SoulShop", 10);
    let key_shop_c = make_key(9, "SoulShop", 20);
    let key_shop_wait = make_key(9, "Resolving", 10);
    tr.observe(
        &make_adv(20, 9, "SoulShop", Some((0.60, 0.80))),
        &key_shop_b,
    );
    tr.observe(&make_adv(21, 9, "Resolving", None), &key_shop_wait);
    tr.observe(
        &make_adv(22, 9, "SoulShop", Some((0.60, 0.80))),
        &key_shop_b,
    );
    tr.observe(
        &make_adv(23, 9, "SoulShop", Some((0.72, 0.85))),
        &key_shop_c,
    );
    let after_shop_c = tr.current().unwrap();
    assert!((after_shop_c.delta_round_win.unwrap() - 0.12).abs() < 1e-5);
    assert!((after_shop_c.delta_clear.unwrap() - 0.05).abs() < 1e-5);

    // Direct SoulShop B -> Resolving -> SoulShop C (without intermediate B) also preserves delta.
    let key_shop_d = make_key(9, "SoulShop", 30);
    tr.observe(&make_adv(24, 9, "Resolving", None), &key_shop_wait);
    tr.observe(
        &make_adv(25, 9, "SoulShop", Some((0.66, 0.83))),
        &key_shop_d,
    );
    let after_shop_d = tr.current().unwrap();
    assert!((after_shop_d.delta_round_win.unwrap() - (-0.06)).abs() < 1e-5);
    assert!((after_shop_d.delta_clear.unwrap() - (-0.02)).abs() < 1e-5);

    // TerminalFailed -> F8 keeps 0%; TerminalFailed -> Resolving -> BoardReroll resets without Idle.
    let key_term = make_key(1, "TerminalFailed", 15);
    tr.observe(
        &make_adv(40, 1, "TerminalFailed", Some((0.0, 0.0))),
        &key_term,
    );
    assert_eq!(tr.current().unwrap().clear, 0.0);
    tr.observe(
        &make_adv(41, 1, "TerminalFailed", Some((0.0, 0.0))),
        &key_term,
    );
    assert_eq!(tr.current().unwrap().clear, 0.0);
    let key_new_wait = make_key(1, "Resolving", 0);
    let key_new_board = make_key(1, "BoardReroll", 0);
    tr.observe(&make_adv(42, 1, "Resolving", None), &key_new_wait);
    assert!(tr.current().is_none());
    tr.observe(
        &make_adv(43, 1, "BoardReroll", Some((0.96, 0.97))),
        &key_new_board,
    );
    let new_run = tr.current().unwrap();
    assert_eq!(new_run.round_win, 0.96);
    assert!(new_run.delta_round_win.is_none());
    assert!(new_run.delta_clear.is_none());

    // Same-round retry after empty Lose-Shop (total_busts increment without SoulShop) clears
    // delta_round_win while keeping delta_clear.
    let mut key_r11_before = make_key(11, "TrickPhase", 3);
    key_r11_before.total_busts = Some(0);
    let mut key_r11_after = make_key(11, "BoardReroll", 0);
    key_r11_after.total_busts = Some(1);
    tr.observe(
        &make_adv(50, 11, "TrickPhase", Some((0.55, 0.82))),
        &key_r11_before,
    );
    tr.observe(
        &make_adv(51, 11, "BoardReroll", Some((0.68, 0.74))),
        &key_r11_after,
    );
    let after_direct_bust = tr.current().unwrap();
    assert!(after_direct_bust.delta_round_win.is_none());
    assert!((after_direct_bust.delta_clear.unwrap() - (-0.08)).abs() < 1e-5);

    // One-sided missing total_busts with LP drop also suppresses delta_round_win.
    for (prev_b, cur_b, seq_base) in [(Some(0), None, 60u64), (None, Some(1), 70u64)] {
        let mut kb = make_key(12, "TrickPhase", 1);
        kb.lp = 1;
        kb.total_busts = prev_b;
        let mut ka = make_key(12, "BoardReroll", 0);
        ka.lp = 0;
        ka.total_busts = cur_b;
        tr.observe(
            &make_adv(seq_base, 12, "TrickPhase", Some((0.55, 0.82))),
            &kb,
        );
        tr.observe(
            &make_adv(seq_base + 1, 12, "BoardReroll", Some((0.68, 0.74))),
            &ka,
        );
        let cur = tr.current().unwrap();
        assert!(
            cur.delta_round_win.is_none(),
            "expected delta_round_win suppressed for ({prev_b:?}, {cur_b:?}) with lp 1->0"
        );
        assert!((cur.delta_clear.unwrap() - (-0.08)).abs() < 1e-5);
    }

    // normalize_eval_key preserves pending_next_round_soul_ids order.
    let mut ordered_snap = make_key(11, "SoulShop", 0);
    ordered_snap.pending_next_round_soul_ids =
        vec!["SOULS_Z_LAST".to_string(), "SOULS_A_FIRST".to_string()];
    assert_eq!(
        normalize_eval_key(&data, &ordered_snap).pending_next_round_soul_ids,
        vec!["SOULS_Z_LAST".to_string(), "SOULS_A_FIRST".to_string()]
    );

    // Idle clears snapshot completely.
    tr.observe(&make_adv(44, 1, "Idle", None), &make_key(1, "Idle", 0));
    assert!(tr.current().is_none());
}

#[test]
fn mode_and_non_eval_updates_preserve_nonzero_deltas_and_error_modes() {
    let dir = std::env::temp_dir().join("pukey_helper_mode_toggle_test");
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

    // Seed non-zero deltas directly in tracker, paired with the normalized key of `snap`.
    let st = pukey_sim::ChallengeState::new(&data, 123);
    let mut snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 2, 1);
    let seeded_key = normalize_eval_key(&data, &snap);
    let expected_wr = WinRateSnapshot {
        round_win: 0.72,
        clear: 0.84,
        delta_round_win: Some(-0.18),
        delta_clear: Some(-0.06),
        round: snap.round,
    };
    ws.win_rate.current = Some(expected_wr);
    ws.win_rate.last_real_seq = 2;
    ws.win_rate.last_round = snap.round;
    ws.win_rate.last_eval_key = Some(seeded_key);

    // Cycling F8 + combat F7 + ui_reroll_cost + fam_rule_gauge_known + BoardReroll glasses +
    // hook_events + reordered owned_unique_soul_ids must ALL preserve the non-zero deltas.
    snap.owned_unique_soul_ids = vec![
        "SOULS_UNIQUE_WRATH01".to_string(),
        "SOULS_UNIQUE_PRIDE01".to_string(),
    ];
    let mut ws_key = normalize_eval_key(&data, &snap);
    ws_key.owned_unique_soul_ids.sort();
    ws.win_rate.last_eval_key = Some(ws_key);

    for (seq, mode, mutate) in [
        (3u64, OverlayMode::WinRate, 0),
        (4, OverlayMode::Off, 1),
        (5, OverlayMode::Full, 2),
        (6, OverlayMode::Full, 3),
    ] {
        snap.seq = seq;
        snap.overlay_mode = mode;
        match mutate {
            0 => snap.force_shop_advise = true,
            1 => snap.ui_reroll_cost = Some(50),
            2 => {
                snap.fam_rule_gauge_known = Some(false);
                snap.glasses[0].opened = true;
                snap.hook_events = vec!["BP:PlayDrinkToBoard:Activate".to_string()];
            }
            _ => snap.owned_unique_soul_ids.reverse(),
        }
        let raw = serde_json::to_string(&snap).unwrap();
        let StateProcessOutcome::Ok(p) = process_state_guarded(&mut ws.session, &data, &net, &raw)
        else {
            panic!("expected Ok");
        };
        let mut rendered = None;
        ws.commit_and_render(
            &env,
            true,
            Some(PendingStateCommit {
                raw,
                advice: p.advice,
                overlay_mode: p.overlay_mode,
                board: p.board,
                clear_latch: p.clear_latch,
                preserve_hoh_latch: p.preserve_hoh_latch,
                game_key: Some(p.game_key),
            }),
            |m, ctx| {
                rendered = Some(crate::overlay::build_overlay_model(m, ctx));
            },
        );
        let model = rendered.unwrap();
        assert_eq!(ws.win_rate.current(), Some(expected_wr));
        assert_eq!(model.visible, mode != OverlayMode::Off);
        if mode == OverlayMode::WinRate {
            assert!(model.boxes.is_empty() && model.pills.is_empty() && model.banner.is_none());
            assert_eq!(model.hud.footer, "Win Rate Only  |  [F8] Cycle");
        }
    }

    // Parse error repeated 3 times while in OverlayMode::Off keeps overlay hidden.
    ws.overlay_mode = OverlayMode::Off;
    ws.last_raw.clear();
    let bad = "{invalid";
    for _ in 0..3 {
        let _ = ws.poll_once(
            &env,
            || {
                Ok(FileRead {
                    raw: bad.to_string(),
                    stamp: None,
                })
            },
            |_, _| {},
        );
    }
    assert_eq!(ws.overlay_mode, OverlayMode::Off);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn trick_animation_resolving_suppresses_overlays_freezes_win_rate_and_preserves_latch() {
    let dir = std::env::temp_dir().join("pukey_helper_trick_anim_resolving_test");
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
    let st = pukey_sim::ChallengeState::new(&data, 7);
    let mut snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, 1, 1);
    snap.phase = "TrickPhase".to_string();
    let base_key = normalize_eval_key(&data, &snap);
    let rect = crate::screen::ScreenRect {
        x0: 10.0,
        y0: 20.0,
        x1: 60.0,
        y1: 120.0,
    };
    let glass = crate::screen::ScreenGlass {
        rect,
        label_x: 35.0,
        label_y: 10.0,
    };

    let hoh = Action::UseHeavenOrHell {
        slot: 0,
        want_hell: false,
    };
    let rec = pukey_engine::advisor::ActionRecommendation {
        action: hoh.to_index(),
        label: "Heaven or Hell Glass 1".to_string(),
        slot: Some(0),
        equiv_slots: vec![0],
        prob: 1.0,
        p_clear: 0.974,
        p_nd: 0.65,
        p_win_round: 0.938,
        expected_toasts: 1.0,
    };
    let advice1 = Box::new(AdviceOutput {
        seq: 1,
        status: "ok".to_string(),
        message: rec.label.clone(),
        warning: None,
        round: 3,
        phase: "TrickPhase".to_string(),
        eval: Some(pukey_engine::advisor::EvalSnapshot {
            p_clear: 0.974,
            p_nd: 0.65,
            p_win_round: 0.938,
            expected_toasts: 1.0,
        }),
        best_action: Some(rec.clone()),
        recommendations: vec![rec],
        slots: vec![pukey_engine::advisor::SlotBeliefSummary {
            slot: 0,
            intact: true,
            opened: false,
            first_pick: false,
            mult: 1,
            certain: false,
            expected_alc: 3.0,
            p_player_bust: 0.33,
            p_fam_kill: 0.0,
            top_drinks: vec![],
        }],
        shop: None,
        search_ms: 1.0,
    });
    ws.screen = Some(ScreenLayout {
        state_seq: 1,
        viewport_w: 1920,
        viewport_h: 1080,
        glasses: [Some(glass), None, None],
        right_button: Some(rect),
        ..Default::default()
    });
    let mut rendered = None;
    ws.commit_and_render(
        &env,
        true,
        Some(PendingStateCommit {
            raw: "{}".into(),
            advice: advice1,
            overlay_mode: OverlayMode::Full,
            board: 1,
            clear_latch: false,
            preserve_hoh_latch: false,
            game_key: Some(Box::new(base_key.clone())),
        }),
        |m, ctx| rendered = Some(crate::overlay::build_overlay_model(m, ctx)),
    );
    let wr1 = ws.win_rate.current().expect("win_rate seeded");
    assert!((wr1.round_win - 0.938).abs() < 1e-6);
    assert!((wr1.clear - 0.974).abs() < 1e-6);
    assert_eq!(ws.latch.as_ref().map(|(_, a, _)| *a), Some(hoh));
    assert!(rendered.unwrap().banner.is_some());

    // Frame 2: Resolving + waiting_glass_select=true -> win_rate frozen, latch kept, BEST TARGET shown.
    let mut key2 = base_key.clone();
    key2.phase = "Resolving".to_string();
    let commit_resolving =
        |ws: &mut WorkerState, seq: u64, waiting_glass_select: bool, hoh_coinflip_open: bool| {
            ws.screen = Some(ScreenLayout {
                state_seq: seq,
                viewport_w: 1920,
                viewport_h: 1080,
                glasses: [Some(glass), None, None],
                waiting_glass_select,
                hoh_coinflip_open,
                ..Default::default()
            });
            let mut adv = make_status_advice(seq, "waiting", "Resolving turn...");
            adv.phase = "Resolving".to_string();
            adv.round = 3;
            let mut out = None;
            ws.commit_and_render(
                &env,
                true,
                Some(PendingStateCommit {
                    raw: "{}".into(),
                    advice: Box::new(adv),
                    overlay_mode: OverlayMode::Full,
                    board: 1,
                    clear_latch: false,
                    preserve_hoh_latch: false,
                    game_key: Some(Box::new(key2.clone())),
                }),
                |m, ctx| out = Some(crate::overlay::build_overlay_model(m, ctx)),
            );
            out.unwrap()
        };

    let m2 = commit_resolving(&mut ws, 2, true, false);
    assert_eq!(ws.win_rate.current(), Some(wr1));
    assert_eq!(ws.latch.as_ref().map(|(_, a, _)| *a), Some(hoh));
    assert!(
        m2.boxes
            .iter()
            .any(|b| b.badge.as_deref() == Some("BEST TARGET"))
    );
    assert!(m2.banner.is_some());

    // Frame 3: Resolving during WB_MainGame_RunSkill movie -> all overlays suppressed, latch & win_rate kept.
    let m3 = commit_resolving(&mut ws, 3, false, false);
    assert_eq!(ws.win_rate.current(), Some(wr1));
    assert_eq!(ws.latch.as_ref().map(|(_, a, _)| *a), Some(hoh));
    assert!(m3.boxes.is_empty());
    assert!(m3.pills.is_empty());
    assert!(m3.banner.is_none());

    // Frame 4: Resolving with HoH coinflip open -> prominent banner restored from preserved latch.
    let m4 = commit_resolving(&mut ws, 4, false, true);
    assert_eq!(ws.win_rate.current(), Some(wr1));
    assert_eq!(ws.latch.as_ref().map(|(_, a, _)| *a), Some(hoh));
    assert_eq!(
        m4.banner.as_ref().map(|b| b.headline.as_str()),
        Some("STOP ON HEAVEN  (WATER -3)")
    );
    assert!(m4.banner.unwrap().prominent);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn board_reroll_eval_key_tracks_resolved_deal_multiset_across_corrections_and_permutations() {
    use pukey_engine::advisor::{EvalSnapshot, LiveGlass};

    let data = GameData::load_embedded().unwrap();
    let st = pukey_sim::ChallengeState::new(&data, 1);
    let make_reroll_snap = |seq: u64, dealt: [Option<i32>; 3], opened_ids: [i32; 3]| {
        let mut snap = pukey_engine::advisor::snapshot_from_challenge_state(&data, &st, seq, 7);
        snap.phase = "BoardReroll".to_string();
        snap.dealt_drink_ids = dealt;
        snap.glasses = opened_ids.map(|id| LiveGlass {
            intact: true,
            opened: true,
            mult: 1,
            known_drink_id: Some(id),
            overridden_drink_id: None,
        });
        snap
    };
    let make_adv = |seq: u64, p_win_round: f32, p_clear: f32| AdviceOutput {
        seq,
        status: "ok".to_string(),
        message: "Accept Board".to_string(),
        warning: None,
        round: st.round,
        phase: "BoardReroll".to_string(),
        eval: Some(EvalSnapshot {
            p_win_round,
            p_clear,
            p_nd: 0.5,
            expected_toasts: 1.0,
        }),
        best_action: None,
        recommendations: Vec::new(),
        slots: Vec::new(),
        shop: None,
        search_ms: 0.1,
    };

    // 1. Implicit opened_pre_shuffle correction [10,10,10] -> [20,20,20] updates tracker and HUD.
    let s1 = make_reroll_snap(1, [None; 3], [10, 10, 10]);
    let s2 = make_reroll_snap(2, [None; 3], [20, 20, 20]);
    let k1 = normalize_eval_key(&data, &s1);
    let k2 = normalize_eval_key(&data, &s2);
    assert_ne!(k1, k2);
    assert_eq!(k1.dealt_drink_ids, [Some(10), Some(10), Some(10)]);
    assert_eq!(k2.dealt_drink_ids, [Some(20), Some(20), Some(20)]);

    let mut tr = WinRateTracker::default();
    let a1 = make_adv(1, 0.58, 0.50);
    let a2 = make_adv(2, 0.71, 0.99);
    tr.observe(&a1, &k1);
    tr.observe(&a2, &k2);
    let cur = tr.current().unwrap();
    assert!((cur.round_win - 0.71).abs() < 1e-6);
    assert!((cur.clear - 0.99).abs() < 1e-6);
    assert!((cur.delta_round_win.unwrap() - 0.13).abs() < 1e-5);
    assert!((cur.delta_clear.unwrap() - 0.49).abs() < 1e-5);

    let model = crate::overlay::build_overlay_model(
        OverlayMode::Full,
        &crate::overlay::OverlayContext {
            advice: &a2,
            screen: None,
            latched_targeted: None,
            latched_equiv_slots: &[],
            win_rate: tr.current(),
        },
    );
    assert!(
        model
            .hud
            .lines
            .iter()
            .any(|l| l.text.contains("Run Clear") && l.text.contains("99.0%")),
        "expected Run Clear 99.0% in HUD lines: {:?}",
        model.hud.lines
    );

    // 2. Permuted opened_pre_shuffle and explicit-to-opened with same multiset keep identical key
    // and preserve existing non-zero deltas.
    let s_perm_a = make_reroll_snap(3, [None; 3], [10, 20, 30]);
    let s_perm_b = make_reroll_snap(4, [None; 3], [30, 10, 20]);
    let s_explicit = make_reroll_snap(5, [Some(20), Some(10), Some(30)], [10, 10, 10]);
    let ka = normalize_eval_key(&data, &s_perm_a);
    let kb = normalize_eval_key(&data, &s_perm_b);
    let ke = normalize_eval_key(&data, &s_explicit);
    assert_eq!(ka, kb);
    assert_eq!(ka, ke);

    let mut tr_keep = WinRateTracker::default();
    let expected_keep = WinRateSnapshot {
        round_win: 0.65,
        clear: 0.80,
        delta_round_win: Some(0.07),
        delta_clear: Some(-0.04),
        round: st.round,
    };
    tr_keep.current = Some(expected_keep);
    tr_keep.last_round = st.round;
    tr_keep.last_eval_key = Some(ke);
    tr_keep.observe(&make_adv(6, 0.99, 0.99), &kb);
    assert_eq!(tr_keep.current(), Some(expected_keep));

    // 3. Unregistered dealt_drink_ids falls back to opened_pre_shuffle and updates on correction.
    let u1 = make_reroll_snap(7, [Some(9999), Some(10), Some(20)], [10, 10, 10]);
    let u2 = make_reroll_snap(8, [Some(9999), Some(10), Some(20)], [20, 20, 20]);
    let ku1 = normalize_eval_key(&data, &u1);
    let ku2 = normalize_eval_key(&data, &u2);
    assert_ne!(ku1, ku2);
    assert_eq!(ku1.dealt_drink_ids, [Some(10), Some(10), Some(10)]);
    assert_eq!(ku2.dealt_drink_ids, [Some(20), Some(20), Some(20)]);
    let mut tr_u = WinRateTracker::default();
    tr_u.observe(&make_adv(7, 0.50, 0.40), &ku1);
    tr_u.observe(&make_adv(8, 0.70, 0.90), &ku2);
    let cur_u = tr_u.current().unwrap();
    assert!((cur_u.round_win - 0.70).abs() < 1e-6);
    assert!((cur_u.clear - 0.90).abs() < 1e-6);
    assert!((cur_u.delta_round_win.unwrap() - 0.20).abs() < 1e-5);
    assert!((cur_u.delta_clear.unwrap() - 0.50).abs() < 1e-5);
}
