#![forbid(unsafe_code)]
use crate::screen::{ScreenLayout, ScreenRect};
use pukey_engine::advisor::{AdviceOutput, EvalSnapshot, OverlayMode};
use pukey_sim::{Action, action::CardKind, state::*};

/// Win32 `COLORREF` colors (`0x00BBGGRR`).
pub const CLR_BG: u32 = 0x0018_100D;
pub const CLR_HEADER_BG: u32 = 0x0038_241A;
pub const CLR_BAR_BG: u32 = 0x0038_2923;
pub const CLR_WHITE: u32 = 0x00FF_F7F2;
pub const CLR_MUTED: u32 = 0x00D1_BDAD;
pub const CLR_GREEN: u32 = 0x008C_EB4D;
pub const CLR_GOLD: u32 = 0x0040_D1FF;
pub const CLR_RED: u32 = 0x005C_5CFF;
pub const CLR_CYAN: u32 = 0x00FF_E059;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WinRateSnapshot {
    pub round_win: f32,
    pub clear: f32,
    pub delta_round_win: Option<f32>,
    pub delta_clear: Option<f32>,
    pub round: usize,
}

impl WinRateSnapshot {
    pub fn from_eval(ev: &EvalSnapshot, round: usize) -> Option<Self> {
        if !ev.p_win_round.is_finite() || !ev.p_clear.is_finite() {
            return None;
        }
        Some(Self {
            round_win: ev.p_win_round.clamp(0.0, 1.0),
            clear: ev.p_clear.clamp(0.0, 1.0),
            delta_round_win: None,
            delta_clear: None,
            round,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayLine {
    pub text: String,
    pub color: u32,
    pub bold: bool,
    pub suffix: Option<(String, u32)>,
}

impl OverlayLine {
    fn new(text: impl Into<String>, color: u32, bold: bool) -> Self {
        Self {
            text: text.into(),
            color,
            bold,
            suffix: None,
        }
    }

    fn with_suffix(
        text: impl Into<String>,
        color: u32,
        bold: bool,
        suffix: Option<(String, u32)>,
    ) -> Self {
        Self {
            text: text.into(),
            color,
            bold,
            suffix,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayBar {
    pub fill: f32,
    pub color: u32,
}

/// Resolution-scaled layout and typography metrics derived from the game client window height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayMetrics {
    pub width: i32,
    pub font_px: i32,
    pub border: i32,
    pub pad_x: i32,
    pub pad_y: i32,
    pub header_h: i32,
    pub line_h: i32,
    pub bar_h: i32,
    pub bar_advance: i32,
    pub footer_h: i32,
    pub margin_x: i32,
}

impl OverlayMetrics {
    /// Computes resolution-scaled geometry anchored to a `1080p` baseline (`0.85x..=1.50x`).
    pub fn for_client_height(client_h: i32) -> Self {
        let scale = (client_h.max(480) as f32 / 1080.0).clamp(0.85, 1.50);
        let sc = |base: i32| ((base as f32) * scale).round() as i32;
        let font_px = sc(15).max(12);
        let border = sc(2).max(1);
        let pad_x = sc(12);
        let pad_y = sc(6);
        let cell_w = ((font_px as f32) * 0.56).ceil() as i32;
        Self {
            width: 41 * cell_w + 2 * pad_x + 2 * border,
            font_px,
            border,
            pad_x,
            pad_y,
            header_h: (font_px * 2).max(sc(30)),
            line_h: ((font_px as f32) * 1.45).ceil() as i32,
            bar_h: sc(8).max(4),
            bar_advance: sc(14),
            footer_h: ((font_px as f32) * 1.50).ceil() as i32,
            margin_x: sc(18),
        }
    }

    pub fn panel_height(&self, line_count: usize, has_bar: bool) -> i32 {
        self.border * 2
            + self.header_h
            + self.pad_y
            + if has_bar { self.bar_advance } else { 0 }
            + (line_count as i32) * self.line_h
            + self.pad_y
            + self.footer_h
            + self.pad_y
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HudPanel {
    pub title: String,
    pub bar: Option<OverlayBar>,
    pub lines: Vec<OverlayLine>,
    pub footer: String,
}

impl HudPanel {
    pub fn hud_rect(&self, w: i32, h: i32) -> (i32, i32, i32, i32) {
        let m = OverlayMetrics::for_client_height(h);
        let gap = m.margin_x.min(w.min(h).max(0) / 3);
        let width = m.width.min(w - 2 * gap);
        (
            w - gap - width,
            gap,
            width,
            m.panel_height(self.lines.len(), self.bar.is_some())
                .min(h - 2 * gap),
        )
    }
}

fn format_delta(delta: Option<f32>) -> Option<(String, u32)> {
    let pct = delta? * 100.0;
    if !pct.is_finite() || pct.abs() < 0.05 {
        return None;
    }
    if pct > 0.0 {
        Some((format!("+{pct:.1}%"), CLR_GREEN))
    } else {
        Some((format!("{pct:.1}%"), CLR_RED))
    }
}

fn is_partial_shop_eval(advice: &AdviceOutput, shop: &pukey_engine::advisor::ShopSummary) -> bool {
    advice.status == "ok" && shop.searches_left > 0 && shop.scanned < shop.total
}

fn humanize_warning(warn: &str) -> &str {
    if warn.contains("END05 TripDeath") {
        "Overkill risk unknown"
    } else if warn.contains("FamRuleGauge") || warn.contains("hook unsynced") {
        "Fam gauge may be inaccurate"
    } else if warn.contains("Ambiguous Heaven or Hell") {
        "Heaven or Hell target unclear"
    } else {
        warn.strip_prefix("WARN: ").unwrap_or(warn)
    }
}

fn hud(
    mode: OverlayMode,
    advice: &AdviceOutput,
    win_rate: Option<WinRateSnapshot>,
    discard_ready: bool,
) -> HudPanel {
    if mode == OverlayMode::Off {
        return HudPanel {
            title: String::new(),
            bar: None,
            lines: Vec::new(),
            footer: String::new(),
        };
    }
    let title = if advice.round == 0 {
        "PUKEY AI".to_string()
    } else if advice.phase == "TerminalCleared" {
        "PUKEY AI | Round 99 Cleared!".to_string()
    } else if advice.phase == "TerminalFailed" {
        format!("PUKEY AI | Round {} - Game Over", advice.round)
    } else if mode == OverlayMode::Full && advice.phase == "SoulShop" {
        format!("PUKEY AI | Round {} - Soul Shop", advice.round)
    } else {
        format!("PUKEY AI | Round {}", advice.round)
    };
    let fresh_wr = advice
        .eval
        .as_ref()
        .and_then(|ev| WinRateSnapshot::from_eval(ev, advice.round));
    let wr = win_rate.or(fresh_wr);
    let mut lines = Vec::new();
    let mut bar = None;

    if let Some(wr) = wr {
        let fill = wr.clear.clamp(0.0, 1.0);
        let bar_color = if fill >= 0.70 {
            CLR_GREEN
        } else if fill >= 0.35 {
            CLR_GOLD
        } else {
            CLR_RED
        };
        bar = Some(OverlayBar {
            fill,
            color: bar_color,
        });
        lines.push(OverlayLine::with_suffix(
            format!("Round Win   {:5.1}%", wr.round_win * 100.0),
            CLR_WHITE,
            true,
            format_delta(wr.delta_round_win),
        ));
        lines.push(OverlayLine::with_suffix(
            format!("Run Clear   {:5.1}%", wr.clear * 100.0),
            CLR_WHITE,
            true,
            format_delta(wr.delta_clear),
        ));
    }

    if mode == OverlayMode::WinRate {
        if advice.status == "error" {
            lines.push(OverlayLine::new(
                "Advisor error (see engine.log)",
                CLR_RED,
                true,
            ));
        } else if let Some(wr) = wr {
            if fresh_wr.is_none() {
                let stale = if wr.round > 0 && advice.round > 0 && wr.round != advice.round {
                    format!("Last estimate (Round {})", wr.round)
                } else {
                    "Last estimate (updating...)".to_string()
                };
                lines.push(OverlayLine::new(stale, CLR_MUTED, false));
            }
        } else {
            lines.push(OverlayLine::new(
                "Waiting for match state...",
                CLR_MUTED,
                false,
            ));
        }
        return HudPanel {
            title,
            bar,
            lines,
            footer: "Win Rate Only  |  [F8] Cycle".to_string(),
        };
    }

    if let Some(warn) = &advice.warning
        && !warn.is_empty()
    {
        for line in wrap_text(humanize_warning(warn), 41, 2) {
            lines.push(OverlayLine::new(line, CLR_RED, true));
        }
    }

    let partial_unscanned_shop = advice
        .shop
        .as_ref()
        .is_some_and(|shop| is_partial_shop_eval(advice, shop) && shop.scanned == 0);
    if discard_ready {
        lines.push(OverlayLine::new(
            "Ready to confirm discard",
            CLR_GREEN,
            true,
        ));
    } else if advice.status == "ok" && !partial_unscanned_shop {
        let recs: &[pukey_engine::advisor::ActionRecommendation] =
            if advice.recommendations.is_empty() {
                advice.best_action.as_slice()
            } else {
                &advice.recommendations[..advice.recommendations.len().min(3)]
            };
        for (i, r) in recs.iter().enumerate() {
            let lbl = compact_action_label(&r.label, 31);
            let (color, bold) = if i == 0 {
                (CLR_GREEN, true)
            } else {
                (CLR_MUTED, false)
            };
            lines.push(OverlayLine::new(
                format!("{}) {:<31} {:3.0}%", i + 1, lbl, r.prob * 100.0),
                color,
                bold,
            ));
        }
    } else if advice.status == "ok" {
    } else if advice.status == "scanning"
        && let Some(shop) = &advice.shop
    {
        lines.push(OverlayLine::new(
            format!("Inspect Souls ({}/{})", shop.scanned, shop.total),
            CLR_GOLD,
            true,
        ));
    } else if advice.status == "terminal" {
        let color = if advice.phase == "TerminalCleared" {
            CLR_GREEN
        } else {
            CLR_RED
        };
        for line in wrap_text(&advice.message, 41, 2) {
            lines.push(OverlayLine::new(line, color, true));
        }
    } else if advice.status == "waiting"
        && advice
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("Ambiguous Heaven or Hell"))
    {
        lines.push(OverlayLine::new(
            "Holding advice for this board",
            CLR_MUTED,
            false,
        ));
    } else {
        let (color, bold) = if advice.status == "error" {
            (CLR_RED, true)
        } else {
            (CLR_MUTED, false)
        };
        let raw_msg = if advice.message.is_empty() {
            advice.status.as_str()
        } else {
            advice.message.as_str()
        };
        for line in wrap_text(raw_msg, 41, 3) {
            lines.push(OverlayLine::new(line, color, bold));
        }
    }

    if let Some(shop) = &advice.shop {
        if is_partial_shop_eval(advice, shop) {
            let note = if shop.scanned == 0 {
                format!("0/{} souls inspected (inspect first)", shop.total)
            } else {
                format!("Partial ({}/{} souls inspected)", shop.scanned, shop.total)
            };
            lines.push(OverlayLine::new(note, CLR_GOLD, true));
        }
        let is_scanning = advice.status == "scanning";
        let multi_buy = shop.offers.iter().filter(|o| o.buy_order.is_some()).count() > 1;
        for off in &shop.offers {
            let (mark, color) = if is_scanning {
                ("[seen]".to_string(), CLR_WHITE)
            } else if let Some(ord) = off.buy_order {
                if multi_buy {
                    (format!("[BUY #{ord}]"), CLR_GREEN)
                } else {
                    ("[BUY] ".to_string(), CLR_GREEN)
                }
            } else {
                ("[skip]".to_string(), CLR_MUTED)
            };
            lines.push(OverlayLine::new(
                format!("{mark} {} ({}c)", truncate_chars(&off.name, 26), off.cost),
                color,
                false,
            ));
        }
    }

    let footer = if advice.round == 0 && advice.status == "error" {
        "See runtime/engine.log"
    } else if advice.phase == "SoulShop" && advice.status == "scanning" {
        "Full  |  [F8] Cycle   [F7] Eval"
    } else {
        "Full  |  [F8] Cycle"
    }
    .to_string();

    HudPanel {
        title,
        bar,
        lines,
        footer,
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return text.to_string();
    }
    if max_chars <= 3 {
        return chars[..max_chars].iter().collect();
    }
    let mut s: String = chars[..max_chars - 3].iter().collect();
    while s.ends_with(char::is_whitespace) {
        s.pop();
    }
    s.push_str("...");
    s
}

fn compact_action_label(label: &str, max_chars: usize) -> String {
    if !label.starts_with("Buy ") && label.chars().count() <= max_chars {
        return label.to_string();
    }
    let shortened = label.replace(" Soul", "");
    let chars: Vec<char> = shortened.chars().collect();
    if chars.len() <= max_chars {
        return shortened;
    }
    if max_chars <= 3 {
        return chars[..max_chars].iter().collect();
    }
    let suffix = shortened.strip_suffix("c)").and_then(|body| {
        let (name, price) = body.rsplit_once(" (")?;
        if price.is_empty() || !price.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let rank = name
            .rsplit_once(' ')
            .filter(|(_, r)| matches!(*r, "I" | "II" | "III" | "IV" | "V"));
        Some(price.len() + 4 + rank.map_or(0, |(_, r)| r.len() + 1))
    });
    let keep_tail = suffix
        .filter(|n| n + 4 <= max_chars)
        .unwrap_or((max_chars - 3) / 2);
    let keep_head = max_chars - 3 - keep_tail;
    let head: String = chars[..keep_head].iter().collect();
    let tail: String = chars[chars.len() - keep_tail..].iter().collect();
    format!("{head}...{tail}")
}

fn wrap_text(text: &str, max_chars: usize, max_lines: usize) -> Vec<String> {
    if max_chars == 0 || max_lines == 0 {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return vec![String::new()];
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < chars.len() {
        while pos < chars.len() && chars[pos].is_whitespace() {
            pos += 1;
        }
        if pos >= chars.len() {
            break;
        }
        let rem = chars.len() - pos;
        if rem <= max_chars {
            out.push(chars[pos..].iter().collect());
            break;
        }
        if out.len() + 1 >= max_lines {
            if max_chars < 3 {
                out.push(chars[pos..pos + max_chars].iter().collect());
            } else {
                let limit = max_chars - 3;
                let ws_cut = (0..=limit).rev().find(|&i| chars[pos + i].is_whitespace());
                let cut = ws_cut.filter(|&i| i >= limit / 2).unwrap_or(limit);
                let mut s: String = chars[pos..pos + cut].iter().collect();
                while s.ends_with(char::is_whitespace) {
                    s.pop();
                }
                s.push_str("...");
                out.push(s);
            }
            break;
        }
        let ws_cut = (0..=max_chars)
            .rev()
            .find(|&i| chars[pos + i].is_whitespace());
        if let Some(ws) = ws_cut.filter(|&i| i > 0) {
            let mut s: String = chars[pos..pos + ws].iter().collect();
            while s.ends_with(char::is_whitespace) {
                s.pop();
            }
            out.push(s);
            pos += ws + 1;
        } else {
            out.push(chars[pos..pos + max_chars].iter().collect());
            pos += max_chars;
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayBox {
    pub rect: ScreenRect,
    pub color: u32,
    pub fill_alpha: u8,
    pub badge: Option<String>,
    pub badge_color: u32,
    pub emphasized: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayPill {
    pub anchor_x: f32,
    pub anchor_y: f32,
    pub text: String,
    pub text_color: u32,
    pub border_color: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayBanner {
    pub headline: String,
    pub subline: Option<String>,
    pub accent_color: u32,
    pub prominent: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayModel {
    pub visible: bool,
    pub viewport_w: i32,
    pub viewport_h: i32,
    pub hud: HudPanel,
    pub boxes: Vec<OverlayBox>,
    pub pills: Vec<OverlayPill>,
    pub banner: Option<OverlayBanner>,
}

pub struct OverlayContext<'a> {
    pub advice: &'a AdviceOutput,
    pub screen: Option<&'a ScreenLayout>,
    pub latched_targeted: Option<Action>,
    pub latched_equiv_slots: &'a [usize],
    pub win_rate: Option<WinRateSnapshot>,
}

fn slot_pos(slot: usize) -> &'static str {
    ["L", "C", "R"].get(slot).copied().unwrap_or("?")
}

fn normalize_slots(fallback_slot: Option<usize>, equiv_slots: &[usize]) -> Vec<usize> {
    let mut slots: Vec<usize> = equiv_slots.iter().copied().filter(|&s| s < 3).collect();
    slots.sort_unstable();
    slots.dedup();
    if slots.is_empty()
        && let Some(s) = fallback_slot.filter(|&s| s < 3)
    {
        slots.push(s);
    }
    slots
}

fn rec_slots(r: &pukey_engine::advisor::ActionRecommendation) -> Vec<usize> {
    normalize_slots(r.slot, &r.equiv_slots)
}

fn format_target_banner(slot: usize, equiv_slots: &[usize]) -> String {
    match normalize_slots(Some(slot), equiv_slots).as_slice() {
        [_, _, _] => "ANY GLASS".to_string(),
        [a, b] => format!(
            "GLASS {} OR {} ({}/{})",
            a + 1,
            b + 1,
            slot_pos(*a),
            slot_pos(*b)
        ),
        [s] => format!("GLASS {} ({})", s + 1, slot_pos(*s)),
        [] => "GLASS".to_string(),
        _ => unreachable!("normalize_slots returns at most 3 unique slots"),
    }
}

fn format_target_short(slot: usize, equiv_slots: &[usize]) -> String {
    match normalize_slots(Some(slot), equiv_slots).as_slice() {
        [_, _, _] => "Any Glass".to_string(),
        [a, b] => format!("Glass {} or {}", a + 1, b + 1),
        [s] => format!("Glass {}", s + 1),
        [] => "Glass".to_string(),
        _ => unreachable!("normalize_slots returns at most 3 unique slots"),
    }
}
pub(crate) fn target(action: Action) -> Option<(&'static str, usize, Option<bool>)> {
    use Action::*;
    Some(match action {
        UseCheck(s) => ("CHECK", s, None),
        UseDemonsBlessing(s) => ("DEMON'S BLESSING", s, None),
        UseBreakthrough(s) => ("BREAKTHROUGH", s, None),
        UseHeavenOrHell { slot, want_hell } => ("HEAVEN OR HELL", slot, Some(want_hell)),
        _ => return None,
    })
}

fn skill(action: Action) -> Option<i32> {
    use Action::*;
    let idx = match action {
        UseCheck(_) => TRICK_CHECK,
        UseDoubleFist => TRICK_DOUBLE_FIST,
        UseCoolOff => TRICK_COOL_OFF,
        UseDemonsBlessing(_) => TRICK_DEMONS_BLESSING,
        UseBellOfConfusion => TRICK_BELL_OF_CONFUSION,
        UseBreakthrough(_) => TRICK_BREAKTHROUGH,
        UseDoping => TRICK_DOPING,
        UseHeavenOrHell { .. } => TRICK_HEAVEN_OR_HELL,
        UsePukeyKiss => TRICK_PUKEY_KISS,
        UseResettingShot => TRICK_RESETTING_SHOT,
        _ => return None,
    };
    Some(idx as i32 + 1)
}

fn action_prob(a: &AdviceOutput, action: Action) -> f32 {
    let idx = action.to_index();
    a.best_action
        .iter()
        .chain(&a.recommendations)
        .find(|r| r.action == idx)
        .map_or(0.0, |r| r.prob)
}

fn hand_card_kind(skill_id: i32) -> Option<CardKind> {
    if (1..=10).contains(&skill_id) {
        Some(CardKind::Active((skill_id - 1) as u8))
    } else if (101..=104).contains(&skill_id) {
        Some(CardKind::DemonsLiver((skill_id - 100) as u8))
    } else if (201..=204).contains(&skill_id) {
        Some(CardKind::BadBuzz)
    } else {
        None
    }
}

impl OverlayModel {
    fn announce(&mut self, headline: String, color: u32, prominent: bool) {
        self.banner = Some(OverlayBanner {
            headline,
            subline: None,
            accent_color: color,
            prominent,
        })
    }

    fn highlight(&mut self, rect: Option<ScreenRect>, color: u32, badge: String) {
        if let Some(rect) = rect.filter(|r| r.is_valid()) {
            self.boxes.push(OverlayBox {
                rect,
                color,
                fill_alpha: 46,
                badge: Some(badge),
                badge_color: color,
                emphasized: true,
            })
        } else {
            self.announce(badge, color, false)
        }
    }

    fn push_choice_box(
        &mut self,
        rect: Option<ScreenRect>,
        is_best: bool,
        color: u32,
        badge: String,
    ) -> bool {
        let Some(rect) = rect.filter(|r| r.is_valid()) else {
            return false;
        };
        self.boxes.push(OverlayBox {
            rect,
            color: if is_best { color } else { CLR_MUTED },
            fill_alpha: if is_best { 46 } else { 20 },
            badge: Some(badge),
            badge_color: if is_best { color } else { CLR_WHITE },
            emphasized: is_best,
        });
        true
    }

    fn show_target(&mut self, screen: &ScreenLayout, action: Action, equiv_slots: &[usize]) {
        let Some((name, slot, hell)) = target(action) else {
            return;
        };
        let slots = normalize_slots(Some(slot), equiv_slots);
        if slots.is_empty() {
            return;
        }
        let stop = screen.hoh_coinflip_open;
        if !stop {
            let badge = if screen.waiting_glass_select {
                "BEST TARGET"
            } else {
                "TARGET"
            };
            for &s in &slots {
                self.highlight(screen.glasses[s].map(|g| g.rect), CLR_CYAN, badge.into());
            }
        }
        let target_desc = format_target_banner(slots[0], &slots);
        if stop && let Some(want_hell) = hell {
            self.banner = Some(OverlayBanner {
                headline: if want_hell {
                    "STOP ON HELL  (HELLSPIRYTUS +9)".into()
                } else {
                    "STOP ON HEAVEN  (WATER -3)".into()
                },
                subline: Some(format!("Target: {target_desc}")),
                accent_color: if want_hell { CLR_RED } else { CLR_CYAN },
                prominent: true,
            });
            return;
        }
        let click = if !stop && screen.waiting_glass_select {
            "CLICK "
        } else {
            ""
        };
        let subline = hell.map(|want_hell| {
            if want_hell {
                "CHOOSE HELL (HELLSPIRYTUS +9)".to_string()
            } else {
                "CHOOSE HEAVEN (WATER -3)".to_string()
            }
        });
        self.banner = Some(OverlayBanner {
            headline: format!("{name} -> {click}{target_desc}"),
            subline,
            accent_color: if hell == Some(true) {
                CLR_RED
            } else {
                CLR_CYAN
            },
            prominent: hell.is_some() || screen.waiting_glass_select,
        })
    }

    fn shop(&mut self, a: &AdviceOutput, s: &ScreenLayout, best: Option<Action>) {
        let Some(shop) = &a.shop else { return };
        let partial = is_partial_shop_eval(a, shop);
        let leave = best == Some(Action::LeaveSoulShop);
        let best_slot = match best {
            Some(Action::BuySoulOffer(slot)) => Some(slot),
            _ => None,
        };
        let best_offer = best_slot.and_then(|slot| shop.offers.iter().find(|o| o.slot == slot));
        let interacting_soul_id = s.shop_interacting_soul_id.as_deref().or_else(|| {
            s.shop_spots
                .iter()
                .find(|sp| sp.is_interacting)
                .and_then(|sp| sp.soul_id.as_deref())
        });
        let interacting = s.shop_interacting_point_id.is_some()
            || interacting_soul_id.is_some()
            || s.shop_spots.iter().any(|sp| sp.is_interacting);
        let has_any_confirm = s.shop_confirm_yes.is_some_and(ScreenRect::is_valid)
            || s.shop_confirm_no.is_some_and(ScreenRect::is_valid);
        let popup_open = s.shop_popup_open || (interacting && has_any_confirm);

        let find_offer =
            |soul_id: Option<&str>| -> Option<&pukey_engine::advisor::ShopOfferSummary> {
                let sid = soul_id?;
                best_offer
                    .filter(|o| o.soul_id == sid)
                    .or_else(|| shop.offers.iter().find(|o| o.soul_id == sid))
            };

        if popup_open {
            if a.status != "ok" {
                self.push_choice_box(
                    s.shop_confirm_no,
                    true,
                    CLR_GREEN,
                    "BEST CANCEL 100%".into(),
                );
                self.push_choice_box(s.shop_confirm_yes, false, CLR_MUTED, "SCAN FIRST 0%".into());
                self.announce(
                    format!(
                        "SCAN ({}/{}) -> CANCEL & SCAN NEXT",
                        shop.scanned, shop.total
                    ),
                    CLR_GOLD,
                    true,
                );
            } else {
                let offer = find_offer(interacting_soul_id);
                let buy_action = offer.map(|o| Action::BuySoulOffer(o.slot));
                let p_this = buy_action.map_or(0.0, |act| action_prob(a, act) * 100.0);
                let p_cancel = (100.0_f32 - p_this).clamp(0.0, 100.0);
                let is_best_buy = !leave && buy_action.is_some() && best == buy_action;
                if is_best_buy {
                    let o = offer.expect("is_best_buy guarantees Some(offer)");
                    self.push_choice_box(
                        s.shop_confirm_yes,
                        true,
                        CLR_GREEN,
                        format!("BEST BUY {p_this:.0}%"),
                    );
                    self.push_choice_box(
                        s.shop_confirm_no,
                        false,
                        CLR_MUTED,
                        format!("CANCEL {p_cancel:.0}%"),
                    );
                    if partial {
                        self.announce(
                            format!(
                                "PARTIAL ({}/{}) -> BUY {} ({p_this:.0}%)",
                                shop.scanned, shop.total, o.name
                            ),
                            CLR_GOLD,
                            true,
                        );
                    } else {
                        self.announce(format!("BUY {} ({p_this:.0}%)", o.name), CLR_GREEN, true);
                    }
                } else {
                    self.push_choice_box(
                        s.shop_confirm_no,
                        true,
                        CLR_GREEN,
                        format!("BEST CANCEL {p_cancel:.0}%"),
                    );
                    self.push_choice_box(
                        s.shop_confirm_yes,
                        false,
                        CLR_MUTED,
                        format!("BUY {p_this:.0}%"),
                    );
                    let planned_later_buy_first = offer
                        .is_some_and(|o| o.buy_order.is_some())
                        .then_some(best)
                        .and_then(|b| match b {
                            Some(Action::BuySoulOffer(best_slot)) => {
                                shop.offers.iter().find(|o| o.slot == best_slot)
                            }
                            _ => None,
                        });
                    self.announce(
                        if let Some(best_off) = planned_later_buy_first {
                            if partial {
                                format!(
                                    "PARTIAL ({}/{}) -> BUY {} FIRST",
                                    shop.scanned, shop.total, best_off.name
                                )
                            } else {
                                format!("BUY {} FIRST -> CANCEL", best_off.name)
                            }
                        } else if partial && offer.is_none() {
                            format!(
                                "PARTIAL ({}/{}) -> CANCEL & INSPECT",
                                shop.scanned, shop.total
                            )
                        } else if partial && leave {
                            format!(
                                "PARTIAL ({}/{}) -> CANCEL & INSPECT OR EXIT",
                                shop.scanned, shop.total
                            )
                        } else if partial {
                            format!("PARTIAL ({}/{}) -> SKIP OFFER", shop.scanned, shop.total)
                        } else if leave {
                            "SHOP DONE -> CANCEL & EXIT".into()
                        } else {
                            "SKIP OFFER -> CANCEL".into()
                        },
                        CLR_GOLD,
                        true,
                    );
                }
            }
            return;
        }

        let exit_menu_open = s.shop_exit_menu_open
            || s.shop_exit_confirm.is_some_and(ScreenRect::is_valid)
            || s.shop_exit_continue.is_some_and(ScreenRect::is_valid);
        if exit_menu_open {
            if a.status != "ok" {
                self.push_choice_box(
                    s.shop_exit_continue,
                    true,
                    CLR_GREEN,
                    "BEST CONTINUE 100%".into(),
                );
                self.push_choice_box(
                    s.shop_exit_confirm,
                    false,
                    CLR_MUTED,
                    "SCAN FIRST 0%".into(),
                );
                self.announce(
                    format!(
                        "SCAN ({}/{}) -> CONTINUE EXPLORING",
                        shop.scanned, shop.total
                    ),
                    CLR_GOLD,
                    true,
                );
            } else {
                let p_leave = action_prob(a, Action::LeaveSoulShop) * 100.0;
                let p_stay = (100.0_f32 - p_leave).clamp(0.0, 100.0);
                if partial && shop.scanned == 0 {
                    self.push_choice_box(
                        s.shop_exit_continue,
                        true,
                        CLR_GREEN,
                        "BEST CONTINUE".into(),
                    );
                    self.push_choice_box(
                        s.shop_exit_confirm,
                        false,
                        CLR_MUTED,
                        "INSPECT FIRST".into(),
                    );
                    self.announce(
                        format!("PARTIAL (0/{}) -> INSPECT SPOTS FIRST", shop.total),
                        CLR_GOLD,
                        true,
                    );
                } else if partial && leave {
                    self.push_choice_box(
                        s.shop_exit_continue,
                        false,
                        CLR_GOLD,
                        format!("CONTINUE ({}/{})", shop.scanned, shop.total),
                    );
                    self.push_choice_box(
                        s.shop_exit_confirm,
                        false,
                        CLR_GOLD,
                        format!("EXIT (PARTIAL) {p_leave:.0}%"),
                    );
                    self.announce(
                        format!(
                            "PARTIAL ({}/{}) -> INSPECT OR EXIT",
                            shop.scanned, shop.total
                        ),
                        CLR_GOLD,
                        true,
                    );
                } else if partial {
                    self.push_choice_box(
                        s.shop_exit_continue,
                        true,
                        CLR_GREEN,
                        format!("BEST CONTINUE {p_stay:.0}%"),
                    );
                    self.push_choice_box(
                        s.shop_exit_confirm,
                        false,
                        CLR_MUTED,
                        format!("NEXT ROUND {p_leave:.0}%"),
                    );
                    if let Some(o) = best_offer {
                        self.announce(
                            format!(
                                "PARTIAL ({}/{}) -> BUY {} (CONTINUE)",
                                shop.scanned, shop.total, o.name
                            ),
                            CLR_GOLD,
                            true,
                        );
                    } else {
                        self.announce(
                            format!(
                                "PARTIAL ({}/{}) -> CONTINUE EXPLORING",
                                shop.scanned, shop.total
                            ),
                            CLR_GOLD,
                            true,
                        );
                    }
                } else if leave {
                    self.push_choice_box(
                        s.shop_exit_confirm,
                        true,
                        CLR_GREEN,
                        format!("BEST NEXT ROUND {p_leave:.0}%"),
                    );
                    self.push_choice_box(
                        s.shop_exit_continue,
                        false,
                        CLR_MUTED,
                        format!("CONTINUE {p_stay:.0}%"),
                    );
                    self.announce(
                        format!("SHOP DONE -> NEXT ROUND ({p_leave:.0}%)"),
                        CLR_GREEN,
                        true,
                    );
                } else {
                    self.push_choice_box(
                        s.shop_exit_continue,
                        true,
                        CLR_GREEN,
                        format!("BEST CONTINUE {p_stay:.0}%"),
                    );
                    self.push_choice_box(
                        s.shop_exit_confirm,
                        false,
                        CLR_MUTED,
                        format!("NEXT ROUND {p_leave:.0}%"),
                    );
                    if let Some(o) = best_offer {
                        self.announce(
                            format!("BUY {} -> CONTINUE EXPLORING", o.name),
                            CLR_GOLD,
                            true,
                        );
                    } else {
                        self.announce("KEEP EXPLORING -> CONTINUE".into(), CLR_GOLD, true);
                    }
                }
            }
            return;
        }

        if a.status == "ok" && partial && shop.scanned == 0 {
            self.announce(
                format!("PARTIAL (0/{}) -> INSPECT SPOTS FIRST", shop.total),
                CLR_GOLD,
                true,
            );
        } else if a.status == "ok" && partial && leave {
            self.announce(
                format!(
                    "PARTIAL ({}/{}) -> INSPECT OR EXIT",
                    shop.scanned, shop.total
                ),
                CLR_GOLD,
                true,
            );
        } else if a.status == "ok" && leave {
            self.announce("SHOP DONE -> EXIT TO BAR".into(), CLR_GREEN, true);
        } else if a.status == "ok"
            && let Some(o) = best_offer
        {
            let p_buy = action_prob(a, Action::BuySoulOffer(o.slot)) * 100.0;
            if partial {
                self.announce(
                    format!(
                        "PARTIAL ({}/{}) -> BUY {} ({p_buy:.0}%)",
                        shop.scanned, shop.total, o.name
                    ),
                    CLR_GOLD,
                    true,
                );
            } else {
                self.announce(format!("BUY {} ({p_buy:.0}%)", o.name), CLR_GREEN, true);
            }
        } else {
            self.announce(
                format!("INSPECT SPOTS ({}/{})", shop.scanned, shop.total),
                CLR_GOLD,
                true,
            );
        }

        if a.status == "ok" && s.shop_exit.is_some() {
            let p_leave = action_prob(a, Action::LeaveSoulShop) * 100.0;
            if partial && shop.scanned == 0 {
                self.push_choice_box(
                    s.shop_exit,
                    false,
                    CLR_MUTED,
                    format!("EXIT (0/{})", shop.total),
                );
            } else if partial && leave {
                self.push_choice_box(
                    s.shop_exit,
                    false,
                    CLR_GOLD,
                    format!("EXIT (PARTIAL) {p_leave:.0}%"),
                );
            } else {
                let badge = if leave {
                    format!("BEST LEAVE {p_leave:.0}%")
                } else {
                    format!("LEAVE {p_leave:.0}%")
                };
                self.push_choice_box(s.shop_exit, leave, CLR_GREEN, badge);
            }
        }

        for spot in &s.shop_spots {
            if a.status != "ok" || (partial && !spot.inspected) {
                let (is_best, color, badge) = if !spot.inspected {
                    (true, CLR_GOLD, "INSPECT".to_string())
                } else {
                    (false, CLR_MUTED, "SCANNED".to_string())
                };
                self.push_choice_box(Some(spot.rect), is_best, color, badge);
            } else {
                let offer = find_offer(spot.soul_id.as_deref());
                let buy_act = offer.map(|o| Action::BuySoulOffer(o.slot));
                let p_buy = buy_act.map_or(0.0, |act| action_prob(a, act) * 100.0);
                let is_best_buy = !leave && buy_act.is_some() && best == buy_act;
                let badge = if is_best_buy {
                    format!("BEST BUY {p_buy:.0}%")
                } else {
                    format!("BUY {p_buy:.0}%")
                };
                self.push_choice_box(Some(spot.rect), is_best_buy, CLR_GREEN, badge);
            }
        }
    }
}

pub fn build_overlay_model(mode: OverlayMode, ctx: &OverlayContext<'_>) -> OverlayModel {
    use Action::*;
    let a = ctx.advice;
    let empty = ScreenLayout::default();
    let s = ctx.screen.unwrap_or(&empty);
    let discard_ready = a.phase == "DiscardExcess"
        && s.discard_mode
        && s.discard_can_confirm
        && matches!(a.status.as_str(), "ok" | "waiting");
    let mut m = OverlayModel {
        visible: mode != OverlayMode::Off,
        viewport_w: s.viewport_w,
        viewport_h: s.viewport_h,
        hud: hud(mode, a, ctx.win_rate, discard_ready),
        boxes: vec![],
        pills: vec![],
        banner: None,
    };
    if mode != OverlayMode::Full {
        return m;
    }
    let rec = a.best_action.as_ref();
    let best = rec.and_then(|r| Action::from_index(r.action));
    let phase = a.phase.as_str();
    if s.hoh_coinflip_open {
        let best_equiv = rec.map(|r| r.equiv_slots.as_slice()).unwrap_or(&[]);
        if let Some((action, equiv)) = [
            (ctx.latched_targeted, ctx.latched_equiv_slots),
            (best, best_equiv),
        ]
        .into_iter()
        .find_map(|(act, eq)| {
            let act = act?;
            matches!(act, UseHeavenOrHell { .. }).then_some((act, eq))
        }) {
            m.show_target(s, action, equiv)
        } else {
            m.banner = Some(OverlayBanner {
                headline: "HEAVEN OR HELL".into(),
                subline: Some("HEAVEN = WATER (-3)  |  HELL = HELLSPIRYTUS (+9)".into()),
                accent_color: CLR_GOLD,
                prominent: true,
            })
        }
        return m;
    }
    if matches!(phase, "TrickPhase" | "Resolving") {
        for sl in &a.slots {
            let Some(Some(g)) = s.glasses.get(sl.slot) else {
                continue;
            };
            let mut text = format!("BUST {:.0}%", sl.p_player_bust * 100.);
            if sl.p_fam_kill >= 0.01 {
                text.push_str(&format!(" | KILL {:.0}%", sl.p_fam_kill * 100.))
            }
            m.pills.push(OverlayPill {
                anchor_x: g.label_x,
                anchor_y: g.label_y,
                text,
                text_color: CLR_WHITE,
                border_color: CLR_CYAN,
            })
        }
    }
    if s.waiting_glass_select {
        if let Some(action) = ctx.latched_targeted {
            m.show_target(s, action, ctx.latched_equiv_slots)
        } else if let Some(action) = best {
            let best_equiv = rec.map(|r| r.equiv_slots.as_slice()).unwrap_or(&[]);
            m.show_target(s, action, best_equiv)
        }
        return m;
    }
    if discard_ready {
        if !m.push_choice_box(s.right_button, true, CLR_GREEN, "BEST CONFIRM".into()) {
            m.announce("CONFIRM DISCARD".into(), CLR_GREEN, false);
        }
        return m;
    }
    if a.status != "ok" && !(phase == "SoulShop" && a.status == "scanning") {
        return m;
    }
    match phase {
        "BoardReroll" => {
            let p_acc = action_prob(a, AcceptBoard) * 100.;
            let p_rer = action_prob(a, RerollBoard) * 100.;
            let best_acc = best == Some(AcceptBoard);
            let best_rer = best == Some(RerollBoard);
            let rer_drawn = m.push_choice_box(
                s.choice_left,
                best_rer,
                CLR_GREEN,
                if best_rer {
                    format!("BEST REROLL {p_rer:.0}%")
                } else {
                    format!("REROLL {p_rer:.0}%")
                },
            );
            let acc_drawn = m.push_choice_box(
                s.choice_right,
                best_acc,
                CLR_GREEN,
                if best_acc {
                    format!("BEST ACCEPT {p_acc:.0}%")
                } else {
                    format!("ACCEPT {p_acc:.0}%")
                },
            );
            if best_acc && !acc_drawn {
                m.announce(format!("ACCEPT {p_acc:.0}%"), CLR_GREEN, false);
            } else if best_rer && !rer_drawn {
                m.announce(format!("REROLL {p_rer:.0}%"), CLR_GREEN, false);
            }
        }
        "FamRuleSuggest" => {
            let p_acc = action_prob(a, AcceptFamRule) * 100.;
            let p_chg = action_prob(a, ChangeFamRule) * 100.;
            let best_acc = best == Some(AcceptFamRule);
            let best_chg = best == Some(ChangeFamRule);
            let chg_drawn = m.push_choice_box(
                s.choice_left,
                best_chg,
                CLR_GREEN,
                if best_chg {
                    format!("BEST CHANGE {p_chg:.0}%")
                } else {
                    format!("CHANGE {p_chg:.0}%")
                },
            );
            let acc_drawn = m.push_choice_box(
                s.choice_right,
                best_acc,
                CLR_GREEN,
                if best_acc {
                    format!("BEST ACCEPT {p_acc:.0}%")
                } else {
                    format!("ACCEPT {p_acc:.0}%")
                },
            );
            if best_acc && !acc_drawn {
                m.announce(format!("ACCEPT {p_acc:.0}%"), CLR_GREEN, false);
            } else if best_chg && !chg_drawn {
                m.announce(format!("CHANGE {p_chg:.0}%"), CLR_GREEN, false);
            }
        }
        "TrickPhase" => {
            let card_prob = |skill_id: i32| -> f32 {
                let mut sum = 0.0f32;
                let mut seen = Vec::new();
                for r in a.best_action.iter().chain(&a.recommendations) {
                    if seen.contains(&r.action) {
                        continue;
                    }
                    seen.push(r.action);
                    if Action::from_index(r.action).and_then(skill) == Some(skill_id) {
                        sum += r.prob;
                    }
                }
                sum.clamp(0.0, 1.0)
            };
            let best_skill_id = best.and_then(skill);
            let best_slots = rec.map(rec_slots).unwrap_or_default();
            let best_is_pass = best == Some(EndTrickPhase);
            let mut marked_best_card = false;
            for c in &s.hand_cards {
                if c.sealed {
                    continue;
                }
                let p_card = card_prob(c.skill_id) * 100.;
                let is_best_card = best_skill_id == Some(c.skill_id);
                let badge = if is_best_card {
                    if let Some((_, tslot, _)) = best.and_then(target) {
                        format!(
                            "BEST USE {p_card:.0}% -> {}",
                            format_target_short(tslot, &best_slots)
                        )
                    } else {
                        format!("BEST USE {p_card:.0}%")
                    }
                } else {
                    format!("{p_card:.0}%")
                };
                let drawn = m.push_choice_box(Some(c.rect), is_best_card, CLR_GREEN, badge);
                if is_best_card && drawn {
                    marked_best_card = true;
                }
            }
            if best_skill_id.is_some()
                && !marked_best_card
                && let Some(r) = rec
            {
                m.announce(r.label.clone(), CLR_GOLD, false);
            }
            let p_pass = action_prob(a, EndTrickPhase) * 100.;
            let pass_drawn = m.push_choice_box(
                s.right_button,
                best_is_pass,
                CLR_GREEN,
                if best_is_pass {
                    format!("BEST PASS {p_pass:.0}%")
                } else {
                    format!("PASS {p_pass:.0}%")
                },
            );
            if best_is_pass && !pass_drawn {
                m.announce(format!("PASS TO DRINK {p_pass:.0}%"), CLR_GREEN, false);
            }
            if let Some(act) = best
                && target(act).is_some()
            {
                m.show_target(s, act, &best_slots);
            }
        }
        "SelectGlass" => {
            let best_rec =
                rec.filter(|r| matches!(Action::from_index(r.action), Some(SelectGlass(_))));
            let best_slots = best_rec.map(rec_slots).unwrap_or_default();
            let best_prob = best_rec.map_or(0.0, |r| r.prob * 100.);
            let mut any_best_drawn = false;
            for sl in &a.slots {
                if !sl.intact {
                    continue;
                }
                let is_best = best_slots.contains(&sl.slot);
                let prob = a
                    .best_action
                    .iter()
                    .chain(&a.recommendations)
                    .find(|r| {
                        matches!(Action::from_index(r.action), Some(SelectGlass(_)))
                            && rec_slots(r).contains(&sl.slot)
                    })
                    .map_or(0.0, |r| r.prob / (rec_slots(r).len().max(1) as f32) * 100.);
                let mut badge = if is_best {
                    format!("BEST {prob:.0}% | BUST {:.0}%", sl.p_player_bust * 100.)
                } else {
                    format!("{prob:.0}% | BUST {:.0}%", sl.p_player_bust * 100.)
                };
                if sl.p_fam_kill >= 0.01 {
                    badge.push_str(&format!(" | KILL {:.0}%", sl.p_fam_kill * 100.));
                }
                let color = if sl.p_player_bust <= 0.15 {
                    CLR_GREEN
                } else {
                    CLR_GOLD
                };
                let drawn = m.push_choice_box(
                    s.glasses.get(sl.slot).copied().flatten().map(|g| g.rect),
                    is_best,
                    color,
                    badge,
                );
                if is_best {
                    any_best_drawn |= drawn;
                }
            }
            if !best_slots.is_empty() && !any_best_drawn {
                m.announce(
                    format!(
                        "BEST {} ({best_prob:.0}%)",
                        format_target_banner(best_slots[0], &best_slots)
                    ),
                    CLR_GOLD,
                    false,
                );
            }
        }
        "DiscardExcess" => {
            let best_kind = a
                .best_action
                .iter()
                .chain(&a.recommendations)
                .find_map(|r| match Action::from_index(r.action)? {
                    DiscardCardType(kind) => Some(kind),
                    _ => None,
                });
            let mut marked_best = false;
            for c in &s.hand_cards {
                if c.selected {
                    continue;
                }
                let kind = hand_card_kind(c.skill_id);
                let p = kind.map_or(0.0, |k| action_prob(a, DiscardCardType(k)) * 100.);
                let is_best = kind.is_some() && kind == best_kind;
                let badge = if is_best {
                    format!("BEST DISCARD {p:.0}%")
                } else {
                    format!("DISCARD {p:.0}%")
                };
                let drawn = m.push_choice_box(Some(c.rect), is_best, CLR_RED, badge);
                if is_best && drawn {
                    marked_best = true;
                }
            }
            if !marked_best {
                m.announce(
                    rec.map_or_else(|| "DISCARD".into(), |r| r.label.clone()),
                    CLR_RED,
                    false,
                );
            }
        }
        "SoulShop" => m.shop(a, s, best),
        _ => {}
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_engine::advisor::{
        ActionRecommendation, DrinkProb, EvalSnapshot, ShopOfferSummary, ShopSummary,
        SlotBeliefSummary,
    };

    fn fixture() -> (AdviceOutput, ScreenLayout, ScreenRect) {
        let advice = AdviceOutput {
            seq: 1,
            status: "ok".to_string(),
            message: "BUY Test (50c)".to_string(),
            warning: None,
            round: 12,
            phase: "SelectGlass".to_string(),
            eval: Some(EvalSnapshot {
                p_clear: 0.85,
                p_nd: 0.62,
                p_win_round: 0.91,
                expected_toasts: 1.0,
            }),
            best_action: Some(ActionRecommendation {
                action: 25,
                label: "Drink Glass 2".to_string(),
                slot: Some(1),
                equiv_slots: vec![],
                prob: 0.9,
                p_clear: 0.85,
                p_nd: 0.62,
                p_win_round: 0.91,
                expected_toasts: 1.0,
            }),
            recommendations: vec![ActionRecommendation {
                action: 25,
                label: "Drink Glass 2".to_string(),
                slot: Some(1),
                equiv_slots: vec![],
                prob: 0.9,
                p_clear: 0.85,
                p_nd: 0.62,
                p_win_round: 0.91,
                expected_toasts: 1.0,
            }],
            slots: vec![
                SlotBeliefSummary {
                    slot: 0,
                    intact: true,
                    opened: false,
                    first_pick: true,
                    mult: 3,
                    certain: false,
                    expected_alc: 5.0,
                    p_player_bust: 0.0,
                    p_fam_kill: 0.0,
                    top_drinks: vec![DrinkProb {
                        drink_id: 20,
                        name: "Hellquila".to_string(),
                        alcohol: 5,
                        prob: 1.0,
                    }],
                },
                SlotBeliefSummary {
                    slot: 1,
                    intact: true,
                    opened: true,
                    first_pick: false,
                    mult: 1,
                    certain: true,
                    expected_alc: 1.0,
                    p_player_bust: 0.0,
                    p_fam_kill: 0.5,
                    top_drinks: vec![DrinkProb {
                        drink_id: 10,
                        name: "Hellmouth".to_string(),
                        alcohol: 1,
                        prob: 1.0,
                    }],
                },
            ],
            shop: Some(ShopSummary {
                scanned: 1,
                total: 1,
                searches_left: 1,
                offers: vec![ShopOfferSummary {
                    slot: 0,
                    soul_id: "SOULS_COMMON_BLESSED01".to_string(),
                    name: "Blessed Soul".to_string(),
                    category: "Common".to_string(),
                    cost: 50,
                    buy_order: Some(1),
                }],
            }),
            search_ms: 1.2,
        };

        let rect = ScreenRect {
            x0: 1.,
            y0: 2.,
            x1: 4.,
            y1: 6.,
        };
        let glass = crate::screen::ScreenGlass {
            rect,
            label_x: 3.,
            label_y: 1.,
        };
        let mut screen = ScreenLayout {
            glasses: [Some(glass); 3],
            choice_left: Some(rect),
            choice_right: Some(rect),
            right_button: Some(rect),
            ..Default::default()
        };
        screen.hand_cards=serde_json::from_str(r#"[{"slot":0,"skill_id":8,"sealed":true,"selected":true,"rect":{"x0":0,"y0":0,"x1":1,"y1":1}},{"slot":1,"skill_id":8,"rect":{"x0":1,"y0":2,"x1":4,"y1":6}}]"#).unwrap();
        (advice, screen, rect)
    }

    #[test]
    fn overlay_model_formats_slots_mult_pick_and_shop() {
        let (advice, screen, _) = fixture();

        let model = build(&advice, &screen, None);
        assert!(model.visible);
        assert_eq!(model.hud.bar.unwrap().color, CLR_GREEN);
        assert_eq!(model.hud.title, "PUKEY AI | Round 12");
        assert_eq!(model.hud.footer, "Full  |  [F8] Cycle");
        for text in [
            "Round Win    91.0%",
            "Run Clear    85.0%",
            "1) Drink Glass 2",
            "[BUY]  Blessed Soul (50c)",
        ] {
            assert!(
                model.hud.lines.iter().any(|l| l.text.contains(text)),
                "missing `{text}` in {:?}",
                model.hud.lines
            );
        }
        assert!(model.pills.is_empty());
        assert_eq!(model.boxes.len(), 2);
        let best_box = model.boxes.iter().find(|b| b.emphasized).unwrap();
        assert_eq!(best_box.color, CLR_GREEN);
        assert_eq!(
            best_box.badge.as_deref(),
            Some("BEST 90% | BUST 0% | KILL 50%")
        );
        let other_box = model.boxes.iter().find(|b| !b.emphasized).unwrap();
        assert_eq!(other_box.color, CLR_MUTED);
        assert_eq!(other_box.badge.as_deref(), Some("0% | BUST 0%"));
        let off = build_overlay_model(
            OverlayMode::Off,
            &OverlayContext {
                advice: &advice,
                screen: Some(&screen),
                latched_targeted: None,
                latched_equiv_slots: &[],
                win_rate: None,
            },
        );
        assert!(!off.visible);
        assert!(off.hud.title.is_empty() && off.hud.lines.is_empty() && off.hud.footer.is_empty());
        assert!(off.hud.bar.is_none());
        assert!(off.boxes.is_empty() && off.pills.is_empty() && off.banner.is_none());
    }

    #[test]
    fn button_recommendations_and_missing_geometry() {
        let (mut advice, screen, _) = fixture();
        for (phase, action, badge) in [
            ("BoardReroll", 0, "ACCEPT"),
            ("BoardReroll", 1, "REROLL"),
            ("FamRuleSuggest", 42, "ACCEPT"),
            ("FamRuleSuggest", 43, "CHANGE"),
            ("TrickPhase", 2, "PASS TO DRINK"),
        ] {
            advice.phase = phase.into();
            advice.best_action.as_mut().unwrap().action = action;
            assert!(
                build(&advice, &ScreenLayout::default(), None)
                    .banner
                    .unwrap()
                    .headline
                    .starts_with(badge)
            );
            let model = build(&advice, &screen, None);
            let best_badge_prefix = if badge == "PASS TO DRINK" {
                "BEST PASS"
            } else {
                match badge {
                    "ACCEPT" => "BEST ACCEPT",
                    "REROLL" => "BEST REROLL",
                    _ => "BEST CHANGE",
                }
            };
            let best_box = model.boxes.iter().find(|b| b.emphasized).unwrap();
            assert!(
                best_box
                    .badge
                    .as_ref()
                    .unwrap()
                    .starts_with(best_badge_prefix)
            );
            assert!(model.boxes.len() >= 2 || phase == "TrickPhase");
        }
    }

    #[test]
    fn targeted_card_skips_sealed_duplicate_and_latches_through_resolution() {
        let (mut advice, mut screen, rect) = fixture();
        advice.phase = "TrickPhase".into();
        advice.best_action.as_mut().unwrap().action = 18;
        let model = build(&advice, &screen, None);
        assert_eq!(model.boxes.len(), 3);
        assert_eq!(model.boxes[0].rect, rect);
        assert!(model.boxes[0].emphasized);
        assert_eq!(model.pills[1].text, "BUST 0% | KILL 50%");
        advice.phase = "Resolving".into();
        screen.waiting_glass_select = true;
        assert!(
            build(&advice, &screen, Some(Action::UseCheck(1)))
                .banner
                .unwrap()
                .headline
                .contains("CLICK GLASS 2 (C)")
        );
        screen.hoh_coinflip_open = true;
        let model = build(&advice, &screen, Action::from_index(23));
        assert!(model.boxes.is_empty() && model.pills.is_empty());
        let banner = model.banner.unwrap();
        assert_eq!(banner.headline, "STOP ON HELL  (HELLSPIRYTUS +9)");
        assert_eq!(banner.subline.as_deref(), Some("Target: GLASS 3 (R)"));
        assert_eq!(banner.accent_color, CLR_RED);
    }

    #[test]
    fn discard_skips_selected_duplicate_and_switches_to_confirmation() {
        let (mut advice, mut screen, rect) = fixture();

        advice.phase = "DiscardExcess".into();
        advice.recommendations[0].action = 34;
        let model = build(&advice, &screen, None);
        assert_eq!(model.boxes[0].rect, rect);
        assert!(
            model.boxes[0]
                .badge
                .as_deref()
                .unwrap()
                .starts_with("BEST DISCARD")
        );
        screen.discard_mode = true;
        screen.discard_can_confirm = true;
        let ready = build(&advice, &screen, None);
        assert_eq!(ready.boxes[0].badge.as_deref(), Some("BEST CONFIRM"));
        assert!(
            ready
                .hud
                .lines
                .iter()
                .any(|l| l.text == "Ready to confirm discard" && l.color == CLR_GREEN && l.bold)
        );
        assert!(
            ready
                .hud
                .lines
                .iter()
                .all(|l| !l.text.starts_with("1) ") && !l.text.contains("Discard"))
        );
        screen.discard_mode = false;
        let stale = build(&advice, &screen, None);
        assert!(
            stale
                .boxes
                .iter()
                .all(|b| b.badge.as_deref() != Some("BEST CONFIRM"))
        );
        assert!(
            stale
                .hud
                .lines
                .iter()
                .all(|l| l.text != "Ready to confirm discard")
        );
    }

    #[test]
    fn shop_boxes_and_confirmation_follow_offer_identity() {
        let (mut advice, mut screen, rect) = fixture();
        advice.phase = "SoulShop".into();
        screen.shop_spots = serde_json::from_str(
            r#"[
                {"point_id":7,"rect":{"x0":10,"y0":20,"x1":50,"y1":80},"soul_id":"SOULS_COMMON_BLESSED01","inspected":true,"is_interacting":true},
                {"point_id":8,"rect":{"x0":60,"y0":20,"x1":100,"y1":80},"soul_id":null,"inspected":false,"is_interacting":false}
            ]"#,
        )
        .unwrap();
        screen.shop_exit = Some(ScreenRect {
            x0: 200.,
            y0: 20.,
            x1: 260.,
            y1: 120.,
        });
        advice.status = "scanning".into();
        advice.shop.as_mut().unwrap().offers[0].buy_order = None;
        let scanning_3d = build(&advice, &screen, None);
        assert_eq!(scanning_3d.boxes.len(), 2);
        assert_eq!(scanning_3d.boxes[0].badge.as_deref(), Some("SCANNED"));
        assert_eq!(scanning_3d.boxes[1].badge.as_deref(), Some("INSPECT"));

        // Opening the popup while scanning highlights CANCEL ("마시지 않는다").
        screen.shop_confirm_yes = Some(rect);
        screen.shop_confirm_no = Some(ScreenRect { x0: 0., ..rect });
        screen.shop_interacting_point_id = Some(7);
        screen.shop_interacting_soul_id = Some("SOULS_COMMON_BLESSED01".into());
        let scanning_popup = build(&advice, &screen, None);
        assert_eq!(scanning_popup.boxes.len(), 2);
        assert!(scanning_popup.boxes[0].emphasized);
        assert_eq!(
            scanning_popup.boxes[0].badge.as_deref(),
            Some("BEST CANCEL 100%")
        );
        assert_eq!(
            scanning_popup.boxes[1].badge.as_deref(),
            Some("SCAN FIRST 0%")
        );

        // Once 3/3 are scanned (even while still inside the 3rd inspection popup),
        // recommending BuySoul(0) highlights "Drink/Buy" in place.
        advice.status = "ok".into();
        advice.best_action.as_mut().unwrap().action = Action::BuySoulOffer(0).to_index();
        advice.best_action.as_mut().unwrap().prob = 0.88;
        advice.recommendations[0] = advice.best_action.clone().unwrap();
        advice.shop.as_mut().unwrap().offers[0].buy_order = Some(1);
        let buy_popup = build(&advice, &screen, None);
        assert!(buy_popup.boxes[0].emphasized);
        assert_eq!(buy_popup.boxes[0].badge.as_deref(), Some("BEST BUY 88%"));
        assert_eq!(buy_popup.boxes[1].badge.as_deref(), Some("CANCEL 12%"));

        // Recommending a different offer or Leave emphasizes CANCEL inside the popup.
        advice.best_action.as_mut().unwrap().action = Action::LeaveSoulShop.to_index();
        advice.shop.as_mut().unwrap().offers[0].buy_order = None;
        let skip_popup = build(&advice, &screen, None);
        assert!(skip_popup.boxes[0].emphasized);
        assert!(
            skip_popup.boxes[0]
                .badge
                .as_deref()
                .unwrap()
                .starts_with("BEST CANCEL")
        );

        // Closing the popup in 3D view with LeaveSoulShop best shows BEST LEAVE on exit AND BUY 0% on spot.
        screen.shop_spots[0].is_interacting = false;
        screen.shop_confirm_yes = None;
        screen.shop_confirm_no = None;
        screen.shop_interacting_point_id = None;
        screen.shop_interacting_soul_id = None;
        let leave_3d = build(&advice, &screen, None);
        assert!(
            leave_3d
                .boxes
                .iter()
                .any(|b| b.emphasized && b.badge.as_deref().unwrap().starts_with("BEST LEAVE"))
        );
        assert!(
            leave_3d
                .boxes
                .iter()
                .any(|b| b.badge.as_deref() == Some("BUY 0%"))
        );

        // Multi-buy bundle `{0, 2}` where both have `buy_order = Some(_)` and `best = BuySoulOffer(2)`:
        // immediate instructions (banner, 3D best box, and popup BUY vs CANCEL) must follow `best`, not slot 0.
        let mut bundle_advice = advice.clone();
        let make_rec = |slot: usize, name: &str, prob: f32| ActionRecommendation {
            action: Action::BuySoulOffer(slot).to_index(),
            label: format!("Buy {name} (50c)"),
            slot: Some(slot),
            equiv_slots: vec![],
            prob,
            p_clear: 0.9,
            p_nd: 0.7,
            p_win_round: 0.95,
            expected_toasts: 1.0,
        };
        bundle_advice.best_action = Some(make_rec(2, "Offer Two", 0.75));
        bundle_advice.recommendations = vec![
            make_rec(2, "Offer Two", 0.75),
            make_rec(0, "Offer Zero", 0.25),
        ];
        bundle_advice.shop = Some(ShopSummary {
            scanned: 3,
            total: 3,
            searches_left: 0,
            offers: vec![
                ShopOfferSummary {
                    slot: 0,
                    soul_id: "SOULS_COMMON_BLESSED01".into(),
                    name: "Offer Zero".into(),
                    category: "Common".into(),
                    cost: 50,
                    buy_order: Some(2),
                },
                ShopOfferSummary {
                    slot: 2,
                    soul_id: "SOULS_COMMON_DRUNKARD01".into(),
                    name: "Offer Two".into(),
                    category: "Common".into(),
                    cost: 50,
                    buy_order: Some(1),
                },
            ],
        });
        let mut bundle_screen = screen.clone();
        bundle_screen.shop_spots = serde_json::from_str(
            r#"[
                {"point_id":7,"rect":{"x0":10,"y0":20,"x1":50,"y1":80},"soul_id":"SOULS_COMMON_BLESSED01","inspected":true,"is_interacting":false},
                {"point_id":9,"rect":{"x0":120,"y0":20,"x1":160,"y1":80},"soul_id":"SOULS_COMMON_DRUNKARD01","inspected":true,"is_interacting":false}
            ]"#,
        )
        .unwrap();
        let bundle_3d = build(&bundle_advice, &bundle_screen, None);
        assert_eq!(bundle_3d.banner.unwrap().headline, "BUY Offer Two (75%)");
        assert!(
            bundle_3d
                .boxes
                .iter()
                .any(|b| b.emphasized && b.badge.as_deref() == Some("BEST BUY 75%"))
        );
        assert!(
            bundle_3d
                .boxes
                .iter()
                .any(|b| !b.emphasized && b.badge.as_deref() == Some("BUY 25%"))
        );

        bundle_screen.shop_confirm_yes = Some(rect);
        bundle_screen.shop_confirm_no = Some(ScreenRect { x0: 0., ..rect });
        bundle_screen.shop_popup_open = true;
        bundle_screen.shop_interacting_point_id = Some(7);
        bundle_screen.shop_interacting_soul_id = Some("SOULS_COMMON_BLESSED01".into());
        let popup_on_0 = build(&bundle_advice, &bundle_screen, None);
        assert_eq!(
            popup_on_0.banner.unwrap().headline,
            "BUY Offer Two FIRST -> CANCEL"
        );
        assert!(
            popup_on_0
                .hud
                .lines
                .iter()
                .any(|l| l.text.starts_with("[BUY #1] Offer Two"))
        );
        assert!(
            popup_on_0
                .hud
                .lines
                .iter()
                .any(|l| l.text.starts_with("[BUY #2] Offer Zero"))
        );
        assert!(
            popup_on_0
                .boxes
                .iter()
                .any(|b| b.emphasized && b.badge.as_deref() == Some("BEST CANCEL 75%"))
        );

        // Partial 2/3 F7 multi-buy bundle must still tell user to buy Offer Two first (not SKIP OFFER).
        let mut partial_bundle_advice = bundle_advice.clone();
        partial_bundle_advice.shop.as_mut().unwrap().scanned = 2;
        partial_bundle_advice.shop.as_mut().unwrap().searches_left = 1;
        let partial_popup_on_0 = build(&partial_bundle_advice, &bundle_screen, None);
        assert_eq!(
            partial_popup_on_0.banner.unwrap().headline,
            "PARTIAL (2/3) -> BUY Offer Two FIRST"
        );
        assert!(
            partial_popup_on_0
                .hud
                .lines
                .iter()
                .any(|l| l.text.starts_with("[BUY #1] Offer Two"))
        );
        assert!(
            partial_popup_on_0
                .hud
                .lines
                .iter()
                .any(|l| l.text.starts_with("[BUY #2] Offer Zero"))
        );
        assert!(
            partial_popup_on_0
                .boxes
                .iter()
                .any(|b| b.emphasized && b.badge.as_deref() == Some("BEST CANCEL 75%"))
        );

        bundle_screen.shop_interacting_point_id = Some(9);
        bundle_screen.shop_interacting_soul_id = Some("SOULS_COMMON_DRUNKARD01".into());
        let popup_on_2 = build(&bundle_advice, &bundle_screen, None);
        assert_eq!(popup_on_2.banner.unwrap().headline, "BUY Offer Two (75%)");
        assert!(
            popup_on_2
                .boxes
                .iter()
                .any(|b| b.emphasized && b.badge.as_deref() == Some("BEST BUY 75%"))
        );

        // Popup with missing confirm rects must retain popup banner and suppress world boxes/exit.
        for (yes, no) in [
            (None, Some(ScreenRect { x0: 0., ..rect })),
            (Some(rect), None),
            (None, None),
        ] {
            bundle_screen.shop_confirm_yes = yes;
            bundle_screen.shop_confirm_no = no;
            bundle_screen.shop_popup_open = true;
            bundle_advice.status = "scanning".into();
            let scan_missing = build(&bundle_advice, &bundle_screen, None);
            assert!(
                scan_missing
                    .banner
                    .as_ref()
                    .unwrap()
                    .headline
                    .contains("CANCEL & SCAN NEXT")
            );
            assert!(
                !scan_missing
                    .boxes
                    .iter()
                    .any(|b| matches!(b.badge.as_deref(), Some("INSPECT" | "SCANNED")))
            );

            bundle_advice.status = "ok".into();
            let ok_missing = build(&bundle_advice, &bundle_screen, None);
            assert_eq!(ok_missing.banner.unwrap().headline, "BUY Offer Two (75%)");
            assert!(
                !ok_missing
                    .boxes
                    .iter()
                    .any(|b| b.badge.as_deref().is_some_and(|t| t.contains("LEAVE")))
            );
        }

        // Explicit `shop_popup_open = true` stays in popup mode even when identity metadata is unavailable.
        bundle_screen.shop_confirm_yes = None;
        bundle_screen.shop_confirm_no = None;
        bundle_screen.shop_interacting_point_id = None;
        bundle_screen.shop_interacting_soul_id = None;
        bundle_screen.shop_popup_open = true;
        bundle_advice.status = "ok".into();
        bundle_advice.best_action.as_mut().unwrap().action = Action::LeaveSoulShop.to_index();
        let unknown_id_popup = build(&bundle_advice, &bundle_screen, None);
        assert_eq!(
            unknown_id_popup.banner.unwrap().headline,
            "SHOP DONE -> CANCEL & EXIT"
        );
        assert!(unknown_id_popup.boxes.is_empty());
    }

    #[test]
    fn shop_exit_menu_highlights_next_round_or_continue_and_suppresses_world_boxes() {
        let (mut advice, mut screen, rect) = fixture();
        advice.phase = "SoulShop".into();
        screen.shop_spots = serde_json::from_str(
            r#"[
                {"point_id":7,"rect":{"x0":10,"y0":20,"x1":50,"y1":80},"soul_id":"SOULS_COMMON_BLESSED01","inspected":true,"is_interacting":false},
                {"point_id":8,"rect":{"x0":60,"y0":20,"x1":100,"y1":80},"soul_id":null,"inspected":false,"is_interacting":false}
            ]"#,
        )
        .unwrap();
        screen.shop_exit = Some(ScreenRect {
            x0: 200.,
            y0: 20.,
            x1: 260.,
            y1: 120.,
        });
        let confirm_rect = rect;
        let continue_rect = ScreenRect {
            y0: rect.y0 + 120.,
            y1: rect.y1 + 120.,
            ..rect
        };
        screen.shop_exit_menu_open = true;
        screen.shop_exit_confirm = Some(confirm_rect);
        screen.shop_exit_continue = Some(continue_rect);

        // 1. Scanning -> BEST CONTINUE 100% on continue button, SCAN FIRST 0% on next round, no 3D boxes.
        advice.status = "scanning".into();
        let scan_menu = build(&advice, &screen, None);
        assert_eq!(scan_menu.boxes.len(), 2);
        assert_eq!(scan_menu.boxes[0].rect, continue_rect);
        assert!(scan_menu.boxes[0].emphasized);
        assert_eq!(
            scan_menu.boxes[0].badge.as_deref(),
            Some("BEST CONTINUE 100%")
        );
        assert_eq!(scan_menu.boxes[1].rect, confirm_rect);
        assert!(!scan_menu.boxes[1].emphasized);
        assert_eq!(scan_menu.boxes[1].badge.as_deref(), Some("SCAN FIRST 0%"));
        assert!(
            scan_menu
                .banner
                .unwrap()
                .headline
                .contains("CONTINUE EXPLORING")
        );

        // 2. Ready + LeaveSoulShop -> BEST NEXT ROUND on confirm button, CONTINUE on continue button.
        let leave_rec = ActionRecommendation {
            action: Action::LeaveSoulShop.to_index(),
            label: "Leave Shop".into(),
            slot: None,
            equiv_slots: vec![],
            prob: 0.69,
            p_clear: 0.9,
            p_nd: 0.7,
            p_win_round: 0.95,
            expected_toasts: 1.0,
        };
        let buy_rec = ActionRecommendation {
            action: Action::BuySoulOffer(0).to_index(),
            label: "Buy Offer Zero (50c)".into(),
            slot: Some(0),
            equiv_slots: vec![],
            prob: 0.31,
            p_clear: 0.89,
            p_nd: 0.69,
            p_win_round: 0.94,
            expected_toasts: 1.0,
        };
        advice.status = "ok".into();
        advice.best_action = Some(leave_rec.clone());
        advice.recommendations = vec![leave_rec.clone(), buy_rec.clone()];
        let leave_menu = build(&advice, &screen, None);
        assert_eq!(leave_menu.boxes.len(), 2);
        assert_eq!(leave_menu.boxes[0].rect, confirm_rect);
        assert!(leave_menu.boxes[0].emphasized);
        assert_eq!(
            leave_menu.boxes[0].badge.as_deref(),
            Some("BEST NEXT ROUND 69%")
        );
        assert_eq!(leave_menu.boxes[1].rect, continue_rect);
        assert!(!leave_menu.boxes[1].emphasized);
        assert_eq!(leave_menu.boxes[1].badge.as_deref(), Some("CONTINUE 31%"));
        assert_eq!(
            leave_menu.banner.unwrap().headline,
            "SHOP DONE -> NEXT ROUND (69%)"
        );

        // 3. Ready + BuySoulOffer -> BEST CONTINUE on continue button, NEXT ROUND on confirm button.
        let mut buy_top = buy_rec.clone();
        buy_top.prob = 0.80;
        let mut leave_alt = leave_rec;
        leave_alt.prob = 0.20;
        advice.best_action = Some(buy_top.clone());
        advice.recommendations = vec![buy_top, leave_alt];
        let buy_menu = build(&advice, &screen, None);
        assert_eq!(buy_menu.boxes.len(), 2);
        assert_eq!(buy_menu.boxes[0].rect, continue_rect);
        assert!(buy_menu.boxes[0].emphasized);
        assert_eq!(
            buy_menu.boxes[0].badge.as_deref(),
            Some("BEST CONTINUE 80%")
        );
        assert_eq!(buy_menu.boxes[1].rect, confirm_rect);
        assert!(!buy_menu.boxes[1].emphasized);
        assert_eq!(buy_menu.boxes[1].badge.as_deref(), Some("NEXT ROUND 20%"));
        assert_eq!(
            buy_menu.banner.unwrap().headline,
            format!(
                "BUY {} -> CONTINUE EXPLORING",
                advice.shop.as_ref().unwrap().offers[0].name
            )
        );

        // 4. Explicit shop_exit_menu_open with missing rects keeps banner and suppresses 3D boxes.
        screen.shop_exit_confirm = None;
        screen.shop_exit_continue = None;
        let missing_rects = build(&advice, &screen, None);
        assert!(missing_rects.boxes.is_empty());
        assert!(
            missing_rects
                .banner
                .unwrap()
                .headline
                .contains("CONTINUE EXPLORING")
        );
    }

    fn build(
        advice: &AdviceOutput,
        screen: &ScreenLayout,
        latched_targeted: Option<Action>,
    ) -> OverlayModel {
        build_overlay_model(
            OverlayMode::Full,
            &OverlayContext {
                advice,
                screen: Some(screen),
                latched_targeted,
                latched_equiv_slots: &[],
                win_rate: None,
            },
        )
    }

    #[test]
    fn overlay_metrics_scales_across_resolutions_and_clamps_within_client() {
        let panel = HudPanel {
            title: String::new(),
            bar: None,
            lines: vec![],
            footer: String::new(),
        };
        for (w, h) in [
            (3840, 2160),
            (2560, 1440),
            (1920, 1080),
            (640, 480),
            (320, 240),
            (100, 60),
        ] {
            let (x, y, pw, ph) = panel.hud_rect(w, h);
            assert_eq!(x + pw, w - y);
            assert!(x >= y && y + ph <= h);
        }
        let m4k = OverlayMetrics::for_client_height(2160);
        assert_eq!(m4k.font_px, 23);
        assert_eq!(m4k.width, 575);
        assert_eq!(m4k.line_h, 34);
        assert_eq!(m4k.footer_h, 35);
    }

    #[test]
    fn compact_labels_are_unique_across_all_actions() {
        let data = pukey_sim::GameData::load_default().unwrap();
        assert_eq!(data.souls.len(), 54);
        assert_eq!(data.active_tricks.len(), 10);
        let mut seen = std::collections::HashSet::new();
        let mut check = |label: String| {
            let short = compact_action_label(&label, 31);
            assert!(short.chars().count() <= 31, "{short}");
            assert!(seen.insert(short.clone()), "{label} collided at {short}");
        };
        for soul in &data.souls {
            check(format!("Buy {} ({}c)", soul.name, soul.required_coin));
        }
        for trick in &data.active_tricks {
            check(format!("Discard {}", trick.name));
        }
        for tier in 1..=4 {
            check(format!("Discard Demon's Liver Lv.{tier}"));
        }
        for slot in 1..=3 {
            for verb in [
                "Heaven or Hell -> Heaven",
                "Heaven or Hell -> Hell",
                "Bless Glass",
                "Check Glass",
                "Drink Glass",
                "Breakthrough Glass",
            ] {
                check(format!("{verb} {slot}"));
            }
        }
        for label in [
            "Discard Bad Buzz",
            "Accept Board",
            "Reroll Board (Free)",
            "Reroll Board (50c)",
            "Pass to Drink",
            "Drink Any Glass",
            "Check Any Glass",
            "Heaven or Hell -> Heaven Any",
            "Heaven or Hell -> Heaven 1 or 3",
        ] {
            check(label.into());
        }
        assert_eq!(seen.len(), data.souls.len() + 10 + 4 + 18 + 9);
    }

    #[test]
    fn overlay_compact_action_labels_preserve_slot_and_tier_identity() {
        let hoh_g1 = compact_action_label("Heaven or Hell -> Heaven 1", 28);
        let hoh_g2 = compact_action_label("Heaven or Hell -> Heaven 2", 28);
        let hoh_g3 = compact_action_label("Heaven or Hell -> Heaven 3", 28);
        assert_eq!(hoh_g1, "Heaven or Hell -> Heaven 1");
        assert_eq!(hoh_g2, "Heaven or Hell -> Heaven 2");
        assert_eq!(hoh_g3, "Heaven or Hell -> Heaven 3");

        let lv1 = compact_action_label("Discard Demon's Liver Lv.1", 28);
        let lv4 = compact_action_label("Discard Demon's Liver Lv.4", 28);
        assert_eq!(lv1, "Discard Demon's Liver Lv.1");
        assert_eq!(lv4, "Discard Demon's Liver Lv.4");

        let smash1 = compact_action_label("Breakthrough Glass 1", 28);
        let smash2 = compact_action_label("Breakthrough Glass 2", 28);
        assert_eq!(smash1, "Breakthrough Glass 1");
        assert_eq!(smash2, "Breakthrough Glass 2");

        assert_eq!(compact_action_label("Pass to Drink", 28), "Pass to Drink");
        assert_eq!(
            compact_action_label("Discard Bell of Confusion", 28),
            "Discard Bell of Confusion"
        );
        let long_buy = compact_action_label("Buy Soul of Endless Fermented Despair IV (250c)", 28);
        assert!(long_buy.chars().count() <= 28);
        assert!(long_buy.ends_with("IV (250c)"));

        let rec = |label: &str, slot: usize, prob: f32| ActionRecommendation {
            action: slot,
            label: label.to_string(),
            slot: Some(slot),
            equiv_slots: vec![],
            prob,
            p_clear: 0.9,
            p_nd: 0.7,
            p_win_round: 0.95,
            expected_toasts: 1.0,
        };
        let advice = AdviceOutput {
            seq: 10,
            status: "ok".to_string(),
            message: "Heaven or Hell -> Heaven 1".to_string(),
            warning: None,
            round: 12,
            phase: "TrickPhase".to_string(),
            eval: None,
            best_action: Some(rec("Heaven or Hell -> Heaven 1", 0, 0.5)),
            recommendations: vec![
                rec("Heaven or Hell -> Heaven 1", 0, 0.5),
                rec("Heaven or Hell -> Heaven 2", 1, 0.3),
                rec("Heaven or Hell -> Heaven 3", 2, 0.2),
            ],
            slots: Vec::new(),
            shop: None,
            search_ms: 1.0,
        };
        let model = hud(OverlayMode::Full, &advice, None, false);
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("Heaven or Hell -> Heaven 1"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("Heaven or Hell -> Heaven 2"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("Heaven or Hell -> Heaven 3"))
        );
    }

    #[test]
    fn overlay_wraps_long_error_messages_and_shop_states() {
        let long_path_err = AdviceOutput {
            seq: 2,
            status: "error".to_string(),
            message: concat!(
                "Failed to load C:\\Program Files (x86)\\Steam\\steamapps\\common\\",
                "PUKEY_GODDESS_SHOT_TRICK\\Binaries\\Win64\\ue4ss\\Mods\\PukeyHelper\\model.pukey: ",
                "corrupted header bytes in model weights file"
            )
            .to_string(),
            warning: None,
            round: 0,
            phase: String::new(),
            eval: None,
            best_action: None,
            recommendations: Vec::new(),
            slots: Vec::new(),
            shop: None,
            search_ms: 0.0,
        };
        let err_model = hud(OverlayMode::Full, &long_path_err, None, false);
        assert_eq!(err_model.title, "PUKEY AI");
        assert_eq!(err_model.footer, "See runtime/engine.log");
        assert_eq!(err_model.lines.len(), 3);
        for line in &err_model.lines {
            assert!(line.text.chars().count() <= 41);
            assert_eq!(line.color, CLR_RED);
            assert!(line.bold);
        }

        let shop_long = AdviceOutput {
            seq: 3,
            status: "ok".to_string(),
            message: "Buy".to_string(),
            warning: None,
            round: 50,
            phase: "SoulShop".to_string(),
            eval: None,
            best_action: Some(ActionRecommendation {
                action: 0,
                label: "Buy A Very Long Named Soul (50c)".to_string(),
                slot: None,
                equiv_slots: vec![],
                prob: 1.0,
                p_clear: 0.8,
                p_nd: 0.7,
                p_win_round: 0.9,
                expected_toasts: 1.0,
            }),
            recommendations: Vec::new(),
            slots: Vec::new(),
            shop: Some(ShopSummary {
                scanned: 3,
                total: 3,
                searches_left: 0,
                offers: vec![ShopOfferSummary {
                    slot: 0,
                    soul_id: "SOULS_COMMON_TEST".to_string(),
                    name: "An Extraordinarily Long Soul Offer Name".to_string(),
                    category: "Common".to_string(),
                    cost: 50,
                    buy_order: Some(1),
                }],
            }),
            search_ms: 0.5,
        };
        let shop_model = hud(OverlayMode::Full, &shop_long, None, false);
        assert_eq!(shop_model.title, "PUKEY AI | Round 50 - Soul Shop");
        assert_eq!(shop_model.footer, "Full  |  [F8] Cycle");
        assert!(
            shop_model
                .lines
                .iter()
                .any(|l| l.text.starts_with("1) ") && l.color == CLR_GREEN && l.bold)
        );
        assert!(
            shop_model
                .lines
                .iter()
                .any(|l| l.text.starts_with("[BUY]  ") && l.text.contains("... (50c)"))
        );

        let sample = "\u{AC00}\u{B098}\u{B2E4} \u{1F377} ".repeat(8);
        let utf8_wrapped = wrap_text(sample.trim(), 20, 3);
        assert_eq!(utf8_wrapped.len(), 3);
        for l in &utf8_wrapped {
            assert!(l.chars().count() <= 20);
        }
        assert_eq!(
            wrap_text("   abcdefghijk", 10, 2),
            vec!["abcdefghij".to_string(), "k".to_string()]
        );
        assert_eq!(wrap_text("abcdef", 2, 1), vec!["ab".to_string()]);

        let scanning_shop = AdviceOutput {
            seq: 4,
            status: "scanning".to_string(),
            message: "Inspect all Souls in room (2/3) [F7: advise now]".to_string(),
            warning: None,
            round: 10,
            phase: "SoulShop".to_string(),
            eval: None,
            best_action: None,
            recommendations: Vec::new(),
            slots: Vec::new(),
            shop: Some(ShopSummary {
                scanned: 2,
                total: 3,
                searches_left: 2,
                offers: vec![
                    ShopOfferSummary {
                        slot: 0,
                        soul_id: "SOULS_COMMON_BLESSED01".to_string(),
                        name: "Blessed Soul".to_string(),
                        category: "Common".to_string(),
                        cost: 50,
                        buy_order: None,
                    },
                    ShopOfferSummary {
                        slot: 1,
                        soul_id: "SOULS_COMMON_DRUNKARD01".to_string(),
                        name: "Drunkard's Soul".to_string(),
                        category: "Common".to_string(),
                        cost: 50,
                        buy_order: None,
                    },
                ],
            }),
            search_ms: 0.1,
        };
        let scan_model = hud(OverlayMode::Full, &scanning_shop, None, false);
        assert_eq!(scan_model.footer, "Full  |  [F8] Cycle   [F7] Eval");
        assert!(
            scan_model
                .lines
                .iter()
                .any(|l| l.text == "Inspect Souls (2/3)" && l.color == CLR_GOLD && l.bold)
        );
        let seen_lines: Vec<_> = scan_model
            .lines
            .iter()
            .filter(|l| l.text.starts_with("[seen]"))
            .collect();
        assert_eq!(seen_lines.len(), 2);
        assert!(seen_lines.iter().all(|l| l.color == CLR_WHITE));
        assert!(
            !scan_model
                .lines
                .iter()
                .any(|l| l.text.starts_with("[skip]"))
        );

        let mut ok_warn = shop_long;
        ok_warn.warning = Some("WARN: END05 TripDeath unknown (assuming no overkill)".to_string());
        let ok_warn_model = hud(OverlayMode::Full, &ok_warn, None, false);
        assert!(
            ok_warn_model
                .lines
                .iter()
                .any(|l| l.color == CLR_RED && l.bold && l.text == "Overkill risk unknown")
        );

        let mut scan_warn = scanning_shop;
        scan_warn.warning =
            Some("WARN: END05 TripDeath unknown (assuming no overkill)".to_string());
        let scan_warn_model = hud(OverlayMode::Full, &scan_warn, None, false);
        assert!(
            scan_warn_model
                .lines
                .iter()
                .any(|l| l.color == CLR_RED && l.bold && l.text == "Overkill risk unknown")
        );
    }

    #[test]
    fn hud_modes_and_win_rate_deltas_are_clean_and_spoiler_free() {
        let (advice, screen, _) = fixture();
        let wr = WinRateSnapshot {
            round_win: 0.912,
            clear: 0.854,
            delta_round_win: Some(0.042),
            delta_clear: Some(-0.015),
            round: 12,
        };
        let full = build_overlay_model(
            OverlayMode::Full,
            &OverlayContext {
                advice: &advice,
                screen: Some(&screen),
                latched_targeted: None,
                latched_equiv_slots: &[],
                win_rate: Some(wr),
            },
        );
        assert!(full.visible);
        assert!(!full.hud.title.contains("ms"));
        assert!(!full.hud.title.contains("SelectGlass"));
        assert!(!full.hud.footer.contains("[F9]"));
        assert!(!full.hud.footer.contains("[F7]"));
        assert!(full.hud.lines.iter().all(|l| {
            !l.text.contains("Rnd ")
                && !l.text.contains("R99 ")
                && !l.text.contains("ND ")
                && !l.text.contains("Rem ")
                && !l.text.starts_with(">> ")
        }));
        assert_eq!(full.hud.lines[0].text, "Round Win    91.2%");
        assert_eq!(
            full.hud.lines[0].suffix,
            Some(("+4.2%".to_string(), CLR_GREEN))
        );
        assert_eq!(full.hud.lines[1].text, "Run Clear    85.4%");
        assert_eq!(
            full.hud.lines[1].suffix,
            Some(("-1.5%".to_string(), CLR_RED))
        );

        let wr_only = build_overlay_model(
            OverlayMode::WinRate,
            &OverlayContext {
                advice: &advice,
                screen: Some(&screen),
                latched_targeted: None,
                latched_equiv_slots: &[],
                win_rate: Some(wr),
            },
        );
        assert!(wr_only.visible);
        assert!(wr_only.boxes.is_empty());
        assert!(wr_only.pills.is_empty());
        assert!(wr_only.banner.is_none());
        assert_eq!(wr_only.hud.lines.len(), 2);
        assert_eq!(wr_only.hud.footer, "Win Rate Only  |  [F8] Cycle");

        let mut stale_next_round = advice.clone();
        stale_next_round.round = 13;
        stale_next_round.eval = None;
        let stale_hud = hud(OverlayMode::WinRate, &stale_next_round, Some(wr), false);
        assert_eq!(stale_hud.lines[2].text, "Last estimate (Round 12)");

        let mut stale_same_round = advice.clone();
        stale_same_round.eval = None;
        let stale_same = hud(OverlayMode::WinRate, &stale_same_round, Some(wr), false);
        assert_eq!(stale_same.lines[2].text, "Last estimate (updating...)");

        let mut raw_err = advice.clone();
        raw_err.status = "error".to_string();
        raw_err.message = "Unknown soul ID 'SOULS_SECRET_TEST'".to_string();
        raw_err.eval = None;
        let wr_err = hud(OverlayMode::WinRate, &raw_err, None, false);
        assert!(
            wr_err
                .lines
                .iter()
                .all(|l| !l.text.contains("SOULS_SECRET_TEST"))
        );
        assert_eq!(wr_err.lines[0].text, "Advisor error (see engine.log)");

        let tiny_delta = WinRateSnapshot {
            round_win: 0.5,
            clear: 0.5,
            delta_round_win: Some(0.0004),
            delta_clear: Some(-0.0004),
            round: 12,
        };
        let tiny_hud = hud(OverlayMode::WinRate, &advice, Some(tiny_delta), false);
        assert_eq!(tiny_hud.lines[0].suffix, None);
        assert_eq!(tiny_hud.lines[1].suffix, None);

        let mut waiting = advice;
        waiting.status = "waiting".to_string();
        waiting.eval = None;
        waiting.round = 0;
        let waiting_wr = hud(OverlayMode::WinRate, &waiting, None, false);
        assert_eq!(waiting_wr.title, "PUKEY AI");
        assert_eq!(waiting_wr.lines.len(), 1);
        assert_eq!(waiting_wr.lines[0].text, "Waiting for match state...");
        assert_eq!(waiting_wr.lines[0].color, CLR_MUTED);
        assert!(!waiting_wr.lines[0].bold);
    }

    #[test]
    fn symmetric_choices_hoh_faces_and_partial_shop_render_clearly() {
        let (mut advice, mut screen, rect) = fixture();

        // 1. 3-way symmetric SelectGlass highlights all 3 glasses with 33% each.
        advice.slots.push(SlotBeliefSummary {
            slot: 2,
            intact: true,
            opened: false,
            first_pick: false,
            mult: 1,
            certain: false,
            expected_alc: 3.0,
            p_player_bust: 0.0,
            p_fam_kill: 0.0,
            top_drinks: vec![],
        });
        let sym3 = ActionRecommendation {
            action: Action::SelectGlass(0).to_index(),
            label: "Drink Any Glass".to_string(),
            slot: Some(0),
            equiv_slots: vec![0, 1, 2],
            prob: 1.0,
            p_clear: 0.9,
            p_nd: 0.6,
            p_win_round: 0.9,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(sym3.clone());
        advice.recommendations = vec![sym3];
        let m3 = build(&advice, &screen, None);
        assert_eq!(m3.boxes.len(), 3);
        assert!(m3.boxes.iter().all(|b| b.emphasized));
        assert!(
            m3.boxes
                .iter()
                .all(|b| b.badge.as_deref().unwrap().starts_with("BEST 33%"))
        );
        let fallback3 = build(&advice, &ScreenLayout::default(), None);
        assert_eq!(fallback3.banner.unwrap().headline, "BEST ANY GLASS (100%)");

        // 2. 2-way symmetric SelectGlass highlights slots 0 and 2 with 30% each (60% group total).
        let sym2 = ActionRecommendation {
            action: Action::SelectGlass(0).to_index(),
            label: "Drink Glass 1 or 3".to_string(),
            slot: Some(0),
            equiv_slots: vec![0, 2],
            prob: 0.6,
            p_clear: 0.9,
            p_nd: 0.6,
            p_win_round: 0.9,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(sym2.clone());
        advice.recommendations = vec![sym2];
        let m2 = build(&advice, &screen, None);
        assert_eq!(m2.boxes.iter().filter(|b| b.emphasized).count(), 2);
        assert!(
            m2.boxes.iter().filter(|b| b.emphasized).all(|b| b
                .badge
                .as_deref()
                .unwrap()
                .starts_with("BEST 30%"))
        );
        let fallback2 = build(&advice, &ScreenLayout::default(), None);
        assert_eq!(
            fallback2.banner.unwrap().headline,
            "BEST GLASS 1 OR 3 (L/R) (60%)"
        );

        // 3. Symmetric Check highlights all 3 glasses and labels card "Any Glass".
        advice.phase = "TrickPhase".to_string();
        screen.hand_cards = serde_json::from_str(
            r#"[{"slot":0,"skill_id":1,"rect":{"x0":1,"y0":2,"x1":4,"y1":6}}]"#,
        )
        .unwrap();
        let sym_check = ActionRecommendation {
            action: Action::UseCheck(0).to_index(),
            label: "Check Any Glass".to_string(),
            slot: Some(0),
            equiv_slots: vec![0, 1, 2],
            prob: 1.0,
            p_clear: 0.92,
            p_nd: 0.65,
            p_win_round: 0.92,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(sym_check.clone());
        advice.recommendations = vec![sym_check];
        let mc = build(&advice, &screen, None);
        assert!(
            mc.boxes
                .iter()
                .any(|b| b.badge.as_deref() == Some("BEST USE 100% -> Any Glass"))
        );
        assert_eq!(
            mc.boxes
                .iter()
                .filter(|b| b.badge.as_deref() == Some("TARGET"))
                .count(),
            3
        );
        assert_eq!(mc.banner.unwrap().headline, "CHECK -> ANY GLASS");

        // 4. HoH Heaven / Hell wording (pre-coinflip, coinflip, and fallback).
        let hoh_heaven = Action::UseHeavenOrHell {
            slot: 1,
            want_hell: false,
        };
        let pre_hoh = build_overlay_model(
            OverlayMode::Full,
            &OverlayContext {
                advice: &advice,
                screen: Some(&ScreenLayout {
                    waiting_glass_select: true,
                    glasses: screen.glasses,
                    ..Default::default()
                }),
                latched_targeted: Some(hoh_heaven),
                latched_equiv_slots: &[0, 2],
                win_rate: None,
            },
        );
        assert_eq!(
            pre_hoh.banner.as_ref().unwrap().headline,
            "HEAVEN OR HELL -> CLICK GLASS 1 OR 3 (L/R)"
        );
        assert_eq!(
            pre_hoh.banner.as_ref().unwrap().subline.as_deref(),
            Some("CHOOSE HEAVEN (WATER -3)")
        );
        let flip_hoh = build_overlay_model(
            OverlayMode::Full,
            &OverlayContext {
                advice: &advice,
                screen: Some(&ScreenLayout {
                    hoh_coinflip_open: true,
                    ..Default::default()
                }),
                latched_targeted: Some(hoh_heaven),
                latched_equiv_slots: &[1],
                win_rate: None,
            },
        );
        let fb = flip_hoh.banner.unwrap();
        assert_eq!(fb.headline, "STOP ON HEAVEN  (WATER -3)");
        assert_eq!(fb.subline.as_deref(), Some("Target: GLASS 2 (C)"));
        assert_eq!(fb.accent_color, CLR_CYAN);

        let fallback_flip = build_overlay_model(
            OverlayMode::Full,
            &OverlayContext {
                advice: &advice,
                screen: Some(&ScreenLayout {
                    hoh_coinflip_open: true,
                    ..Default::default()
                }),
                latched_targeted: None,
                latched_equiv_slots: &[],
                win_rate: None,
            },
        );
        assert_eq!(
            fallback_flip.banner.unwrap().subline.as_deref(),
            Some("HEAVEN = WATER (-3)  |  HELL = HELLSPIRYTUS (+9)")
        );

        // 5. Partial F7 SoulShop shows scope note, INSPECT on uninspected spots, and partial banner.
        advice.phase = "SoulShop".to_string();
        advice.status = "ok".to_string();
        let leave_rec = ActionRecommendation {
            action: Action::LeaveSoulShop.to_index(),
            label: "Leave Shop".to_string(),
            slot: None,
            equiv_slots: vec![],
            prob: 1.0,
            p_clear: 0.8,
            p_nd: 0.5,
            p_win_round: 0.8,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(leave_rec.clone());
        advice.recommendations = vec![leave_rec];
        advice.shop = Some(ShopSummary {
            scanned: 0,
            total: 3,
            searches_left: 2,
            offers: vec![],
        });
        screen.shop_spots = serde_json::from_str(&format!(
            r#"[{{"point_id":7,"rect":{{"x0":{},"y0":{},"x1":{},"y1":{}}},"soul_id":null,"inspected":false,"is_interacting":false}}]"#,
            rect.x0, rect.y0, rect.x1, rect.y1
        ))
        .unwrap();
        let partial_shop = build(&advice, &screen, None);
        assert!(
            partial_shop
                .hud
                .lines
                .iter()
                .any(|l| l.text == "0/3 souls inspected (inspect first)" && l.color == CLR_GOLD)
        );
        assert!(
            partial_shop
                .hud
                .lines
                .iter()
                .all(|l| !l.text.contains("Leave"))
        );
        assert_eq!(
            partial_shop.banner.unwrap().headline,
            "PARTIAL (0/3) -> INSPECT SPOTS FIRST"
        );
        assert_eq!(partial_shop.boxes[0].badge.as_deref(), Some("INSPECT"));

        // 3D exit box during 0/3 partial F7 never says BEST LEAVE 100%.
        screen.shop_exit = Some(rect);
        let partial_with_exit = build(&advice, &screen, None);
        assert!(
            partial_with_exit
                .boxes
                .iter()
                .any(|b| !b.emphasized && b.badge.as_deref() == Some("EXIT (0/3)"))
        );

        // Exit menu during 0/3 partial F7 tells player to continue & inspect first.
        screen.shop_exit_menu_open = true;
        screen.shop_exit_confirm = Some(rect);
        screen.shop_exit_continue = Some(rect);
        let partial_exit_0 = build(&advice, &screen, None);
        assert_eq!(
            partial_exit_0.banner.unwrap().headline,
            "PARTIAL (0/3) -> INSPECT SPOTS FIRST"
        );
        assert!(
            partial_exit_0
                .boxes
                .iter()
                .any(|b| b.emphasized && b.badge.as_deref() == Some("BEST CONTINUE"))
        );
        assert!(
            partial_exit_0
                .boxes
                .iter()
                .any(|b| !b.emphasized && b.badge.as_deref() == Some("INSPECT FIRST"))
        );

        // Exit menu and popup during 1/3 partial F7 never claim SHOP DONE or BEST NEXT ROUND.
        advice.shop.as_mut().unwrap().scanned = 1;
        advice.shop.as_mut().unwrap().offers = vec![ShopOfferSummary {
            slot: 0,
            soul_id: "SOULS_UNIQUE_GREED01".to_string(),
            name: "Greed".to_string(),
            cost: 100,
            category: "Unique".to_string(),
            buy_order: None,
        }];
        let partial_exit_1 = build(&advice, &screen, None);
        assert!(
            partial_exit_1
                .hud
                .lines
                .iter()
                .any(|l| l.text.starts_with("1) ") && l.text.contains("Leave"))
        );
        assert_eq!(
            partial_exit_1.banner.unwrap().headline,
            "PARTIAL (1/3) -> INSPECT OR EXIT"
        );
        assert!(partial_exit_1.boxes.iter().all(
            |b| !b.emphasized && !b.badge.as_deref().unwrap_or("").contains("BEST NEXT ROUND")
        ));

        screen.shop_exit_menu_open = false;
        screen.shop_exit_confirm = None;
        screen.shop_exit_continue = None;
        screen.shop_popup_open = true;
        screen.shop_interacting_soul_id = Some("SOULS_UNIQUE_GREED01".to_string());
        screen.shop_confirm_yes = Some(rect);
        screen.shop_confirm_no = Some(rect);
        let partial_popup = build(&advice, &screen, None);
        assert_eq!(
            partial_popup.banner.as_ref().unwrap().headline,
            "PARTIAL (1/3) -> CANCEL & INSPECT OR EXIT"
        );
        assert!(
            !partial_popup
                .banner
                .as_ref()
                .unwrap()
                .headline
                .contains("SHOP DONE")
        );
    }

    #[test]
    fn win_rate_marks_non_finite_eval_as_stale_estimate() {
        let (mut advice, _, _) = fixture();
        let prev = WinRateSnapshot {
            round_win: 0.80,
            clear: 0.70,
            delta_round_win: Some(0.05),
            delta_clear: Some(-0.02),
            round: 12,
        };
        advice.round = 13;
        advice.eval = Some(EvalSnapshot {
            p_clear: f32::NAN,
            p_nd: 0.5,
            p_win_round: 0.8,
            expected_toasts: 1.0,
        });
        let panel = hud(OverlayMode::WinRate, &advice, Some(prev), false);
        assert_eq!(panel.title, "PUKEY AI | Round 13");
        assert!(
            panel
                .lines
                .iter()
                .any(|l| l.text == "Last estimate (Round 12)" && l.color == CLR_MUTED)
        );
    }

    #[test]
    fn invalid_and_duplicate_equiv_slots_do_not_panic_or_distort_labels() {
        let (mut advice, _, _) = fixture();
        advice.phase = "SelectGlass".to_string();
        let bad = ActionRecommendation {
            action: Action::SelectGlass(0).to_index(),
            label: "Drink Glass 1".to_string(),
            slot: Some(0),
            equiv_slots: vec![0, usize::MAX, 0, 2],
            prob: 0.6,
            p_clear: 0.9,
            p_nd: 0.6,
            p_win_round: 0.9,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(bad.clone());
        advice.recommendations = vec![bad];
        let model = build(&advice, &ScreenLayout::default(), None);
        assert_eq!(
            model.banner.unwrap().headline,
            "BEST GLASS 1 OR 3 (L/R) (60%)"
        );
        assert_eq!(format_target_short(0, &[]), "Glass 1");
        assert_eq!(format_target_short(usize::MAX, &[]), "Glass");
        assert_eq!(format_target_banner(usize::MAX, &[]), "GLASS");
    }

    #[test]
    fn discard_excess_confirms_while_waiting_and_highlights_duplicate_best_cards() {
        let (mut advice, mut screen, rect) = fixture();
        advice.phase = "DiscardExcess".to_string();
        advice.status = "waiting".to_string();
        advice.message = "Waiting for discard confirmation...".to_string();
        advice.best_action = None;
        advice.recommendations.clear();
        screen.discard_mode = true;
        screen.discard_can_confirm = true;
        screen.right_button = Some(rect);
        let confirm = build(&advice, &screen, None);
        assert_eq!(confirm.boxes.len(), 1);
        assert_eq!(confirm.boxes[0].badge.as_deref(), Some("BEST CONFIRM"));
        assert!(confirm.boxes[0].emphasized);
        assert!(
            confirm
                .hud
                .lines
                .iter()
                .any(|l| l.text == "Ready to confirm discard" && l.color == CLR_GREEN && l.bold)
        );

        // discard_mode=true, discard_can_confirm=false shows neutral waiting message only.
        screen.discard_can_confirm = false;
        let not_ready = build(&advice, &screen, None);
        assert!(
            not_ready
                .boxes
                .iter()
                .all(|b| b.badge.as_deref() != Some("BEST CONFIRM"))
        );
        assert!(
            not_ready
                .hud
                .lines
                .iter()
                .all(|l| l.text != "Ready to confirm discard")
        );
        assert!(
            not_ready
                .hud
                .lines
                .iter()
                .any(|l| l.text == "Waiting for discard confirmation..." && l.color == CLR_MUTED)
        );

        // Stale discard_can_confirm with discard_mode=false must NOT show BEST CONFIRM or Ready text.
        screen.discard_mode = false;
        screen.discard_can_confirm = true;
        let stale_confirm = build(&advice, &screen, None);
        assert!(
            stale_confirm
                .boxes
                .iter()
                .all(|b| b.badge.as_deref() != Some("BEST CONFIRM"))
        );
        assert!(
            stale_confirm
                .hud
                .lines
                .iter()
                .all(|l| l.text != "Ready to confirm discard")
        );

        // Unsynced screen (screen: None) preserves current waiting messages cleanly.
        for msg in [
            "Waiting for discard confirmation...",
            "Hand within limit; waiting for next phase...",
        ] {
            advice.message = msg.to_string();
            let unsynced = build_overlay_model(
                OverlayMode::Full,
                &OverlayContext {
                    advice: &advice,
                    screen: None,
                    latched_targeted: None,
                    latched_equiv_slots: &[],
                    win_rate: None,
                },
            );
            assert!(unsynced.boxes.is_empty());
            let expected_lines = wrap_text(msg, 41, 3);
            assert!(expected_lines.iter().all(|exp| {
                unsynced
                    .hud
                    .lines
                    .iter()
                    .any(|l| l.text == *exp && l.color == CLR_MUTED)
            }));
        }

        let wr_confirm = build_overlay_model(
            OverlayMode::WinRate,
            &OverlayContext {
                advice: &advice,
                screen: Some(&screen),
                latched_targeted: None,
                latched_equiv_slots: &[],
                win_rate: None,
            },
        );
        assert!(wr_confirm.boxes.is_empty());
        assert!(wr_confirm.banner.is_none());

        advice.status = "ok".to_string();
        let disc_check = ActionRecommendation {
            action: Action::DiscardCardType(CardKind::Active(TRICK_CHECK as u8)).to_index(),
            label: "Discard Check".to_string(),
            slot: None,
            equiv_slots: vec![],
            prob: 0.8,
            p_clear: 0.9,
            p_nd: 0.6,
            p_win_round: 0.9,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(disc_check.clone());
        advice.recommendations = vec![disc_check];
        screen.discard_can_confirm = false;
        screen.hand_cards = serde_json::from_str(
            r#"[
                {"slot":0,"skill_id":1,"selected":false,"rect":{"x0":1,"y0":2,"x1":10,"y1":20}},
                {"slot":1,"skill_id":1,"selected":false,"rect":{"x0":11,"y0":2,"x1":20,"y1":20}},
                {"slot":2,"skill_id":3,"selected":true,"rect":{"x0":21,"y0":2,"x1":30,"y1":20}}
            ]"#,
        )
        .unwrap();
        let dup = build(&advice, &screen, None);
        assert_eq!(dup.boxes.len(), 2);
        assert!(dup.boxes.iter().all(|b| b.emphasized));
        assert!(
            dup.boxes
                .iter()
                .all(|b| b.badge.as_deref() == Some("BEST DISCARD 80%"))
        );
    }

    #[test]
    fn waiting_trick_phase_omits_zero_percent_choice_boxes() {
        let (mut advice, mut screen, _) = fixture();
        advice.phase = "TrickPhase".to_string();
        advice.status = "waiting".to_string();
        advice.message = "Ambiguous Heaven or Hell slot attribution".to_string();
        advice.warning = Some("WARN: Ambiguous Heaven or Hell slot attribution".to_string());
        advice.best_action = None;
        advice.recommendations.clear();
        advice.slots.clear();
        screen.hoh_coinflip_open = false;
        screen.waiting_glass_select = false;
        let model = build(&advice, &screen, None);
        assert!(model.boxes.is_empty());
        assert!(model.banner.is_none());
        assert!(
            model
                .hud
                .lines
                .iter()
                .any(|l| l.color == CLR_RED && l.bold && l.text == "Heaven or Hell target unclear")
        );
        assert!(
            model
                .hud
                .lines
                .iter()
                .any(|l| l.text == "Holding advice for this board" && l.color == CLR_MUTED)
        );
        assert!(
            !model
                .hud
                .lines
                .iter()
                .any(|l| l.text.contains("Ambiguous Heaven or Hell"))
        );
    }

    #[test]
    fn duplicate_best_trick_cards_highlight_equally() {
        let (mut advice, mut screen, _) = fixture();
        advice.phase = "TrickPhase".to_string();
        let sym_check = ActionRecommendation {
            action: Action::UseCheck(0).to_index(),
            label: "Check Any Glass".to_string(),
            slot: Some(0),
            equiv_slots: vec![0, 1, 2],
            prob: 1.0,
            p_clear: 0.974,
            p_nd: 0.65,
            p_win_round: 0.938,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(sym_check.clone());
        advice.recommendations = vec![sym_check];
        screen.hand_cards = serde_json::from_str(
            r#"[
                {"slot":0,"skill_id":1,"sealed":false,"rect":{"x0":10,"y0":20,"x1":50,"y1":80}},
                {"slot":1,"skill_id":1,"sealed":false,"rect":{"x0":60,"y0":20,"x1":100,"y1":80}},
                {"slot":2,"skill_id":1,"sealed":true,"rect":{"x0":110,"y0":20,"x1":150,"y1":80}}
            ]"#,
        )
        .unwrap();
        let m = build(&advice, &screen, None);
        let best_cards: Vec<_> = m
            .boxes
            .iter()
            .filter(|b| b.badge.as_deref() == Some("BEST USE 100% -> Any Glass"))
            .collect();
        assert_eq!(best_cards.len(), 2);
        assert!(
            best_cards
                .iter()
                .all(|b| b.emphasized && b.color == CLR_GREEN)
        );
        // Sealed copy is skipped; only the 2 unsealed Check boxes + right button + 3 target glasses exist.
        assert!(!m.boxes.iter().any(|b| b.rect.x0 == 110.0));

        // Non-targeted trick (UseCoolOff, no show_target banner): when all matching rects are
        // invalid, !marked_best_card must emit the recommendation label banner.
        let cool = ActionRecommendation {
            action: Action::UseCoolOff.to_index(),
            label: "Cool Off".to_string(),
            slot: None,
            equiv_slots: vec![],
            prob: 1.0,
            p_clear: 0.974,
            p_nd: 0.65,
            p_win_round: 0.938,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(cool.clone());
        advice.recommendations = vec![cool];
        screen.hand_cards = serde_json::from_str(
            r#"[
                {"slot":0,"skill_id":3,"sealed":false,"rect":{"x0":10,"y0":20,"x1":50,"y1":80}},
                {"slot":1,"skill_id":3,"sealed":false,"rect":{"x0":60,"y0":20,"x1":100,"y1":80}}
            ]"#,
        )
        .unwrap();
        let cool_valid = build(&advice, &screen, None);
        assert_eq!(
            cool_valid
                .boxes
                .iter()
                .filter(|b| b.badge.as_deref() == Some("BEST USE 100%"))
                .count(),
            2
        );
        assert!(cool_valid.banner.is_none());

        screen.hand_cards = serde_json::from_str(
            r#"[
                {"slot":0,"skill_id":3,"sealed":false,"rect":{"x0":10,"y0":20,"x1":10,"y1":80}},
                {"slot":1,"skill_id":3,"sealed":false,"rect":{"x0":60,"y0":20,"x1":60,"y1":80}}
            ]"#,
        )
        .unwrap();
        let cool_fallback = build(&advice, &screen, None);
        assert_eq!(
            cool_fallback.banner.as_ref().map(|b| b.headline.as_str()),
            Some("Cool Off")
        );
        assert_eq!(
            cool_fallback.banner.as_ref().map(|b| b.accent_color),
            Some(CLR_GOLD)
        );

        // DiscardExcess: when all matching cards have invalid rects, !marked_best emits the label.
        advice.phase = "DiscardExcess".to_string();
        let disc = ActionRecommendation {
            action: Action::DiscardCardType(pukey_sim::action::CardKind::Active(
                pukey_sim::state::TRICK_COOL_OFF as u8,
            ))
            .to_index(),
            label: "Discard Cool Off".to_string(),
            slot: None,
            equiv_slots: vec![],
            prob: 1.0,
            p_clear: 0.974,
            p_nd: 0.65,
            p_win_round: 0.938,
            expected_toasts: 1.0,
        };
        advice.best_action = Some(disc.clone());
        advice.recommendations = vec![disc];
        let disc_fallback = build(&advice, &screen, None);
        assert_eq!(
            disc_fallback.banner.as_ref().map(|b| b.headline.as_str()),
            Some("Discard Cool Off")
        );
        assert_eq!(
            disc_fallback.banner.as_ref().map(|b| b.accent_color),
            Some(CLR_RED)
        );
    }
}
