#![forbid(unsafe_code)]
use crate::screen::{ScreenLayout, ScreenRect};
use pukey_engine::advisor::AdviceOutput;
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayLine {
    pub text: String,
    pub color: u32,
    pub bold: bool,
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
        Self {
            width: sc(500),
            font_px: sc(15).max(12),
            border: sc(2).max(1),
            pad_x: sc(12),
            pad_y: sc(6),
            header_h: sc(30),
            line_h: sc(21),
            bar_h: sc(8).max(4),
            bar_advance: sc(14),
            footer_h: sc(24),
            margin_x: sc(18),
        }
    }

    pub fn panel_height(&self, line_count: usize, has_bar: bool) -> i32 {
        self.border * 2
            + self.header_h
            + self.pad_y
            + if has_bar { self.bar_advance } else { 0 }
            + (line_count as i32) * self.line_h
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

fn hud(advice: &AdviceOutput) -> HudPanel {
    let title = format!(
        "PUKEY AI v8 | R{} {} ({:.1}ms)",
        advice.round, advice.phase, advice.search_ms
    );
    let mut lines = Vec::new();
    let mut bar = None;

    if let Some(ev) = &advice.eval {
        lines.push(OverlayLine {
            text: format!(
                "Rnd {:5.1}%  Rem {:4.1}R  R99 {:5.1}%  ND {:5.1}%",
                ev.v_round * 100.0,
                ev.v_rounds,
                ev.p_clear * 100.0,
                ev.p_nd * 100.0
            ),
            color: CLR_WHITE,
            bold: false,
        });
        let fill = ev.p_clear.clamp(0.0, 1.0);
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
    }

    if advice.status == "ok"
        && let Some(best) = &advice.best_action
    {
        lines.push(OverlayLine {
            text: format!(">> {} ({:.0}%)", best.label, best.prob * 100.0),
            color: CLR_GOLD,
            bold: true,
        });
        for (i, r) in advice.recommendations.iter().take(3).enumerate() {
            let short_lbl = compact_action_label(&r.label, 19);
            lines.push(OverlayLine {
                text: format!(
                    "{}) {:<19} {:3.0}% | Rnd {:5.1}% R99 {:5.1}% ND {:4.1}%",
                    i + 1,
                    short_lbl,
                    r.prob * 100.0,
                    r.v_round * 100.0,
                    r.p_clear * 100.0,
                    r.p_nd * 100.0
                ),
                color: if i == 0 { CLR_GREEN } else { CLR_MUTED },
                bold: false,
            });
        }
    } else {
        let color = if advice.status == "error" {
            CLR_RED
        } else {
            CLR_GOLD
        };
        let raw_msg = if advice.message.is_empty() {
            advice.status.as_str()
        } else {
            advice.message.as_str()
        };
        for line in wrap_text(raw_msg, 56, 3) {
            lines.push(OverlayLine {
                text: line,
                color,
                bold: true,
            });
        }
    }

    if let Some(shop) = &advice.shop {
        let shop_hdr = format!("Shop ({}/{}): {}", shop.scanned, shop.total, shop.headline);
        for line in wrap_text(&shop_hdr, 56, 3) {
            lines.push(OverlayLine {
                text: line,
                color: CLR_GOLD,
                bold: true,
            });
        }
        let is_scanning = advice.status == "scanning";
        for off in &shop.offers {
            let (mark, color) = if is_scanning {
                ("[seen]", CLR_WHITE)
            } else if off.buy_recommended {
                ("[BUY] ", CLR_GREEN)
            } else {
                ("[skip]", CLR_MUTED)
            };
            let short_name: String = off.name.chars().take(28).collect();
            lines.push(OverlayLine {
                text: format!("{mark} {short_name} ({}c)", off.cost),
                color,
                bold: false,
            });
        }
    }

    HudPanel {
        title,
        bar,
        lines,
        footer: "[F8] HUD   [F7] Force Shop   [F9] Diag".to_string(),
    }
}

fn compact_action_label(label: &str, max_chars: usize) -> String {
    if !label.starts_with("BUY ") && label.chars().count() <= max_chars {
        return label.to_string();
    }
    let shortened = label
        .replace(" Soul", "")
        .replace(" (Breakthrough)", "")
        .replace(" -> Select Glass", " -> Glass")
        .replace("Demon's Liver ", "Liver ")
        .replace(" Glass ", " G");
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
pub struct OverlayMarker {
    pub x: f32,
    pub y: f32,
    pub text: String,
    pub color: u32,
    pub emphasized: bool,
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
    pub markers: Vec<OverlayMarker>,
    pub banner: Option<OverlayBanner>,
}

pub struct OverlayContext<'a> {
    pub advice: &'a AdviceOutput,
    pub screen: Option<&'a ScreenLayout>,
    pub latched_targeted: Option<Action>,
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
                fill_alpha: 40,
                badge: Some(badge),
                badge_color: color,
                emphasized: true,
            })
        } else {
            self.announce(badge, color, false)
        }
    }

    fn show_target(&mut self, screen: &ScreenLayout, action: Action) {
        let Some((name, slot, hell)) = target(action) else {
            return;
        };
        let Some(pos) = ["L", "C", "R"].get(slot) else {
            return;
        };
        let stop = screen.hoh_coinflip_open;
        if !stop {
            self.highlight(
                screen.glasses[slot].map(|g| g.rect),
                CLR_CYAN,
                "TARGET".into(),
            )
        }
        let click = if !stop && screen.waiting_glass_select {
            "CLICK "
        } else {
            ""
        };
        let verb = if stop { "STOP ON" } else { "PICK" };
        let subline = hell.map(|back| {
            if back {
                format!("{verb} BACK (HELLSPIRYTUS +9)")
            } else {
                format!("{verb} FRONT (WATER -3)")
            }
        });
        self.banner = Some(OverlayBanner {
            headline: format!("{name} -> {click}GLASS {} ({pos})", slot + 1),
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
        let leave = best == Some(Action::LeaveSoulShop);
        if leave {
            self.announce("SHOP DONE -> EXIT TO BAR".into(), CLR_GREEN, true);
            if let Some(p) = s.shop_exit {
                self.markers.push(OverlayMarker {
                    x: p.x,
                    y: p.y,
                    text: "EXIT".into(),
                    color: CLR_GREEN,
                    emphasized: true,
                })
            }
        } else if let Some(o) = shop.offers.iter().find(|o| o.buy_recommended) {
            self.announce(format!("BUY {}", o.name), CLR_GREEN, true)
        } else {
            self.announce(
                format!("INSPECT SPOTS ({}/{})", shop.scanned, shop.total),
                CLR_GOLD,
                true,
            )
        }
        for spot in &s.shop_spots {
            let buy = shop
                .offers
                .iter()
                .find(|o| Some(&o.soul_id) == spot.soul_id.as_ref() && o.buy_recommended);
            if !leave {
                let (text, color, emphasized) = if buy.is_some() {
                    ("BUY", CLR_GREEN, true)
                } else if !spot.inspected {
                    ("INSPECT", CLR_GOLD, true)
                } else if a.status != "ok" {
                    ("SCANNED", CLR_CYAN, false)
                } else {
                    ("SKIP", CLR_MUTED, false)
                };
                self.markers.push(OverlayMarker {
                    x: spot.x,
                    y: spot.y,
                    text: text.into(),
                    color,
                    emphasized,
                });
            }
            if spot.is_interacting && s.shop_confirm_yes.is_some() && s.shop_confirm_no.is_some() {
                if !leave && let Some(o) = buy {
                    self.highlight(s.shop_confirm_yes, CLR_GREEN, "BUY".into());
                    self.announce(format!("BUY {}", o.name), CLR_GREEN, true)
                } else if a.status == "ok" {
                    self.highlight(s.shop_confirm_no, CLR_GOLD, "SKIP".into());
                    self.announce("SKIP OFFER".into(), CLR_GOLD, true)
                }
            }
        }
    }
}

pub fn build_overlay_model(visible: bool, ctx: &OverlayContext<'_>) -> OverlayModel {
    use Action::*;
    let a = ctx.advice;
    let empty = ScreenLayout::default();
    let s = ctx.screen.unwrap_or(&empty);
    let mut m = OverlayModel {
        visible,
        viewport_w: s.viewport_w,
        viewport_h: s.viewport_h,
        hud: hud(a),
        boxes: vec![],
        pills: vec![],
        markers: vec![],
        banner: None,
    };
    let rec = a.best_action.as_ref();
    let best = rec.and_then(|r| Action::from_index(r.action));
    let p = rec.map_or(0., |r| r.prob * 100.);
    let phase = a.phase.as_str();
    if s.hoh_coinflip_open {
        if let Some(action) = [ctx.latched_targeted, best]
            .into_iter()
            .flatten()
            .find(|act| matches!(act, UseHeavenOrHell { .. }))
        {
            m.show_target(s, action)
        } else {
            m.banner = Some(OverlayBanner {
                headline: "HEAVEN OR HELL".into(),
                subline: Some("FRONT = WATER (-3)  |  BACK = HELLSPIRYTUS (+9)".into()),
                accent_color: CLR_GOLD,
                prominent: true,
            })
        }
        return m;
    }
    if matches!(phase, "SelectGlass" | "TrickPhase" | "Resolving") {
        for sl in &a.slots {
            let Some(Some(g)) = s.glasses.get(sl.slot) else {
                continue;
            };
            let pick = SelectGlass(sl.slot);
            let mut text = String::new();
            if phase == "SelectGlass"
                && let Some(r) = rec
                    .into_iter()
                    .chain(&a.recommendations)
                    .find(|r| r.action == pick.to_index())
            {
                if best == Some(pick) {
                    text.push_str("PICK ")
                }
                text.push_str(&format!("{:.0}% | ", r.prob * 100.))
            }
            text.push_str(&format!("BUST {:.0}%", sl.p_player_bust * 100.));
            if sl.p_fam_kill >= 0.01 {
                text.push_str(&format!(" | KILL {:.0}%", sl.p_fam_kill * 100.))
            }
            m.pills.push(OverlayPill {
                anchor_x: g.label_x,
                anchor_y: g.label_y,
                text,
                text_color: CLR_WHITE,
                border_color: if best == Some(pick) {
                    CLR_GREEN
                } else {
                    CLR_CYAN
                },
            })
        }
    }
    if s.waiting_glass_select {
        if let Some(action) = ctx.latched_targeted.or(best) {
            m.show_target(s, action)
        }
        return m;
    }
    match (phase, best) {
        ("BoardReroll", Some(AcceptBoard)) | ("FamRuleSuggest", Some(AcceptFamRule)) => {
            m.highlight(s.choice_right, CLR_GREEN, format!("ACCEPT {p:.0}%"))
        }
        ("BoardReroll", Some(RerollBoard)) => {
            m.highlight(s.choice_left, CLR_GOLD, format!("REROLL {p:.0}%"))
        }
        ("FamRuleSuggest", Some(ChangeFamRule)) => {
            m.highlight(s.choice_left, CLR_GOLD, format!("CHANGE {p:.0}%"))
        }
        ("TrickPhase", Some(EndTrickPhase)) => {
            m.highlight(s.right_button, CLR_GREEN, format!("PASS / DRINK {p:.0}%"))
        }
        ("TrickPhase", Some(act)) => {
            if let Some(id) = skill(act) {
                let card = s.hand_cards.iter().find(|c| !c.sealed && c.skill_id == id);
                if let Some(c) = card {
                    m.highlight(Some(c.rect), CLR_GOLD, "USE".into())
                } else if let Some(r) = rec {
                    m.announce(r.label.clone(), CLR_GOLD, false)
                }
                m.show_target(s, act)
            }
        }
        ("SelectGlass", Some(SelectGlass(i))) => {
            let safe = a
                .slots
                .iter()
                .any(|sl| sl.slot == i && sl.p_player_bust <= 0.15);
            if let Some(g) = s.glasses[i] {
                m.highlight(
                    Some(g.rect),
                    if safe { CLR_GREEN } else { CLR_GOLD },
                    format!("PICK {p:.0}%"),
                )
            } else {
                m.announce(format!("PICK GLASS {} {p:.0}%", i + 1), CLR_GOLD, false)
            }
        }
        ("DiscardExcess", _) if s.discard_can_confirm => {
            m.highlight(s.right_button, CLR_GREEN, "CONFIRM DISCARD".into())
        }
        ("DiscardExcess", _) => {
            let card = a.recommendations.iter().find_map(|r| {
                let DiscardCardType(kind) = Action::from_index(r.action)? else {
                    return None;
                };
                s.hand_cards.iter().find(|c| {
                    !c.selected
                        && match kind {
                            CardKind::Active(i) => c.skill_id == i as i32 + 1,
                            CardKind::DemonsLiver(l) => c.skill_id == 100 + l as i32,
                            CardKind::BadBuzz => (201..=204).contains(&c.skill_id),
                        }
                })
            });
            if let Some(c) = card {
                m.highlight(Some(c.rect), CLR_RED, "DISCARD".into())
            } else {
                m.announce(
                    rec.map_or_else(|| "DISCARD".into(), |r| r.label.clone()),
                    CLR_RED,
                    false,
                )
            }
        }
        ("SoulShop", _) => m.shop(a, s, best),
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
            round: 12,
            phase: "SelectGlass".to_string(),
            eval: Some(EvalSnapshot {
                p_clear: 0.85,
                p_nd: 0.62,
                v_round: 0.91,
                v_rounds: 82.4,
            }),
            best_action: Some(ActionRecommendation {
                action: 25,
                label: "DRINK Glass 2".to_string(),
                slot: Some(1),
                prob: 0.9,
                utility: 12.0,
                delta_p_clear: 0.0,
                p_clear: 0.85,
                p_nd: 0.62,
                v_round: 0.91,
                bust: 0.01,
            }),
            recommendations: vec![ActionRecommendation {
                action: 25,
                label: "DRINK Glass 2".to_string(),
                slot: Some(1),
                prob: 0.9,
                utility: 12.0,
                delta_p_clear: 0.0,
                p_clear: 0.85,
                p_nd: 0.62,
                v_round: 0.91,
                bust: 0.01,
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
                headline: "BUY Blessed Soul (50c)".to_string(),
                offers: vec![ShopOfferSummary {
                    slot: 0,
                    soul_id: "SOULS_COMMON_BLESSED01".to_string(),
                    name: "Blessed Soul".to_string(),
                    category: "Common".to_string(),
                    cost: 50,
                    buy_recommended: true,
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
        for text in [
            ">> DRINK Glass 2 (90%)",
            "1) DRINK Glass 2",
            "[BUY]  Blessed Soul (50c)",
        ] {
            assert!(model.hud.lines.iter().any(|l| l.text.contains(text)))
        }
        assert_eq!(model.pills[1].text, "PICK 90% | BUST 0% | KILL 50%");
        assert_eq!(model.boxes[0].color, CLR_GREEN);
        assert!(
            !build_overlay_model(
                false,
                &OverlayContext {
                    advice: &advice,
                    screen: None,
                    latched_targeted: None
                }
            )
            .visible
        );
    }

    #[test]
    fn button_recommendations_and_missing_geometry() {
        let (mut advice, screen, _) = fixture();
        for (phase, action, badge) in [
            ("BoardReroll", 0, "ACCEPT"),
            ("BoardReroll", 1, "REROLL"),
            ("FamRuleSuggest", 42, "ACCEPT"),
            ("FamRuleSuggest", 43, "CHANGE"),
            ("TrickPhase", 2, "PASS / DRINK"),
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
            assert!(
                build(&advice, &screen, None).boxes[0]
                    .badge
                    .as_ref()
                    .unwrap()
                    .starts_with(badge)
            );
        }
    }

    #[test]
    fn targeted_card_skips_sealed_duplicate_and_latches_through_resolution() {
        let (mut advice, mut screen, rect) = fixture();
        advice.phase = "TrickPhase".into();
        advice.best_action.as_mut().unwrap().action = 18;
        let model = build(&advice, &screen, None);
        assert_eq!(model.boxes.len(), 2);
        assert_eq!(model.boxes[0].rect, rect);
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
        assert_eq!(
            model.banner.unwrap().subline.unwrap(),
            "STOP ON BACK (HELLSPIRYTUS +9)"
        );
    }

    #[test]
    fn discard_skips_selected_duplicate_and_switches_to_confirmation() {
        let (mut advice, mut screen, rect) = fixture();

        advice.phase = "DiscardExcess".into();
        advice.recommendations[0].action = 34;
        assert_eq!(build(&advice, &screen, None).boxes[0].rect, rect);
        screen.discard_can_confirm = true;
        assert_eq!(
            build(&advice, &screen, None).boxes[0].badge.as_deref(),
            Some("CONFIRM DISCARD")
        );
    }

    #[test]
    fn shop_markers_and_confirmation_follow_offer_identity() {
        let (mut advice, mut screen, rect) = fixture();
        advice.phase = "SoulShop".into();
        screen.shop_spots = serde_json::from_str(
            r#"[
                {"point_id":1,"x":1,"y":3,"soul_id":"SOULS_COMMON_BLESSED01","inspected":true,"is_interacting":true},
                {"point_id":2,"x":2,"y":3,"soul_id":null,"inspected":false,"is_interacting":false}
            ]"#,
        )
        .unwrap();
        screen.shop_confirm_yes = Some(rect);
        screen.shop_confirm_no = Some(ScreenRect { x0: 0., ..rect });
        advice.status = "waiting".into();
        advice.shop.as_mut().unwrap().offers[0].buy_recommended = false;
        let scanning = build(&advice, &screen, None);
        assert_eq!(scanning.markers[0].text, "SCANNED");
        assert_eq!(scanning.markers[1].text, "INSPECT");
        assert!(scanning.boxes.is_empty());

        advice.status = "ok".into();
        advice.shop.as_mut().unwrap().offers[0].buy_recommended = true;
        let model = build(&advice, &screen, None);
        assert_eq!(model.markers[0].text, "BUY");
        assert_eq!(model.boxes[0].badge.as_deref(), Some("BUY"));

        advice.shop.as_mut().unwrap().offers[0].buy_recommended = false;
        assert_eq!(
            build(&advice, &screen, None).boxes[0].badge.as_deref(),
            Some("SKIP")
        );

        screen.shop_spots[0].is_interacting = false;
        screen.shop_exit = Some(crate::screen::ScreenPoint { x: 0., y: 1. });
        advice.best_action.as_mut().unwrap().action = 47;
        let leave = build(&advice, &screen, None);
        assert_eq!(leave.markers.len(), 1);
        assert_eq!(leave.markers[0].text, "EXIT");
        assert!(!leave.markers.iter().any(|m| m.text == "INSPECT"));
    }

    fn build(
        advice: &AdviceOutput,
        screen: &ScreenLayout,
        latched_targeted: Option<Action>,
    ) -> OverlayModel {
        build_overlay_model(
            true,
            &OverlayContext {
                advice,
                screen: Some(screen),
                latched_targeted,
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
            (1920, 1080),
            (640, 480),
            (320, 240),
            (100, 60),
        ] {
            let (x, y, pw, ph) = panel.hud_rect(w, h);
            assert_eq!(x + pw, w - y);
            assert!(x >= y && y + ph <= h);
        }
        assert_eq!(OverlayMetrics::for_client_height(2160).width, 750);
    }

    #[test]
    fn compact_labels_are_unique_across_all_actions() {
        let data = pukey_sim::GameData::load_default().unwrap();
        assert_eq!(data.souls.len(), 54);
        assert_eq!(data.active_tricks.len(), 10);
        let mut seen = std::collections::HashSet::new();
        let mut check = |label: String| {
            let short = compact_action_label(&label, 19);
            assert!(short.chars().count() <= 19, "{short}");
            assert!(seen.insert(short.clone()), "{label} collided at {short}");
        };
        for soul in &data.souls {
            check(format!("BUY {} ({}c)", soul.name, soul.required_coin));
        }
        for trick in &data.active_tricks {
            check(format!("DISCARD {}", trick.name));
        }
        for tier in 1..=4 {
            check(format!("DISCARD Demon's Liver Lv.{tier}"));
        }
        for slot in 1..=3 {
            for verb in ["HoH -> WATER", "HoH -> HELL", "BLESS", "CHECK", "DRINK"] {
                check(format!("{verb} Glass {slot}"));
            }
            check(format!("SMASH Glass {slot} (Breakthrough)"));
        }
        for label in [
            "DISCARD Bad Buzz",
            "ACCEPT Board",
            "REROLL Board (Free)",
            "REROLL Board (50c)",
        ] {
            check(label.into());
        }
        assert_eq!(seen.len(), data.souls.len() + 10 + 4 + 18 + 4);
    }

    #[test]
    fn overlay_compact_action_labels_preserve_slot_and_tier_identity() {
        let hoh_g1 = compact_action_label("HoH -> WATER Glass 1", 19);
        let hoh_g2 = compact_action_label("HoH -> WATER Glass 2", 19);
        let hoh_g3 = compact_action_label("HoH -> WATER Glass 3", 19);
        assert_eq!(hoh_g1, "HoH -> WATER G1");
        assert_eq!(hoh_g2, "HoH -> WATER G2");
        assert_eq!(hoh_g3, "HoH -> WATER G3");
        assert_ne!(hoh_g1, hoh_g2);
        assert_ne!(hoh_g2, hoh_g3);

        let lv1 = compact_action_label("DISCARD Demon's Liver Lv.1", 19);
        let lv4 = compact_action_label("DISCARD Demon's Liver Lv.4", 19);
        assert!(lv1.chars().count() <= 19 && lv1.contains("Lv.1"));
        assert!(lv4.chars().count() <= 19 && lv4.contains("Lv.4"));
        assert_ne!(lv1, lv4);

        let smash1 = compact_action_label("SMASH Glass 1 (Breakthrough)", 19);
        let smash2 = compact_action_label("SMASH Glass 2 (Breakthrough)", 19);
        assert!(smash1.chars().count() <= 19 && smash1.contains("G1"));
        assert!(smash2.chars().count() <= 19 && smash2.contains("G2"));
        assert_ne!(smash1, smash2);

        assert_eq!(
            compact_action_label("END Tricks -> Select Glass", 19),
            "END Tricks -> Glass"
        );
        let bell = compact_action_label("DISCARD Bell of Confusion", 19);
        assert!(bell.chars().count() <= 19);
        assert!(bell.contains("...") && bell.ends_with("onfusion"));

        let rec = |label: &str, slot: usize, prob: f32| ActionRecommendation {
            action: slot,
            label: label.to_string(),
            slot: Some(slot),
            prob,
            utility: 1.0,
            delta_p_clear: 0.0,
            p_clear: 0.9,
            p_nd: 0.7,
            v_round: 0.95,
            bust: 0.0,
        };
        let advice = AdviceOutput {
            seq: 10,
            status: "ok".to_string(),
            message: "HoH -> WATER Glass 1".to_string(),
            round: 12,
            phase: "TrickPhase".to_string(),
            eval: None,
            best_action: Some(rec("HoH -> WATER Glass 1", 0, 0.5)),
            recommendations: vec![
                rec("HoH -> WATER Glass 1", 0, 0.5),
                rec("HoH -> WATER Glass 2", 1, 0.3),
                rec("HoH -> WATER Glass 3", 2, 0.2),
            ],
            slots: Vec::new(),
            shop: None,
            search_ms: 1.0,
        };
        let model = hud(&advice);
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("HoH -> WATER G1"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("HoH -> WATER G2"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("HoH -> WATER G3"))
        );
    }

    #[test]
    fn overlay_wraps_long_error_messages_and_shop_headlines() {
        let long_path_err = AdviceOutput {
            seq: 2,
            status: "error".to_string(),
            message: concat!(
                "Failed to load C:\\Program Files (x86)\\Steam\\steamapps\\common\\",
                "PUKEY_GODDESS_SHOT_TRICK\\Binaries\\Win64\\ue4ss\\Mods\\PukeyHelper\\model.pukey: ",
                "corrupted header bytes in model weights file"
            )
            .to_string(),
            round: 0,
            phase: String::new(),
            eval: None,
            best_action: None,
            recommendations: Vec::new(),
            slots: Vec::new(),
            shop: None,
            search_ms: 0.0,
        };
        let err_model = hud(&long_path_err);
        assert!((2..=3).contains(&err_model.lines.len()));
        for line in &err_model.lines {
            assert!(line.text.chars().count() <= 56);
        }

        let shop_long = AdviceOutput {
            seq: 3,
            status: "ok".to_string(),
            message: "BUY".to_string(),
            round: 50,
            phase: "SoulShop".to_string(),
            eval: None,
            best_action: Some(ActionRecommendation {
                action: 0,
                label: "BUY".to_string(),
                slot: None,
                prob: 1.0,
                utility: 1.0,
                delta_p_clear: 0.0,
                p_clear: 0.8,
                p_nd: 0.7,
                v_round: 0.9,
                bust: 0.0,
            }),
            recommendations: Vec::new(),
            slots: Vec::new(),
            shop: Some(ShopSummary {
                scanned: 3,
                total: 3,
                searches_left: 0,
                headline: "BUY Blessed Soul (50c) + Drunkard's Soul (50c) (+4.25% Clear)"
                    .to_string(),
                offers: Vec::new(),
            }),
            search_ms: 0.5,
        };
        let shop_model = hud(&shop_long);
        let gold_shop_lines: Vec<_> = shop_model
            .lines
            .iter()
            .filter(|l| l.color == CLR_GOLD && l.bold && !l.text.starts_with(">>"))
            .collect();
        assert_eq!(gold_shop_lines.len(), 2);
        for l in &gold_shop_lines {
            assert!(l.text.chars().count() <= 56);
        }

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
                headline: "Inspect room (2/3 scanned)".to_string(),
                offers: vec![
                    ShopOfferSummary {
                        slot: 0,
                        soul_id: "SOULS_COMMON_BLESSED01".to_string(),
                        name: "Blessed Soul".to_string(),
                        category: "Common".to_string(),
                        cost: 50,
                        buy_recommended: false,
                    },
                    ShopOfferSummary {
                        slot: 1,
                        soul_id: "SOULS_COMMON_DRUNKARD01".to_string(),
                        name: "Drunkard's Soul".to_string(),
                        category: "Common".to_string(),
                        cost: 50,
                        buy_recommended: false,
                    },
                ],
            }),
            search_ms: 0.1,
        };
        let scan_model = hud(&scanning_shop);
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
    }
}
