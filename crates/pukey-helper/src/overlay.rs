use pukey_engine::advisor::AdviceOutput;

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
    /// Computes resolution-scaled geometry anchored to a `1080p` baseline (`0.85x..=2.5x`).
    pub fn for_client_height(client_h: i32) -> Self {
        let scale = (client_h.max(480) as f32 / 1080.0).clamp(0.85, 2.5);
        let sc = |base: i32| ((base as f32) * scale).round() as i32;
        Self {
            width: sc(560),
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

    /// Places the overlay on the upper-left directly below the in-game `[ESC]` button.
    pub fn window_rect(
        &self,
        client_left: i32,
        client_top: i32,
        client_w: i32,
        client_h: i32,
        line_count: usize,
        has_bar: bool,
    ) -> (i32, i32, i32, i32) {
        let top_offset = ((client_h as f32) * 0.10).round() as i32;
        let safe_w = client_w.max(1);
        let max_w = (client_w - self.margin_x * 2).clamp(160.min(safe_w), safe_w);
        let w = self.width.min(max_w);
        let safe_h = (client_h - top_offset).max(1);
        let max_h = (client_h - top_offset - self.margin_x).clamp(80.min(safe_h), safe_h);
        let h = self.panel_height(line_count, has_bar).min(max_h);
        (client_left + self.margin_x, client_top + top_offset, w, h)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OverlayModel {
    pub visible: bool,
    pub title: String,
    pub bar: Option<OverlayBar>,
    pub lines: Vec<OverlayLine>,
    pub footer: String,
}

/// Builds a pure-Rust HUD layout model rendered by the Win32 layered click-through overlay.
pub fn build_overlay_model(visible: bool, advice: &AdviceOutput) -> OverlayModel {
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

    if !advice.slots.is_empty() {
        lines.push(OverlayLine {
            text: "Glasses Belief (Left / Center / Right):".to_string(),
            color: CLR_CYAN,
            bold: true,
        });
        for sl in &advice.slots {
            let tag = if !sl.intact {
                "GONE"
            } else if sl.first_pick {
                "PICK"
            } else if sl.opened {
                "OPEN"
            } else {
                "HIDN"
            };
            let pos = match sl.slot {
                0 => "L",
                1 => "C",
                _ => "R",
            };
            let mult_tag = if sl.mult > 1 {
                format!("x{}", sl.mult)
            } else {
                "  ".to_string()
            };
            let top: String = sl
                .top_drinks
                .iter()
                .take(2)
                .map(|d| {
                    let short_name: String = d.name.chars().take(9).collect();
                    format!("{short_name} {:.0}%", d.prob * 100.0)
                })
                .collect::<Vec<_>>()
                .join("/");
            let color = if !sl.intact || sl.first_pick {
                CLR_MUTED
            } else if sl.p_player_bust > 0.25 {
                CLR_RED
            } else if sl.certain && sl.p_player_bust < 0.01 {
                CLR_GREEN
            } else {
                CLR_WHITE
            };
            lines.push(OverlayLine {
                text: format!(
                    "G{}({}) [{}] {} E:{:+4.1} B:{:3.0}% {}",
                    sl.slot + 1,
                    pos,
                    tag,
                    mult_tag,
                    sl.expected_alc,
                    sl.p_player_bust * 100.0,
                    top
                ),
                color,
                bold: false,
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

    OverlayModel {
        visible,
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

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_engine::advisor::{
        ActionRecommendation, DrinkProb, EvalSnapshot, ShopOfferSummary, ShopSummary,
        SlotBeliefSummary,
    };

    #[test]
    fn overlay_model_formats_slots_mult_pick_and_shop() {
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

        let model = build_overlay_model(true, &advice);
        assert!(model.visible);
        assert!(model.bar.is_some());
        assert_eq!(model.bar.unwrap().color, CLR_GREEN);
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text == ">> DRINK Glass 2 (90%)")
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("1) DRINK Glass 2") && l.text.contains("90% | Rnd  91.0%"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("G1(L) [PICK] x3") && l.text.contains("Hellquila 100%"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("G2(C) [OPEN]") && l.text.contains("Hellmouth 100%"))
        );
        assert!(
            model
                .lines
                .iter()
                .any(|l| l.text.contains("[BUY]  Blessed Soul (50c)"))
        );

        let hidden = build_overlay_model(false, &advice);
        assert!(!hidden.visible);
    }

    #[test]
    fn overlay_metrics_scales_across_resolutions_and_clamps_within_client() {
        let m720 = OverlayMetrics::for_client_height(720);
        let m1080 = OverlayMetrics::for_client_height(1080);
        let m1440 = OverlayMetrics::for_client_height(1440);
        let m4k = OverlayMetrics::for_client_height(2160);

        assert_eq!(m1080.font_px, 15);
        assert_eq!(m1080.width, 560);
        assert_eq!(m4k.font_px, 30);
        assert_eq!(m4k.width, 1120);
        assert!(m720.font_px < m1080.font_px);
        assert!(m1080.font_px < m1440.font_px);
        assert!(m1440.font_px < m4k.font_px);

        let (x4k, y4k, w4k, h4k) = m4k.window_rect(0, 0, 3840, 2160, 8, true);
        assert_eq!(w4k, 1120);
        assert_eq!(x4k, m4k.margin_x);
        assert_eq!(y4k, 216);
        assert_eq!(h4k, m4k.panel_height(8, true));
        assert!(x4k + w4k <= 3840 - m4k.margin_x);
        assert!(y4k + h4k <= 2160 - m4k.margin_x);

        let (xs, ys, ws, hs) =
            OverlayMetrics::for_client_height(480).window_rect(100, 50, 640, 480, 12, true);
        assert!(xs >= 100);
        assert!(ys >= 50 + 48);
        assert!(ws <= 640 - 2 * OverlayMetrics::for_client_height(480).margin_x);
        assert!(hs <= 480 - 48 - OverlayMetrics::for_client_height(480).margin_x);

        let m320 = OverlayMetrics::for_client_height(240);
        let (x320, y320, w320, h320) = m320.window_rect(0, 0, 320, 240, 9, true);
        assert_eq!(x320, m320.margin_x);
        assert_eq!(y320, 24);
        assert!(w320 <= 320 - 2 * m320.margin_x);
        assert!(h320 <= 240 - 24 - m320.margin_x);
        assert!(h320 > m320.border * 2 + m320.header_h + m320.footer_h);

        let m_tiny = OverlayMetrics::for_client_height(60);
        let (_, _, wt, ht) = m_tiny.window_rect(0, 0, 100, 60, 9, true);
        assert!(wt <= 100);
        assert!(ht <= 54);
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
        let model = build_overlay_model(true, &advice);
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
        let err_model = build_overlay_model(true, &long_path_err);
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
        let shop_model = build_overlay_model(true, &shop_long);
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
        let scan_model = build_overlay_model(true, &scanning_shop);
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
