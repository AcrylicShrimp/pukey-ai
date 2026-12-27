#![forbid(unsafe_code)]
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct ScreenRect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ScreenHandCard {
    pub slot: usize,
    pub skill_id: i32,
    #[serde(default)]
    pub sealed: bool,
    #[serde(default)]
    pub selected: bool,
    pub rect: ScreenRect,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct ScreenGlass {
    pub rect: ScreenRect,
    pub label_x: f32,
    pub label_y: f32,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct ScreenShopSpot {
    pub point_id: i32,
    pub rect: ScreenRect,
    #[serde(default)]
    pub inspected: bool,
    #[serde(default)]
    pub soul_id: Option<String>,
    #[serde(default)]
    pub is_interacting: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct ScreenLayout {
    pub state_seq: u64,
    pub viewport_w: i32,
    pub viewport_h: i32,
    pub choice_left: Option<ScreenRect>,
    pub choice_right: Option<ScreenRect>,
    pub right_button: Option<ScreenRect>,
    #[serde(default)]
    pub hand_cards: Vec<ScreenHandCard>,
    pub discard_mode: bool,
    pub discard_selected_count: i32,
    pub discard_required_count: i32,
    pub discard_can_confirm: bool,
    #[serde(default)]
    pub glasses: [Option<ScreenGlass>; 3],
    pub waiting_glass_select: bool,
    pub hoh_coinflip_open: bool,
    #[serde(default)]
    pub shop_spots: Vec<ScreenShopSpot>,
    pub shop_exit: Option<ScreenRect>,
    pub shop_popup_open: bool,
    pub shop_confirm_yes: Option<ScreenRect>,
    pub shop_confirm_no: Option<ScreenRect>,
    pub shop_exit_menu_open: bool,
    pub shop_exit_confirm: Option<ScreenRect>,
    pub shop_exit_continue: Option<ScreenRect>,
    pub shop_interacting_point_id: Option<i32>,
    pub shop_interacting_soul_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct WidgetCardPtr {
    pub slot: usize,
    pub skill_id: i32,
    #[serde(default)]
    pub sealed: bool,
    #[serde(default)]
    pub selected: bool,
    pub addr: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct WidgetPtrs {
    pub choice_left: Option<u64>,
    pub choice_right: Option<u64>,
    pub right_button: Option<u64>,
    pub shop_confirm_yes: Option<u64>,
    pub shop_confirm_no: Option<u64>,
    pub shop_exit_confirm: Option<u64>,
    pub shop_exit_continue: Option<u64>,
    #[serde(default)]
    pub hand_cards: Vec<WidgetCardPtr>,
}

impl WidgetPtrs {
    pub fn has_any(&self) -> bool {
        self.choice_left.is_some()
            || self.choice_right.is_some()
            || self.right_button.is_some()
            || self.shop_confirm_yes.is_some()
            || self.shop_confirm_no.is_some()
            || self.shop_exit_confirm.is_some()
            || self.shop_exit_continue.is_some()
            || !self.hand_cards.is_empty()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct ScreenRequest {
    pub req_seq: u64,
    pub layout: ScreenLayout,
    #[serde(default)]
    pub widget_ptrs: WidgetPtrs,
}

impl ScreenRect {
    pub fn is_valid(self) -> bool {
        [self.x0, self.y0, self.x1, self.y1]
            .into_iter()
            .all(f32::is_finite)
            && self.x1 > self.x0
            && self.y1 > self.y0
    }
}

pub struct ClientScale(f32, f32);
impl ClientScale {
    pub fn new(viewport: (i32, i32), client: (i32, i32)) -> Self {
        let ratio = |v: i32, c: i32| if v <= 0 { 1. } else { c as f32 / v as f32 };
        Self(ratio(viewport.0, client.0), ratio(viewport.1, client.1))
    }

    pub fn point(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        let (x, y) = (x * self.0, y * self.1);
        (x.is_finite() && y.is_finite()).then_some((x, y))
    }

    pub fn rect(&self, r: ScreenRect) -> Option<ScreenRect> {
        let (x0, y0) = self.point(r.x0, r.y0)?;
        let (x1, y1) = self.point(r.x1, r.y1)?;
        (x1 > x0 && y1 > y0).then_some(ScreenRect { x0, y0, x1, y1 })
    }
}

#[test]
fn defaults_and_scaling() {
    let empty = serde_json::from_str::<ScreenLayout>("{}").unwrap();
    assert_eq!(empty, ScreenLayout::default());
    assert_eq!(empty.state_seq, 0);
    let with_seq = serde_json::from_str::<ScreenLayout>(
        r#"{"state_seq":7,"shop_exit":{"x0":10,"y0":20,"x1":50,"y1":80},"shop_popup_open":true,"shop_exit_menu_open":true,"shop_exit_confirm":{"x0":1,"y0":2,"x1":30,"y1":40},"shop_exit_continue":{"x0":1,"y0":50,"x1":30,"y1":90},"shop_interacting_point_id":8,"shop_interacting_soul_id":"SOULS_UNIQUE_GREED01"}"#,
    )
    .unwrap();
    assert_eq!(with_seq.state_seq, 7);
    assert!(with_seq.shop_popup_open);
    assert!(with_seq.shop_exit_menu_open);
    assert_eq!(
        with_seq.shop_exit,
        Some(ScreenRect {
            x0: 10.,
            y0: 20.,
            x1: 50.,
            y1: 80.
        })
    );
    assert_eq!(
        with_seq.shop_exit_confirm,
        Some(ScreenRect {
            x0: 1.,
            y0: 2.,
            x1: 30.,
            y1: 40.
        })
    );
    assert_eq!(
        with_seq.shop_exit_continue,
        Some(ScreenRect {
            x0: 1.,
            y0: 50.,
            x1: 30.,
            y1: 90.
        })
    );
    assert_eq!(with_seq.shop_interacting_point_id, Some(8));
    assert_eq!(
        with_seq.shop_interacting_soul_id.as_deref(),
        Some("SOULS_UNIQUE_GREED01")
    );
    assert!(!WidgetPtrs::default().has_any());
    let exit_ptrs = WidgetPtrs {
        shop_exit_confirm: Some(42),
        ..WidgetPtrs::default()
    };
    assert!(exit_ptrs.has_any());
    let cont_ptrs = WidgetPtrs {
        shop_exit_continue: Some(43),
        ..WidgetPtrs::default()
    };
    assert!(cont_ptrs.has_any());
    let req = serde_json::from_str::<ScreenRequest>(
        r#"{"req_seq":4,"layout":{"state_seq":7},"widget_ptrs":{"choice_left":12345,"shop_exit_confirm":54321,"hand_cards":[{"slot":0,"skill_id":2,"addr":67890}]}}"#,
    )
    .unwrap();
    assert_eq!(req.req_seq, 4);
    assert_eq!(req.widget_ptrs.choice_left, Some(12345));
    assert_eq!(req.widget_ptrs.shop_exit_confirm, Some(54321));
    assert!(req.widget_ptrs.has_any());
    assert_eq!(req.widget_ptrs.hand_cards.len(), 1);
    let scale = ClientScale::new((100, 0), (200, 300));
    assert_eq!(scale.point(3., 4.), Some((6., 4.)));
    assert!(scale.point(f32::NAN, 2.).is_none());
    assert!(
        scale
            .rect(ScreenRect {
                x0: 1.,
                x1: 1.,
                y0: 0.,
                y1: 3.
            })
            .is_none()
    );
}
