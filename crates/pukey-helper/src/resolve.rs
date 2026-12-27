use crate::screen::{ScreenHandCard, ScreenLayout, ScreenRect, ScreenRequest};
use serde::Serialize;

// UWidget/SWidget/FGeometry offsets verified against Ver.1.0.1 & Ver.1.0.2 Shipping.exe
// (`UWidget::GetCachedWidget` @ 0x143d84bd0 checks `MyGCWidget` (+0x118/+0x120, UUserWidget)
// and falls back to `MyWidget` (+0xF8/+0x100, non-UserWidget UWidgets such as UOverlay/UImage/UWidgetSwitcher)).
pub const MIN_USER_ADDR: u64 = 0x1_0000;
pub const PTR_ALIGN: u64 = 8;
pub const UWIDGET_MY_WIDGET_OFFSET: u64 = 0xF8;
pub const UWIDGET_MY_SHARED_CTRL_OFFSET: u64 = 0x100;
pub const UWIDGET_CACHED_WIDGET_OFFSET: u64 = 0x118;
pub const UWIDGET_SHARED_CTRL_OFFSET: u64 = 0x120;
pub const SHARED_CTRL_STRONG_COUNT_OFFSET: u64 = 0x08;
pub const SWIDGET_FLAGS_OFFSET: u64 = 0x31;
pub const SWIDGET_RENDERED_MASK: u8 = 0x19;
pub const SWIDGET_OPACITY_OFFSET: u64 = 0x1a4;
pub const SWIDGET_GEOMETRY_OFFSET: u64 = 0xC8;
pub const FGEOM_TRANSFORM_OFFSET: u64 = 0x1c;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientBounds {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolveFailure {
    pub guard: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sw: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_ctrl: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strong_count: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flags: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub render_alpha: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<[f32; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transform: Option<[f32; 6]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rect: Option<ScreenRect>,
}

impl ResolveFailure {
    fn guard(guard: &'static str) -> Self {
        Self {
            guard,
            sw: None,
            ref_ctrl: None,
            strong_count: None,
            flags: None,
            render_alpha: None,
            size: None,
            transform: None,
            rect: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolveFailureEntry {
    pub field: String,
    pub addr: u64,
    #[serde(flatten)]
    pub detail: ResolveFailure,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ResolveDiag {
    pub req_seq: u64,
    pub viewport_w: i32,
    pub viewport_h: i32,
    pub client_rect: [i32; 4],
    pub failures: Vec<ResolveFailureEntry>,
}

fn is_aligned_user_ptr(addr: u64) -> bool {
    addr >= MIN_USER_ADDR && addr.is_multiple_of(PTR_ALIGN)
}

fn read_u8<F>(addr: u64, read_bytes: &F) -> Option<u8>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    let mut buf = [0u8; 1];
    read_bytes(addr, &mut buf).then_some(buf[0])
}

fn read_i32<F>(addr: u64, read_bytes: &F) -> Option<i32>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    if !addr.is_multiple_of(4) {
        return None;
    }
    let mut buf = [0u8; 4];
    read_bytes(addr, &mut buf).then(|| i32::from_le_bytes(buf))
}

fn read_f32<F>(addr: u64, read_bytes: &F) -> Option<f32>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    if !addr.is_multiple_of(4) {
        return None;
    }
    let mut buf = [0u8; 4];
    read_bytes(addr, &mut buf).then(|| f32::from_le_bytes(buf))
}

fn read_u64<F>(addr: u64, read_bytes: &F) -> Option<u64>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    if !addr.is_multiple_of(PTR_ALIGN) {
        return None;
    }
    let mut buf = [0u8; 8];
    read_bytes(addr, &mut buf).then(|| u64::from_le_bytes(buf))
}

fn read_f32_array<const N: usize, F>(addr: u64, read_bytes: &F) -> Option<[f32; N]>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    if !addr.is_multiple_of(4) {
        return None;
    }
    let mut buf = vec![0u8; N * 4];
    if !read_bytes(addr, &mut buf) {
        return None;
    }
    let mut out = [0.0f32; N];
    let (chunks, _) = buf.as_chunks::<4>();
    for (dst, &chunk) in out.iter_mut().zip(chunks) {
        *dst = f32::from_le_bytes(chunk);
    }
    Some(out)
}

fn resolve_weak_swidget<F>(
    uwidget_addr: u64,
    sw_off: u64,
    ref_off: u64,
    read_bytes: &F,
) -> Result<u64, Box<ResolveFailure>>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    let sw_addr = uwidget_addr
        .checked_add(sw_off)
        .ok_or_else(|| Box::new(ResolveFailure::guard("uw_bad_addr")))?;
    let ref_addr = uwidget_addr
        .checked_add(ref_off)
        .ok_or_else(|| Box::new(ResolveFailure::guard("uw_bad_addr")))?;
    let Some(sw) = read_u64(sw_addr, read_bytes) else {
        return Err(Box::new(ResolveFailure::guard("uw_unreadable")));
    };
    let Some(ref_ctrl) = read_u64(ref_addr, read_bytes) else {
        let mut f = ResolveFailure::guard("uw_unreadable");
        f.sw = Some(sw);
        return Err(Box::new(f));
    };
    if !is_aligned_user_ptr(sw) {
        let mut f = ResolveFailure::guard("sw_null");
        f.sw = Some(sw);
        f.ref_ctrl = Some(ref_ctrl);
        return Err(Box::new(f));
    }
    if !is_aligned_user_ptr(ref_ctrl) {
        let mut f = ResolveFailure::guard("ref_null");
        f.sw = Some(sw);
        f.ref_ctrl = Some(ref_ctrl);
        return Err(Box::new(f));
    }
    let strong_addr = ref_ctrl
        .checked_add(SHARED_CTRL_STRONG_COUNT_OFFSET)
        .ok_or_else(|| Box::new(ResolveFailure::guard("ref_unreadable")))?;
    let Some(strong_count) = read_i32(strong_addr, read_bytes) else {
        let mut f = ResolveFailure::guard("ref_unreadable");
        f.sw = Some(sw);
        f.ref_ctrl = Some(ref_ctrl);
        return Err(Box::new(f));
    };
    if strong_count <= 0 {
        let mut f = ResolveFailure::guard("ref_zero");
        f.sw = Some(sw);
        f.ref_ctrl = Some(ref_ctrl);
        f.strong_count = Some(strong_count);
        return Err(Box::new(f));
    }
    Ok(sw)
}

/// Resolves a live `UWidget*` to its quantized client-space rectangle, or returns the exact
/// failing guard and raw field values inspected up to the failure point.
pub fn resolve_uwidget_rect<F>(
    uwidget_addr: u64,
    client_rc: ClientBounds,
    vp_w: i32,
    vp_h: i32,
    read_bytes: &F,
) -> Result<ScreenRect, Box<ResolveFailure>>
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    if !is_aligned_user_ptr(uwidget_addr) {
        return Err(Box::new(ResolveFailure::guard("uw_bad_addr")));
    }
    let sw = match resolve_weak_swidget(
        uwidget_addr,
        UWIDGET_CACHED_WIDGET_OFFSET,
        UWIDGET_SHARED_CTRL_OFFSET,
        read_bytes,
    ) {
        Ok(sw) => sw,
        Err(gc_err) => {
            if matches!(gc_err.guard, "uw_bad_addr" | "uw_unreadable") {
                return Err(gc_err);
            }
            match resolve_weak_swidget(
                uwidget_addr,
                UWIDGET_MY_WIDGET_OFFSET,
                UWIDGET_MY_SHARED_CTRL_OFFSET,
                read_bytes,
            ) {
                Ok(sw) => sw,
                Err(my_err) => {
                    if my_err.guard == "sw_null"
                        && my_err.sw == Some(0)
                        && my_err.ref_ctrl == Some(0)
                        && gc_err.guard != "sw_null"
                    {
                        return Err(gc_err);
                    }
                    return Err(my_err);
                }
            }
        }
    };

    let flags_addr = sw
        .checked_add(SWIDGET_FLAGS_OFFSET)
        .ok_or_else(|| Box::new(ResolveFailure::guard("flags_unreadable")))?;
    let Some(flags) = read_u8(flags_addr, read_bytes) else {
        let mut f = ResolveFailure::guard("flags_unreadable");
        f.sw = Some(sw);
        return Err(Box::new(f));
    };
    if (flags & SWIDGET_RENDERED_MASK) == 0 {
        let mut f = ResolveFailure::guard("flags");
        f.sw = Some(sw);
        f.flags = Some(flags);
        return Err(Box::new(f));
    }

    let opacity_addr = sw
        .checked_add(SWIDGET_OPACITY_OFFSET)
        .ok_or_else(|| Box::new(ResolveFailure::guard("opacity_unreadable")))?;
    let Some(render_alpha) = read_f32(opacity_addr, read_bytes) else {
        let mut f = ResolveFailure::guard("opacity_unreadable");
        f.sw = Some(sw);
        f.flags = Some(flags);
        return Err(Box::new(f));
    };
    if !render_alpha.is_finite() || render_alpha <= 0.0 {
        let mut f = ResolveFailure::guard("opacity");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        return Err(Box::new(f));
    }

    let geom = sw
        .checked_add(SWIDGET_GEOMETRY_OFFSET)
        .ok_or_else(|| Box::new(ResolveFailure::guard("size_unreadable")))?;
    let Some(size) = read_f32_array::<2, _>(geom, read_bytes) else {
        let mut f = ResolveFailure::guard("size_unreadable");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        return Err(Box::new(f));
    };
    let (sx, sy) = (size[0], size[1]);
    if !sx.is_finite() || !sy.is_finite() || sx <= 1.0 || sy <= 1.0 {
        let mut f = ResolveFailure::guard("size");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        f.size = Some(size);
        return Err(Box::new(f));
    }

    let xf_addr = geom
        .checked_add(FGEOM_TRANSFORM_OFFSET)
        .ok_or_else(|| Box::new(ResolveFailure::guard("xf_unreadable")))?;
    let Some(xf) = read_f32_array::<6, _>(xf_addr, read_bytes) else {
        let mut f = ResolveFailure::guard("xf_unreadable");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        f.size = Some(size);
        return Err(Box::new(f));
    };
    if !xf.iter().all(|v| v.is_finite()) {
        let mut f = ResolveFailure::guard("xf");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        f.size = Some(size);
        f.transform = Some(xf);
        return Err(Box::new(f));
    }

    let client_w = (client_rc.right - client_rc.left) as f32;
    let client_h = (client_rc.bottom - client_rc.top) as f32;
    let scale_x = if vp_w > 0 && client_w > 0.0 {
        vp_w as f32 / client_w
    } else {
        1.0
    };
    let scale_y = if vp_h > 0 && client_h > 0.0 {
        vp_h as f32 / client_h
    } else {
        1.0
    };
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (lx, ly) in [(0.0f32, 0.0f32), (sx, 0.0), (0.0, sy), (sx, sy)] {
        let abs_x = lx * xf[0] + ly * xf[2] + xf[4];
        let abs_y = lx * xf[1] + ly * xf[3] + xf[5];
        let cx = (abs_x - client_rc.left as f32) * scale_x;
        let cy = (abs_y - client_rc.top as f32) * scale_y;
        min_x = min_x.min(cx);
        min_y = min_y.min(cy);
        max_x = max_x.max(cx);
        max_y = max_y.max(cy);
    }
    let q2 = |v: f32| (v * 0.5).round() * 2.0;
    let rect = ScreenRect {
        x0: q2(min_x),
        y0: q2(min_y),
        x1: q2(max_x),
        y1: q2(max_y),
    };
    if !rect.is_valid() || rect.x1 - rect.x0 <= 2.0 || rect.y1 - rect.y0 <= 2.0 {
        let mut f = ResolveFailure::guard("rect_invalid");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        f.size = Some(size);
        f.transform = Some(xf);
        f.rect = Some(rect);
        return Err(Box::new(f));
    }
    let bound_w = if vp_w > 0 { vp_w as f32 } else { client_w };
    let bound_h = if vp_h > 0 { vp_h as f32 } else { client_h };
    if (bound_w > 0.0 && (rect.x1 <= 0.0 || rect.x0 >= bound_w))
        || (bound_h > 0.0 && (rect.y1 <= 0.0 || rect.y0 >= bound_h))
    {
        let mut f = ResolveFailure::guard("oob");
        f.sw = Some(sw);
        f.flags = Some(flags);
        f.render_alpha = Some(render_alpha);
        f.size = Some(size);
        f.transform = Some(xf);
        f.rect = Some(rect);
        return Err(Box::new(f));
    }
    Ok(rect)
}

/// Resolves all widget pointers in a `ScreenRequest`, returning the populated `ScreenLayout`
/// and any structured failure diagnostics for non-null pointers that failed resolution.
pub fn resolve_screen_request<F>(
    req: &ScreenRequest,
    client_rc: ClientBounds,
    read_bytes: &F,
) -> (ScreenLayout, Vec<ResolveFailureEntry>)
where
    F: Fn(u64, &mut [u8]) -> bool,
{
    let ptrs = &req.widget_ptrs;
    let has_ptrs = ptrs.has_any();
    let mut layout = req.layout.clone();
    layout.choice_left = None;
    layout.choice_right = None;
    layout.right_button = None;
    layout.shop_confirm_yes = None;
    layout.shop_confirm_no = None;
    layout.shop_exit_confirm = None;
    layout.shop_exit_continue = None;
    layout.hand_cards.clear();
    let mut failures = Vec::new();

    if !has_ptrs {
        return (layout, failures);
    }

    let (vp_w, vp_h) = (layout.viewport_w, layout.viewport_h);
    let mut resolve_slot = |field: &str, addr: Option<u64>, target: &mut Option<ScreenRect>| {
        if let Some(addr) = addr {
            match resolve_uwidget_rect(addr, client_rc, vp_w, vp_h, read_bytes) {
                Ok(rect) => *target = Some(rect),
                Err(detail) => {
                    failures.push(ResolveFailureEntry {
                        field: field.to_string(),
                        addr,
                        detail: *detail,
                    });
                }
            }
        }
    };

    resolve_slot("choice_left", ptrs.choice_left, &mut layout.choice_left);
    resolve_slot("choice_right", ptrs.choice_right, &mut layout.choice_right);
    resolve_slot("right_button", ptrs.right_button, &mut layout.right_button);
    resolve_slot(
        "shop_confirm_yes",
        ptrs.shop_confirm_yes,
        &mut layout.shop_confirm_yes,
    );
    resolve_slot(
        "shop_confirm_no",
        ptrs.shop_confirm_no,
        &mut layout.shop_confirm_no,
    );
    resolve_slot(
        "shop_exit_confirm",
        ptrs.shop_exit_confirm,
        &mut layout.shop_exit_confirm,
    );
    resolve_slot(
        "shop_exit_continue",
        ptrs.shop_exit_continue,
        &mut layout.shop_exit_continue,
    );

    for card in &ptrs.hand_cards {
        match resolve_uwidget_rect(card.addr, client_rc, vp_w, vp_h, read_bytes) {
            Ok(rect) => layout.hand_cards.push(ScreenHandCard {
                slot: card.slot,
                skill_id: card.skill_id,
                sealed: card.sealed,
                selected: card.selected,
                rect,
            }),
            Err(detail) => {
                failures.push(ResolveFailureEntry {
                    field: format!("hand_cards[slot={}]", card.slot),
                    addr: card.addr,
                    detail: *detail,
                });
            }
        }
    }
    layout.hand_cards.sort_by_key(|c| c.slot);
    (layout, failures)
}

/// Serializes `diag` to JSON and invokes `write_fn` only when the serialized payload
/// differs from `last_diag_json`. Updates `last_diag_json` only if `write_fn` returns `Ok(())`.
pub fn publish_resolve_diag_if_changed(
    diag: &ResolveDiag,
    last_diag_json: &mut String,
    write_fn: impl FnOnce(&[u8]) -> std::io::Result<()>,
) -> bool {
    let Ok(diag_json) = serde_json::to_string(diag) else {
        return false;
    };
    if diag_json == *last_diag_json {
        return false;
    }
    if write_fn(diag_json.as_bytes()).is_ok() {
        *last_diag_json = diag_json;
        true
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screen::{WidgetCardPtr, WidgetPtrs};
    use std::collections::BTreeMap;

    struct FakeMem {
        pages: BTreeMap<u64, Vec<u8>>,
    }

    impl FakeMem {
        fn new() -> Self {
            Self {
                pages: BTreeMap::new(),
            }
        }

        fn write_bytes(&mut self, addr: u64, data: &[u8]) {
            for (i, &b) in data.iter().enumerate() {
                let a = addr + i as u64;
                let base = a & !0xfff;
                let off = (a & 0xfff) as usize;
                let page = self.pages.entry(base).or_insert_with(|| vec![0u8; 0x1000]);
                page[off] = b;
            }
        }

        fn write_u8(&mut self, addr: u64, v: u8) {
            self.write_bytes(addr, &[v]);
        }

        fn write_i32(&mut self, addr: u64, v: i32) {
            self.write_bytes(addr, &v.to_le_bytes());
        }

        fn write_f32(&mut self, addr: u64, v: f32) {
            self.write_bytes(addr, &v.to_le_bytes());
        }

        fn write_u64(&mut self, addr: u64, v: u64) {
            self.write_bytes(addr, &v.to_le_bytes());
        }

        fn read(&self, addr: u64, dst: &mut [u8]) -> bool {
            for (i, slot) in dst.iter_mut().enumerate() {
                let a = addr + i as u64;
                let base = a & !0xfff;
                let off = (a & 0xfff) as usize;
                let Some(page) = self.pages.get(&base) else {
                    return false;
                };
                *slot = page[off];
            }
            true
        }

        fn plant_valid_widget(
            &mut self,
            uw: u64,
            sw: u64,
            ref_ctrl: u64,
            size: [f32; 2],
            xf: [f32; 6],
        ) {
            self.write_u64(uw + UWIDGET_CACHED_WIDGET_OFFSET, sw);
            self.write_u64(uw + UWIDGET_SHARED_CTRL_OFFSET, ref_ctrl);
            self.write_i32(ref_ctrl + SHARED_CTRL_STRONG_COUNT_OFFSET, 2);
            self.write_u8(sw + SWIDGET_FLAGS_OFFSET, 0x01);
            self.write_f32(sw + SWIDGET_OPACITY_OFFSET, 1.0);
            for (i, &v) in size.iter().enumerate() {
                self.write_f32(sw + SWIDGET_GEOMETRY_OFFSET + (i as u64) * 4, v);
            }
            for (i, &v) in xf.iter().enumerate() {
                self.write_f32(
                    sw + SWIDGET_GEOMETRY_OFFSET + FGEOM_TRANSFORM_OFFSET + (i as u64) * 4,
                    v,
                );
            }
        }
    }

    const CLIENT_4K: ClientBounds = ClientBounds {
        left: 100,
        top: 50,
        right: 2020,
        bottom: 1130,
    };

    #[test]
    fn resolve_uwidget_rect_applies_transform_client_offset_and_scaling() {
        let mut mem = FakeMem::new();
        // Size (225, 400) in virtual Slate coords, translated + scaled by 2x after client origin (100, 50).
        // Scale vp (3840x2160) / client (1920x1080) = 2x.
        mem.plant_valid_widget(
            0x2000_0000,
            0x3000_0000,
            0x4000_0000,
            [225.0, 400.0],
            [1.0, 0.0, 0.0, 1.0, 200.0, 150.0],
        );
        let rect = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .expect("valid widget must resolve");
        assert_eq!(
            rect,
            ScreenRect {
                x0: 200.0,
                y0: 200.0,
                x1: 650.0,
                y1: 1000.0,
            }
        );
    }

    #[test]
    fn resolve_uwidget_rect_reports_exact_guard_for_every_failure_mode() {
        let empty = FakeMem::new();
        assert_eq!(
            resolve_uwidget_rect(0x100, CLIENT_4K, 3840, 2160, &|a, b| empty.read(a, b))
                .unwrap_err()
                .guard,
            "uw_bad_addr"
        );
        assert_eq!(
            resolve_uwidget_rect(0x2000_0004, CLIENT_4K, 3840, 2160, &|a, b| empty.read(a, b))
                .unwrap_err()
                .guard,
            "uw_bad_addr"
        );
        assert_eq!(
            resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| empty.read(a, b))
                .unwrap_err()
                .guard,
            "uw_unreadable"
        );

        let mut mem = FakeMem::new();
        mem.plant_valid_widget(
            0x2000_0000,
            0x3000_0000,
            0x4000_0000,
            [200.0, 100.0],
            [1.0, 0.0, 0.0, 1.0, 120.0, 70.0],
        );

        // sw_null
        mem.write_u64(0x2000_0000 + UWIDGET_CACHED_WIDGET_OFFSET, 0);
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "sw_null");
        assert_eq!(err.sw, Some(0));

        // ref_null
        mem.write_u64(0x2000_0000 + UWIDGET_CACHED_WIDGET_OFFSET, 0x3000_0000);
        mem.write_u64(0x2000_0000 + UWIDGET_SHARED_CTRL_OFFSET, 0x10);
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "ref_null");

        // ref_zero
        mem.write_u64(0x2000_0000 + UWIDGET_SHARED_CTRL_OFFSET, 0x4000_0000);
        mem.write_i32(0x4000_0000 + SHARED_CTRL_STRONG_COUNT_OFFSET, 0);
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "ref_zero");
        assert_eq!(err.strong_count, Some(0));

        // flags (Collapsed = 0x02 fails mask 0x19)
        mem.write_i32(0x4000_0000 + SHARED_CTRL_STRONG_COUNT_OFFSET, 1);
        mem.write_u8(0x3000_0000 + SWIDGET_FLAGS_OFFSET, 0x02);
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "flags");
        assert_eq!(err.flags, Some(0x02));

        // opacity
        mem.write_u8(0x3000_0000 + SWIDGET_FLAGS_OFFSET, 0x08); // HitTestInvisible passes
        mem.write_f32(0x3000_0000 + SWIDGET_OPACITY_OFFSET, 0.0);
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "opacity");
        assert_eq!(err.render_alpha, Some(0.0));

        // size <= 1.0
        mem.write_f32(0x3000_0000 + SWIDGET_OPACITY_OFFSET, 0.7);
        mem.write_f32(0x3000_0000 + SWIDGET_GEOMETRY_OFFSET, 0.0);
        mem.write_f32(0x3000_0000 + SWIDGET_GEOMETRY_OFFSET + 4, 0.0);
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "size");
        assert_eq!(err.size, Some([0.0, 0.0]));

        // rect_invalid (collapsed by zero transform scale)
        mem.write_f32(0x3000_0000 + SWIDGET_GEOMETRY_OFFSET, 200.0);
        mem.write_f32(0x3000_0000 + SWIDGET_GEOMETRY_OFFSET + 4, 100.0);
        mem.write_f32(
            0x3000_0000 + SWIDGET_GEOMETRY_OFFSET + FGEOM_TRANSFORM_OFFSET,
            0.0,
        );
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "rect_invalid");

        // oob
        mem.write_f32(
            0x3000_0000 + SWIDGET_GEOMETRY_OFFSET + FGEOM_TRANSFORM_OFFSET,
            1.0,
        );
        mem.write_f32(
            0x3000_0000 + SWIDGET_GEOMETRY_OFFSET + FGEOM_TRANSFORM_OFFSET + 16,
            2500.0,
        );
        let err = resolve_uwidget_rect(0x2000_0000, CLIENT_4K, 3840, 2160, &|a, b| mem.read(a, b))
            .unwrap_err();
        assert_eq!(err.guard, "oob");
    }

    #[test]
    fn resolve_screen_request_sorts_hand_cards_and_collects_failures() {
        let mut mem = FakeMem::new();
        mem.plant_valid_widget(
            0x2000_1000,
            0x3000_1000,
            0x4000_1000,
            [300.0, 120.0],
            [1.0, 0.0, 0.0, 1.0, 150.0, 400.0],
        );
        mem.plant_valid_widget(
            0x2000_2000,
            0x3000_2000,
            0x4000_2000,
            [225.0, 400.0],
            [1.0, 0.0, 0.0, 1.0, 500.0, 600.0],
        );
        mem.plant_valid_widget(
            0x2000_3000,
            0x3000_3000,
            0x4000_3000,
            [0.0, 0.0], // fails size guard
            [1.0, 0.0, 0.0, 1.0, 900.0, 400.0],
        );

        let req = ScreenRequest {
            req_seq: 7,
            layout: ScreenLayout {
                state_seq: 7,
                viewport_w: 1920,
                viewport_h: 1080,
                ..ScreenLayout::default()
            },
            widget_ptrs: WidgetPtrs {
                choice_left: Some(0x2000_1000),
                choice_right: Some(0x2000_3000),
                right_button: None,
                shop_confirm_yes: None,
                shop_confirm_no: None,
                shop_exit_confirm: None,
                shop_exit_continue: None,
                hand_cards: vec![WidgetCardPtr {
                    slot: 2,
                    skill_id: 11,
                    sealed: false,
                    selected: false,
                    addr: 0x2000_2000,
                }],
            },
        };

        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let (layout, failures) = resolve_screen_request(&req, bounds, &|a, b| mem.read(a, b));
        assert!(layout.choice_left.is_some());
        assert!(layout.choice_right.is_none());
        assert_eq!(layout.hand_cards.len(), 1);
        assert_eq!(layout.hand_cards[0].slot, 2);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].field, "choice_right");
        assert_eq!(failures[0].detail.guard, "size");
    }

    #[test]
    fn resolve_screen_request_clears_stale_button_rects_on_failed_and_missing_ptrs() {
        let mut mem = FakeMem::new();
        mem.plant_valid_widget(
            0x2000_1000,
            0x3000_1000,
            0x4000_1000,
            [0.0, 0.0], // fails size guard
            [1.0, 0.0, 0.0, 1.0, 100.0, 100.0],
        );
        let stale = ScreenRect {
            x0: 10.0,
            y0: 20.0,
            x1: 30.0,
            y1: 40.0,
        };
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };

        // Case 1: Mix of failed addresses and missing (None) addresses.
        let req_mixed = ScreenRequest {
            req_seq: 10,
            layout: ScreenLayout {
                state_seq: 10,
                viewport_w: 1920,
                viewport_h: 1080,
                choice_left: Some(stale),
                choice_right: Some(stale),
                right_button: Some(stale),
                shop_confirm_yes: Some(stale),
                shop_confirm_no: Some(stale),
                shop_exit_confirm: Some(stale),
                shop_exit_continue: Some(stale),
                hand_cards: vec![ScreenHandCard {
                    slot: 0,
                    skill_id: 5,
                    sealed: false,
                    selected: false,
                    rect: stale,
                }],
                ..ScreenLayout::default()
            },
            widget_ptrs: WidgetPtrs {
                choice_left: Some(0x2000_1000),
                choice_right: None,
                right_button: Some(0x2000_9000), // unreadable
                shop_confirm_yes: None,
                shop_confirm_no: None,
                shop_exit_confirm: None,
                shop_exit_continue: None,
                hand_cards: vec![],
            },
        };
        let (layout_mixed, failures_mixed) =
            resolve_screen_request(&req_mixed, bounds, &|a, b| mem.read(a, b));
        assert!(layout_mixed.choice_left.is_none());
        assert!(layout_mixed.choice_right.is_none());
        assert!(layout_mixed.right_button.is_none());
        assert!(layout_mixed.shop_confirm_yes.is_none());
        assert!(layout_mixed.shop_confirm_no.is_none());
        assert!(layout_mixed.shop_exit_confirm.is_none());
        assert!(layout_mixed.shop_exit_continue.is_none());
        assert!(layout_mixed.hand_cards.is_empty());
        assert_eq!(failures_mixed.len(), 2);
        assert_eq!(failures_mixed[0].field, "choice_left");
        assert_eq!(failures_mixed[0].detail.guard, "size");
        assert_eq!(failures_mixed[1].field, "right_button");
        assert_eq!(failures_mixed[1].detail.guard, "uw_unreadable");

        // Case 2: All widget_ptrs missing (!has_ptrs early-return path) still clears all 8 fields.
        let req_empty_ptrs = ScreenRequest {
            req_seq: 11,
            layout: req_mixed.layout.clone(),
            widget_ptrs: WidgetPtrs::default(),
        };
        let (layout_empty, failures_empty) =
            resolve_screen_request(&req_empty_ptrs, bounds, &|a, b| mem.read(a, b));
        assert!(layout_empty.choice_left.is_none());
        assert!(layout_empty.choice_right.is_none());
        assert!(layout_empty.right_button.is_none());
        assert!(layout_empty.shop_confirm_yes.is_none());
        assert!(layout_empty.shop_confirm_no.is_none());
        assert!(layout_empty.shop_exit_confirm.is_none());
        assert!(layout_empty.shop_exit_continue.is_none());
        assert!(layout_empty.hand_cards.is_empty());
        assert!(failures_empty.is_empty());
    }

    #[test]
    fn resolve_screen_request_resolves_and_clears_shop_exit_menu_buttons() {
        let mut mem = FakeMem::new();
        mem.plant_valid_widget(
            0x2000_4000,
            0x3000_4000,
            0x4000_4000,
            [360.0, 72.0],
            [1.0, 0.0, 0.0, 1.0, 700.0, 220.0],
        );
        mem.plant_valid_widget(
            0x2000_5000,
            0x3000_5000,
            0x4000_5000,
            [360.0, 72.0],
            [1.0, 0.0, 0.0, 1.0, 700.0, 420.0],
        );
        let stale = ScreenRect {
            x0: 1.0,
            y0: 2.0,
            x1: 30.0,
            y1: 40.0,
        };
        let req = ScreenRequest {
            req_seq: 12,
            layout: ScreenLayout {
                state_seq: 12,
                viewport_w: 1920,
                viewport_h: 1080,
                shop_exit_menu_open: true,
                shop_exit_confirm: Some(stale),
                shop_exit_continue: Some(stale),
                ..ScreenLayout::default()
            },
            widget_ptrs: WidgetPtrs {
                shop_exit_confirm: Some(0x2000_4000),
                shop_exit_continue: Some(0x2000_5000),
                ..WidgetPtrs::default()
            },
        };
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let (layout, failures) = resolve_screen_request(&req, bounds, &|a, b| mem.read(a, b));
        assert!(failures.is_empty());
        assert_eq!(
            layout.shop_exit_confirm,
            Some(ScreenRect {
                x0: 700.0,
                y0: 220.0,
                x1: 1060.0,
                y1: 292.0,
            })
        );
        assert_eq!(
            layout.shop_exit_continue,
            Some(ScreenRect {
                x0: 700.0,
                y0: 420.0,
                x1: 1060.0,
                y1: 492.0,
            })
        );

        let req_fail = ScreenRequest {
            req_seq: 13,
            layout: layout.clone(),
            widget_ptrs: WidgetPtrs {
                shop_exit_confirm: Some(0x2000_9000),
                shop_exit_continue: None,
                ..WidgetPtrs::default()
            },
        };
        let (layout_fail, failures_fail) =
            resolve_screen_request(&req_fail, bounds, &|a, b| mem.read(a, b));
        assert!(layout_fail.shop_exit_confirm.is_none());
        assert!(layout_fail.shop_exit_continue.is_none());
        assert_eq!(failures_fail.len(), 1);
        assert_eq!(failures_fail[0].field, "shop_exit_confirm");
        assert_eq!(failures_fail[0].detail.guard, "uw_unreadable");
    }

    #[test]
    fn resolve_screen_request_sorts_multi_card_descending_slots() {
        let mut mem = FakeMem::new();
        mem.plant_valid_widget(
            0x2000_1000,
            0x3000_1000,
            0x4000_1000,
            [100.0, 200.0],
            [1.0, 0.0, 0.0, 1.0, 800.0, 500.0],
        );
        mem.plant_valid_widget(
            0x2000_2000,
            0x3000_2000,
            0x4000_2000,
            [100.0, 200.0],
            [1.0, 0.0, 0.0, 1.0, 400.0, 500.0],
        );
        mem.plant_valid_widget(
            0x2000_3000,
            0x3000_3000,
            0x4000_3000,
            [100.0, 200.0],
            [1.0, 0.0, 0.0, 1.0, 100.0, 500.0],
        );
        let req = ScreenRequest {
            req_seq: 1,
            layout: ScreenLayout {
                state_seq: 1,
                viewport_w: 1920,
                viewport_h: 1080,
                ..ScreenLayout::default()
            },
            widget_ptrs: WidgetPtrs {
                hand_cards: vec![
                    WidgetCardPtr {
                        slot: 3,
                        skill_id: 30,
                        sealed: false,
                        selected: false,
                        addr: 0x2000_1000,
                    },
                    WidgetCardPtr {
                        slot: 1,
                        skill_id: 10,
                        sealed: true,
                        selected: false,
                        addr: 0x2000_2000,
                    },
                    WidgetCardPtr {
                        slot: 0,
                        skill_id: 5,
                        sealed: false,
                        selected: true,
                        addr: 0x2000_3000,
                    },
                ],
                ..WidgetPtrs::default()
            },
        };
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let (layout, failures) = resolve_screen_request(&req, bounds, &|a, b| mem.read(a, b));
        assert!(failures.is_empty());
        let slots: Vec<usize> = layout.hand_cards.iter().map(|c| c.slot).collect();
        assert_eq!(slots, vec![0, 1, 3]);
        assert_eq!(layout.hand_cards[0].skill_id, 5);
        assert!(layout.hand_cards[0].selected);
        assert_eq!(layout.hand_cards[1].skill_id, 10);
        assert!(layout.hand_cards[1].sealed);
        assert_eq!(layout.hand_cards[2].skill_id, 30);
    }

    #[test]
    fn resolve_uwidget_rect_projects_rotated_transform_corners() {
        let mut mem = FakeMem::new();
        // Size (100, 40) rotated 90 degrees clockwise in screen coords:
        // (lx, ly) -> (-ly + 500, lx + 300), i.e., matrix [0, 1, -1, 0, 500, 300].
        // Corners: (0,0)->(500,300), (100,0)->(500,400), (0,40)->(460,300), (100,40)->(460,400).
        // Bounding rect: x=[460, 500], y=[300, 400].
        mem.plant_valid_widget(
            0x2000_0000,
            0x3000_0000,
            0x4000_0000,
            [100.0, 40.0],
            [0.0, 1.0, -1.0, 0.0, 500.0, 300.0],
        );
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let rect = resolve_uwidget_rect(0x2000_0000, bounds, 1920, 1080, &|a, b| mem.read(a, b))
            .expect("rotated widget must resolve");
        assert_eq!(
            rect,
            ScreenRect {
                x0: 460.0,
                y0: 300.0,
                x1: 500.0,
                y1: 400.0,
            }
        );
    }

    #[test]
    fn publish_resolve_diag_dedups_full_payload_and_commits_cache_after_write() {
        let mut last_diag_json = String::new();
        let mut writes: Vec<String> = Vec::new();

        let diag_ok_1 = ResolveDiag {
            req_seq: 1,
            viewport_w: 1920,
            viewport_h: 1080,
            client_rect: [0, 0, 1920, 1080],
            failures: vec![],
        };
        assert!(publish_resolve_diag_if_changed(
            &diag_ok_1,
            &mut last_diag_json,
            |b| {
                writes.push(String::from_utf8(b.to_vec()).unwrap());
                Ok(())
            }
        ));
        assert_eq!(writes.len(), 1);

        // Identical full payload is skipped without invoking write_fn.
        let mut called_on_dup = false;
        assert!(!publish_resolve_diag_if_changed(
            &diag_ok_1,
            &mut last_diag_json,
            |_| {
                called_on_dup = true;
                Ok(())
            }
        ));
        assert!(!called_on_dup);

        // Consecutive success with updated req_seq/viewport/client_rect rewrites.
        let diag_ok_2 = ResolveDiag {
            req_seq: 2,
            viewport_w: 2560,
            viewport_h: 1440,
            client_rect: [10, 20, 2570, 1460],
            failures: vec![],
        };
        assert!(publish_resolve_diag_if_changed(
            &diag_ok_2,
            &mut last_diag_json,
            |b| {
                writes.push(String::from_utf8(b.to_vec()).unwrap());
                Ok(())
            }
        ));
        assert_eq!(writes.len(), 2);
        assert!(writes[1].contains(r#""req_seq":2"#));
        assert!(writes[1].contains(r#""viewport_w":2560"#));
        assert!(writes[1].contains(r#""client_rect":[10,20,2570,1460]"#));

        // Identical failure with incremented req_seq rewrites.
        let failure = ResolveFailureEntry {
            field: "choice_right".to_string(),
            addr: 0x2000_3000,
            detail: ResolveFailure::guard("size"),
        };
        let diag_fail_3 = ResolveDiag {
            req_seq: 3,
            viewport_w: 2560,
            viewport_h: 1440,
            client_rect: [10, 20, 2570, 1460],
            failures: vec![failure.clone()],
        };
        assert!(publish_resolve_diag_if_changed(
            &diag_fail_3,
            &mut last_diag_json,
            |b| {
                writes.push(String::from_utf8(b.to_vec()).unwrap());
                Ok(())
            }
        ));
        assert_eq!(writes.len(), 3);

        let diag_fail_4 = ResolveDiag {
            req_seq: 4,
            viewport_w: 2560,
            viewport_h: 1440,
            client_rect: [10, 20, 2570, 1460],
            failures: vec![failure],
        };
        assert!(publish_resolve_diag_if_changed(
            &diag_fail_4,
            &mut last_diag_json,
            |b| {
                writes.push(String::from_utf8(b.to_vec()).unwrap());
                Ok(())
            }
        ));
        assert_eq!(writes.len(), 4);
        assert!(writes[3].contains(r#""req_seq":4"#));

        // Failed write_fn returns false and leaves last_diag_json unchanged so retry writes.
        let diag_retry = ResolveDiag {
            req_seq: 5,
            viewport_w: 2560,
            viewport_h: 1440,
            client_rect: [10, 20, 2570, 1460],
            failures: vec![],
        };
        let prev_cached = last_diag_json.clone();
        assert!(!publish_resolve_diag_if_changed(
            &diag_retry,
            &mut last_diag_json,
            |_| Err(std::io::Error::other("disk full"))
        ));
        assert_eq!(last_diag_json, prev_cached);
        assert!(publish_resolve_diag_if_changed(
            &diag_retry,
            &mut last_diag_json,
            |b| {
                writes.push(String::from_utf8(b.to_vec()).unwrap());
                Ok(())
            }
        ));
        assert_eq!(writes.len(), 5);
        assert!(writes[4].contains(r#""req_seq":5"#));
    }

    fn plant_swidget(mem: &mut FakeMem, sw: u64, ref_ctrl: u64, size: [f32; 2], xf: [f32; 6]) {
        mem.write_i32(ref_ctrl + SHARED_CTRL_STRONG_COUNT_OFFSET, 1);
        mem.write_u8(sw + SWIDGET_FLAGS_OFFSET, 0x01);
        mem.write_f32(sw + SWIDGET_OPACITY_OFFSET, 1.0);
        for (i, &v) in size.iter().enumerate() {
            mem.write_f32(sw + SWIDGET_GEOMETRY_OFFSET + (i as u64) * 4, v);
        }
        for (i, &v) in xf.iter().enumerate() {
            mem.write_f32(
                sw + SWIDGET_GEOMETRY_OFFSET + FGEOM_TRANSFORM_OFFSET + (i as u64) * 4,
                v,
            );
        }
    }

    #[test]
    fn resolve_uwidget_rect_resolves_non_user_widget_via_my_widget_offset() {
        let mut mem = FakeMem::new();
        let uw = 0x2000_0000;
        let sw = 0x3000_0000;
        let ref_ctrl = 0x4000_0000;
        mem.write_u64(uw + UWIDGET_CACHED_WIDGET_OFFSET, 0);
        mem.write_u64(uw + UWIDGET_SHARED_CTRL_OFFSET, 0);
        mem.write_u64(uw + UWIDGET_MY_WIDGET_OFFSET, sw);
        mem.write_u64(uw + UWIDGET_MY_SHARED_CTRL_OFFSET, ref_ctrl);
        plant_swidget(
            &mut mem,
            sw,
            ref_ctrl,
            [400.0, 120.0],
            [1.0, 0.0, 0.0, 1.0, 100.0, 800.0],
        );
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 3840,
            bottom: 2160,
        };
        let rect = resolve_uwidget_rect(uw, bounds, 3840, 2160, &|a, b| mem.read(a, b))
            .expect("non-UserWidget UWidget must resolve via MyWidget (+0xF8/+0x100)");
        assert_eq!(
            rect,
            ScreenRect {
                x0: 100.0,
                y0: 800.0,
                x1: 500.0,
                y1: 920.0,
            }
        );
    }

    #[test]
    fn resolve_uwidget_rect_falls_back_from_expired_gc_widget_to_live_my_widget() {
        let mut mem = FakeMem::new();
        let uw = 0x2000_0000;
        let dead_sw = 0x3000_1000;
        let dead_ref = 0x4000_1000;
        let live_sw = 0x3000_2000;
        let live_ref = 0x4000_2000;
        mem.write_u64(uw + UWIDGET_CACHED_WIDGET_OFFSET, dead_sw);
        mem.write_u64(uw + UWIDGET_SHARED_CTRL_OFFSET, dead_ref);
        mem.write_i32(dead_ref + SHARED_CTRL_STRONG_COUNT_OFFSET, 0);
        mem.write_u64(uw + UWIDGET_MY_WIDGET_OFFSET, live_sw);
        mem.write_u64(uw + UWIDGET_MY_SHARED_CTRL_OFFSET, live_ref);
        plant_swidget(
            &mut mem,
            live_sw,
            live_ref,
            [300.0, 90.0],
            [1.0, 0.0, 0.0, 1.0, 200.0, 700.0],
        );
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let rect = resolve_uwidget_rect(uw, bounds, 1920, 1080, &|a, b| mem.read(a, b))
            .expect("expired MyGCWidget must fall back to live MyWidget");
        assert_eq!(
            rect,
            ScreenRect {
                x0: 200.0,
                y0: 700.0,
                x1: 500.0,
                y1: 790.0,
            }
        );
    }

    #[test]
    fn resolve_uwidget_rect_reports_my_widget_ref_zero_when_gc_widget_is_null() {
        let mut mem = FakeMem::new();
        let uw = 0x2000_0000;
        let my_sw = 0x3000_0000;
        let my_ref = 0x4000_0000;
        mem.write_u64(uw + UWIDGET_CACHED_WIDGET_OFFSET, 0);
        mem.write_u64(uw + UWIDGET_SHARED_CTRL_OFFSET, 0);
        mem.write_u64(uw + UWIDGET_MY_WIDGET_OFFSET, my_sw);
        mem.write_u64(uw + UWIDGET_MY_SHARED_CTRL_OFFSET, my_ref);
        mem.write_i32(my_ref + SHARED_CTRL_STRONG_COUNT_OFFSET, 0);
        let bounds = ClientBounds {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        let err = resolve_uwidget_rect(uw, bounds, 1920, 1080, &|a, b| mem.read(a, b)).unwrap_err();
        assert_eq!(err.guard, "ref_zero");
        assert_eq!(err.sw, Some(my_sw));
        assert_eq!(err.strong_count, Some(0));
    }
}
