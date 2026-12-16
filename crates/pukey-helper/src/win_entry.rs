#![allow(unsafe_code)]

use crate::overlay::{
    CLR_BAR_BG, CLR_BG, CLR_CYAN, CLR_HEADER_BG, CLR_MUTED, OverlayMetrics, OverlayModel,
};
use std::cell::{Cell, RefCell};
use std::ffi::{OsStr, OsString, c_void};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut, without_provenance_mut};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x0000_0001;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_SHARING_VIOLATION: u32 = 32;

const WS_POPUP: u32 = 0x8000_0000;
const WS_EX_TOPMOST: u32 = 0x0000_0008;
const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
const WS_EX_LAYERED: u32 = 0x0008_0000;
const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
const LWA_ALPHA: u32 = 0x0000_0002;
const SW_HIDE: i32 = 0;
const SW_SHOWNOACTIVATE: i32 = 4;
const SWP_NOACTIVATE: u32 = 0x0010;
const SWP_NOOWNERZORDER: u32 = 0x0200;
const GW_OWNER: u32 = 4;

const WM_CREATE: u32 = 0x0001;
const WM_DESTROY: u32 = 0x0002;
const WM_PAINT: u32 = 0x000F;
const WM_ERASEBKGND: u32 = 0x0014;
const WM_TIMER: u32 = 0x0113;
const WM_APP_UPDATE: u32 = 0x8001;

const TRANSPARENT_BK: i32 = 1;
const SRCCOPY: u32 = 0x00CC_0020;
const DT_LEFT_VCENTER_SINGLE_NOPREFIX: u32 = 0x0000_0824;
const FW_NORMAL: i32 = 400;
const FW_BOLD: i32 = 700;
const DEFAULT_CHARSET: u32 = 1;
const CLEARTYPE_QUALITY: u32 = 5;
const FIXED_PITCH_MODERN: u32 = 0x31;

type Hmodule = *mut c_void;
type Hwnd = *mut c_void;
type Hmenu = *mut c_void;
type Hicon = *mut c_void;
type Hcursor = *mut c_void;
type Hbrush = *mut c_void;
type Hdc = *mut c_void;
type Hbitmap = *mut c_void;
type Hfont = *mut c_void;

const HWND_TOPMOST: Hwnd = without_provenance_mut(usize::MAX);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[allow(dead_code)]
#[repr(C)]
struct PaintStruct {
    hdc: Hdc,
    f_erase: i32,
    rc_paint: Rect,
    f_restore: i32,
    f_inc_update: i32,
    rgb_reserved: [u8; 32],
}

#[allow(dead_code)]
#[repr(C)]
struct Msg {
    hwnd: Hwnd,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt: Point,
}

#[allow(dead_code)]
#[repr(C)]
struct WndClassExW {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: Option<unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: Hmodule,
    h_icon: Hicon,
    h_cursor: Hcursor,
    hbr_background: Hbrush,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: Hicon,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExW(flags: u32, module_name: *const u16, ph_module: *mut Hmodule) -> i32;
    fn GetModuleFileNameW(module: Hmodule, filename: *mut u16, size: u32) -> u32;
    fn GetModuleHandleW(module_name: *const u16) -> Hmodule;
    fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    fn GetCurrentProcessId() -> u32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn RegisterClassExW(wc: *const WndClassExW) -> u16;
    fn CreateWindowExW(
        ex_style: u32,
        class_name: *const u16,
        window_name: *const u16,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        parent: Hwnd,
        menu: Hmenu,
        instance: Hmodule,
        param: *mut c_void,
    ) -> Hwnd;
    fn DefWindowProcW(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> isize;
    fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> i32;
    fn GetMessageW(msg: *mut Msg, hwnd: Hwnd, min_f: u32, max_f: u32) -> i32;
    fn TranslateMessage(msg: *const Msg) -> i32;
    fn DispatchMessageW(msg: *const Msg) -> isize;
    fn SetLayeredWindowAttributes(hwnd: Hwnd, cr_key: u32, alpha: u8, flags: u32) -> i32;
    fn SetWindowPos(
        hwnd: Hwnd,
        insert_after: Hwnd,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        flags: u32,
    ) -> i32;
    fn ShowWindow(hwnd: Hwnd, cmd_show: i32) -> i32;
    fn InvalidateRect(hwnd: Hwnd, rect: *const Rect, erase: i32) -> i32;
    fn BeginPaint(hwnd: Hwnd, ps: *mut PaintStruct) -> Hdc;
    fn EndPaint(hwnd: Hwnd, ps: *const PaintStruct) -> i32;
    fn FillRect(hdc: Hdc, rect: *const Rect, hbr: Hbrush) -> i32;
    fn DrawTextW(
        hdc: Hdc,
        lpch_text: *const u16,
        cch_text: i32,
        lprc: *mut Rect,
        format: u32,
    ) -> i32;
    fn SetTimer(hwnd: Hwnd, id_event: usize, elapse: u32, timer_func: *const c_void) -> usize;
    fn KillTimer(hwnd: Hwnd, id_event: usize) -> i32;
    fn PostQuitMessage(exit_code: i32);
    fn EnumWindows(enum_func: unsafe extern "system" fn(Hwnd, isize) -> i32, lparam: isize) -> i32;
    fn GetWindowThreadProcessId(hwnd: Hwnd, process_id: *mut u32) -> u32;
    fn IsWindowVisible(hwnd: Hwnd) -> i32;
    fn IsIconic(hwnd: Hwnd) -> i32;
    fn GetWindow(hwnd: Hwnd, cmd: u32) -> Hwnd;
    fn GetClientRect(hwnd: Hwnd, rect: *mut Rect) -> i32;
    fn ClientToScreen(hwnd: Hwnd, pt: *mut Point) -> i32;
    fn GetForegroundWindow() -> Hwnd;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateSolidBrush(color: u32) -> Hbrush;
    fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
    fn CreateCompatibleBitmap(hdc: Hdc, cx: i32, cy: i32) -> Hbitmap;
    fn SelectObject(hdc: Hdc, obj: *mut c_void) -> *mut c_void;
    fn DeleteObject(obj: *mut c_void) -> i32;
    fn DeleteDC(hdc: Hdc) -> i32;
    fn BitBlt(
        hdc: Hdc,
        x: i32,
        y: i32,
        cx: i32,
        cy: i32,
        hdc_src: Hdc,
        x1: i32,
        y1: i32,
        rop: u32,
    ) -> i32;
    fn SetBkMode(hdc: Hdc, mode: i32) -> i32;
    fn SetTextColor(hdc: Hdc, color: u32) -> u32;
    fn CreateFontW(
        height: i32,
        width: i32,
        esc: i32,
        orient: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strike: u32,
        charset: u32,
        out_prec: u32,
        clip_prec: u32,
        quality: u32,
        pitch_family: u32,
        face_name: *const u16,
    ) -> Hfont;
}

static OVERLAY_MODEL: Mutex<Option<OverlayModel>> = Mutex::new(None);
static OVERLAY_HWND: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
struct OverlayGeom {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    visible: bool,
}

thread_local! {
    static FONT_REG: Cell<Hfont> = const { Cell::new(null_mut()) };
    static FONT_BOLD: Cell<Hfont> = const { Cell::new(null_mut()) };
    static FONT_PX: Cell<i32> = const { Cell::new(0) };
    static LAST_CLIENT_H: Cell<i32> = const { Cell::new(1080) };
    static LAST_POS: RefCell<Option<OverlayGeom>> = const { RefCell::new(None) };
}

fn create_consolas_font(font_px: i32, weight: i32, face: &[u16]) -> Hfont {
    unsafe {
        CreateFontW(
            -font_px,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            0,
            0,
            CLEARTYPE_QUALITY,
            FIXED_PITCH_MODERN,
            face.as_ptr(),
        )
    }
}

fn free_fonts() {
    let old_reg = FONT_REG.with(|c| c.replace(null_mut()));
    if !old_reg.is_null() {
        unsafe {
            let _ = DeleteObject(old_reg);
        }
    }
    let old_bold = FONT_BOLD.with(|c| c.replace(null_mut()));
    if !old_bold.is_null() {
        unsafe {
            let _ = DeleteObject(old_bold);
        }
    }
    FONT_PX.with(|c| c.set(0));
}

fn ensure_fonts(font_px: i32) {
    let cur_px = FONT_PX.with(Cell::get);
    let cur_reg = FONT_REG.with(Cell::get);
    let cur_bold = FONT_BOLD.with(Cell::get);
    if cur_px == font_px && (!cur_reg.is_null() || !cur_bold.is_null()) {
        return;
    }

    free_fonts();

    let face = str_to_wide_null("Consolas");
    let f_reg = create_consolas_font(font_px, FW_NORMAL, &face);
    let f_bold = create_consolas_font(font_px, FW_BOLD, &face);
    FONT_REG.with(|c| c.set(f_reg));
    FONT_BOLD.with(|c| c.set(f_bold));
    FONT_PX.with(|c| {
        c.set(if !f_reg.is_null() || !f_bold.is_null() {
            font_px
        } else {
            0
        });
    });
}

fn to_wide_null(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain(std::iter::once(0)).collect()
}

fn str_to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Atomically replaces `dst` with `tmp`, retrying briefly on transient Win32 sharing violations.
pub fn replace_file_atomic(tmp: &Path, dst: &Path) -> std::io::Result<()> {
    let tmp_w = to_wide_null(tmp.as_os_str());
    let dst_w = to_wide_null(dst.as_os_str());
    for attempt in 0..8 {
        let ok = unsafe {
            MoveFileExW(
                tmp_w.as_ptr(),
                dst_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok != 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        let code = err.raw_os_error().unwrap_or(0) as u32;
        if (code == ERROR_SHARING_VIOLATION || code == ERROR_ACCESS_DENIED) && attempt < 7 {
            std::thread::sleep(std::time::Duration::from_millis(4));
            continue;
        }
        return Err(err);
    }
    Err(std::io::Error::last_os_error())
}

/// Updates the shared overlay model and notifies the Win32 overlay GUI thread.
pub fn update_overlay(model: &OverlayModel) {
    if let Ok(mut guard) = OVERLAY_MODEL.lock() {
        *guard = Some(model.clone());
    }
    let raw = OVERLAY_HWND.load(Ordering::Acquire);
    if raw != 0 {
        let hwnd = raw as Hwnd;
        unsafe {
            let _ = PostMessageW(hwnd, WM_APP_UPDATE, 0, 0);
        }
    }
}

fn current_mod_root() -> Option<PathBuf> {
    let mut hmod: Hmodule = null_mut();
    // Pin DLL in process address space so FreeLibrary on RE-UE4SS reload/exit cannot unmap active threads.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            pukey_start as *const () as *const u16,
            &mut hmod,
        )
    };
    if ok == 0 || hmod.is_null() {
        return None;
    }

    let mut buf = vec![0u16; 32_768];
    let len = unsafe { GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if len == 0 || len >= buf.len() {
        return None;
    }
    let path = PathBuf::from(OsString::from_wide(&buf[..len]));
    // Expected layout: <mod_root>/Scripts/pukey_helper.dll -> mod_root = parent.parent().
    let mod_root = path.parent()?.parent()?.to_path_buf();
    Some(mod_root)
}

struct EnumSearch {
    pid: u32,
    overlay: Hwnd,
    best: Hwnd,
    best_area: i64,
}

unsafe extern "system" fn enum_windows_cb(hwnd: Hwnd, lparam: isize) -> i32 {
    if hwnd.is_null() || lparam == 0 {
        return 1;
    }
    unsafe {
        let search = &mut *(lparam as *mut EnumSearch);
        if hwnd == search.overlay {
            return 1;
        }
        let mut w_pid = 0u32;
        GetWindowThreadProcessId(hwnd, &mut w_pid);
        if w_pid != search.pid
            || IsWindowVisible(hwnd) == 0
            || IsIconic(hwnd) != 0
            || !GetWindow(hwnd, GW_OWNER).is_null()
        {
            return 1;
        }
        let mut rc = Rect::default();
        if GetClientRect(hwnd, &mut rc) == 0 {
            return 1;
        }
        let w = (rc.right - rc.left) as i64;
        let h = (rc.bottom - rc.top) as i64;
        if w >= 320 && h >= 240 {
            let area = w * h;
            if area > search.best_area {
                search.best_area = area;
                search.best = hwnd;
            }
        }
    }
    1
}

fn find_game_window_rect(overlay: Hwnd) -> Option<(Rect, bool)> {
    let pid = unsafe { GetCurrentProcessId() };
    let mut search = EnumSearch {
        pid,
        overlay,
        best: null_mut(),
        best_area: 0,
    };
    unsafe {
        let _ = EnumWindows(enum_windows_cb, &mut search as *mut EnumSearch as isize);
    }
    if search.best.is_null() {
        return None;
    }
    let mut client = Rect::default();
    let mut top_left = Point::default();
    unsafe {
        if GetClientRect(search.best, &mut client) == 0
            || ClientToScreen(search.best, &mut top_left) == 0
        {
            return None;
        }
        let fg = GetForegroundWindow();
        let mut fg_pid = 0u32;
        if !fg.is_null() {
            GetWindowThreadProcessId(fg, &mut fg_pid);
        }
        let is_foreground = fg_pid == pid;
        let screen_rect = Rect {
            left: top_left.x,
            top: top_left.y,
            right: top_left.x + (client.right - client.left),
            bottom: top_left.y + (client.bottom - client.top),
        };
        Some((screen_rect, is_foreground))
    }
}

fn sync_overlay_window(hwnd: Hwnd, force_repaint: bool) {
    let model_opt = OVERLAY_MODEL.lock().ok().and_then(|g| g.clone());
    let Some(model) = model_opt else {
        LAST_POS.with(|p| {
            *p.borrow_mut() = Some(OverlayGeom {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
                visible: false,
            });
        });
        unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
        }
        return;
    };

    let desired = if model.visible {
        match find_game_window_rect(hwnd) {
            Some((rc, true)) => {
                let client_w = (rc.right - rc.left).max(1);
                let client_h = (rc.bottom - rc.top).max(1);
                LAST_CLIENT_H.with(|c| c.set(client_h));
                let metrics = OverlayMetrics::for_client_height(client_h);
                let (x, y, w, h) = metrics.window_rect(
                    rc.left,
                    rc.top,
                    client_w,
                    client_h,
                    model.lines.len(),
                    model.bar.is_some(),
                );
                OverlayGeom {
                    x,
                    y,
                    w,
                    h,
                    visible: true,
                }
            }
            _ => OverlayGeom {
                x: 0,
                y: 0,
                w: 0,
                h: 0,
                visible: false,
            },
        }
    } else {
        OverlayGeom {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
            visible: false,
        }
    };
    let prev = LAST_POS.with(|p| *p.borrow());
    if prev != Some(desired) {
        LAST_POS.with(|p| *p.borrow_mut() = Some(desired));
        unsafe {
            if desired.visible {
                let _ = SetWindowPos(
                    hwnd,
                    HWND_TOPMOST,
                    desired.x,
                    desired.y,
                    desired.w,
                    desired.h,
                    SWP_NOACTIVATE | SWP_NOOWNERZORDER,
                );
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            } else {
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
        }
    }
    if (force_repaint || prev != Some(desired)) && desired.visible {
        unsafe {
            let _ = InvalidateRect(hwnd, null(), 0);
        }
    }
}

fn paint_overlay(hwnd: Hwnd) {
    let model = OVERLAY_MODEL.lock().ok().and_then(|g| g.clone());
    let mut ps = PaintStruct {
        hdc: null_mut(),
        f_erase: 0,
        rc_paint: Rect::default(),
        f_restore: 0,
        f_inc_update: 0,
        rgb_reserved: [0; 32],
    };
    let hdc = unsafe { BeginPaint(hwnd, &mut ps) };
    if hdc.is_null() {
        return;
    }

    let mut rc = Rect::default();
    unsafe {
        let _ = GetClientRect(hwnd, &mut rc);
    }
    let w = (rc.right - rc.left).max(1);
    let h = (rc.bottom - rc.top).max(1);

    let metrics = OverlayMetrics::for_client_height(LAST_CLIENT_H.with(Cell::get));
    ensure_fonts(metrics.font_px);
    let max_b = (w / 4).min(h / 4).max(1);
    let b = metrics.border.clamp(1, max_b);
    let inner_x0 = (b + metrics.pad_x).min((w - b - 1).max(b));
    let inner_x1 = (w - inner_x0).max(inner_x0 + 1);
    let inner_w = (inner_x1 - inner_x0).max(1);

    unsafe {
        let mem_dc = CreateCompatibleDC(hdc);
        if !mem_dc.is_null() {
            let mut dc_deleted = false;
            let bmp = CreateCompatibleBitmap(hdc, w, h);
            if !bmp.is_null() {
                let old_bmp = SelectObject(mem_dc, bmp);
                if !old_bmp.is_null() {
                    let bg_br = CreateSolidBrush(CLR_BG);
                    if !bg_br.is_null() {
                        let _ = FillRect(mem_dc, &rc, bg_br);
                        let _ = DeleteObject(bg_br);
                    }

                    if let Some(ref m) = model {
                        let hdr_hi = (h - b).max(b);
                        let hdr_bottom = (b + metrics.header_h).clamp(b, hdr_hi);
                        let hdr_rc = Rect {
                            left: b,
                            top: b,
                            right: (w - b).max(b),
                            bottom: hdr_bottom,
                        };
                        let hdr_br = CreateSolidBrush(CLR_HEADER_BG);
                        if !hdr_br.is_null() {
                            let _ = FillRect(mem_dc, &hdr_rc, hdr_br);
                            let _ = DeleteObject(hdr_br);
                        }

                        let _ = SetBkMode(mem_dc, TRANSPARENT_BK);
                        let font_reg = FONT_REG.with(Cell::get);
                        let font_bold = FONT_BOLD.with(Cell::get);
                        let old_font = if !font_reg.is_null() {
                            SelectObject(mem_dc, font_reg)
                        } else if !font_bold.is_null() {
                            SelectObject(mem_dc, font_bold)
                        } else {
                            null_mut()
                        };

                        if !font_bold.is_null() && !font_reg.is_null() {
                            let _ = SelectObject(mem_dc, font_bold);
                        }
                        let _ = SetTextColor(mem_dc, CLR_CYAN);
                        let mut title_rc = Rect {
                            left: inner_x0,
                            top: b,
                            right: inner_x1,
                            bottom: hdr_bottom,
                        };
                        let title_w = str_to_wide_null(&m.title);
                        let _ = DrawTextW(
                            mem_dc,
                            title_w.as_ptr(),
                            -1,
                            &mut title_rc,
                            DT_LEFT_VCENTER_SINGLE_NOPREFIX,
                        );

                        let ftr_bottom = (h - b).max(hdr_bottom);
                        let ftr_top = (ftr_bottom - metrics.footer_h).max(hdr_bottom);
                        let body_limit = (ftr_top - metrics.pad_y / 2).max(hdr_bottom);

                        let mut y = b + metrics.header_h + metrics.pad_y;
                        for (idx, line) in m.lines.iter().enumerate() {
                            if idx == 1
                                && let Some(bar) = m.bar
                            {
                                if y + metrics.bar_advance > body_limit {
                                    break;
                                }
                                let bar_rc = Rect {
                                    left: inner_x0,
                                    top: y,
                                    right: inner_x1,
                                    bottom: y + metrics.bar_h,
                                };
                                let bar_bg = CreateSolidBrush(CLR_BAR_BG);
                                if !bar_bg.is_null() {
                                    let _ = FillRect(mem_dc, &bar_rc, bar_bg);
                                    let _ = DeleteObject(bar_bg);
                                }
                                let fill_w = ((inner_w as f32) * bar.fill.clamp(0.0, 1.0)) as i32;
                                if fill_w > 2 {
                                    let fill_rc = Rect {
                                        left: inner_x0,
                                        top: y,
                                        right: inner_x0 + fill_w,
                                        bottom: y + metrics.bar_h,
                                    };
                                    let fill_br = CreateSolidBrush(bar.color);
                                    if !fill_br.is_null() {
                                        let _ = FillRect(mem_dc, &fill_rc, fill_br);
                                        let _ = DeleteObject(fill_br);
                                    }
                                }
                                y += metrics.bar_advance;
                            }

                            if y + metrics.line_h > body_limit {
                                break;
                            }

                            let target_font = if line.bold && !font_bold.is_null() {
                                font_bold
                            } else {
                                font_reg
                            };
                            if !target_font.is_null() {
                                let _ = SelectObject(mem_dc, target_font);
                            }
                            let _ = SetTextColor(mem_dc, line.color);
                            let mut line_rc = Rect {
                                left: inner_x0,
                                top: y,
                                right: inner_x1,
                                bottom: y + metrics.line_h,
                            };
                            let line_w = str_to_wide_null(&line.text);
                            let _ = DrawTextW(
                                mem_dc,
                                line_w.as_ptr(),
                                -1,
                                &mut line_rc,
                                DT_LEFT_VCENTER_SINGLE_NOPREFIX,
                            );
                            y += metrics.line_h;
                        }

                        if ftr_bottom > ftr_top {
                            if !font_reg.is_null() {
                                let _ = SelectObject(mem_dc, font_reg);
                            }
                            let _ = SetTextColor(mem_dc, CLR_MUTED);
                            let mut ftr_rc = Rect {
                                left: inner_x0,
                                top: ftr_top,
                                right: inner_x1,
                                bottom: ftr_bottom,
                            };
                            let ftr_w = str_to_wide_null(&m.footer);
                            let _ = DrawTextW(
                                mem_dc,
                                ftr_w.as_ptr(),
                                -1,
                                &mut ftr_rc,
                                DT_LEFT_VCENTER_SINGLE_NOPREFIX,
                            );
                        }

                        if !old_font.is_null() {
                            let _ = SelectObject(mem_dc, old_font);
                        }
                    }

                    let border_br = CreateSolidBrush(CLR_CYAN);
                    if !border_br.is_null() {
                        let edges = [
                            Rect {
                                left: 0,
                                top: 0,
                                right: w,
                                bottom: b,
                            },
                            Rect {
                                left: 0,
                                top: (h - b).max(0),
                                right: w,
                                bottom: h,
                            },
                            Rect {
                                left: 0,
                                top: 0,
                                right: b,
                                bottom: h,
                            },
                            Rect {
                                left: (w - b).max(0),
                                top: 0,
                                right: w,
                                bottom: h,
                            },
                        ];
                        for edge in &edges {
                            let _ = FillRect(mem_dc, edge, border_br);
                        }
                        let _ = DeleteObject(border_br);
                    }

                    let _ = BitBlt(hdc, 0, 0, w, h, mem_dc, 0, 0, SRCCOPY);
                    if SelectObject(mem_dc, old_bmp).is_null() {
                        let _ = DeleteDC(mem_dc);
                        dc_deleted = true;
                    }
                }
                let _ = DeleteObject(bmp);
            }
            if !dc_deleted {
                let _ = DeleteDC(mem_dc);
            }
        }
        let _ = EndPaint(hwnd, &ps);
    }
}

unsafe extern "system" fn wnd_proc(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> isize {
    let res = std::panic::catch_unwind(|| unsafe {
        match msg {
            WM_CREATE => {
                ensure_fonts(OverlayMetrics::for_client_height(1080).font_px);
                let _ = SetLayeredWindowAttributes(hwnd, 0, 242, LWA_ALPHA);
                let _ = SetTimer(hwnd, 1, 250, null());
                0
            }
            WM_ERASEBKGND => 1,
            WM_APP_UPDATE => {
                sync_overlay_window(hwnd, true);
                0
            }
            WM_TIMER => {
                sync_overlay_window(hwnd, false);
                0
            }
            WM_PAINT => {
                paint_overlay(hwnd);
                0
            }
            WM_DESTROY => {
                let _ = KillTimer(hwnd, 1);
                free_fonts();
                OVERLAY_HWND.store(0, Ordering::Release);
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    });
    res.unwrap_or(0)
}

fn run_overlay_thread(log_path: PathBuf) {
    let class_name = str_to_wide_null("PukeyHelperOverlayWnd");
    let title = str_to_wide_null("PukeyHelper HUD");
    let hinst = unsafe { GetModuleHandleW(null()) };

    let wc = WndClassExW {
        cb_size: std::mem::size_of::<WndClassExW>() as u32,
        style: 0,
        lpfn_wnd_proc: Some(wnd_proc),
        cb_cls_extra: 0,
        cb_wnd_extra: 0,
        h_instance: hinst,
        h_icon: null_mut(),
        h_cursor: null_mut(),
        hbr_background: null_mut(),
        lpsz_menu_name: null(),
        lpsz_class_name: class_name.as_ptr(),
        h_icon_sm: null_mut(),
    };
    let atom = unsafe { RegisterClassExW(&wc) };
    if atom == 0 {
        let err = std::io::Error::last_os_error();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
            let _ = writeln!(f, "RegisterClassExW failed: {err}");
        }
        return;
    }

    let ex_style =
        WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
    let init_w = OverlayMetrics::for_client_height(1080).width;
    let hwnd = unsafe {
        CreateWindowExW(
            ex_style,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_POPUP,
            0,
            0,
            init_w,
            260,
            null_mut(),
            null_mut(),
            hinst,
            null_mut(),
        )
    };
    if hwnd.is_null() {
        let err = std::io::Error::last_os_error();
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path) {
            let _ = writeln!(f, "CreateWindowExW failed: {err}");
        }
        return;
    }

    OVERLAY_HWND.store(hwnd as usize, Ordering::Release);
    unsafe {
        let _ = PostMessageW(hwnd, WM_APP_UPDATE, 0, 0);
    }

    let mut msg = Msg {
        hwnd: null_mut(),
        message: 0,
        wparam: 0,
        lparam: 0,
        time: 0,
        pt: Point::default(),
    };
    loop {
        let r = unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) };
        if r <= 0 {
            break;
        }
        unsafe {
            let _ = TranslateMessage(&msg);
            let _ = DispatchMessageW(&msg);
        }
    }
}

/// RE-UE4SS Lua `package.loadlib` entry point.
/// Deliberately never touches `_lua_state` (avoids Lua C API ABI mismatch / UE4SS #1476).
#[unsafe(no_mangle)]
pub extern "C" fn pukey_start(_lua_state: *mut c_void) -> i32 {
    static STARTED: OnceLock<()> = OnceLock::new();
    let _ = std::panic::catch_unwind(|| {
        STARTED.get_or_init(|| {
            let Some(mod_root) = current_mod_root() else {
                return;
            };
            let runtime_dir = mod_root.join("runtime");
            let _ = fs::create_dir_all(&runtime_dir);
            let _ = fs::remove_file(runtime_dir.join("state.json"));
            let _ = fs::remove_file(runtime_dir.join("state.tmp"));
            let log_path = runtime_dir.join("engine.log");

            let overlay_log = log_path.clone();
            if let Err(err) = std::thread::Builder::new()
                .name("pukey-overlay".to_string())
                .spawn(move || {
                    let _ = std::panic::catch_unwind(|| run_overlay_thread(overlay_log));
                })
                && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path)
            {
                let _ = writeln!(f, "Failed to spawn pukey-overlay thread: {err}");
            }

            if let Err(err) = std::thread::Builder::new()
                .name("pukey-advisor".to_string())
                .spawn(move || {
                    let _ = std::panic::catch_unwind(|| crate::worker::run_worker_loop(mod_root));
                })
                && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&log_path)
            {
                let _ = writeln!(f, "Failed to spawn pukey-advisor thread: {err}");
            }
        });
    });
    0
}
