#![allow(unsafe_code)]

use crate::{
    canvas::{Bounds, Canvas, Color},
    overlay::*,
    screen::{ClientScale, ScreenHandCard, ScreenRect, ScreenRequest},
};
use std::cell::{Cell, RefCell};
use std::ffi::{OsStr, OsString, c_void};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::ptr::{
    null, null_mut, with_exposed_provenance, without_provenance, without_provenance_mut,
};
use std::sync::atomic::AtomicU64;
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
const ULW_ALPHA: u32 = 2;
const AC_SRC_ALPHA: u8 = 1;
const SW_HIDE: i32 = 0;
const SW_SHOWNOACTIVATE: i32 = 4;
const SWP_NOACTIVATE: u32 = 0x0010;
const SWP_NOOWNERZORDER: u32 = 0x0200;
const GW_OWNER: u32 = 4;

const WM_CREATE: u32 = 0x0001;
const WM_DESTROY: u32 = 0x0002;
const WM_TIMER: u32 = 0x0113;
const WM_APP_UPDATE: u32 = 0x8001;

const TRANSPARENT_BK: i32 = 1;
const DT_CALCRECT: u32 = 0x400;
const DT_LEFT_SINGLE_NOPREFIX: u32 = 0x0000_0820;
const FW_NORMAL: i32 = 400;
const FW_BOLD: i32 = 700;
const DEFAULT_CHARSET: u32 = 1;
const ANTIALIASED_QUALITY: u32 = 4;
const FIXED_PITCH_MODERN: u32 = 0x31;

const MEM_COMMIT: u32 = 0x1000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOPY: u32 = 0x08;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
const PAGE_GUARD: u32 = 0x100;

// Offsets verified against Shipping.exe UWidget/SWidget/FGeometry disassembly.
const MIN_USER_ADDR: usize = 0x1_0000;
const UWIDGET_CACHED_WIDGET_OFFSET: usize = 0x118;
const UWIDGET_SHARED_CTRL_OFFSET: usize = 0x120;
const SHARED_CTRL_STRONG_COUNT_OFFSET: usize = 0x08;
const SWIDGET_FLAGS_OFFSET: usize = 0x31;
const SWIDGET_RENDERED_MASK: u8 = 0x19;
const SWIDGET_OPACITY_OFFSET: usize = 0x1a4;
const SWIDGET_GEOMETRY_OFFSET: usize = 0xC8;
const FGEOM_TRANSFORM_OFFSET: usize = 0x1c;

#[repr(C)]
struct MemoryBasicInformation {
    base_address: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    partition_id: u16,
    _pad0: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    mem_type: u32,
    _pad1: u32,
}

const _: () = assert!(size_of::<MemoryBasicInformation>() == 48);

impl Default for MemoryBasicInformation {
    fn default() -> Self {
        Self {
            base_address: null_mut(),
            allocation_base: null_mut(),
            allocation_protect: 0,
            partition_id: 0,
            _pad0: 0,
            region_size: 0,
            state: 0,
            protect: 0,
            mem_type: 0,
            _pad1: 0,
        }
    }
}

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
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    image_size: u32,
    xppm: i32,
    yppm: i32,
    used: u32,
    important: u32,
}
#[repr(C)]
struct BlendFunction {
    op: u8,
    flags: u8,
    alpha: u8,
    format: u8,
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
    fn VirtualQuery(
        address: *const c_void,
        buffer: *mut MemoryBasicInformation,
        length: usize,
    ) -> usize;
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
    fn UpdateLayeredWindow(
        hwnd: Hwnd,
        dest: Hdc,
        pos: *const Point,
        size: *const Point,
        src: Hdc,
        origin: *const Point,
        key: u32,
        blend: *const BlendFunction,
        flags: u32,
    ) -> i32;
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
    fn CreateDIBSection(
        dc: Hdc,
        info: *const BitmapInfoHeader,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> Hbitmap;
    fn GdiFlush() -> i32;
    fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
    fn SelectObject(hdc: Hdc, obj: *mut c_void) -> *mut c_void;
    fn DeleteObject(obj: *mut c_void) -> i32;
    fn DeleteDC(hdc: Hdc) -> i32;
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
static OVERLAY_REV: AtomicU64 = AtomicU64::new(0);
static MOD_ROOT: OnceLock<PathBuf> = OnceLock::new();
static RESOLVER_STATE: Mutex<WidgetResolveCache> = Mutex::new(WidgetResolveCache::new());

#[derive(Default)]
struct WidgetResolveCache {
    last_req_seq: u64,
    last_req_bytes: Vec<u8>,
    req: Option<ScreenRequest>,
    last_out_json: String,
}

impl WidgetResolveCache {
    const fn new() -> Self {
        Self {
            last_req_seq: 0,
            last_req_bytes: Vec::new(),
            req: None,
            last_out_json: String::new(),
        }
    }
}
thread_local! {
static LAST_RENDERED_REV:Cell<u64>=const{Cell::new(0)};
static LAST_POS:Cell<Option<Rect>>=const{Cell::new(None)};
static TIMER_TICKS:Cell<u64>=const{Cell::new(0)};
static SURFACE:RefCell<Option<MainSurface>>=const{RefCell::new(None)};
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
        if guard.as_ref() == Some(model) {
            return;
        }
        *guard = Some(model.clone());
        OVERLAY_REV.fetch_add(1, Ordering::Release);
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

fn resolved_mod_root() -> Option<PathBuf> {
    if let Some(root) = MOD_ROOT.get() {
        return Some(root.clone());
    }
    let root = current_mod_root()?;
    let _ = MOD_ROOT.set(root.clone());
    Some(root)
}

fn is_readable_range(addr: usize, len: usize) -> bool {
    if len == 0 || addr < MIN_USER_ADDR {
        return false;
    }
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let readable_mask = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;
    let mut cur = addr;
    while cur < end {
        let mut mbi = MemoryBasicInformation::default();
        let queried = unsafe {
            VirtualQuery(
                without_provenance::<c_void>(cur),
                &mut mbi,
                size_of::<MemoryBasicInformation>(),
            )
        };
        if queried < size_of::<MemoryBasicInformation>()
            || mbi.state != MEM_COMMIT
            || (mbi.protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
            || (mbi.protect & readable_mask) == 0
        {
            return false;
        }
        let base = mbi.base_address as usize;
        let Some(region_end) = base.checked_add(mbi.region_size) else {
            return false;
        };
        if cur < base || region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

fn read_checked_u8(addr: usize) -> Option<u8> {
    is_readable_range(addr, size_of::<u8>())
        .then(|| unsafe { with_exposed_provenance::<u8>(addr).read_volatile() })
}

fn read_checked_i32(addr: usize) -> Option<i32> {
    (addr.is_multiple_of(4) && is_readable_range(addr, size_of::<i32>()))
        .then(|| unsafe { with_exposed_provenance::<i32>(addr).read_volatile() })
}

fn read_checked_f32(addr: usize) -> Option<f32> {
    (addr.is_multiple_of(4) && is_readable_range(addr, size_of::<f32>()))
        .then(|| unsafe { with_exposed_provenance::<f32>(addr).read_volatile() })
}

fn read_checked_usize(addr: usize) -> Option<usize> {
    (addr.is_multiple_of(size_of::<usize>()) && is_readable_range(addr, size_of::<usize>()))
        .then(|| unsafe { with_exposed_provenance::<usize>(addr).read_volatile() })
}

fn read_checked_f32_array<const N: usize>(addr: usize) -> Option<[f32; N]> {
    (addr.is_multiple_of(4) && is_readable_range(addr, size_of::<[f32; N]>()))
        .then(|| unsafe { with_exposed_provenance::<[f32; N]>(addr).read_volatile() })
}

fn resolve_uwidget_rect(
    uwidget_addr: u64,
    client_rc: Rect,
    vp_w: i32,
    vp_h: i32,
) -> Option<ScreenRect> {
    let uw = usize::try_from(uwidget_addr).ok()?;
    if uw < MIN_USER_ADDR || !uw.is_multiple_of(size_of::<usize>()) {
        return None;
    }
    let sw = read_checked_usize(uw.checked_add(UWIDGET_CACHED_WIDGET_OFFSET)?)?;
    let ref_ctrl = read_checked_usize(uw.checked_add(UWIDGET_SHARED_CTRL_OFFSET)?)?;
    if sw < MIN_USER_ADDR
        || !sw.is_multiple_of(size_of::<usize>())
        || ref_ctrl < MIN_USER_ADDR
        || !ref_ctrl.is_multiple_of(size_of::<usize>())
    {
        return None;
    }
    if read_checked_i32(ref_ctrl.checked_add(SHARED_CTRL_STRONG_COUNT_OFFSET)?)? <= 0 {
        return None;
    }
    if (read_checked_u8(sw.checked_add(SWIDGET_FLAGS_OFFSET)?)? & SWIDGET_RENDERED_MASK) == 0 {
        return None;
    }
    let render_alpha = read_checked_f32(sw.checked_add(SWIDGET_OPACITY_OFFSET)?)?;
    if !render_alpha.is_finite() || render_alpha <= 0.0 {
        return None;
    }
    let geom = sw.checked_add(SWIDGET_GEOMETRY_OFFSET)?;
    let size = read_checked_f32_array::<2>(geom)?;
    let (sx, sy) = (size[0], size[1]);
    if !sx.is_finite() || !sy.is_finite() || sx <= 1.0 || sy <= 1.0 {
        return None;
    }
    let xf = read_checked_f32_array::<6>(geom.checked_add(FGEOM_TRANSFORM_OFFSET)?)?;
    if !xf.iter().all(|v| v.is_finite()) {
        return None;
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
        return None;
    }
    let bound_w = if vp_w > 0 { vp_w as f32 } else { client_w };
    let bound_h = if vp_h > 0 { vp_h as f32 } else { client_h };
    if bound_w > 0.0 && (rect.x1 <= 0.0 || rect.x0 >= bound_w) {
        return None;
    }
    if bound_h > 0.0 && (rect.y1 <= 0.0 || rect.y0 >= bound_h) {
        return None;
    }
    Some(rect)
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

unsafe extern "system" fn wnd_proc(hwnd: Hwnd, msg: u32, wparam: usize, lparam: isize) -> isize {
    let res = std::panic::catch_unwind(|| unsafe {
        match msg {
            WM_CREATE => {
                let _ = SetTimer(hwnd, 1, 50, null());
                0
            }
            WM_APP_UPDATE => {
                sync_overlay_window(hwnd, true);
                0
            }
            WM_TIMER => {
                sync_overlay_window(hwnd, false);
                0
            }
            WM_DESTROY => {
                let _ = KillTimer(hwnd, 1);
                SURFACE.with_borrow_mut(|s| *s = None);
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

    let hwnd = unsafe {
        CreateWindowExW(
            ex_style,
            class_name.as_ptr(),
            title.as_ptr(),
            WS_POPUP,
            0,
            0,
            1,
            1,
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
        {
            let mut cache = RESOLVER_STATE.lock().unwrap_or_else(|e| e.into_inner());
            *cache = WidgetResolveCache::new();
            if let Some(mod_root) = resolved_mod_root() {
                crate::worker::reset_worker_session(&mod_root.join("runtime"));
            }
        }
        STARTED.get_or_init(|| {
            let Some(mod_root) = resolved_mod_root() else {
                return;
            };
            let runtime_dir = mod_root.join("runtime");
            let _ = fs::create_dir_all(&runtime_dir);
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

/// GameThread-synchronous helper resolving `UWidget*` pointers from `runtime/screen_req.json`
/// into client-space coordinates and atomically publishing `runtime/screen.json`.
///
/// Safety contract: Lua gathers and validates live `UWidget*` handles and invokes this function
/// synchronously on the UE GameThread within the same tick before GC or Slate teardown can run.
/// Stale, regressed (`req_seq < last_req_seq`), or unreadable request snapshots clear the cache.
#[unsafe(no_mangle)]
pub extern "C" fn pukey_resolve_widgets(_lua_state: *mut c_void) -> i32 {
    let _ = std::panic::catch_unwind(|| {
        let Some(mod_root) = resolved_mod_root() else {
            return;
        };
        let runtime_dir = mod_root.join("runtime");
        let req_path = runtime_dir.join("screen_req.json");
        let Ok(mut cache) = RESOLVER_STATE.lock() else {
            return;
        };
        let Ok(raw) = fs::read(&req_path) else {
            cache.req = None;
            cache.last_req_bytes.clear();
            return;
        };
        if raw != cache.last_req_bytes {
            let Ok(parsed) = serde_json::from_slice::<ScreenRequest>(&raw) else {
                cache.req = None;
                cache.last_req_bytes.clear();
                return;
            };
            if parsed.req_seq < cache.last_req_seq {
                cache.req = None;
                cache.last_req_bytes.clear();
                return;
            }
            cache.last_req_seq = parsed.req_seq;
            cache.req = Some(parsed);
            cache.last_req_bytes = raw;
        }
        let Some(req) = cache.req.as_ref() else {
            return;
        };
        let ptrs = &req.widget_ptrs;
        let has_ptrs = ptrs.choice_left.is_some()
            || ptrs.choice_right.is_some()
            || ptrs.right_button.is_some()
            || ptrs.shop_confirm_yes.is_some()
            || ptrs.shop_confirm_no.is_some()
            || !ptrs.hand_cards.is_empty();
        let mut layout = req.layout.clone();
        layout.hand_cards.clear();
        if has_ptrs {
            let overlay_hwnd =
                without_provenance_mut::<c_void>(OVERLAY_HWND.load(Ordering::Acquire));
            let client_rc = find_game_window_rect(overlay_hwnd)
                .map(|(rc, _)| rc)
                .unwrap_or(Rect {
                    left: 0,
                    top: 0,
                    right: layout.viewport_w,
                    bottom: layout.viewport_h,
                });
            let (vp_w, vp_h) = (layout.viewport_w, layout.viewport_h);
            if let Some(addr) = ptrs.choice_left {
                layout.choice_left = resolve_uwidget_rect(addr, client_rc, vp_w, vp_h);
            }
            if let Some(addr) = ptrs.choice_right {
                layout.choice_right = resolve_uwidget_rect(addr, client_rc, vp_w, vp_h);
            }
            if let Some(addr) = ptrs.right_button {
                layout.right_button = resolve_uwidget_rect(addr, client_rc, vp_w, vp_h);
            }
            if let Some(addr) = ptrs.shop_confirm_yes {
                layout.shop_confirm_yes = resolve_uwidget_rect(addr, client_rc, vp_w, vp_h);
            }
            if let Some(addr) = ptrs.shop_confirm_no {
                layout.shop_confirm_no = resolve_uwidget_rect(addr, client_rc, vp_w, vp_h);
            }
            for card in &ptrs.hand_cards {
                if let Some(rect) = resolve_uwidget_rect(card.addr, client_rc, vp_w, vp_h) {
                    layout.hand_cards.push(ScreenHandCard {
                        slot: card.slot,
                        skill_id: card.skill_id,
                        sealed: card.sealed,
                        selected: card.selected,
                        rect,
                    });
                }
            }
            layout.hand_cards.sort_by_key(|c| c.slot);
        }
        let Ok(out_json) = serde_json::to_string(&layout) else {
            return;
        };
        if out_json != cache.last_out_json {
            let screen_tmp = runtime_dir.join("screen.tmp");
            let screen_path = runtime_dir.join("screen.json");
            if fs::write(&screen_tmp, out_json.as_bytes()).is_ok()
                && replace_file_atomic(&screen_tmp, &screen_path).is_ok()
            {
                cache.last_out_json = out_json;
                crate::worker::wake_worker();
            }
        }
    });
    0
}

struct Dib {
    dc: Hdc,
    bmp: Hbitmap,
    old: Hbitmap,
    bits: *mut u32,
    w: i32,
    h: i32,
}

impl Dib {
    fn new(w: i32, h: i32) -> Option<Self> {
        let bytes = usize::try_from(w)
            .ok()?
            .checked_mul(usize::try_from(h).ok()?)?
            .checked_mul(4)?;
        if bytes == 0 || bytes > isize::MAX as usize || bytes > u32::MAX as usize {
            return None;
        }
        let info = BitmapInfoHeader {
            size: size_of::<BitmapInfoHeader>() as u32,
            width: w,
            height: -h,
            planes: 1,
            bit_count: 32,
            compression: 0,
            image_size: bytes as u32,
            xppm: 0,
            yppm: 0,
            used: 0,
            important: 0,
        };
        unsafe {
            let dc = CreateCompatibleDC(null_mut());
            if dc.is_null() {
                return None;
            }
            let mut bits = null_mut();
            let bmp = CreateDIBSection(dc, &info, 0, &mut bits, null_mut(), 0);
            if bmp.is_null() {
                DeleteDC(dc);
                return None;
            }
            let old = SelectObject(dc, bmp);
            if old.is_null() {
                DeleteObject(bmp);
                DeleteDC(dc);
                return None;
            }
            // Initialize every pixel before exposing the DIB as a Rust slice.
            bits.cast::<u8>().write_bytes(0, bytes);
            Some(Self {
                dc,
                bmp,
                old,
                bits: bits.cast(),
                w,
                h,
            })
        }
    }

    fn pixels(&mut self) -> &mut [u32] {
        // The selected top-down DIB has a DWORD-aligned stride of exactly w pixels.
        // Its DC is thread-local. GDI writes are flushed before accessing the bits.
        unsafe { std::slice::from_raw_parts_mut(self.bits, self.w as usize * self.h as usize) }
    }
}

impl Drop for Dib {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            DeleteObject(self.bmp);
            DeleteDC(self.dc);
        }
    }
}

#[derive(Default)]
struct FontCache(Vec<(i32, bool, bool, Hfont)>);
impl FontCache {
    fn get(&mut self, px: i32, bold: bool, unicode: bool) -> Hfont {
        if let Some(entry) = self
            .0
            .iter()
            .find(|e| (e.0, e.1, e.2) == (px, bold, unicode))
        {
            return entry.3;
        }
        let face = str_to_wide_null(if unicode { "Malgun Gothic" } else { "Consolas" });
        let font = unsafe {
            CreateFontW(
                -px,
                0,
                0,
                0,
                if bold || unicode { FW_BOLD } else { FW_NORMAL },
                0,
                0,
                0,
                DEFAULT_CHARSET,
                0,
                0,
                ANTIALIASED_QUALITY,
                if unicode { 0 } else { FIXED_PITCH_MODERN },
                face.as_ptr(),
            )
        };
        if !font.is_null() {
            self.0.push((px, bold, unicode, font))
        }
        font
    }
}

impl Drop for FontCache {
    fn drop(&mut self) {
        for &(_, _, _, font) in &self.0 {
            unsafe {
                DeleteObject(font);
            }
        }
    }
}

struct TextScratch {
    mask: Dib,
    fonts: FontCache,
}

struct MainSurface {
    frame: Dib,
    text: TextScratch,
}

struct Painter<'a> {
    canvas: Canvas<'a>,
    text: &'a mut TextScratch,
    w: i32,
    h: i32,
    px: i32,
}

fn color(c: u32, a: u8) -> Color {
    Color::from_colorref(c, a)
}

struct MeasuredText {
    font: Hfont,
    wide: Vec<u16>,
    bounds: Rect,
}

impl Painter<'_> {
    fn measure(&mut self, text: &str, bold: bool, px: i32) -> Option<MeasuredText> {
        let font = self.text.fonts.get(px, bold, !text.is_ascii());
        if font.is_null() {
            return None;
        }
        let wide: Vec<_> = text.encode_utf16().collect();
        let mut rc = Rect::default();
        let mask = &mut self.text.mask;
        unsafe {
            let old = SelectObject(mask.dc, font);
            if old.is_null() {
                return None;
            }
            DrawTextW(
                mask.dc,
                wide.as_ptr(),
                wide.len() as i32,
                &mut rc,
                DT_LEFT_SINGLE_NOPREFIX | DT_CALCRECT,
            );
            SelectObject(mask.dc, old);
        }
        Some(MeasuredText {
            font,
            wide,
            bounds: rc,
        })
    }

    fn label(&mut self, text: &str, area: Bounds, ink: u32, bold: bool, center: bool, px: i32) {
        if let Some(run) = self.measure(text, bold, px) {
            self.draw_text(run, area, ink, center)
        }
    }

    fn draw_text(&mut self, run: MeasuredText, area: Bounds, ink: u32, center: bool) {
        let [l, t, r, b] = area;
        let MeasuredText {
            font,
            wide,
            bounds: mut rc,
        } = run;
        let mask = &mut self.text.mask;
        let w = (rc.right - rc.left).min(r - l);
        let h = (rc.bottom - rc.top).min(b - t);
        if w <= 0 || h <= 0 {
            return;
        }
        if w > mask.w || h > mask.h {
            let Some(new) = Dib::new(w.max(mask.w), h.max(mask.h)) else {
                return;
            };
            *mask = new
        }
        let stride = mask.w;
        mask.pixels()[..stride as usize * h as usize].fill(0);
        rc = Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        unsafe {
            let old = SelectObject(mask.dc, font);
            if old.is_null() {
                return;
            }
            SetBkMode(mask.dc, TRANSPARENT_BK);
            SetTextColor(mask.dc, 0xffffff);
            DrawTextW(
                mask.dc,
                wide.as_ptr(),
                wide.len() as i32,
                &mut rc,
                DT_LEFT_SINGLE_NOPREFIX,
            );
            SelectObject(mask.dc, old);
            GdiFlush();
        }
        let x = if center { l + (r - l - w) / 2 } else { l };
        self.canvas.composite_alpha_mask(
            x,
            t + (b - t - h) / 2,
            mask.pixels(),
            stride,
            w,
            h,
            color(ink, 255),
        )
    }

    fn draw_tag_box(
        &mut self,
        area: [i32; 4],
        run: MeasuredText,
        ink: u32,
        border: u32,
        strong: bool,
    ) {
        let radius = (area[3] - area[1]) / 2;
        self.canvas
            .fill_rounded_rect(area, radius, color(CLR_BG, 235));
        self.canvas.stroke_rounded_rect(
            area,
            radius,
            if strong { 3 } else { 1 },
            color(border, 255),
        );
        self.draw_text(run, area, ink, true);
    }

    fn tag(
        &mut self,
        x: i32,
        y: i32,
        text: &str,
        ink: u32,
        border: u32,
        strong: bool,
    ) -> Option<[i32; 4]> {
        let px = self.px;
        let run = self.measure(text, true, px)?;
        let w = ((run.bounds.right - run.bounds.left).max(0) + px).min(self.w);
        let h = ((run.bounds.bottom - run.bounds.top).max(0) + px / 2).max(px * 2);
        let l = x.saturating_sub(w / 2).clamp(0, (self.w - w).max(0));
        let t = y.saturating_sub(h / 2).clamp(0, (self.h - h).max(0));
        let area = [l, t, l + w, t + h];
        self.draw_tag_box(area, run, ink, border, strong);
        Some(area)
    }

    fn pill_tag(&mut self, x: i32, y: i32, text: &str, ink: u32, border: u32, avoid: &[[i32; 4]]) {
        let px = self.px;
        let Some(run) = self.measure(text, true, px) else {
            return;
        };
        let w = ((run.bounds.right - run.bounds.left).max(0) + px).min(self.w);
        let h = ((run.bounds.bottom - run.bounds.top).max(0) + px / 2).max(px * 2);
        let l = x.saturating_sub(w / 2).clamp(0, (self.w - w).max(0));
        let max_t = (self.h - h).max(0);
        let mut t = y.saturating_sub(h / 2).clamp(0, max_t);
        for &[bl, bt, br, bb] in avoid {
            if l < br && l + w > bl && t < bb && t + h > bt {
                t = if bt >= h + 4 {
                    bt - h - 4
                } else {
                    (bb + 4).clamp(0, max_t)
                };
            }
        }
        self.draw_tag_box([l, t, l + w, t + h], run, ink, border, false);
    }

    fn paint(&mut self, m: &OverlayModel) {
        self.canvas.clear();
        let (w, h) = (self.w, self.h);
        let scale = ClientScale::new((m.viewport_w, m.viewport_h), (w, h));
        let metrics = OverlayMetrics::for_client_height(h);
        let px = self.px;
        let mut badge_rects = Vec::with_capacity(m.boxes.len());
        for highlight in m
            .boxes
            .iter()
            .filter(|b| !b.emphasized)
            .chain(m.boxes.iter().filter(|b| b.emphasized))
        {
            let Some(r) = scale.rect(highlight.rect) else {
                continue;
            };
            let [l, t, right, bottom] = [r.x0, r.y0, r.x1, r.y1].map(|v| v.round() as i32);
            if right <= 0 || bottom <= 0 || l >= w || t >= h {
                continue;
            }
            let area = [l, t, right, bottom];
            self.canvas
                .fill_rounded_rect(area, 8, color(highlight.color, highlight.fill_alpha));
            self.canvas.stroke_rounded_rect(
                area,
                8,
                metrics.border + i32::from(highlight.emphasized),
                color(highlight.color, 255),
            );
            if let Some(badge) = &highlight.badge
                && let Some(rect) = self.tag(
                    l.midpoint(right),
                    t,
                    badge,
                    highlight.badge_color,
                    highlight.color,
                    highlight.emphasized,
                )
            {
                badge_rects.push(rect);
            }
        }
        for pill in &m.pills {
            if let Some((px_x, px_y)) = scale.point(pill.anchor_x, pill.anchor_y) {
                self.pill_tag(
                    px_x.round() as i32,
                    px_y.round() as i32,
                    &pill.text,
                    pill.text_color,
                    pill.border_color,
                    &badge_rects,
                );
            }
        }
        let hud = &m.hud;
        let (_, y, mut pw, ph) = hud.hud_rect(w, h);
        let max_text_w = std::iter::once((hud.title.as_str(), true))
            .chain(hud.lines.iter().map(|l| (l.text.as_str(), l.bold)))
            .chain(std::iter::once((hud.footer.as_str(), false)))
            .filter_map(|(s, bold)| self.measure(s, bold, px))
            .map(|run| (run.bounds.right - run.bounds.left).max(0))
            .max()
            .unwrap_or(0);
        let gap = metrics.margin_x.min(w.min(h).max(0) / 3);
        let needed_pw = max_text_w + 2 * (metrics.pad_x + metrics.border);
        pw = pw.max(needed_pw).min((w - 2 * gap).max(1));
        let x = (w - gap - pw).max(gap);
        let right = x + pw;
        let bottom = y + ph;
        let header_top = y + metrics.border;
        let header_bottom = (header_top + metrics.header_h).min(bottom - metrics.border);
        self.canvas
            .fill_rounded_rect([x, y, right, bottom], 8, color(CLR_BG, 221));
        self.canvas
            .fill_rounded_rect([x, y, right, header_bottom], 8, color(CLR_HEADER_BG, 240));
        self.canvas.stroke_rounded_rect(
            [x, y, right, bottom],
            8,
            metrics.border,
            color(CLR_CYAN, 200),
        );
        let l = x + metrics.border + metrics.pad_x;
        let r = right - metrics.border - metrics.pad_x;
        self.label(
            &hud.title,
            [l, header_top, r, header_bottom],
            CLR_CYAN,
            true,
            false,
            px,
        );
        let mut row = header_bottom + metrics.pad_y;
        if let Some(bar) = hud.bar {
            self.canvas
                .fill_rect([l, row, r, row + metrics.bar_h], color(CLR_BAR_BG, 255));
            self.canvas.fill_rect(
                [
                    l,
                    row,
                    l + ((r - l) as f32 * bar.fill) as i32,
                    row + metrics.bar_h,
                ],
                color(bar.color, 255),
            );
            row += metrics.bar_advance;
        }
        let footer_bottom = (bottom - metrics.border - metrics.pad_y).max(header_bottom);
        let footer_top = (footer_bottom - metrics.footer_h).max(header_bottom);
        for line in &hud.lines {
            if row + metrics.line_h > footer_top - metrics.pad_y {
                break;
            }
            self.label(
                &line.text,
                [l, row, r, row + metrics.line_h],
                line.color,
                line.bold,
                false,
                px,
            );
            row += metrics.line_h;
        }
        self.label(
            &hud.footer,
            [l, footer_top, r, footer_bottom],
            CLR_MUTED,
            false,
            false,
            px,
        );
        if let Some(banner) = &m.banner {
            let size = if banner.prominent { px * 4 / 3 } else { px };
            let head_w = self
                .measure(&banner.headline, true, size)
                .map_or(0, |run| (run.bounds.right - run.bounds.left).max(0));
            let sub_w = banner
                .subline
                .as_deref()
                .and_then(|sub| self.measure(sub, true, px))
                .map_or(0, |run| (run.bounds.right - run.bounds.left).max(0));
            let bw = (size * 30)
                .max(head_w.max(sub_w) + 2 * (metrics.pad_x + metrics.border))
                .min((w - 2 * y).max(1));
            let (bx, by) = if x >= bw + 2 * y {
                (((w - bw) / 2).min(x - bw - y), y)
            } else {
                ((w - bw) / 2, bottom + y)
            };
            let bh = 2 * size + if banner.subline.is_some() { 2 * px } else { 0 };
            let bounds = [bx, by, bx + bw, by + bh];
            self.canvas
                .fill_rounded_rect(bounds, 10, color(CLR_BG, 242));
            self.canvas.stroke_rounded_rect(
                bounds,
                10,
                metrics.border,
                color(banner.accent_color, 255),
            );
            self.label(
                &banner.headline,
                [bx, by, bx + bw, by + size * 2],
                banner.accent_color,
                true,
                true,
                size,
            );
            if let Some(sub) = &banner.subline {
                self.label(
                    sub,
                    [bx, by + size * 2, bx + bw, by + bh],
                    CLR_WHITE,
                    true,
                    true,
                    px,
                )
            }
        }
    }
}

fn sync_overlay_window(hwnd: Hwnd, update: bool) {
    let periodic = !update
        && TIMER_TICKS.with(|t| {
            let n = t.get().wrapping_add(1);
            t.set(n);
            n.is_multiple_of(20)
        });
    let old = LAST_POS.with(Cell::get);
    let rev = OVERLAY_REV.load(Ordering::Acquire);
    let changed = LAST_RENDERED_REV.with(Cell::get) != rev;
    let visible = OVERLAY_MODEL
        .lock()
        .is_ok_and(|g| g.as_ref().is_some_and(|m| m.visible));
    let Some((rc, true)) = visible.then(|| find_game_window_rect(hwnd)).flatten() else {
        if old.is_some() {
            unsafe {
                ShowWindow(hwnd, SW_HIDE);
            }
            LAST_POS.with(|p| p.set(None))
        }
        return;
    };
    let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
    let pos = Point {
        x: rc.left,
        y: rc.top,
    };
    if changed || old.is_none_or(|r| r.right - r.left != w || r.bottom - r.top != h) {
        let Some(model) = OVERLAY_MODEL.lock().ok().and_then(|g| g.clone()) else {
            return;
        };
        let committed = SURFACE.with_borrow_mut(|surface| {
            if surface.is_none() {
                *surface = Some(MainSurface {
                    frame: Dib::new(w, h)?,
                    text: TextScratch {
                        mask: Dib::new(1, 1)?,
                        fonts: FontCache::default(),
                    },
                })
            }
            let MainSurface { frame, text } = surface.as_mut()?;
            if (frame.w, frame.h) != (w, h) {
                *frame = Dib::new(w, h)?
            }
            let canvas = Canvas::new(frame.pixels(), w, h);
            Painter {
                canvas,
                text,
                w,
                h,
                px: OverlayMetrics::for_client_height(h).font_px,
            }
            .paint(&model);
            let blend = BlendFunction {
                op: 0,
                flags: 0,
                alpha: 255,
                format: AC_SRC_ALPHA,
            };
            let result = unsafe {
                UpdateLayeredWindow(
                    hwnd,
                    null_mut(),
                    &pos,
                    &Point { x: w, y: h },
                    frame.dc,
                    &Point::default(),
                    0,
                    &blend,
                    ULW_ALPHA,
                )
            };
            (result != 0).then_some(())
        });
        if committed.is_none() {
            return;
        }
        LAST_RENDERED_REV.with(|r| r.set(rev));
    }
    if old != Some(rc) || periodic {
        unsafe {
            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                pos.x,
                pos.y,
                w,
                h,
                SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            );
            if old.is_none() {
                ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            }
        }
        LAST_POS.with(|p| p.set(Some(rc)))
    }
}
