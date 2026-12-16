#![allow(unsafe_code)]

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::OnceLock;

const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;
const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;

type Hmodule = *mut c_void;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleExW(flags: u32, module_name: *const u16, ph_module: *mut Hmodule) -> i32;
    fn GetModuleFileNameW(module: Hmodule, filename: *mut u16, size: u32) -> u32;
}

fn current_mod_root() -> Option<PathBuf> {
    let mut hmod: Hmodule = std::ptr::null_mut();
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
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
    let path_str = String::from_utf16_lossy(&buf[..len]);
    let dll_path = PathBuf::from(path_str);
    // Expected layout: <mod_root>/Scripts/pukey_helper.dll -> mod_root = parent.parent().
    let mod_root = dll_path.parent()?.parent()?.to_path_buf();
    Some(mod_root)
}

/// RE-UE4SS Lua `package.loadlib` entry point.
/// Deliberately never touches `_lua_state` (avoids Lua C API ABI mismatch / UE4SS #1476).
#[unsafe(no_mangle)]
pub extern "C" fn pukey_start(_lua_state: *mut c_void) -> i32 {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        if let Some(mod_root) = current_mod_root() {
            let _ = std::thread::Builder::new()
                .name("pukey-advisor".to_string())
                .spawn(move || crate::worker::run_worker_loop(mod_root));
        }
    });
    0
}
