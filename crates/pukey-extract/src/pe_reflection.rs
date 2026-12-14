use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const CONSTRUCT_UCLASS_VA: u64 = 0x0001_414e_dca0;
const CONSTRUCT_UENUM_VA: u64 = 0x0001_414e_de60;
const CONSTRUCT_USCRIPT_STRUCT_VA: u64 = 0x0001_414e_e150;
const GET_PRIVATE_STATIC_CLASS_BODY_VA: u64 = 0x0001_413e_c6a0;
const REGISTER_NATIVE_FUNCS_VA: u64 = 0x0001_413e_ff80;

const CPF_EDITOR_ONLY: u64 = 0x0000_0008_0000_0000;
const CPF_TRANSIENT: u64 = 0x0000_0000_0000_2000;

#[derive(Debug, Clone, Serialize)]
pub struct ReflectionSchema {
    pub classes: BTreeMap<String, ClassSchema>,
    pub structs: BTreeMap<String, StructSchema>,
    pub enums: BTreeMap<String, EnumSchema>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassSchema {
    pub name: String,
    pub package: String,
    pub super_class: Option<String>,
    pub properties: Vec<PropSchema>,
    pub native_functions: BTreeMap<String, String>,
    pub construct_va: String,
    pub static_class_va: String,
    pub internal_constructor_va: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StructSchema {
    pub name: String,
    pub package: String,
    pub super_struct: Option<String>,
    pub size: u32,
    pub struct_flags: u32,
    pub properties: Vec<PropSchema>,
    pub construct_va: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnumSchema {
    pub name: String,
    pub package: String,
    pub enumerators: Vec<EnumeratorEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnumeratorEntry {
    pub name: String,
    pub value: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PropSchema {
    pub name: String,
    pub kind: PropKind,
    pub offset: u32,
    pub array_dim: u16,
    pub property_flags: u64,
    pub is_editor_only: bool,
    pub is_transient: bool,
    pub target: Option<String>,
    pub meta_class: Option<String>,
    pub inner: Option<Box<PropSchema>>,
    pub key: Option<Box<PropSchema>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum PropKind {
    Byte,
    Int8,
    Int16,
    Int,
    Int64,
    UInt16,
    UInt32,
    UInt64,
    Float,
    Double,
    Bool,
    SoftClass,
    WeakObject,
    LazyObject,
    SoftObject,
    Class,
    Object,
    Interface,
    Name,
    Str,
    Array,
    Map,
    Set,
    Struct,
    Delegate,
    MulticastInlineDelegate,
    MulticastSparseDelegate,
    Text,
    Enum,
    FieldPath,
    Optional,
    Utf8Str,
    AnsiStr,
    Unknown(u8),
}

#[derive(Debug, Clone, Copy)]
struct PeSection {
    name: [u8; 8],
    vaddr: u64,
    vsize: u64,
    raddr: u64,
    rsize: u64,
}

pub struct PeImage {
    data: Vec<u8>,
    image_base: u64,
    sections: Vec<PeSection>,
}

impl PeImage {
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        if data.len() < 0x100 || &data[0..2] != b"MZ" {
            bail!("invalid DOS header");
        }
        let pe_off = u32::from_le_bytes(data[0x3c..0x40].try_into()?) as usize;
        if &data[pe_off..pe_off + 4] != b"PE\0\0" {
            bail!("invalid PE signature");
        }
        let num_sec = u16::from_le_bytes(data[pe_off + 6..pe_off + 8].try_into()?) as usize;
        let opt_size = u16::from_le_bytes(data[pe_off + 20..pe_off + 22].try_into()?) as usize;
        let image_base = u64::from_le_bytes(data[pe_off + 24 + 24..pe_off + 24 + 32].try_into()?);
        let sec_off = pe_off + 24 + opt_size;
        let mut sections = Vec::with_capacity(num_sec);
        for i in 0..num_sec {
            let s = &data[sec_off + i * 40..sec_off + (i + 1) * 40];
            let mut name = [0u8; 8];
            name.copy_from_slice(&s[0..8]);
            let vsize = u32::from_le_bytes(s[8..12].try_into()?) as u64;
            let vaddr = u32::from_le_bytes(s[12..16].try_into()?) as u64;
            let rsize = u32::from_le_bytes(s[16..20].try_into()?) as u64;
            let raddr = u32::from_le_bytes(s[20..24].try_into()?) as u64;
            sections.push(PeSection {
                name,
                vaddr,
                vsize,
                raddr,
                rsize,
            });
        }
        Ok(Self {
            data,
            image_base,
            sections,
        })
    }

    pub fn va_to_file(&self, va: u64) -> Option<usize> {
        if va < self.image_base {
            return None;
        }
        let rva = va - self.image_base;
        for s in &self.sections {
            let span = s.vsize.max(s.rsize);
            if s.vaddr <= rva && rva < s.vaddr + span {
                let off = rva - s.vaddr;
                if off < s.rsize {
                    return Some((s.raddr + off) as usize);
                }
            }
        }
        None
    }

    fn file_to_va(&self, foff: usize) -> Option<u64> {
        let f = foff as u64;
        for s in &self.sections {
            if s.raddr <= f && f < s.raddr + s.rsize {
                return Some(self.image_base + s.vaddr + (f - s.raddr));
            }
        }
        None
    }

    fn section(&self, name: &str) -> Option<&PeSection> {
        self.sections.iter().find(|s| {
            let end = s.name.iter().position(|&b| b == 0).unwrap_or(8);
            &s.name[..end] == name.as_bytes()
        })
    }

    fn read_u64_va(&self, va: u64) -> Option<u64> {
        let f = self.va_to_file(va)?;
        let bytes = self.data.get(f..f + 8)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    }

    fn read_u32_va(&self, va: u64) -> Option<u32> {
        let f = self.va_to_file(va)?;
        let bytes = self.data.get(f..f + 4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    }

    fn read_u16_va(&self, va: u64) -> Option<u16> {
        let f = self.va_to_file(va)?;
        let bytes = self.data.get(f..f + 2)?;
        Some(u16::from_le_bytes(bytes.try_into().ok()?))
    }

    fn read_i16_va(&self, va: u64) -> Option<i16> {
        let f = self.va_to_file(va)?;
        let bytes = self.data.get(f..f + 2)?;
        Some(i16::from_le_bytes(bytes.try_into().ok()?))
    }

    fn read_cstr_va(&self, va: u64) -> Option<String> {
        let f = self.va_to_file(va)?;
        let slice = self.data.get(f..)?;
        let end = slice.iter().take(512).position(|&b| b == 0)?;
        let raw = &slice[..end];
        if raw.iter().all(|&b| (0x20..0x7f).contains(&b)) {
            Some(String::from_utf8_lossy(raw).into_owned())
        } else {
            None
        }
    }

    fn read_utf16_va(&self, va: u64) -> Option<String> {
        let f = self.va_to_file(va)?;
        let slice = self.data.get(f..)?;
        let mut units = Vec::new();
        for &chunk in slice.as_chunks::<2>().0.iter().take(256) {
            let u = u16::from_le_bytes(chunk);
            if u == 0 {
                return Some(String::from_utf16_lossy(&units));
            }
            if !(0x20..0x7f).contains(&u) {
                return None;
            }
            units.push(u);
        }
        None
    }
}

pub fn extract_schema(exe_path: &Path) -> Result<ReflectionSchema> {
    let pe = PeImage::load(exe_path)?;
    let text = pe.section(".text").context("missing .text section")?;
    let text_start = text.raddr as usize;
    let text_end = (text.raddr + text.rsize) as usize;
    let text_va_start = pe.image_base + text.vaddr;
    let text_va_end = text_va_start + text.vsize;

    // Pass 1: collect all ConstructUClass, ConstructUScriptStruct, ConstructUEnum call sites
    let mut class_calls: Vec<(u64, u64)> = Vec::new(); // (construct_fn_va, params_va)
    let mut struct_calls: Vec<(u64, u64)> = Vec::new();
    let mut enum_calls: Vec<(u64, u64)> = Vec::new();

    for foff in text_start..text_end.saturating_sub(5) {
        if pe.data[foff] != 0xe8 {
            continue;
        }
        let disp = i32::from_le_bytes(pe.data[foff + 1..foff + 5].try_into()?);
        let call_va = match pe.file_to_va(foff) {
            Some(v) => v,
            None => continue,
        };
        let target = call_va.wrapping_add(5).wrapping_add(disp as i64 as u64);
        if target != CONSTRUCT_UCLASS_VA
            && target != CONSTRUCT_UENUM_VA
            && target != CONSTRUCT_USCRIPT_STRUCT_VA
        {
            continue;
        }

        // Preceding `lea rdx, [rip + disp32]` (48 8d 15 ... or 4c 8d 15 ...)
        let Some(params_va) = find_preceding_lea_reg(&pe, foff, 28, 2) else {
            continue;
        };
        if pe.va_to_file(params_va).is_none() {
            continue;
        }

        // Find enclosing Z_Construct_* function start (after 0xcc padding or nearest 16-byte function start)
        let construct_va = find_function_start(&pe, foff, 0x300);

        if target == CONSTRUCT_UCLASS_VA {
            class_calls.push((construct_va, params_va));
        } else if target == CONSTRUCT_USCRIPT_STRUCT_VA {
            struct_calls.push((construct_va, params_va));
        } else {
            enum_calls.push((construct_va, params_va));
        }
    }

    // Build lookup maps: fn_va -> kind & name
    let mut fn_to_class: HashMap<u64, (String, String, Option<u64>)> = HashMap::new(); // construct/noreg_va -> (name, pkg, super_fn)
    let mut class_entries = Vec::new();

    for &(construct_va, params_va) in &class_calls {
        let Some(no_reg_va) = pe.read_u64_va(params_va) else {
            continue;
        };
        if !(text_va_start..text_va_end).contains(&no_reg_va) {
            continue;
        }
        let Some(meta) = inspect_get_private_static_class(&pe, no_reg_va) else {
            continue;
        };
        fn_to_class.insert(
            no_reg_va,
            (meta.name.clone(), meta.package.clone(), meta.super_fn),
        );
        fn_to_class.insert(
            construct_va,
            (meta.name.clone(), meta.package.clone(), meta.super_fn),
        );
        class_entries.push((
            construct_va,
            no_reg_va,
            params_va,
            meta.package,
            meta.name,
            meta.super_fn,
            meta.reg_native,
            meta.ctor_va,
        ));
    }

    // Enumerate enums & build fn_to_enum map
    let mut fn_to_enum: HashMap<u64, String> = HashMap::new();
    let mut enums = BTreeMap::new();
    for &(construct_va, params_va) in &enum_calls {
        let Some(outer_fn) = pe.read_u64_va(params_va) else {
            continue;
        };
        let Some(name_ptr) = pe.read_u64_va(params_va + 0x10) else {
            continue;
        };
        let Some(name) = pe.read_cstr_va(name_ptr) else {
            continue;
        };
        let pkg = inspect_package_name(&pe, outer_fn).unwrap_or_default();
        let enum_arr_va = pe.read_u64_va(params_va + 0x20).unwrap_or(0);
        let num_enums = pe.read_i16_va(params_va + 0x2c).unwrap_or(0).max(0) as usize;
        let mut enumerators = Vec::new();
        if enum_arr_va != 0 && num_enums < 1024 {
            for i in 0..num_enums {
                let entry_va = enum_arr_va + (i as u64) * 16;
                if let Some(ep) = pe.read_u64_va(entry_va)
                    && let Some(ename) = pe.read_cstr_va(ep)
                {
                    let val = pe.read_u64_va(entry_va + 8).unwrap_or(0) as i64;
                    enumerators.push(EnumeratorEntry {
                        name: ename,
                        value: val,
                    });
                }
            }
        }
        fn_to_enum.insert(construct_va, name.clone());
        enums.insert(
            name.clone(),
            EnumSchema {
                name,
                package: pkg,
                enumerators,
            },
        );
    }

    // Enumerate structs & build fn_to_struct map (and find wrapper functions calling ConstructUScriptStruct)
    let mut fn_to_struct: HashMap<u64, String> = HashMap::new();
    let mut struct_entries = Vec::new();
    for &(construct_va, params_va) in &struct_calls {
        let Some(outer_fn) = pe.read_u64_va(params_va) else {
            continue;
        };
        let super_fn = pe.read_u64_va(params_va + 0x08).unwrap_or(0);
        let Some(name_ptr) = pe.read_u64_va(params_va + 0x18) else {
            continue;
        };
        let Some(name) = pe.read_cstr_va(name_ptr) else {
            continue;
        };
        let prop_arr_va = pe.read_u64_va(params_va + 0x20).unwrap_or(0);
        let num_props = pe.read_u16_va(params_va + 0x28).unwrap_or(0) as usize;
        let size = pe.read_u16_va(params_va + 0x2a).unwrap_or(0) as u32;
        let struct_flags = pe.read_u32_va(params_va + 0x30).unwrap_or(0);
        let pkg = inspect_package_name(&pe, outer_fn).unwrap_or_default();

        // Notice in Z_Construct_UScriptStruct_*, construct_va might be the +0x30 branch (`if (cl != 1)`)
        // whose entry starts ~0x3c earlier (`sub rsp, 0x28; cmp cl, 1`). Register both VAs!
        let outer_entry_va = find_struct_construct_entry(&pe, construct_va).unwrap_or(construct_va);
        fn_to_struct.insert(construct_va, name.clone());
        fn_to_struct.insert(outer_entry_va, name.clone());
        struct_entries.push((
            outer_entry_va,
            pkg,
            name,
            super_fn,
            size,
            struct_flags,
            prop_arr_va,
            num_props,
        ));
    }

    // Pass 2: resolve properties for all classes and structs
    let mut classes = BTreeMap::new();
    for (construct_va, no_reg_va, params_va, pkg, name, super_fn, reg_native_va, ctor_va) in
        class_entries
    {
        let super_class = super_fn.and_then(|sva| {
            let resolved_va = unwrap_static_class_thunk(&pe, sva);
            fn_to_class
                .get(&resolved_va)
                .or_else(|| fn_to_class.get(&sva))
                .map(|(n, _, _)| n.clone())
                .or_else(|| resolve_static_class_name(&pe, resolved_va))
        });

        let packed = pe.read_u32_va(params_va + 0x38).unwrap_or(0);
        let num_props = ((packed >> 15) & 0x7ff) as usize;
        let prop_arr_va = pe.read_u64_va(params_va + 0x28).unwrap_or(0);
        let properties = if num_props > 0 && prop_arr_va != 0 {
            parse_property_array(
                &pe,
                prop_arr_va,
                num_props,
                &fn_to_class,
                &fn_to_struct,
                &fn_to_enum,
            )
        } else {
            Vec::new()
        };

        let native_functions = reg_native_va
            .map(|rva| parse_register_native(&pe, rva))
            .unwrap_or_default();

        classes.insert(
            name.clone(),
            ClassSchema {
                name,
                package: pkg,
                super_class,
                properties,
                native_functions,
                construct_va: format!("0x{construct_va:x}"),
                static_class_va: format!("0x{no_reg_va:x}"),
                internal_constructor_va: ctor_va.map(|v| format!("0x{v:x}")),
            },
        );
    }

    let mut structs = BTreeMap::new();
    for (construct_va, pkg, name, super_fn, size, struct_flags, prop_arr_va, num_props) in
        struct_entries
    {
        let super_struct = if super_fn != 0 {
            fn_to_struct
                .get(&super_fn)
                .cloned()
                .or_else(|| Some(format!("fn_0x{super_fn:x}")))
        } else {
            None
        };
        let properties = if num_props > 0 && prop_arr_va != 0 {
            parse_property_array(
                &pe,
                prop_arr_va,
                num_props,
                &fn_to_class,
                &fn_to_struct,
                &fn_to_enum,
            )
        } else {
            Vec::new()
        };
        structs.insert(
            name.clone(),
            StructSchema {
                name,
                package: pkg,
                super_struct,
                size,
                struct_flags,
                properties,
                construct_va: format!("0x{construct_va:x}"),
            },
        );
    }

    Ok(ReflectionSchema {
        classes,
        structs,
        enums,
    })
}

fn find_preceding_lea_reg(
    pe: &PeImage,
    call_foff: usize,
    max_back: usize,
    reg_code: u8,
) -> Option<u64> {
    let min_off = call_foff.saturating_sub(max_back);
    let expected_modrm = 0x05 | (reg_code << 3);
    for off in (min_off..call_foff.saturating_sub(6)).rev() {
        let b0 = pe.data[off];
        let b1 = pe.data[off + 1];
        let modrm = pe.data[off + 2];
        if b0 == 0x48 && b1 == 0x8d && modrm == expected_modrm {
            let disp = i32::from_le_bytes(pe.data[off + 3..off + 7].try_into().ok()?);
            let instr_va = pe.file_to_va(off)?;
            return Some(instr_va.wrapping_add(7).wrapping_add(disp as i64 as u64));
        }
    }
    None
}

fn find_function_start(pe: &PeImage, foff: usize, max_back: usize) -> u64 {
    let min_off = foff.saturating_sub(max_back);
    for off in (min_off..foff).rev() {
        if pe.data[off] == 0xcc
            && off + 1 < foff
            && pe.data[off + 1] != 0xcc
            && let Some(va) = pe.file_to_va(off + 1)
        {
            return va;
        }
    }
    pe.file_to_va(foff).unwrap_or(0)
}

fn find_struct_construct_entry(pe: &PeImage, call_fn_va: u64) -> Option<u64> {
    // Pattern: `48 83 ec 28 80 f9 01` before `call_fn_va`
    let f = pe.va_to_file(call_fn_va)?;
    let start = f.saturating_sub(0x60);
    for off in (start..f).rev() {
        if pe.data[off..].starts_with(&[0x48, 0x83, 0xec, 0x28, 0x80, 0xf9, 0x01]) {
            return pe.file_to_va(off);
        }
    }
    None
}

struct StaticClassMeta {
    package: String,
    name: String,
    super_fn: Option<u64>,
    reg_native: Option<u64>,
    ctor_va: Option<u64>,
}

fn inspect_get_private_static_class(pe: &PeImage, fn_va: u64) -> Option<StaticClassMeta> {
    let f = pe.va_to_file(fn_va)?;
    let slice = pe.data.get(f..f + 0xe0)?;
    let mut call_off = None;
    for off in 0..slice.len().saturating_sub(5) {
        if slice[off] == 0xe8 {
            let disp = i32::from_le_bytes(slice[off + 1..off + 5].try_into().ok()?);
            let target = (fn_va + off as u64)
                .wrapping_add(5)
                .wrapping_add(disp as i64 as u64);
            if target == GET_PRIVATE_STATIC_CLASS_BODY_VA {
                call_off = Some(off);
                break;
            }
        }
    }
    let call_off = call_off?;
    let pkg_va = find_preceding_lea_reg(pe, f + call_off, call_off, 1)?; // rcx
    let name_va = find_preceding_lea_reg(pe, f + call_off, call_off, 2)?; // rdx
    let pkg = pe.read_utf16_va(pkg_va)?;
    let name = pe.read_utf16_va(name_va)?;
    let reg_native = find_preceding_lea_r9(pe, f + call_off, call_off);

    // SuperStaticClass: `lea rax, [rip+disp]` followed by `mov [r11 - 0x18], rax` (`49 89 43 e8`)
    let super_fn = find_lea_rax_mov_r11(slice, call_off, fn_va, 0xe8);
    // InternalConstructor: `lea rax, [rip+disp]` followed by `mov [r11 - 0x30], rax` (`49 89 43 d0`)
    let ctor_va = find_lea_rax_mov_r11(slice, call_off, fn_va, 0xd0);

    Some(StaticClassMeta {
        package: pkg,
        name,
        super_fn,
        reg_native,
        ctor_va,
    })
}

fn unwrap_static_class_thunk(pe: &PeImage, fn_va: u64) -> u64 {
    // Match `xor ecx, ecx; jmp rel32` (`33 c9 e9 <i32>`) or `xor ecx, ecx; call rel32`
    let Some(f) = pe.va_to_file(fn_va) else {
        return fn_va;
    };
    let Some(bytes) = pe.data.get(f..f + 16) else {
        return fn_va;
    };
    if bytes[0] == 0x33 && bytes[1] == 0xc9 && (bytes[2] == 0xe9 || bytes[2] == 0xe8) {
        let disp = i32::from_le_bytes(bytes[3..7].try_into().unwrap_or([0; 4]));
        return (fn_va + 2).wrapping_add(5).wrapping_add(disp as i64 as u64);
    }
    if bytes[0] == 0xe9 {
        let disp = i32::from_le_bytes(bytes[1..5].try_into().unwrap_or([0; 4]));
        return fn_va.wrapping_add(5).wrapping_add(disp as i64 as u64);
    }
    fn_va
}

fn find_lea_rax_mov_r11(slice: &[u8], call_off: usize, fn_va: u64, disp8: u8) -> Option<u64> {
    for off in 0..call_off.saturating_sub(11) {
        if slice[off] == 0x48
            && slice[off + 1] == 0x8d
            && slice[off + 2] == 0x05
            && slice[off + 7..off + 11] == [0x49, 0x89, 0x43, disp8]
        {
            let disp = i32::from_le_bytes(slice[off + 3..off + 7].try_into().ok()?);
            return Some(
                (fn_va + off as u64)
                    .wrapping_add(7)
                    .wrapping_add(disp as i64 as u64),
            );
        }
    }
    None
}

fn find_preceding_lea_r9(pe: &PeImage, call_foff: usize, max_back: usize) -> Option<u64> {
    let min_off = call_foff.saturating_sub(max_back);
    for off in (min_off..call_foff.saturating_sub(6)).rev() {
        if pe.data[off] == 0x4c && pe.data[off + 1] == 0x8d && pe.data[off + 2] == 0x0d {
            let disp = i32::from_le_bytes(pe.data[off + 3..off + 7].try_into().ok()?);
            let instr_va = pe.file_to_va(off)?;
            return Some(instr_va.wrapping_add(7).wrapping_add(disp as i64 as u64));
        }
    }
    None
}

fn resolve_static_class_name(pe: &PeImage, fn_va: u64) -> Option<String> {
    let resolved = unwrap_static_class_thunk(pe, fn_va);
    inspect_get_private_static_class(pe, resolved).map(|m| m.name)
}

fn inspect_package_name(pe: &PeImage, pkg_fn_va: u64) -> Option<String> {
    let f = pe.va_to_file(pkg_fn_va)?;
    let slice = pe.data.get(f..f + 0x90)?;
    for off in 0..slice.len().saturating_sub(7) {
        if (slice[off] == 0x48 || slice[off] == 0x4c)
            && slice[off + 1] == 0x8d
            && (slice[off + 2] & 0xc7) == 0x05
        {
            let disp = i32::from_le_bytes(slice[off + 3..off + 7].try_into().ok()?);
            let target = (pkg_fn_va + off as u64)
                .wrapping_add(7)
                .wrapping_add(disp as i64 as u64);
            if let Some(s) = pe.read_utf16_va(target)
                && s.starts_with("/Script/")
            {
                return Some(s);
            }
            // Also check pointer-to-FPackageParams (`+0x00` = UTF8 package name)
            if let Some(p0) = pe.read_u64_va(target)
                && let Some(s) = pe.read_cstr_va(p0)
                && s.starts_with("/Script/")
            {
                return Some(s);
            }
        }
    }
    None
}

fn parse_register_native(pe: &PeImage, reg_fn_va: u64) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(f) = pe.va_to_file(reg_fn_va) else {
        return out;
    };
    let Some(slice) = pe.data.get(f..f + 0x100) else {
        return out;
    };
    for off in 0..slice.len().saturating_sub(5) {
        if slice[off] == 0xe8 {
            let disp = i32::from_le_bytes(slice[off + 1..off + 5].try_into().unwrap_or([0; 4]));
            let target = (reg_fn_va + off as u64)
                .wrapping_add(5)
                .wrapping_add(disp as i64 as u64);
            if target == REGISTER_NATIVE_FUNCS_VA {
                // Find preceding `mov dword ptr [rsp+0x28], count` (`c7 44 24 28 <u32>`) and `lea rcx, [table]` (`48 8d 0d <disp32>`)
                let count = find_preceding_mov_rsp28(slice, off).unwrap_or(0) as usize;
                if let Some(table_va) = find_preceding_lea_reg(pe, f + off, off, 1)
                    && count < 512
                {
                    for i in 0..count {
                        let entry = table_va + (i as u64) * 16;
                        if let Some(nptr) = pe.read_u64_va(entry)
                            && let Some(fname) = pe.read_cstr_va(nptr)
                            && let Some(fva) = pe.read_u64_va(entry + 8)
                        {
                            out.insert(fname, format!("0x{fva:x}"));
                        }
                    }
                }
                break;
            }
        }
    }
    out
}

fn find_preceding_mov_rsp28(slice: &[u8], before: usize) -> Option<u32> {
    let min = before.saturating_sub(40);
    for off in (min..before.saturating_sub(8)).rev() {
        if slice[off..off + 4] == [0xc7, 0x44, 0x24, 0x28] {
            return Some(u32::from_le_bytes(slice[off + 4..off + 8].try_into().ok()?));
        }
    }
    None
}

fn parse_property_array(
    pe: &PeImage,
    prop_arr_va: u64,
    num_props: usize,
    fn_to_class: &HashMap<u64, (String, String, Option<u64>)>,
    fn_to_struct: &HashMap<u64, String>,
    fn_to_enum: &HashMap<u64, String>,
) -> Vec<PropSchema> {
    let mut ptrs = Vec::with_capacity(num_props);
    for i in 0..num_props {
        if let Some(p) = pe.read_u64_va(prop_arr_va + (i as u64) * 8) {
            ptrs.push(p);
        }
    }
    // ConstructFProperties pops backwards from the end of PropertyArray.
    // The resulting ChildProperties linked list is prepended in reverse pop order,
    // which restores the forward declaration order of outer properties!
    let mut cursor = ptrs.len();
    let mut outer_props = Vec::new();
    while cursor > 0 {
        if let Some(prop) = pop_property(
            pe,
            &ptrs,
            &mut cursor,
            fn_to_class,
            fn_to_struct,
            fn_to_enum,
        ) {
            outer_props.push(prop);
        }
    }
    outer_props.reverse();
    outer_props
}

fn pop_property(
    pe: &PeImage,
    ptrs: &[u64],
    cursor: &mut usize,
    fn_to_class: &HashMap<u64, (String, String, Option<u64>)>,
    fn_to_struct: &HashMap<u64, String>,
    fn_to_enum: &HashMap<u64, String>,
) -> Option<PropSchema> {
    if *cursor == 0 {
        return None;
    }
    *cursor -= 1;
    let p_va = ptrs[*cursor];
    let name_ptr = pe.read_u64_va(p_va)?;
    let name = pe.read_cstr_va(name_ptr).unwrap_or_else(|| "?".into());
    let property_flags = pe.read_u64_va(p_va + 0x10).unwrap_or(0);
    let gen_flags = pe.read_u64_va(p_va + 0x18).unwrap_or(0);
    let tag = (gen_flags & 0x3f) as u8;
    let kind = prop_kind_from_tag(tag);

    let array_dim = pe.read_u16_va(p_va + 0x30).unwrap_or(1);
    let offset = if kind == PropKind::Bool {
        pe.read_u32_va(p_va + 0x34).unwrap_or(0)
    } else {
        pe.read_u16_va(p_va + 0x32).unwrap_or(0) as u32
    };

    let resolve_class = |va: u64| -> Option<String> {
        if va == 0 {
            return None;
        }
        let resolved = unwrap_static_class_thunk(pe, va);
        fn_to_class
            .get(&resolved)
            .or_else(|| fn_to_class.get(&va))
            .map(|(n, _, _)| n.clone())
            .or_else(|| resolve_static_class_name(pe, resolved))
            .or_else(|| Some(format!("class_0x{va:x}")))
    };

    let resolve_struct = |va: u64| -> Option<String> {
        if va == 0 {
            return None;
        }
        fn_to_struct
            .get(&va)
            .cloned()
            .or_else(|| Some(format!("struct_0x{va:x}")))
    };

    let resolve_enum = |va: u64| -> Option<String> {
        if va == 0 {
            return None;
        }
        fn_to_enum
            .get(&va)
            .cloned()
            .or_else(|| Some(format!("enum_0x{va:x}")))
    };

    let mut target = None;
    let mut meta_class = None;
    let mut inner = None;
    let mut key = None;

    match kind {
        PropKind::Object
        | PropKind::SoftObject
        | PropKind::WeakObject
        | PropKind::LazyObject
        | PropKind::Interface => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_class);
        }
        PropKind::Class | PropKind::SoftClass => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_class);
            meta_class = pe.read_u64_va(p_va + 0x40).and_then(resolve_class);
        }
        PropKind::Struct => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_struct);
        }
        PropKind::Byte => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_enum);
        }
        PropKind::Enum => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_enum);
            inner =
                pop_property(pe, ptrs, cursor, fn_to_class, fn_to_struct, fn_to_enum).map(Box::new);
        }
        PropKind::Array | PropKind::Set | PropKind::Optional | PropKind::AnsiStr => {
            inner =
                pop_property(pe, ptrs, cursor, fn_to_class, fn_to_struct, fn_to_enum).map(Box::new);
        }
        PropKind::Map => {
            // Map pops Key first, then Value? Wait: ConstructFProperties pops two elements!
            // In MainGameDirector DrinkDeckOptionMap: [7]=Value(Struct), [8]=Underlying(Byte), [9]=Key(Enum), [10]=Map.
            // Popping backwards from [10]: first pop consumes [9]+[8] (Key), second pop consumes [7] (Value)!
            key =
                pop_property(pe, ptrs, cursor, fn_to_class, fn_to_struct, fn_to_enum).map(Box::new);
            inner =
                pop_property(pe, ptrs, cursor, fn_to_class, fn_to_struct, fn_to_enum).map(Box::new);
        }
        _ => {}
    }

    Some(PropSchema {
        name,
        kind,
        offset,
        array_dim,
        property_flags,
        is_editor_only: (property_flags & CPF_EDITOR_ONLY) != 0,
        is_transient: (property_flags & CPF_TRANSIENT) != 0,
        target,
        meta_class,
        inner,
        key,
    })
}

fn prop_kind_from_tag(tag: u8) -> PropKind {
    match tag {
        0x00 => PropKind::Byte,
        0x01 => PropKind::Int8,
        0x02 => PropKind::Int16,
        0x03 => PropKind::Int,
        0x04 => PropKind::Int64,
        0x05 => PropKind::UInt16,
        0x06 => PropKind::UInt32,
        0x07 => PropKind::UInt64,
        0x0a => PropKind::Float,
        0x0b | 0x20 => PropKind::Double,
        0x0c => PropKind::Bool,
        0x0d => PropKind::SoftClass,
        0x0e => PropKind::WeakObject,
        0x0f => PropKind::LazyObject,
        0x10 => PropKind::SoftObject,
        0x11 => PropKind::Class,
        0x12 => PropKind::Object,
        0x13 => PropKind::Interface,
        0x14 => PropKind::Name,
        0x15 => PropKind::Str,
        0x16 => PropKind::Array,
        0x17 => PropKind::Map,
        0x18 => PropKind::Set,
        0x19 => PropKind::Struct,
        0x1a => PropKind::Delegate,
        0x1b => PropKind::MulticastInlineDelegate,
        0x1c => PropKind::MulticastSparseDelegate,
        0x1d => PropKind::Text,
        0x1e => PropKind::Enum,
        0x1f => PropKind::FieldPath,
        0x21 => PropKind::Optional,
        0x23 => PropKind::Utf8Str,
        0x24 => PropKind::AnsiStr,
        other => PropKind::Unknown(other),
    }
}
