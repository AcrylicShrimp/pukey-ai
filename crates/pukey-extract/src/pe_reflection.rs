use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

const CPF_EDITOR_ONLY: u64 = 0x0000_0008_0000_0000;

/// Dynamically discovered UE5 reflection registration helpers in `.text`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReflectionTargets {
    pub(crate) construct_uclass: u64,
    pub(crate) construct_uenum: u64,
    pub(crate) construct_uscript_struct: u64,
    pub(crate) get_private_static_class_body: u64,
}

#[derive(Debug, Clone)]
pub struct ReflectionSchema {
    pub classes: BTreeMap<String, ClassSchema>,
    pub structs: BTreeMap<String, StructSchema>,
    pub enums: BTreeMap<String, EnumSchema>,
}

#[derive(Debug, Clone)]
pub struct ClassSchema {
    pub super_class: Option<String>,
    pub properties: Vec<PropSchema>,
}

#[derive(Debug, Clone)]
pub struct StructSchema {
    pub super_struct: Option<String>,
    pub properties: Vec<PropSchema>,
}

#[derive(Debug, Clone)]
pub struct EnumSchema {
    pub enumerators: Vec<EnumeratorEntry>,
}

#[derive(Debug, Clone)]
pub struct EnumeratorEntry {
    pub name: String,
    pub value: i64,
}

#[derive(Debug, Clone)]
pub struct PropSchema {
    pub name: String,
    pub kind: PropKind,
    pub array_dim: u16,
    pub is_editor_only: bool,
    pub target: Option<String>,
    pub inner: Option<Box<PropSchema>>,
    pub key: Option<Box<PropSchema>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    exception_dir: Option<(usize, usize)>,
}

const MAX_UNWIND_HOPS: usize = 8;

fn read_u16_le(data: &[u8], off: usize) -> Result<u16> {
    let end = off.checked_add(2).context("u16 offset overflow")?;
    let bytes = data.get(off..end).context("truncated u16 in PE header")?;
    Ok(u16::from_le_bytes(bytes.try_into()?))
}

fn read_u32_le(data: &[u8], off: usize) -> Result<u32> {
    let end = off.checked_add(4).context("u32 offset overflow")?;
    let bytes = data.get(off..end).context("truncated u32 in PE header")?;
    Ok(u32::from_le_bytes(bytes.try_into()?))
}

fn read_u64_le(data: &[u8], off: usize) -> Result<u64> {
    let end = off.checked_add(8).context("u64 offset overflow")?;
    let bytes = data.get(off..end).context("truncated u64 in PE header")?;
    Ok(u64::from_le_bytes(bytes.try_into()?))
}

fn section_rva_file_tail(
    sections: &[PeSection],
    data_len: usize,
    rva: u32,
) -> Option<(usize, usize)> {
    let rva_u64 = u64::from(rva);
    for s in sections {
        let Some(rel_off) = rva_u64.checked_sub(s.vaddr) else {
            continue;
        };
        if rel_off >= s.rsize {
            continue;
        }
        let fstart = usize::try_from(s.raddr.checked_add(rel_off)?).ok()?;
        let raw_end = usize::try_from(s.raddr.checked_add(s.rsize)?).ok()?;
        let fend = raw_end.min(data_len);
        return (fstart < fend).then_some((fstart, fend));
    }
    None
}

fn parse_exception_dir(
    data: &[u8],
    opt_off: usize,
    opt_size: usize,
    sections: &[PeSection],
) -> Option<(usize, usize)> {
    if opt_size < 144 {
        return None;
    }
    let num_dirs = read_u32_le(data, opt_off + 108).ok()?;
    if num_dirs <= 3 {
        return None;
    }
    let exc_rva = read_u32_le(data, opt_off + 136).ok()?;
    let exc_size = read_u32_le(data, opt_off + 140).ok()?;
    if exc_rva == 0 || exc_size < 12 || exc_size % 12 != 0 {
        return None;
    }
    let flen = usize::try_from(exc_size).ok()?;
    let (fstart, fend) = section_rva_file_tail(sections, data.len(), exc_rva)?;
    if fend - fstart < flen {
        return None;
    }
    Some((fstart, flen))
}

impl PeImage {
    pub fn load(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_bytes(data)
    }

    pub(crate) fn from_bytes(data: Vec<u8>) -> Result<Self> {
        if data.len() < 0x40 || data.get(0..2) != Some(b"MZ") {
            bail!("invalid DOS header");
        }
        let pe_off = read_u32_le(&data, 0x3c)? as usize;
        let coff_end = pe_off.checked_add(24).context("COFF header overflow")?;
        if coff_end > data.len() || data.get(pe_off..pe_off + 4) != Some(b"PE\0\0") {
            bail!("invalid PE signature");
        }
        let num_sec = read_u16_le(&data, pe_off + 6)? as usize;
        let opt_size = read_u16_le(&data, pe_off + 20)? as usize;
        let opt_off = coff_end;
        let sec_off = opt_off
            .checked_add(opt_size)
            .context("optional header overflow")?;
        let sec_table_end = num_sec
            .checked_mul(40)
            .and_then(|bytes| sec_off.checked_add(bytes))
            .context("section table overflow")?;
        if sec_table_end > data.len() {
            bail!("truncated PE headers");
        }
        if opt_size < 32 || read_u16_le(&data, opt_off)? != 0x20b {
            bail!("unsupported optional header (expected PE32+)");
        }
        let image_base = read_u64_le(&data, opt_off + 24)?;
        let mut sections = Vec::with_capacity(num_sec);
        for i in 0..num_sec {
            let s = &data[sec_off + i * 40..sec_off + (i + 1) * 40];
            let mut name = [0u8; 8];
            name.copy_from_slice(&s[0..8]);
            let vsize = read_u32_le(s, 8)? as u64;
            let vaddr = read_u32_le(s, 12)? as u64;
            let rsize = read_u32_le(s, 16)? as u64;
            let raddr = read_u32_le(s, 20)? as u64;
            sections.push(PeSection {
                name,
                vaddr,
                vsize,
                raddr,
                rsize,
            });
        }
        let exception_dir = parse_exception_dir(&data, opt_off, opt_size, &sections);
        Ok(Self {
            data,
            image_base,
            sections,
            exception_dir,
        })
    }

    pub fn va_to_file(&self, va: u64) -> Option<usize> {
        let rva = va.checked_sub(self.image_base)?;
        for s in &self.sections {
            let span = s.vsize.max(s.rsize);
            if s.vaddr <= rva && rva < s.vaddr.saturating_add(span) {
                let off = rva - s.vaddr;
                if off < s.rsize {
                    let foff = usize::try_from(s.raddr.checked_add(off)?).ok()?;
                    if foff < self.data.len() {
                        return Some(foff);
                    }
                }
            }
        }
        None
    }

    fn file_to_va(&self, foff: usize) -> Option<u64> {
        let f = foff as u64;
        for s in &self.sections {
            if s.raddr <= f && f < s.raddr.saturating_add(s.rsize) {
                let rva = s.vaddr.checked_add(f - s.raddr)?;
                return self.image_base.checked_add(rva);
            }
        }
        None
    }

    fn rva_tail(&self, rva: u32) -> Option<&[u8]> {
        let (fstart, fend) = section_rva_file_tail(&self.sections, self.data.len(), rva)?;
        self.data.get(fstart..fend)
    }

    fn section(&self, name: &str) -> Option<&PeSection> {
        self.sections.iter().find(|s| {
            let end = s.name.iter().position(|&b| b == 0).unwrap_or(8);
            &s.name[..end] == name.as_bytes()
        })
    }

    pub(crate) fn section_bounds(&self, name: &str) -> Result<(usize, usize, u64, u64)> {
        let s = self
            .section(name)
            .with_context(|| format!("missing {name} section"))?;
        let start =
            usize::try_from(s.raddr).with_context(|| format!("{name} raw offset exceeds usize"))?;
        let rsize =
            usize::try_from(s.rsize).with_context(|| format!("{name} raw size exceeds usize"))?;
        let end = start
            .checked_add(rsize)
            .with_context(|| format!("{name} raw end overflow"))?;
        if end > self.data.len() {
            bail!(
                "{name} raw range 0x{start:x}..0x{end:x} exceeds file size 0x{:x}",
                self.data.len()
            );
        }
        let va_start = self
            .image_base
            .checked_add(s.vaddr)
            .with_context(|| format!("{name} VA start overflow"))?;
        let va_end = va_start
            .checked_add(s.vsize)
            .with_context(|| format!("{name} VA end overflow"))?;
        Ok((start, end, va_start, va_end))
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

    fn read_u32_file(&self, foff: usize) -> Option<u32> {
        let end = foff.checked_add(4)?;
        let bytes = self.data.get(foff..end)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    }

    /// Resolves the enclosing function entry VA via PE32+ Exception Data Directory (`DataDirectory[3]`),
    /// following `UNW_FLAG_CHAININFO` links to the primary function entry and failing closed on malformed tables.
    pub(crate) fn find_function_start_va(&self, va: u64) -> Option<u64> {
        let (start, len) = self.exception_dir?;
        let rva = u32::try_from(va.checked_sub(self.image_base)?).ok()?;
        let num_entries = len / 12;
        if num_entries == 0 {
            return None;
        }

        let mut lo = 0usize;
        let mut hi = num_entries;
        let mut entry = None;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = start.checked_add(mid * 12)?;
            let begin = self.read_u32_file(off)?;
            let end = self.read_u32_file(off + 4)?;
            if begin >= end {
                return None;
            }
            if rva < begin {
                hi = mid;
            } else if rva >= end {
                lo = mid + 1;
            } else {
                let unwind_rva = self.read_u32_file(off + 8)?;
                entry = Some((begin, unwind_rva));
                break;
            }
        }
        let (mut begin, mut unwind_rva) = entry?;

        let mut visited: Vec<(u32, u32)> = Vec::with_capacity(MAX_UNWIND_HOPS + 1);
        for hop in 0..=MAX_UNWIND_HOPS {
            if visited.contains(&(begin, unwind_rva)) {
                return None;
            }
            visited.push((begin, unwind_rva));

            let tail = self.rva_tail(unwind_rva)?;
            let header = tail.get(0..4)?;
            let version = header[0] & 0x07;
            if version != 1 && version != 2 {
                return None;
            }
            let flags = header[0] >> 3;
            if (flags & !0x07) != 0 {
                return None;
            }
            let is_chained = (flags & 0x04) != 0;
            let has_handler = (flags & 0x03) != 0;
            if is_chained && has_handler {
                return None;
            }
            let count_of_codes = usize::from(header[2]);
            let padded_codes_bytes = ((count_of_codes + 1) & !1) * 2;
            let extra_bytes = if is_chained {
                12
            } else if has_handler {
                4
            } else {
                0
            };
            let total_len = 4usize
                .checked_add(padded_codes_bytes)?
                .checked_add(extra_bytes)?;
            let record = tail.get(0..total_len)?;
            if !is_chained {
                return self.image_base.checked_add(u64::from(begin));
            }
            if hop == MAX_UNWIND_HOPS {
                return None;
            }
            let chain_off = 4 + padded_codes_bytes;
            let next_begin = u32::from_le_bytes(record[chain_off..chain_off + 4].try_into().ok()?);
            let next_end =
                u32::from_le_bytes(record[chain_off + 4..chain_off + 8].try_into().ok()?);
            let next_unwind =
                u32::from_le_bytes(record[chain_off + 8..chain_off + 12].try_into().ok()?);
            if next_begin >= next_end {
                return None;
            }
            begin = next_begin;
            unwind_rva = next_unwind;
        }
        None
    }
}

pub fn extract_schema(exe_path: &Path) -> Result<ReflectionSchema> {
    let pe = PeImage::load(exe_path)?;
    extract_schema_from_image(&pe)
}

fn extract_schema_from_image(pe: &PeImage) -> Result<ReflectionSchema> {
    let (text_start, text_end, text_va_start, text_va_end) = pe.section_bounds(".text")?;
    let targets = resolve_reflection_targets(pe, text_start, text_end, text_va_start, text_va_end)?;

    // Pass 1: collect all ConstructUClass, ConstructUScriptStruct, ConstructUEnum call sites
    let mut class_calls: Vec<(u64, u64)> = Vec::new(); // (construct_fn_va, params_va)
    let mut struct_calls: Vec<(u64, u64)> = Vec::new();
    let mut enum_calls: Vec<(u64, u64)> = Vec::new();

    if let Some(last) = text_end.min(pe.data.len()).checked_sub(5)
        && text_start <= last
    {
        for foff in text_start..=last {
            if pe.data[foff] != 0xe8 {
                continue;
            }
            let disp = i32::from_le_bytes(pe.data[foff + 1..foff + 5].try_into()?);
            let call_va = match pe.file_to_va(foff) {
                Some(v) => v,
                None => continue,
            };
            let target = call_va.wrapping_add(5).wrapping_add(disp as i64 as u64);
            if target != targets.construct_uclass
                && target != targets.construct_uenum
                && target != targets.construct_uscript_struct
            {
                continue;
            }

            // Preceding `lea rdx, [rip + disp32]` (48 8d 15 ...)
            let Some(params_va) = find_preceding_lea_reg(pe, foff, 28, 2) else {
                continue;
            };
            if pe.va_to_file(params_va).is_none() {
                continue;
            }

            // Find enclosing Z_Construct_* entry via exact PE `.pdata` RUNTIME_FUNCTION lookup.
            let Some(construct_va) = pe.find_function_start_va(call_va) else {
                continue;
            };

            if target == targets.construct_uclass {
                class_calls.push((construct_va, params_va));
            } else if target == targets.construct_uscript_struct {
                struct_calls.push((construct_va, params_va));
            } else {
                enum_calls.push((construct_va, params_va));
            }
        }
    }

    // Build lookup maps: fn_va -> kind & name
    let mut fn_to_class: HashMap<u64, String> = HashMap::new();
    let mut class_entries = Vec::new();

    for &(construct_va, params_va) in &class_calls {
        let Some(no_reg_va) = pe.read_u64_va(params_va) else {
            continue;
        };
        if !(text_va_start..text_va_end).contains(&no_reg_va) {
            continue;
        }
        let Some(meta) =
            inspect_get_private_static_class(pe, no_reg_va, targets.get_private_static_class_body)
        else {
            continue;
        };
        fn_to_class.insert(no_reg_va, meta.name.clone());
        fn_to_class.insert(construct_va, meta.name.clone());
        class_entries.push((params_va, meta.name, meta.super_fn));
    }

    // Enumerate enums & build fn_to_enum map
    let mut fn_to_enum: HashMap<u64, String> = HashMap::new();
    let mut enums = BTreeMap::new();
    for &(construct_va, params_va) in &enum_calls {
        let Some(_outer_fn) = pe.read_u64_va(params_va) else {
            continue;
        };
        let Some(name_ptr) = pe.read_u64_va(params_va + 0x10) else {
            continue;
        };
        let Some(name) = pe.read_cstr_va(name_ptr) else {
            continue;
        };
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
        enums.insert(name, EnumSchema { enumerators });
    }

    // Enumerate structs & build fn_to_struct map (and find wrapper functions calling ConstructUScriptStruct)
    let mut fn_to_struct: HashMap<u64, String> = HashMap::new();
    let mut struct_entries = Vec::new();
    for &(construct_va, params_va) in &struct_calls {
        let Some(_outer_fn) = pe.read_u64_va(params_va) else {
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

        fn_to_struct.insert(construct_va, name.clone());
        struct_entries.push((name, super_fn, prop_arr_va, num_props));
    }

    // Pass 2: resolve properties for all classes and structs
    let mut classes = BTreeMap::new();
    for (params_va, name, super_fn) in class_entries {
        let super_class = super_fn.and_then(|sva| {
            let resolved_va = unwrap_static_class_thunk(pe, sva);
            fn_to_class
                .get(&resolved_va)
                .or_else(|| fn_to_class.get(&sva))
                .cloned()
                .or_else(|| {
                    resolve_static_class_name(
                        pe,
                        resolved_va,
                        targets.get_private_static_class_body,
                    )
                })
        });

        let packed = pe.read_u32_va(params_va + 0x38).unwrap_or(0);
        let num_props = ((packed >> 15) & 0x7ff) as usize;
        let prop_arr_va = pe.read_u64_va(params_va + 0x28).unwrap_or(0);
        let properties = if num_props > 0 && prop_arr_va != 0 {
            parse_property_array(
                pe,
                prop_arr_va,
                num_props,
                &fn_to_class,
                &fn_to_struct,
                &fn_to_enum,
                targets.get_private_static_class_body,
            )
        } else {
            Vec::new()
        };

        classes.insert(
            name,
            ClassSchema {
                super_class,
                properties,
            },
        );
    }

    let mut structs = BTreeMap::new();
    for (name, super_fn, prop_arr_va, num_props) in struct_entries {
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
                pe,
                prop_arr_va,
                num_props,
                &fn_to_class,
                &fn_to_struct,
                &fn_to_enum,
                targets.get_private_static_class_body,
            )
        } else {
            Vec::new()
        };
        structs.insert(
            name,
            StructSchema {
                super_struct,
                properties,
            },
        );
    }

    Ok(ReflectionSchema {
        classes,
        structs,
        enums,
    })
}

/// Resolve the 4 UE5 reflection registration helpers from stable class/enum/struct string anchors.
pub(crate) fn resolve_reflection_targets(
    pe: &PeImage,
    text_start: usize,
    text_end: usize,
    text_va_start: u64,
    text_va_end: u64,
) -> Result<ReflectionTargets> {
    const CLASS_ANCHORS: &[&str] = &["DataAsset", "DataTable", "BCS_MainGameRuleDataAsset"];
    const ENUM_ANCHORS: &[&str] = &["ESlateVisibility", "EAxis"];
    const STRUCT_ANCHORS: &[&str] = &["DataTableRowHandle", "CurveTableRowHandle", "Margin"];

    let mut class_str_vas: Vec<(&str, Vec<u64>)> = Vec::with_capacity(CLASS_ANCHORS.len());
    let mut all_class_str_vas = HashSet::new();
    for &name in CLASS_ANCHORS {
        let mut vas = Vec::new();
        for foff in find_bytes_in_data_sections(pe, &encode_null_wrapped_utf16(name)) {
            if let Some(va) = pe.file_to_va(foff + 2) {
                vas.push(va);
                all_class_str_vas.insert(va);
            }
        }
        if vas.is_empty() {
            bail!("missing UTF-16 anchor string for class {name}");
        }
        class_str_vas.push((name, vas));
    }

    let class_lea_sites = find_lea_rdx_sites(pe, text_start, text_end, &all_class_str_vas);
    let mut body_sets = Vec::with_capacity(CLASS_ANCHORS.len());
    let mut class_fn_vas: Vec<(&str, Vec<u64>)> = Vec::with_capacity(CLASS_ANCHORS.len());

    for (name, vas) in &class_str_vas {
        let mut body_candidates = HashSet::new();
        let mut fn_vas = HashSet::new();
        for va in vas {
            let Some(sites) = class_lea_sites.get(va) else {
                continue;
            };
            for &lea_foff in sites {
                let Some((call_foff, target)) = find_static_class_body_call(
                    pe,
                    lea_foff + 7,
                    text_end,
                    text_va_start,
                    text_va_end,
                ) else {
                    continue;
                };
                // Verify `rcx` package name is `/Script/...` before treating this site as GetPrivateStaticClass.
                let Some(pkg_va) = find_preceding_lea_reg(pe, call_foff, 0x70, 1) else {
                    continue;
                };
                if !pe
                    .read_utf16_va(pkg_va)
                    .is_some_and(|s| s.starts_with("/Script/"))
                {
                    continue;
                }
                let Some(call_va) = pe.file_to_va(call_foff) else {
                    continue;
                };
                let Some(fn_va) = pe.find_function_start_va(call_va) else {
                    continue;
                };
                body_candidates.insert(target);
                fn_vas.insert(fn_va);
            }
        }
        body_sets.push(body_candidates);
        class_fn_vas.push((*name, fn_vas.into_iter().collect()));
    }
    let get_private_static_class_body = intersect_unique(&body_sets, "GetPrivateStaticClassBody")?;

    let mut params_targets = HashSet::new();
    let mut class_params: Vec<(usize, Vec<u64>)> = Vec::with_capacity(CLASS_ANCHORS.len());
    for (idx, (_name, fn_vas)) in class_fn_vas.iter().enumerate() {
        let mut pvas = Vec::new();
        for &fn_va in fn_vas {
            for hit in find_bytes_in_data_sections(pe, &fn_va.to_le_bytes()) {
                if let Some(pva) = pe.file_to_va(hit) {
                    pvas.push(pva);
                    params_targets.insert(pva);
                }
            }
        }
        class_params.push((idx, pvas));
    }

    let enum_params = collect_ascii_params(pe, ENUM_ANCHORS, 0x10, &mut params_targets)?;
    let struct_params = collect_ascii_params(pe, STRUCT_ANCHORS, 0x18, &mut params_targets)?;

    let params_lea_sites = find_lea_rdx_sites(pe, text_start, text_end, &params_targets);

    let construct_uclass = resolve_construct_helper(
        pe,
        &class_params,
        &params_lea_sites,
        text_end,
        text_va_start,
        text_va_end,
        "ConstructUClass",
    )?;
    let construct_uenum = resolve_construct_helper(
        pe,
        &enum_params,
        &params_lea_sites,
        text_end,
        text_va_start,
        text_va_end,
        "ConstructUEnum",
    )?;
    let construct_uscript_struct = resolve_construct_helper(
        pe,
        &struct_params,
        &params_lea_sites,
        text_end,
        text_va_start,
        text_va_end,
        "ConstructUScriptStruct",
    )?;

    Ok(ReflectionTargets {
        construct_uclass,
        construct_uenum,
        construct_uscript_struct,
        get_private_static_class_body,
    })
}

fn encode_null_wrapped_utf16(name: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity((name.len() + 2) * 2);
    out.extend_from_slice(&[0u8, 0u8]);
    for u in name.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out.extend_from_slice(&[0u8, 0u8]);
    out
}

fn find_bytes_in_data_sections(pe: &PeImage, needle: &[u8]) -> Vec<usize> {
    if needle.is_empty() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for s in &pe.sections {
        let end = s.name.iter().position(|&b| b == 0).unwrap_or(8);
        let name = &s.name[..end];
        if name != b".rdata" && name != b".data" {
            continue;
        }
        let Some(start) = usize::try_from(s.raddr).ok() else {
            continue;
        };
        let Some(rsize) = usize::try_from(s.rsize).ok() else {
            continue;
        };
        let Some(stop) = start.checked_add(rsize) else {
            continue;
        };
        let Some(slice) = pe.data.get(start..stop) else {
            continue;
        };
        let mut off = 0usize;
        while off + needle.len() <= slice.len() {
            if let Some(pos) = slice[off..].windows(needle.len()).position(|w| w == needle) {
                let hit = off + pos;
                hits.push(start + hit);
                off = hit + 1;
            } else {
                break;
            }
        }
    }
    hits
}

fn collect_ascii_params(
    pe: &PeImage,
    names: &[&str],
    name_field_offset: u64,
    params_targets: &mut HashSet<u64>,
) -> Result<Vec<(usize, Vec<u64>)>> {
    let mut out = Vec::with_capacity(names.len());
    for (idx, &name) in names.iter().enumerate() {
        let mut needle = Vec::with_capacity(name.len() + 2);
        needle.push(0);
        needle.extend_from_slice(name.as_bytes());
        needle.push(0);

        let mut pvas = Vec::new();
        for foff in find_bytes_in_data_sections(pe, &needle) {
            let Some(str_va) = pe.file_to_va(foff + 1) else {
                continue;
            };
            for ptr_foff in find_bytes_in_data_sections(pe, &str_va.to_le_bytes()) {
                if let Some(ptr_va) = pe.file_to_va(ptr_foff)
                    && let Some(params_va) = ptr_va.checked_sub(name_field_offset)
                {
                    pvas.push(params_va);
                    params_targets.insert(params_va);
                }
            }
        }
        if pvas.is_empty() {
            bail!("missing ASCII reflection params for anchor {name}");
        }
        out.push((idx, pvas));
    }
    Ok(out)
}

fn find_lea_rdx_sites(
    pe: &PeImage,
    text_start: usize,
    text_end: usize,
    targets: &HashSet<u64>,
) -> HashMap<u64, Vec<usize>> {
    let mut sites: HashMap<u64, Vec<usize>> = HashMap::new();
    let end = text_end.min(pe.data.len());
    let Some(last) = end.checked_sub(7) else {
        return sites;
    };
    if text_start > last {
        return sites;
    }
    for foff in text_start..=last {
        if pe.data[foff] == 0x48 && pe.data[foff + 1] == 0x8d && pe.data[foff + 2] == 0x15 {
            let Ok(bytes): Result<[u8; 4], _> = pe.data[foff + 3..foff + 7].try_into() else {
                continue;
            };
            let disp = i32::from_le_bytes(bytes);
            if let Some(instr_va) = pe.file_to_va(foff) {
                let target_va = instr_va.wrapping_add(7).wrapping_add(disp as i64 as u64);
                if targets.contains(&target_va) {
                    sites.entry(target_va).or_default().push(foff);
                }
            }
        }
    }
    sites
}

fn find_static_class_body_call(
    pe: &PeImage,
    start_foff: usize,
    text_end: usize,
    text_va_start: u64,
    text_va_end: u64,
) -> Option<(usize, u64)> {
    let limit = start_foff
        .saturating_add(0x80)
        .min(text_end)
        .min(pe.data.len());
    let last = limit.checked_sub(17)?;
    if start_foff > last {
        return None;
    }
    for j in start_foff..=last {
        // Match `call rel32; mov rax, [rip+disp32]; add rsp, imm8; ret`.
        if pe.data[j] == 0xe8
            && pe.data.get(j + 5..j + 8) == Some(&[0x48, 0x8b, 0x05][..])
            && pe.data.get(j + 12..j + 15) == Some(&[0x48, 0x83, 0xc4][..])
            && pe.data.get(j + 16) == Some(&0xc3)
        {
            let disp = i32::from_le_bytes(pe.data[j + 1..j + 5].try_into().ok()?);
            let call_va = pe.file_to_va(j)?;
            let target = call_va.wrapping_add(5).wrapping_add(disp as i64 as u64);
            if (text_va_start..text_va_end).contains(&target) {
                return Some((j, target));
            }
        }
    }
    None
}

fn resolve_construct_helper(
    pe: &PeImage,
    anchor_params: &[(usize, Vec<u64>)],
    lea_sites: &HashMap<u64, Vec<usize>>,
    text_end: usize,
    text_va_start: u64,
    text_va_end: u64,
    label: &str,
) -> Result<u64> {
    let end_limit = text_end.min(pe.data.len());
    let mut sets = Vec::with_capacity(anchor_params.len());
    for (_idx, pvas) in anchor_params {
        let mut calls = HashSet::new();
        for &pva in pvas {
            let Some(sites) = lea_sites.get(&pva) else {
                continue;
            };
            for &lea_foff in sites {
                if lea_foff.checked_add(19).is_none_or(|end| end > end_limit) {
                    continue;
                }
                // Match `lea rdx, [params]; lea rcx, [singleton]; call Construct*`.
                if pe.data.get(lea_foff + 7..lea_foff + 10) == Some(&[0x48, 0x8d, 0x0d][..])
                    && pe.data[lea_foff + 14] == 0xe8
                    && let Ok(bytes) = <[u8; 4]>::try_from(&pe.data[lea_foff + 15..lea_foff + 19])
                    && let Some(call_va) = pe.file_to_va(lea_foff + 14)
                {
                    let target = call_va
                        .wrapping_add(5)
                        .wrapping_add(i32::from_le_bytes(bytes) as i64 as u64);
                    if (text_va_start..text_va_end).contains(&target) {
                        if pe.find_function_start_va(call_va).is_none() {
                            bail!(
                                "missing or invalid .pdata entry for {label} call site at 0x{call_va:x}"
                            );
                        }
                        calls.insert(target);
                    }
                }
            }
        }
        sets.push(calls);
    }
    intersect_unique(&sets, label)
}

fn intersect_unique(sets: &[HashSet<u64>], label: &str) -> Result<u64> {
    let Some((first, rest)) = sets.split_first() else {
        bail!("no anchor sets supplied for {label}");
    };
    if first.is_empty() || rest.iter().any(HashSet::is_empty) {
        bail!("empty candidate set while resolving {label}");
    }
    let mut common: Vec<u64> = first
        .iter()
        .copied()
        .filter(|va| rest.iter().all(|s| s.contains(va)))
        .collect();
    common.sort_unstable();
    if common.len() != 1 {
        let hex: Vec<String> = common.iter().map(|va| format!("0x{va:x}")).collect();
        bail!(
            "expected unique candidate for {label}, found {} ({})",
            common.len(),
            hex.join(", ")
        );
    }
    Ok(common[0])
}

fn find_preceding_lea_reg(
    pe: &PeImage,
    call_foff: usize,
    max_back: usize,
    reg_code: u8,
) -> Option<u64> {
    let limit = call_foff.min(pe.data.len());
    let last = limit.checked_sub(7)?;
    let min_off = call_foff.saturating_sub(max_back);
    if min_off > last {
        return None;
    }
    let expected_modrm = 0x05 | (reg_code << 3);
    for off in (min_off..=last).rev() {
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

struct StaticClassMeta {
    name: String,
    super_fn: Option<u64>,
}

fn inspect_get_private_static_class(
    pe: &PeImage,
    fn_va: u64,
    get_private_static_class_body_va: u64,
) -> Option<StaticClassMeta> {
    let f = pe.va_to_file(fn_va)?;
    let slice = pe.data.get(f..f + 0xe0)?;
    let mut call_off = None;
    for off in 0..slice.len().saturating_sub(5) {
        if slice[off] == 0xe8 {
            let disp = i32::from_le_bytes(slice[off + 1..off + 5].try_into().ok()?);
            let target = (fn_va + off as u64)
                .wrapping_add(5)
                .wrapping_add(disp as i64 as u64);
            if target == get_private_static_class_body_va {
                call_off = Some(off);
                break;
            }
        }
    }
    let call_off = call_off?;
    let pkg_va = find_preceding_lea_reg(pe, f + call_off, call_off, 1)?; // rcx
    let name_va = find_preceding_lea_reg(pe, f + call_off, call_off, 2)?; // rdx
    let _pkg = pe.read_utf16_va(pkg_va)?;
    let name = pe.read_utf16_va(name_va)?;

    // SuperStaticClass: `lea rax, [rip+disp]` followed by `mov [r11 - 0x18], rax` (`49 89 43 e8`)
    let super_fn = find_lea_rax_mov_r11(slice, call_off, fn_va, 0xe8);

    Some(StaticClassMeta { name, super_fn })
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

fn resolve_static_class_name(
    pe: &PeImage,
    fn_va: u64,
    get_private_static_class_body_va: u64,
) -> Option<String> {
    let resolved = unwrap_static_class_thunk(pe, fn_va);
    inspect_get_private_static_class(pe, resolved, get_private_static_class_body_va).map(|m| m.name)
}

fn parse_property_array(
    pe: &PeImage,
    prop_arr_va: u64,
    num_props: usize,
    fn_to_class: &HashMap<u64, String>,
    fn_to_struct: &HashMap<u64, String>,
    fn_to_enum: &HashMap<u64, String>,
    get_private_static_class_body_va: u64,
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
            get_private_static_class_body_va,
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
    fn_to_class: &HashMap<u64, String>,
    fn_to_struct: &HashMap<u64, String>,
    fn_to_enum: &HashMap<u64, String>,
    get_private_static_class_body_va: u64,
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

    let resolve_class = |va: u64| -> Option<String> {
        if va == 0 {
            return None;
        }
        let resolved = unwrap_static_class_thunk(pe, va);
        fn_to_class
            .get(&resolved)
            .or_else(|| fn_to_class.get(&va))
            .cloned()
            .or_else(|| resolve_static_class_name(pe, resolved, get_private_static_class_body_va))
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
        }
        PropKind::Struct => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_struct);
        }
        PropKind::Byte => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_enum);
        }
        PropKind::Enum => {
            target = pe.read_u64_va(p_va + 0x38).and_then(resolve_enum);
            inner = pop_property(
                pe,
                ptrs,
                cursor,
                fn_to_class,
                fn_to_struct,
                fn_to_enum,
                get_private_static_class_body_va,
            )
            .map(Box::new);
        }
        PropKind::Array | PropKind::Set | PropKind::Optional | PropKind::AnsiStr => {
            inner = pop_property(
                pe,
                ptrs,
                cursor,
                fn_to_class,
                fn_to_struct,
                fn_to_enum,
                get_private_static_class_body_va,
            )
            .map(Box::new);
        }
        PropKind::Map => {
            // Map pops Key first, then Value? Wait: ConstructFProperties pops two elements!
            // In MainGameDirector DrinkDeckOptionMap: [7]=Value(Struct), [8]=Underlying(Byte), [9]=Key(Enum), [10]=Map.
            // Popping backwards from [10]: first pop consumes [9]+[8] (Key), second pop consumes [7] (Value)!
            key = pop_property(
                pe,
                ptrs,
                cursor,
                fn_to_class,
                fn_to_struct,
                fn_to_enum,
                get_private_static_class_body_va,
            )
            .map(Box::new);
            inner = pop_property(
                pe,
                ptrs,
                cursor,
                fn_to_class,
                fn_to_struct,
                fn_to_enum,
                get_private_static_class_body_va,
            )
            .map(Box::new);
        }
        _ => {}
    }

    Some(PropSchema {
        name,
        kind,
        array_dim,
        is_editor_only: (property_flags & CPF_EDITOR_ONLY) != 0,
        target,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn intersect_unique_accepts_singleton_and_rejects_empty_or_ambiguous() {
        let a = HashSet::from([0x100u64, 0x200]);
        let b = HashSet::from([0x200u64, 0x300]);
        assert_eq!(
            intersect_unique(&[a.clone(), b], "singleton").unwrap(),
            0x200
        );

        let empty: HashSet<u64> = HashSet::new();
        assert!(intersect_unique(&[a.clone(), empty], "empty").is_err());

        let ambig_b = HashSet::from([0x100u64, 0x200, 0x300]);
        assert!(intersect_unique(&[a, ambig_b], "ambiguous").is_err());
    }

    #[test]
    fn resolves_reflection_targets_dynamically_from_shipping_exe() {
        let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
            "../../bin/PUKEY_GODDESS_SHOT_TRICK/PUKEY_GODDESS_SHOT_TRICK/Binaries/Win64/PUKEY_GODDESS_SHOT_TRICK-Win64-Shipping.exe",
        );
        if !exe.exists() {
            return;
        }
        let pe = PeImage::load(&exe).expect("load Shipping.exe");
        let (text_start, text_end, text_va_start, text_va_end) =
            pe.section_bounds(".text").expect("valid .text bounds");
        let targets =
            resolve_reflection_targets(&pe, text_start, text_end, text_va_start, text_va_end)
                .expect("resolve dynamic reflection targets");

        assert!(
            (text_va_start..text_va_end).contains(&targets.get_private_static_class_body),
            "GetPrivateStaticClassBody out of .text"
        );
        assert!(
            (text_va_start..text_va_end).contains(&targets.construct_uclass),
            "ConstructUClass out of .text"
        );
        assert!(
            (text_va_start..text_va_end).contains(&targets.construct_uenum),
            "ConstructUEnum out of .text"
        );
        assert!(
            (text_va_start..text_va_end).contains(&targets.construct_uscript_struct),
            "ConstructUScriptStruct out of .text"
        );
        let unique = HashSet::from([
            targets.get_private_static_class_body,
            targets.construct_uclass,
            targets.construct_uenum,
            targets.construct_uscript_struct,
        ]);
        assert_eq!(unique.len(), 4, "expected 4 distinct reflection helpers");
        eprintln!(
            "Resolved Ver.1.0.2 reflection helpers: body=0x{:x}, uclass=0x{:x}, uenum=0x{:x}, ustruct=0x{:x}",
            targets.get_private_static_class_body,
            targets.construct_uclass,
            targets.construct_uenum,
            targets.construct_uscript_struct
        );

        let schema = extract_schema_from_image(&pe).expect("extract full reflection schema");
        let skill_cls = schema
            .classes
            .get("BCS_SkillItemDataAsset")
            .expect("missing BCS_SkillItemDataAsset in schema");
        let rank_mode_prop = skill_cls
            .properties
            .iter()
            .find(|p| p.name == "RankRequiredAlcoholMode")
            .expect("missing RankRequiredAlcoholMode property");
        assert_eq!(
            rank_mode_prop.target.as_deref(),
            Some("EBCS_RankRequiredAlcoholMode")
        );
    }

    struct SyntheticSection<'a> {
        name: [u8; 8],
        vaddr: u32,
        vsize: u32,
        raddr: u32,
        rsize: u32,
        bytes: &'a [u8],
    }

    fn build_synthetic_pe32p(
        exc_rva: u32,
        exc_size: u32,
        sections: &[SyntheticSection<'_>],
        total_len: usize,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; total_len];
        buf[0..2].copy_from_slice(b"MZ");
        let pe_off = 0x80usize;
        buf[0x3c..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
        buf[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        buf[pe_off + 6..pe_off + 8].copy_from_slice(&(sections.len() as u16).to_le_bytes());
        let opt_size = 0xf0u16;
        buf[pe_off + 20..pe_off + 22].copy_from_slice(&opt_size.to_le_bytes());
        let opt_off = pe_off + 24;
        buf[opt_off..opt_off + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        buf[opt_off + 24..opt_off + 32].copy_from_slice(&0x1_4000_0000u64.to_le_bytes());
        buf[opt_off + 108..opt_off + 112].copy_from_slice(&16u32.to_le_bytes());
        buf[opt_off + 136..opt_off + 140].copy_from_slice(&exc_rva.to_le_bytes());
        buf[opt_off + 140..opt_off + 144].copy_from_slice(&exc_size.to_le_bytes());

        let sec_off = opt_off + usize::from(opt_size);
        for (i, sec) in sections.iter().enumerate() {
            let hdr = &mut buf[sec_off + i * 40..sec_off + (i + 1) * 40];
            hdr[0..8].copy_from_slice(&sec.name);
            hdr[8..12].copy_from_slice(&sec.vsize.to_le_bytes());
            hdr[12..16].copy_from_slice(&sec.vaddr.to_le_bytes());
            hdr[16..20].copy_from_slice(&sec.rsize.to_le_bytes());
            hdr[20..24].copy_from_slice(&sec.raddr.to_le_bytes());
            let rstart = sec.raddr as usize;
            let copy_len = sec.bytes.len().min(total_len.saturating_sub(rstart));
            buf[rstart..rstart + copy_len].copy_from_slice(&sec.bytes[..copy_len]);
        }
        buf
    }

    fn write_runtime_fn(buf: &mut Vec<u8>, begin: u32, end: u32, unwind: u32) {
        buf.extend_from_slice(&begin.to_le_bytes());
        buf.extend_from_slice(&end.to_le_bytes());
        buf.extend_from_slice(&unwind.to_le_bytes());
    }

    #[test]
    fn exception_dir_uses_data_directory_and_validates_unwind_chains() {
        let base = 0x1_4000_0000u64;
        // Build .rdata (0x200 bytes at file 0xe00..0x1000) followed immediately by .extra
        // at file 0x1000..0x1100 to test section-boundary containment.
        // RVA 0x3000: primary normal (version=1, flags=0, codes=0)
        // RVA 0x3010: chained with odd count_of_codes=3 -> chain at +12 -> (0x1000, 0x1050, 0x3000)
        // RVA 0x3030: cycle node A -> chain to B at 0x3050 (entry 0x1200..0x1220)
        // RVA 0x3050: cycle node B -> chain back to A at 0x3030 (entry 0x1220..0x1240)
        // RVA 0x3070: invalid next_begin >= next_end
        // RVA 0x3090: unmapped unwind_rva (0x999990)
        // RVA 0x3100..: 9-hop chain (> MAX_UNWIND_HOPS = 8)
        // RVA 0x31b0: version 0 header
        // RVA 0x31c0: CHAININFO | EHANDLER mutually-exclusive flags
        // RVA 0x31d0: unknown flag bit (0x08)
        // RVA 0x31f8: CHAININFO whose 12-byte chained record spills across .rdata into .extra
        let mut rdata = vec![0u8; 0x200];
        // Normal @ 0x3000 (off 0)
        rdata[0..4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
        // Chained odd count_of_codes=3 @ 0x3010 (off 0x10): flags=4 -> (4<<3)|1 = 0x21
        rdata[0x10..0x14].copy_from_slice(&[0x21, 0x04, 0x03, 0x00]);
        // codes: 3 * 2 = 6 bytes + 2 align = 8 bytes -> chain at 0x10 + 4 + 8 = 0x1c
        rdata[0x1c..0x20].copy_from_slice(&0x1000u32.to_le_bytes());
        rdata[0x20..0x24].copy_from_slice(&0x1050u32.to_le_bytes());
        rdata[0x24..0x28].copy_from_slice(&0x3000u32.to_le_bytes());
        // Cycle A @ 0x3030 (off 0x30) -> B (0x1220..0x1240, 0x3050)
        rdata[0x30..0x34].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
        rdata[0x34..0x38].copy_from_slice(&0x1220u32.to_le_bytes());
        rdata[0x38..0x3c].copy_from_slice(&0x1240u32.to_le_bytes());
        rdata[0x3c..0x40].copy_from_slice(&0x3050u32.to_le_bytes());
        // Cycle B @ 0x3050 (off 0x50) -> A (0x1200..0x1220, 0x3030)
        rdata[0x50..0x54].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
        rdata[0x54..0x58].copy_from_slice(&0x1200u32.to_le_bytes());
        rdata[0x58..0x5c].copy_from_slice(&0x1220u32.to_le_bytes());
        rdata[0x5c..0x60].copy_from_slice(&0x3030u32.to_le_bytes());
        // Invalid next_begin >= next_end @ 0x3070 (off 0x70)
        rdata[0x70..0x74].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
        rdata[0x74..0x78].copy_from_slice(&0x1300u32.to_le_bytes());
        rdata[0x78..0x7c].copy_from_slice(&0x1300u32.to_le_bytes());
        rdata[0x7c..0x80].copy_from_slice(&0x3000u32.to_le_bytes());
        // Chained to unmapped unwind_rva @ 0x3090 (off 0x90)
        rdata[0x90..0x94].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
        rdata[0x94..0x98].copy_from_slice(&0x1400u32.to_le_bytes());
        rdata[0x98..0x9c].copy_from_slice(&0x1410u32.to_le_bytes());
        rdata[0x9c..0xa0].copy_from_slice(&0x99_9990u32.to_le_bytes());
        // 9-hop chain starting at off 0x100 (RVA 0x3100): nodes 0..=8 chained, node 9 normal.
        for hop in 0..=9u32 {
            let off = 0x100 + (hop as usize) * 0x10;
            if hop < 9 {
                let next_unwind = 0x3100 + (hop + 1) * 0x10;
                rdata[off..off + 4].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
                rdata[off + 4..off + 8].copy_from_slice(&(0x1500 + hop * 0x10).to_le_bytes());
                rdata[off + 8..off + 12]
                    .copy_from_slice(&(0x1500 + hop * 0x10 + 0x10).to_le_bytes());
                rdata[off + 12..off + 16].copy_from_slice(&next_unwind.to_le_bytes());
            } else {
                rdata[off..off + 4].copy_from_slice(&[0x01, 0x00, 0x00, 0x00]);
            }
        }
        // Version 0 @ 0x31b0 (off 0x1b0)
        rdata[0x1b0..0x1b4].copy_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        // CHAININFO | EHANDLER @ 0x31c0 (off 0x1c0): ((0x04 | 0x01) << 3) | 1 = 0x29
        rdata[0x1c0..0x1c4].copy_from_slice(&[0x29, 0x00, 0x00, 0x00]);
        rdata[0x1c4..0x1c8].copy_from_slice(&0x1000u32.to_le_bytes());
        rdata[0x1c8..0x1cc].copy_from_slice(&0x1050u32.to_le_bytes());
        rdata[0x1cc..0x1d0].copy_from_slice(&0x3000u32.to_le_bytes());
        // Unknown flag bit (0x08 << 3) | 1 = 0x41 @ 0x31d0 (off 0x1d0)
        rdata[0x1d0..0x1d4].copy_from_slice(&[0x41, 0x00, 0x00, 0x00]);
        // Cross-section chain @ 0x31f8 (off 0x1f8): 4-byte header + next_begin in .rdata,
        // while next_end and next_unwind sit across section end in adjacent .extra.
        rdata[0x1f8..0x1fc].copy_from_slice(&[0x21, 0x00, 0x00, 0x00]);
        rdata[0x1fc..0x200].copy_from_slice(&0x1000u32.to_le_bytes());

        let mut extra = vec![0u8; 0x100];
        extra[0..4].copy_from_slice(&0x1050u32.to_le_bytes());
        extra[4..8].copy_from_slice(&0x3000u32.to_le_bytes());

        // 11 .pdata entries (sorted by begin), PLUS 36 bytes (3 zero entries) of trailing padding!
        let mut pdata = Vec::new();
        write_runtime_fn(&mut pdata, 0x1000, 0x1050, 0x3000); // normal
        write_runtime_fn(&mut pdata, 0x1100, 0x1150, 0x3010); // odd chain -> 0x1000
        write_runtime_fn(&mut pdata, 0x1200, 0x1220, 0x3030); // cycle
        write_runtime_fn(&mut pdata, 0x1300, 0x1350, 0x3070); // bad next_begin >= next_end
        write_runtime_fn(&mut pdata, 0x1400, 0x1450, 0x3090); // unmapped next unwind
        write_runtime_fn(&mut pdata, 0x1500, 0x1550, 0x3100); // 9-hop chain (> 8)
        write_runtime_fn(&mut pdata, 0x1600, 0x1650, 0x31b0); // version 0
        write_runtime_fn(&mut pdata, 0x1700, 0x1750, 0x31c0); // CHAININFO | EHANDLER
        write_runtime_fn(&mut pdata, 0x1800, 0x1850, 0x31d0); // unknown flag bit
        write_runtime_fn(&mut pdata, 0x1900, 0x1950, 0x31f8); // cross-section chain
        write_runtime_fn(&mut pdata, 0x1a00, 0x1a50, 0x3000); // last valid entry before 3-entry zero pad
        let dir_size = pdata.len() as u32;
        pdata.extend_from_slice(&[0u8; 36]); // 3 zero entries of trailing padding in raw .pdata

        let text = vec![0xc3u8; 0x800];
        let raw = build_synthetic_pe32p(
            0x2000,
            dir_size,
            &[
                SyntheticSection {
                    name: *b".text\0\0\0",
                    vaddr: 0x1000,
                    vsize: 0x800,
                    raddr: 0x400,
                    rsize: 0x800,
                    bytes: &text,
                },
                SyntheticSection {
                    name: *b".pdata\0\0",
                    vaddr: 0x2000,
                    vsize: pdata.len() as u32,
                    raddr: 0xc00,
                    rsize: pdata.len() as u32,
                    bytes: &pdata,
                },
                SyntheticSection {
                    name: *b".rdata\0\0",
                    vaddr: 0x3000,
                    vsize: rdata.len() as u32,
                    raddr: 0xe00,
                    rsize: rdata.len() as u32,
                    bytes: &rdata,
                },
                SyntheticSection {
                    name: *b".extra\0\0",
                    vaddr: 0x4000,
                    vsize: extra.len() as u32,
                    raddr: 0x1000,
                    rsize: extra.len() as u32,
                    bytes: &extra,
                },
            ],
            0x1100,
        );
        let pe = PeImage::from_bytes(raw.clone()).expect("load synthetic PE");

        // Last entry before 3-entry trailing zero padding resolves cleanly via binary search.
        assert_eq!(
            pe.find_function_start_va(base + 0x1a20),
            Some(base + 0x1a00)
        );
        // Odd count_of_codes=3 chain follows aligned chained entry to primary function.
        assert_eq!(
            pe.find_function_start_va(base + 0x1110),
            Some(base + 0x1000)
        );
        // Malformed chain/header cases fail closed with None.
        assert_eq!(pe.find_function_start_va(base + 0x1210), None);
        assert_eq!(pe.find_function_start_va(base + 0x1310), None);
        assert_eq!(pe.find_function_start_va(base + 0x1410), None);
        assert_eq!(pe.find_function_start_va(base + 0x1510), None);
        assert_eq!(pe.find_function_start_va(base + 0x1610), None); // version 0
        assert_eq!(pe.find_function_start_va(base + 0x1710), None); // CHAININFO | EHANDLER
        assert_eq!(pe.find_function_start_va(base + 0x1810), None); // unknown flag bit
        assert_eq!(pe.find_function_start_va(base + 0x1910), None); // cross-section chain

        // Truncated code array & truncated EHANDLER RVA at final 4 bytes of section fail closed.
        for bad_hdr in [[0x01u8, 0x04, 0x01, 0x00], [0x09u8, 0x00, 0x00, 0x00]] {
            let mut single_pdata = Vec::new();
            write_runtime_fn(&mut single_pdata, 0x1000, 0x1050, 0x3000);
            let mut extra_tail = vec![0u8; 16];
            extra_tail[0..4].copy_from_slice(&0x1000u32.to_le_bytes());
            let trunc_unwind_raw = build_synthetic_pe32p(
                0x2000,
                12,
                &[
                    SyntheticSection {
                        name: *b".pdata\0\0",
                        vaddr: 0x2000,
                        vsize: 12,
                        raddr: 0x400,
                        rsize: 12,
                        bytes: &single_pdata,
                    },
                    SyntheticSection {
                        name: *b".rdata\0\0",
                        vaddr: 0x3000,
                        vsize: 4,
                        raddr: 0x500,
                        rsize: 4,
                        bytes: &bad_hdr,
                    },
                    SyntheticSection {
                        name: *b".extra\0\0",
                        vaddr: 0x4000,
                        vsize: 16,
                        raddr: 0x504,
                        rsize: 16,
                        bytes: &extra_tail,
                    },
                ],
                0x520,
            );
            let pe_trunc_u = PeImage::from_bytes(trunc_unwind_raw).expect("truncated unwind PE");
            assert_eq!(pe_trunc_u.find_function_start_va(base + 0x1010), None);
        }

        // Overlapping RVA sections: header and body must come from the same pinned section.
        let mut overlap_pdata = Vec::new();
        write_runtime_fn(&mut overlap_pdata, 0x1000, 0x1050, 0x3000);
        let overlap_raw = build_synthetic_pe32p(
            0x2000,
            12,
            &[
                SyntheticSection {
                    name: *b".pdata\0\0",
                    vaddr: 0x2000,
                    vsize: 12,
                    raddr: 0x400,
                    rsize: 12,
                    bytes: &overlap_pdata,
                },
                SyntheticSection {
                    name: *b".rdata\0\0",
                    vaddr: 0x3000,
                    vsize: 4,
                    raddr: 0x500,
                    rsize: 4,
                    bytes: &[0x01, 0x04, 0x01, 0x00],
                },
                SyntheticSection {
                    name: *b".ovlp\0\0\0",
                    vaddr: 0x3000,
                    vsize: 8,
                    raddr: 0x600,
                    rsize: 8,
                    bytes: &[0u8; 8],
                },
            ],
            0x620,
        );
        let pe_overlap = PeImage::from_bytes(overlap_raw).expect("overlapping RVA PE");
        assert_eq!(pe_overlap.find_function_start_va(base + 0x1010), None);

        // Missing/invalid DataDirectory[3] sizes fail closed (do not fall back to raw .pdata).
        let no_dir_raw = build_synthetic_pe32p(
            0,
            0,
            &[SyntheticSection {
                name: *b".pdata\0\0",
                vaddr: 0x2000,
                vsize: pdata.len() as u32,
                raddr: 0xc00,
                rsize: pdata.len() as u32,
                bytes: &pdata,
            }],
            0x1000,
        );
        let pe_no_dir = PeImage::from_bytes(no_dir_raw).expect("PE without exc dir");
        assert_eq!(pe_no_dir.find_function_start_va(base + 0x1010), None);

        let bad_mod_raw = build_synthetic_pe32p(
            0x2000,
            dir_size + 4,
            &[SyntheticSection {
                name: *b".pdata\0\0",
                vaddr: 0x2000,
                vsize: pdata.len() as u32,
                raddr: 0xc00,
                rsize: pdata.len() as u32,
                bytes: &pdata,
            }],
            0x1000,
        );
        let pe_bad_mod = PeImage::from_bytes(bad_mod_raw).expect("PE with unaligned exc size");
        assert_eq!(pe_bad_mod.find_function_start_va(base + 0x1010), None);

        let bad_bounds_raw = build_synthetic_pe32p(
            0x2000,
            (pdata.len() as u32) + 12,
            &[SyntheticSection {
                name: *b".pdata\0\0",
                vaddr: 0x2000,
                vsize: pdata.len() as u32,
                raddr: 0xc00,
                rsize: pdata.len() as u32,
                bytes: &pdata,
            }],
            0x1000,
        );
        let pe_bad_bounds =
            PeImage::from_bytes(bad_bounds_raw).expect("PE with overflowing exc size");
        assert_eq!(pe_bad_bounds.find_function_start_va(base + 0x1010), None);
    }

    #[test]
    fn section_bounds_and_scan_edges_handle_truncation_and_exact_tail_patterns() {
        // Truncated .text section rejects via section_bounds instead of slicing out of bounds.
        let trunc_raw = build_synthetic_pe32p(
            0,
            0,
            &[SyntheticSection {
                name: *b".text\0\0\0",
                vaddr: 0x1000,
                vsize: 0x200,
                raddr: 0x400,
                rsize: 0x200,
                bytes: &[],
            }],
            0x500,
        );
        let pe_trunc = PeImage::from_bytes(trunc_raw).expect("PE with truncated .text");
        assert!(pe_trunc.section_bounds(".text").is_err());

        // Exact-length scans at section end:
        // 1) 7-byte `lea rdx, [rip + disp32]` at text_end - 7
        let mut text = vec![0x90u8; 7];
        text[0..3].copy_from_slice(&[0x48, 0x8d, 0x15]);
        text[3..7].copy_from_slice(&0x100i32.to_le_bytes());
        let raw_7 = build_synthetic_pe32p(
            0,
            0,
            &[SyntheticSection {
                name: *b".text\0\0\0",
                vaddr: 0x1000,
                vsize: 7,
                raddr: 0x400,
                rsize: 7,
                bytes: &text,
            }],
            0x407,
        );
        let pe_7 = PeImage::from_bytes(raw_7).expect("7-byte .text PE");
        let (ts, te, _, _) = pe_7.section_bounds(".text").unwrap();
        let target_va = 0x1_4000_1000u64 + 7 + 0x100;
        let lea_sites = find_lea_rdx_sites(&pe_7, ts, te, &HashSet::from([target_va]));
        assert_eq!(
            lea_sites.get(&target_va).map(Vec::as_slice),
            Some(&[0x400][..])
        );
        assert_eq!(find_preceding_lea_reg(&pe_7, 0x407, 16, 2), Some(target_va));

        // 2) Exact 17-byte GetPrivateStaticClassBody call pattern at text_end - 17
        let mut text17 = vec![0u8; 0x20];
        let pat_off = 0x20 - 17;
        // call rel32 pointing back to 0x1_4000_1000
        let call_va = 0x1_4000_1000u64 + pat_off as u64;
        let disp = (0x1_4000_1000i64 - (call_va + 5) as i64) as i32;
        text17[pat_off] = 0xe8;
        text17[pat_off + 1..pat_off + 5].copy_from_slice(&disp.to_le_bytes());
        text17[pat_off + 5..pat_off + 8].copy_from_slice(&[0x48, 0x8b, 0x05]);
        text17[pat_off + 12..pat_off + 15].copy_from_slice(&[0x48, 0x83, 0xc4]);
        text17[pat_off + 16] = 0xc3;
        let raw_17 = build_synthetic_pe32p(
            0,
            0,
            &[SyntheticSection {
                name: *b".text\0\0\0",
                vaddr: 0x1000,
                vsize: 0x20,
                raddr: 0x400,
                rsize: 0x20,
                bytes: &text17,
            }],
            0x420,
        );
        let pe_17 = PeImage::from_bytes(raw_17).expect("17-byte tail .text PE");
        let (_, te17, tvs17, tve17) = pe_17.section_bounds(".text").unwrap();
        assert_eq!(
            find_static_class_body_call(&pe_17, 0x400 + pat_off, te17, tvs17, tve17),
            Some((0x400 + pat_off, 0x1_4000_1000))
        );

        // 3) resolve_construct_helper returns Err (does not panic) when .pdata entry is missing
        let mut text19 = vec![0u8; 0x30];
        // Stub target at offset 0x20 (`ret`)
        text19[0x20] = 0xc3;
        // 19-byte sequence at offset 0: lea rdx, lea rcx, call 0x1_4000_1020
        text19[0..3].copy_from_slice(&[0x48, 0x8d, 0x15]);
        text19[7..10].copy_from_slice(&[0x48, 0x8d, 0x0d]);
        text19[14] = 0xe8;
        let call19_disp = (0x20i32) - (14 + 5);
        text19[15..19].copy_from_slice(&call19_disp.to_le_bytes());
        let raw_19 = build_synthetic_pe32p(
            0,
            0,
            &[SyntheticSection {
                name: *b".text\0\0\0",
                vaddr: 0x1000,
                vsize: 0x30,
                raddr: 0x400,
                rsize: 0x30,
                bytes: &text19,
            }],
            0x430,
        );
        let pe_19 = PeImage::from_bytes(raw_19).expect("19-byte construct .text PE");
        let (_, te19, tvs19, tve19) = pe_19.section_bounds(".text").unwrap();
        let params_va = 0x1_4000_1000u64 + 7;
        let mut sites19 = HashMap::new();
        sites19.insert(params_va, vec![0x400usize]);
        let err = resolve_construct_helper(
            &pe_19,
            &[(0, vec![params_va])],
            &sites19,
            te19,
            tvs19,
            tve19,
            "TestHelper",
        )
        .unwrap_err();
        assert!(err.to_string().contains("missing or invalid .pdata entry"));
    }
}
