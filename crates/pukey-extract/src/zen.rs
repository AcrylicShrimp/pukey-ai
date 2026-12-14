use crate::iostore::{
    GlobalScriptObjects, IoStoreArchive, parse_fname_batch, read_fstring, read_i32, read_u32,
    read_u64,
};
use crate::pe_reflection::{PropKind, PropSchema, ReflectionSchema};
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct ZenExport {
    pub object_name: String,
    pub outer_index: u64,
    pub class_index: u64,
    pub super_index: u64,
    pub cooked_serial_offset: usize,
    pub cooked_serial_size: usize,
}

#[derive(Debug)]
pub struct ZenPackage {
    pub name: String,
    pub header_size: usize,
    pub names: Vec<String>,
    pub imported_package_names: Vec<String>,
    pub imports: Vec<u64>,
    pub exports: Vec<ZenExport>,
    pub data: Vec<u8>,
}

pub struct BlueprintCache {
    chains: HashMap<String, Option<Vec<PropSchema>>>,
}

impl BlueprintCache {
    pub fn new() -> Self {
        Self {
            chains: HashMap::new(),
        }
    }

    pub fn get_or_load(
        &mut self,
        game_pkg_path: &str,
        archive: &mut IoStoreArchive,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Option<Vec<PropSchema>> {
        if let Some(cached) = self.chains.get(game_pkg_path) {
            return cached.clone();
        }
        // Insert placeholder to break cycles
        self.chains.insert(game_pkg_path.to_string(), None);

        let uasset_path = game_path_to_utoc(game_pkg_path)?;
        let raw = archive.read_asset(&uasset_path).ok()?;
        let pkg = ZenPackage::parse(raw).ok()?;
        let chain = pkg.extract_bpgc_chain(self, archive, schema, globals);
        self.chains.insert(game_pkg_path.to_string(), chain.clone());
        chain
    }
}

fn game_path_to_utoc(pkg_path: &str) -> Option<String> {
    let clean = pkg_path.split('#').next().unwrap_or(pkg_path);
    let rest = clean.strip_prefix("/Game/")?;
    Some(format!("PUKEY_GODDESS_SHOT_TRICK/Content/{rest}.uasset"))
}

impl ZenPackage {
    pub fn parse(data: Vec<u8>) -> Result<Self> {
        if data.len() < 0x40 {
            bail!("zen package too small: {}", data.len());
        }
        let mut pos = 0;
        let has_ver = read_u32(&data, &mut pos)?;
        if has_ver != 0 {
            bail!("unexpected Zen versioning info flag: {has_ver}");
        }
        let header_size = read_u32(&data, &mut pos)? as usize;
        let pkg_name_idx = read_u32(&data, &mut pos)?;
        let _pkg_name_num = read_u32(&data, &mut pos)?;
        let _pkg_flags = read_u32(&data, &mut pos)?;
        let _cooked_hdr_size = read_u32(&data, &mut pos)?;
        let _imp_pub_hash_off = read_u32(&data, &mut pos)? as usize;
        let import_map_off = read_u32(&data, &mut pos)? as usize;
        let export_map_off = read_u32(&data, &mut pos)? as usize;
        let export_bundle_entries_off = read_u32(&data, &mut pos)? as usize;
        let _dep_hdr_off = read_u32(&data, &mut pos)? as usize;
        let _dep_entries_off = read_u32(&data, &mut pos)? as usize;
        let imported_pkg_names_off = read_u32(&data, &mut pos)? as usize;
        let _unk34 = read_u32(&data, &mut pos)?;
        let _unk38 = read_u32(&data, &mut pos)?;

        let (names, _) = parse_fname_batch(&data, 0x3c)?;
        let name = names
            .get((pkg_name_idx & 0x3FFF_FFFF) as usize)
            .cloned()
            .unwrap_or_default();

        let num_imports = (export_map_off - import_map_off) / 8;
        let mut imports = Vec::with_capacity(num_imports);
        let mut p = import_map_off;
        for _ in 0..num_imports {
            imports.push(read_u64(&data, &mut p)?);
        }

        let num_exports = (export_bundle_entries_off - export_map_off) / 72;
        let mut exports = Vec::with_capacity(num_exports);
        let mut ep = export_map_off;
        for _ in 0..num_exports {
            let cooked_serial_offset = read_u64(&data, &mut ep)? as usize;
            let cooked_serial_size = read_u64(&data, &mut ep)? as usize;
            let obj_name_idx = read_u32(&data, &mut ep)?;
            let obj_name_num = read_u32(&data, &mut ep)?;
            let outer_index = read_u64(&data, &mut ep)?;
            let class_index = read_u64(&data, &mut ep)?;
            let super_index = read_u64(&data, &mut ep)?;
            let _template_index = read_u64(&data, &mut ep)?;
            let _pub_hash = read_u64(&data, &mut ep)?;
            let _object_flags = read_u32(&data, &mut ep)?;
            let _filter_pad = read_u32(&data, &mut ep)?;
            let base = names
                .get((obj_name_idx & 0x3FFF_FFFF) as usize)
                .cloned()
                .unwrap_or_else(|| format!("?{obj_name_idx}"));
            let object_name = if obj_name_num > 0 {
                format!("{base}_{}", obj_name_num - 1)
            } else {
                base
            };
            exports.push(ZenExport {
                object_name,
                outer_index,
                class_index,
                super_index,
                cooked_serial_offset,
                cooked_serial_size,
            });
        }

        let (imported_package_names, _) = if imported_pkg_names_off < header_size {
            parse_fname_batch(&data, imported_pkg_names_off)?
        } else {
            (Vec::new(), imported_pkg_names_off)
        };

        Ok(Self {
            name,
            header_size,
            names,
            imported_package_names,
            imports,
            exports,
            data,
        })
    }

    pub fn resolve_index(&self, pkg_obj_idx: u64, globals: &GlobalScriptObjects) -> String {
        if pkg_obj_idx == u64::MAX {
            return "null".to_string();
        }
        let kind = pkg_obj_idx >> 62;
        match kind {
            0 => {
                let idx = (pkg_obj_idx & 0xFFFF_FFFF) as usize;
                self.exports
                    .get(idx)
                    .map(|e| format!("export:{}", e.object_name))
                    .unwrap_or_else(|| format!("export:{idx}"))
            }
            1 => globals
                .resolve_path(pkg_obj_idx)
                .unwrap_or_else(|| format!("script:0x{pkg_obj_idx:x}")),
            2 => {
                let pkg_idx = ((pkg_obj_idx >> 32) & 0x3FFF_FFFF) as usize;
                let hash_idx = (pkg_obj_idx & 0xFFFF_FFFF) as usize;
                let pkg = self
                    .imported_package_names
                    .get(pkg_idx)
                    .map(String::as_str)
                    .unwrap_or("?");
                format!("{pkg}#{hash_idx}")
            }
            _ => "null".to_string(),
        }
    }

    pub fn resolve_signed_ref(&self, idx: i32, globals: &GlobalScriptObjects) -> String {
        if idx == 0 {
            "null".to_string()
        } else if idx > 0 {
            let eidx = (idx - 1) as usize;
            self.exports
                .get(eidx)
                .map(|e| format!("export:{}", e.object_name))
                .unwrap_or_else(|| format!("export:{eidx}"))
        } else {
            let iidx = (-idx - 1) as usize;
            self.imports
                .get(iidx)
                .map(|&v| self.resolve_index(v, globals))
                .unwrap_or_else(|| format!("import:{iidx}"))
        }
    }

    pub fn resolve_class_name(
        &self,
        pkg_obj_idx: u64,
        globals: &GlobalScriptObjects,
    ) -> Option<String> {
        let kind = pkg_obj_idx >> 62;
        match kind {
            1 => globals.resolve_name(pkg_obj_idx).map(str::to_string),
            0 => {
                let idx = (pkg_obj_idx & 0xFFFF_FFFF) as usize;
                self.exports.get(idx).map(|e| e.object_name.clone())
            }
            _ => None,
        }
    }

    pub fn read_fname_at(&self, pos: &mut usize) -> Result<String> {
        let idx = read_u32(&self.data, pos)?;
        let num = read_u32(&self.data, pos)?;
        let base = self
            .names
            .get((idx & 0x3FFF_FFFF) as usize)
            .cloned()
            .unwrap_or_else(|| format!("?{idx}"));
        if num > 0 {
            Ok(format!("{base}_{}", num - 1))
        } else {
            Ok(base)
        }
    }

    fn extract_bpgc_chain(
        &self,
        bp_cache: &mut BlueprintCache,
        archive: &mut IoStoreArchive,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Option<Vec<PropSchema>> {
        let bpgc_exp = self.exports.iter().find(|e| {
            self.resolve_class_name(e.class_index, globals)
                .is_some_and(|c| c == "BlueprintGeneratedClass")
        })?;
        let start = self.header_size + bpgc_exp.cooked_serial_offset;
        let end = start + bpgc_exp.cooked_serial_size;
        let mut pos = start;

        let bpgc_schema = collect_class_properties(schema, "BlueprintGeneratedClass")?;
        let _ = self
            .decode_unversioned_object(&bpgc_schema, &mut pos, end, schema, globals)
            .ok()?;

        // UStruct::Serialize: SuperStruct (i32), Children (TArray<i32>), ChildProperties (TArray<FField>)
        let super_ref = read_i32(&self.data, &mut pos).ok()?;
        let num_children = read_i32(&self.data, &mut pos).ok()?;
        if num_children < 0 || pos + (num_children as usize) * 4 > end {
            return None;
        }
        pos += (num_children as usize) * 4;
        let num_props = read_i32(&self.data, &mut pos).ok()?;
        if !(0..=1024).contains(&num_props) {
            return None;
        }
        let mut props = Vec::with_capacity(num_props as usize);
        for _ in 0..num_props {
            let p = self.read_ffield_property(&mut pos, end, globals).ok()?;
            if !p.is_editor_only {
                props.push(p);
            }
        }

        // Append parent class chain (Derived BEFORE Base!)
        let parent_chain = if super_ref < 0 {
            let imp_val = *self.imports.get((-super_ref - 1) as usize)?;
            if (imp_val >> 62) == 1 {
                let cname = globals.resolve_name(imp_val)?;
                collect_class_properties(schema, cname)?
            } else if (imp_val >> 62) == 2 {
                let pkg = self.resolve_index(imp_val, globals);
                bp_cache.get_or_load(&pkg, archive, schema, globals)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        props.extend(parent_chain);
        Some(props)
    }

    fn read_ffield_property(
        &self,
        pos: &mut usize,
        end: usize,
        globals: &GlobalScriptObjects,
    ) -> Result<PropSchema> {
        let type_name = self.read_fname_at(pos)?;
        let name = self.read_fname_at(pos)?;
        let _obj_flags = read_u32(&self.data, pos)?;
        let _elem_size = read_i32(&self.data, pos)?;
        let property_flags = read_u64(&self.data, pos)?;
        let array_dim = u16::from_le_bytes(self.take(pos, 2, end)?);
        let _rep_notify = self.read_fname_at(pos)?;
        let _rep_cond = self.take::<1>(pos, 1, end)?[0];

        let mut target = None;
        let mut meta_class = None;
        let mut inner = None;
        let mut key = None;

        let kind = match type_name.as_str() {
            "BoolProperty" => {
                // FBoolProperty::Serialize writes 6 bytes: FieldSize, ByteOffset, ByteMask, FieldMask, BoolSize, bIsNativeBool.
                let _ = self.take::<6>(pos, 6, end)?;
                PropKind::Bool
            }
            "ByteProperty" => {
                let enum_ref = read_i32(&self.data, pos)?;
                if enum_ref != 0 {
                    let s = self.resolve_signed_ref(enum_ref, globals);
                    target = Some(s.rsplit('.').next().unwrap_or(&s).to_string());
                }
                PropKind::Byte
            }
            "Int8Property" => PropKind::Int8,
            "Int16Property" => PropKind::Int16,
            "IntProperty" => PropKind::Int,
            "Int64Property" => PropKind::Int64,
            "UInt16Property" => PropKind::UInt16,
            "UInt32Property" => PropKind::UInt32,
            "UInt64Property" => PropKind::UInt64,
            "FloatProperty" => PropKind::Float,
            "DoubleProperty" => PropKind::Double,
            "NameProperty" => PropKind::Name,
            "StrProperty" => PropKind::Str,
            "TextProperty" => PropKind::Text,
            "DelegateProperty" => {
                let _sig = read_i32(&self.data, pos)?;
                PropKind::Delegate
            }
            "MulticastInlineDelegateProperty" => {
                let _sig = read_i32(&self.data, pos)?;
                PropKind::MulticastInlineDelegate
            }
            "MulticastSparseDelegateProperty" => {
                let _sig = read_i32(&self.data, pos)?;
                PropKind::MulticastSparseDelegate
            }
            "ObjectProperty" | "WeakObjectProperty" | "LazyObjectProperty"
            | "SoftObjectProperty" | "InterfaceProperty" => {
                let cls_ref = read_i32(&self.data, pos)?;
                if cls_ref != 0 {
                    let s = self.resolve_signed_ref(cls_ref, globals);
                    target = Some(s.rsplit('.').next().unwrap_or(&s).to_string());
                }
                match type_name.as_str() {
                    "SoftObjectProperty" => PropKind::SoftObject,
                    "WeakObjectProperty" => PropKind::WeakObject,
                    "LazyObjectProperty" => PropKind::LazyObject,
                    "InterfaceProperty" => PropKind::Interface,
                    _ => PropKind::Object,
                }
            }
            "ClassProperty" | "SoftClassProperty" => {
                let cls_ref = read_i32(&self.data, pos)?;
                let meta_ref = read_i32(&self.data, pos)?;
                if cls_ref != 0 {
                    let s = self.resolve_signed_ref(cls_ref, globals);
                    target = Some(s.rsplit('.').next().unwrap_or(&s).to_string());
                }
                if meta_ref != 0 {
                    let s = self.resolve_signed_ref(meta_ref, globals);
                    meta_class = Some(s.rsplit('.').next().unwrap_or(&s).to_string());
                }
                if type_name == "SoftClassProperty" {
                    PropKind::SoftClass
                } else {
                    PropKind::Class
                }
            }
            "StructProperty" => {
                let st_ref = read_i32(&self.data, pos)?;
                if st_ref != 0 {
                    let s = self.resolve_signed_ref(st_ref, globals);
                    target = Some(s.rsplit('.').next().unwrap_or(&s).to_string());
                }
                PropKind::Struct
            }
            "EnumProperty" => {
                let enum_ref = read_i32(&self.data, pos)?;
                if enum_ref != 0 {
                    let s = self.resolve_signed_ref(enum_ref, globals);
                    target = Some(s.rsplit('.').next().unwrap_or(&s).to_string());
                }
                // Next is UnderlyingProp FField (or FName("None") if null)
                let peek_type = self.peek_fname(pos)?;
                if peek_type == "None" {
                    let _ = self.read_fname_at(pos)?;
                } else {
                    inner = Some(Box::new(self.read_ffield_property(pos, end, globals)?));
                }
                PropKind::Enum
            }
            "ArrayProperty" => {
                let peek_type = self.peek_fname(pos)?;
                if peek_type == "None" {
                    let _ = self.read_fname_at(pos)?;
                } else {
                    inner = Some(Box::new(self.read_ffield_property(pos, end, globals)?));
                }
                PropKind::Array
            }
            "SetProperty" => {
                let peek_type = self.peek_fname(pos)?;
                if peek_type == "None" {
                    let _ = self.read_fname_at(pos)?;
                } else {
                    inner = Some(Box::new(self.read_ffield_property(pos, end, globals)?));
                }
                PropKind::Set
            }
            "MapProperty" => {
                let pk = self.peek_fname(pos)?;
                if pk == "None" {
                    let _ = self.read_fname_at(pos)?;
                } else {
                    key = Some(Box::new(self.read_ffield_property(pos, end, globals)?));
                }
                let pv = self.peek_fname(pos)?;
                if pv == "None" {
                    let _ = self.read_fname_at(pos)?;
                } else {
                    inner = Some(Box::new(self.read_ffield_property(pos, end, globals)?));
                }
                PropKind::Map
            }
            other => bail!("unsupported BPGC FField type: {other}"),
        };

        Ok(PropSchema {
            name,
            kind,
            offset: 0,
            array_dim: array_dim.max(1),
            property_flags,
            is_editor_only: (property_flags & 0x0000_0008_0000_0000) != 0,
            is_transient: (property_flags & 0x0000_0000_0000_2000) != 0,
            target,
            meta_class,
            inner,
            key,
        })
    }

    fn peek_fname(&self, pos: &usize) -> Result<String> {
        let mut tmp = *pos;
        self.read_fname_at(&mut tmp)
    }

    pub fn decode_package(
        &self,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
        bp_cache: &mut BlueprintCache,
        archive: &mut IoStoreArchive,
    ) -> Result<Value> {
        // Pre-compute this package's own BPGC chain if it defines one
        let local_bpgc_chain = self.extract_bpgc_chain(bp_cache, archive, schema, globals);
        let local_bpgc_name = self.exports.iter().find_map(|e| {
            let cname = self.resolve_class_name(e.class_index, globals)?;
            (cname == "BlueprintGeneratedClass").then(|| e.object_name.clone())
        });

        let mut exports_json = Vec::new();
        for exp in &self.exports {
            let class_name = self
                .resolve_class_name(exp.class_index, globals)
                .unwrap_or_else(|| self.resolve_index(exp.class_index, globals));
            let start = self.header_size + exp.cooked_serial_offset;
            let end = start + exp.cooked_serial_size;
            let mut pos = start;

            let mut props = Map::new();
            let mut extra = Map::new();
            let mut decode_error: Option<String> = None;

            if class_name == "Function" {
                extra.insert("type".into(), Value::String("UFunction".into()));
                extra.insert("raw_size".into(), json!(exp.cooked_serial_size));
                if let Ok(script) = self.decode_ufunction(start, end, globals) {
                    extra.insert("script".into(), script);
                }
            } else if class_name == "BlueprintGeneratedClass" {
                if let Some(chain) = collect_class_properties(schema, "BlueprintGeneratedClass") {
                    let _ = self.decode_unversioned_object(&chain, &mut pos, end, schema, globals);
                }
                extra.insert(
                    "bpgc_super".into(),
                    Value::String(self.resolve_index(exp.super_index, globals)),
                );
                if let Some(ref c) = local_bpgc_chain {
                    let own_names: Vec<&str> = c.iter().take(16).map(|p| p.name.as_str()).collect();
                    extra.insert("top_props".into(), json!(own_names));
                }
            } else if let Some(chain) = collect_class_properties(schema, &class_name) {
                match self.decode_unversioned_object(&chain, &mut pos, end, schema, globals) {
                    Ok(m) => props = m,
                    Err(e) => decode_error = Some(format!("{e:#}")),
                }

                if decode_error.is_none() && class_name == "DataTable" {
                    let row_struct_name = props
                        .get("RowStruct")
                        .and_then(|v| v.as_str())
                        .map(|s| s.rsplit('.').next().unwrap_or(s).to_string());
                    if let Some(rs_name) = row_struct_name {
                        match self.decode_datatable_rows(&rs_name, &mut pos, end, schema, globals) {
                            Ok(rows) => {
                                extra.insert("rows".into(), rows);
                            }
                            Err(e) => decode_error = Some(format!("datatable rows: {e:#}")),
                        }
                    }
                }
            } else if local_bpgc_name.as_deref() == Some(class_name.as_str())
                || (exp.class_index >> 62) == 2
                || exp.class_index == 0
            {
                let chain_opt = if local_bpgc_name.as_deref() == Some(class_name.as_str())
                    || exp.class_index == 0
                {
                    local_bpgc_chain.clone()
                } else {
                    bp_cache.get_or_load(&class_name, archive, schema, globals)
                };

                if let Some(chain) = chain_opt {
                    match self.decode_unversioned_object(&chain, &mut pos, end, schema, globals) {
                        Ok(m) => props = m,
                        Err(e) => decode_error = Some(format!("bp instance: {e:#}")),
                    }
                }
            }

            let mut entry = Map::new();
            entry.insert("name".into(), Value::String(exp.object_name.clone()));
            entry.insert("class".into(), Value::String(class_name));
            entry.insert(
                "outer".into(),
                Value::String(self.resolve_index(exp.outer_index, globals)),
            );
            entry.insert("bytes_consumed".into(), json!(pos.saturating_sub(start)));
            entry.insert("bytes_total".into(), json!(exp.cooked_serial_size));
            entry.insert("properties".into(), Value::Object(props));
            if !extra.is_empty() {
                entry.insert("extra".into(), Value::Object(extra));
            }
            if let Some(err) = decode_error {
                entry.insert("decode_error".into(), Value::String(err));
            }
            exports_json.push(Value::Object(entry));
        }

        Ok(json!({
            "package": self.name,
            "exports": exports_json,
        }))
    }

    fn decode_datatable_rows(
        &self,
        row_struct_name: &str,
        pos: &mut usize,
        end: usize,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Result<Value> {
        let props = collect_struct_properties(schema, row_struct_name)
            .with_context(|| format!("missing RowStruct schema: {row_struct_name}"))?;
        if *pos + 4 > end {
            return Ok(Value::Object(Map::new()));
        }
        let num_rows = read_i32(&self.data, pos)?;
        if !(0..=100_000).contains(&num_rows) {
            bail!("invalid DataTable row count {num_rows} at {}", *pos - 4);
        }
        let mut rows = Map::new();
        for _ in 0..num_rows {
            let key = self.read_fname_at(pos)?;
            let row = self.decode_unversioned_struct(&props, pos, end, schema, globals)?;
            rows.insert(key, Value::Object(row));
        }
        Ok(Value::Object(rows))
    }

    fn decode_unversioned_object(
        &self,
        props: &[PropSchema],
        pos: &mut usize,
        end: usize,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Result<Map<String, Value>> {
        let map = self.decode_unversioned_struct(props, pos, end, schema, globals)?;
        if *pos + 4 <= end {
            let has_guid = read_i32(&self.data, pos)?;
            if has_guid != 0 && *pos + 16 <= end {
                *pos += 16;
            }
        }
        Ok(map)
    }

    fn decode_unversioned_struct(
        &self,
        props: &[PropSchema],
        pos: &mut usize,
        end: usize,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Result<Map<String, Value>> {
        #[derive(Debug, Clone, Copy)]
        struct Frag {
            skip: usize,
            has_zeroes: bool,
            value_num: usize,
        }

        let mut frags = Vec::new();
        let mut zero_mask_bits = 0usize;
        loop {
            if *pos + 2 > end {
                bail!(
                    "unexpected EOF reading FUnversionedHeader fragment at {}",
                    *pos
                );
            }
            let raw = u16::from_le_bytes([self.data[*pos], self.data[*pos + 1]]);
            *pos += 2;
            let skip = (raw & 0x7f) as usize;
            let has_zeroes = (raw & 0x80) != 0;
            let is_last = (raw & 0x100) != 0;
            let value_num = (raw >> 9) as usize;
            if has_zeroes {
                zero_mask_bits += value_num;
            }
            frags.push(Frag {
                skip,
                has_zeroes,
                value_num,
            });
            if is_last {
                break;
            }
        }

        let zero_mask_bytes = if zero_mask_bits == 0 {
            0
        } else if zero_mask_bits <= 8 {
            1
        } else if zero_mask_bits <= 16 {
            2
        } else {
            zero_mask_bits.div_ceil(32) * 4
        };
        if *pos + zero_mask_bytes > end {
            bail!("unexpected EOF reading FUnversionedHeader zero mask");
        }
        let zero_mask = &self.data[*pos..*pos + zero_mask_bytes];
        *pos += zero_mask_bytes;

        let mut out = Map::new();
        let mut slot_idx = 0usize;
        let mut zero_bit_idx = 0usize;

        for frag in frags {
            slot_idx += frag.skip;
            for _ in 0..frag.value_num {
                let is_zero = if frag.has_zeroes {
                    let bit = (zero_mask[zero_bit_idx / 8] >> (zero_bit_idx % 8)) & 1;
                    zero_bit_idx += 1;
                    bit != 0
                } else {
                    false
                };

                let prop = props.get(slot_idx).with_context(|| {
                    format!(
                        "unversioned slot {slot_idx} out of bounds (schema has {} props)",
                        props.len()
                    )
                })?;

                let val = if is_zero {
                    zero_value(prop, schema)
                } else {
                    self.read_prop_value(prop, pos, end, schema, globals)
                        .with_context(|| {
                            format!("reading property {} ({:?})", prop.name, prop.kind)
                        })?
                };
                out.insert(prop.name.clone(), val);
                slot_idx += 1;
            }
        }

        Ok(out)
    }

    fn read_prop_value(
        &self,
        prop: &PropSchema,
        pos: &mut usize,
        end: usize,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Result<Value> {
        if prop.array_dim > 1 {
            let mut arr = Vec::with_capacity(prop.array_dim as usize);
            let mut single = prop.clone();
            single.array_dim = 1;
            for _ in 0..prop.array_dim {
                arr.push(self.read_prop_value(&single, pos, end, schema, globals)?);
            }
            return Ok(Value::Array(arr));
        }

        match prop.kind {
            PropKind::Bool => {
                if *pos >= end {
                    bail!("EOF reading bool");
                }
                let b = self.data[*pos] != 0;
                *pos += 1;
                Ok(Value::Bool(b))
            }
            PropKind::Byte => {
                if *pos >= end {
                    bail!("EOF reading byte");
                }
                let v = self.data[*pos];
                *pos += 1;
                if let Some(enum_name) = prop.target.as_deref()
                    && let Some(es) = schema.enums.get(enum_name)
                    && let Some(found) = es.enumerators.iter().find(|e| e.value == v as i64)
                {
                    return Ok(Value::String(found.name.clone()));
                }
                Ok(json!(v))
            }
            PropKind::Int8 => {
                if *pos >= end {
                    bail!("EOF reading i8");
                }
                let v = self.data[*pos] as i8;
                *pos += 1;
                Ok(json!(v))
            }
            PropKind::Int16 => {
                let v = i16::from_le_bytes(self.take(pos, 2, end)?);
                Ok(json!(v))
            }
            PropKind::UInt16 => {
                let v = u16::from_le_bytes(self.take(pos, 2, end)?);
                Ok(json!(v))
            }
            PropKind::Int => {
                let v = read_i32(&self.data, pos)?;
                Ok(json!(v))
            }
            PropKind::UInt32 => {
                let v = read_u32(&self.data, pos)?;
                Ok(json!(v))
            }
            PropKind::Int64 => {
                let v = i64::from_le_bytes(self.take(pos, 8, end)?);
                Ok(json!(v))
            }
            PropKind::UInt64 => {
                let v = read_u64(&self.data, pos)?;
                Ok(json!(v))
            }
            PropKind::Float => {
                let v = f32::from_le_bytes(self.take(pos, 4, end)?);
                Ok(json!(v))
            }
            PropKind::Double => {
                let v = f64::from_le_bytes(self.take(pos, 8, end)?);
                Ok(json!(v))
            }
            PropKind::Name => Ok(Value::String(self.read_fname_at(pos)?)),
            PropKind::Str | PropKind::Utf8Str | PropKind::AnsiStr => {
                Ok(Value::String(read_fstring(&self.data, pos)?))
            }
            PropKind::Text => self.read_ftext(pos, end),
            PropKind::Object
            | PropKind::Class
            | PropKind::Interface
            | PropKind::WeakObject
            | PropKind::LazyObject => {
                let idx = read_i32(&self.data, pos)?;
                Ok(Value::String(self.resolve_signed_ref(idx, globals)))
            }
            PropKind::SoftObject | PropKind::SoftClass => {
                let pkg = self.read_fname_at(pos)?;
                let asset = self.read_fname_at(pos)?;
                let sub = read_fstring(&self.data, pos)?;
                if pkg == "None" || pkg.is_empty() {
                    Ok(Value::Null)
                } else if sub.is_empty() {
                    Ok(Value::String(format!("{pkg}.{asset}")))
                } else {
                    Ok(Value::String(format!("{pkg}.{asset}:{sub}")))
                }
            }
            PropKind::Enum => {
                let underlying_kind = prop
                    .inner
                    .as_ref()
                    .map(|p| p.kind)
                    .unwrap_or(PropKind::Byte);
                let val: i64 = match underlying_kind {
                    PropKind::Byte => self.take::<1>(pos, 1, end)?[0] as i64,
                    PropKind::Int8 => self.take::<1>(pos, 1, end)?[0] as i8 as i64,
                    PropKind::Int16 => i16::from_le_bytes(self.take(pos, 2, end)?) as i64,
                    PropKind::UInt16 => u16::from_le_bytes(self.take(pos, 2, end)?) as i64,
                    PropKind::Int => read_i32(&self.data, pos)? as i64,
                    PropKind::UInt32 => read_u32(&self.data, pos)? as i64,
                    PropKind::Int64 => i64::from_le_bytes(self.take(pos, 8, end)?),
                    _ => self.take::<1>(pos, 1, end)?[0] as i64,
                };
                if let Some(enum_name) = prop.target.as_deref()
                    && let Some(es) = schema.enums.get(enum_name)
                    && let Some(found) = es.enumerators.iter().find(|e| e.value == val)
                {
                    return Ok(Value::String(found.name.clone()));
                }
                Ok(json!(val))
            }
            PropKind::Array => {
                let inner = prop.inner.as_ref().context("array missing inner schema")?;
                let count = read_i32(&self.data, pos)?;
                if !(0..=100_000).contains(&count) {
                    bail!("invalid array count {count}");
                }
                let mut arr = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    arr.push(self.read_container_elem_value(inner, pos, end, schema, globals)?);
                }
                Ok(Value::Array(arr))
            }
            PropKind::Set => {
                let inner = prop.inner.as_ref().context("set missing inner schema")?;
                let num_remove = read_i32(&self.data, pos)?;
                for _ in 0..num_remove.max(0) {
                    let _ = self.read_container_elem_value(inner, pos, end, schema, globals)?;
                }
                let count = read_i32(&self.data, pos)?;
                if !(0..=100_000).contains(&count) {
                    bail!("invalid set count {count}");
                }
                let mut arr = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    arr.push(self.read_container_elem_value(inner, pos, end, schema, globals)?);
                }
                Ok(Value::Array(arr))
            }
            PropKind::Map => {
                let key_p = prop.key.as_ref().context("map missing key schema")?;
                let val_p = prop.inner.as_ref().context("map missing value schema")?;
                let num_keys_to_remove = read_i32(&self.data, pos)?;
                for _ in 0..num_keys_to_remove.max(0) {
                    let _ = self.read_container_elem_value(key_p, pos, end, schema, globals)?;
                }
                let count = read_i32(&self.data, pos)?;
                if !(0..=100_000).contains(&count) {
                    bail!("invalid map count {count}");
                }
                let mut pairs = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    let k = self.read_container_elem_value(key_p, pos, end, schema, globals)?;
                    let v = self.read_container_elem_value(val_p, pos, end, schema, globals)?;
                    pairs.push(json!({ "key": k, "value": v }));
                }
                Ok(Value::Array(pairs))
            }
            PropKind::Struct => {
                let sname = prop.target.as_deref().unwrap_or("UnknownStruct");
                self.read_struct_value(sname, pos, end, schema, globals)
            }
            PropKind::Delegate => {
                let obj = read_i32(&self.data, pos)?;
                let func = self.read_fname_at(pos)?;
                Ok(json!({
                    "object": self.resolve_signed_ref(obj, globals),
                    "function": func,
                }))
            }
            PropKind::MulticastInlineDelegate | PropKind::MulticastSparseDelegate => {
                let count = read_i32(&self.data, pos)?;
                if !(0..=10_000).contains(&count) {
                    bail!("invalid multicast delegate count {count}");
                }
                let mut list = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    let obj = read_i32(&self.data, pos)?;
                    let func = self.read_fname_at(pos)?;
                    list.push(json!({
                        "object": self.resolve_signed_ref(obj, globals),
                        "function": func,
                    }));
                }
                Ok(Value::Array(list))
            }
            PropKind::Optional => {
                let inner = prop
                    .inner
                    .as_ref()
                    .context("optional missing inner schema")?;
                let is_set = self.take::<1>(pos, 1, end)?[0] != 0;
                if is_set {
                    self.read_prop_value(inner, pos, end, schema, globals)
                } else {
                    Ok(Value::Null)
                }
            }
            PropKind::FieldPath => {
                let cnt = read_i32(&self.data, pos)?;
                let mut segs = Vec::new();
                for _ in 0..cnt.max(0) {
                    segs.push(self.read_fname_at(pos)?);
                }
                let owner = read_i32(&self.data, pos)?;
                Ok(json!({ "path": segs, "owner": self.resolve_signed_ref(owner, globals) }))
            }
            other => bail!("unsupported property kind {other:?}"),
        }
    }

    fn read_container_elem_value(
        &self,
        prop: &PropSchema,
        pos: &mut usize,
        end: usize,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Result<Value> {
        if prop.kind == PropKind::Enum {
            return Ok(Value::String(self.read_fname_at(pos)?));
        }
        self.read_prop_value(prop, pos, end, schema, globals)
    }

    fn read_struct_value(
        &self,
        sname: &str,
        pos: &mut usize,
        end: usize,
        schema: &ReflectionSchema,
        globals: &GlobalScriptObjects,
    ) -> Result<Value> {
        match sname {
            "Vector" | "Rotator" => {
                let x = f64::from_le_bytes(self.take(pos, 8, end)?);
                let y = f64::from_le_bytes(self.take(pos, 8, end)?);
                let z = f64::from_le_bytes(self.take(pos, 8, end)?);
                return Ok(json!([x, y, z]));
            }
            "Vector2D" | "DeprecateSlateVector2D" => {
                let x = f64::from_le_bytes(self.take(pos, 8, end)?);
                let y = f64::from_le_bytes(self.take(pos, 8, end)?);
                return Ok(json!([x, y]));
            }
            "LinearColor" => {
                let r = f32::from_le_bytes(self.take(pos, 4, end)?);
                let g = f32::from_le_bytes(self.take(pos, 4, end)?);
                let b = f32::from_le_bytes(self.take(pos, 4, end)?);
                let a = f32::from_le_bytes(self.take(pos, 4, end)?);
                return Ok(json!([r, g, b, a]));
            }
            "Color" => {
                let b = self.take::<4>(pos, 4, end)?;
                return Ok(json!([b[2], b[1], b[0], b[3]]));
            }
            "IntPoint" => {
                let x = read_i32(&self.data, pos)?;
                let y = read_i32(&self.data, pos)?;
                return Ok(json!([x, y]));
            }
            "Guid" => {
                let a = read_u32(&self.data, pos)?;
                let b = read_u32(&self.data, pos)?;
                let c = read_u32(&self.data, pos)?;
                let d = read_u32(&self.data, pos)?;
                return Ok(Value::String(format!("{a:08x}-{b:08x}-{c:08x}-{d:08x}")));
            }
            "SoftObjectPath" | "SoftClassPath" => {
                let pkg = self.read_fname_at(pos)?;
                let asset = self.read_fname_at(pos)?;
                let sub = read_fstring(&self.data, pos)?;
                return Ok(Value::String(if sub.is_empty() {
                    format!("{pkg}.{asset}")
                } else {
                    format!("{pkg}.{asset}:{sub}")
                }));
            }
            "GameplayTagContainer" => {
                let count = read_i32(&self.data, pos)?;
                if !(0..=10_000).contains(&count) {
                    bail!("invalid GameplayTagContainer count {count}");
                }
                let mut tags = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    tags.push(Value::String(self.read_fname_at(pos)?));
                }
                return Ok(Value::Array(tags));
            }
            "InstancedStruct" => {
                let _version = self.take::<1>(pos, 1, end)?[0];
                let struct_idx = read_i32(&self.data, pos)?;
                if struct_idx == 0 {
                    return Ok(Value::Null);
                }
                let struct_ref = self.resolve_signed_ref(struct_idx, globals);
                let serial_size = read_u32(&self.data, pos)? as usize;
                let target_end = (*pos + serial_size).min(end);
                let struct_name = struct_ref.rsplit('.').next().unwrap_or(&struct_ref);
                let val = self.read_struct_value(struct_name, pos, target_end, schema, globals)?;
                *pos = target_end;
                return Ok(json!({ "_struct": struct_name, "data": val }));
            }
            _ => {}
        }

        let props = collect_struct_properties(schema, sname)
            .with_context(|| format!("missing struct schema: {sname}"))?;
        let map = self.decode_unversioned_struct(&props, pos, end, schema, globals)?;
        Ok(Value::Object(map))
    }

    fn read_ftext(&self, pos: &mut usize, end: usize) -> Result<Value> {
        let _flags = read_u32(&self.data, pos)?;
        if *pos >= end {
            bail!("EOF reading FText history type");
        }
        let hist_type = self.data[*pos] as i8;
        *pos += 1;
        match hist_type {
            -1 => {
                let has_culture = read_i32(&self.data, pos)?;
                let src = if has_culture != 0 {
                    read_fstring(&self.data, pos)?
                } else {
                    String::new()
                };
                Ok(json!({ "type": "none", "text": src }))
            }
            0 => {
                let ns = read_fstring(&self.data, pos)?;
                let key = read_fstring(&self.data, pos)?;
                let src = read_fstring(&self.data, pos)?;
                Ok(json!({ "type": "base", "namespace": ns, "key": key, "text": src }))
            }
            11 => {
                let table_id = self.read_fname_at(pos)?;
                let key = read_fstring(&self.data, pos)?;
                Ok(json!({ "type": "string_table", "table": table_id, "key": key }))
            }
            other => bail!("unsupported FText HistoryType {other}"),
        }
    }

    fn take<const N: usize>(&self, pos: &mut usize, count: usize, end: usize) -> Result<[u8; N]> {
        if *pos + count > end {
            bail!("unexpected EOF reading {count} bytes at {}", *pos);
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.data[*pos..*pos + count]);
        *pos += count;
        Ok(out)
    }

    fn decode_ufunction(
        &self,
        start: usize,
        end: usize,
        globals: &GlobalScriptObjects,
    ) -> Result<Value> {
        let mut pos = start;
        // UObject unversioned header (0x0104 + u32 0)
        let _hdr = u16::from_le_bytes(self.take(&mut pos, 2, end)?);
        let has_guid = read_i32(&self.data, &mut pos)?;
        if has_guid != 0 && pos + 16 <= end {
            pos += 16;
        }
        let super_ref = read_i32(&self.data, &mut pos)?;
        let num_children = read_i32(&self.data, &mut pos)?;
        if num_children > 0 && pos + (num_children as usize) * 4 <= end {
            pos += (num_children as usize) * 4;
        }
        let num_props = read_i32(&self.data, &mut pos)?;
        let mut locals = Vec::new();
        if (0..=512).contains(&num_props) {
            for _ in 0..num_props {
                let p = self.read_ffield_property(&mut pos, end, globals)?;
                locals.push(format!("{}: {:?}", p.name, p.kind));
            }
        }
        let bytecode_size = read_i32(&self.data, &mut pos)?;
        let storage_size = read_i32(&self.data, &mut pos)? as usize;
        if pos + storage_size > end {
            bail!("UFunction script storage out of bounds");
        }
        let script = &self.data[pos..pos + storage_size];
        let ops = disassemble_kismet(
            script,
            &self.names,
            &self.imports,
            &self.exports,
            &self.imported_package_names,
            globals,
        );
        Ok(json!({
            "super": self.resolve_signed_ref(super_ref, globals),
            "locals": locals,
            "bytecode_size": bytecode_size,
            "storage_size": storage_size,
            "ops": ops,
        }))
    }
}

fn disassemble_kismet(
    script: &[u8],
    names: &[String],
    imports: &[u64],
    exports: &[ZenExport],
    imported_pkg_names: &[String],
    globals: &GlobalScriptObjects,
) -> Vec<String> {
    struct Reader<'a> {
        buf: &'a [u8],
        pos: usize,
        names: &'a [String],
        imports: &'a [u64],
        exports: &'a [ZenExport],
        imported_pkg_names: &'a [String],
        globals: &'a GlobalScriptObjects,
    }
    impl<'a> Reader<'a> {
        fn u8(&mut self) -> Option<u8> {
            let v = *self.buf.get(self.pos)?;
            self.pos += 1;
            Some(v)
        }
        fn i32(&mut self) -> Option<i32> {
            let b = self.buf.get(self.pos..self.pos + 4)?;
            self.pos += 4;
            Some(i32::from_le_bytes(b.try_into().ok()?))
        }
        fn u32(&mut self) -> Option<u32> {
            let b = self.buf.get(self.pos..self.pos + 4)?;
            self.pos += 4;
            Some(u32::from_le_bytes(b.try_into().ok()?))
        }
        fn f32(&mut self) -> Option<f32> {
            let b = self.buf.get(self.pos..self.pos + 4)?;
            self.pos += 4;
            Some(f32::from_le_bytes(b.try_into().ok()?))
        }
        fn f64(&mut self) -> Option<f64> {
            let b = self.buf.get(self.pos..self.pos + 8)?;
            self.pos += 8;
            Some(f64::from_le_bytes(b.try_into().ok()?))
        }
        fn fname(&mut self) -> Option<String> {
            // In UE5 Zen Kismet bytecode, FScriptName/FName is serialized as 8 bytes (idx: u32, num: u32).
            let idx = self.u32()?;
            let num = self.u32()?;
            let base = self
                .names
                .get((idx & 0x3FFF_FFFF) as usize)
                .cloned()
                .unwrap_or_else(|| format!("?{idx}"));
            Some(if num > 0 {
                format!("{base}_{}", num - 1)
            } else {
                base
            })
        }
        fn pkg_ref(&mut self) -> Option<String> {
            // In Kismet bytecode, object pointers are serialized as 8-byte u64 PackageIndex (FPackageIndex as u64? Or i32?)
            // Remember ZenPackage::read_obj_ref in Kismet: in UE5 Zen, XFER_OBJECT_POINTER writes i32 PackageIndex (or u64)!
            // Look at BP_SkillEffect_SelectGlass_CheckGlassAlcohol [3]: `1c f2 ff ff ff 16` -> `1c` (EX_FinalFunction) + `f2 ff ff ff` (`i32 = -14` = 4 bytes!)!!
            let idx = self.i32()?;
            Some(if idx == 0 {
                "null".into()
            } else if idx > 0 {
                self.exports
                    .get((idx - 1) as usize)
                    .map(|e| e.object_name.clone())
                    .unwrap_or_else(|| format!("exp:{idx}"))
            } else {
                let iidx = (-idx - 1) as usize;
                match self.imports.get(iidx) {
                    Some(&v) => match v >> 62 {
                        1 => self
                            .globals
                            .resolve_path(v)
                            .unwrap_or_else(|| format!("script:0x{v:x}")),
                        2 => {
                            let pi = ((v >> 32) & 0x3FFF_FFFF) as usize;
                            self.imported_pkg_names
                                .get(pi)
                                .cloned()
                                .unwrap_or_else(|| format!("pkg:{pi}"))
                        }
                        _ => format!("imp:{idx}"),
                    },
                    None => format!("imp:{idx}"),
                }
            })
        }
        fn prop_ptr(&mut self) -> Option<String> {
            // XFER_PROP_POINTER: FFieldPath in UE5: num_segs (i32) + num_segs * FName (8 bytes? or 12?) + Owner (i32)
            let cnt = self.i32()?;
            if !(0..=16).contains(&cnt) {
                return Some(format!("prop_bad({cnt})"));
            }
            let mut segs = Vec::new();
            for _ in 0..cnt {
                let idx = self.u32()?;
                let num = self.u32()?;
                let base = self
                    .names
                    .get((idx & 0x3FFF_FFFF) as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("?{idx}"));
                segs.push(if num > 0 {
                    format!("{base}_{}", num - 1)
                } else {
                    base
                });
            }
            let _owner = self.i32()?;
            Some(segs.join("."))
        }
        fn expr(&mut self, out: &mut Vec<String>, depth: usize) -> Option<String> {
            if depth > 32 || self.pos >= self.buf.len() {
                return None;
            }
            let off = self.pos;
            let op = self.u8()?;
            let s = match op {
                0x00 => {
                    let p = self.prop_ptr()?;
                    format!("Local({p})")
                }
                0x01 => {
                    let p = self.prop_ptr()?;
                    format!("Self({p})")
                }
                0x02 => {
                    let p = self.prop_ptr()?;
                    format!("Default({p})")
                }
                0x04 => {
                    let v = self.expr(out, depth + 1)?;
                    format!("Return({v})")
                }
                0x06 => {
                    let tgt = self.u32()?;
                    format!("Jump(0x{tgt:x})")
                }
                0x07 => {
                    let tgt = self.u32()?;
                    let cond = self.expr(out, depth + 1)?;
                    format!("JumpIfNot(0x{tgt:x}, {cond})")
                }
                0x0b => "Nothing".into(),
                0x0f => {
                    let p = self.prop_ptr()?;
                    let lhs = self.expr(out, depth + 1)?;
                    let rhs = self.expr(out, depth + 1)?;
                    format!("Let({p}, {lhs} = {rhs})")
                }
                0x11 => format!("NothingInt32({})", self.i32()?),
                0x12 | 0x19 | 0x1a => {
                    let obj = self.expr(out, depth + 1)?;
                    let _skip = self.u32()?;
                    let _rval = self.prop_ptr()?;
                    let ctx = self.expr(out, depth + 1)?;
                    format!("Context({obj} -> {ctx})")
                }
                0x14 => {
                    let l = self.expr(out, depth + 1)?;
                    let r = self.expr(out, depth + 1)?;
                    format!("LetBool({l} = {r})")
                }
                0x16 => "EndParms".into(),
                0x17 => "Self".into(),
                0x18 => {
                    let skip = self.u32()?;
                    let e = self.expr(out, depth + 1)?;
                    format!("Skip(0x{skip:x}, {e})")
                }
                0x1b => {
                    let fn_name = self.fname()?;
                    let args = self.read_call_args(out, depth)?;
                    format!("VirtCall {fn_name}({args})")
                }
                0x1c => {
                    let fn_obj = self.pkg_ref()?;
                    let args = self.read_call_args(out, depth)?;
                    format!("FinalCall {fn_obj}({args})")
                }
                0x1d => format!("{}", self.i32()?),
                0x1e => format!("{:.4}", self.f32()?),
                0x1f => {
                    let mut bytes = Vec::new();
                    while let Some(c) = self.u8() {
                        if c == 0 {
                            break;
                        }
                        bytes.push(c);
                    }
                    format!("{:?}", String::from_utf8_lossy(&bytes))
                }
                0x20 => format!("Obj({})", self.pkg_ref()?),
                0x21 => format!("Name({})", self.fname()?),
                0x22 => format!(
                    "Rotator({:.2}, {:.2}, {:.2})",
                    self.f64()?,
                    self.f64()?,
                    self.f64()?
                ),
                0x23 => format!(
                    "Vector({:.2}, {:.2}, {:.2})",
                    self.f64()?,
                    self.f64()?,
                    self.f64()?
                ),
                0x24 => format!("Byte({})", self.u8()?),
                0x25 => "Zero".into(),
                0x26 => "One".into(),
                0x27 => "true".into(),
                0x28 => "false".into(),
                0x29 => {
                    let kind = self.u8()?;
                    match kind {
                        0 => "Text(Empty)".into(),
                        1 => {
                            let src = self.expr(out, depth + 1)?;
                            let ns = self.expr(out, depth + 1)?;
                            let k = self.expr(out, depth + 1)?;
                            format!("Text(Loc {ns}:{k} = {src})")
                        }
                        2 => format!("Text(Inv {})", self.expr(out, depth + 1)?),
                        3 => format!("Text(Lit {})", self.expr(out, depth + 1)?),
                        4 => {
                            let tbl = self.pkg_ref()?;
                            let tid = self.expr(out, depth + 1)?;
                            let k = self.expr(out, depth + 1)?;
                            format!("Text(Table {tbl} {tid} {k})")
                        }
                        _ => format!("Text(unk:{kind})"),
                    }
                }
                0x2a => "null".into(),
                0x2c => format!("Byte({})", self.u8()?),
                0x2e => {
                    let cls = self.pkg_ref()?;
                    let obj = self.expr(out, depth + 1)?;
                    format!("DynCast<{cls}>({obj})")
                }
                0x2f => {
                    let st = self.pkg_ref()?;
                    let _sz = self.i32()?;
                    let mut vals = Vec::new();
                    loop {
                        if self.buf.get(self.pos) == Some(&0x30) {
                            self.pos += 1;
                            break;
                        }
                        let v = self.expr(out, depth + 1)?;
                        vals.push(v);
                        if vals.len() > 32 {
                            break;
                        }
                    }
                    format!("Struct({st}: [{}])", vals.join(", "))
                }
                0x31 => {
                    let lhs = self.expr(out, depth + 1)?;
                    let mut vals = Vec::new();
                    loop {
                        if self.buf.get(self.pos) == Some(&0x32) {
                            self.pos += 1;
                            break;
                        }
                        vals.push(self.expr(out, depth + 1)?);
                        if vals.len() > 64 {
                            break;
                        }
                    }
                    format!("SetArray({lhs} = [{}])", vals.join(", "))
                }
                0x35 => format!(
                    "{}i64",
                    self.buf.get(self.pos..self.pos + 8).map(|b| {
                        self.pos += 8;
                        i64::from_le_bytes(b.try_into().unwrap())
                    })?
                ),
                0x36 => format!(
                    "{}u64",
                    self.buf.get(self.pos..self.pos + 8).map(|b| {
                        self.pos += 8;
                        u64::from_le_bytes(b.try_into().unwrap())
                    })?
                ),
                0x37 => format!("{:.4}", self.f64()?),
                0x38 => {
                    let kind = self.u8()?;
                    let e = self.expr(out, depth + 1)?;
                    format!("Cast({kind}, {e})")
                }
                0x42 => {
                    let p = self.prop_ptr()?;
                    let s = self.expr(out, depth + 1)?;
                    format!("StructMember({s}.{p})")
                }
                0x43 | 0x44 => {
                    let l = self.expr(out, depth + 1)?;
                    let r = self.expr(out, depth + 1)?;
                    format!("LetDelegate({l} = {r})")
                }
                0x45 => {
                    let fn_name = self.fname()?;
                    let args = self.read_call_args(out, depth)?;
                    format!("LocalVirtCall {fn_name}({args})")
                }
                0x46 => {
                    let fn_obj = self.pkg_ref()?;
                    let args = self.read_call_args(out, depth)?;
                    format!("LocalFinalCall {fn_obj}({args})")
                }
                0x48 => {
                    let p = self.prop_ptr()?;
                    format!("OutLocal({p})")
                }
                0x4b => format!("InstanceDelegate({})", self.fname()?),
                0x4c => format!("PushExecFlow(0x{:x})", self.u32()?),
                0x4d => "PopExecFlow".into(),
                0x4e => format!("ComputedJump({})", self.expr(out, depth + 1)?),
                0x4f => format!("PopExecFlowIfNot({})", self.expr(out, depth + 1)?),
                0x51 => format!("InterfaceContext({})", self.expr(out, depth + 1)?),
                0x52 | 0x54 | 0x55 => {
                    let cls = self.pkg_ref()?;
                    let e = self.expr(out, depth + 1)?;
                    format!("CastObj<{cls}>({e})")
                }
                0x53 => "EndOfScript".into(),
                0x5a => "WireTracepoint".into(),
                0x5b => format!("SkipOffsetConst(0x{:x})", self.u32()?),
                0x5c => {
                    let l = self.expr(out, depth + 1)?;
                    let r = self.expr(out, depth + 1)?;
                    format!("AddMulticastDelegate({l} += {r})")
                }
                0x5d => format!("ClearMulticastDelegate({})", self.expr(out, depth + 1)?),
                0x5e => "Tracepoint".into(),
                0x5f => {
                    let l = self.expr(out, depth + 1)?;
                    let r = self.expr(out, depth + 1)?;
                    format!("LetObj({l} = {r})")
                }
                0x60 => {
                    let l = self.expr(out, depth + 1)?;
                    let r = self.expr(out, depth + 1)?;
                    format!("LetWeakObjPtr({l} = {r})")
                }
                0x61 => {
                    let name = self.fname()?;
                    let o = self.expr(out, depth + 1)?;
                    let f = self.expr(out, depth + 1)?;
                    format!("BindDelegate({name}, {o}, {f})")
                }
                0x62 => {
                    let l = self.expr(out, depth + 1)?;
                    let r = self.expr(out, depth + 1)?;
                    format!("RemoveMulticastDelegate({l} -= {r})")
                }
                0x63 => {
                    let fn_obj = self.pkg_ref()?;
                    let target = self.expr(out, depth + 1)?;
                    let args = self.read_call_args(out, depth)?;
                    format!("CallMulticastDelegate({target}.{fn_obj}({args}))")
                }
                0x64 => {
                    let p = self.prop_ptr()?;
                    let e = self.expr(out, depth + 1)?;
                    format!("LetPersistentFrame({p} = {e})")
                }
                0x65 => {
                    let p = self.prop_ptr()?;
                    let _cnt = self.i32()?;
                    let mut vals = Vec::new();
                    loop {
                        if self.buf.get(self.pos) == Some(&0x66) {
                            self.pos += 1;
                            break;
                        }
                        vals.push(self.expr(out, depth + 1)?);
                        if vals.len() > 64 {
                            break;
                        }
                    }
                    format!("ArrayConst<{p}>([{}])", vals.join(", "))
                }
                0x67 => format!("SoftObj({})", self.expr(out, depth + 1)?),
                0x68 => {
                    let fn_obj = self.pkg_ref()?;
                    let args = self.read_call_args(out, depth)?;
                    format!("CallMath {fn_obj}({args})")
                }
                0x69 => {
                    let n = self.u8()? as u16 | ((self.u8()? as u16) << 8);
                    let _end_off = self.u32()?;
                    let idx_expr = self.expr(out, depth + 1)?;
                    let mut cases = Vec::new();
                    for _ in 0..n {
                        let k = self.expr(out, depth + 1)?;
                        let _next = self.u32()?;
                        let v = self.expr(out, depth + 1)?;
                        cases.push(format!("{k}=>{v}"));
                    }
                    let def = self.expr(out, depth + 1)?;
                    format!("Switch({idx_expr}: [{}], default=>{def})", cases.join(", "))
                }
                0x6b => {
                    let arr = self.expr(out, depth + 1)?;
                    let idx = self.expr(out, depth + 1)?;
                    format!("ArrayGet({arr}[{idx}])")
                }
                0x6d => format!("FieldPathConst({})", self.expr(out, depth + 1)?),
                other => {
                    // Stop cleanly if unknown opcode encountered so we don't desync silently
                    let rem = &self.buf[off..self.buf.len().min(off + 16)];
                    let hex: Vec<String> = rem.iter().map(|b| format!("{b:02x}")).collect();
                    self.pos = self.buf.len();
                    format!("OP_0x{other:02x} [{}]", hex.join(" "))
                }
            };
            if depth == 0 {
                out.push(format!("0x{off:04x}: {s}"));
            }
            Some(s)
        }
        fn read_call_args(&mut self, out: &mut Vec<String>, depth: usize) -> Option<String> {
            let mut args = Vec::new();
            loop {
                if self.buf.get(self.pos) == Some(&0x16) {
                    self.pos += 1;
                    break;
                }
                let a = self.expr(out, depth + 1)?;
                args.push(a);
                if args.len() > 32 {
                    break;
                }
            }
            Some(args.join(", "))
        }
    }

    let mut r = Reader {
        buf: script,
        pos: 0,
        names,
        imports,
        exports,
        imported_pkg_names,
        globals,
    };
    let mut out = Vec::new();
    while r.pos < r.buf.len() {
        if r.expr(&mut out, 0).is_none() {
            break;
        }
    }
    out
}

pub fn collect_class_properties(
    schema: &ReflectionSchema,
    class_name: &str,
) -> Option<Vec<PropSchema>> {
    let mut chain = Vec::new();
    let mut cur = Some(class_name.to_string());
    let mut visited = 0;
    while let Some(name) = cur {
        visited += 1;
        if visited > 64 {
            break;
        }
        if let Some(cls) = schema.classes.get(&name) {
            chain.push(cls);
            cur = cls.super_class.clone();
        } else {
            break;
        }
    }
    if chain.is_empty() {
        return None;
    }
    // UE5 FUnversionedStructSchema places most-derived class properties first, then superclasses.
    let mut props = Vec::new();
    for cls in chain {
        for p in &cls.properties {
            if !p.is_editor_only {
                props.push(p.clone());
            }
        }
    }
    Some(props)
}

pub fn collect_struct_properties(
    schema: &ReflectionSchema,
    struct_name: &str,
) -> Option<Vec<PropSchema>> {
    let mut chain = Vec::new();
    let mut cur = Some(struct_name.to_string());
    let mut visited = 0;
    while let Some(name) = cur {
        visited += 1;
        if visited > 32 {
            break;
        }
        if let Some(st) = schema.structs.get(&name) {
            chain.push(st);
            cur = st.super_struct.clone();
        } else {
            break;
        }
    }
    if chain.is_empty() {
        return None;
    }
    let mut props = Vec::new();
    for st in chain {
        for p in &st.properties {
            if !p.is_editor_only {
                props.push(p.clone());
            }
        }
    }
    Some(props)
}

fn zero_value(prop: &PropSchema, schema: &ReflectionSchema) -> Value {
    match prop.kind {
        PropKind::Bool => Value::Bool(false),
        PropKind::Enum => {
            if let Some(enum_name) = prop.target.as_deref()
                && let Some(es) = schema.enums.get(enum_name)
                && let Some(found) = es.enumerators.iter().find(|e| e.value == 0)
            {
                return Value::String(found.name.clone());
            }
            json!(0)
        }
        PropKind::Byte
        | PropKind::Int8
        | PropKind::Int16
        | PropKind::Int
        | PropKind::Int64
        | PropKind::UInt16
        | PropKind::UInt32
        | PropKind::UInt64 => json!(0),
        PropKind::Float | PropKind::Double => json!(0.0),
        PropKind::Str | PropKind::Utf8Str | PropKind::AnsiStr => Value::String(String::new()),
        PropKind::Name => Value::String("None".into()),
        PropKind::Array | PropKind::Set | PropKind::Map => Value::Array(Vec::new()),
        _ => Value::Null,
    }
}
