use anyhow::{Context, Result, bail};
use oozextract::Extractor;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ScriptObjectEntry {
    pub name: String,
    pub name_num: u32,
    pub outer_index: u64,
}

#[derive(Debug)]
pub struct GlobalScriptObjects {
    pub objects: HashMap<u64, ScriptObjectEntry>,
}

impl GlobalScriptObjects {
    pub fn load(global_ucas_path: &Path) -> Result<Self> {
        let data = std::fs::read(global_ucas_path)
            .with_context(|| format!("read {}", global_ucas_path.display()))?;
        let (names, mut pos) = parse_fname_batch(&data, 0)?;
        let num_objs = read_u32(&data, &mut pos)? as usize;
        let mut objects = HashMap::with_capacity(num_objs);
        for _ in 0..num_objs {
            let name_idx = read_u32(&data, &mut pos)?;
            let name_num = read_u32(&data, &mut pos)?;
            let _global_index = read_u64(&data, &mut pos)?;
            let outer_index = read_u64(&data, &mut pos)?;
            let _cdo_class_index = read_u64(&data, &mut pos)?;
            let idx = (name_idx & 0x3FFF_FFFF) as usize;
            let name = names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("?{name_idx}"));
            objects.insert(
                _global_index,
                ScriptObjectEntry {
                    name,
                    name_num,
                    outer_index,
                },
            );
        }
        Ok(Self { objects })
    }

    pub fn resolve_path(&self, mut global_index: u64) -> Option<String> {
        let mut parts = Vec::new();
        for _ in 0..16 {
            if global_index == u64::MAX {
                break;
            }
            let obj = self.objects.get(&global_index)?;
            let part = if obj.name_num > 0 {
                format!("{}_{}", obj.name, obj.name_num - 1)
            } else {
                obj.name.clone()
            };
            parts.push(part);
            global_index = obj.outer_index;
        }
        if parts.is_empty() {
            return None;
        }
        parts.reverse();
        Some(parts.join("."))
    }

    pub fn resolve_name(&self, global_index: u64) -> Option<&str> {
        self.objects.get(&global_index).map(|o| o.name.as_str())
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkSpan {
    virtual_offset: u64,
    length: u64,
}

#[derive(Debug, Clone, Copy)]
struct CompressionBlock {
    ucas_offset: u64,
    comp_size: u32,
    uncomp_size: u32,
    method_idx: u8,
}

pub struct IoStoreArchive {
    ucas_file: File,
    block_size: u64,
    chunk_spans: Vec<ChunkSpan>,
    blocks: Vec<CompressionBlock>,
    methods: Vec<String>,
    pub files: BTreeMap<String, u32>,
}

impl IoStoreArchive {
    pub fn open(utoc_path: &Path, ucas_path: &Path) -> Result<Self> {
        let utoc =
            std::fs::read(utoc_path).with_context(|| format!("read {}", utoc_path.display()))?;
        if utoc.len() < 144 || &utoc[0..16] != b"-==--==--==--==-" {
            bail!("invalid utoc magic in {}", utoc_path.display());
        }
        let version = utoc[0x10];
        if version != 8 {
            bail!("unsupported utoc version {version}, expected 8");
        }
        let header_size = u32::from_le_bytes(utoc[0x14..0x18].try_into()?) as usize;
        let entry_count = u32::from_le_bytes(utoc[0x18..0x1c].try_into()?) as usize;
        let comp_block_count = u32::from_le_bytes(utoc[0x1c..0x20].try_into()?) as usize;
        let comp_block_entry_size = u32::from_le_bytes(utoc[0x20..0x24].try_into()?) as usize;
        let comp_method_count = u32::from_le_bytes(utoc[0x24..0x28].try_into()?) as usize;
        let comp_method_name_len = u32::from_le_bytes(utoc[0x28..0x2c].try_into()?) as usize;
        let block_size = u32::from_le_bytes(utoc[0x2c..0x30].try_into()?) as u64;
        let dir_index_size = u32::from_le_bytes(utoc[0x30..0x34].try_into()?) as usize;
        let flags = utoc[0x50];
        if flags & 0x02 != 0 {
            bail!("encrypted utoc is not supported");
        }
        let perfect_hash_seeds_count = u32::from_le_bytes(utoc[0x54..0x58].try_into()?) as usize;
        let no_ph_count = u32::from_le_bytes(utoc[0x60..0x64].try_into()?) as usize;
        if comp_block_entry_size != 12 {
            bail!("unexpected compression block entry size {comp_block_entry_size}");
        }

        let mut pos = header_size;
        pos += entry_count * 12; // ChunkIds

        let mut chunk_spans = Vec::with_capacity(entry_count);
        for _ in 0..entry_count {
            let vo = read_u40_be(&utoc[pos..pos + 5]);
            let len = read_u40_be(&utoc[pos + 5..pos + 10]);
            chunk_spans.push(ChunkSpan {
                virtual_offset: vo,
                length: len,
            });
            pos += 10;
        }

        pos += perfect_hash_seeds_count * 4;
        pos += no_ph_count * 4;

        let mut blocks = Vec::with_capacity(comp_block_count);
        for _ in 0..comp_block_count {
            let ucas_offset = read_u40_le(&utoc[pos..pos + 5]);
            let comp_size = read_u24_le(&utoc[pos + 5..pos + 8]);
            let uncomp_size = read_u24_le(&utoc[pos + 8..pos + 11]);
            let method_idx = utoc[pos + 11];
            blocks.push(CompressionBlock {
                ucas_offset,
                comp_size,
                uncomp_size,
                method_idx,
            });
            pos += 12;
        }

        let mut methods = Vec::with_capacity(comp_method_count);
        for _ in 0..comp_method_count {
            let slice = &utoc[pos..pos + comp_method_name_len];
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            methods.push(String::from_utf8_lossy(&slice[..end]).into_owned());
            pos += comp_method_name_len;
        }

        let files = if dir_index_size > 0 {
            parse_dir_index(&utoc[pos..pos + dir_index_size])?
        } else {
            BTreeMap::new()
        };

        let ucas_file =
            File::open(ucas_path).with_context(|| format!("open {}", ucas_path.display()))?;
        Ok(Self {
            ucas_file,
            block_size,
            chunk_spans,
            blocks,
            methods,
            files,
        })
    }

    pub fn read_asset(&mut self, path: &str) -> Result<Vec<u8>> {
        let &chunk_idx = self
            .files
            .get(path)
            .with_context(|| format!("asset not found in utoc: {path}"))?;
        self.read_chunk(chunk_idx)
    }

    pub fn read_chunk(&mut self, chunk_idx: u32) -> Result<Vec<u8>> {
        let span = self
            .chunk_spans
            .get(chunk_idx as usize)
            .copied()
            .with_context(|| format!("chunk index out of range: {chunk_idx}"))?;
        if span.length == 0 {
            return Ok(Vec::new());
        }

        let first_block = (span.virtual_offset / self.block_size) as usize;
        let last_block = ((span.virtual_offset + span.length - 1) / self.block_size) as usize;
        let start_in_first = (span.virtual_offset % self.block_size) as usize;

        let mut decompressed =
            Vec::with_capacity((last_block - first_block + 1) * self.block_size as usize);
        let mut extractor = Extractor::new();

        for blk_idx in first_block..=last_block {
            let blk = self
                .blocks
                .get(blk_idx)
                .copied()
                .with_context(|| format!("compression block out of range: {blk_idx}"))?;
            self.ucas_file.seek(SeekFrom::Start(blk.ucas_offset))?;
            let mut raw = vec![0u8; blk.comp_size as usize];
            self.ucas_file.read_exact(&mut raw)?;

            if blk.method_idx == 0 {
                decompressed.extend_from_slice(&raw);
            } else {
                let method = self
                    .methods
                    .get(blk.method_idx as usize - 1)
                    .map(String::as_str)
                    .unwrap_or("Unknown");
                if method != "Oodle" {
                    bail!("unsupported compression method {method} in block {blk_idx}");
                }
                let mut out = vec![0u8; blk.uncomp_size as usize];
                let written = extractor.read_from_slice(&raw, &mut out).map_err(|e| {
                    anyhow::anyhow!("oodle decompress failed at block {blk_idx}: {e:?}")
                })?;
                if written != blk.uncomp_size as usize {
                    bail!(
                        "oodle size mismatch at block {blk_idx}: got {written}, expected {}",
                        blk.uncomp_size
                    );
                }
                decompressed.extend_from_slice(&out);
            }
        }

        let end = start_in_first + span.length as usize;
        if end > decompressed.len() {
            bail!(
                "decompressed chunk {chunk_idx} too short: {} < {end}",
                decompressed.len()
            );
        }
        Ok(decompressed[start_in_first..end].to_vec())
    }
}

pub fn parse_fname_batch(data: &[u8], start: usize) -> Result<(Vec<String>, usize)> {
    let mut pos = start;
    let num_strings = read_u32(data, &mut pos)? as usize;
    if num_strings == 0 {
        return Ok((Vec::new(), pos));
    }
    let num_str_bytes = read_u32(data, &mut pos)? as usize;
    let _hash_ver = read_u64(data, &mut pos)?;
    pos += num_strings * 8; // 64-bit hashes

    let hdr_start = pos;
    pos += num_strings * 2;
    let str_start = pos;
    pos += num_str_bytes;
    if pos > data.len() {
        bail!("FNameBatch out of bounds");
    }

    let str_data = &data[str_start..str_start + num_str_bytes];
    let mut sp = 0usize;
    let mut names = Vec::with_capacity(num_strings);
    for i in 0..num_strings {
        let b0 = data[hdr_start + i * 2];
        let b1 = data[hdr_start + i * 2 + 1];
        let is_utf16 = (b0 & 0x80) != 0;
        let len = (((b0 & 0x7f) as usize) << 8) | (b1 as usize);
        if is_utf16 {
            let byte_len = len * 2;
            let units: Vec<u16> = str_data[sp..sp + byte_len]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            names.push(String::from_utf16_lossy(&units));
            sp += byte_len;
        } else {
            names.push(String::from_utf8_lossy(&str_data[sp..sp + len]).into_owned());
            sp += len;
        }
    }
    Ok((names, pos))
}

fn parse_dir_index(buf: &[u8]) -> Result<BTreeMap<String, u32>> {
    let mut pos = 0;
    let _mount = read_fstring(buf, &mut pos)?;
    let dir_cnt = read_u32(buf, &mut pos)? as usize;
    let mut dirs = Vec::with_capacity(dir_cnt);
    for _ in 0..dir_cnt {
        dirs.push([
            read_u32(buf, &mut pos)?,
            read_u32(buf, &mut pos)?,
            read_u32(buf, &mut pos)?,
            read_u32(buf, &mut pos)?,
        ]);
    }
    let file_cnt = read_u32(buf, &mut pos)? as usize;
    let mut files = Vec::with_capacity(file_cnt);
    for _ in 0..file_cnt {
        files.push([
            read_u32(buf, &mut pos)?,
            read_u32(buf, &mut pos)?,
            read_u32(buf, &mut pos)?,
        ]);
    }
    let str_cnt = read_u32(buf, &mut pos)? as usize;
    let mut strs = Vec::with_capacity(str_cnt);
    for _ in 0..str_cnt {
        strs.push(read_fstring(buf, &mut pos)?);
    }

    let mut out = BTreeMap::new();
    if !dirs.is_empty() {
        walk_dir(0, String::new(), &dirs, &files, &strs, &mut out);
    }
    Ok(out)
}

fn walk_dir(
    dir_idx: u32,
    prefix: String,
    dirs: &[[u32; 4]],
    files: &[[u32; 3]],
    strs: &[String],
    out: &mut BTreeMap<String, u32>,
) {
    let [name_idx, first_child, next_sib, first_file] = dirs[dir_idx as usize];
    let cur = if name_idx == u32::MAX {
        prefix.clone()
    } else {
        format!("{prefix}{}/", strs[name_idx as usize])
    };
    let mut fidx = first_file;
    while fidx != u32::MAX {
        let [fname_idx, fnext, chunk_idx] = files[fidx as usize];
        out.insert(format!("{cur}{}", strs[fname_idx as usize]), chunk_idx);
        fidx = fnext;
    }
    let mut cidx = first_child;
    while cidx != u32::MAX {
        walk_dir(cidx, cur.clone(), dirs, files, strs, out);
        cidx = dirs[cidx as usize][2];
    }
    let _ = next_sib;
}

pub fn read_fstring(buf: &[u8], pos: &mut usize) -> Result<String> {
    let n = read_i32(buf, pos)?;
    if n == 0 {
        return Ok(String::new());
    }
    if n > 0 {
        let len = n as usize;
        if *pos + len > buf.len() {
            bail!("fstring utf8 out of bounds");
        }
        let s = String::from_utf8_lossy(&buf[*pos..*pos + len - 1]).into_owned();
        *pos += len;
        Ok(s)
    } else {
        let len = (-n) as usize;
        let bytes = len * 2;
        if *pos + bytes > buf.len() {
            bail!("fstring utf16 out of bounds");
        }
        let units: Vec<u16> = buf[*pos..*pos + bytes - 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        *pos += bytes;
        Ok(String::from_utf16_lossy(&units))
    }
}

pub fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32> {
    if *pos + 4 > buf.len() {
        bail!("u32 out of bounds at {}", *pos);
    }
    let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into()?);
    *pos += 4;
    Ok(v)
}

pub fn read_i32(buf: &[u8], pos: &mut usize) -> Result<i32> {
    if *pos + 4 > buf.len() {
        bail!("i32 out of bounds at {}", *pos);
    }
    let v = i32::from_le_bytes(buf[*pos..*pos + 4].try_into()?);
    *pos += 4;
    Ok(v)
}

pub fn read_u64(buf: &[u8], pos: &mut usize) -> Result<u64> {
    if *pos + 8 > buf.len() {
        bail!("u64 out of bounds at {}", *pos);
    }
    let v = u64::from_le_bytes(buf[*pos..*pos + 8].try_into()?);
    *pos += 8;
    Ok(v)
}

fn read_u40_be(b: &[u8]) -> u64 {
    ((b[0] as u64) << 32)
        | ((b[1] as u64) << 24)
        | ((b[2] as u64) << 16)
        | ((b[3] as u64) << 8)
        | (b[4] as u64)
}

fn read_u40_le(b: &[u8]) -> u64 {
    (b[0] as u64)
        | ((b[1] as u64) << 8)
        | ((b[2] as u64) << 16)
        | ((b[3] as u64) << 24)
        | ((b[4] as u64) << 32)
}

fn read_u24_le(b: &[u8]) -> u32 {
    (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16)
}
