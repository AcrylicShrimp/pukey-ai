use anyhow::{Result, bail};
use pukey_sim::{ChallengeState, GameData, MAX_SNAPSHOT_JSON_BYTES, NUM_ACTIONS, Phase, Rng};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum JSONL file size accepted when loading or saving a cliff bench.
pub const MAX_BANK_JSONL_BYTES: u64 = 64 * 1024 * 1024;

const EXPLORE_MIN_ROUND: usize = 5;
const EXPLORE_MAX_ROUND: usize = 80;
const EXPLORE_MAX_STEPS_PER_EPISODE: usize = 4096;

/// Generates diverse non-terminal snapshots by stepping purely with uniform random legal actions.
pub fn generate_explore_random(data: &GameData, count: usize, seed: u64) -> Vec<ChallengeState> {
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    let max_episodes = count.saturating_mul(64).max(128);
    let mut mask = [false; NUM_ACTIONS];
    let mut legal = [0usize; NUM_ACTIONS];

    for ep_idx in 0..max_episodes {
        if out.len() >= count {
            break;
        }
        let ep_seed = seed
            .wrapping_add((ep_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(1);
        let mut act_rng = Rng::new(ep_seed ^ 0x517c_c1b7_2722_0a95);
        let target_round =
            EXPLORE_MIN_ROUND + act_rng.gen_range(EXPLORE_MAX_ROUND - EXPLORE_MIN_ROUND + 1);

        let mut st = ChallengeState::new(data, ep_seed);
        let mut mid_sample: Option<ChallengeState> = None;
        let mut mid_candidates = 0usize;

        for _ in 0..EXPLORE_MAX_STEPS_PER_EPISODE {
            if st.is_terminal() || st.round >= target_round {
                break;
            }
            if st.round >= EXPLORE_MIN_ROUND
                && (st.phase == Phase::SoulShop
                    || (st.phase == Phase::BoardReroll && st.turn_in_round == 1))
            {
                mid_candidates += 1;
                if act_rng.gen_range(mid_candidates) == 0 {
                    mid_sample = Some(st.clone());
                }
            }
            st.legal_action_mask(data, &mut mask);
            let mut legal_len = 0usize;
            for (idx, &ok) in mask.iter().enumerate() {
                if ok {
                    legal[legal_len] = idx;
                    legal_len += 1;
                }
            }
            if legal_len == 0 {
                break;
            }
            let act = legal[act_rng.gen_range(legal_len)];
            st.step(data, act);
        }

        if is_valid_non_terminal(&st) && st.round >= target_round && st.validate(data).is_ok() {
            out.push(st);
        } else if let Some(mid) = mid_sample
            && is_valid_non_terminal(&mid)
            && mid.validate(data).is_ok()
        {
            out.push(mid);
        }
    }
    out
}

/// Atomically writes a non-empty slice of non-terminal cliff-bench states to JSONL.
pub fn save_cliff_bench_jsonl(states: &[ChallengeState], path: &Path) -> Result<()> {
    if states.is_empty() {
        bail!("cannot save empty cliff bench");
    }
    for (idx, st) in states.iter().enumerate() {
        if !is_valid_non_terminal(st) {
            bail!(
                "cliff bench state at index {idx} is terminal or has invalid round {}",
                st.round
            );
        }
    }

    write_atomic_bounded_jsonl(path, |writer, line_buf, total_bytes| {
        for st in states {
            write_bounded_json_line(writer, line_buf, total_bytes, MAX_SNAPSHOT_JSON_BYTES, st)?;
        }
        Ok(())
    })
}

/// Loads and validates a cliff-bench JSONL using a single bounded file handle.
pub fn load_cliff_bench_jsonl(path: &Path, data: &GameData) -> Result<Vec<ChallengeState>> {
    let mut reader = open_bounded_jsonl_reader(path)?;
    let mut states = Vec::new();
    let mut line = Vec::new();
    while read_bounded_line(&mut reader, MAX_SNAPSHOT_JSON_BYTES, &mut line)? {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let st = ChallengeState::from_json_bounded(&line, data)?;
        if st.is_terminal() {
            bail!("cliff bench JSONL cannot contain terminal state");
        }
        states.push(st);
    }
    Ok(states)
}

#[inline]
fn is_valid_non_terminal(state: &ChallengeState) -> bool {
    !state.is_terminal() && (1..=99).contains(&state.round)
}

pub(crate) fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

pub(crate) fn create_unique_tmp_file(path: &Path) -> Result<(PathBuf, File)> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    const TMP_CREATE_MAX_RETRIES: usize = 64;

    let pid = std::process::id();
    for _ in 0..TMP_CREATE_MAX_RETRIES {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut os = path.as_os_str().to_os_string();
        os.push(format!(".tmp.{pid}.{seq}"));
        let tmp_path = PathBuf::from(os);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
    bail!(
        "failed to create unique temporary file for {} after {} attempts",
        path.display(),
        TMP_CREATE_MAX_RETRIES
    )
}

fn write_bounded_json_line<T: serde::Serialize>(
    writer: &mut BufWriter<File>,
    line_buf: &mut Vec<u8>,
    total_bytes: &mut usize,
    max_line_bytes: usize,
    value: &T,
) -> Result<()> {
    line_buf.clear();
    serde_json::to_writer(&mut *line_buf, value)?;
    if line_buf.len() > max_line_bytes {
        bail!(
            "JSONL line exceeds maximum size ({} > {} bytes)",
            line_buf.len(),
            max_line_bytes
        );
    }
    let next_total = total_bytes
        .checked_add(line_buf.len() + 1)
        .ok_or_else(|| anyhow::anyhow!("JSONL file size overflow"))?;
    if next_total > MAX_BANK_JSONL_BYTES as usize {
        bail!(
            "JSONL file exceeds maximum size ({} > {} bytes)",
            next_total,
            MAX_BANK_JSONL_BYTES
        );
    }
    writer.write_all(line_buf)?;
    writer.write_all(b"\n")?;
    *total_bytes = next_total;
    Ok(())
}

fn write_atomic_bounded_jsonl<F>(path: &Path, mut write_lines: F) -> Result<()>
where
    F: FnMut(&mut BufWriter<File>, &mut Vec<u8>, &mut usize) -> Result<()>,
{
    ensure_parent_dir(path)?;
    let (tmp_path, file) = create_unique_tmp_file(path)?;
    let mut writer = BufWriter::new(file);
    let mut line_buf = Vec::with_capacity(4096);
    let mut total_bytes = 0usize;
    let write_res = (|| -> Result<()> {
        write_lines(&mut writer, &mut line_buf, &mut total_bytes)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        drop(writer);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(writer);
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

struct BoundedJsonlReader {
    inner: BufReader<std::io::Take<File>>,
    bytes_read: u64,
}

fn open_bounded_jsonl_reader(path: &Path) -> Result<BoundedJsonlReader> {
    let file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        bail!("JSONL path is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_BANK_JSONL_BYTES {
        bail!(
            "JSONL file exceeds maximum size ({} > {} bytes): {}",
            meta.len(),
            MAX_BANK_JSONL_BYTES,
            path.display()
        );
    }
    Ok(BoundedJsonlReader {
        inner: BufReader::new(file.take(MAX_BANK_JSONL_BYTES + 1)),
        bytes_read: 0,
    })
}

fn read_bounded_line(
    reader: &mut BoundedJsonlReader,
    max_bytes: usize,
    buf: &mut Vec<u8>,
) -> Result<bool> {
    buf.clear();
    loop {
        let available = reader.inner.fill_buf()?;
        if available.is_empty() {
            return Ok(!buf.is_empty());
        }
        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk_len = nl_pos + 1;
            reader.bytes_read += chunk_len as u64;
            if reader.bytes_read > MAX_BANK_JSONL_BYTES {
                bail!("JSONL file exceeds maximum size ({MAX_BANK_JSONL_BYTES} bytes)");
            }
            if buf.len() + nl_pos > max_bytes {
                bail!(
                    "JSONL line exceeds maximum size ({} > {} bytes)",
                    buf.len() + nl_pos,
                    max_bytes
                );
            }
            buf.extend_from_slice(&available[..nl_pos]);
            reader.inner.consume(chunk_len);
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
            return Ok(true);
        }
        let len = available.len();
        reader.bytes_read += len as u64;
        if reader.bytes_read > MAX_BANK_JSONL_BYTES {
            bail!("JSONL file exceeds maximum size ({MAX_BANK_JSONL_BYTES} bytes)");
        }
        if buf.len() + len > max_bytes {
            bail!("JSONL line exceeds maximum size (> {max_bytes} bytes)");
        }
        buf.extend_from_slice(available);
        reader.inner.consume(len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_temp_dir(label: &str) -> PathBuf {
        static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("pukey_ai_snapshot_bank_{label}_{pid}_{seq}"));
            match std::fs::create_dir(&dir) {
                Ok(()) => return dir,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("failed to create test dir {}: {e}", dir.display()),
            }
        }
        panic!("failed to create unique test temp dir for {label}");
    }

    fn state_at_round(data: &GameData, seed: u64, round: usize) -> ChallengeState {
        let mut st = ChallengeState::new(data, seed);
        st.round = round;
        st
    }

    #[test]
    fn generate_explore_random_produces_valid_diverse_states() {
        let data = GameData::load_embedded().unwrap();
        let snaps = generate_explore_random(&data, 24, 12345);
        assert!(!snaps.is_empty());
        assert!(snaps.len() <= 24);
        for st in &snaps {
            assert!(!st.is_terminal());
            assert!(st.round >= EXPLORE_MIN_ROUND);
            st.validate(&data).unwrap();
        }
        let distinct_rounds: std::collections::BTreeSet<usize> =
            snaps.iter().map(|s| s.round).collect();
        let distinct_coins: std::collections::BTreeSet<i32> =
            snaps.iter().map(|s| s.coins).collect();
        assert!(distinct_rounds.len() > 1 || distinct_coins.len() > 1);
    }

    #[test]
    fn cliff_bench_jsonl_roundtrip_and_bounded_validation_rejects_bad_inputs() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("jsonl");

        let s_crisis = state_at_round(&data, 11, 8);
        let s_rewind = state_at_round(&data, 22, 18);
        let s_surv = state_at_round(&data, 33, 42);
        let mut term = s_crisis.clone();
        term.phase = Phase::Terminal { cleared: false };

        let bench_path = dir.join("nested").join("cliff_bench.jsonl");
        let bench = vec![s_crisis, s_rewind, s_surv];
        save_cliff_bench_jsonl(&bench, &bench_path).unwrap();
        let loaded_bench = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert_eq!(loaded_bench, bench);

        assert!(save_cliff_bench_jsonl(&[], &bench_path).is_err());
        assert!(save_cliff_bench_jsonl(&[term.clone()], &bench_path).is_err());

        let bad_term_bench = dir.join("bad_term_bench.jsonl");
        std::fs::write(
            &bad_term_bench,
            format!("{}\n", serde_json::to_string(&term).unwrap()),
        )
        .unwrap();
        assert!(load_cliff_bench_jsonl(&bad_term_bench, &data).is_err());

        let oversized_bench = dir.join("oversized_bench.jsonl");
        let big_bench_line = vec![b' '; MAX_SNAPSHOT_JSON_BYTES + 1];
        std::fs::write(&oversized_bench, big_bench_line).unwrap();
        assert!(load_cliff_bench_jsonl(&oversized_bench, &data).is_err());

        let corrupt_bench = dir.join("corrupt_bench.jsonl");
        std::fs::write(&corrupt_bench, "{\"round\":0}\n").unwrap();
        assert!(load_cliff_bench_jsonl(&corrupt_bench, &data).is_err());

        assert!(load_cliff_bench_jsonl(&dir, &data).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_save_fails_before_rename_and_preserves_existing_file() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("oversized_save");
        let bench_path = dir.join("cliff_bench.jsonl");

        let original = vec![state_at_round(&data, 11, 12), state_at_round(&data, 22, 24)];
        save_cliff_bench_jsonl(&original, &bench_path).unwrap();

        let big_state = state_at_round(&data, 33, 36);
        let line_len = serde_json::to_vec(&big_state).unwrap().len() + 1;
        let needed = (MAX_BANK_JSONL_BYTES as usize / line_len) + 4;
        let oversized = vec![big_state; needed];

        assert!(save_cliff_bench_jsonl(&oversized, &bench_path).is_err());

        let reloaded = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert_eq!(reloaded, original);
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_publish_complete_valid_files() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("concurrent_saves");
        let bench_path = dir.join("shared_cliff_bench.jsonl");

        let payloads: Vec<Vec<ChallengeState>> = [1usize, 5, 17, 43]
            .into_iter()
            .enumerate()
            .map(|(t, n)| {
                (0..n)
                    .map(|i| state_at_round(&data, (t * 100 + i + 1) as u64, 10 + (i % 40)))
                    .collect()
            })
            .collect();
        let valid_lens: std::collections::BTreeSet<usize> = payloads.iter().map(Vec::len).collect();

        save_cliff_bench_jsonl(&payloads[0], &bench_path).unwrap();

        let counts = [13usize, 13, 12, 12];
        assert_eq!(counts.iter().sum::<usize>(), 50);

        std::thread::scope(|s| {
            for (tid, (&saves, payload)) in counts.iter().zip(payloads.iter()).enumerate() {
                let p = &bench_path;
                let d = &data;
                let lens = &valid_lens;
                s.spawn(move || {
                    for iter in 0..saves {
                        save_cliff_bench_jsonl(payload, p).unwrap();
                        if iter % 3 == tid % 3 {
                            let loaded = load_cliff_bench_jsonl(p, d).unwrap();
                            assert!(
                                lens.contains(&loaded.len()),
                                "unexpected concurrent length {}",
                                loaded.len()
                            );
                        }
                    }
                });
            }
        });

        let final_loaded = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert!(valid_lens.contains(&final_loaded.len()));
        let leftover_tmps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftover_tmps.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cliff_bench_jsonl_rejects_double_fist_two_picks_with_single_intact_glass() {
        let data = GameData::load_embedded().unwrap();
        let dir = test_temp_dir("reject_df_two_picks");
        let path = dir.join("invalid.jsonl");

        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::SelectGlass;
        st.glass_intact = [true, false, false];
        st.double_fist_remaining = 2;
        st.first_player_pick = None;
        let line = serde_json::to_string(&st).unwrap();
        std::fs::write(&path, format!("{line}\n")).unwrap();

        assert!(load_cliff_bench_jsonl(&path, &data).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
