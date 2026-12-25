mod distill;
mod eval;
mod gpu_eval;
mod latent_think;
mod mcts;
mod model;
mod optim;
mod snapshot_bank;
mod student_distill;
mod train;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use pukey_engine::cpu_infer::CpuNet;
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Rng};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;
use tch::{Device, Tensor};

use crate::distill::{DistillConfig, run_distillation, validate_crn_config};
use crate::eval::{
    AgentMode, diagnose_model, eval_agent, eval_cliff_snapshots, format_cliff_summary,
};
use crate::latent_think::{ThinkArch, ThinkTrainConfig, run_think_eval, run_think_training};
use crate::model::{
    ModelArch, PolicyValueNet, cpu_net_from_model, select_device, select_greedy_action,
};
use crate::snapshot_bank::{
    SnapshotMode, generate_explore_random, load_cliff_bench_jsonl, save_cliff_bench_jsonl,
};
use crate::student_distill::{StudentDistillConfig, run_student_distillation};
use crate::train::{TrainConfig, run_training};

pub(crate) const MAX_CLIFF_BENCH_COUNT: usize = 4096;

#[derive(Parser)]
#[command(
    name = "pukey-ai",
    about = "Challenge Mode AI for PUKEY GODDESS SHOT TRICK"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum EvalModeArg {
    Random,
    Policy,
    Search,
    Mcts,
    All,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum ArchArg {
    Student,
    Teacher,
}

impl From<ArchArg> for ModelArch {
    fn from(arg: ArchArg) -> Self {
        match arg {
            ArchArg::Student => ModelArch::STUDENT_256,
            ArchArg::Teacher => ModelArch::TEACHER_512,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Benchmark simulator speed and CPU vs MPS network inference throughput.
    Bench {
        #[arg(long, default_value_t = 500)]
        episodes: usize,
        #[arg(long, value_enum, default_value = "student")]
        arch: ArchArg,
    },
    /// Train the PPO policy+value network in 99-round Challenge Mode (starting Lv.1).
    Train {
        #[arg(long, default_value_t = 12_000_000)]
        steps: usize,
        #[arg(long, default_value_t = 64)]
        envs: usize,
        #[arg(long, default_value_t = 512)]
        rollout_steps: usize,
        #[arg(long, default_value_t = 2048)]
        minibatch_size: usize,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 3e-4)]
        lr: f64,
        #[arg(long, default_value_t = 0.015)]
        ent_start: f64,
        #[arg(long, default_value_t = 0.002)]
        ent_end: f64,
        #[arg(long, default_value_t = 15)]
        eval_every: usize,
        #[arg(long, default_value_t = 128)]
        eval_episodes: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, value_enum)]
        arch: Option<ArchArg>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value = "checkpoints/challenge")]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = SnapshotMode::V9)]
        snapshot_mode: SnapshotMode,
        #[arg(long)]
        snapshot_bank: Option<PathBuf>,
        #[arg(long)]
        cliff_bench: Option<PathBuf>,
    },
    /// Distill Belief Expectimax Search oracle via AlphaZero Policy+Value Iteration (PVI).
    Distill {
        #[arg(long, default_value_t = 4)]
        iters: usize,
        #[arg(long, default_value_t = 600)]
        policy_episodes: usize,
        #[arg(long, default_value_t = 16)]
        anchor_episodes: usize,
        #[arg(long, default_value_t = 4)]
        epochs: usize,
        #[arg(long, default_value_t = 2048)]
        batch_size: usize,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 2e-4)]
        lr: f64,
        #[arg(long, default_value_t = 512)]
        eval_episodes: usize,
        #[arg(long, default_value_t = 500_000)]
        seed: u64,
        #[arg(long)]
        resume: PathBuf,
        #[arg(long, default_value = "checkpoints/challenge_dagger")]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 192)]
        crn_roots: usize,
        #[arg(long, default_value_t = 8)]
        crn_seeds: usize,
        #[arg(long)]
        snapshot_bank: Option<PathBuf>,
        #[arg(long)]
        cliff_bench: Option<PathBuf>,
    },
    /// Stationary Teacher -> Student distillation (Stage 3).
    DistillStudent {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long, value_enum, default_value = "student")]
        student_arch: ArchArg,
        #[arg(long)]
        resume_student: Option<PathBuf>,
        #[arg(long, default_value_t = 4)]
        rounds: usize,
        #[arg(long, default_value_t = 256)]
        episodes: usize,
        #[arg(long, default_value_t = 4)]
        epochs: usize,
        #[arg(long, default_value_t = 2048)]
        batch_size: usize,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 1e-3)]
        lr: f64,
        #[arg(long, default_value_t = 256)]
        eval_episodes: usize,
        #[arg(long, default_value_t = 700_000)]
        seed: u64,
        #[arg(long, default_value = "checkpoints/student_distill")]
        out_dir: PathBuf,
        #[arg(long)]
        snapshot_bank: Option<PathBuf>,
        #[arg(long)]
        cliff_bench: Option<PathBuf>,
        #[arg(long)]
        export_pukey: Option<PathBuf>,
    },
    /// Evaluate Random, Policy, Belief Expectimax Search, and/or Belief MCTS agents over fixed seeds.
    Eval {
        #[arg(long, value_enum, default_value_t = EvalModeArg::All)]
        mode: EvalModeArg,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        episodes: usize,
        #[arg(long, default_value_t = 256)]
        sims: usize,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 10_000)]
        seed: u64,
        #[arg(long, default_value_t = false)]
        autopsy: bool,
        #[arg(long)]
        trace_from_round: Option<usize>,
        #[arg(long)]
        cliff_bench: Option<PathBuf>,
    },
    /// Run Critic calibration and Policy-vs-Search disagreement diagnostics.
    Diagnose {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 200)]
        episodes: usize,
        #[arg(long, default_value_t = 20)]
        search_episodes: usize,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 20_000)]
        seed: u64,
    },
    /// Export a libtorch `.ot` checkpoint into a standalone pure-Rust `.pukey` weight file.
    ExportWeights {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate a deterministic validated JSONL Track-B Cliff Benchmark suite.
    BuildCliffBench {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 256)]
        count: usize,
        #[arg(long, default_value_t = 9_200_001)]
        seed: u64,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        device: String,
    },
    /// Train the experimental pure-RL 7-token looped latent-thinking network.
    ThinkTrain {
        #[arg(long, default_value_t = 30_000_000)]
        steps: usize,
        #[arg(long, default_value_t = 256)]
        envs: usize,
        #[arg(long, default_value_t = 256)]
        rollout_steps: usize,
        #[arg(long, default_value_t = 1024)]
        minibatch_size: usize,
        #[arg(long, default_value_t = 12)]
        max_train_k: usize,
        #[arg(long, default_value_t = 4)]
        bptt_steps: usize,
        #[arg(long, default_value = "1,2,4,8,16")]
        eval_ks: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 3e-4)]
        lr: f64,
        #[arg(long, default_value_t = 0.015)]
        ent_start: f64,
        #[arg(long, default_value_t = 0.002)]
        ent_end: f64,
        #[arg(long, default_value_t = 15)]
        eval_every: usize,
        #[arg(long, default_value_t = 128)]
        eval_episodes: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Latent model width. Omit all three arch flags with `--resume` to auto-detect from checkpoint; specifying any one fills omitted fields from `256/8/512`.
        #[arg(long)]
        d_model: Option<i64>,
        /// Attention head count. Omit all three arch flags with `--resume` to auto-detect from checkpoint; specifying any one fills omitted fields from `256/8/512`.
        #[arg(long)]
        attn_heads: Option<i64>,
        /// SwiGLU FFN width. Omit all three arch flags with `--resume` to auto-detect from checkpoint; specifying any one fills omitted fields from `256/8/512`.
        #[arg(long)]
        ffn_dim: Option<i64>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value = "checkpoints/latent_think")]
        out_dir: PathBuf,
        #[arg(long, value_enum, default_value_t = SnapshotMode::V9)]
        snapshot_mode: SnapshotMode,
        #[arg(long)]
        snapshot_bank: Option<PathBuf>,
    },
    /// Evaluate a looped latent-thinking checkpoint across fixed K, policy shift, and adaptive halting.
    ThinkEval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value_t = 256)]
        episodes: usize,
        #[arg(long, default_value = "1,2,4,8,16,32")]
        ks: String,
        #[arg(long)]
        adaptive_kl: Option<f64>,
        #[arg(long, default_value_t = 32)]
        adaptive_max_k: usize,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value_t = 20_000)]
        seed: u64,
    },
}

fn resolve_think_arch(
    resume: Option<&Path>,
    d_model: Option<i64>,
    attn_heads: Option<i64>,
    ffn_dim: Option<i64>,
) -> Result<Option<ThinkArch>> {
    if resume.is_some() && d_model.is_none() && attn_heads.is_none() && ffn_dim.is_none() {
        Ok(None)
    } else {
        let a = ThinkArch {
            d_model: d_model.unwrap_or(ThinkArch::DEFAULT_256.d_model),
            attn_heads: attn_heads.unwrap_or(ThinkArch::DEFAULT_256.attn_heads),
            ffn_dim: ffn_dim.unwrap_or(ThinkArch::DEFAULT_256.ffn_dim),
        };
        a.validate()?;
        Ok(Some(a))
    }
}

fn parse_ks_csv(raw: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("K list must not be empty");
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            bail!("Empty entry in K list '{raw}'");
        }
        let k: usize = p
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid integer '{p}' in K list '{raw}'"))?;
        if k == 0 {
            bail!("All K values must be >= 1 (got 0 in '{raw}')");
        }
        out.push(k);
    }
    Ok(out)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_v2_cpu_max(content: &str) -> Option<usize> {
    let mut parts = content.split_ascii_whitespace();
    let quota_str = parts.next()?;
    let period_str = parts.next()?;
    if parts.next().is_some() || quota_str == "max" {
        return None;
    }
    let quota: u64 = quota_str.parse().ok()?;
    let period: u64 = period_str.parse().ok()?;
    if quota == 0 || period == 0 {
        return None;
    }
    usize::try_from(quota.div_ceil(period)).ok()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_v1_cpu_quota(quota_str: &str, period_str: &str) -> Option<usize> {
    let quota: i64 = quota_str.trim().parse().ok()?;
    let period: i64 = period_str.trim().parse().ok()?;
    if quota <= 0 || period <= 0 {
        return None;
    }
    usize::try_from((quota as u64).div_ceil(period as u64)).ok()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn unescape_mountinfo_field(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 3 < bytes.len() {
            match &bytes[i + 1..i + 4] {
                b"040" => {
                    out.push(' ');
                    i += 4;
                    continue;
                }
                b"011" => {
                    out.push('\t');
                    i += 4;
                    continue;
                }
                b"012" => {
                    out.push('\n');
                    i += 4;
                    continue;
                }
                b"134" => {
                    out.push('\\');
                    i += 4;
                    continue;
                }
                _ => {}
            }
        }
        let ch = raw[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_cgroup_v2_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup
        .lines()
        .find_map(|line| line.strip_prefix("0::").map(str::trim))
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_cgroup_v1_cpu_path(proc_cgroup: &str) -> Option<&str> {
    for line in proc_cgroup.lines() {
        let mut parts = line.splitn(3, ':');
        let (Some(_id), Some(controllers), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if controllers.split(',').any(|c| c == "cpu") {
            return Some(path.trim());
        }
    }
    None
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
type CgroupMount = (String, String);

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_mountinfo_cgroup_mounts(mountinfo: &str) -> (Vec<CgroupMount>, Vec<CgroupMount>) {
    let mut v2 = Vec::new();
    let mut v1 = Vec::new();
    for line in mountinfo.lines() {
        let Some((left, right)) = line.split_once(" - ") else {
            continue;
        };
        let left_tokens: Vec<&str> = left.split_ascii_whitespace().collect();
        let right_tokens: Vec<&str> = right.split_ascii_whitespace().collect();
        let (Some(&raw_root), Some(&raw_mount_point)) = (left_tokens.get(3), left_tokens.get(4))
        else {
            continue;
        };
        let (Some(&fs_type), Some(&super_opts)) = (right_tokens.first(), right_tokens.get(2))
        else {
            continue;
        };
        if fs_type == "cgroup2" {
            v2.push((
                unescape_mountinfo_field(raw_root),
                unescape_mountinfo_field(raw_mount_point),
            ));
        } else if fs_type == "cgroup" && super_opts.split(',').any(|o| o == "cpu") {
            v1.push((
                unescape_mountinfo_field(raw_root),
                unescape_mountinfo_field(raw_mount_point),
            ));
        }
    }
    (v2, v1)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn relative_cgroup_subpath<'a>(cgroup_path: &'a str, mount_root: &str) -> Option<&'a str> {
    if cgroup_path.is_empty()
        || mount_root.is_empty()
        || !cgroup_path.starts_with('/')
        || !mount_root.starts_with('/')
        || Path::new(cgroup_path)
            .components()
            .any(|c| matches!(c, Component::ParentDir))
    {
        return None;
    }
    let mount_root_norm = mount_root.trim_end_matches('/');
    if mount_root_norm.is_empty() {
        Some(cgroup_path.trim_start_matches('/'))
    } else if cgroup_path == mount_root_norm {
        Some("")
    } else if let Some(rest) = cgroup_path.strip_prefix(mount_root_norm)
        && rest.starts_with('/')
    {
        Some(rest.trim_start_matches('/'))
    } else {
        None
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn min_cgroup_limit_in_tree(
    mount_point: &Path,
    rel_subpath: &str,
    read_dir_limit: impl Fn(&Path) -> Option<usize>,
) -> Option<usize> {
    let mut segments = Vec::new();
    for comp in Path::new(rel_subpath).components() {
        match comp {
            Component::Normal(seg) => segments.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    let mut cur = mount_point.to_path_buf();
    let mut best = read_dir_limit(&cur);
    for seg in segments {
        cur.push(seg);
        if let Some(lim) = read_dir_limit(&cur) {
            best = Some(best.map_or(lim, |b| b.min(lim)));
        }
    }
    best
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn min_cgroup_v2_limit_in_tree(mount_point: &Path, rel_subpath: &str) -> Option<usize> {
    min_cgroup_limit_in_tree(mount_point, rel_subpath, |dir| {
        let s = std::fs::read_to_string(dir.join("cpu.max")).ok()?;
        parse_cgroup_v2_cpu_max(&s)
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn min_cgroup_v1_limit_in_tree(mount_point: &Path, rel_subpath: &str) -> Option<usize> {
    min_cgroup_limit_in_tree(mount_point, rel_subpath, |dir| {
        let q = std::fs::read_to_string(dir.join("cpu.cfs_quota_us")).ok()?;
        let p = std::fs::read_to_string(dir.join("cpu.cfs_period_us")).ok()?;
        parse_cgroup_v1_cpu_quota(&q, &p)
    })
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn detect_cgroup_cpu_limit_from_proc(proc_cg: &str, mountinfo: &str) -> (Option<usize>, bool) {
    let (v2_mounts, v1_mounts) = parse_mountinfo_cgroup_mounts(mountinfo);
    let mut matched = false;
    let mut best: Option<usize> = None;

    if let Some(cg_path) = parse_proc_cgroup_v2_path(proc_cg) {
        for (mount_root, mount_point) in &v2_mounts {
            if let Some(rel) = relative_cgroup_subpath(cg_path, mount_root) {
                matched = true;
                if let Some(lim) = min_cgroup_v2_limit_in_tree(Path::new(mount_point), rel) {
                    best = Some(best.map_or(lim, |b| b.min(lim)));
                }
            }
        }
    }

    if let Some(cg_path) = parse_proc_cgroup_v1_cpu_path(proc_cg) {
        for (mount_root, mount_point) in &v1_mounts {
            if let Some(rel) = relative_cgroup_subpath(cg_path, mount_root) {
                matched = true;
                if let Some(lim) = min_cgroup_v1_limit_in_tree(Path::new(mount_point), rel) {
                    best = Some(best.map_or(lim, |b| b.min(lim)));
                }
            }
        }
    }

    (best, matched)
}

#[cfg(target_os = "linux")]
fn detect_cgroup_cpu_limit() -> Option<usize> {
    if let (Ok(proc_cg), Ok(mountinfo)) = (
        std::fs::read_to_string("/proc/self/cgroup"),
        std::fs::read_to_string("/proc/self/mountinfo"),
    ) {
        let (limit, matched) = detect_cgroup_cpu_limit_from_proc(&proc_cg, &mountinfo);
        if matched {
            return limit;
        }
    }

    if let Ok(s) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max")
        && let Some(limit) = parse_cgroup_v2_cpu_max(&s)
    {
        return Some(limit);
    }
    let q = std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").ok()?;
    let p = std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us").ok()?;
    parse_cgroup_v1_cpu_quota(&q, &p)
}

fn configure_rayon_pool_from_cgroup() {
    #[cfg(target_os = "linux")]
    if std::env::var_os("RAYON_NUM_THREADS").is_none()
        && let Some(limit) = detect_cgroup_cpu_limit()
    {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let threads = limit.clamp(1, avail);
        if threads < avail
            && rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_global()
                .is_ok()
        {
            eprintln!(
                "Cgroup CPU quota detected: capping Rayon global pool to {threads} threads (host reports {avail})"
            );
        }
    }
}

fn validate_distill_cli_args(crn_roots: usize, crn_seeds: usize) -> Result<()> {
    validate_crn_config(crn_roots, crn_seeds)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    configure_rayon_pool_from_cgroup();
    let data = GameData::load_default()?;

    match cli.cmd {
        Command::Bench { episodes, arch } => {
            let model_arch: ModelArch = arch.into();
            println!(
                "NN bench arch: {arch:?} (hidden={}, entity={}, heads={})",
                model_arch.hidden_dim, model_arch.entity_dim, model_arch.attn_heads
            );
            let start = Instant::now();
            let stats: Vec<(usize, usize)> = (0..episodes)
                .into_par_iter()
                .map(|ep| {
                    let mut st = ChallengeState::new(&data, ep as u64 + 1);
                    let mut rng = Rng::new(1000 + ep as u64);
                    let mut mask = [false; NUM_ACTIONS];
                    let mut steps = 0usize;
                    while !st.is_terminal() {
                        st.legal_action_mask(&data, &mut mask);
                        let legal: Vec<usize> = mask
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &ok)| ok.then_some(i))
                            .collect();
                        st.step(&data, legal[rng.gen_range(legal.len())]);
                        steps += 1;
                    }
                    (steps, st.round)
                })
                .collect();
            let elapsed = start.elapsed().as_secs_f64().max(1e-6);
            let total_steps: usize = stats.iter().map(|s| s.0).sum();
            let mean_r = stats.iter().map(|s| s.1 as f64).sum::<f64>() / (episodes as f64);
            println!(
                "Sim bench ({episodes} random eps, Lv.1->20): {total_steps} steps in {elapsed:.3}s ({:.0} steps/s), mean_round={mean_r:.2}",
                (total_steps as f64) / elapsed
            );

            // Compare CpuNet, tch Cpu, and tch Mps 51.2k-step inference batch throughput (200 x 256).
            let batch = 256usize;
            let iters = 200usize;
            let total_samples = (iters * batch) as f64;
            let mut bench_obs = vec![0.0f32; batch * OBS_DIM];
            let mut bench_mask = vec![false; batch * NUM_ACTIONS];
            let mut st_rng = Rng::new(7777);
            let mut b_st = ChallengeState::new(&data, 1);
            for row in 0..batch {
                if b_st.is_terminal() {
                    b_st = ChallengeState::new(&data, 100 + row as u64);
                }
                b_st.write_obs(&data, &mut bench_obs[row * OBS_DIM..(row + 1) * OBS_DIM]);
                b_st.legal_action_mask(
                    &data,
                    &mut bench_mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS],
                );
                let legal: Vec<usize> = bench_mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &ok)| ok.then_some(i))
                    .collect();
                b_st.step(&data, legal[st_rng.gen_range(legal.len())]);
            }

            {
                let net = PolicyValueNet::new_with_arch(Device::Cpu, model_arch);
                let cpu_net = cpu_net_from_model(&net);
                let mut lp_out = vec![0.0f32; batch * NUM_ACTIONS];
                let mut v_out = vec![0.0f32; batch];
                let mut pr_out = vec![0.0f32; batch];
                let mut pc_out = vec![0.0f32; batch];
                let mut pnd_out = vec![0.0f32; batch];
                cpu_net.infer_batch_full(
                    &bench_obs,
                    &bench_mask,
                    batch,
                    &mut lp_out,
                    &mut v_out,
                    &mut pr_out,
                    &mut pc_out,
                    &mut pnd_out,
                );
                let t0 = Instant::now();
                for _ in 0..iters {
                    cpu_net.infer_batch_full(
                        &bench_obs,
                        &bench_mask,
                        batch,
                        &mut lp_out,
                        &mut v_out,
                        &mut pr_out,
                        &mut pc_out,
                        &mut pnd_out,
                    );
                }
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "NN bench (CpuNet full, 200x256=51.2k fwd): {dt:.3}s ({:.0} samples/s)",
                    total_samples / dt
                );

                let t1 = Instant::now();
                for _ in 0..iters {
                    cpu_net.infer_batch_actor(&bench_obs, &bench_mask, batch, &mut lp_out);
                }
                let dt_a = t1.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "NN bench (CpuNet actor, 200x256=51.2k fwd): {dt_a:.3}s ({:.0} samples/s)",
                    total_samples / dt_a
                );

                let t2 = Instant::now();
                for _ in 0..iters {
                    cpu_net.infer_batch_critic(
                        &bench_obs,
                        batch,
                        &mut v_out,
                        &mut pr_out,
                        &mut pc_out,
                        &mut pnd_out,
                    );
                }
                let dt_c = t2.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "NN bench (CpuNet critic, 200x256=51.2k fwd): {dt_c:.3}s ({:.0} samples/s)",
                    total_samples / dt_c
                );

                // Batch-size sweep (seq for search, par for rollout/eval) to verify BLAS threshold & chunking.
                for &bs in &[2usize, 4, 8, 12, 16, 24, 32, 48, 128, 256] {
                    let reps = (16_384 / bs).max(32);
                    let n_tot = (bs * reps) as f64;
                    let ts_a = Instant::now();
                    for _ in 0..reps {
                        cpu_net.infer_batch_actor_seq(&bench_obs, &bench_mask, bs, &mut lp_out);
                    }
                    let seq_a = n_tot / ts_a.elapsed().as_secs_f64().max(1e-6);
                    let ts_c = Instant::now();
                    for _ in 0..reps {
                        cpu_net.infer_batch_critic_seq(
                            &bench_obs,
                            bs,
                            &mut v_out,
                            &mut pr_out,
                            &mut pc_out,
                            &mut pnd_out,
                        );
                    }
                    let seq_c = n_tot / ts_c.elapsed().as_secs_f64().max(1e-6);
                    let tp_a = Instant::now();
                    for _ in 0..reps {
                        cpu_net.infer_batch_actor(&bench_obs, &bench_mask, bs, &mut lp_out);
                    }
                    let par_a = n_tot / tp_a.elapsed().as_secs_f64().max(1e-6);
                    println!(
                        "  CpuNet bs={bs:3}: seq_act={seq_a:7.0} s/s  seq_crt={seq_c:7.0} s/s  par_act={par_a:7.0} s/s"
                    );
                }
            }

            for dev in [Device::Cpu, Device::Cuda(0), Device::Mps] {
                if matches!(dev, Device::Cuda(_)) && !tch::Cuda::is_available() {
                    continue;
                }
                if dev == Device::Mps && !tch::utils::has_mps() {
                    continue;
                }
                let net = PolicyValueNet::new_with_arch(dev, model_arch);
                let obs = Tensor::from_slice(&bench_obs)
                    .view([batch as i64, OBS_DIM as i64])
                    .to_device(dev);
                let mask = Tensor::from_slice(&bench_mask)
                    .view([batch as i64, NUM_ACTIONS as i64])
                    .to_device(dev);
                let _ = tch::no_grad(|| net.forward_all(&obs, &mask));
                let t0 = Instant::now();
                tch::no_grad(|| {
                    for _ in 0..iters {
                        let (lp, _, v, rnd_l, clr_l, nd_l) = net.forward_all(&obs, &mask);
                        let _ = f64::try_from((v + rnd_l + clr_l + nd_l).sum(tch::Kind::Float));
                        let _ = lp;
                    }
                });
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "NN bench ({dev:?}, 200x256=51.2k latency-bound sync fwd): {dt:.3}s ({:.0} samples/s)",
                    total_samples / dt
                );

                // Realistic GPU training-step throughput (Critic fwd+bwd+FlatAdamW at B=2048 & 4096).
                if dev != Device::Cpu {
                    let mut opt = crate::optim::FlatAdamW::new(&net.critic_vs, 1.0e-4);
                    let edges = crate::model::make_value_bin_edges(dev);
                    for &tb in &[2048usize, 4096] {
                        let t_obs =
                            Tensor::randn([tb as i64, OBS_DIM as i64], (tch::Kind::Float, dev));
                        let t_ret = Tensor::zeros([tb as i64], (tch::Kind::Float, dev));
                        let t_y = Tensor::full([tb as i64], 0.5, (tch::Kind::Float, dev));
                        // Warmup
                        for _ in 0..3 {
                            let (vl, rl, cl, nl) = net.forward_critic_logits(&t_obs);
                            let tp = crate::model::hl_gauss_targets(&t_ret, &edges);
                            let loss = -(tp * vl.log_softmax(-1, tch::Kind::Float))
                                .sum_dim_intlist([-1].as_slice(), false, tch::Kind::Float)
                                .mean(tch::Kind::Float)
                                + (rl - &t_y).square().mean(tch::Kind::Float)
                                + (cl - &t_y).square().mean(tch::Kind::Float)
                                + (nl - &t_y).square().mean(tch::Kind::Float);
                            opt.backward_step(&loss, 1e-4, 0.5);
                        }
                        if matches!(dev, Device::Cuda(_)) {
                            tch::Cuda::synchronize(0);
                        } else {
                            let _ = f64::try_from(t_ret.sum(tch::Kind::Float));
                        }
                        let steps = 20usize;
                        let ts = Instant::now();
                        for _ in 0..steps {
                            let (vl, rl, cl, nl) = net.forward_critic_logits(&t_obs);
                            let tp = crate::model::hl_gauss_targets(&t_ret, &edges);
                            let loss = -(tp * vl.log_softmax(-1, tch::Kind::Float))
                                .sum_dim_intlist([-1].as_slice(), false, tch::Kind::Float)
                                .mean(tch::Kind::Float)
                                + (rl - &t_y).square().mean(tch::Kind::Float)
                                + (cl - &t_y).square().mean(tch::Kind::Float)
                                + (nl - &t_y).square().mean(tch::Kind::Float);
                            opt.backward_step(&loss, 1e-4, 0.5);
                        }
                        if matches!(dev, Device::Cuda(_)) {
                            tch::Cuda::synchronize(0);
                        } else {
                            let _ = f64::try_from(t_ret.sum(tch::Kind::Float));
                        }
                        let ms = ts.elapsed().as_secs_f64() * 1000.0 / (steps as f64);
                        println!(
                            "  Train bench ({dev:?} critic B={tb:4}, fwd+bwd+FlatAdamW): {ms:.2} ms/step ({:.0} samples/s)",
                            (tb as f64) * 1000.0 / ms
                        );
                    }
                }
            }
        }
        Command::Train {
            steps,
            envs,
            rollout_steps,
            minibatch_size,
            device,
            lr,
            ent_start,
            ent_end,
            eval_every,
            eval_episodes,
            seed,
            arch,
            resume,
            out_dir,
            snapshot_mode,
            snapshot_bank,
            cliff_bench,
        } => {
            let dev = select_device(&device)?;
            let model_arch = arch.map(ModelArch::from);
            let cliff_states = match cliff_bench {
                Some(ref p) => crate::snapshot_bank::load_cliff_bench_jsonl(p, &data)?,
                None => Vec::new(),
            };
            println!(
                "Starting PPO training on {dev:?}: Challenge Lv.1->20, steps={steps}, envs={envs}, rollout={rollout_steps}, mb={minibatch_size}, arch={arch:?}, snapshot_mode={snapshot_mode:?}, cliff_bench={}",
                cliff_states.len()
            );
            let cfg = TrainConfig {
                total_steps: steps,
                num_envs: envs,
                rollout_steps,
                device: dev,
                lr,
                gae_lambda: 0.95,
                epochs: 3,
                minibatch_size,
                clip_eps: 0.2,
                value_coef: 1.0,
                clear_coef: 1.0,
                ent_start,
                ent_end,
                eval_every_updates: eval_every,
                eval_episodes,
                seed,
                arch: model_arch,
                out_dir,
                snapshot_mode,
                snapshot_bank_path: snapshot_bank,
                cliff_states,
            };
            run_training(&data, &cfg, resume.as_deref())?;
        }
        Command::Distill {
            iters,
            policy_episodes,
            anchor_episodes,
            epochs,
            batch_size,
            device,
            lr,
            eval_episodes,
            seed,
            resume,
            out_dir,
            crn_roots,
            crn_seeds,
            snapshot_bank,
            cliff_bench,
        } => {
            validate_distill_cli_args(crn_roots, crn_seeds)?;
            let dev = select_device(&device)?;
            let cliff_states = if let Some(ref p) = cliff_bench {
                let states = load_cliff_bench_jsonl(p, &data)?;
                println!(
                    "Loaded {} Track-B cliff bench states from {}",
                    states.len(),
                    p.display()
                );
                states
            } else {
                Vec::new()
            };
            println!(
                "Starting AlphaZero PVI distillation on {dev:?}: Challenge Lv.1->20, iters={iters}, pol_eps={policy_episodes}, anchor_eps={anchor_episodes}, epochs={epochs}, crn_roots={crn_roots}, crn_seeds={crn_seeds}, resume={}",
                resume.display()
            );
            let cfg = DistillConfig {
                iters,
                policy_episodes,
                anchor_episodes,
                epochs,
                batch_size,
                device: dev,
                lr,
                eval_episodes,
                seed,
                out_dir,
                crn_roots,
                crn_seeds,
                snapshot_bank_path: snapshot_bank,
                cliff_states,
            };
            run_distillation(&data, &cfg, &resume)?;
        }
        Command::DistillStudent {
            teacher,
            student_arch,
            resume_student,
            rounds,
            episodes,
            epochs,
            batch_size,
            device,
            lr,
            eval_episodes,
            seed,
            out_dir,
            snapshot_bank,
            cliff_bench,
            export_pukey,
        } => {
            let dev = select_device(&device)?;
            let cliff_states = if let Some(ref p) = cliff_bench {
                let states = load_cliff_bench_jsonl(p, &data)?;
                println!(
                    "Loaded {} Track-B cliff bench states from {}",
                    states.len(),
                    p.display()
                );
                states
            } else {
                Vec::new()
            };
            let s_arch: ModelArch = student_arch.into();
            println!(
                "Starting Stage-3 stationary Student distillation on {dev:?}: rounds={rounds}, episodes={episodes}, epochs={epochs}, batch_size={batch_size}, student_arch={student_arch:?}, teacher={}",
                teacher.display()
            );
            let cfg = StudentDistillConfig {
                teacher_path: teacher,
                student_arch: s_arch,
                resume_student,
                rounds,
                episodes,
                epochs,
                batch_size,
                device: dev,
                lr,
                eval_episodes,
                seed,
                out_dir,
                snapshot_bank_path: snapshot_bank,
                cliff_states,
                export_pukey,
            };
            let report = run_student_distillation(&data, &cfg)?;
            println!(
                "Student distillation finished: teacher_clr={:.1}% best_stu_clr={:.1}% kl={:.4}->{:.4} crit={:.4}->{:.4} top1={:.1}% dataset={}",
                report.teacher_eval.clear_rate * 100.0,
                report.best_student_eval.clear_rate * 100.0,
                report.initial_actor_kl,
                report.final_actor_kl,
                report.initial_critic_loss,
                report.final_critic_loss,
                report.final_top1_agree * 100.0,
                report.dataset_size,
            );
        }
        Command::Eval {
            mode,
            model,
            episodes,
            sims,
            device,
            seed,
            autopsy,
            trace_from_round,
            cliff_bench,
        } => {
            let dev = select_device(&device)?;
            let net_opt = if let Some(path) = &model {
                let net = PolicyValueNet::load_from_path(path, dev, None)?;
                eprintln!("Loaded {} ({:?})", path.display(), net.arch());
                Some(net)
            } else {
                None
            };
            let cliff_states = if let Some(ref p) = cliff_bench {
                let states = load_cliff_bench_jsonl(p, &data)?;
                eprintln!(
                    "Loaded {} Track-B cliff bench states from {}",
                    states.len(),
                    p.display()
                );
                Some(states)
            } else {
                None
            };

            let modes = match mode {
                EvalModeArg::Random => vec![AgentMode::Random],
                EvalModeArg::Policy => vec![AgentMode::Policy],
                EvalModeArg::Search => vec![AgentMode::Search],
                EvalModeArg::Mcts => vec![AgentMode::Mcts(sims)],
                EvalModeArg::All => {
                    let mut v = vec![AgentMode::Random];
                    if net_opt.is_some() {
                        v.push(AgentMode::Policy);
                        v.push(AgentMode::Search);
                    }
                    v
                }
            };

            for m in modes {
                let s = eval_agent(
                    &data,
                    m,
                    net_opt.as_ref(),
                    episodes,
                    seed,
                    autopsy,
                    trace_from_round,
                );
                println!("{}", serde_json::to_string_pretty(&s)?);
                if let Some(ref cstates) = cliff_states {
                    let cs = eval_cliff_snapshots(&data, net_opt.as_ref(), cstates, m, seed);
                    eprintln!("{}", format_cliff_summary(&cs));
                    println!("{}", serde_json::to_string_pretty(&cs)?);
                }
            }
        }
        Command::Diagnose {
            model,
            episodes,
            search_episodes,
            device,
            seed,
        } => {
            let dev = select_device(&device)?;
            let net = PolicyValueNet::load_from_path(&model, dev, None)?;
            println!("Loaded {} ({:?})", model.display(), net.arch());
            diagnose_model(&data, &net, episodes, search_episodes, seed);
        }
        Command::ExportWeights { model, out } => {
            let net = PolicyValueNet::load_from_path(&model, Device::Cpu, None)?;
            println!("Loaded {} ({:?})", model.display(), net.arch());
            let (bytes, max_diff) = export_and_verify_pukey(&data, &net, &out)?;
            println!(
                "Exported {} ({bytes} bytes), verified roundtrip parity max_diff={max_diff:.3e}",
                out.display()
            );
        }
        Command::BuildCliffBench {
            out,
            count,
            seed,
            model,
            device,
        } => {
            build_cliff_bench(&data, &out, count, seed, model.as_deref(), &device)?;
        }
        Command::ThinkTrain {
            steps,
            envs,
            rollout_steps,
            minibatch_size,
            max_train_k,
            bptt_steps,
            eval_ks,
            device,
            lr,
            ent_start,
            ent_end,
            eval_every,
            eval_episodes,
            seed,
            d_model,
            attn_heads,
            ffn_dim,
            resume,
            out_dir,
            snapshot_mode,
            snapshot_bank,
        } => {
            let dev = select_device(&device)?;
            let mut parsed_eval_ks = parse_ks_csv(&eval_ks)?;
            parsed_eval_ks.sort_unstable();
            parsed_eval_ks.dedup();
            let arch = resolve_think_arch(resume.as_deref(), d_model, attn_heads, ffn_dim)?;
            let cfg = ThinkTrainConfig {
                total_steps: steps,
                num_envs: envs,
                rollout_steps,
                minibatch_size,
                max_train_k,
                bptt_steps,
                eval_ks: parsed_eval_ks,
                device: dev,
                lr,
                gae_lambda: 0.95,
                epochs: 3,
                clip_eps: 0.2,
                value_coef: 1.0,
                clear_coef: 1.0,
                ent_start,
                ent_end,
                eval_every_updates: eval_every,
                eval_episodes,
                seed,
                arch,
                out_dir,
                snapshot_mode,
                snapshot_bank_path: snapshot_bank,
                resume_path: resume,
            };
            run_think_training(&data, &cfg)?;
        }
        Command::ThinkEval {
            model,
            episodes,
            ks,
            adaptive_kl,
            adaptive_max_k,
            device,
            seed,
        } => {
            let dev = select_device(&device)?;
            let parsed_ks = parse_ks_csv(&ks)?;
            run_think_eval(
                &data,
                &model,
                dev,
                episodes,
                parsed_ks,
                adaptive_kl,
                adaptive_max_k,
                seed,
            )?;
        }
    }
    Ok(())
}

const EXPECTED_MASKED_LP: f32 = -1.0e9;

fn check_pukey_parity(
    mask: &[bool],
    lp_orig: &[f32],
    lp_reloaded: &[f32],
    crit_orig: [f32; 4],
    crit_reloaded: [f32; 4],
) -> Result<f32> {
    if mask.len() != NUM_ACTIONS || lp_orig.len() != NUM_ACTIONS || lp_reloaded.len() != NUM_ACTIONS
    {
        bail!(
            "Exported .pukey parity check slice length mismatch: mask={}, orig={}, reloaded={}, expected={}",
            mask.len(),
            lp_orig.len(),
            lp_reloaded.len(),
            NUM_ACTIONS
        );
    }
    let mut max_diff = 0.0f32;
    for a in 0..NUM_ACTIONS {
        let orig = lp_orig[a];
        let rel = lp_reloaded[a];
        if !orig.is_finite() || !rel.is_finite() {
            bail!(
                "Exported .pukey actor parity non-finite at action {a}: orig={orig}, reloaded={rel}"
            );
        }
        if !mask[a] {
            if orig != EXPECTED_MASKED_LP || rel != EXPECTED_MASKED_LP {
                bail!(
                    "Exported .pukey masked actor sentinel mismatch at action {a}: orig={orig}, reloaded={rel}, expected={EXPECTED_MASKED_LP}"
                );
            }
        } else {
            let d = (orig - rel).abs();
            if !d.is_finite() || d > 1e-6 {
                bail!(
                    "Exported .pukey actor parity mismatch at action {a}: orig={orig}, reloaded={rel}, diff={d}"
                );
            }
            max_diff = max_diff.max(d);
        }
    }
    for (idx, (&orig, &rel)) in crit_orig.iter().zip(crit_reloaded.iter()).enumerate() {
        if !orig.is_finite() || !rel.is_finite() {
            bail!(
                "Exported .pukey critic parity non-finite at head {idx}: orig={orig}, reloaded={rel}"
            );
        }
        let d = (orig - rel).abs();
        if !d.is_finite() || d > 1e-6 {
            bail!(
                "Exported .pukey critic parity mismatch at head {idx}: orig={orig}, reloaded={rel}, diff={d}"
            );
        }
        max_diff = max_diff.max(d);
    }
    Ok(max_diff)
}

pub(crate) fn export_and_verify_pukey(
    data: &GameData,
    net: &PolicyValueNet,
    out: &Path,
) -> Result<(u64, f32)> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let cpu_net = cpu_net_from_model(net);
    cpu_net.save_pukey(out)?;
    let reloaded = CpuNet::load_pukey(out)?;
    if reloaded.arch() != net.arch() {
        bail!(
            "Exported .pukey arch mismatch: expected {:?}, got {:?}",
            net.arch(),
            reloaded.arch()
        );
    }

    let st = ChallengeState::new(data, 1);
    let mut obs = vec![0.0f32; OBS_DIM];
    let mut mask = vec![false; NUM_ACTIONS];
    st.write_obs(data, &mut obs);
    st.legal_action_mask(data, &mut mask);

    let mut lp_orig = vec![0.0f32; NUM_ACTIONS];
    let mut lp_reloaded = vec![0.0f32; NUM_ACTIONS];
    cpu_net.infer_actor_one_tls(&obs, &mask, &mut lp_orig);
    reloaded.infer_actor_one_tls(&obs, &mask, &mut lp_reloaded);

    let (mut v0, mut r0, mut c0, mut n0) = ([0.0f32; 1], [0.0f32; 1], [0.0f32; 1], [0.0f32; 1]);
    let (mut v1, mut r1, mut c1, mut n1) = ([0.0f32; 1], [0.0f32; 1], [0.0f32; 1], [0.0f32; 1]);
    cpu_net.infer_batch_critic_seq(&obs, 1, &mut v0, &mut r0, &mut c0, &mut n0);
    reloaded.infer_batch_critic_seq(&obs, 1, &mut v1, &mut r1, &mut c1, &mut n1);

    let max_diff = check_pukey_parity(
        &mask,
        &lp_orig,
        &lp_reloaded,
        [v0[0], r0[0], c0[0], n0[0]],
        [v1[0], r1[0], c1[0], n1[0]],
    )?;
    Ok((std::fs::metadata(out)?.len(), max_diff))
}

fn fill_explore_random(
    data: &GameData,
    states: &mut Vec<ChallengeState>,
    target: usize,
    seed: u64,
) {
    let mut attempt = 0u64;
    while states.len() < target && attempt < 16 {
        let need = target - states.len();
        let batch_seed = seed.wrapping_add(attempt.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let extra = generate_explore_random(data, need, batch_seed);
        if extra.is_empty() {
            break;
        }
        states.extend(extra.into_iter().take(need));
        attempt += 1;
    }
}

fn build_cliff_bench(
    data: &GameData,
    out: &Path,
    count: usize,
    seed: u64,
    model_path: Option<&Path>,
    device_str: &str,
) -> Result<()> {
    build_cliff_bench_with_filler(
        data,
        out,
        count,
        seed,
        model_path,
        device_str,
        fill_explore_random,
    )
}

fn build_cliff_bench_with_filler<F>(
    data: &GameData,
    out: &Path,
    count: usize,
    seed: u64,
    model_path: Option<&Path>,
    device_str: &str,
    mut fill_fn: F,
) -> Result<()>
where
    F: FnMut(&GameData, &mut Vec<ChallengeState>, usize, u64),
{
    if count == 0 || count > MAX_CLIFF_BENCH_COUNT {
        bail!("cliff bench count must be in 1..={MAX_CLIFF_BENCH_COUNT}, got {count}");
    }

    let mut collected: Vec<ChallengeState> = Vec::with_capacity(count);
    if let Some(path) = model_path {
        let dev = select_device(device_str)?;
        let net = PolicyValueNet::load_from_path(path, dev, None)?;
        let cpu_net = cpu_net_from_model(&net);
        let rewind_cap = count / 2;
        let crisis_cap = count / 4;
        let max_episodes = (count * 4).clamp(64, 1024);
        let chunk_size = 64usize;

        let mut rewinds: Vec<ChallengeState> = Vec::new();
        let mut crises: Vec<ChallengeState> = Vec::new();
        let mut ep_start = 0usize;
        while ep_start < max_episodes && (rewinds.len() < rewind_cap || crises.len() < crisis_cap) {
            let ep_end = (ep_start + chunk_size).min(max_episodes);
            let batch_out: Vec<(Vec<ChallengeState>, Vec<ChallengeState>)> = (ep_start..ep_end)
                .into_par_iter()
                .map(|ep_idx| {
                    let mut st = ChallengeState::new(data, seed.wrapping_add(ep_idx as u64));
                    let mut round_history: VecDeque<ChallengeState> = VecDeque::with_capacity(16);
                    round_history.push_back(st.clone());
                    let mut round_start_snap = st.clone();
                    let mut ep_rewinds = Vec::new();
                    let mut ep_crises = Vec::new();
                    let mut obs = [0.0f32; OBS_DIM];
                    let mut mask = [false; NUM_ACTIONS];
                    let mut lp = [0.0f32; NUM_ACTIONS];

                    while !st.is_terminal() {
                        st.legal_action_mask(data, &mut mask);
                        let mut legal_cnt = 0usize;
                        let mut first_act = 0usize;
                        for (i, &ok) in mask.iter().enumerate() {
                            if ok {
                                if legal_cnt == 0 {
                                    first_act = i;
                                }
                                legal_cnt += 1;
                                if legal_cnt > 1 {
                                    break;
                                }
                            }
                        }
                        let act = if legal_cnt <= 1 {
                            first_act
                        } else {
                            st.write_obs(data, &mut obs);
                            cpu_net.infer_actor_one_tls(&obs, &mask, &mut lp);
                            select_greedy_action(&st, &lp, &mask)
                        };
                        let cur_round = st.round;
                        let res = st.step(data, act);
                        if res.player_busted {
                            let mut picked: Option<&ChallengeState> = None;
                            for snap in &round_history {
                                let delta = cur_round.saturating_sub(snap.round);
                                if !snap.is_terminal() && (3..=15).contains(&delta) {
                                    picked = Some(snap);
                                }
                            }
                            if let Some(rw) = picked {
                                ep_rewinds.push(rw.clone());
                            }
                            if (10..=98).contains(&round_start_snap.round)
                                && !round_start_snap.is_terminal()
                            {
                                ep_crises.push(round_start_snap.clone());
                            }
                            round_start_snap = st.clone();
                        } else if res.round_advanced {
                            round_start_snap = st.clone();
                            if !st.is_terminal() {
                                if round_history.len() >= 16 {
                                    round_history.pop_front();
                                }
                                round_history.push_back(st.clone());
                                if (10..=98).contains(&st.round) && st.lp == 0 {
                                    ep_crises.push(st.clone());
                                }
                            }
                        }
                    }
                    (ep_rewinds, ep_crises)
                })
                .collect();

            for (rw, cr) in batch_out {
                for s in rw {
                    if rewinds.len() < rewind_cap {
                        rewinds.push(s);
                    }
                }
                for s in cr {
                    if crises.len() < crisis_cap {
                        crises.push(s);
                    }
                }
            }
            ep_start = ep_end;
        }

        collected.extend(rewinds.into_iter().take(rewind_cap));
        let rem_for_crisis = count.saturating_sub(collected.len()).min(crisis_cap);
        collected.extend(crises.into_iter().take(rem_for_crisis));
        fill_fn(data, &mut collected, count, seed);
    } else {
        fill_fn(data, &mut collected, count, seed);
    }

    if collected.len() != count {
        bail!(
            "cliff bench generation shortfall: got {}, expected {}",
            collected.len(),
            count
        );
    }

    for (idx, st) in collected.iter().enumerate() {
        if st.is_terminal() {
            bail!("cliff bench state at index {idx} is terminal");
        }
        st.validate(data)?;
    }

    save_cliff_bench_jsonl(&collected, out)?;
    let mut b = [0usize; 4];
    for st in &collected {
        match st.round {
            1..=9 => b[0] += 1,
            10..=25 => b[1] += 1,
            26..=55 => b[2] += 1,
            _ => b[3] += 1,
        }
    }
    println!(
        "Saved {} Track-B cliff bench states to {} [R1-9={}, R10-25={}, R26-55={}, R56-98={}]",
        collected.len(),
        out.display(),
        b[0],
        b[1],
        b[2],
        b[3],
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_engine::cpu_infer::CpuScratch;
    use pukey_engine::search;
    use pukey_sim::action::{Action, CardKind};
    use pukey_sim::belief::BoardBelief;
    use pukey_sim::state::{
        FAM_DOUBLE, HandBuf, HandCard, Phase, TRICK_CHECK, TRICK_COOL_OFF, TRICK_DOUBLE_FIST,
        TRICK_HEAVEN_OR_HELL, TRICK_PUKEY_KISS,
    };

    #[test]
    fn model_forward_shapes_and_masking() {
        use crate::model::NUM_VALUE_BINS;
        use pukey_sim::{
            GLOBAL_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET,
        };

        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let obs = Tensor::randn([4, OBS_DIM as i64], (tch::Kind::Float, Device::Cpu));
        let mut mask_raw = [false; 4 * NUM_ACTIONS];
        mask_raw[0] = true;
        mask_raw[NUM_ACTIONS + 2] = true;
        mask_raw[2 * NUM_ACTIONS + Action::LeaveSoulShop.to_index()] = true;
        mask_raw[3 * NUM_ACTIONS + 24] = true;
        let mask_t = Tensor::from_slice(&mask_raw).view([4, NUM_ACTIONS as i64]);
        let (lp, v_logits, vals, rnd_l, clr_l, nd_l) =
            tch::no_grad(|| net.forward_all(&obs, &mask_t));
        assert_eq!(lp.size(), [4, NUM_ACTIONS as i64]);
        assert_eq!(v_logits.size(), [4, NUM_VALUE_BINS]);
        assert_eq!(vals.size(), [4]);
        assert_eq!(rnd_l.size(), [4]);
        assert_eq!(clr_l.size(), [4]);
        assert_eq!(nd_l.size(), [4]);
        let probs = lp.exp();
        let row_sums =
            Vec::<f32>::try_from(&probs.sum_dim_intlist([-1].as_slice(), false, tch::Kind::Float))
                .unwrap();
        for s in row_sums {
            assert!((s - 1.0).abs() < 1e-4, "row sum={s}");
        }
        let illegal_prob = probs.double_value(&[0, 1]);
        assert!(illegal_prob < 1e-6);

        // Verify slot & offer permutation equivariance across both PolicyValueNet and CpuNet,
        // plus GROUP_DECAY (2D weights) vs GROUP_NO_DECAY (biases & LayerNorms).
        for vs in [&net.actor_vs, &net.critic_vs] {
            let vars = vs.variables_.lock().unwrap();
            for v in &vars.trainable_variables {
                let expected_group = if v.tensor.size().len() >= 2 {
                    crate::model::GROUP_DECAY
                } else {
                    crate::model::GROUP_NO_DECAY
                };
                assert_eq!(v.group, expected_group);
            }
        }

        let mut obs_vec = vec![0.2f32; OBS_DIM];
        for s in 0..3 {
            let base = GLOBAL_DIM + s * SLOT_DIM;
            for j in 0..SLOT_DIM {
                obs_vec[base + j] = (s as f32 + 1.0) * 0.1 + (j as f32) * 0.01;
            }
            obs_vec[base + SLOT_INTACT_OFFSET] = 1.0;
            let ob = GLOBAL_DIM + 3 * SLOT_DIM + s * OFFER_DIM;
            for j in 0..OFFER_DIM {
                obs_vec[ob + j] = (s as f32 + 1.0) * 0.05 + (j as f32) * 0.005;
            }
            obs_vec[ob + OFFER_PRESENT_OFFSET] = 1.0;
        }
        let mut swapped_slot = obs_vec.clone();
        for j in 0..SLOT_DIM {
            swapped_slot.swap(GLOBAL_DIM + j, GLOBAL_DIM + 2 * SLOT_DIM + j);
        }
        let mut swapped_offer = obs_vec.clone();
        for j in 0..OFFER_DIM {
            swapped_offer.swap(
                GLOBAL_DIM + 3 * SLOT_DIM + j,
                GLOBAL_DIM + 3 * SLOT_DIM + 2 * OFFER_DIM + j,
            );
        }
        let all_legal = [true; NUM_ACTIONS * 3];
        let mut tri_obs = Vec::with_capacity(OBS_DIM * 3);
        tri_obs.extend_from_slice(&obs_vec);
        tri_obs.extend_from_slice(&swapped_slot);
        tri_obs.extend_from_slice(&swapped_offer);
        let (tri_lp, tri_v, tri_r, tri_c, tri_nd) = net.infer_batch_full(&tri_obs, &all_legal, 3);
        let cpu_net = cpu_net_from_model(&net);
        let mut cpu_lp = vec![0.0f32; NUM_ACTIONS * 3];
        let mut cpu_v = [0.0f32; 3];
        let mut cpu_r = [0.0f32; 3];
        let mut cpu_c = [0.0f32; 3];
        let mut cpu_nd = [0.0f32; 3];
        cpu_net.infer_batch_full(
            &tri_obs,
            &all_legal,
            3,
            &mut cpu_lp,
            &mut cpu_v,
            &mut cpu_r,
            &mut cpu_c,
            &mut cpu_nd,
        );

        for (lp, v, r, c, nd) in [
            (&tri_lp[..], &tri_v[..], &tri_r[..], &tri_c[..], &tri_nd[..]),
            (&cpu_lp[..], &cpu_v[..], &cpu_r[..], &cpu_c[..], &cpu_nd[..]),
        ] {
            assert!((v[0] - v[1]).abs() < 1e-4 && (v[0] - v[2]).abs() < 1e-4);
            assert!((r[0] - r[1]).abs() < 1e-4 && (r[0] - r[2]).abs() < 1e-4);
            assert!((c[0] - c[1]).abs() < 1e-4 && (c[0] - c[2]).abs() < 1e-4);
            assert!((nd[0] - nd[1]).abs() < 1e-4 && (nd[0] - nd[2]).abs() < 1e-4);
            for action_type in 0..6 {
                let a0 = 9 + action_type * 3;
                let a2 = 9 + action_type * 3 + 2;
                assert!((lp[a0] - lp[NUM_ACTIONS + a2]).abs() < 1e-4);
                assert!((lp[a2] - lp[NUM_ACTIONS + a0]).abs() < 1e-4);
            }
            assert!((lp[44] - lp[2 * NUM_ACTIONS + 46]).abs() < 1e-4);
            assert!((lp[46] - lp[2 * NUM_ACTIONS + 44]).abs() < 1e-4);
            assert!((lp[47] - lp[2 * NUM_ACTIONS + 47]).abs() < 1e-4);
        }
    }

    #[cfg(test)]
    struct UniqueTempDir(PathBuf);

    #[cfg(test)]
    impl UniqueTempDir {
        fn new(prefix: &str) -> Self {
            static DIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let base = std::env::temp_dir();
            let pid = std::process::id();
            for _ in 0..64 {
                let seq = DIR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dir = base.join(format!("{prefix}_{pid}_{seq}"));
                match std::fs::create_dir(&dir) {
                    Ok(()) => return Self(dir),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("failed to create unique test dir {}: {e}", dir.display()),
                }
            }
            panic!("failed to create unique test dir with prefix {prefix} after 64 attempts");
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    #[cfg(test)]
    impl Drop for UniqueTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn ppo_smoke_training_step() {
        let data = GameData::load_default().unwrap();
        let tmp_dir = UniqueTempDir::new("pukey_ppo_smoke");
        let cfg = TrainConfig {
            total_steps: 512,
            num_envs: 8,
            rollout_steps: 32,
            device: Device::Cpu,
            lr: 3e-4,
            gae_lambda: 0.95,
            epochs: 2,
            minibatch_size: 128,
            clip_eps: 0.2,
            value_coef: 1.0,
            clear_coef: 1.0,
            ent_start: 0.01,
            ent_end: 0.01,
            eval_every_updates: 1,
            eval_episodes: 2,
            seed: 77,
            arch: None,
            out_dir: tmp_dir.path().to_path_buf(),
            snapshot_mode: SnapshotMode::Baseline,
            snapshot_bank_path: None,
            cliff_states: Vec::new(),
        };
        run_training(&data, &cfg, None).expect("ppo smoke training completes");
        let ckpt = tmp_dir.path().join("best.ot");
        assert!(ckpt.exists());
        run_training(&data, &cfg, Some(&ckpt)).expect("ppo resume training completes");
    }

    #[test]
    fn ppo_v9_snapshot_bank_twins_and_cliff_eval_smoke() {
        let data = GameData::load_default().unwrap();
        let tmp_dir = UniqueTempDir::new("pukey_ppo_v9_smoke");
        let cliff_states = crate::snapshot_bank::generate_explore_random(&data, 8, 999);
        assert!(!cliff_states.is_empty());
        let expected_cliff_n = cliff_states.len();

        let cfg = TrainConfig {
            total_steps: 1024,
            num_envs: 8,
            rollout_steps: 64,
            device: Device::Cpu,
            lr: 3e-4,
            gae_lambda: 0.95,
            epochs: 2,
            minibatch_size: 128,
            clip_eps: 0.2,
            value_coef: 1.0,
            clear_coef: 1.0,
            ent_start: 0.01,
            ent_end: 0.01,
            eval_every_updates: 1,
            eval_episodes: 2,
            seed: 88,
            arch: None,
            out_dir: tmp_dir.path().to_path_buf(),
            snapshot_mode: SnapshotMode::V9,
            snapshot_bank_path: None,
            cliff_states: cliff_states.clone(),
        };
        run_training(&data, &cfg, None).expect("v9 ppo smoke training completes");

        let bank_path = tmp_dir.path().join("snapshot_bank.jsonl");
        let best_ot = tmp_dir.path().join("best.ot");
        let cliff_metrics_path = tmp_dir.path().join("cliff_metrics.json");
        let latest_cliff_metrics_path = tmp_dir.path().join("latest_cliff_metrics.json");
        assert!(best_ot.exists());
        assert!(bank_path.exists());
        assert!(cliff_metrics_path.exists());
        assert!(latest_cliff_metrics_path.exists());

        let reloaded_bank =
            crate::snapshot_bank::SnapshotBank::load_jsonl(&bank_path, &data).unwrap();
        assert_eq!(reloaded_bank.explore_random_len(), 256);

        let cliff_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cliff_metrics_path).unwrap()).unwrap();
        assert_eq!(
            cliff_json["snapshots"].as_u64().unwrap() as usize,
            expected_cliff_n
        );

        let resume_cfg = TrainConfig {
            total_steps: 512,
            snapshot_bank_path: Some(bank_path),
            ..cfg
        };
        run_training(&data, &resume_cfg, Some(&best_ot))
            .expect("v9 ppo training with preloaded snapshot_bank completes");
    }

    #[test]
    fn belief_search_picks_lethal_guaranteed_glass() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Round 99 (final round, lp = 0): Slot 0 is guaranteed suicide -> P_clear = 0.0.
        // Slot 1 (Water) or Slot 2 (Hellmouth) gives Fam 50% chance to drink Slot 0 and win
        // (1.0) plus 50% surviving leaf P_clear >> 0.0.
        let mut st = ChallengeState::new(&data, 1);
        st.round = 99;
        st.phase = Phase::SelectGlass;
        st.lp = 0;
        st.player_alcohol = 0;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 2;
        st.fam_alcohol_max = 6;
        let hell = data.hellspirytus_idx as u8;
        let water = data.water_idx as u8;
        let mouth = 0u8;
        st.glass_drinks = [hell, water, mouth];
        st.glass_mult = [2, 1, 1];
        st.glass_opened = [true, true, true];
        st.belief = BoardBelief::from_dealt([hell, water, mouth]);
        st.belief.observe_original_slot(0, hell);
        st.belief.observe_original_slot(1, water);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert_ne!(chosen, Action::SelectGlass(0).to_index());
        assert!(
            chosen == Action::SelectGlass(1).to_index()
                || chosen == Action::SelectGlass(2).to_index()
        );
    }

    #[test]
    fn search_trick_phase_avoids_double_fist_suicide_with_pukey_kiss() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Reproduce guaranteed bust without Pukey Kiss: pl=64/69 with 3x +5 drinks.
        // Double-Fist (+5 halved or +10 full) and EndTrickPhase (+5) all >= 69 bust;
        // only UsePukeyKiss redirects turn intoxication to Fam and avoids the bust.
        let mut st = ChallengeState::new(&data, 20007);
        st.round = 60;
        st.phase = Phase::TrickPhase;
        st.player_level = 20;
        st.max_lp = 3;
        st.lp = 3;
        st.player_alcohol = 65;
        st.player_alcohol_max = 69;
        st.fam_alcohol = 102;
        st.fam_alcohol_max = 134;
        st.skill_ranks = [3; pukey_sim::data::NUM_ACTIVE_TRICKS];
        let beelz = 7u8; // ID 110 Beelzebourbon (+5)
        st.glass_drinks = [beelz, beelz, beelz];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([beelz, beelz, beelz]);
        st.belief.observe_original_slot(0, beelz);
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_PUKEY_KISS as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert_ne!(chosen, Action::UseDoubleFist.to_index());
        assert_eq!(chosen, Action::UsePukeyKiss.to_index());
    }

    #[test]
    fn search_select_glass_never_sacrifices_lp_when_safe_glass_exists() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Even with lp=3 (full lives), Zero-Death search marks any bust branch p_nd=0.0,
        // never picking the lethal Hellspirytus glass when a safe Water/Hellmouth glass exists.
        let mut st = ChallengeState::new(&data, 1);
        st.round = 50;
        st.phase = Phase::SelectGlass;
        st.player_level = 20;
        st.max_lp = 3;
        st.lp = 3;
        st.player_alcohol = 30;
        st.player_alcohol_max = 34;
        st.fam_alcohol = 10;
        st.fam_alcohol_max = 100;
        let hell = data.hellspirytus_idx as u8;
        let water = data.water_idx as u8;
        let mouth = 0u8;
        st.glass_drinks = [hell, water, mouth];
        st.glass_opened = [true, true, true];
        st.belief = BoardBelief::from_dealt([hell, water, mouth]);
        st.belief.observe_original_slot(0, hell);
        st.belief.observe_original_slot(1, water);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert_ne!(chosen, Action::SelectGlass(0).to_index());
    }

    #[test]
    fn search_all_phases_return_legal_actions() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));
        let mut mask = [false; NUM_ACTIONS];

        let check_legal = |st: &ChallengeState, mask: &mut [bool]| {
            st.legal_action_mask(&data, mask);
            let act = search::select_best_action(&data, &cpu_net, st);
            assert!(
                mask[act],
                "illegal action {act} chosen in phase {:?}",
                st.phase
            );
        };

        // 1. BoardReroll
        let st_br = ChallengeState::new(&data, 10);
        check_legal(&st_br, &mut mask);

        // 2. TrickPhase
        let mut st_tr = st_br.clone();
        st_tr.phase = Phase::TrickPhase;
        check_legal(&st_tr, &mut mask);

        // 3. SelectGlass
        let mut st_sg = st_br.clone();
        st_sg.phase = Phase::SelectGlass;
        check_legal(&st_sg, &mut mask);

        // 4. DiscardExcess
        let mut st_de = st_br.clone();
        st_de.phase = Phase::DiscardExcess;
        while st_de.hand.len() <= st_de.hand_limit as usize {
            st_de.hand.push(HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            });
        }
        check_legal(&st_de, &mut mask);

        // 5. FamRuleSuggest
        let mut st_fr = st_br.clone();
        st_fr.phase = Phase::FamRuleSuggest;
        st_fr.set_pending_fam_rules(&[FAM_DOUBLE]);
        st_fr.pending_fam_base_cost = 50;
        check_legal(&st_fr, &mut mask);

        // 6. SoulShop
        let mut st_ss = st_br;
        st_ss.phase = Phase::SoulShop;
        st_ss.shop_searches_left = 2;
        st_ss.coins = 300;
        st_ss.shop_offers = [Some(0), Some(1), Some(2)];
        check_legal(&st_ss, &mut mask);
    }

    #[test]
    fn search_board_reroll_and_fam_rule_evaluate_nonzero_branches() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));
        let mut mask = [false; NUM_ACTIONS];

        let mut st_br = ChallengeState::new(&data, 77);
        st_br.round = 85;
        st_br.free_changes_left = 1;
        st_br.phase = Phase::BoardReroll;
        st_br.legal_action_mask(&data, &mut mask);
        let dec_br = search::select_action_for_distill(&data, &cpu_net, &st_br);
        assert!(mask[dec_br.action]);
        let sum_br: f32 = dec_br.pi.iter().sum();
        assert!((sum_br - 1.0).abs() < 1e-4, "BoardReroll pi sum={sum_br}");
        for (i, &p) in dec_br.pi.iter().enumerate() {
            assert!(p == 0.0 || mask[i], "illegal pi mass at {i}");
        }

        let mut st_fr = ChallengeState::new(&data, 88);
        st_fr.round = 85;
        st_fr.phase = Phase::FamRuleSuggest;
        st_fr.set_pending_fam_rules(&[FAM_DOUBLE]);
        st_fr.pending_fam_base_cost = 50;
        st_fr.legal_action_mask(&data, &mut mask);
        let dec_fr = search::select_action_for_distill(&data, &cpu_net, &st_fr);
        assert!(mask[dec_fr.action]);
        let sum_fr: f32 = dec_fr.pi.iter().sum();
        assert!(
            (sum_fr - 1.0).abs() < 1e-4,
            "FamRuleSuggest pi sum={sum_fr}"
        );
        for (i, &p) in dec_fr.pi.iter().enumerate() {
            assert!(p == 0.0 || mask[i], "illegal pi mass at {i}");
        }
    }

    #[test]
    fn distill_smoke_iteration() {
        let data = GameData::load_default().unwrap();
        let tmp = UniqueTempDir::new("pukey_distill_smoke");

        let init_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let probe = Tensor::zeros([1, OBS_DIM as i64], (tch::Kind::Float, Device::Cpu));
        let mask_probe = Tensor::ones([1, NUM_ACTIONS as i64], (tch::Kind::Bool, Device::Cpu));
        let resume = tmp.path().join("init.ot");
        init_net.save(&resume).unwrap();

        let cfg = DistillConfig {
            iters: 1,
            policy_episodes: 4,
            anchor_episodes: 1,
            epochs: 1,
            batch_size: 64,
            device: Device::Cpu,
            lr: 1.5e-4,
            eval_episodes: 2,
            seed: 42,
            out_dir: tmp.path().to_path_buf(),
            crn_roots: 4,
            crn_seeds: 2,
            snapshot_bank_path: None,
            cliff_states: Vec::new(),
        };
        run_distillation(&data, &cfg, &resume).unwrap();
        assert!(tmp.path().join("latest.ot").exists());
        assert!(tmp.path().join("best.ot").exists());
        assert!(tmp.path().join("best_metrics.json").exists());
        assert!(tmp.path().join("snapshot_bank.jsonl").exists());

        let mut after_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        after_net.load(&tmp.path().join("latest.ot")).unwrap();
        let (lp, vl, v, r, c, nd) = tch::no_grad(|| after_net.forward_all(&probe, &mask_probe));
        assert!(bool::try_from(&lp.isfinite().all()).unwrap());
        assert!(bool::try_from(&vl.isfinite().all()).unwrap());
        assert!(bool::try_from(&v.isfinite().all()).unwrap());
        assert!(bool::try_from(&r.isfinite().all()).unwrap());
        assert!(bool::try_from(&c.isfinite().all()).unwrap());
        assert!(bool::try_from(&nd.isfinite().all()).unwrap());
    }

    #[test]
    fn distill_v9_snapshot_bank_crn_and_cliff_eval() {
        let data = GameData::load_default().unwrap();
        let tmp = UniqueTempDir::new("pukey_distill_v9_cliff_smoke");

        let init_net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let resume = tmp.path().join("init.ot");
        init_net.save(&resume).unwrap();

        let cliff_states = generate_explore_random(&data, 4, 777_001);
        assert_eq!(cliff_states.len(), 4);

        let cfg = DistillConfig {
            iters: 1,
            policy_episodes: 4,
            anchor_episodes: 1,
            epochs: 1,
            batch_size: 64,
            device: Device::Cpu,
            lr: 1.5e-4,
            eval_episodes: 2,
            seed: 99,
            out_dir: tmp.path().to_path_buf(),
            crn_roots: 0,
            crn_seeds: 8,
            snapshot_bank_path: None,
            cliff_states,
        };
        run_distillation(&data, &cfg, &resume).unwrap();

        let bank_path = tmp.path().join("snapshot_bank.jsonl");
        assert!(bank_path.exists());
        let loaded_bank =
            crate::snapshot_bank::SnapshotBank::load_jsonl(&bank_path, &data).unwrap();
        assert!(loaded_bank.explore_random_len() >= 128);

        let cliff_metrics_path = tmp.path().join("cliff_metrics.json");
        assert!(cliff_metrics_path.exists());
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&cliff_metrics_path).unwrap()).unwrap();
        assert_eq!(json["agent"].as_str(), Some("policy"));
        assert_eq!(json["snapshots"].as_u64(), Some(4));
        for key in [
            "rescue_clear_rate",
            "clean_rescue_rate",
            "round_survival_rate",
            "mean_rounds_gained",
            "mean_turns_per_round",
            "wall_secs",
        ] {
            let val = json[key].as_f64().unwrap();
            assert!(val.is_finite(), "cliff metric {key} is not finite: {val}");
        }
    }

    #[test]
    fn build_cliff_bench_roundtrip_and_eval() {
        let data = GameData::load_default().unwrap();
        let tmp = UniqueTempDir::new("pukey_build_cliff_bench_smoke");

        let bench_path = tmp.path().join("cliff_bench.jsonl");
        build_cliff_bench(&data, &bench_path, 8, 9_200_001, None, "cpu").unwrap();
        let loaded = load_cliff_bench_jsonl(&bench_path, &data).unwrap();
        assert_eq!(loaded.len(), 8);
        for st in &loaded {
            assert!(!st.is_terminal());
            st.validate(&data).unwrap();
        }

        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let rand_sum = eval_cliff_snapshots(&data, None, &loaded, AgentMode::Random, 42);
        let pol_sum = eval_cliff_snapshots(&data, Some(&net), &loaded, AgentMode::Policy, 42);
        for s in [&rand_sum, &pol_sum] {
            assert_eq!(s.snapshots, 8);
            assert!(s.rescue_clear_rate.is_finite());
            assert!(s.clean_rescue_rate.is_finite());
            assert!(s.round_survival_rate.is_finite());
            assert!(s.mean_rounds_gained.is_finite());
            assert!(s.mean_turns_per_round.is_finite());
        }

        // Also exercise model-guided build_cliff_bench path.
        let model_path = tmp.path().join("init.ot");
        net.save(&model_path).unwrap();
        let model_bench_path = tmp.path().join("cliff_bench_model.jsonl");
        build_cliff_bench(
            &data,
            &model_bench_path,
            6,
            9_200_002,
            Some(&model_path),
            "cpu",
        )
        .unwrap();
        let loaded_model = load_cliff_bench_jsonl(&model_bench_path, &data).unwrap();
        assert_eq!(loaded_model.len(), 6);
        for st in &loaded_model {
            assert!(!st.is_terminal());
            st.validate(&data).unwrap();
        }
    }

    #[test]
    fn build_cliff_bench_rejects_out_of_range_counts_and_shortfalls() {
        let data = GameData::load_default().unwrap();
        let tmp = UniqueTempDir::new("pukey_build_cliff_bench_bounds");
        let missing_path = tmp.path().join("should_not_exist.jsonl");

        for bad_count in [0usize, MAX_CLIFF_BENCH_COUNT + 1, usize::MAX] {
            assert!(
                build_cliff_bench(&data, &missing_path, bad_count, 123, None, "cpu").is_err(),
                "expected count={bad_count} to fail before allocation"
            );
            assert!(!missing_path.exists());
        }

        // Shortfall without model must fail without creating or overwriting destination.
        let existing_path = tmp.path().join("existing.jsonl");
        std::fs::write(&existing_path, "keep-me\n").unwrap();
        let err_no_model = build_cliff_bench_with_filler(
            &data,
            &existing_path,
            4,
            123,
            None,
            "cpu",
            |d, states, _target, seed| {
                states.push(ChallengeState::new(d, seed));
            },
        );
        assert!(err_no_model.is_err());
        assert_eq!(
            std::fs::read_to_string(&existing_path).unwrap(),
            "keep-me\n"
        );

        // Shortfall after model harvesting (rewind_cap=4, crisis_cap=2 => <=6 < 8) must also fail
        // without creating the destination file.
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let model_path = tmp.path().join("init.ot");
        net.save(&model_path).unwrap();
        let shortfall_model_out = tmp.path().join("shortfall_after_model.jsonl");
        let err_with_model = build_cliff_bench_with_filler(
            &data,
            &shortfall_model_out,
            8,
            9_200_003,
            Some(&model_path),
            "cpu",
            |_d, _states, _target, _seed| {},
        );
        assert!(err_with_model.is_err());
        assert!(!shortfall_model_out.exists());
    }

    #[test]
    fn search_discard_excess_keeps_survival_tricks_at_lv1_danger() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Reproduce R9 T4 danger DiscardExcess: lv=1, pl=13/15, lp=0, hand_limit=2,
        // hand=[HoH, DL1 x4, Check]. Keeping DL1x2 (-2) still loses if dealt +5 next turn,
        // while keeping [Check, HoH] enables 2-ply Check -> HoH(Water) escape on T5.
        let mut st = ChallengeState::new(&data, 20034);
        st.round = 9;
        st.turn_in_round = 4;
        st.phase = Phase::DiscardExcess;
        st.player_level = 1;
        st.hand_limit = 2;
        st.max_lp = 0;
        st.lp = 0;
        st.player_alcohol = 13;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 16;
        st.fam_alcohol_max = 23;
        st.coins = 280;
        st.fam_rule_gauge = 0;
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::DemonsLiver(1),
                remain_turns: 2,
                sealed: false,
            },
            HandCard {
                kind: CardKind::DemonsLiver(1),
                remain_turns: 2,
                sealed: false,
            },
            HandCard {
                kind: CardKind::DemonsLiver(1),
                remain_turns: 2,
                sealed: false,
            },
            HandCard {
                kind: CardKind::DemonsLiver(1),
                remain_turns: 2,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert_eq!(
            chosen,
            Action::DiscardCardType(CardKind::DemonsLiver(1)).to_index(),
            "must discard Demon's Liver Lv.1 instead of Check/HoH in R9* danger zone"
        );
    }

    #[test]
    fn search_board_reroll_rerolls_lethal_majority_strong_board() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Reproduce R9 T5 lethal BoardReroll: lv=1, pl=13/15, lp=0, coins=310,
        // hand=[DL1, DL1], glasses=[+5, +5, +1] (AcceptBoard has 66.7% instant bust,
        // while exact 4-pattern stratified Expectimax reroll drops expected bust to 50.0%).
        let mut st = ChallengeState::new(&data, 20034);
        st.round = 9;
        st.turn_in_round = 5;
        st.phase = Phase::BoardReroll;
        st.player_level = 1;
        st.hand_limit = 2;
        st.max_lp = 0;
        st.lp = 0;
        st.player_alcohol = 13;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 16;
        st.fam_alcohol_max = 23;
        st.coins = 310;
        st.free_changes_left = 0;
        st.reroll_count = 1;
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::DemonsLiver(1),
                remain_turns: 1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::DemonsLiver(1),
                remain_turns: 1,
                sealed: false,
            },
        ]);
        let strong = 7u8; // +5 Beelzebourbon
        let weak = 0u8; // +1 Hellmouth
        st.glass_drinks = [strong, strong, weak];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1; 3];
        st.belief = BoardBelief::from_dealt([strong, strong, weak]);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert_eq!(chosen, Action::RerollBoard.to_index());
    }

    #[test]
    fn search_board_reroll_rerolls_r1_two_strong_suicide_board() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Reproduce seed=20038 R1 T3: lv=1, pl=10/15, lp=0, coins=300,
        // hand=[Double-Fist], glasses=[+1, +5, +5] (AcceptBoard has 66.7% instant bust;
        // stratified 4-pattern Expectimax deterministically gives 50.0% < 66.7% -> RerollBoard).
        let mut st = ChallengeState::new(&data, 20038);
        st.round = 1;
        st.turn_in_round = 3;
        st.phase = Phase::BoardReroll;
        st.player_level = 1;
        st.hand_limit = 2;
        st.max_lp = 0;
        st.lp = 0;
        st.player_alcohol = 10;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 2;
        st.fam_alcohol_max = 6;
        st.coins = 300;
        st.free_changes_left = 0;
        st.reroll_count = 0;
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        let strong = 1u8; // +5 Hellquila
        let weak = 0u8; // +1 Hellmouth
        st.glass_drinks = [weak, strong, strong];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1; 3];
        st.belief = BoardBelief::from_dealt([weak, strong, strong]);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert_eq!(chosen, Action::RerollBoard.to_index());
    }

    #[test]
    fn kl_policy_improvement_preserves_prior_on_uniform_utility() {
        let data = GameData::load_default().unwrap();
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // Three unopened identical Water glasses have exact equal utility and identical class
        // signature, so KL policy improvement must assign uniform 1/3 probability across all 3.
        let mut st = ChallengeState::new(&data, 11);
        st.phase = Phase::SelectGlass;
        st.player_alcohol = 0;
        st.player_alcohol_max = 20;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 20;
        let water = data.water_idx as u8;
        st.glass_drinks = [water, water, water];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.belief = BoardBelief::from_dealt([water, water, water]);

        let dec = search::select_action_for_distill(&data, &cpu_net, &st);
        for s in 24..=26 {
            assert!(
                (dec.pi[s] - (1.0 / 3.0)).abs() < 1e-4,
                "expected uniform 1/3 symmetry on identical slots, got {:?}",
                &dec.pi[24..27]
            );
        }
    }

    #[test]
    fn trick_phase_finds_two_ply_check_then_hoh_water_escape() {
        let data = GameData::load_default().unwrap();
        tch::manual_seed(777);
        let cpu_net = cpu_net_from_model(&PolicyValueNet::new_with_arch(
            Device::Cpu,
            ModelArch::STUDENT_256,
        ));

        // pl=14/15, lp=0, fam=253/258 (R99), board=[Water(-3), +1, +5] all unopened,
        // hand=[Check, HoH(Lv.3: 100% water)].
        // Checking first guarantees 0% bust (2-ply Check -> HoH(Water) on a non-+5 slot) AND
        // preserves the sole lethal +5 glass in 100% of worlds (50.0% immediate R99 clear),
        // strictly dominating blind HoH(Water) (which destroys the +5 glass 1/3 of the time ->
        // only 33.3% R99 clear) and EndTrickPhase (66.7% fatal bust).
        let mut st = ChallengeState::new(&data, 22);
        st.round = 99;
        st.phase = Phase::TrickPhase;
        st.player_level = 20;
        st.lp = 0;
        st.max_lp = 0;
        st.player_alcohol = 14;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 253;
        st.fam_alcohol_max = 258;
        st.coins = 300;
        st.skill_ranks = [3; pukey_sim::data::NUM_ACTIVE_TRICKS];
        let water = data.water_idx as u8; // -3
        let mouth = 0u8; // +1
        let beelz = 7u8; // +5
        st.glass_drinks = [water, mouth, beelz];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.belief = BoardBelief::from_dealt([water, mouth, beelz]);
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        let chosen = search::select_best_action(&data, &cpu_net, &st);
        assert!(
            matches!(chosen, 9..=11),
            "expected Check first before blind HoH in 2-ply danger board, got {chosen}"
        );
    }

    #[test]
    fn fam_rule_suggest_no_fake_zero_bust_exploit() {
        let data = GameData::load_default().unwrap();
        let mut net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        // Slightly bias AcceptFamRule over ChangeFamRule when both outcomes have equal bust=1.0.
        tch::no_grad(|| {
            if let Some(bs) = &mut net.actor_fam_rule.bs {
                bs.copy_(&Tensor::from_slice(&[1.0f32, 0.0]));
            }
        });
        let cpu_net = cpu_net_from_model(&net);

        // Direction A: pl=13/15, FAM_DOUBLE makes even +1 deal +2 (100% bust on all patterns),
        // whereas ChangeFamRule can replace FAM_DOUBLE with non-doubling rules (<100% bust).
        let mut st_escape = ChallengeState::new(&data, 33);
        st_escape.round = 10;
        st_escape.phase = Phase::FamRuleSuggest;
        st_escape.lp = 0;
        st_escape.player_alcohol = 13;
        st_escape.player_alcohol_max = 15;
        st_escape.fam_alcohol = 10;
        st_escape.fam_alcohol_max = 30;
        st_escape.coins = 500;
        st_escape.set_pending_fam_rules(&[FAM_DOUBLE]);
        st_escape.pending_fam_base_cost = 50;
        st_escape.hand.clear();
        assert_eq!(
            search::select_action_for_distill(&data, &cpu_net, &st_escape).action,
            Action::ChangeFamRule.to_index()
        );

        // Direction B (anti-exploit): pl=14/15, lp=0, fam=0/999, +4 BadBuzz -> even Water
        // (-3 + 4 = +1) deals >= 15 (100% bust on BOTH AcceptFamRule and EVERY ChangeFamRule
        // proposal). Without fake Leaf(bust=0.0), search never wastes coins on ChangeFamRule!
        let mut st_doomed = st_escape;
        st_doomed.player_alcohol = 14;
        st_doomed.fam_alcohol = 0;
        st_doomed.fam_alcohol_max = 999;
        st_doomed.hand_limit = 4;
        st_doomed.hand.clear();
        for _ in 0..4 {
            st_doomed.hand.push(HandCard {
                kind: CardKind::BadBuzz,
                remain_turns: 2,
                sealed: false,
            });
        }
        assert_eq!(
            search::select_action_for_distill(&data, &cpu_net, &st_doomed).action,
            Action::AcceptFamRule.to_index()
        );
    }

    #[test]
    fn soul_shop_credits_all_slots_and_no_log_gap_pruning() {
        let data = GameData::load_default().unwrap();
        let mut net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        // Heavily bias actor toward LeaveSoulShop (-0.03 vs Buy -4.2) — far beyond old 2.3 gap.
        tch::no_grad(|| {
            let _ = net.actor_shop_decision.ws.fill_(0.0);
            if let Some(bs) = &mut net.actor_shop_decision.bs {
                bs.copy_(&Tensor::from_slice(&[-3.5f32, 0.0]));
            }
        });
        let cpu_net = cpu_net_from_model(&net);

        let mut st = ChallengeState::new(&data, 44);
        st.phase = Phase::SoulShop;
        st.shop_searches_left = 2;
        st.coins = 500;
        st.shop_offers = [Some(0), Some(0), None]; // Identical offers in slots 0 and 1.

        let dec = search::select_action_for_distill(&data, &cpu_net, &st);
        assert!(
            dec.pi[44] > 1e-4 && dec.pi[45] > 1e-4,
            "Buy offers must not be pruned by log-gap heuristic (pi={:?})",
            &dec.pi[44..48]
        );
        assert!(
            (dec.pi[44] - dec.pi[45]).abs() < 1e-5,
            "identical offers must receive equal credit (pi[44]={}, pi[45]={})",
            dec.pi[44],
            dec.pi[45]
        );
    }

    #[test]
    fn no_additive_head_collapse_select_glass_and_soul_shop() {
        use pukey_sim::{
            GLOBAL_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET,
        };
        use tch::nn::OptimizerConfig;

        let mut net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);

        // 1. SelectGlass: keep slot features identical, vary only global context.
        let mut obs_a = vec![0.0f32; OBS_DIM];
        let mut obs_b = vec![0.0f32; OBS_DIM];
        obs_a[2] = 1.0; // Phase::SelectGlass
        obs_b[2] = 1.0;
        obs_a[6..22].fill(0.1);
        obs_a[22..38].fill(0.9);
        obs_b[6..22].fill(0.9);
        obs_b[22..38].fill(0.1);
        for s in 0..3 {
            let base = GLOBAL_DIM + s * SLOT_DIM;
            obs_a[base + SLOT_INTACT_OFFSET] = 1.0;
            obs_a[base + 20] = (s as f32) * 0.25;
            obs_a[base + 21] = (2 - s) as f32 * 0.3;
            obs_b[base + SLOT_INTACT_OFFSET] = 1.0;
            obs_b[base + 20] = obs_a[base + 20];
            obs_b[base + 21] = obs_a[base + 21];
        }
        let mut sg_mask = [false; NUM_ACTIONS * 2];
        for s in 24..27 {
            sg_mask[s] = true;
            sg_mask[NUM_ACTIONS + s] = true;
        }
        let mut sg_pair = Vec::with_capacity(OBS_DIM * 2);
        sg_pair.extend_from_slice(&obs_a);
        sg_pair.extend_from_slice(&obs_b);

        // Verify SelectGlass produces non-zero gradient on actor_trunk.in_proj weights.
        let obs_t = Tensor::from_slice(&obs_a).view([1, OBS_DIM as i64]);
        let mask_t = Tensor::from_slice(&sg_mask[..NUM_ACTIONS]).view([1, NUM_ACTIONS as i64]);
        let lp_t = net.forward_actor(&obs_t, &mask_t);
        let loss = lp_t.select(1, 24).sum(tch::Kind::Float);
        net.actor_trunk.in_proj.ws.zero_grad();
        loss.backward();
        let trunk_grad = net
            .actor_trunk
            .in_proj
            .ws
            .grad()
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            trunk_grad > 1e-6,
            "SelectGlass must backprop non-zero gradient into actor trunk (got {trunk_grad})"
        );

        // 2. SoulShop: keep offer features identical, vary only global context.
        let mut shop_a = vec![0.0f32; OBS_DIM];
        let mut shop_b = vec![0.0f32; OBS_DIM];
        shop_a[5] = 1.0; // Phase::SoulShop
        shop_b[5] = 1.0;
        shop_a[6..22].fill(0.15);
        shop_a[22..38].fill(0.85);
        shop_b[6..22].fill(0.85);
        shop_b[22..38].fill(0.15);
        for k in 0..3 {
            let ob = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
            shop_a[ob + OFFER_PRESENT_OFFSET] = 1.0;
            shop_a[ob + 2] = (k as f32 + 1.0) * 0.3;
            shop_a[ob + 12 + k] = 1.0;
            shop_b[ob + OFFER_PRESENT_OFFSET] = 1.0;
            shop_b[ob + 2] = shop_a[ob + 2];
            shop_b[ob + 12 + k] = 1.0;
        }
        let mut ss_mask = [false; NUM_ACTIONS * 2];
        for a in 44..48 {
            ss_mask[a] = true;
            ss_mask[NUM_ACTIONS + a] = true;
        }
        let mut ss_pair = Vec::with_capacity(OBS_DIM * 2);
        ss_pair.extend_from_slice(&shop_a);
        ss_pair.extend_from_slice(&shop_b);

        // Take 5 gradient steps trying to reverse pairwise preference across contexts;
        // an additive head mathematically cancels `h_a` and stays pinned at 0.0 forever.
        let mut opt = tch::nn::AdamW::default()
            .build(&net.actor_vs, 1e-2)
            .unwrap();
        let sg_obs_t = Tensor::from_slice(&sg_pair).view([2, OBS_DIM as i64]);
        let sg_mask_t = Tensor::from_slice(&sg_mask).view([2, NUM_ACTIONS as i64]);
        let ss_obs_t = Tensor::from_slice(&ss_pair).view([2, OBS_DIM as i64]);
        let ss_mask_t = Tensor::from_slice(&ss_mask).view([2, NUM_ACTIONS as i64]);
        for _ in 0..5 {
            let lp_sg = net.forward_actor(&sg_obs_t, &sg_mask_t);
            let sg_gap = (lp_sg.select(1, 24).get(0) - lp_sg.select(1, 25).get(0))
                - (lp_sg.select(1, 24).get(1) - lp_sg.select(1, 25).get(1));
            let lp_ss = net.forward_actor(&ss_obs_t, &ss_mask_t);
            let ss_gap = (lp_ss.select(1, 44).get(0) - lp_ss.select(1, 45).get(0))
                - (lp_ss.select(1, 44).get(1) - lp_ss.select(1, 45).get(1));
            let obj = -(sg_gap + ss_gap);
            opt.zero_grad();
            obj.backward();
            opt.step();
        }

        let (lp_sg, _, _, _, _) = net.infer_batch_full(&sg_pair, &sg_mask, 2);
        let diff_a = lp_sg[24] - lp_sg[25];
        let diff_b = lp_sg[NUM_ACTIONS + 24] - lp_sg[NUM_ACTIONS + 25];
        assert!(
            (diff_a - diff_b).abs() > 0.05,
            "SelectGlass pairwise preference must be context-expressive (diff_a={diff_a}, diff_b={diff_b})"
        );

        let (lp_ss, _, _, _, _) = net.infer_batch_full(&ss_pair, &ss_mask, 2);
        let sdiff_a = lp_ss[44] - lp_ss[45];
        let sdiff_b = lp_ss[NUM_ACTIONS + 44] - lp_ss[NUM_ACTIONS + 45];
        assert!(
            (sdiff_a - sdiff_b).abs() > 0.05,
            "SoulShop offer preference must be context-expressive (sdiff_a={sdiff_a}, sdiff_b={sdiff_b})"
        );
    }

    #[test]
    fn masked_padding_zero_leakage() {
        use pukey_sim::{
            GLOBAL_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET,
        };

        tch::manual_seed(202);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        // Explicitly set non-zero LayerNorm biases to test worst-case LayerNorm(bias) leakage.
        tch::no_grad(|| {
            for trunk in [&net.actor_trunk, &net.critic_trunk] {
                for ln in [
                    &trunk.attn_ln,
                    &trunk.attn_q_ln,
                    &trunk.attn_k_ln,
                    &trunk.tok_ffn_ln,
                    &trunk.ffn1.ln,
                    &trunk.ffn2.ln,
                    &trunk.final_ln,
                ] {
                    if let Some(bs) = &ln.bs {
                        let _ = bs.shallow_clone().fill_(0.75);
                    }
                }
            }
        });

        let mut clean = vec![0.0f32; OBS_DIM];
        clean[5] = 1.0;
        clean[10] = 0.4;
        // Offers 0 and 1 present; offer 2 absent; all 3 slots absent.
        for k in 0..2 {
            let ob = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
            clean[ob + OFFER_PRESENT_OFFSET] = 1.0;
            clean[ob + 2] = 0.5;
        }

        let mut dirty = clean.clone();
        // Inject extreme garbage into inactive slots (0..3) and inactive offer 2, keeping flags = 0.
        for s in 0..3 {
            let sb = GLOBAL_DIM + s * SLOT_DIM;
            for j in 0..SLOT_DIM {
                if j != SLOT_INTACT_OFFSET {
                    dirty[sb + j] = if (s + j) % 2 == 0 { 123.4 } else { -987.6 };
                }
            }
        }
        let ob2 = GLOBAL_DIM + 3 * SLOT_DIM + 2 * OFFER_DIM;
        for j in 0..OFFER_DIM {
            if j != OFFER_PRESENT_OFFSET {
                dirty[ob2 + j] = 42.0;
            }
        }

        let mut mask = [false; NUM_ACTIONS * 2];
        mask[44] = true;
        mask[45] = true;
        mask[47] = true;
        mask[NUM_ACTIONS + 44] = true;
        mask[NUM_ACTIONS + 45] = true;
        mask[NUM_ACTIONS + 47] = true;

        let mut pair = Vec::with_capacity(OBS_DIM * 2);
        pair.extend_from_slice(&clean);
        pair.extend_from_slice(&dirty);
        let (lp, v, r, c, nd) = net.infer_batch_full(&pair, &mask, 2);
        assert!(
            (v[0] - v[1]).abs() < 1e-5,
            "value leaked: {} vs {}",
            v[0],
            v[1]
        );
        assert!(
            (r[0] - r[1]).abs() < 1e-5,
            "round prob leaked: {} vs {}",
            r[0],
            r[1]
        );
        assert!(
            (c[0] - c[1]).abs() < 1e-5,
            "clear leaked: {} vs {}",
            c[0],
            c[1]
        );
        assert!(
            (nd[0] - nd[1]).abs() < 1e-5,
            "nd leaked: {} vs {}",
            nd[0],
            nd[1]
        );
        for a in [44, 45, 47] {
            assert!(
                (lp[a] - lp[NUM_ACTIONS + a]).abs() < 1e-5,
                "action {a} leaked: {} vs {}",
                lp[a],
                lp[NUM_ACTIONS + a]
            );
        }

        let cpu_net = cpu_net_from_model(&net);
        let mut cpu_lp = vec![0.0f32; NUM_ACTIONS * 2];
        let mut cpu_v = [0.0f32; 2];
        let mut cpu_r = [0.0f32; 2];
        let mut cpu_c = [0.0f32; 2];
        let mut cpu_nd = [0.0f32; 2];
        cpu_net.infer_batch_full(
            &pair,
            &mask,
            2,
            &mut cpu_lp,
            &mut cpu_v,
            &mut cpu_r,
            &mut cpu_c,
            &mut cpu_nd,
        );
        assert!((cpu_v[0] - cpu_v[1]).abs() < 1e-5);
        assert!((cpu_r[0] - cpu_r[1]).abs() < 1e-5);
        assert!((cpu_c[0] - cpu_c[1]).abs() < 1e-5);
        assert!((cpu_nd[0] - cpu_nd[1]).abs() < 1e-5);
        for a in [44, 45, 47] {
            assert!((cpu_lp[a] - cpu_lp[NUM_ACTIONS + a]).abs() < 1e-5);
        }

        // Also test all 3 offers invalid (slots 0..3 intact, offers 0..3 all garbage with flag=0).
        let mut board_clean = vec![0.0f32; OBS_DIM];
        board_clean[2] = 1.0;
        for s in 0..3 {
            let sb = GLOBAL_DIM + s * SLOT_DIM;
            board_clean[sb + SLOT_INTACT_OFFSET] = 1.0;
            board_clean[sb + 20] = 0.2 * (s as f32);
        }
        let mut board_dirty = board_clean.clone();
        for k in 0..3 {
            let ob = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
            for j in 0..OFFER_DIM {
                if j != OFFER_PRESENT_OFFSET {
                    board_dirty[ob + j] = if (k + j) % 2 == 0 { 88.8 } else { -777.7 };
                }
            }
        }
        let mut bmask = [false; NUM_ACTIONS * 2];
        for s in 24..27 {
            bmask[s] = true;
            bmask[NUM_ACTIONS + s] = true;
        }
        let mut bpair = Vec::with_capacity(OBS_DIM * 2);
        bpair.extend_from_slice(&board_clean);
        bpair.extend_from_slice(&board_dirty);
        let (blp, bv, br, bc, bnd) = net.infer_batch_full(&bpair, &bmask, 2);
        assert!((bv[0] - bv[1]).abs() < 1e-5);
        assert!((br[0] - br[1]).abs() < 1e-5);
        assert!((bc[0] - bc[1]).abs() < 1e-5);
        assert!((bnd[0] - bnd[1]).abs() < 1e-5);
        for s in 24..27 {
            assert!((blp[s] - blp[NUM_ACTIONS + s]).abs() < 1e-5);
        }
        cpu_net.infer_batch_full(
            &bpair,
            &bmask,
            2,
            &mut cpu_lp,
            &mut cpu_v,
            &mut cpu_r,
            &mut cpu_c,
            &mut cpu_nd,
        );
        assert!((cpu_v[0] - cpu_v[1]).abs() < 1e-5);
        assert!((cpu_r[0] - cpu_r[1]).abs() < 1e-5);
        assert!((cpu_c[0] - cpu_c[1]).abs() < 1e-5);
        assert!((cpu_nd[0] - cpu_nd[1]).abs() < 1e-5);
        for s in 24..27 {
            assert!((cpu_lp[s] - cpu_lp[NUM_ACTIONS + s]).abs() < 1e-5);
        }
    }

    #[test]
    fn hierarchical_policy_unbiased_init_and_two_stage_greedy() {
        use crate::model::select_greedy_action;

        tch::manual_seed(303);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let mut obs = vec![0.0f32; OBS_DIM];
        obs[1] = 1.0;

        // TrickPhase with EndTrickPhase + 3x UseCheck legal: verify total Check family mass ~ End mass (~0.5 each).
        let mut mask_tr = [false; NUM_ACTIONS];
        mask_tr[2] = true;
        mask_tr[9] = true;
        mask_tr[10] = true;
        mask_tr[11] = true;
        let (lp_tr, _, _, _, _) = net.infer_batch_full(&obs, &mask_tr, 1);
        let p_end = lp_tr[2].exp();
        let p_check_fam = lp_tr[9].exp() + lp_tr[10].exp() + lp_tr[11].exp();
        assert!((p_end + p_check_fam - 1.0).abs() < 1e-4);
        assert!(
            (p_check_fam - p_end).abs() < 0.08,
            "3-slot family must not have 3x multiplicity bias at init (p_check={p_check_fam}, p_end={p_end})"
        );

        // Synthetic 2-stage greedy test: TrickPhase End=0.40 vs 3 distinct slots summing to 0.60.
        let data = GameData::load_default().unwrap();
        let mut st_tr = ChallengeState::new(&data, 303);
        st_tr.phase = Phase::TrickPhase;
        st_tr.glass_drinks = [0, 1, 2];
        st_tr.glass_opened = [true, true, true];
        st_tr.glass_mult = [1, 2, 3];
        let mut syn_lp = [-1.0e9f32; NUM_ACTIONS];
        syn_lp[2] = 0.40f32.ln();
        syn_lp[9] = 0.19f32.ln();
        syn_lp[10] = 0.21f32.ln();
        syn_lp[11] = 0.20f32.ln();
        assert_eq!(select_greedy_action(&st_tr, &syn_lp, &mask_tr), 10);

        // SoulShop: Leave=0.40 vs 3 offers summing to 0.60.
        let mut st_ss = ChallengeState::new(&data, 303);
        st_ss.phase = Phase::SoulShop;
        let mut mask_ss = [false; NUM_ACTIONS];
        mask_ss[44] = true;
        mask_ss[45] = true;
        mask_ss[46] = true;
        mask_ss[47] = true;
        let mut ss_lp = [-1.0e9f32; NUM_ACTIONS];
        ss_lp[44] = 0.18f32.ln();
        ss_lp[45] = 0.22f32.ln();
        ss_lp[46] = 0.20f32.ln();
        ss_lp[47] = 0.40f32.ln();
        assert_eq!(select_greedy_action(&st_ss, &ss_lp, &mask_ss), 45);
    }

    #[test]
    fn cpu_net_matches_tch_across_all_phases() {
        let data = GameData::load_default().unwrap();
        tch::manual_seed(404);
        let net = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        // Perturb all LayerNorm biases slightly so LN parity is thoroughly stressed.
        tch::no_grad(|| {
            for trunk in [&net.actor_trunk, &net.critic_trunk] {
                if let Some(bs) = &trunk.attn_ln.bs {
                    let _ = bs.shallow_clone().fill_(0.15);
                }
                if let Some(bs) = &trunk.tok_ffn_ln.bs {
                    let _ = bs.shallow_clone().fill_(-0.12);
                }
                if let Some(bs) = &trunk.final_ln.bs {
                    let _ = bs.shallow_clone().fill_(0.08);
                }
            }
        });
        let cpu_net = cpu_net_from_model(&net);

        // Build explicit states covering all 6 phases.
        let mut st_br = ChallengeState::new(&data, 10);
        st_br.phase = Phase::BoardReroll;
        let mut st_tr = st_br.clone();
        st_tr.phase = Phase::TrickPhase;
        st_tr.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        let mut st_sg = st_tr.clone();
        st_sg.phase = Phase::SelectGlass;
        let mut st_de = st_br.clone();
        st_de.phase = Phase::DiscardExcess;
        while st_de.hand.len() <= st_de.hand_limit as usize {
            st_de.hand.push(HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            });
        }
        let mut st_fr = st_br.clone();
        st_fr.phase = Phase::FamRuleSuggest;
        st_fr.set_pending_fam_rules(&[FAM_DOUBLE]);
        st_fr.pending_fam_base_cost = 50;
        let mut st_ss = st_br.clone();
        st_ss.phase = Phase::SoulShop;
        st_ss.coins = 300;
        st_ss.shop_offers = [Some(0), Some(1), None];

        let states = [
            st_br.clone(),
            st_tr.clone(),
            st_sg.clone(),
            st_de.clone(),
            st_fr.clone(),
            st_ss.clone(),
            st_br,
            st_tr,
            st_sg,
            st_ss,
        ];
        let n = states.len();
        let mut obs_flat = vec![0.0f32; n * OBS_DIM];
        let mut mask_flat = vec![false; n * NUM_ACTIONS];
        for (i, st) in states.iter().enumerate() {
            st.write_obs(&data, &mut obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM]);
            st.legal_action_mask(
                &data,
                &mut mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
            );
        }

        let (tch_lp, tch_v, tch_r, tch_c, tch_nd) = net.infer_batch_full(&obs_flat, &mask_flat, n);
        let mut cpu_lp = vec![0.0f32; n * NUM_ACTIONS];
        let mut cpu_v = vec![0.0f32; n];
        let mut cpu_r = vec![0.0f32; n];
        let mut cpu_c = vec![0.0f32; n];
        let mut cpu_nd = vec![0.0f32; n];
        cpu_net.infer_batch_full(
            &obs_flat,
            &mask_flat,
            n,
            &mut cpu_lp,
            &mut cpu_v,
            &mut cpu_r,
            &mut cpu_c,
            &mut cpu_nd,
        );

        let mut actor_lp = vec![0.0f32; n * NUM_ACTIONS];
        cpu_net.infer_batch_actor(&obs_flat, &mask_flat, n, &mut actor_lp);
        let mut critic_v = vec![0.0f32; n];
        let mut critic_r = vec![0.0f32; n];
        let mut critic_c = vec![0.0f32; n];
        let mut critic_nd = vec![0.0f32; n];
        cpu_net.infer_batch_critic(
            &obs_flat,
            n,
            &mut critic_v,
            &mut critic_r,
            &mut critic_c,
            &mut critic_nd,
        );

        let mut single_scratch = CpuScratch::new();
        let mut single_lp = vec![0.0f32; NUM_ACTIONS];

        for i in 0..n {
            assert!(
                (tch_v[i] - cpu_v[i]).abs() < 1e-4 && (tch_v[i] - critic_v[i]).abs() < 1e-4,
                "phase {i} value mismatch: tch={} cpu={} critic={}",
                tch_v[i],
                cpu_v[i],
                critic_v[i]
            );
            assert!(
                (tch_r[i] - cpu_r[i]).abs() < 1e-4 && (tch_r[i] - critic_r[i]).abs() < 1e-4,
                "phase {i} round mismatch: tch={} cpu={} critic={}",
                tch_r[i],
                cpu_r[i],
                critic_r[i]
            );
            assert!(
                (tch_c[i] - cpu_c[i]).abs() < 1e-4 && (tch_c[i] - critic_c[i]).abs() < 1e-4,
                "phase {i} clear mismatch: tch={} cpu={} critic={}",
                tch_c[i],
                cpu_c[i],
                critic_c[i]
            );
            assert!(
                (tch_nd[i] - cpu_nd[i]).abs() < 1e-4 && (tch_nd[i] - critic_nd[i]).abs() < 1e-4,
                "phase {i} nd mismatch: tch={} cpu={} critic={}",
                tch_nd[i],
                cpu_nd[i],
                critic_nd[i]
            );
            let (sv, sr, sc, snd) = cpu_net.infer_full_one(
                &obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM],
                &mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut single_lp,
                &mut single_scratch,
            );
            assert!((tch_v[i] - sv).abs() < 1e-4);
            assert!((tch_r[i] - sr).abs() < 1e-4);
            assert!((tch_c[i] - sc).abs() < 1e-4);
            assert!((tch_nd[i] - snd).abs() < 1e-4);

            for (a, &slp) in single_lp.iter().enumerate() {
                let idx = i * NUM_ACTIONS + a;
                if mask_flat[idx] {
                    assert!(
                        (tch_lp[idx] - cpu_lp[idx]).abs() < 1e-4
                            && (tch_lp[idx] - actor_lp[idx]).abs() < 1e-4
                            && (tch_lp[idx] - slp).abs() < 1e-4,
                        "phase {i} act {a} lp mismatch: tch={} cpu={} actor={} one={}",
                        tch_lp[idx],
                        cpu_lp[idx],
                        actor_lp[idx],
                        slp
                    );
                } else {
                    assert_eq!(cpu_lp[idx], -1.0e9);
                    assert_eq!(actor_lp[idx], -1.0e9);
                    assert_eq!(slp, -1.0e9);
                }
            }
        }

        // Verify multi-chunk parallel pukey-blas M4 SME path (140 rows with partial tail) matches tch.
        let blas_reps = 14;
        let blas_n = n * blas_reps;
        let mut blas_obs = Vec::with_capacity(blas_n * OBS_DIM);
        let mut blas_mask = Vec::with_capacity(blas_n * NUM_ACTIONS);
        for _ in 0..blas_reps {
            blas_obs.extend_from_slice(&obs_flat);
            blas_mask.extend_from_slice(&mask_flat);
        }
        let mut blas_lp = vec![0.0f32; blas_n * NUM_ACTIONS];
        let mut blas_v = vec![0.0f32; blas_n];
        let mut blas_r = vec![0.0f32; blas_n];
        let mut blas_c = vec![0.0f32; blas_n];
        let mut blas_nd = vec![0.0f32; blas_n];
        cpu_net.infer_batch_full(
            &blas_obs,
            &blas_mask,
            blas_n,
            &mut blas_lp,
            &mut blas_v,
            &mut blas_r,
            &mut blas_c,
            &mut blas_nd,
        );
        for i in 0..blas_n {
            let src = i % n;
            assert!((tch_v[src] - blas_v[i]).abs() < 1e-4);
            assert!((tch_r[src] - blas_r[i]).abs() < 1e-4);
            assert!((tch_c[src] - blas_c[i]).abs() < 1e-4);
            assert!((tch_nd[src] - blas_nd[i]).abs() < 1e-4);
            for a in 0..NUM_ACTIONS {
                let b_idx = i * NUM_ACTIONS + a;
                let s_idx = src * NUM_ACTIONS + a;
                if mask_flat[s_idx] {
                    assert!((tch_lp[s_idx] - blas_lp[b_idx]).abs() < 1e-4);
                } else {
                    assert_eq!(blas_lp[b_idx], -1.0e9);
                }
            }
        }

        // Verify batch=0 no-ops, batch=1 path, partial TrickPhase slot subset, and Leave-only SoulShop.
        let mut empty_lp = Vec::new();
        let mut empty_v = Vec::new();
        let mut empty_r = Vec::new();
        let mut empty_c = Vec::new();
        let mut empty_nd = Vec::new();
        cpu_net.infer_batch_full(
            &[],
            &[],
            0,
            &mut empty_lp,
            &mut empty_v,
            &mut empty_r,
            &mut empty_c,
            &mut empty_nd,
        );
        let (ev_zero, _) = crate::eval::eval_greedy_policy(&data, (&cpu_net).into(), 0, 1, None);
        assert_eq!(ev_zero.episodes, 0);

        let mut special_masks = [false; NUM_ACTIONS * 3];
        special_masks[9] = true; // Partial TrickPhase: UseCheck(0)
        special_masks[14] = true; // UseDemonsBlessing(2)
        special_masks[NUM_ACTIONS + 47] = true; // Leave-only SoulShop
        special_masks[2 * NUM_ACTIONS + 42] = true; // Single-phase FamRuleSuggest: Accept
        special_masks[2 * NUM_ACTIONS + 43] = true; // Single-phase FamRuleSuggest: Change
        let special_obs = &obs_flat[..3 * OBS_DIM];
        let (stch_lp, stch_v, stch_r, stch_c, stch_nd) =
            net.infer_batch_full(special_obs, &special_masks, 3);
        let mut scpu_lp = vec![0.0f32; 3 * NUM_ACTIONS];
        let mut scpu_v = [0.0f32; 3];
        let mut scpu_r = [0.0f32; 3];
        let mut scpu_c = [0.0f32; 3];
        let mut scpu_nd = [0.0f32; 3];
        cpu_net.infer_batch_full(
            special_obs,
            &special_masks,
            3,
            &mut scpu_lp,
            &mut scpu_v,
            &mut scpu_r,
            &mut scpu_c,
            &mut scpu_nd,
        );
        let mut one_lp = vec![0.0f32; NUM_ACTIONS];
        let mut one_v = [0.0f32; 1];
        let mut one_r = [0.0f32; 1];
        let mut one_c = [0.0f32; 1];
        let mut one_nd = [0.0f32; 1];
        cpu_net.infer_batch_full(
            &special_obs[..OBS_DIM],
            &special_masks[..NUM_ACTIONS],
            1,
            &mut one_lp,
            &mut one_v,
            &mut one_r,
            &mut one_c,
            &mut one_nd,
        );
        assert!((stch_v[0] - one_v[0]).abs() < 1e-4);
        assert!((stch_r[0] - one_r[0]).abs() < 1e-4);
        assert!((stch_c[0] - one_c[0]).abs() < 1e-4);
        assert!((stch_nd[0] - one_nd[0]).abs() < 1e-4);
        for i in 0..3 {
            assert!((stch_v[i] - scpu_v[i]).abs() < 1e-4);
            assert!((stch_r[i] - scpu_r[i]).abs() < 1e-4);
            assert!((stch_c[i] - scpu_c[i]).abs() < 1e-4);
            assert!((stch_nd[i] - scpu_nd[i]).abs() < 1e-4);
            for a in 0..NUM_ACTIONS {
                let idx = i * NUM_ACTIONS + a;
                if special_masks[idx] {
                    assert!((stch_lp[idx] - scpu_lp[idx]).abs() < 1e-4);
                } else {
                    assert_eq!(scpu_lp[idx], -1.0e9);
                }
            }
        }
        let mut st_fr = ChallengeState::new(&data, 404);
        st_fr.phase = Phase::FamRuleSuggest;
        assert!(
            crate::model::select_greedy_action(
                &st_fr,
                &scpu_lp[2 * NUM_ACTIONS..3 * NUM_ACTIONS],
                &special_masks[2 * NUM_ACTIONS..3 * NUM_ACTIONS],
            ) < NUM_ACTIONS
        );

        // Verify batched (>= 8) eval_greedy_policy matches unbatched (< 8) single-episode results.
        let (batch_sum, batch_diags) =
            crate::eval::eval_greedy_policy(&data, (&cpu_net).into(), 10, 500, None);
        assert_eq!(batch_sum.episodes, 10);
        for (e, bdiag) in batch_diags.iter().enumerate() {
            let (s_sum, s_diag) =
                crate::eval::eval_greedy_policy(&data, (&cpu_net).into(), 1, 500 + e as u64, None);
            assert_eq!(bdiag.coins, s_diag[0].coins);
            assert_eq!(bdiag.lp, s_diag[0].lp);
            assert_eq!(s_sum.episodes, 1);
        }
    }

    #[test]
    fn hl_gauss_targets_unbiased_expectation_and_gradients() {
        use crate::model::{hl_gauss_targets, make_value_bin_centers, make_value_bin_edges};

        let mut devices = vec![Device::Cpu];
        if tch::Cuda::is_available() {
            devices.push(Device::Cuda(0));
        }
        if tch::utils::has_mps() {
            devices.push(Device::Mps);
        }

        for dev in devices {
            let centers = make_value_bin_centers(dev);
            let edges = make_value_bin_edges(dev);
            let ys = Tensor::from_slice(&[5.0f32, 12.0, 25.0, 50.0, 75.5, 92.0]).to_device(dev);
            let probs = hl_gauss_targets(&ys, &edges);
            let row_sums = Vec::<f32>::try_from(
                &probs
                    .sum_dim_intlist([-1].as_slice(), false, tch::Kind::Float)
                    .to_device(Device::Cpu),
            )
            .unwrap();
            for s in row_sums {
                assert!((s - 1.0).abs() < 1e-4);
            }
            let exp_vals =
                Vec::<f32>::try_from(&probs.matmul(&centers).to_device(Device::Cpu)).unwrap();
            for (pred, &target) in exp_vals
                .iter()
                .zip([5.0f32, 12.0, 25.0, 50.0, 75.5, 92.0].iter())
            {
                assert!(
                    (pred - target).abs() < 0.02,
                    "HL-Gauss expectation drift on {dev:?}: pred={pred}, target={target}"
                );
            }

            // Bimodal 80%/20% mixture should expect 0.8*85 + 0.2*10 = 70.0 (not median 85.0).
            let bimodal =
                hl_gauss_targets(&Tensor::from_slice(&[85.0f32, 10.0]).to_device(dev), &edges);
            let w = Tensor::from_slice(&[0.8f32, 0.2])
                .view([2, 1])
                .to_device(dev);
            let mix = (&bimodal * &w).sum_dim_intlist([0].as_slice(), false, tch::Kind::Float);
            let mix_exp = f32::try_from(&mix.matmul(&centers).to_device(Device::Cpu)).unwrap();
            assert!((mix_exp - 70.0).abs() < 0.05, "mix_exp={mix_exp}");

            // Check backward gradients across all 6 phases + all-false empty mask row.
            let net = PolicyValueNet::new_with_arch(dev, ModelArch::STUDENT_256);
            let obs = Tensor::randn([7, OBS_DIM as i64], (tch::Kind::Float, dev));
            let mut m = [false; 7 * NUM_ACTIONS];
            m[0] = true;
            m[1] = true;
            m[NUM_ACTIONS + 2] = true;
            m[NUM_ACTIONS + 9] = true;
            m[2 * NUM_ACTIONS + 24] = true;
            m[2 * NUM_ACTIONS + 25] = true;
            m[3 * NUM_ACTIONS + 27] = true;
            m[4 * NUM_ACTIONS + 42] = true;
            m[4 * NUM_ACTIONS + 43] = true;
            m[5 * NUM_ACTIONS + 44] = true;
            m[5 * NUM_ACTIONS + 47] = true;
            // Row 6 intentionally left all-false.
            let mask_t = Tensor::from_slice(&m)
                .view([7, NUM_ACTIONS as i64])
                .to_device(dev);

            let lp = net.forward_actor(&obs, &mask_t);
            let (v_logits, rnd_l, clr_l, nd_l) = net.forward_critic_logits(&obs);
            let tgt = hl_gauss_targets(
                &Tensor::from_slice(&[5.0f32, 15.0, 30.0, 50.0, 70.0, 90.0, 0.0]).to_device(dev),
                &edges,
            );
            let zero_t = Tensor::zeros([1], (tch::Kind::Float, dev));
            let actor_loss = -(&lp * &mask_t.to_kind(tch::Kind::Float))
                .where_self(&mask_t, &zero_t)
                .mean(tch::Kind::Float);
            let critic_loss = -(tgt * v_logits.log_softmax(-1, tch::Kind::Float))
                .sum_dim_intlist([-1].as_slice(), false, tch::Kind::Float)
                .mean(tch::Kind::Float)
                + (rnd_l.clamp_min(0.0) - &rnd_l * 0.5 + (-rnd_l.abs()).exp().log1p())
                    .mean(tch::Kind::Float)
                + (clr_l.clamp_min(0.0) - &clr_l * 0.5 + (-clr_l.abs()).exp().log1p())
                    .mean(tch::Kind::Float)
                + (nd_l.clamp_min(0.0) - &nd_l * 0.5 + (-nd_l.abs()).exp().log1p())
                    .mean(tch::Kind::Float);

            actor_loss.backward();
            critic_loss.backward();
            for vs in [&net.actor_vs, &net.critic_vs] {
                for v in vs.trainable_variables() {
                    let g = v.grad();
                    assert!(g.defined(), "expected defined grad on {dev:?}");
                    let finite =
                        bool::try_from(&g.isfinite().all().to_device(Device::Cpu)).unwrap();
                    assert!(finite, "non-finite grad detected on {dev:?}");
                }
            }
        }
    }

    #[test]
    fn save_load_roundtrip_actor_and_critic_vs() {
        tch::manual_seed(505);
        let tmp = std::env::temp_dir().join("pukey_ckpt_roundtrip.ot");
        let _ = std::fs::remove_file(&tmp);

        let net1 = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let obs = Tensor::randn([3, OBS_DIM as i64], (tch::Kind::Float, Device::Cpu));
        let mut m = [false; 3 * NUM_ACTIONS];
        m[0] = true;
        m[1] = true;
        m[NUM_ACTIONS + 24] = true;
        m[NUM_ACTIONS + 25] = true;
        m[2 * NUM_ACTIONS + 47] = true;
        let mask_t = Tensor::from_slice(&m).view([3, NUM_ACTIONS as i64]);
        let (lp1, vl1, v1, r1, c1, nd1) = tch::no_grad(|| net1.forward_all(&obs, &mask_t));

        net1.save(&tmp).expect("save joint actor+critic checkpoint");
        let mut net2 = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        net2.load(&tmp).expect("load joint actor+critic checkpoint");
        let (lp2, vl2, v2, r2, c2, nd2) = tch::no_grad(|| net2.forward_all(&obs, &mask_t));

        assert!(f32::try_from(&(lp1 - lp2).abs().max()).unwrap() < 1e-6);
        assert!(f32::try_from(&(vl1 - vl2).abs().max()).unwrap() < 1e-6);
        assert!(f32::try_from(&(v1 - v2).abs().max()).unwrap() < 1e-6);
        assert!(f32::try_from(&(r1 - r2).abs().max()).unwrap() < 1e-6);
        assert!(f32::try_from(&(c1 - c2).abs().max()).unwrap() < 1e-6);
        assert!(f32::try_from(&(nd1 - nd2).abs().max()).unwrap() < 1e-6);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn teacher_512_cpu_net_parity_and_pukey_interleaved_tls() {
        let data = GameData::load_default().unwrap();
        let tmp_dir = std::env::temp_dir().join("pukey_512_parity_tls");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let student = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::STUDENT_256);
        let teacher = PolicyValueNet::new_with_arch(Device::Cpu, ModelArch::TEACHER_512);
        let s_cpu = cpu_net_from_model(&student);
        let t_cpu = cpu_net_from_model(&teacher);
        assert_eq!(s_cpu.arch(), ModelArch::STUDENT_256);
        assert_eq!(t_cpu.arch(), ModelArch::TEACHER_512);

        let n = 12usize;
        let mut obs_flat = vec![0.0f32; n * OBS_DIM];
        let mut mask_flat = vec![false; n * NUM_ACTIONS];
        let mut rng = Rng::new(2026);
        let mut st = ChallengeState::new(&data, 99);
        for i in 0..n {
            if st.is_terminal() {
                st = ChallengeState::new(&data, 100 + i as u64);
            }
            st.write_obs(&data, &mut obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM]);
            st.legal_action_mask(
                &data,
                &mut mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
            );
            let legal: Vec<usize> = mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]
                .iter()
                .enumerate()
                .filter_map(|(a, &ok)| ok.then_some(a))
                .collect();
            st.step(&data, legal[rng.gen_range(legal.len())]);
        }

        // 1. TEACHER_512 CpuNet vs PolicyValueNet parity (< 1e-4).
        let (tch_lp, tch_v, tch_r, tch_c, tch_nd) =
            teacher.infer_batch_full(&obs_flat, &mask_flat, n);
        let mut t_lp = vec![0.0f32; n * NUM_ACTIONS];
        let mut t_v = vec![0.0f32; n];
        let mut t_r = vec![0.0f32; n];
        let mut t_c = vec![0.0f32; n];
        let mut t_nd = vec![0.0f32; n];
        t_cpu.infer_batch_full(
            &obs_flat, &mask_flat, n, &mut t_lp, &mut t_v, &mut t_r, &mut t_c, &mut t_nd,
        );
        for i in 0..n {
            assert!((tch_v[i] - t_v[i]).abs() < 1e-4);
            assert!((tch_r[i] - t_r[i]).abs() < 1e-4);
            assert!((tch_c[i] - t_c[i]).abs() < 1e-4);
            assert!((tch_nd[i] - t_nd[i]).abs() < 1e-4);
            for a in 0..NUM_ACTIONS {
                let idx = i * NUM_ACTIONS + a;
                if mask_flat[idx] {
                    assert!((tch_lp[idx] - t_lp[idx]).abs() < 1e-4);
                } else {
                    assert_eq!(t_lp[idx], -1.0e9);
                }
            }
        }

        // 2. `.pukey` round-trip for both STUDENT_256 and TEACHER_512.
        let s_pukey = tmp_dir.join("student.pukey");
        let t_pukey = tmp_dir.join("teacher.pukey");
        s_cpu.save_pukey(&s_pukey).unwrap();
        t_cpu.save_pukey(&t_pukey).unwrap();
        let s_reloaded = CpuNet::load_pukey(&s_pukey).unwrap();
        let t_reloaded = CpuNet::load_pukey(&t_pukey).unwrap();
        assert_eq!(s_reloaded.arch(), ModelArch::STUDENT_256);
        assert_eq!(t_reloaded.arch(), ModelArch::TEACHER_512);

        // 3. Isolated vs same-thread interleaved STUDENT_256 / TEACHER_512 TLS inference parity (< 1e-5).
        let mut iso_s_lp = vec![0.0f32; n * NUM_ACTIONS];
        let mut iso_s_v = vec![0.0f32; n];
        let mut iso_s_r = vec![0.0f32; n];
        let mut iso_s_c = vec![0.0f32; n];
        let mut iso_s_nd = vec![0.0f32; n];
        s_cpu.infer_batch_full(
            &obs_flat,
            &mask_flat,
            n,
            &mut iso_s_lp,
            &mut iso_s_v,
            &mut iso_s_r,
            &mut iso_s_c,
            &mut iso_s_nd,
        );
        let mut iso_s_one = vec![0.0f32; NUM_ACTIONS];
        let mut iso_t_one = vec![0.0f32; NUM_ACTIONS];
        s_cpu.infer_actor_one_tls(
            &obs_flat[..OBS_DIM],
            &mask_flat[..NUM_ACTIONS],
            &mut iso_s_one,
        );
        t_cpu.infer_actor_one_tls(
            &obs_flat[..OBS_DIM],
            &mask_flat[..NUM_ACTIONS],
            &mut iso_t_one,
        );

        let mut int_s_lp = vec![0.0f32; n * NUM_ACTIONS];
        let mut int_s_v = vec![0.0f32; n];
        let mut int_s_r = vec![0.0f32; n];
        let mut int_s_c = vec![0.0f32; n];
        let mut int_s_nd = vec![0.0f32; n];
        let mut int_t_lp = vec![0.0f32; n * NUM_ACTIONS];
        let mut int_t_v = vec![0.0f32; n];
        let mut int_t_r = vec![0.0f32; n];
        let mut int_t_c = vec![0.0f32; n];
        let mut int_t_nd = vec![0.0f32; n];
        let mut int_s_one = vec![0.0f32; NUM_ACTIONS];
        let mut int_t_one = vec![0.0f32; NUM_ACTIONS];

        s_reloaded.infer_actor_one_tls(
            &obs_flat[..OBS_DIM],
            &mask_flat[..NUM_ACTIONS],
            &mut int_s_one,
        );
        t_reloaded.infer_batch_full(
            &obs_flat,
            &mask_flat,
            n,
            &mut int_t_lp,
            &mut int_t_v,
            &mut int_t_r,
            &mut int_t_c,
            &mut int_t_nd,
        );
        s_reloaded.infer_batch_full(
            &obs_flat,
            &mask_flat,
            n,
            &mut int_s_lp,
            &mut int_s_v,
            &mut int_s_r,
            &mut int_s_c,
            &mut int_s_nd,
        );
        t_reloaded.infer_actor_one_tls(
            &obs_flat[..OBS_DIM],
            &mask_flat[..NUM_ACTIONS],
            &mut int_t_one,
        );

        let check_slice = |a: &[f32], b: &[f32], label: &str| {
            let max_d = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_d < 1e-5, "{label} max_diff={max_d}");
        };
        check_slice(&iso_s_one, &int_s_one, "student tls one");
        check_slice(&iso_t_one, &int_t_one, "teacher tls one");
        check_slice(&iso_s_lp, &int_s_lp, "student batch lp");
        check_slice(&iso_s_v, &int_s_v, "student batch v");
        check_slice(&iso_s_r, &int_s_r, "student batch pr");
        check_slice(&iso_s_c, &int_s_c, "student batch pc");
        check_slice(&iso_s_nd, &int_s_nd, "student batch pnd");
        check_slice(&t_lp, &int_t_lp, "teacher batch lp");
        check_slice(&t_v, &int_t_v, "teacher batch v");
        check_slice(&t_r, &int_t_r, "teacher batch pr");
        check_slice(&t_c, &int_t_c, "teacher batch pc");
        check_slice(&t_nd, &int_t_nd, "teacher batch pnd");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn export_pukey_parity_rejects_nan_inf_and_bad_masked_sentinel() {
        let mut mask = vec![false; NUM_ACTIONS];
        mask[0] = true;
        mask[1] = true;
        let mut lp_orig = vec![EXPECTED_MASKED_LP; NUM_ACTIONS];
        lp_orig[0] = -0.5;
        lp_orig[1] = -0.9;
        let mut lp_rel = lp_orig.clone();
        lp_rel[0] = -0.5 + 5e-7;
        let crit_orig = [42.0f32, 0.8, 0.4, 0.25];
        let crit_rel = [42.0f32 + 2e-7, 0.8, 0.4, 0.25];

        let max_diff = check_pukey_parity(&mask, &lp_orig, &lp_rel, crit_orig, crit_rel).unwrap();
        assert!(max_diff <= 1e-6);

        // NaN in crit_orig and crit_reloaded -> Err
        assert!(
            check_pukey_parity(
                &mask,
                &lp_orig,
                &lp_rel,
                [f32::NAN, 0.8, 0.4, 0.25],
                crit_rel
            )
            .is_err()
        );
        assert!(
            check_pukey_parity(
                &mask,
                &lp_orig,
                &lp_rel,
                crit_orig,
                [42.0, f32::NAN, 0.4, 0.25]
            )
            .is_err()
        );
        // +INFINITY in critic -> Err
        assert!(
            check_pukey_parity(
                &mask,
                &lp_orig,
                &lp_rel,
                crit_orig,
                [42.0, 0.8, f32::INFINITY, 0.25]
            )
            .is_err()
        );
        // NaN in legal actor -> Err
        let mut bad_legal_nan = lp_rel.clone();
        bad_legal_nan[0] = f32::NAN;
        assert!(check_pukey_parity(&mask, &lp_orig, &bad_legal_nan, crit_orig, crit_rel).is_err());
        // NaN in masked actor -> Err
        let mut bad_masked_nan = lp_rel.clone();
        bad_masked_nan[2] = f32::NAN;
        assert!(check_pukey_parity(&mask, &lp_orig, &bad_masked_nan, crit_orig, crit_rel).is_err());
        // Wrong sentinel (0.0 or -1e8) in masked action (orig or reloaded) -> Err
        for bad_sentinel in [0.0f32, -1.0e8] {
            let mut bad_orig = lp_orig.clone();
            bad_orig[2] = bad_sentinel;
            assert!(check_pukey_parity(&mask, &bad_orig, &lp_rel, crit_orig, crit_rel).is_err());
            let mut bad_rel = lp_rel.clone();
            bad_rel[2] = bad_sentinel;
            assert!(check_pukey_parity(&mask, &lp_orig, &bad_rel, crit_orig, crit_rel).is_err());
        }
        // Legal mismatch > 1e-6 -> Err
        let mut bad_legal_diff = lp_rel.clone();
        bad_legal_diff[1] = lp_orig[1] + 2e-6;
        assert!(check_pukey_parity(&mask, &lp_orig, &bad_legal_diff, crit_orig, crit_rel).is_err());
    }

    #[test]
    fn parse_cgroup_cpu_quota_v2_and_v1_cases() {
        assert_eq!(parse_cgroup_v2_cpu_max("3071999 100000\n"), Some(31));
        assert_eq!(parse_cgroup_v2_cpu_max("50000 100000"), Some(1));
        assert_eq!(parse_cgroup_v2_cpu_max("max 100000\n"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("0 100000"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("100000 0"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("-1 100000"), None);
        assert_eq!(parse_cgroup_v2_cpu_max("100 100 extra"), None);
        assert_eq!(parse_cgroup_v2_cpu_max(""), None);

        assert_eq!(parse_cgroup_v1_cpu_quota("3071999\n", "100000\n"), Some(31));
        assert_eq!(parse_cgroup_v1_cpu_quota("50000", "100000"), Some(1));
        assert_eq!(parse_cgroup_v1_cpu_quota("-1\n", "100000\n"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("0", "100000"), None);
        assert_eq!(parse_cgroup_v1_cpu_quota("100000", "0"), None);
    }

    #[test]
    fn parse_cgroup_hierarchy_and_mountinfo_cases() {
        assert_eq!(
            unescape_mountinfo_field(r"/my\040cg\011sub\012dir\134040"),
            "/my cg\tsub\ndir\\040"
        );

        let proc_cg = "\
11:memory:/kubepods/burstable/pod1
4:cpu,cpuacct:/kubepods/burstable/pod1/c1
3:blkio:/kubepods
0::/user.slice/user-1000.slice/session-1.scope
";
        assert_eq!(
            parse_proc_cgroup_v2_path(proc_cg),
            Some("/user.slice/user-1000.slice/session-1.scope")
        );
        assert_eq!(
            parse_proc_cgroup_v1_cpu_path(proc_cg),
            Some("/kubepods/burstable/pod1/c1")
        );
        let proc_cg_no_cpu = "4:cpuset,memory:/ignored\n";
        assert_eq!(parse_proc_cgroup_v1_cpu_path(proc_cg_no_cpu), None);

        let mountinfo = r#"29 22 0:26 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup2 rw,nsdelegate
30 22 0:27 /kubepods/burstable /sys/fs/cgroup/cpu\040acct rw,relatime - cgroup cgroup rw,cpu,cpuacct
31 22 0:28 / /sys/fs/cgroup/memory rw,relatime - cgroup cgroup rw,memory
32 22 0:29 /other\134040root /sys/fs/cgroup/other rw - cgroup2 cgroup2 rw
"#;
        let (v2, v1) = parse_mountinfo_cgroup_mounts(mountinfo);
        assert_eq!(
            v2,
            vec![
                ("/".to_string(), "/sys/fs/cgroup".to_string()),
                (
                    "/other\\040root".to_string(),
                    "/sys/fs/cgroup/other".to_string()
                ),
            ]
        );
        assert_eq!(
            v1,
            vec![(
                "/kubepods/burstable".to_string(),
                "/sys/fs/cgroup/cpu acct".to_string()
            )]
        );

        assert_eq!(
            relative_cgroup_subpath("/kubepods/burstable", "/kubepods/burstable"),
            Some("")
        );
        assert_eq!(
            relative_cgroup_subpath("/kubepods/burstable/pod1/c1", "/kubepods/burstable"),
            Some("pod1/c1")
        );
        assert_eq!(
            relative_cgroup_subpath("/user.slice/session-1.scope", "/"),
            Some("user.slice/session-1.scope")
        );
        assert_eq!(
            relative_cgroup_subpath("/kubepods/burstable_extra", "/kubepods/burstable"),
            None
        );
        assert_eq!(
            relative_cgroup_subpath("/other\\040root/sub", "/other\\root"),
            None
        );
        assert_eq!(
            relative_cgroup_subpath("/kubepods/burstable/../escape", "/kubepods/burstable"),
            None
        );
        assert_eq!(relative_cgroup_subpath("relative/path", "/"), None);
    }

    #[test]
    fn min_cgroup_limit_walks_nested_v2_and_v1_trees() {
        let tmp = UniqueTempDir::new("pukey_cgroup_nested_tree");

        // Case 1: unlimited root + limited child -> Some(4)
        let v2_c1 = tmp.path().join("v2_case1");
        std::fs::create_dir_all(v2_c1.join("parent/child")).unwrap();
        std::fs::write(v2_c1.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_c1.join("parent/cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_c1.join("parent/child/cpu.max"), "400000 100000\n").unwrap();
        assert_eq!(min_cgroup_v2_limit_in_tree(&v2_c1, "parent/child"), Some(4));

        let v1_c1 = tmp.path().join("v1_case1");
        std::fs::create_dir_all(v1_c1.join("parent/child")).unwrap();
        std::fs::write(v1_c1.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c1.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c1.join("parent/cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c1.join("parent/cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c1.join("parent/child/cpu.cfs_quota_us"), "400000\n").unwrap();
        std::fs::write(v1_c1.join("parent/child/cpu.cfs_period_us"), "100000\n").unwrap();
        assert_eq!(min_cgroup_v1_limit_in_tree(&v1_c1, "parent/child"), Some(4));

        // Case 2: limited parent (8) + unlimited child -> Some(8)
        let v2_c2 = tmp.path().join("v2_case2");
        std::fs::create_dir_all(v2_c2.join("parent/child")).unwrap();
        std::fs::write(v2_c2.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_c2.join("parent/cpu.max"), "800000 100000\n").unwrap();
        std::fs::write(v2_c2.join("parent/child/cpu.max"), "max 100000\n").unwrap();
        assert_eq!(min_cgroup_v2_limit_in_tree(&v2_c2, "parent/child"), Some(8));

        let v1_c2 = tmp.path().join("v1_case2");
        std::fs::create_dir_all(v1_c2.join("parent/child")).unwrap();
        std::fs::write(v1_c2.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c2.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c2.join("parent/cpu.cfs_quota_us"), "800000\n").unwrap();
        std::fs::write(v1_c2.join("parent/cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c2.join("parent/child/cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c2.join("parent/child/cpu.cfs_period_us"), "100000\n").unwrap();
        assert_eq!(min_cgroup_v1_limit_in_tree(&v1_c2, "parent/child"), Some(8));

        // Case 3: limited parent (8) + tighter child (2) -> Some(2)
        let v2_c3 = tmp.path().join("v2_case3");
        std::fs::create_dir_all(v2_c3.join("parent/child")).unwrap();
        std::fs::write(v2_c3.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_c3.join("parent/cpu.max"), "800000 100000\n").unwrap();
        std::fs::write(v2_c3.join("parent/child/cpu.max"), "200000 100000\n").unwrap();
        assert_eq!(min_cgroup_v2_limit_in_tree(&v2_c3, "parent/child"), Some(2));

        let v1_c3 = tmp.path().join("v1_case3");
        std::fs::create_dir_all(v1_c3.join("parent/child")).unwrap();
        std::fs::write(v1_c3.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c3.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c3.join("parent/cpu.cfs_quota_us"), "800000\n").unwrap();
        std::fs::write(v1_c3.join("parent/cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c3.join("parent/child/cpu.cfs_quota_us"), "200000\n").unwrap();
        std::fs::write(v1_c3.join("parent/child/cpu.cfs_period_us"), "100000\n").unwrap();
        assert_eq!(min_cgroup_v1_limit_in_tree(&v1_c3, "parent/child"), Some(2));

        // Case 4: unlimited root + unlimited child -> None
        let v2_c4 = tmp.path().join("v2_case4");
        std::fs::create_dir_all(v2_c4.join("parent/child")).unwrap();
        std::fs::write(v2_c4.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_c4.join("parent/cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_c4.join("parent/child/cpu.max"), "max 100000\n").unwrap();
        assert_eq!(min_cgroup_v2_limit_in_tree(&v2_c4, "parent/child"), None);

        let v1_c4 = tmp.path().join("v1_case4");
        std::fs::create_dir_all(v1_c4.join("parent/child")).unwrap();
        std::fs::write(v1_c4.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c4.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c4.join("parent/cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c4.join("parent/cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_c4.join("parent/child/cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_c4.join("parent/child/cpu.cfs_period_us"), "100000\n").unwrap();
        assert_eq!(min_cgroup_v1_limit_in_tree(&v1_c4, "parent/child"), None);

        // Traversal with `..` must be rejected.
        assert_eq!(
            min_cgroup_v2_limit_in_tree(&v2_c1, "parent/../parent/child"),
            None
        );
        assert_eq!(
            min_cgroup_v1_limit_in_tree(&v1_c1, "parent/../parent/child"),
            None
        );
    }

    #[test]
    fn detect_cgroup_limit_minimizes_across_multiple_mounts_in_any_order() {
        let tmp = UniqueTempDir::new("pukey_cgroup_multi_mount");

        // cgroup v2 setup: process is at /team/job
        let v2_root = tmp.path().join("v2");
        let v2_bind = v2_root.join("bind_mnt");
        let v2_full = v2_root.join("full_mnt");
        let v2_other = v2_root.join("other_mnt");
        std::fs::create_dir_all(&v2_bind).unwrap();
        std::fs::create_dir_all(v2_full.join("team/job")).unwrap();
        std::fs::create_dir_all(&v2_other).unwrap();

        std::fs::write(v2_bind.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_full.join("cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_full.join("team/cpu.max"), "200000 100000\n").unwrap();
        std::fs::write(v2_full.join("team/job/cpu.max"), "max 100000\n").unwrap();
        std::fs::write(v2_other.join("cpu.max"), "100000 100000\n").unwrap();

        let v2_proc_cg = "0::/team/job\n";
        let v2_line_bind = format!(
            "30 22 0:26 /team/job {} rw - cgroup2 cgroup2 rw\n",
            v2_bind.display()
        );
        let v2_line_full = format!(
            "31 22 0:26 / {} rw - cgroup2 cgroup2 rw\n",
            v2_full.display()
        );
        let v2_line_other = format!(
            "32 22 0:26 /other {} rw - cgroup2 cgroup2 rw\n",
            v2_other.display()
        );

        for mountinfo in [
            format!("{v2_line_bind}{v2_line_full}"),
            format!("{v2_line_full}{v2_line_bind}"),
            format!("{v2_line_other}{v2_line_bind}{v2_line_full}"),
        ] {
            assert_eq!(
                detect_cgroup_cpu_limit_from_proc(v2_proc_cg, &mountinfo),
                (Some(2), true)
            );
        }

        // cgroup v1 setup: process cpu controller is at /team/job
        let v1_root = tmp.path().join("v1");
        let v1_bind = v1_root.join("bind_mnt");
        let v1_full = v1_root.join("full_mnt");
        let v1_other = v1_root.join("other_mnt");
        std::fs::create_dir_all(&v1_bind).unwrap();
        std::fs::create_dir_all(v1_full.join("team/job")).unwrap();
        std::fs::create_dir_all(&v1_other).unwrap();

        std::fs::write(v1_bind.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_bind.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_full.join("cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_full.join("cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_full.join("team/cpu.cfs_quota_us"), "200000\n").unwrap();
        std::fs::write(v1_full.join("team/cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_full.join("team/job/cpu.cfs_quota_us"), "-1\n").unwrap();
        std::fs::write(v1_full.join("team/job/cpu.cfs_period_us"), "100000\n").unwrap();
        std::fs::write(v1_other.join("cpu.cfs_quota_us"), "100000\n").unwrap();
        std::fs::write(v1_other.join("cpu.cfs_period_us"), "100000\n").unwrap();

        let v1_proc_cg = "4:cpu,cpuacct:/team/job\n";
        let v1_line_bind = format!(
            "40 22 0:27 /team/job {} rw - cgroup cgroup rw,cpu,cpuacct\n",
            v1_bind.display()
        );
        let v1_line_full = format!(
            "41 22 0:27 / {} rw - cgroup cgroup rw,cpu,cpuacct\n",
            v1_full.display()
        );
        let v1_line_other = format!(
            "42 22 0:27 /other {} rw - cgroup cgroup rw,cpu,cpuacct\n",
            v1_other.display()
        );

        for mountinfo in [
            format!("{v1_line_bind}{v1_line_full}"),
            format!("{v1_line_full}{v1_line_bind}"),
            format!("{v1_line_other}{v1_line_bind}{v1_line_full}"),
        ] {
            assert_eq!(
                detect_cgroup_cpu_limit_from_proc(v1_proc_cg, &mountinfo),
                (Some(2), true)
            );
        }
    }

    #[test]
    fn train_cli_parses_minibatch_size_default_and_override() {
        let default_cli = Cli::try_parse_from(["pukey-ai", "train"]).unwrap();
        match default_cli.cmd {
            Command::Train { minibatch_size, .. } => assert_eq!(minibatch_size, 2048),
            _ => panic!("expected Command::Train"),
        }

        let override_cli =
            Cli::try_parse_from(["pukey-ai", "train", "--minibatch-size", "4096"]).unwrap();
        match override_cli.cmd {
            Command::Train { minibatch_size, .. } => assert_eq!(minibatch_size, 4096),
            _ => panic!("expected Command::Train"),
        }
    }

    #[test]
    fn distill_rejects_crn_roots_with_zero_crn_seeds() {
        let default_cli =
            Cli::try_parse_from(["pukey-ai", "distill", "--resume", "init.ot"]).unwrap();
        match default_cli.cmd {
            Command::Distill {
                crn_roots,
                crn_seeds,
                ..
            } => {
                assert_eq!(crn_roots, 192);
                assert_eq!(crn_seeds, 8);
            }
            _ => panic!("expected Command::Distill"),
        }

        let data = GameData::load_default().unwrap();
        let tmp = UniqueTempDir::new("pukey_distill_crn_zero_seeds");
        let cfg = DistillConfig {
            iters: 1,
            policy_episodes: 4,
            anchor_episodes: 1,
            epochs: 1,
            batch_size: 64,
            device: Device::Cpu,
            lr: 1.5e-4,
            eval_episodes: 2,
            seed: 42,
            out_dir: tmp.path().to_path_buf(),
            crn_roots: 4,
            crn_seeds: 0,
            snapshot_bank_path: None,
            cliff_states: Vec::new(),
        };
        let err = run_distillation(&data, &cfg, &tmp.path().join("missing.ot")).unwrap_err();
        assert!(
            err.to_string().contains("--crn-seeds"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn distill_cli_and_crn_config_validate_checked_crn_bounds() {
        let half_plus_one = (usize::MAX / 2) + 1;
        for (roots, seeds) in [(1usize, 0usize), (1, half_plus_one), (usize::MAX, 1)] {
            assert!(
                validate_crn_config(roots, seeds).is_err(),
                "validate_crn_config should reject ({roots}, {seeds})"
            );
            assert!(
                validate_distill_cli_args(roots, seeds).is_err(),
                "validate_distill_cli_args should reject ({roots}, {seeds})"
            );

            let roots_s = roots.to_string();
            let seeds_s = seeds.to_string();
            let cli = Cli::try_parse_from([
                "pukey-ai",
                "distill",
                "--resume",
                "init.ot",
                "--crn-roots",
                &roots_s,
                "--crn-seeds",
                &seeds_s,
            ])
            .unwrap();
            match cli.cmd {
                Command::Distill {
                    crn_roots,
                    crn_seeds,
                    ..
                } => {
                    assert!(
                        validate_distill_cli_args(crn_roots, crn_seeds).is_err(),
                        "CLI Distill validation should reject ({crn_roots}, {crn_seeds})"
                    );
                }
                _ => panic!("expected Command::Distill"),
            }
        }

        let k = (isize::MAX as usize / crate::distill::CRN_TWIN_EP_STATE_SIZE) / 2 + 1;
        assert!(std::alloc::Layout::array::<f32>(2 * k * OBS_DIM).is_ok());
        assert!(std::alloc::Layout::array::<bool>(2 * k * NUM_ACTIONS).is_ok());
        assert!(
            validate_crn_config(1, k).is_err(),
            "validate_crn_config should reject (1, {k}) when CrnTwinEpState layout overflows"
        );
        assert!(
            validate_distill_cli_args(1, k).is_err(),
            "validate_distill_cli_args should reject (1, {k}) when CrnTwinEpState layout overflows"
        );
        let k_s = k.to_string();
        let cli = Cli::try_parse_from([
            "pukey-ai",
            "distill",
            "--resume",
            "init.ot",
            "--crn-roots",
            "1",
            "--crn-seeds",
            &k_s,
        ])
        .unwrap();
        match cli.cmd {
            Command::Distill {
                crn_roots,
                crn_seeds,
                ..
            } => {
                assert!(
                    validate_distill_cli_args(crn_roots, crn_seeds).is_err(),
                    "CLI Distill validation should reject ({crn_roots}, {crn_seeds})"
                );
            }
            _ => panic!("expected Command::Distill"),
        }

        for (roots, seeds) in [(0usize, 0usize), (192usize, 8usize)] {
            assert!(
                validate_crn_config(roots, seeds).is_ok(),
                "validate_crn_config should accept ({roots}, {seeds})"
            );
            assert!(
                validate_distill_cli_args(roots, seeds).is_ok(),
                "validate_distill_cli_args should accept ({roots}, {seeds})"
            );

            let roots_s = roots.to_string();
            let seeds_s = seeds.to_string();
            let cli = Cli::try_parse_from([
                "pukey-ai",
                "distill",
                "--resume",
                "init.ot",
                "--crn-roots",
                &roots_s,
                "--crn-seeds",
                &seeds_s,
            ])
            .unwrap();
            match cli.cmd {
                Command::Distill {
                    crn_roots,
                    crn_seeds,
                    ..
                } => {
                    assert!(
                        validate_distill_cli_args(crn_roots, crn_seeds).is_ok(),
                        "CLI Distill validation should accept ({crn_roots}, {crn_seeds})"
                    );
                }
                _ => panic!("expected Command::Distill"),
            }
        }
    }

    #[test]
    fn parse_ks_csv_validates_lists() {
        assert_eq!(parse_ks_csv("1,2,4,8").unwrap(), vec![1, 2, 4, 8]);
        assert_eq!(parse_ks_csv(" 1 , 4 ").unwrap(), vec![1, 4]);
        for bad in ["", "   ", "0", "1,0,2", "1,,2", "abc", "1,foo"] {
            assert!(parse_ks_csv(bad).is_err(), "expected error for '{bad}'");
        }
    }

    #[test]
    fn think_train_cli_arch_resolution() {
        let cli_auto =
            Cli::try_parse_from(["pukey-ai", "think-train", "--resume", "latest.ot"]).unwrap();
        match cli_auto.cmd {
            Command::ThinkTrain {
                resume,
                d_model,
                attn_heads,
                ffn_dim,
                ..
            } => {
                assert!(
                    resolve_think_arch(resume.as_deref(), d_model, attn_heads, ffn_dim)
                        .unwrap()
                        .is_none()
                );
            }
            _ => panic!("expected Command::ThinkTrain"),
        }

        let cli_partial = Cli::try_parse_from([
            "pukey-ai",
            "think-train",
            "--resume",
            "latest.ot",
            "--d-model",
            "32",
        ])
        .unwrap();
        match cli_partial.cmd {
            Command::ThinkTrain {
                resume,
                d_model,
                attn_heads,
                ffn_dim,
                ..
            } => {
                assert_eq!(
                    resolve_think_arch(resume.as_deref(), d_model, attn_heads, ffn_dim).unwrap(),
                    Some(ThinkArch {
                        d_model: 32,
                        attn_heads: ThinkArch::DEFAULT_256.attn_heads,
                        ffn_dim: ThinkArch::DEFAULT_256.ffn_dim,
                    })
                );
            }
            _ => panic!("expected Command::ThinkTrain"),
        }

        assert!(resolve_think_arch(None, Some(8), Some(8), Some(32)).is_err());
    }
}
