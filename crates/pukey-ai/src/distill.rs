use anyhow::Result;
use pukey_sim::{
    Action, ChallengeState, GAMMA_INTRA, GAMMA_ROUND, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

use crate::cpu_infer::{CpuNet, CpuScratch};
use crate::eval::{eval_greedy_policy_cpu, is_better_eval, write_metrics_json};
use crate::model::{PolicyValueNet, hl_gauss_targets, make_value_bin_edges, select_greedy_action};
use crate::optim::FlatAdamW;
use crate::search::{
    LeafCache, board_bust_risk, select_action_for_distill_cached, symmetric_class_prob,
};

const MAX_DAGGER_POOL: usize = 120_000;
const MAX_HARVESTED_PER_ITER: usize = 12_000;
const ROUND_CRISIS_TAIL: usize = 128;
const DAGGER_POOL_DECAY: f32 = 0.70;
const DISTILL_VAL_SEED: u64 = 9_200_000;
const CRITIC_REFIT_EPOCHS: usize = 2;
const CRITIC_REFIT_BATCH: usize = 2048;
const DAGGER_TASK_CHUNK: usize = 128;
const MC_UPLOAD_CHUNK: usize = 65_536;
/// Heuristic anchor pre-search confidence gate: on safe, non-strategic, post-cliff, LP>=1 states
/// not selected for the 20% random anchor sample, skip full search when symmetry-class policy
/// mass is >= 0.99.
const ANCHOR_CONF_GATE: f32 = 0.99;
/// Rolling window of recent Win SoulShop rounds harvested into DAgger upon any bust (8 rounds
/// spans R1->R9*, R10->R18*, and R91->R99* so delayed `+5` unlock mistakes enter DAgger).
const RECENT_SHOP_ROUNDS: usize = 8;
const ROUND_HEAD_STRIDE1_STEPS: usize = 16;
const MAX_CLIFF_ANCHOR_EPISODES: usize = 32;
const MAX_ROUND_REPEAT: usize = 2;

pub struct DistillConfig {
    pub iters: usize,
    pub policy_episodes: usize,
    pub anchor_episodes: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub device: Device,
    pub lr: f64,
    pub eval_episodes: usize,
    pub seed: u64,
    pub out_dir: PathBuf,
}

#[derive(Default, Clone)]
struct PhaseStats {
    tot: [usize; 6],
    dis: [usize; 6],
    lp0_tot: usize,
    lp0_dis: usize,
    lp_pos_tot: usize,
    lp_pos_dis: usize,
}

impl PhaseStats {
    fn phase_index(phase: Phase) -> Option<usize> {
        match phase {
            Phase::BoardReroll => Some(0),
            Phase::TrickPhase => Some(1),
            Phase::SelectGlass => Some(2),
            Phase::DiscardExcess => Some(3),
            Phase::FamRuleSuggest => Some(4),
            Phase::SoulShop => Some(5),
            Phase::Terminal { .. } => None,
        }
    }

    fn record(&mut self, phase: Phase, lp: i32, disagreed: bool) {
        if let Some(i) = Self::phase_index(phase) {
            self.tot[i] += 1;
            if disagreed {
                self.dis[i] += 1;
            }
        }
        if lp == 0 {
            self.lp0_tot += 1;
            if disagreed {
                self.lp0_dis += 1;
            }
        } else {
            self.lp_pos_tot += 1;
            if disagreed {
                self.lp_pos_dis += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        for i in 0..6 {
            self.tot[i] += other.tot[i];
            self.dis[i] += other.dis[i];
        }
        self.lp0_tot += other.lp0_tot;
        self.lp0_dis += other.lp0_dis;
        self.lp_pos_tot += other.lp_pos_tot;
        self.lp_pos_dis += other.lp_pos_dis;
    }

    fn fmt_line(&self, label: &str) -> String {
        let names = ["BR", "Tr", "SG", "DE", "FR", "SS"];
        let mut parts = Vec::with_capacity(8);
        for (i, nm) in names.iter().enumerate() {
            let t = self.tot[i];
            let pct = if t > 0 {
                (self.dis[i] as f64) * 100.0 / (t as f64)
            } else {
                0.0
            };
            parts.push(format!("{nm}={pct:4.1}%({})", t));
        }
        let lp0_pct = if self.lp0_tot > 0 {
            (self.lp0_dis as f64) * 100.0 / (self.lp0_tot as f64)
        } else {
            0.0
        };
        let lpp_pct = if self.lp_pos_tot > 0 {
            (self.lp_pos_dis as f64) * 100.0 / (self.lp_pos_tot as f64)
        } else {
            0.0
        };
        format!(
            "  {label:6} dis%: {} | lp0={lp0_pct:4.1}%({}) lp+={lpp_pct:4.1}%({})",
            parts.join(" "),
            self.lp0_tot,
            self.lp_pos_tot,
        )
    }
}

#[derive(Default)]
struct SampleBatch {
    obs: Vec<f32>,
    mask: Vec<bool>,
    pi: Vec<f32>,
    pw: Vec<f32>,
}

impl SampleBatch {
    fn len(&self) -> usize {
        self.pw.len()
    }

    fn push(&mut self, obs: &[f32], mask: &[bool], pi: &[f32], pw: f32) {
        self.obs.extend_from_slice(obs);
        self.mask.extend_from_slice(mask);
        self.pi.extend_from_slice(pi);
        self.pw.push(pw);
    }

    fn extend(&mut self, other: &SampleBatch) {
        self.obs.extend_from_slice(&other.obs);
        self.mask.extend_from_slice(&other.mask);
        self.pi.extend_from_slice(&other.pi);
        self.pw.extend_from_slice(&other.pw);
    }

    fn trim_oldest_to(&mut self, cap: usize) {
        let cur = self.len();
        if cur > cap {
            let drop = cur - cap;
            self.obs.drain(..drop * OBS_DIM);
            self.mask.drain(..drop * NUM_ACTIONS);
            self.pi.drain(..drop * NUM_ACTIONS);
            self.pw.drain(..drop);
        }
    }

    fn to_device_tensors(&self, device: Device) -> (Tensor, Tensor, Tensor, Tensor) {
        let n = self.len() as i64;
        (
            Tensor::from_slice(&self.obs)
                .view([n, OBS_DIM as i64])
                .to_device(device),
            Tensor::from_slice(&self.mask)
                .view([n, NUM_ACTIONS as i64])
                .to_device(device),
            Tensor::from_slice(&self.pi)
                .view([n, NUM_ACTIONS as i64])
                .to_device(device),
            Tensor::from_slice(&self.pw).to_device(device),
        )
    }
}

#[derive(Clone, Copy)]
struct McTraceStep {
    obs_slot: Option<usize>,
    round: u8,
    reward: f32,
    round_cleared: bool,
    player_busted: bool,
    done: bool,
    cleared: bool,
}

struct PolEpState {
    st: ChallengeState,
    round_start_snap: ChallengeState,
    round_actions: Vec<usize>,
    cur_round_shop: Vec<ChallengeState>,
    recent_round_shops: VecDeque<Vec<ChallengeState>>,
    bust_rounds: Vec<usize>,
    harvested: Vec<ChallengeState>,
    mc_obs: Vec<f32>,
    mc_trace: Vec<McTraceStep>,
    step_count: usize,
    round_step_count: usize,
    cleared: bool,
    step_obs: [f32; OBS_DIM],
    step_mask: [bool; NUM_ACTIONS],
    legal_count: usize,
    forced_act: Option<usize>,
}

impl PolEpState {
    fn new(data: &GameData, seed: u64) -> Self {
        let st = ChallengeState::new(data, seed);
        Self {
            round_start_snap: st.clone(),
            st,
            round_actions: Vec::with_capacity(64),
            cur_round_shop: Vec::with_capacity(4),
            recent_round_shops: VecDeque::with_capacity(RECENT_SHOP_ROUNDS + 1),
            bust_rounds: Vec::with_capacity(4),
            harvested: Vec::new(),
            mc_obs: Vec::new(),
            mc_trace: Vec::with_capacity(256),
            step_count: 0,
            round_step_count: 0,
            cleared: false,
            step_obs: [0.0; OBS_DIM],
            step_mask: [false; NUM_ACTIONS],
            legal_count: 0,
            forced_act: None,
        }
    }
}

fn replay_round_tail_on_bust(
    data: &GameData,
    round_start: &ChallengeState,
    round_actions: &[usize],
    cool_act: usize,
    cool_limit: u8,
    out_harvested: &mut Vec<ChallengeState>,
) {
    let mut rep = round_start.clone();
    let mut mask = [false; NUM_ACTIONS];
    let mut candidates: Vec<ChallengeState> = Vec::with_capacity(round_actions.len());
    for &act in round_actions {
        rep.legal_action_mask(data, &mut mask);
        let legal_count = mask.iter().filter(|&&ok| ok).count();
        if legal_count > 1 && (rep.phase != Phase::SoulShop || rep.shop_is_lose) {
            let fatal_cool = rep.phase == Phase::TrickPhase
                && rep.cool_off_uses + 1 >= cool_limit
                && mask[cool_act];
            if !fatal_cool {
                candidates.push(rep.clone());
            }
        }
        rep.step(data, act);
    }
    let start = candidates.len().saturating_sub(ROUND_CRISIS_TAIL);
    out_harvested.extend(candidates.drain(start..));
}

struct McDataset {
    obs: Vec<f32>,
    ret: Vec<f32>,
    round_win: Vec<f32>,
    run_clear: Vec<f32>,
    round: Vec<u8>,
    bust_round_counts: [usize; 100],
    fail_rounds: Vec<usize>,
}

impl Default for McDataset {
    fn default() -> Self {
        Self {
            obs: Vec::new(),
            ret: Vec::new(),
            round_win: Vec::new(),
            run_clear: Vec::new(),
            round: Vec::new(),
            bust_round_counts: [0; 100],
            fail_rounds: Vec::new(),
        }
    }
}

impl McDataset {
    fn len(&self) -> usize {
        self.ret.len()
    }

    /// Empirical 75th-percentile Game-Over failure round (`None` if zero failures occurred),
    /// keeping cliff anchors laser-focused on actual death rounds rather than late non-fatal busts.
    fn p75_fail_round(&self) -> Option<usize> {
        if self.fail_rounds.is_empty() {
            return None;
        }
        let mut sorted = self.fail_rounds.clone();
        sorted.sort_unstable();
        let idx = ((sorted.len() * 3) / 4).min(sorted.len() - 1);
        Some(sorted[idx])
    }
}

fn collect_policy_episodes_batched(
    data: &GameData,
    cpu_net: &CpuNet,
    episodes: usize,
    base_seed: u64,
) -> (Vec<ChallengeState>, McDataset, f64, f64) {
    if episodes == 0 {
        return (Vec::new(), McDataset::default(), 0.0, 0.0);
    }
    let cool_act = Action::UseCoolOff.to_index();
    let cool_limit = data.self_destruct_use_count;
    let mc_stride = if episodes <= 64 { 1 } else { 8 };

    let mut eps: Vec<PolEpState> = (0..episodes)
        .into_par_iter()
        .map(|e| PolEpState::new(data, base_seed + e as u64))
        .collect();

    let mut nn_indices: Vec<usize> = Vec::with_capacity(episodes);
    let mut batch_obs: Vec<f32> = Vec::with_capacity(episodes * OBS_DIM);
    let mut batch_mask: Vec<bool> = Vec::with_capacity(episodes * NUM_ACTIONS);
    let mut batch_lp: Vec<f32> = Vec::with_capacity(episodes * NUM_ACTIONS);
    let mut actions: Vec<usize> = vec![0; episodes];

    loop {
        // 1. Prepare masks & observations in parallel, skipping NN on forced 1-action steps.
        eps.par_iter_mut()
            .filter(|ep| !ep.st.is_terminal())
            .for_each(|ep| {
                ep.st.legal_action_mask(data, &mut ep.step_mask);
                let mut cnt = 0usize;
                let mut first = 0usize;
                for (i, &ok) in ep.step_mask.iter().enumerate() {
                    if ok {
                        if cnt == 0 {
                            first = i;
                        }
                        cnt += 1;
                    }
                }
                ep.legal_count = cnt;
                let capture_mc = ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
                    || ep.st.lp == 0
                    || ep.st.phase == Phase::SoulShop
                    || ep.step_count.is_multiple_of(mc_stride);
                if cnt > 1 || capture_mc {
                    ep.st.write_obs(data, &mut ep.step_obs);
                }
                ep.forced_act = if cnt <= 1 { Some(first) } else { None };
            });

        nn_indices.clear();
        batch_obs.clear();
        batch_mask.clear();
        for (idx, ep) in eps.iter().enumerate() {
            if ep.st.is_terminal() {
                continue;
            }
            if let Some(a) = ep.forced_act {
                actions[idx] = a;
            } else {
                nn_indices.push(idx);
                batch_obs.extend_from_slice(&ep.step_obs);
                batch_mask.extend_from_slice(&ep.step_mask);
            }
        }

        if nn_indices.is_empty() && eps.iter().all(|ep| ep.st.is_terminal()) {
            break;
        }

        // 2. Run batched BLAS CpuNet only on choice states (`legal_count > 1`).
        let nn_n = nn_indices.len();
        if nn_n > 0 {
            batch_lp.resize(nn_n * NUM_ACTIONS, 0.0);
            cpu_net.infer_batch_actor(&batch_obs, &batch_mask, nn_n, &mut batch_lp);
            for (row, &ep_idx) in nn_indices.iter().enumerate() {
                let lp_row = &batch_lp[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let mask_row = &batch_mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                actions[ep_idx] = select_greedy_action(lp_row, mask_row);
            }
        }

        // 3. Step all active episodes in parallel & replay only when a bust occurs.
        eps.par_iter_mut()
            .zip(actions.par_iter())
            .filter(|(ep, _)| !ep.st.is_terminal())
            .for_each(|(ep, &act)| {
                let cur_round = ep.st.round;
                let capture_mc = ep.round_step_count < ROUND_HEAD_STRIDE1_STEPS
                    || ep.st.lp == 0
                    || ep.st.phase == Phase::SoulShop
                    || ep.step_count.is_multiple_of(mc_stride);
                let obs_slot = if capture_mc {
                    let s = ep.mc_obs.len() / OBS_DIM;
                    ep.mc_obs.extend_from_slice(&ep.step_obs);
                    Some(s)
                } else {
                    None
                };

                if ep.legal_count > 1 {
                    if ep.st.phase == Phase::SoulShop && !ep.st.shop_is_lose {
                        ep.cur_round_shop.push(ep.st.clone());
                    } else if ep.st.phase == Phase::TrickPhase
                        && ep.st.cool_off_uses + 1 >= cool_limit
                        && ep.step_mask[cool_act]
                    {
                        ep.harvested.push(ep.st.clone());
                    }
                }
                ep.round_actions.push(act);

                let res = ep.st.step(data, act);
                ep.cleared = res.cleared;
                ep.step_count += 1;
                ep.round_step_count += 1;
                ep.mc_trace.push(McTraceStep {
                    obs_slot,
                    round: cur_round.min(99) as u8,
                    reward: res.reward,
                    round_cleared: res.round_cleared,
                    player_busted: res.player_busted,
                    done: res.done,
                    cleared: res.cleared,
                });

                if res.player_busted {
                    ep.bust_rounds.push(cur_round.min(99));
                    replay_round_tail_on_bust(
                        data,
                        &ep.round_start_snap,
                        &ep.round_actions,
                        cool_act,
                        cool_limit,
                        &mut ep.harvested,
                    );
                    // Harvest rolling window of recent Win SoulShop decisions leading into ANY bust.
                    for mut shop_states in ep.recent_round_shops.drain(..) {
                        ep.harvested.append(&mut shop_states);
                    }
                    ep.round_start_snap = ep.st.clone();
                    ep.round_actions.clear();
                    ep.round_step_count = 0;
                } else if res.round_advanced {
                    let finished_shop = std::mem::take(&mut ep.cur_round_shop);
                    if !finished_shop.is_empty() {
                        if ep.recent_round_shops.len() >= RECENT_SHOP_ROUNDS {
                            ep.recent_round_shops.pop_front();
                        }
                        ep.recent_round_shops.push_back(finished_shop);
                    }
                    ep.round_start_snap = ep.st.clone();
                    ep.round_actions.clear();
                    ep.round_step_count = 0;
                }
            });
    }

    let cleared_cnt = eps.iter().filter(|ep| ep.cleared).count();
    let zero_deaths = eps
        .iter()
        .filter(|ep| ep.cleared && ep.st.total_busts == 0)
        .count();
    let pol_col_clr = (cleared_cnt as f64) * 100.0 / (episodes.max(1) as f64);
    let pol_col_nd = (zero_deaths as f64) * 100.0 / (episodes.max(1) as f64);

    let mut all_harvested = Vec::new();
    let total_mc: usize = eps.iter().map(|ep| ep.mc_obs.len() / OBS_DIM).sum();
    let mut mc = McDataset::default();
    mc.obs.reserve_exact(total_mc * OBS_DIM);
    mc.ret.reserve_exact(total_mc);
    mc.round_win.reserve_exact(total_mc);
    mc.run_clear.reserve_exact(total_mc);
    mc.round.reserve_exact(total_mc);
    for ep in eps {
        all_harvested.extend(ep.harvested);
        for &br in &ep.bust_rounds {
            if br < mc.bust_round_counts.len() {
                mc.bust_round_counts[br] += 1;
            }
        }
        if !ep.cleared {
            mc.fail_rounds.push(ep.st.round.min(99));
        }

        let run_clear_y = if ep.cleared { 1.0f32 } else { 0.0f32 };
        let mut g_ret = 0.0f32;
        let mut future_round_ok = ep.cleared;
        for step in ep.mc_trace.iter().rev() {
            let non_term = if step.done { 0.0 } else { 1.0 };
            let gamma = if step.round_cleared {
                GAMMA_ROUND
            } else {
                GAMMA_INTRA
            };
            g_ret = step.reward + gamma * non_term * g_ret;

            let cur_round_ok = if step.cleared || step.round_cleared {
                true
            } else if step.player_busted || step.done {
                false
            } else {
                future_round_ok
            };
            future_round_ok = cur_round_ok;

            if let Some(slot) = step.obs_slot {
                mc.obs
                    .extend_from_slice(&ep.mc_obs[slot * OBS_DIM..(slot + 1) * OBS_DIM]);
                mc.ret.push(g_ret);
                mc.round_win.push(if cur_round_ok { 1.0 } else { 0.0 });
                mc.run_clear.push(run_clear_y);
                mc.round.push(step.round);
            }
        }
    }

    (all_harvested, mc, pol_col_clr, pol_col_nd)
}

struct AnchorEpisodeOut {
    survived_clear: bool,
    survived_zero_death: bool,
    stats: PhaseStats,
    batch: SampleBatch,
    cache_hits: usize,
    cache_total: usize,
    skipped_searches: usize,
    gate_rk_checked: usize,
    gate_rk_disagreed: usize,
}

fn collect_anchor_search_episode(
    data: &GameData,
    cpu_net: &CpuNet,
    ep_seed: u64,
    max_round: Option<usize>,
    cliff_round: Option<usize>,
) -> AnchorEpisodeOut {
    let mut st = ChallengeState::new(data, ep_seed);
    let mut obs_tmp = [0.0f32; OBS_DIM];
    let mut mask_tmp = [false; NUM_ACTIONS];
    let mut lp_tmp = [0.0f32; NUM_ACTIONS];
    let mut actor_scratch = CpuScratch::new();
    let mut leaf_cache = LeafCache::new();
    let mut keep_rng = Rng::new(ep_seed ^ 0x517c_c1b7_2722_0a95);
    let mut batch = SampleBatch::default();
    let mut stats = PhaseStats::default();
    let mut cleared = false;
    let mut skipped_searches = 0usize;
    let mut gate_rk_checked = 0usize;
    let mut gate_rk_disagreed = 0usize;

    while !st.is_terminal() && max_round.is_none_or(|mr| st.round <= mr) {
        st.legal_action_mask(data, &mut mask_tmp);
        let legal_count = mask_tmp.iter().filter(|&&ok| ok).count();
        if legal_count <= 1 {
            let act = mask_tmp.iter().position(|&ok| ok).unwrap_or(0);
            let res = st.step(data, act);
            cleared = res.cleared;
            continue;
        }

        let is_strategic = matches!(st.phase, Phase::FamRuleSuggest | Phase::SoulShop);
        let is_cliff_or_zero_lp = st.lp == 0 || cliff_round.is_some_and(|cr| st.round <= cr);
        let random_keep = keep_rng.chance_f32(0.20);

        if !is_strategic && !is_cliff_or_zero_lp && !random_keep {
            st.write_obs(data, &mut obs_tmp);
            let has_bust_risk = st.is_board_phase() && board_bust_risk(&obs_tmp).1 > 0.0;
            if !has_bust_risk {
                cpu_net.infer_actor_one(&obs_tmp, &mask_tmp, &mut lp_tmp, &mut actor_scratch);
                let pol_act = select_greedy_action(&lp_tmp, &mask_tmp);
                if symmetric_class_prob(&st, &mask_tmp, &lp_tmp, pol_act) >= ANCHOR_CONF_GATE {
                    skipped_searches += 1;
                    let res = st.step(data, pol_act);
                    cleared = res.cleared;
                    continue;
                }
            }
        }

        let dec = select_action_for_distill_cached(data, cpu_net, &st, &mut leaf_cache);
        if !is_strategic && !is_cliff_or_zero_lp && random_keep && !dec.has_bust_risk {
            let pol_act = select_greedy_action(&dec.root_lp, &mask_tmp);
            if symmetric_class_prob(&st, &mask_tmp, &dec.root_lp, pol_act) >= ANCHOR_CONF_GATE {
                gate_rk_checked += 1;
                if dec.disagreed {
                    gate_rk_disagreed += 1;
                }
            }
        }
        stats.record(st.phase, st.lp, dec.disagreed);
        let is_critical = dec.disagreed
            || dec.low_conf
            || dec.has_bust_risk
            || is_strategic
            || is_cliff_or_zero_lp;
        let pw = if is_critical {
            Some(if dec.disagreed && is_cliff_or_zero_lp {
                4.0
            } else if dec.disagreed {
                3.0
            } else if is_cliff_or_zero_lp {
                2.5
            } else if dec.has_bust_risk {
                2.0
            } else {
                1.5
            })
        } else if random_keep {
            Some(1.0)
        } else {
            None
        };
        if let Some(w) = pw {
            st.write_obs(data, &mut obs_tmp);
            batch.push(&obs_tmp, &mask_tmp, &dec.pi, w);
        }

        let res = st.step(data, dec.action);
        cleared = res.cleared;
    }

    let survived_clear = match max_round {
        Some(mr) => cleared || st.round > mr,
        None => cleared,
    };
    let survived_zero_death = survived_clear && st.total_busts == 0;
    AnchorEpisodeOut {
        survived_clear,
        survived_zero_death,
        stats,
        batch,
        cache_hits: leaf_cache.hits,
        cache_total: leaf_cache.total,
        skipped_searches,
        gate_rk_checked,
        gate_rk_disagreed,
    }
}

fn fill_cyclic_indices(out: &mut Vec<i64>, perm: &[i64], cursor: &mut usize, count: usize) {
    out.clear();
    let len = perm.len();
    for _ in 0..count {
        out.push(perm[*cursor]);
        *cursor += 1;
        if *cursor >= len {
            *cursor = 0;
        }
    }
}

/// Runs AlphaZero Policy+Value Iteration (PVI):
/// batched `CpuNet` episode collection + bust action-replay DAgger + Greedy MC Critic refit,
/// stratified 50/50 actor updates with decayed pool weights and grouped `AdamW`.
pub fn run_distillation(data: &GameData, cfg: &DistillConfig, resume_path: &Path) -> Result<()> {
    std::fs::create_dir_all(&cfg.out_dir)?;
    let mut net = PolicyValueNet::new(cfg.device);
    net.load(resume_path)?;
    net.save(&cfg.out_dir.join("best.ot"))?;

    let (base_sum, _) = eval_greedy_policy_cpu(
        data,
        &CpuNet::from_net(&net),
        cfg.eval_episodes,
        DISTILL_VAL_SEED,
        None,
    );
    let mut best_summary = base_sum.clone();
    write_metrics_json(&cfg.out_dir.join("best_metrics.json"), &base_sum)?;
    println!(
        "iter=0/{} baseline pol_clr={:5.1}% pol_nd={:5.1}% pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} ev_r={:.2}",
        cfg.iters,
        base_sum.clear_rate * 100.0,
        base_sum.zero_death_rate * 100.0,
        base_sum.mean_lp_remaining,
        base_sum.mean_turns_per_round,
        base_sum.mean_final_level,
        base_sum.mean_round,
    );

    let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
    let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);

    let mut rng = Rng::new(cfg.seed ^ 0x9e37_79b9_7f4a_7c15);
    let start = Instant::now();
    let total_epochs = (cfg.iters * cfg.epochs).max(1);
    let zero_t = Tensor::zeros([1], (Kind::Float, cfg.device));
    let bin_edges_t = make_value_bin_edges(cfg.device);
    let mut global_epoch = 0usize;
    let mut dagger_pool = SampleBatch::default();

    for iter in 0..cfg.iters {
        let t_pol = Instant::now();
        let pol_cpu_net = CpuNet::from_net(&net);
        let pol_seed = cfg.seed + (iter as u64) * 100_000;
        let (mut harvested, mc_data, pol_col_clr, pol_col_nd) =
            collect_policy_episodes_batched(data, &pol_cpu_net, cfg.policy_episodes, pol_seed);
        if harvested.len() > MAX_HARVESTED_PER_ITER {
            // Uniform random subset preserving within-episode chronological order for LeafCache locality.
            let mut keep_idx: Vec<usize> = (0..harvested.len()).collect();
            for i in 0..MAX_HARVESTED_PER_ITER {
                let j = i + rng.gen_range(harvested.len() - i);
                keep_idx.swap(i, j);
            }
            keep_idx.truncate(MAX_HARVESTED_PER_ITER);
            keep_idx.sort_unstable();
            let mut kept = Vec::with_capacity(MAX_HARVESTED_PER_ITER);
            let mut src_iter = harvested.into_iter().enumerate();
            for target in keep_idx {
                for (idx, st) in src_iter.by_ref() {
                    if idx == target {
                        kept.push(st);
                        break;
                    }
                }
            }
            harvested = kept;
        }
        let dt_pol = t_pol.elapsed().as_secs_f64();

        let cliff_round = mc_data.p75_fail_round();

        // Policy Evaluation BEFORE Policy Improvement: refit the separate critic VarStore
        // on fresh on-policy Greedy MC returns & Dual-Horizon labels (`P_round`, `P_clear`) using
        // dedicated `CRITIC_REFIT_BATCH = 2048` and chunked upload + per-minibatch gather.
        let t_ref = Instant::now();
        let mut last_vf = 0.0f64;
        let mut last_rbce = 0.0f64;
        let mut last_cbce = 0.0f64;
        let n_mc = mc_data.len();
        if n_mc > 0 {
            let c_prog = (iter as f64) / (cfg.iters.max(1) as f64);
            let c_cos = 0.5 * (1.0 + (std::f64::consts::PI * c_prog.clamp(0.0, 1.0)).cos());
            // Scale Critic LR 2x for 4x larger refit batch (`512 -> 2048`, exact sqrt-batch rule).
            let c_lr = cfg.lr * 0.1 + (cfg.lr - cfg.lr * 0.1) * c_cos;

            let McDataset {
                obs: mc_obs,
                ret: mc_ret,
                round_win: mc_yr,
                run_clear: mc_yc,
                round: mc_round,
                bust_round_counts,
                fail_rounds: _,
            } = mc_data;

            let mc_obs_t = Tensor::empty([n_mc as i64, OBS_DIM as i64], (Kind::Float, cfg.device));
            let mut up_off = 0usize;
            while up_off < n_mc {
                let len = MC_UPLOAD_CHUNK.min(n_mc - up_off);
                let chunk = Tensor::from_slice(&mc_obs[up_off * OBS_DIM..(up_off + len) * OBS_DIM])
                    .view([len as i64, OBS_DIM as i64]);
                mc_obs_t.narrow(0, up_off as i64, len as i64).copy_(&chunk);
                up_off += len;
            }
            let mc_ret_t = Tensor::from_slice(&mc_ret).to_device(cfg.device);
            let mc_yr_t = Tensor::from_slice(&mc_yr).to_device(cfg.device);
            let mc_yc_t = Tensor::from_slice(&mc_yc).to_device(cfg.device);
            drop(mc_obs);
            drop(mc_ret);
            drop(mc_yr);
            drop(mc_yc);

            let mut round_slots: Vec<Vec<i64>> = vec![Vec::new(); 100];
            for (idx, &r) in mc_round.iter().enumerate() {
                round_slots[(r as usize).min(99)].push(idx as i64);
            }
            let mut active_rounds: Vec<(usize, Vec<i64>)> = round_slots
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .collect();
            let n_active = active_rounds.len();
            let mut round_sizes: Vec<usize> = active_rounds.iter().map(|(_, v)| v.len()).collect();
            round_sizes.sort_unstable();
            let base_cap = round_sizes[round_sizes.len() / 4].max(1);
            let total_busts: usize = active_rounds
                .iter()
                .map(|&(r, _)| bust_round_counts[r])
                .sum();

            let mb = CRITIC_REFIT_BATCH.min(n_mc).max(1);
            let mut vf_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut rbce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut cbce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
            let mut c_batches = 0usize;
            let mut epoch_indices = Vec::new();

            for _ in 0..CRITIC_REFIT_EPOCHS {
                epoch_indices.clear();
                for (r, bucket) in &mut active_rounds {
                    rng.shuffle(bucket);
                    let bust_boost = if total_busts > 0 {
                        let frac = (bust_round_counts[*r] as f64) / (total_busts as f64);
                        ((base_cap as f64) * frac * (n_active as f64) * 0.25).round() as usize
                    } else {
                        0
                    };
                    let target = (base_cap + bust_boost).min(bucket.len() * MAX_ROUND_REPEAT);
                    let full_passes = target / bucket.len();
                    let rem = target % bucket.len();
                    for _ in 0..full_passes {
                        epoch_indices.extend_from_slice(bucket);
                    }
                    epoch_indices.extend_from_slice(&bucket[..rem]);
                }
                rng.shuffle(&mut epoch_indices);

                let perm_t = Tensor::from_slice(&epoch_indices).to_device(cfg.device);
                let n_ep = epoch_indices.len() as i64;

                let mut start_idx = 0i64;
                while start_idx < n_ep {
                    let len = (mb as i64).min(n_ep - start_idx);
                    let idx = perm_t.narrow(0, start_idx, len);
                    let b_obs = mc_obs_t.index_select(0, &idx);
                    let b_ret = mc_ret_t.index_select(0, &idx);
                    let b_yr = mc_yr_t.index_select(0, &idx);
                    let b_yc = mc_yc_t.index_select(0, &idx);

                    let (value_logits, _, round_logits, clear_logits) = net.forward_critic(&b_obs);
                    let target_probs = hl_gauss_targets(&b_ret, &bin_edges_t);
                    let value_loss = -(target_probs * value_logits.log_softmax(-1, Kind::Float))
                        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                        .mean(Kind::Float);
                    let rnd_loss = (round_logits.clamp_min(0.0) - &round_logits * &b_yr
                        + (-round_logits.abs()).exp().log1p())
                    .mean(Kind::Float);
                    let clr_loss = (clear_logits.clamp_min(0.0) - &clear_logits * &b_yc
                        + (-clear_logits.abs()).exp().log1p())
                    .mean(Kind::Float);
                    let critic_loss = &value_loss + &rnd_loss + &clr_loss;

                    critic_opt.backward_step(&critic_loss, c_lr, 0.5);

                    vf_acc += value_loss.detach();
                    rbce_acc += rnd_loss.detach();
                    cbce_acc += clr_loss.detach();
                    c_batches += 1;
                    start_idx += len;
                }
            }

            let cbf = c_batches.max(1) as f64;
            last_vf = f64::try_from(&vf_acc).unwrap_or(0.0) / cbf;
            last_rbce = f64::try_from(&rbce_acc).unwrap_or(0.0) / cbf;
            last_cbce = f64::try_from(&cbce_acc).unwrap_or(0.0) / cbf;
        }
        let dt_ref = t_ref.elapsed().as_secs_f64();

        // Rebuild CpuNet with freshly calibrated critic before running Search Oracle.
        let t_srch = Instant::now();
        let cpu_net = CpuNet::from_net(&net);

        struct LabeledCrisis {
            stats: PhaseStats,
            obs: [f32; OBS_DIM],
            mask: [bool; NUM_ACTIONS],
            pi: [f32; NUM_ACTIONS],
            pw: f32,
            disagreed: bool,
        }

        let cliff_eps = match cliff_round {
            Some(cr) if cr < 99 && cfg.anchor_episodes > 0 => {
                let base = (cfg.anchor_episodes * 4).min(MAX_CLIFF_ANCHOR_EPISODES);
                (base * 18 / cr.max(9)).clamp(cfg.anchor_episodes.min(8), MAX_CLIFF_ANCHOR_EPISODES)
            }
            _ => 0,
        };

        // Unified single Rayon pool with AtomicUsize LPT dispatch (longest-first: anchor, then
        // cliff, then DAgger chunks) so long anchor episodes never start late on the tail.
        // Search uses `_seq` CpuNet calls internally so workers never nest Rayon or oversubscribe.
        enum SearchTask<'a> {
            Anchor(u64),
            Cliff(u64),
            Dagger(&'a [ChallengeState]),
        }
        enum SearchOut {
            Anchor(AnchorEpisodeOut),
            Cliff(AnchorEpisodeOut),
            Dagger(Vec<LabeledCrisis>, usize, usize),
        }

        let mut tasks: Vec<SearchTask<'_>> = Vec::with_capacity(
            cfg.anchor_episodes + cliff_eps + harvested.len().div_ceil(DAGGER_TASK_CHUNK),
        );
        for ep in 0..cfg.anchor_episodes {
            tasks.push(SearchTask::Anchor(
                cfg.seed + 50_000 + (iter as u64) * 100_000 + ep as u64,
            ));
        }
        for ep in 0..cliff_eps {
            tasks.push(SearchTask::Cliff(
                cfg.seed + 75_000 + (iter as u64) * 100_000 + ep as u64,
            ));
        }
        for chunk in harvested.chunks(DAGGER_TASK_CHUNK) {
            tasks.push(SearchTask::Dagger(chunk));
        }

        let next_task = AtomicUsize::new(0);
        let n_workers = rayon::current_num_threads().max(1).min(tasks.len().max(1));
        let mut indexed_outputs: Vec<(usize, SearchOut)> = (0..n_workers)
            .into_par_iter()
            .flat_map(|_| {
                let mut local = Vec::new();
                loop {
                    let t_idx = next_task.fetch_add(1, Ordering::Relaxed);
                    if t_idx >= tasks.len() {
                        break;
                    }
                    let out = match tasks[t_idx] {
                        SearchTask::Anchor(ep_seed) => {
                            SearchOut::Anchor(collect_anchor_search_episode(
                                data,
                                &cpu_net,
                                ep_seed,
                                None,
                                cliff_round,
                            ))
                        }
                        SearchTask::Cliff(ep_seed) => {
                            SearchOut::Cliff(collect_anchor_search_episode(
                                data,
                                &cpu_net,
                                ep_seed,
                                cliff_round,
                                cliff_round,
                            ))
                        }
                        SearchTask::Dagger(chunk) => {
                            let mut leaf_cache = LeafCache::new();
                            let mut out = Vec::with_capacity(chunk.len());
                            for hst in chunk {
                                let mut o = [0.0f32; OBS_DIM];
                                let mut m = [false; NUM_ACTIONS];
                                hst.write_obs(data, &mut o);
                                hst.legal_action_mask(data, &mut m);
                                let dec = select_action_for_distill_cached(
                                    data,
                                    &cpu_net,
                                    hst,
                                    &mut leaf_cache,
                                );
                                let mut st = PhaseStats::default();
                                st.record(hst.phase, hst.lp, dec.disagreed);
                                let pw = if dec.disagreed { 6.0 } else { 1.5 };
                                out.push(LabeledCrisis {
                                    stats: st,
                                    obs: o,
                                    mask: m,
                                    pi: dec.pi,
                                    pw,
                                    disagreed: dec.disagreed,
                                });
                            }
                            SearchOut::Dagger(out, leaf_cache.hits, leaf_cache.total)
                        }
                    };
                    local.push((t_idx, out));
                }
                local
            })
            .collect();
        indexed_outputs.sort_unstable_by_key(|(idx, _)| *idx);
        let outputs: Vec<SearchOut> = indexed_outputs.into_iter().map(|(_, o)| o).collect();
        let dt_srch = t_srch.elapsed().as_secs_f64();

        let mut labeled = Vec::with_capacity(harvested.len());
        let mut anchor_res = Vec::with_capacity(cfg.anchor_episodes);
        let mut cliff_res = Vec::with_capacity(cliff_eps);
        let mut cache_hits = 0usize;
        let mut cache_total = 0usize;
        for out in outputs {
            match out {
                SearchOut::Anchor(a) => anchor_res.push(a),
                SearchOut::Cliff(c) => cliff_res.push(c),
                SearchOut::Dagger(mut items, hits, tot) => {
                    labeled.append(&mut items);
                    cache_hits += hits;
                    cache_total += tot;
                }
            }
        }

        // Decay previous DAgger pool weights before merging fresh crisis states.
        for w in &mut dagger_pool.pw {
            *w *= DAGGER_POOL_DECAY;
        }
        let dagger_new = labeled.len();
        let mut dagger_dis = 0usize;
        let mut dag_stats = PhaseStats::default();
        for item in labeled {
            dag_stats.merge(&item.stats);
            if item.disagreed {
                dagger_dis += 1;
            }
            dagger_pool.push(&item.obs, &item.mask, &item.pi, item.pw);
        }
        dagger_pool.trim_oldest_to(MAX_DAGGER_POOL);
        let dag_dis_pct = (dagger_dis as f64) * 100.0 / (dagger_new.max(1) as f64);

        let n_anch = anchor_res.len().max(1) as f64;
        let srch_clr =
            (anchor_res.iter().filter(|r| r.survived_clear).count() as f64) * 100.0 / n_anch;
        let srch_nd =
            (anchor_res.iter().filter(|r| r.survived_zero_death).count() as f64) * 100.0 / n_anch;
        let cliff_clr = if cliff_res.is_empty() {
            0.0
        } else {
            (cliff_res.iter().filter(|r| r.survived_clear).count() as f64) * 100.0
                / (cliff_res.len() as f64)
        };
        let mut anch_stats = PhaseStats::default();
        let mut anchor_batch = SampleBatch::default();
        let mut gate_skips = 0usize;
        let mut gate_rk_checked = 0usize;
        let mut gate_rk_disagreed = 0usize;
        for ep in anchor_res.into_iter().chain(cliff_res) {
            anch_stats.merge(&ep.stats);
            anchor_batch.extend(&ep.batch);
            cache_hits += ep.cache_hits;
            cache_total += ep.cache_total;
            gate_skips += ep.skipped_searches;
            gate_rk_checked += ep.gate_rk_checked;
            gate_rk_disagreed += ep.gate_rk_disagreed;
        }
        let cache_hit_pct = (cache_hits as f64) * 100.0 / (cache_total.max(1) as f64);

        // Stratified 50/50 actor updates on &net.actor_vs (single per-epoch index upload, zero per-step H2D syncs).
        let t_act = Instant::now();
        let n_dag = dagger_pool.len();
        let n_anc = anchor_batch.len();
        let mut last_ce = 0.0f64;
        let mut last_ent = 0.0f64;

        if n_dag + n_anc > 0 {
            let dag_tensors = (n_dag > 0).then(|| dagger_pool.to_device_tensors(cfg.device));
            let anc_tensors = (n_anc > 0).then(|| anchor_batch.to_device_tensors(cfg.device));
            let mut dag_perm: Vec<i64> = (0..n_dag as i64).collect();
            let mut anc_perm: Vec<i64> = (0..n_anc as i64).collect();

            let mb = cfg.batch_size.max(2);
            let steps_per_epoch = (n_dag + n_anc).div_ceil(mb).max(1);
            let mut d_epoch_buf = Vec::new();
            let mut a_epoch_buf = Vec::new();

            for _epoch in 0..cfg.epochs {
                let progress = (global_epoch as f64) / (total_epochs as f64);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress.clamp(0.0, 1.0)).cos());
                let cur_lr = cfg.lr * 0.1 + (cfg.lr - cfg.lr * 0.1) * cosine;
                global_epoch += 1;

                rng.shuffle(&mut dag_perm);
                rng.shuffle(&mut anc_perm);
                let mut d_cur = 0usize;
                let mut a_cur = 0usize;

                let (d_take, a_take) = match (&dag_tensors, &anc_tensors) {
                    (Some(_), Some(_)) => {
                        let dt = (mb / 2).max(1);
                        let at = mb.saturating_sub(dt).max(1);
                        (dt, at)
                    }
                    (Some(_), None) => (mb.min(n_dag), 0),
                    (None, Some(_)) => (0, mb.min(n_anc)),
                    (None, None) => unreachable!(),
                };
                let d_epoch_t = if d_take > 0 {
                    fill_cyclic_indices(
                        &mut d_epoch_buf,
                        &dag_perm,
                        &mut d_cur,
                        steps_per_epoch * d_take,
                    );
                    Some(Tensor::from_slice(&d_epoch_buf).to_device(cfg.device))
                } else {
                    None
                };
                let a_epoch_t = if a_take > 0 {
                    fill_cyclic_indices(
                        &mut a_epoch_buf,
                        &anc_perm,
                        &mut a_cur,
                        steps_per_epoch * a_take,
                    );
                    Some(Tensor::from_slice(&a_epoch_buf).to_device(cfg.device))
                } else {
                    None
                };

                let mut ce_acc = Tensor::zeros([], (Kind::Float, cfg.device));
                let mut ent_acc = Tensor::zeros([], (Kind::Float, cfg.device));
                let mut batches = 0usize;

                for step in 0..steps_per_epoch {
                    let (b_obs, b_mask, b_pi, b_pw) = match (&dag_tensors, &anc_tensors) {
                        (Some((do_, dm, dp, dw)), Some((ao, am, ap, aw))) => {
                            let d_idx = d_epoch_t.as_ref().unwrap().narrow(
                                0,
                                (step * d_take) as i64,
                                d_take as i64,
                            );
                            let a_idx = a_epoch_t.as_ref().unwrap().narrow(
                                0,
                                (step * a_take) as i64,
                                a_take as i64,
                            );
                            (
                                Tensor::cat(
                                    &[do_.index_select(0, &d_idx), ao.index_select(0, &a_idx)],
                                    0,
                                ),
                                Tensor::cat(
                                    &[dm.index_select(0, &d_idx), am.index_select(0, &a_idx)],
                                    0,
                                ),
                                Tensor::cat(
                                    &[dp.index_select(0, &d_idx), ap.index_select(0, &a_idx)],
                                    0,
                                ),
                                Tensor::cat(
                                    &[dw.index_select(0, &d_idx), aw.index_select(0, &a_idx)],
                                    0,
                                ),
                            )
                        }
                        (Some((do_, dm, dp, dw)), None) => {
                            let d_idx = d_epoch_t.as_ref().unwrap().narrow(
                                0,
                                (step * d_take) as i64,
                                d_take as i64,
                            );
                            (
                                do_.index_select(0, &d_idx),
                                dm.index_select(0, &d_idx),
                                dp.index_select(0, &d_idx),
                                dw.index_select(0, &d_idx),
                            )
                        }
                        (None, Some((ao, am, ap, aw))) => {
                            let a_idx = a_epoch_t.as_ref().unwrap().narrow(
                                0,
                                (step * a_take) as i64,
                                a_take as i64,
                            );
                            (
                                ao.index_select(0, &a_idx),
                                am.index_select(0, &a_idx),
                                ap.index_select(0, &a_idx),
                                aw.index_select(0, &a_idx),
                            )
                        }
                        (None, None) => unreachable!(),
                    };

                    let log_probs = net.forward_actor(&b_obs, &b_mask);
                    let ce_elem = -(&b_pi * &log_probs)
                        .where_self(&b_mask, &zero_t)
                        .sum_dim_intlist([-1].as_slice(), false, Kind::Float);
                    let pw_sum = b_pw.sum(Kind::Float).clamp_min(1.0e-6);
                    let ce_loss = (&ce_elem * &b_pw).sum(Kind::Float) / &pw_sum;

                    let probs = log_probs.exp();
                    let entropy = -(&probs * &log_probs)
                        .where_self(&b_mask, &zero_t)
                        .sum_dim_intlist([-1].as_slice(), false, Kind::Float)
                        .mean(Kind::Float);

                    actor_opt.backward_step(&ce_loss, cur_lr, 0.5);

                    ce_acc += ce_loss.detach();
                    ent_acc += entropy.detach();
                    batches += 1;
                }

                let bf = batches.max(1) as f64;
                last_ce = f64::try_from(&ce_acc).unwrap_or(0.0) / bf;
                last_ent = f64::try_from(&ent_acc).unwrap_or(0.0) / bf;
            }
        }
        let dt_act = t_act.elapsed().as_secs_f64();

        let t_ev = Instant::now();
        let (summary, _) = eval_greedy_policy_cpu(
            data,
            &CpuNet::from_net(&net),
            cfg.eval_episodes,
            DISTILL_VAL_SEED,
            None,
        );
        let dt_ev = t_ev.elapsed().as_secs_f64();
        println!(
            "iter={}/{} col={:5.1}%/{:5.1}% dag_new={:5} dag_pool={:6} dag_dis={:4.1}% srch={:5.1}%/{:5.1}% cliff=R{:2}({:5.1}%/{}) mc={:6} | pol_clr={:5.1}% pol_nd={:5.1}% pol_lp={:.3} t/R={:.2} pol_lvl={:4.1} | ce={:.4} ent={:.3} vf={:.3} r_bce={:.3} c_bce={:.3} elapsed={:.1}s [pol={:.1}s ref={:.1}s srch={:.1}s act={:.1}s ev={:.1}s cache={:.1}% skip={} gate_dis={}/{}]",
            iter + 1,
            cfg.iters,
            pol_col_clr,
            pol_col_nd,
            dagger_new,
            dagger_pool.len(),
            dag_dis_pct,
            srch_clr,
            srch_nd,
            cliff_round.unwrap_or(0),
            cliff_clr,
            cliff_eps,
            n_mc,
            summary.clear_rate * 100.0,
            summary.zero_death_rate * 100.0,
            summary.mean_lp_remaining,
            summary.mean_turns_per_round,
            summary.mean_final_level,
            last_ce,
            last_ent,
            last_vf,
            last_rbce,
            last_cbce,
            start.elapsed().as_secs_f64(),
            dt_pol,
            dt_ref,
            dt_srch,
            dt_act,
            dt_ev,
            cache_hit_pct,
            gate_skips,
            gate_rk_disagreed,
            gate_rk_checked,
        );
        println!("{}", dag_stats.fmt_line("DAgger"));
        println!("{}", anch_stats.fmt_line("Anchor"));

        net.save(&cfg.out_dir.join("latest.ot"))?;
        if is_better_eval(&summary, &best_summary) {
            best_summary = summary.clone();
            net.save(&cfg.out_dir.join("best.ot"))?;
            write_metrics_json(&cfg.out_dir.join("best_metrics.json"), &summary)?;
        }
    }

    Ok(())
}
