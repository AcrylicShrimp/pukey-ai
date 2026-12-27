use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use pukey_sim::action::CardKind;
use pukey_sim::data::NUM_DRINKS;
use pukey_sim::state::{FAM_LIMIT, TRICK_DOPING};
use pukey_sim::{
    Action, ChallengeState, GLOBAL_DIM, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA,
    Rng, SLOT_DIM, SLOT_FIRST_PICK_OFFSET, SLOT_INTACT_OFFSET, SLOT_P_BUST_OFFSET,
};

use crate::cpu_infer::CpuNet;
use crate::select_greedy_action;

/// Inference backend trait implemented by both LibTorch-free `CpuNet` (`&CpuNet`) and
/// CUDA-Graph `EvalBackend` in `pukey-ai`.
pub trait SearchBackend: Copy {
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]);
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    );
    fn infer_batch_critic_seq(
        self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    );
}

impl SearchBackend for &CpuNet {
    #[inline]
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        CpuNet::infer_actor_one_tls(self, obs, mask, out_lp);
    }

    #[inline]
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        CpuNet::infer_batch_actor_seq(self, obs_flat, mask_flat, batch, out_lp);
    }

    #[inline]
    fn infer_batch_critic_seq(
        self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        CpuNet::infer_batch_critic_seq(self, obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
    }
}

// Separated Inner (1-round tactical) + Outer (99-round strategic, gamma = 1.0) utility:
// - `v_round` (`W_ROUND = 5.0`): 1-round win prob * turn-speed (`0.99^rem_turns`), resets at round end
// - `v_rounds` (`W_ROUNDS = 0.5`): undiscounted expected remaining rounds cleared (`0..=99`)
// - `p_clear` (`W_CLEAR = 25.0`): P(clear Round 99)
// - `p_nd` (`W_ND = 6.0`): P(clear Round 99 with 0 further busts) — non-saturated across R19..R99
// - LP-aware immediate bust penalty: mild (`2.0`) when spare LP exists (since `p_nd` already drops
//   to `0.0` on any BustLeaf); strict clutch protection (`100.0`) on last life (`lp == 0`).
pub const W_ROUND: f32 = 5.0;
pub const W_ROUNDS: f32 = 0.5;
pub const W_CLEAR: f32 = 25.0;
pub const W_ND: f32 = 6.0;
pub const W_BUST_FATAL: f32 = 100.0;
pub const W_BUST_NONFATAL: f32 = 2.0;
const KL_TAU_COMBAT: f32 = 2.0;
const KL_TAU_MACRO: f32 = 3.0;
const BUST_EPS: f32 = 1e-4;

#[inline]
pub fn w_bust_for_lp(lp: i32) -> f32 {
    if lp <= 0 {
        W_BUST_FATAL
    } else {
        W_BUST_NONFATAL
    }
}

#[inline]
pub fn is_round_won(root_round: usize, root_is_win_shop: bool, st: &ChallengeState) -> bool {
    if root_is_win_shop {
        return false;
    }
    (!st.shop_is_lose && st.phase == Phase::SoulShop) || st.round > root_round
}

#[inline]
fn phase_kl_tau(phase: Phase) -> f32 {
    match phase {
        Phase::TrickPhase | Phase::SelectGlass => KL_TAU_COMBAT,
        _ => KL_TAU_MACRO,
    }
}

const MAX_TRICK_ROOT_EXTRA_PLIES: usize = 3; // Total 4 plies (root + 3 frontier plies)
const MAX_LOOKAHEAD_TRICK_PLIES: usize = 2; // 2 trick plies after BoardReroll / FamSuggest / Discard
const MAX_TURN2_TRICK_PLIES: usize = 1; // 1 fast trick ply on Turn t+1 lookahead
const MAX_TRICK_FRONTIER_PER_PLY: usize = 48;
const MAX_TURN2_FRONTIER: usize = 24;
const MAX_KEPT_MULTISETS: usize = 64;
const RESETTING_SHOT_ROOT_K: usize = 6;
const RESETTING_SHOT_INNER_K: usize = 3;
const FAM_CHANGE_TOP_K: usize = 6;

#[derive(Debug, Clone)]
pub struct SearchDecision {
    pub action: usize,
    pub pi: [f32; NUM_ACTIONS],
    pub root_lp: [f32; NUM_ACTIONS],
    pub disagreed: bool,
    pub low_conf: bool,
    pub has_bust_risk: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ActionScore {
    pub action: usize,
    pub utility: f32,
    pub prob: f32,
    pub bust: f32,
    pub v_round: f32,
    pub v_rounds: f32,
    pub p_clear: f32,
    pub p_nd: f32,
    pub equiv_mask: u8,
}

#[derive(Debug, Clone)]
pub struct SearchAdvice {
    pub decision: SearchDecision,
    pub root_v_rounds: f32,
    pub root_v_round: f32,
    pub root_p_clear: f32,
    pub root_p_nd: f32,
    pub candidates: Vec<ActionScore>,
    pub shop_subsets: Vec<(u8, TreeEval)>,
    pub shop_best_subset: Option<Vec<usize>>,
}

#[derive(Default)]
struct SearchTrace {
    candidates: Vec<ActionScore>,
    shop_subsets: Vec<(u8, TreeEval)>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TreeEval {
    pub bust: f32,
    pub v_round: f32,
    pub v_rounds: f32,
    pub p_clear: f32,
    pub p_nd: f32,
}

impl TreeEval {
    #[inline]
    pub fn utility(self, w_bust: f32) -> f32 {
        W_ROUND * self.v_round
            + W_ROUNDS * self.v_rounds
            + W_CLEAR * self.p_clear
            + W_ND * self.p_nd
            - w_bust * self.bust
    }
}

#[derive(Clone, Copy)]
struct RootCtx {
    round: usize,
    root_turn: u16,
    turns_elapsed: u16,
    busts: u16,
    is_win_shop: bool,
    w_bust: f32,
    charge_bust: bool,
    crn: u64,
    trip_death_chance: f32,
}

impl RootCtx {
    #[inline]
    fn from_state(data: &GameData, state: &ChallengeState) -> Self {
        Self {
            round: state.round,
            root_turn: state.effective_turn_in_round(),
            turns_elapsed: 0,
            busts: state.total_busts,
            is_win_shop: state.phase == Phase::SoulShop && !state.shop_is_lose,
            w_bust: w_bust_for_lp(state.lp),
            charge_bust: true,
            crn: state.root_crn_seed(),
            trip_death_chance: data.trip_death_chance.clamp(0.0, 1.0),
        }
    }

    #[inline]
    fn win_turn_disc(self, st: &ChallengeState) -> f32 {
        if self.is_win_shop {
            1.0
        } else {
            let dt = if st.round == self.round {
                st.effective_turn_in_round()
                    .saturating_sub(self.root_turn)
                    .max(self.turns_elapsed)
            } else {
                self.turns_elapsed
            };
            ROUND_TURN_GAMMA.powi(dt as i32)
        }
    }

    #[inline]
    fn leaf_turn_disc(self, st: &ChallengeState) -> f32 {
        let dt = st
            .effective_turn_in_round()
            .saturating_sub(self.root_turn)
            .max(self.turns_elapsed);
        ROUND_TURN_GAMMA.powi(dt as i32)
    }
}

struct LeafEvals {
    v_rounds: Vec<f32>,
    v_round: Vec<f32>,
    p_clear: Vec<f32>,
    p_nd: Vec<f32>,
}

enum SearchNode {
    Placeholder,
    Terminal(TreeEval),
    BustLeaf(usize, f32),
    RoundWinLeaf(usize, f32),
    Leaf(usize, f32),
    Frontier(usize),
    Chance(Vec<(f32, f32, SearchNode)>),
    Max(Vec<SearchNode>),
}

pub type SlotSig = (bool, bool, i32, i32, bool, [i64; NUM_DRINKS]);

#[inline]
fn one_hot_action(act: usize) -> [f32; NUM_ACTIONS] {
    let mut pi = [0.0f32; NUM_ACTIONS];
    if act < NUM_ACTIONS {
        pi[act] = 1.0;
    }
    pi
}

/// Returns `(min_bust, max_bust)` across intact unpicked glass slots from observation `p_player_bust`.
pub fn board_bust_risk(obs: &[f32]) -> (f32, f32) {
    let mut min_bust = f32::INFINITY;
    let mut max_bust = 0.0f32;
    let mut any = false;
    for s in 0..3 {
        let base = GLOBAL_DIM + s * SLOT_DIM;
        if obs[base + SLOT_INTACT_OFFSET] > 0.5 && obs[base + SLOT_FIRST_PICK_OFFSET] <= 0.5 {
            let pb = obs[base + SLOT_P_BUST_OFFSET];
            min_bust = min_bust.min(pb);
            max_bust = max_bust.max(pb);
            any = true;
        }
    }
    if any {
        (min_bust, max_bust)
    } else {
        (0.0, 0.0)
    }
}

const LEAF_CACHE_CAP: usize = 131_072;
const ACTOR_CACHE_CAP: usize = 32_768;

/// Zero-overhead identity hasher for pre-mixed 128-bit `obs_hash128` keys, eliminating
/// SipHash overhead on every `LeafCache` lookup and insertion.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (b as u64);
        }
    }
    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.0 = (i as u64) ^ ((i >> 64) as u64);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<IdentityHasher>>;

/// Exact observation-bit-hash leaf critic cache (`obs_hash128 -> [v_rounds, v_round, p_clear, p_nd]`)
/// and actor-output cache (`obs_hash128 ^ mask_hash -> [f32; NUM_ACTIONS]`) with reusable scratch
/// buffers for zero-allocation `eval_leaves` and `resolve_trick_frontiers` batches.
#[derive(Default)]
pub struct LeafCache {
    map: FastHashMap<u128, [f32; 4]>,
    actor_map: FastHashMap<u128, [f32; NUM_ACTIONS]>,
    miss_obs: Vec<f32>,
    miss_keys: Vec<u128>,
    miss_map: FastHashMap<u128, usize>,
    leaf_miss_slot: Vec<usize>,
    mv: Vec<f32>,
    mr: Vec<f32>,
    mc: Vec<f32>,
    mnd: Vec<f32>,
    a_miss_obs: Vec<f32>,
    a_miss_mask: Vec<bool>,
    a_miss_keys: Vec<u128>,
    a_miss_map: FastHashMap<u128, usize>,
    a_miss_slot: Vec<usize>,
    a_miss_lp: Vec<f32>,
    pub hits: usize,
    pub total: usize,
}

impl LeafCache {
    pub fn new() -> Self {
        Self {
            map: FastHashMap::with_capacity_and_hasher(1024, BuildHasherDefault::default()),
            actor_map: FastHashMap::with_capacity_and_hasher(512, BuildHasherDefault::default()),
            miss_obs: Vec::new(),
            miss_keys: Vec::new(),
            miss_map: FastHashMap::with_capacity_and_hasher(128, BuildHasherDefault::default()),
            leaf_miss_slot: Vec::new(),
            mv: Vec::new(),
            mr: Vec::new(),
            mc: Vec::new(),
            mnd: Vec::new(),
            a_miss_obs: Vec::new(),
            a_miss_mask: Vec::new(),
            a_miss_keys: Vec::new(),
            a_miss_map: FastHashMap::with_capacity_and_hasher(64, BuildHasherDefault::default()),
            a_miss_slot: Vec::new(),
            a_miss_lp: Vec::new(),
            hits: 0,
            total: 0,
        }
    }
}

#[inline]
fn actor_cache_key(obs: &[f32], mask: &[bool]) -> u128 {
    let mut m_bits = 0u64;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            m_bits |= 1u64 << i;
        }
    }
    let m_lo = m_bits.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let m_hi = m_bits.rotate_left(27).wrapping_mul(0x94d0_49bb_1331_11eb);
    obs_hash128(obs) ^ (((m_hi as u128) << 64) | (m_lo as u128))
}

/// Computes a fast 8-lane ILP-parallel 128-bit hash (folded 64x64->128 multiplies over `(f32, f32)`
/// pairs) over exact IEEE-754 bit patterns of `obs` (~11x faster than a serial 1-lane chain).
#[inline]
pub fn obs_hash128(obs: &[f32]) -> u128 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0x517c_c1b7_2722_0a95;
    const K4: u64 = 0xd6e8_feb8_6659_fd93;
    const K5: u64 = 0xa076_1d64_78bd_642f;
    const K6: u64 = 0xe703_7ed1_a0b4_28db;
    const K7: u64 = 0x8ebc_6af0_9c88_c6e3;

    #[inline(always)]
    fn fold_mul(a: u64, b: u64) -> u64 {
        let p = (a as u128).wrapping_mul(b as u128);
        (p as u64) ^ ((p >> 64) as u64)
    }

    let mut s = [K0, K1, K2, K3, K4, K5, K6, K7];
    let (chunks, rem) = obs.as_chunks::<16>();
    for c in chunks {
        let w0 = (c[0].to_bits() as u64) | ((c[1].to_bits() as u64) << 32);
        let w1 = (c[2].to_bits() as u64) | ((c[3].to_bits() as u64) << 32);
        let w2 = (c[4].to_bits() as u64) | ((c[5].to_bits() as u64) << 32);
        let w3 = (c[6].to_bits() as u64) | ((c[7].to_bits() as u64) << 32);
        let w4 = (c[8].to_bits() as u64) | ((c[9].to_bits() as u64) << 32);
        let w5 = (c[10].to_bits() as u64) | ((c[11].to_bits() as u64) << 32);
        let w6 = (c[12].to_bits() as u64) | ((c[13].to_bits() as u64) << 32);
        let w7 = (c[14].to_bits() as u64) | ((c[15].to_bits() as u64) << 32);
        s[0] = fold_mul(s[0] ^ w0, K1);
        s[1] = fold_mul(s[1] ^ w1, K2);
        s[2] = fold_mul(s[2] ^ w2, K3);
        s[3] = fold_mul(s[3] ^ w3, K4);
        s[4] = fold_mul(s[4] ^ w4, K5);
        s[5] = fold_mul(s[5] ^ w5, K6);
        s[6] = fold_mul(s[6] ^ w6, K7);
        s[7] = fold_mul(s[7] ^ w7, K0);
    }
    let (pairs, last) = rem.as_chunks::<2>();
    for (idx, p) in pairs.iter().enumerate() {
        let w = (p[0].to_bits() as u64) | ((p[1].to_bits() as u64) << 32);
        s[idx & 7] = fold_mul(s[idx & 7] ^ w, K1);
    }
    if let Some(&x) = last.first() {
        s[7] = fold_mul(s[7] ^ (x.to_bits() as u64), K2);
    }

    let lo = fold_mul(s[0] ^ s[2].rotate_left(17), K3)
        ^ fold_mul(s[4] ^ s[6].rotate_left(29), K5)
        ^ (obs.len() as u64).wrapping_mul(K0);
    let hi = fold_mul(s[1] ^ s[3].rotate_left(23), K4)
        ^ fold_mul(s[5] ^ s[7].rotate_left(37), K6)
        ^ lo.rotate_left(31);
    ((hi as u128) << 64) | (lo as u128)
}

fn slot_equiv_mask(equiv: &[usize]) -> u8 {
    let mut m = 0u8;
    for &a in equiv {
        if (9..=23).contains(&a) {
            m |= 1u8 << ((a - 9) % 3);
        } else if (24..=26).contains(&a) {
            m |= 1u8 << (a - 24);
        }
    }
    m
}

/// Symmetry-class total probability of `action` under policy log-probs `lp`.
pub fn symmetric_class_prob(
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    action: usize,
) -> f32 {
    let equiv = symmetric_equiv_actions(state, mask, action);
    let class_lps: Vec<f32> = equiv.iter().map(|&a| lp[a]).collect();
    logsumexp_slice(&class_lps).exp()
}

/// Selects the search-optimal legal action using Expectimax with fast early-exit shortcuts enabled.
pub fn select_best_action<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
) -> usize {
    let mut cache = LeafCache::new();
    select_action_internal(data, backend, state, true, None, &mut cache, None).action
}

/// Same as `select_best_action`, reusing a caller-owned `LeafCache` across an episode.
pub fn select_best_action_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> usize {
    select_action_internal(data, backend, state, true, None, cache, None).action
}

/// Computes exact unshort-circuited search targets and KL policy `pi` for distillation & diagnostics.
pub fn select_action_for_distill<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
) -> SearchDecision {
    let mut cache = LeafCache::new();
    select_action_internal(data, backend, state, false, None, &mut cache, None)
}

/// Same as `select_action_for_distill`, reusing a caller-owned `LeafCache` across an episode.
pub fn select_action_for_distill_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> SearchDecision {
    select_action_internal(data, backend, state, false, None, cache, None)
}

/// Same as `select_action_for_distill_cached`, reusing precomputed root `(obs, mask, lp)` from
/// the anchor confidence gate or DAgger batch to avoid duplicate `write_obs` + actor work.
pub fn select_action_for_distill_precomputed<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    obs: &[f32; OBS_DIM],
    mask: &[bool; NUM_ACTIONS],
    lp: &[f32; NUM_ACTIONS],
    cache: &mut LeafCache,
) -> SearchDecision {
    select_action_internal(
        data,
        backend,
        state,
        false,
        Some((obs, mask, lp)),
        cache,
        None,
    )
}

/// Runs full Expectimax search plus root Critic evaluation, returning top-ranked candidate
/// utilities, KL posterior weights, and (when in `Phase::SoulShop`) subset evaluations for live UI.
pub fn advise_cached<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    cache: &mut LeafCache,
) -> SearchAdvice {
    let mut obs = [0.0f32; OBS_DIM];
    state.write_obs(data, &mut obs);
    let mut r_vr = [0.0f32; 1];
    let mut r_vrd = [0.0f32; 1];
    let mut r_pc = [0.0f32; 1];
    let mut r_pnd = [0.0f32; 1];
    backend.infer_batch_critic_seq(&obs, 1, &mut r_vr, &mut r_vrd, &mut r_pc, &mut r_pnd);

    let mut mask = [false; NUM_ACTIONS];
    state.legal_action_mask(data, &mut mask);
    let legal_count = mask.iter().filter(|&&b| b).count();
    let mut lp = [0.0f32; NUM_ACTIONS];
    let precomputed = if legal_count > 1 {
        let key = actor_cache_key(&obs, &mask);
        if let Some(&cached_lp) = cache.actor_map.get(&key) {
            lp = cached_lp;
        } else {
            backend.infer_actor_one_tls(&obs, &mask, &mut lp);
            if cache.actor_map.len() >= ACTOR_CACHE_CAP {
                cache.actor_map.clear();
            }
            cache.actor_map.insert(key, lp);
        }
        Some((&obs, &mask, &lp))
    } else {
        None
    };

    let mut trace = SearchTrace::default();
    let decision = select_action_internal(
        data,
        backend,
        state,
        false,
        precomputed,
        cache,
        Some(&mut trace),
    );

    if trace.candidates.is_empty() {
        let w_bust = w_bust_for_lp(state.lp);
        let fallback_ev = TreeEval {
            bust: 0.0,
            v_round: r_vrd[0],
            v_rounds: r_vr[0],
            p_clear: r_pc[0],
            p_nd: r_pnd[0],
        };
        let u = fallback_ev.utility(w_bust);
        let mut seen = [false; NUM_ACTIONS];
        for (act, &ok) in mask.iter().enumerate() {
            if !ok || seen[act] {
                continue;
            }
            let equiv = symmetric_equiv_actions(state, &mask, act);
            for &a2 in &equiv {
                seen[a2] = true;
            }
            let rep = if equiv.contains(&decision.action) {
                decision.action
            } else {
                act
            };
            let prob: f32 = equiv.iter().map(|&a2| decision.pi[a2]).sum();
            trace.candidates.push(ActionScore {
                action: rep,
                utility: u,
                prob,
                bust: fallback_ev.bust,
                v_round: fallback_ev.v_round,
                v_rounds: fallback_ev.v_rounds,
                p_clear: fallback_ev.p_clear,
                p_nd: fallback_ev.p_nd,
                equiv_mask: slot_equiv_mask(&equiv),
            });
        }
    }

    trace.candidates.sort_by(|a, b| {
        let a_best = a.action == decision.action;
        let b_best = b.action == decision.action;
        b_best
            .cmp(&a_best)
            .then_with(|| b.prob.total_cmp(&a.prob))
            .then_with(|| b.utility.total_cmp(&a.utility))
    });

    let w_bust = w_bust_for_lp(state.lp);
    let shop_best_subset = if !trace.shop_subsets.is_empty() {
        match Action::from_index(decision.action) {
            Some(Action::LeaveSoulShop) => Some(Vec::new()),
            Some(Action::BuySoulOffer(k)) => trace
                .shop_subsets
                .iter()
                .filter(|&&(sub_mask, _)| (sub_mask & (1u8 << k)) != 0)
                .max_by(|a, b| a.1.utility(w_bust).total_cmp(&b.1.utility(w_bust)))
                .map(|(sub_mask, _)| (0..3).filter(|&s| (*sub_mask & (1 << s)) != 0).collect())
                .or_else(|| Some(vec![k])),
            _ => trace
                .shop_subsets
                .iter()
                .max_by(|a, b| a.1.utility(w_bust).total_cmp(&b.1.utility(w_bust)))
                .map(|(sub_mask, _)| (0..3).filter(|&s| (*sub_mask & (1 << s)) != 0).collect()),
        }
    } else {
        None
    };

    SearchAdvice {
        decision,
        root_v_rounds: r_vr[0],
        root_v_round: r_vrd[0],
        root_p_clear: r_pc[0],
        root_p_nd: r_pnd[0],
        candidates: trace.candidates,
        shop_subsets: trace.shop_subsets,
        shop_best_subset,
    }
}

fn select_action_internal<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    allow_fast_exit: bool,
    precomputed: Option<(&[f32; OBS_DIM], &[bool; NUM_ACTIONS], &[f32; NUM_ACTIONS])>,
    cache: &mut LeafCache,
    mut trace: Option<&mut SearchTrace>,
) -> SearchDecision {
    let mut mask_buf = [false; NUM_ACTIONS];
    let mask: &[bool; NUM_ACTIONS] = if let Some((_, m, _)) = precomputed {
        m
    } else {
        state.legal_action_mask(data, &mut mask_buf);
        &mask_buf
    };
    let legal: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if legal.len() <= 1 {
        let action = legal.first().copied().unwrap_or(0);
        let pi = if legal.is_empty() {
            [0.0f32; NUM_ACTIONS]
        } else {
            one_hot_action(action)
        };
        let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
        if !legal.is_empty() {
            root_lp[action] = 0.0;
        }
        return SearchDecision {
            action,
            pi,
            root_lp,
            disagreed: false,
            low_conf: false,
            has_bust_risk: false,
        };
    }

    let mut obs_buf = [0.0f32; OBS_DIM];
    let mut lp_buf = [0.0f32; NUM_ACTIONS];
    let (obs, lp): (&[f32; OBS_DIM], &[f32; NUM_ACTIONS]) = if let Some((o, _, l)) = precomputed {
        (o, l)
    } else {
        state.write_obs(data, &mut obs_buf);
        let key = actor_cache_key(&obs_buf, mask);
        if let Some(&cached_lp) = cache.actor_map.get(&key) {
            lp_buf = cached_lp;
        } else {
            backend.infer_actor_one_tls(&obs_buf, mask, &mut lp_buf);
            if cache.actor_map.len() >= ACTOR_CACHE_CAP {
                cache.actor_map.clear();
            }
            cache.actor_map.insert(key, lp_buf);
        }
        (&obs_buf, &lp_buf)
    };

    let (action, pi) = match state.phase {
        Phase::SelectGlass => search_select_glass(
            data,
            backend,
            state,
            &legal,
            mask,
            lp,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::TrickPhase => search_trick_phase(
            data,
            backend,
            state,
            obs,
            mask,
            lp,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::BoardReroll => search_board_reroll(
            data,
            backend,
            state,
            mask,
            lp,
            allow_fast_exit,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::FamRuleSuggest => {
            search_fam_rule_suggest(data, backend, state, mask, lp, cache, trace.as_deref_mut())
        }
        Phase::DiscardExcess => search_discard_excess(
            data,
            backend,
            state,
            &legal,
            mask,
            lp,
            cache,
            trace.as_deref_mut(),
        ),
        Phase::SoulShop => search_soul_shop(data, backend, state, mask, lp, cache, trace),
        Phase::Terminal { .. } => (legal[0], one_hot_action(legal[0])),
    };

    let pol_act = select_greedy_action(state, lp, mask);
    let equiv_chosen = symmetric_equiv_actions(state, mask, action);
    let disagreed = !equiv_chosen.contains(&pol_act);
    // Heuristic DAgger criticality gate: mark states whose symmetry-class policy mass < 0.85
    // as low-confidence for search distillation up-weighting.
    let class_lps: Vec<f32> = equiv_chosen.iter().map(|&a| lp[a]).collect();
    let low_conf = logsumexp_slice(&class_lps).exp() < 0.85;
    let has_bust_risk = state.is_board_phase() && board_bust_risk(obs).1 > 0.0;
    SearchDecision {
        action,
        pi,
        root_lp: *lp,
        disagreed,
        low_conf,
        has_bust_risk,
    }
}

#[inline]
fn terminal_or_outcome_node(
    ctx: RootCtx,
    st: &ChallengeState,
    leaf_states: &mut Vec<ChallengeState>,
) -> Option<SearchNode> {
    let bust_flag = if ctx.charge_bust { 1.0 } else { 0.0 };
    if matches!(st.phase, Phase::Terminal { cleared: false }) {
        Some(SearchNode::Terminal(TreeEval {
            bust: bust_flag,
            v_round: 0.0,
            v_rounds: 0.0,
            p_clear: 0.0,
            p_nd: 0.0,
        }))
    } else if matches!(st.phase, Phase::Terminal { cleared: true }) {
        let p_nd = if st.total_busts == ctx.busts {
            1.0
        } else {
            0.0
        };
        Some(SearchNode::Terminal(TreeEval {
            bust: 0.0,
            v_round: ctx.win_turn_disc(st),
            v_rounds: 0.0,
            p_clear: 1.0,
            p_nd,
        }))
    } else if st.total_busts > ctx.busts {
        if st.trip_death_pending && ctx.trip_death_chance > 0.0 {
            let death_eval = TreeEval {
                bust: bust_flag,
                v_round: 0.0,
                v_rounds: 0.0,
                p_clear: 0.0,
                p_nd: 0.0,
            };
            if ctx.trip_death_chance >= 1.0 {
                return Some(SearchNode::Terminal(death_eval));
            }
            let mut survive_st = st.clone();
            survive_st.trip_death_pending = false;
            let idx = leaf_states.len();
            leaf_states.push(survive_st);
            return Some(SearchNode::Chance(vec![
                (ctx.trip_death_chance, 0.0, SearchNode::Terminal(death_eval)),
                (
                    1.0 - ctx.trip_death_chance,
                    0.0,
                    SearchNode::BustLeaf(idx, bust_flag),
                ),
            ]));
        }
        let idx = leaf_states.len();
        leaf_states.push(st.clone());
        Some(SearchNode::BustLeaf(idx, bust_flag))
    } else if is_round_won(ctx.round, ctx.is_win_shop, st) {
        let idx = leaf_states.len();
        leaf_states.push(st.clone());
        Some(SearchNode::RoundWinLeaf(idx, ctx.win_turn_disc(st)))
    } else {
        None
    }
}

/// Gate for adaptive Turn `t+1` lookahead on last-life, immediate-danger, lethal-range, or Doping states.
#[inline]
fn should_expand_second_turn(state: &ChallengeState) -> bool {
    state.lp == 0
        || state.pending_doping_casts != [0; 4]
        || state.player_alcohol + 6 >= state.player_alcohol_max
        || state.fam_alcohol + 15 >= state.fam_alcohol_max
        || (state.player_alcohol * 2 >= state.player_alcohol_max
            && state
                .hand
                .iter()
                .any(|c| matches!(c.kind, CardKind::Active(k) if k as usize == TRICK_DOPING)))
}

#[inline]
fn push_leaf(
    ctx: RootCtx,
    leaf_states: &mut Vec<ChallengeState>,
    st: ChallengeState,
) -> SearchNode {
    let disc = ctx.leaf_turn_disc(&st);
    let idx = leaf_states.len();
    leaf_states.push(st);
    SearchNode::Leaf(idx, disc)
}

struct FrontierItem {
    root_idx: usize,
    slot_id: usize,
    state: ChallengeState,
}

#[inline]
fn reserve_frontier(
    queue: &mut Vec<FrontierItem>,
    frontier_nodes: &mut Vec<SearchNode>,
    root_idx: usize,
    state: ChallengeState,
) -> SearchNode {
    let slot_id = frontier_nodes.len();
    frontier_nodes.push(SearchNode::Placeholder);
    queue.push(FrontierItem {
        root_idx,
        slot_id,
        state,
    });
    SearchNode::Frontier(slot_id)
}

pub fn slot_signature(st: &ChallengeState, slot: usize) -> SlotSig {
    let dist = st.belief.slot_drink_distribution(slot);
    let mut q = [0i64; NUM_DRINKS];
    for (i, &p) in dist.iter().enumerate() {
        q[i] = (p * 1_000_000.0).round() as i64;
    }
    (
        st.glass_intact[slot],
        st.glass_opened[slot],
        st.glass_mult[slot],
        st.slot_rule_mult(slot),
        st.first_player_pick == Some(slot),
        q,
    )
}

/// Returns all legal actions sharing the exact symmetry equivalence class with `act`.
pub fn symmetric_equiv_actions(state: &ChallengeState, mask: &[bool], act: usize) -> Vec<usize> {
    if act >= NUM_ACTIONS || !mask.get(act).copied().unwrap_or(false) {
        return Vec::new();
    }
    if (9..=23).contains(&act) {
        let family = (act - 9) / 3;
        let base = 9 + family * 3;
        let sig = slot_signature(state, (act - 9) % 3);
        (base..base + 3)
            .filter(|&a2| {
                mask.get(a2).copied().unwrap_or(false) && slot_signature(state, (a2 - 9) % 3) == sig
            })
            .collect()
    } else if (24..=26).contains(&act) {
        let sig = slot_signature(state, act - 24);
        (24..=26)
            .filter(|&a2| {
                mask.get(a2).copied().unwrap_or(false) && slot_signature(state, a2 - 24) == sig
            })
            .collect()
    } else {
        vec![act]
    }
}

fn filter_symmetric_trick_actions(st: &ChallengeState, actions: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(actions.len());
    let mut seen: Vec<(usize, SlotSig)> = Vec::new();
    for &act in actions {
        if (9..=23).contains(&act) {
            let family = (act - 9) / 3;
            let slot = (act - 9) % 3;
            let key = (family, slot_signature(st, slot));
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
        }
        out.push(act);
    }
    out
}

fn best_slot_in_range(mask: &[bool], lp: &[f32], range: std::ops::Range<usize>) -> Option<usize> {
    range
        .filter(|&a| mask[a])
        .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
}

fn fam_limit_in_round_table(data: &GameData, state: &ChallengeState) -> bool {
    if !data.fam_skills[FAM_LIMIT].is_enabled {
        return false;
    }
    let table = &data.fam_tables[state.effective_fam_table_level(data) - 1];
    table
        .skills
        .iter()
        .any(|s| s.skill_idx == FAM_LIMIT && s.weight > 0.0)
        || table.combos.iter().any(|c| {
            c.weight > 0.0 && (c.skill_a == Some(FAM_LIMIT) || c.skill_b == Some(FAM_LIMIT))
        })
}

/// Exact deterministic dominance: `UseCheck` only opens the targeted glass (and at Lv.2-4
/// optionally one other intact unopened glass). When every intact unopened glass is already
/// certain and `FAM_LIMIT` cannot appear in this round's Fam rule table (so hand-thinning
/// `Check` cannot improve a `FAM_LIMIT` lock roll on this or a subsequent turn), `UseCheck`
/// reveals zero hidden information and strictly wastes a card.
#[inline]
fn is_zero_info_check(data: &GameData, state: &ChallengeState, action: usize) -> bool {
    matches!(Action::from_index(action), Some(Action::UseCheck(_)))
        && (0..3).all(|s| {
            !state.glass_intact[s] || state.glass_opened[s] || state.belief.is_slot_certain(s)
        })
        && !fam_limit_in_round_table(data, state)
}

fn trick_root_candidates(
    data: &GameData,
    state: &ChallengeState,
    obs: &[f32],
    lp: &[f32],
    mask: &[bool],
) -> Vec<usize> {
    let all_legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&i| mask[i]).collect();
    let non_zero_info: Vec<usize> = all_legal
        .iter()
        .copied()
        .filter(|&i| !is_zero_info_check(data, state, i))
        .collect();
    let filter_zero_info = !non_zero_info.is_empty();
    let mut legal = if filter_zero_info {
        non_zero_info
    } else {
        all_legal
    };
    legal.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    let dedup = filter_symmetric_trick_actions(state, &legal);

    let mut out: Vec<usize> = dedup.iter().copied().take(4).collect();
    let mut maybe_push = |a: usize| {
        if mask[a]
            && (!filter_zero_info || !is_zero_info_check(data, state, a))
            && !out.contains(&a)
        {
            out.push(a);
        }
    };

    maybe_push(Action::EndTrickPhase.to_index());
    maybe_push(Action::UseDoubleFist.to_index());
    maybe_push(Action::UseBellOfConfusion.to_index());
    maybe_push(Action::UseDoping.to_index());
    maybe_push(Action::UsePukeyKiss.to_index());
    // Ensure every offensive/info trick family in hand is explored via its top-prior slot.
    for r in [9..12, 12..15, 15..18, 21..24] {
        if let Some(a) = best_slot_in_range(mask, lp, r) {
            maybe_push(a);
        }
    }

    let (_, max_bust) = board_bust_risk(obs);
    if max_bust > 0.0 {
        maybe_push(Action::UseResettingShot.to_index());
        for a in 18..21 {
            maybe_push(a);
        }
        if !state.cool_off_would_self_destruct(data) {
            maybe_push(Action::UseCoolOff.to_index());
        }
    }

    filter_symmetric_trick_actions(state, &out)
}

fn trick_inner_candidates(
    data: &GameData,
    state: &ChallengeState,
    obs: &[f32],
    lp: &[f32],
    mask: &[bool],
    is_last_ply: bool,
) -> Vec<usize> {
    let reset_act = Action::UseResettingShot.to_index();
    let all_legal: Vec<usize> = (0..NUM_ACTIONS)
        .filter(|&i| mask[i] && (!is_last_ply || i != reset_act))
        .collect();
    let non_zero_info: Vec<usize> = all_legal
        .iter()
        .copied()
        .filter(|&i| !is_zero_info_check(data, state, i))
        .collect();
    let filter_zero_info = !non_zero_info.is_empty();
    let mut legal = if filter_zero_info {
        non_zero_info
    } else {
        all_legal
    };
    legal.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    let dedup = filter_symmetric_trick_actions(state, &legal);

    let mut out: Vec<usize> = dedup.into_iter().take(2).collect();
    let mut maybe_push = |a: usize| {
        if mask[a]
            && (!is_last_ply || a != reset_act)
            && (!filter_zero_info || !is_zero_info_check(data, state, a))
            && !out.contains(&a)
        {
            out.push(a);
        }
    };

    maybe_push(Action::EndTrickPhase.to_index());
    // Keep core offensive combo finishers (Blessing -> Bell) while avoiding combinatorial blowup.
    maybe_push(Action::UseBellOfConfusion.to_index());
    if let Some(a) = best_slot_in_range(mask, lp, 12..15) {
        maybe_push(a);
    }

    let (min_bust, max_bust) = board_bust_risk(obs);
    if max_bust > 0.0 {
        if let Some(a) = best_slot_in_range(mask, lp, 9..12) {
            maybe_push(a);
        }
        for a in 18..21 {
            maybe_push(a);
        }
    }
    if min_bust > 0.0 {
        if !is_last_ply {
            maybe_push(reset_act);
        }
        maybe_push(Action::UsePukeyKiss.to_index());
        if !state.cool_off_would_self_destruct(data) {
            maybe_push(Action::UseCoolOff.to_index());
        }
        if let Some(a) = best_slot_in_range(mask, lp, 15..18) {
            maybe_push(a);
        }
    }
    filter_symmetric_trick_actions(state, &out)
}

/// Exact mandatory-discard dominance: returns all legal actions for card types with
/// `cnt > hand_limit`, which MUST be discarded at least once on every optimal path.
pub fn mandatory_discard_actions(state: &ChallengeState, mask: &[bool]) -> Vec<usize> {
    let keep_target = state.hand_limit as usize;
    if state.phase != Phase::DiscardExcess || state.hand.len() <= keep_target {
        return Vec::new();
    }
    let mut groups: Vec<(CardKind, usize)> = Vec::new();
    for card in &state.hand {
        if let Some(entry) = groups.iter_mut().find(|(k, _)| *k == card.kind) {
            entry.1 += 1;
        } else {
            groups.push((card.kind, 1));
        }
    }
    groups.sort_by_key(|(k, _)| k.type_index());
    groups
        .into_iter()
        .filter_map(|(kind, cnt)| {
            if cnt > keep_target {
                let act = Action::DiscardCardType(kind).to_index();
                mask[act].then_some(act)
            } else {
                None
            }
        })
        .collect()
}

fn expand_glass_decision(
    data: &GameData,
    st: &ChallengeState,
    steps_taken: u8,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    let mut mask = [false; NUM_ACTIONS];
    st.legal_action_mask(data, &mut mask);
    let legal: Vec<usize> = (24..=26).filter(|&a| mask[a]).collect();
    let mut seen = Vec::with_capacity(3);
    let mut children = Vec::with_capacity(3);
    for act in legal {
        let sig = slot_signature(st, act - 24);
        if seen.contains(&sig) {
            continue;
        }
        seen.push(sig);
        children.push(expand_glass_action(
            data,
            st,
            act,
            steps_taken,
            ctx,
            root_idx,
            enable_turn2,
            bufs,
        ));
    }
    if children.is_empty() {
        push_leaf(ctx, &mut bufs.leaf_states, st.clone())
    } else {
        SearchNode::Max(children)
    }
}

/// Routes a surviving same-round post-Cheer state (`SelectGlass` or `UseBreakthrough`)
/// into Turn `t+1`'s stratified frontier queue when `enable_turn2` is active, or evaluates
/// it directly as a Critic leaf otherwise.
fn post_cheer_node(
    data: &GameData,
    next_st: ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    if enable_turn2 && next_st.phase == Phase::BoardReroll {
        let boards = next_st.deal_stratified_next_boards(data, ctx.crn ^ 0x7777, 0x7777);
        let turn2_ctx = RootCtx {
            turns_elapsed: ctx.turns_elapsed + 1,
            charge_bust: false,
            ..ctx
        };
        let mut ch = Vec::with_capacity(boards.len());
        for (p2, mut b_st) in boards {
            b_st.step(data, Action::AcceptBoard.to_index());
            let r2 = next_st.transition_round_reward(&b_st);
            let n2 = if let Some(term) =
                terminal_or_outcome_node(turn2_ctx, &b_st, &mut bufs.leaf_states)
            {
                term
            } else if b_st.phase == Phase::TrickPhase {
                reserve_frontier(
                    &mut bufs.turn2_queue,
                    &mut bufs.frontier_nodes,
                    root_idx,
                    b_st,
                )
            } else {
                push_leaf(turn2_ctx, &mut bufs.leaf_states, b_st)
            };
            ch.push((p2, r2, n2));
        }
        SearchNode::Chance(ch)
    } else if enable_turn2 && next_st.phase == Phase::FamRuleSuggest {
        let fa_br = next_st.belief_fam_accept_branches(data, ctx.crn ^ 0x7777, 0x7777);
        let turn2_ctx = RootCtx {
            turns_elapsed: ctx.turns_elapsed + 1,
            charge_bust: false,
            ..ctx
        };
        let mut ch = Vec::with_capacity(fa_br.len());
        for (p2, b_st) in fa_br {
            let (r2, n2) = advance_to_trick_frontier_into(
                data, &next_st, b_st, turn2_ctx, root_idx, true, bufs,
            );
            ch.push((p2, r2, n2));
        }
        SearchNode::Chance(ch)
    } else {
        push_leaf(ctx, &mut bufs.leaf_states, next_st)
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_glass_action(
    data: &GameData,
    st: &ChallengeState,
    action: usize,
    steps_taken: u8,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    let branches = st.belief_select_glass_branches(data, action, ctx.crn);
    let mut children = Vec::with_capacity(branches.len());
    for (prob, next_st) in branches {
        let r = st.transition_round_reward(&next_st);
        let node =
            if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states) {
                term
            } else if next_st.phase == Phase::SelectGlass && steps_taken < 2 {
                expand_glass_decision(
                    data,
                    &next_st,
                    steps_taken + 1,
                    ctx,
                    root_idx,
                    enable_turn2,
                    bufs,
                )
            } else {
                post_cheer_node(data, next_st, ctx, root_idx, enable_turn2, bufs)
            };
        children.push((prob, r, node));
    }
    SearchNode::Chance(children)
}

fn close_trick_by_end(
    data: &GameData,
    st: &ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> SearchNode {
    let end_br = st.belief_trick_branches(data, Action::EndTrickPhase.to_index(), ctx.crn, 1);
    let (_, st_glass) = end_br.into_iter().next().expect("EndTrickPhase branch");
    let r = st.transition_round_reward(&st_glass);
    let inner = if let Some(term) = terminal_or_outcome_node(ctx, &st_glass, &mut bufs.leaf_states)
    {
        term
    } else if st_glass.phase == Phase::SelectGlass {
        expand_glass_decision(data, &st_glass, 1, ctx, root_idx, enable_turn2, bufs)
    } else {
        push_leaf(ctx, &mut bufs.leaf_states, st_glass)
    };
    SearchNode::Chance(vec![(1.0, r, inner)])
}

#[derive(Default)]
struct SearchTreeBufs {
    frontier_queue: Vec<FrontierItem>,
    turn2_queue: Vec<FrontierItem>,
    frontier_nodes: Vec<SearchNode>,
    leaf_states: Vec<ChallengeState>,
}

/// Steps `next_st` past `Phase::BoardReroll` (AcceptBoard) and queues it into either
/// `bufs.frontier_queue` or `bufs.turn2_queue` under `root_idx` if it enters `Phase::TrickPhase`.
fn advance_to_trick_frontier_into(
    data: &GameData,
    parent: &ChallengeState,
    mut next_st: ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    to_turn2: bool,
    bufs: &mut SearchTreeBufs,
) -> (f32, SearchNode) {
    let r1 = parent.transition_round_reward(&next_st);
    if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states) {
        return (r1, term);
    }
    if next_st.phase == Phase::BoardReroll {
        let prev = next_st.clone();
        next_st.step(data, Action::AcceptBoard.to_index());
        let r2 = prev.transition_round_reward(&next_st);
        let node =
            if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states) {
                term
            } else if next_st.phase == Phase::TrickPhase {
                let q = if to_turn2 {
                    &mut bufs.turn2_queue
                } else {
                    &mut bufs.frontier_queue
                };
                reserve_frontier(q, &mut bufs.frontier_nodes, root_idx, next_st)
            } else {
                push_leaf(ctx, &mut bufs.leaf_states, next_st)
            };
        (r1 + r2, node)
    } else if next_st.phase == Phase::TrickPhase {
        let q = if to_turn2 {
            &mut bufs.turn2_queue
        } else {
            &mut bufs.frontier_queue
        };
        (
            r1,
            reserve_frontier(q, &mut bufs.frontier_nodes, root_idx, next_st),
        )
    } else {
        (r1, push_leaf(ctx, &mut bufs.leaf_states, next_st))
    }
}

fn advance_to_trick_frontier(
    data: &GameData,
    parent: &ChallengeState,
    next_st: ChallengeState,
    ctx: RootCtx,
    root_idx: usize,
    bufs: &mut SearchTreeBufs,
) -> (f32, SearchNode) {
    advance_to_trick_frontier_into(data, parent, next_st, ctx, root_idx, false, bufs)
}

/// Multi-ply iterative batched `TrickPhase` frontier expander using actor-only `SearchBackend`
/// backed by the exact `LeafCache` actor-output cache.
#[allow(clippy::too_many_arguments)]
fn resolve_trick_frontiers<B: SearchBackend>(
    data: &GameData,
    backend: B,
    ctx: RootCtx,
    max_extra_plies: usize,
    frontier_cap: usize,
    enable_turn2: bool,
    bufs: &mut SearchTreeBufs,
    cache: &mut LeafCache,
) {
    let mut current_queue = std::mem::take(&mut bufs.frontier_queue);
    for ply in 0..max_extra_plies {
        if current_queue.is_empty() {
            break;
        }
        let is_last_ply = ply + 1 == max_extra_plies;
        let ply_turn2 = enable_turn2;
        if current_queue.len() > frontier_cap {
            let max_root = current_queue
                .iter()
                .map(|it| it.root_idx)
                .max()
                .unwrap_or(0);
            let mut seen_per_root = vec![0usize; max_root + 1];
            let mut ranked: Vec<(usize, usize, FrontierItem)> = current_queue
                .into_iter()
                .map(|it| {
                    let seq = seen_per_root[it.root_idx];
                    seen_per_root[it.root_idx] += 1;
                    (seq, it.root_idx, it)
                })
                .collect();
            ranked.sort_by_key(|&(seq, r, _)| (seq, r));
            current_queue = ranked.into_iter().map(|(_, _, it)| it).collect();
            for item in current_queue.drain(frontier_cap..) {
                bufs.frontier_nodes[item.slot_id] = if ctx.charge_bust {
                    close_trick_by_end(data, &item.state, ctx, item.root_idx, false, bufs)
                } else {
                    push_leaf(ctx, &mut bufs.leaf_states, item.state)
                };
            }
        }

        let nf = current_queue.len();
        let mut f_obs = vec![0.0f32; nf * OBS_DIM];
        let mut f_mask = vec![false; nf * NUM_ACTIONS];
        let mut f_lp = vec![0.0f32; nf * NUM_ACTIONS];

        cache.a_miss_obs.clear();
        cache.a_miss_mask.clear();
        cache.a_miss_keys.clear();
        cache.a_miss_map.clear();
        cache.a_miss_slot.clear();
        cache.a_miss_slot.resize(nf, usize::MAX);

        for (i, item) in current_queue.iter().enumerate() {
            debug_assert_eq!(item.state.phase, Phase::TrickPhase);
            let obs_dst = &mut f_obs[i * OBS_DIM..(i + 1) * OBS_DIM];
            let mask_dst = &mut f_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            item.state.write_obs(data, obs_dst);
            item.state.legal_action_mask(data, mask_dst);
            let key = actor_cache_key(obs_dst, mask_dst);
            if let Some(&cached_lp) = cache.actor_map.get(&key) {
                f_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS].copy_from_slice(&cached_lp);
            } else if let Some(&slot) = cache.a_miss_map.get(&key) {
                cache.a_miss_slot[i] = slot;
            } else {
                let slot = cache.a_miss_keys.len();
                cache.a_miss_map.insert(key, slot);
                cache.a_miss_keys.push(key);
                cache.a_miss_obs.extend_from_slice(obs_dst);
                cache.a_miss_mask.extend_from_slice(mask_dst);
                cache.a_miss_slot[i] = slot;
            }
        }
        let n_miss = cache.a_miss_keys.len();
        if n_miss > 0 {
            cache.a_miss_lp.resize(n_miss * NUM_ACTIONS, 0.0);
            backend.infer_batch_actor_seq(
                &cache.a_miss_obs,
                &cache.a_miss_mask,
                n_miss,
                &mut cache.a_miss_lp,
            );
            for (i, &slot) in cache.a_miss_slot.iter().enumerate() {
                if slot != usize::MAX {
                    f_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS].copy_from_slice(
                        &cache.a_miss_lp[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS],
                    );
                }
            }
            if cache.actor_map.len() + n_miss > ACTOR_CACHE_CAP {
                cache.actor_map.clear();
            }
            for (slot, &key) in cache.a_miss_keys.iter().enumerate() {
                let mut arr = [0.0f32; NUM_ACTIONS];
                arr.copy_from_slice(&cache.a_miss_lp[slot * NUM_ACTIONS..(slot + 1) * NUM_ACTIONS]);
                cache.actor_map.insert(key, arr);
            }
        }

        let ply_crn = ctx.crn ^ ((ply as u64 + 1).wrapping_mul(0x1000_0000_01b3));
        let mut next_queue: Vec<FrontierItem> = Vec::new();

        for (i, item) in current_queue.into_iter().enumerate() {
            let obs_slice = &f_obs[i * OBS_DIM..(i + 1) * OBS_DIM];
            let lp_slice = &f_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let mask_slice = &f_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let cands = trick_inner_candidates(
                data,
                &item.state,
                obs_slice,
                lp_slice,
                mask_slice,
                is_last_ply,
            );

            let mut max_children = Vec::with_capacity(cands.len());
            for act in cands {
                let branches =
                    item.state
                        .belief_trick_branches(data, act, ply_crn, RESETTING_SHOT_INNER_K);
                let mut chance_children = Vec::with_capacity(branches.len());
                for (prob, next_st) in branches {
                    let r = item.state.transition_round_reward(&next_st);
                    let node = if let Some(term) =
                        terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states)
                    {
                        term
                    } else if next_st.phase == Phase::SelectGlass {
                        expand_glass_decision(
                            data,
                            &next_st,
                            1,
                            ctx,
                            item.root_idx,
                            ply_turn2,
                            bufs,
                        )
                    } else if next_st.phase == Phase::TrickPhase {
                        if is_last_ply {
                            close_trick_by_end(data, &next_st, ctx, item.root_idx, ply_turn2, bufs)
                        } else {
                            reserve_frontier(
                                &mut next_queue,
                                &mut bufs.frontier_nodes,
                                item.root_idx,
                                next_st,
                            )
                        }
                    } else {
                        post_cheer_node(data, next_st, ctx, item.root_idx, ply_turn2, bufs)
                    };
                    chance_children.push((prob, r, node));
                }
                max_children.push(SearchNode::Chance(chance_children));
            }
            bufs.frontier_nodes[item.slot_id] = SearchNode::Max(max_children);
        }

        current_queue = next_queue;
    }

    for item in current_queue {
        bufs.frontier_nodes[item.slot_id] = if ctx.charge_bust {
            close_trick_by_end(data, &item.state, ctx, item.root_idx, false, bufs)
        } else {
            push_leaf(ctx, &mut bufs.leaf_states, item.state)
        };
    }
}

/// Resolves queued Turn `t+1` frontiers with 1 fast trick ply terminating cleanly at leaves.
/// Sets `charge_bust = false` and `turns_elapsed = ctx.turns_elapsed + 1` so Turn `t+1` remains
/// strictly martingale-consistent with `Leaf` nodes.
fn resolve_turn2_frontiers<B: SearchBackend>(
    data: &GameData,
    backend: B,
    ctx: RootCtx,
    bufs: &mut SearchTreeBufs,
    cache: &mut LeafCache,
) {
    if bufs.turn2_queue.is_empty() {
        return;
    }
    let turn2_ctx = RootCtx {
        turns_elapsed: ctx.turns_elapsed + 1,
        charge_bust: false,
        crn: ctx.crn ^ 0x9e37_79b9_0000_0002,
        ..ctx
    };
    bufs.frontier_queue = std::mem::take(&mut bufs.turn2_queue);
    resolve_trick_frontiers(
        data,
        backend,
        turn2_ctx,
        MAX_TURN2_TRICK_PLIES,
        MAX_TURN2_FRONTIER,
        false,
        bufs,
        cache,
    );
}

#[allow(clippy::too_many_arguments)]
fn search_select_glass<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    legal: &[usize],
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let enable_turn2 = should_expand_second_turn(state);
    let mut seen: Vec<SlotSig> = Vec::with_capacity(3);
    let mut root_branches = Vec::with_capacity(3);
    let mut bufs = SearchTreeBufs::default();
    for (root_idx, &act) in legal.iter().enumerate() {
        let sig = slot_signature(state, act - 24);
        if seen.contains(&sig) {
            continue;
        }
        seen.push(sig);
        let node = expand_glass_action(data, state, act, 1, ctx, root_idx, enable_turn2, &mut bufs);
        root_branches.push((act, node));
    }
    resolve_turn2_frontiers(data, backend, ctx, &mut bufs, cache);
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        root_branches,
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_trick_phase<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    obs: &[f32],
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let enable_turn2 = should_expand_second_turn(state);
    let candidates = trick_root_candidates(data, state, obs, lp, mask);
    let mut bufs = SearchTreeBufs::default();
    let mut root_branches = Vec::with_capacity(candidates.len());

    for (root_idx, act) in candidates.into_iter().enumerate() {
        let branches = state.belief_trick_branches(data, act, ctx.crn, RESETTING_SHOT_ROOT_K);
        let mut children = Vec::with_capacity(branches.len());
        for (prob, next_st) in branches {
            let r = state.transition_round_reward(&next_st);
            let node = if let Some(term) =
                terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states)
            {
                term
            } else if next_st.phase == Phase::TrickPhase {
                reserve_frontier(
                    &mut bufs.frontier_queue,
                    &mut bufs.frontier_nodes,
                    root_idx,
                    next_st,
                )
            } else if next_st.phase == Phase::SelectGlass {
                expand_glass_decision(data, &next_st, 1, ctx, root_idx, enable_turn2, &mut bufs)
            } else {
                post_cheer_node(data, next_st, ctx, root_idx, enable_turn2, &mut bufs)
            };
            children.push((prob, r, node));
        }
        root_branches.push((act, SearchNode::Chance(children)));
    }

    resolve_trick_frontiers(
        data,
        backend,
        ctx,
        MAX_TRICK_ROOT_EXTRA_PLIES,
        MAX_TRICK_FRONTIER_PER_PLY,
        enable_turn2,
        &mut bufs,
        cache,
    );
    resolve_turn2_frontiers(data, backend, ctx, &mut bufs, cache);
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        root_branches,
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_board_reroll<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    allow_fast_exit: bool,
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let accept_act = Action::AcceptBoard.to_index();
    let reroll_act = Action::RerollBoard.to_index();

    // Heuristic eval-only fast-exit (disabled during distillation): skip paid reroll tree
    // expansion when policy confidence on AcceptBoard exceeds ~80% (`exp(-0.22)`) and the
    // accepted board has zero bust probability across all 2-ply trick escapes.
    if allow_fast_exit && state.free_changes_left == 0 && lp[accept_act] > -0.22 {
        let mut fast_bufs = SearchTreeBufs::default();
        let acc_branches = state.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
        let (_, acc_st) = acc_branches.into_iter().next().expect("AcceptBoard branch");
        let (acc_r, acc_inner) =
            advance_to_trick_frontier(data, state, acc_st, ctx, 0, &mut fast_bufs);
        let acc_node = SearchNode::Chance(vec![(1.0, acc_r, acc_inner)]);
        resolve_trick_frontiers(
            data,
            backend,
            ctx,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut fast_bufs,
            cache,
        );
        let leaves = eval_leaves_batch(data, backend, &fast_bufs.leaf_states, cache);
        let acc_eval = eval_tree(&acc_node, &leaves, &fast_bufs.frontier_nodes, ctx.w_bust);
        if acc_eval.bust <= BUST_EPS {
            return (accept_act, one_hot_action(accept_act));
        }
    }

    let mut bufs = SearchTreeBufs::default();

    // Accept branch (`root_idx = 0`)
    let acc_branches = state.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
    let (_, acc_st) = acc_branches.into_iter().next().expect("AcceptBoard branch");
    let (acc_r, acc_inner) = advance_to_trick_frontier(data, state, acc_st, ctx, 0, &mut bufs);
    let acc_node = SearchNode::Chance(vec![(1.0, acc_r, acc_inner)]);

    // Multi-reroll DP (`reroll_depth = 2`, `root_idx = 1 + r_idx`)
    let rer_branches = state.belief_board_reroll_branches(data, reroll_act, ctx.crn, 0x1111);
    let mut rer_children = Vec::with_capacity(rer_branches.len());
    for (r_idx, (prob, next_st)) in rer_branches.into_iter().enumerate() {
        let root_idx = 1 + r_idx;
        let r1 = state.transition_round_reward(&next_st);
        let mut choices = Vec::with_capacity(2);
        let acc1_br = next_st.belief_board_reroll_branches(data, accept_act, ctx.crn, 0);
        let (_, acc1_st) = acc1_br.into_iter().next().expect("AcceptBoard branch");
        let (r_a1, node_a1) =
            advance_to_trick_frontier(data, &next_st, acc1_st, ctx, root_idx, &mut bufs);
        choices.push(SearchNode::Chance(vec![(1.0, r_a1, node_a1)]));

        if next_st.phase == Phase::BoardReroll
            && (next_st.free_changes_left > 0
                || next_st.coins >= next_st.current_board_reroll_cost(data))
        {
            let rr2_branches =
                next_st.belief_board_reroll_branches(data, reroll_act, ctx.crn, 0x2222);
            let mut rr2_children = Vec::with_capacity(rr2_branches.len());
            for (p2, rr2_st) in rr2_branches {
                let (r2, node2) =
                    advance_to_trick_frontier(data, &next_st, rr2_st, ctx, root_idx, &mut bufs);
                rr2_children.push((p2, r2, node2));
            }
            choices.push(SearchNode::Chance(rr2_children));
        }

        rer_children.push((prob, r1, SearchNode::Max(choices)));
    }
    let rer_node = SearchNode::Chance(rer_children);

    resolve_trick_frontiers(
        data,
        backend,
        ctx,
        MAX_LOOKAHEAD_TRICK_PLIES,
        MAX_TRICK_FRONTIER_PER_PLY,
        false,
        &mut bufs,
        cache,
    );
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        vec![(accept_act, acc_node), (reroll_act, rer_node)],
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

#[allow(clippy::too_many_arguments)]
fn search_fam_rule_suggest<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let accept_act = Action::AcceptFamRule.to_index();
    let change_act = Action::ChangeFamRule.to_index();

    let mut bufs = SearchTreeBufs::default();

    // AcceptFamRule -> 4-pattern stratified boards -> 2 trick plies -> SelectGlass (`root_idx = 0`)
    let acc_branches = state.belief_fam_accept_branches(data, ctx.crn, 0x3333);
    let mut acc_children = Vec::with_capacity(acc_branches.len());
    for (prob, next_st) in acc_branches {
        let (r, node) = advance_to_trick_frontier(data, state, next_st, ctx, 0, &mut bufs);
        acc_children.push((prob, r, node));
    }
    let acc_node = SearchNode::Chance(acc_children);

    // ChangeFamRule -> analytical top-6 proposals (`root_idx = 1 + p_idx`) -> SAME AcceptFamRule + 4-pattern + 2 trick plies!
    let proposals = state.belief_fam_change_branches(data, ctx.crn, FAM_CHANGE_TOP_K);
    let mut chg_children = Vec::with_capacity(proposals.len());
    for (p_idx, (prob, pst)) in proposals.into_iter().enumerate() {
        let r1 = state.transition_round_reward(&pst);
        let sub_accept = pst.belief_fam_accept_branches(data, ctx.crn, 0x3333);
        let mut sub_ch = Vec::with_capacity(sub_accept.len());
        for (p2, b_st) in sub_accept {
            let (r2, node) = advance_to_trick_frontier(data, &pst, b_st, ctx, 1 + p_idx, &mut bufs);
            sub_ch.push((p2, r2, node));
        }
        chg_children.push((prob, r1, SearchNode::Chance(sub_ch)));
    }
    let chg_node = SearchNode::Chance(chg_children);

    resolve_trick_frontiers(
        data,
        backend,
        ctx,
        MAX_LOOKAHEAD_TRICK_PLIES,
        MAX_TRICK_FRONTIER_PER_PLY,
        false,
        &mut bufs,
        cache,
    );
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        vec![(accept_act, acc_node), (change_act, chg_node)],
        bufs.leaf_states,
        &bufs.frontier_nodes,
        cache,
        trace,
    )
}

fn enumerate_kept_multisets(
    counts: &[usize],
    target: usize,
    cap: usize,
) -> Option<Vec<Vec<usize>>> {
    fn dfs(
        idx: usize,
        rem: usize,
        counts: &[usize],
        suf_sum: &[usize],
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
        cap: usize,
    ) -> bool {
        if idx == counts.len() {
            if rem == 0 {
                if out.len() >= cap {
                    return false;
                }
                out.push(cur.clone());
            }
            return true;
        }
        let max_here = counts[idx].min(rem);
        let min_here = rem.saturating_sub(suf_sum[idx + 1]);
        for take in min_here..=max_here {
            cur.push(take);
            if !dfs(idx + 1, rem - take, counts, suf_sum, cur, out, cap) {
                return false;
            }
            cur.pop();
        }
        true
    }

    let n = counts.len();
    let mut suf_sum = vec![0usize; n + 1];
    for i in (0..n).rev() {
        suf_sum[i] = suf_sum[i + 1] + counts[i];
    }
    if suf_sum[0] < target {
        return None;
    }
    let mut cur = Vec::with_capacity(n);
    let mut out = Vec::new();
    if dfs(0, target, counts, &suf_sum, &mut cur, &mut out, cap) {
        Some(out)
    } else {
        None
    }
}

/// Upper bound on a single non-mirroring unlocked drink derived from `data.drinks`
/// used to gate next-turn danger lookahead during DiscardExcess.
fn max_unlocked_single_drink_alc(data: &GameData, state: &ChallengeState) -> i32 {
    let mut max_drink = 0i32;
    for d_idx in 0..NUM_DRINKS {
        let d = data.drink(d_idx);
        if state.is_drink_unlocked(d_idx) && !d.alcohol_follows_bartender {
            max_drink = max_drink.max(state.preview_fam_drink_delta(d, 1, 1));
        }
    }
    max_drink
}

#[allow(clippy::too_many_arguments)]
fn search_discard_excess<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    legal: &[usize],
    mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let keep_target = state.hand_limit as usize;
    if state.hand.len() <= keep_target {
        let act = legal[0];
        return (act, one_hot_action(act));
    }

    let mandatory = mandatory_discard_actions(state, mask);
    if !mandatory.is_empty() {
        let best_act = mandatory
            .iter()
            .copied()
            .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
            .unwrap_or(mandatory[0]);
        let mut pi = [0.0f32; NUM_ACTIONS];
        let lps: Vec<f32> = mandatory.iter().map(|&a| lp[a]).collect();
        let lse = logsumexp_slice(&lps);
        for (&a, &v) in mandatory.iter().zip(lps.iter()) {
            pi[a] = (v - lse).exp();
        }
        if let Some(t) = trace {
            let w_bust = w_bust_for_lp(state.lp);
            let mut next_states = Vec::with_capacity(mandatory.len());
            for &act in &mandatory {
                let mut ns = state.clone();
                ns.rng = Rng::new(ctx.crn ^ ((act as u64) + 1));
                ns.step(data, act);
                next_states.push(ns);
            }
            let evals = eval_leaves_batch(data, backend, &next_states, cache);
            for (idx, &act) in mandatory.iter().enumerate() {
                let ev = TreeEval {
                    bust: if next_states[idx].total_busts > ctx.busts {
                        1.0
                    } else {
                        0.0
                    },
                    v_round: evals.v_round[idx],
                    v_rounds: evals.v_rounds[idx],
                    p_clear: evals.p_clear[idx],
                    p_nd: evals.p_nd[idx],
                };
                t.candidates.push(ActionScore {
                    action: act,
                    utility: ev.utility(w_bust),
                    prob: pi[act],
                    bust: ev.bust,
                    v_round: ev.v_round,
                    v_rounds: ev.v_rounds,
                    p_clear: ev.p_clear,
                    p_nd: ev.p_nd,
                    equiv_mask: 0,
                });
            }
        }
        return (best_act, pi);
    }

    let mut groups: Vec<(CardKind, usize)> = Vec::new();
    for card in &state.hand {
        if let Some(entry) = groups.iter_mut().find(|(k, _)| *k == card.kind) {
            entry.1 += 1;
        } else {
            groups.push((card.kind, 1));
        }
    }
    groups.sort_by_key(|(k, _)| k.type_index());
    let counts: Vec<usize> = groups.iter().map(|&(_, c)| c).collect();

    if let Some(multisets) = enumerate_kept_multisets(&counts, keep_target, MAX_KEPT_MULTISETS) {
        let max_drink = max_unlocked_single_drink_alc(data, state);
        let bad_buzz_offset: i32 = state
            .hand
            .iter()
            .map(|c| c.kind.alcohol_offset().max(0))
            .sum();
        let fam_rule_pending = state.fam_rule_gauge >= data.fam_rule_gauge_max;
        let frontier_lookahead = fam_rule_pending
            || state.player_alcohol + max_drink + bad_buzz_offset >= state.player_alcohol_max;

        let mut bufs = SearchTreeBufs::default();
        let mut subset_nodes: Vec<(Vec<usize>, SearchNode)> = Vec::with_capacity(multisets.len());

        for (m_idx, kept) in multisets.into_iter().enumerate() {
            let mut root_acts = Vec::new();
            for (i, &(kind, cnt)) in groups.iter().enumerate() {
                if kept[i] < cnt {
                    let act = Action::DiscardCardType(kind).to_index();
                    if mask[act] {
                        root_acts.push(act);
                    }
                }
            }

            let mut next_st = state.clone();
            next_st.rng = Rng::new(ctx.crn ^ 0x4444_0001);
            for (i, &(kind, cnt)) in groups.iter().enumerate() {
                let d_act = Action::DiscardCardType(kind).to_index();
                for _ in 0..(cnt - kept[i]) {
                    next_st.step(data, d_act);
                }
            }
            let r1 = state.transition_round_reward(&next_st);

            let inner = if let Some(term) =
                terminal_or_outcome_node(ctx, &next_st, &mut bufs.leaf_states)
            {
                term
            } else if frontier_lookahead && next_st.phase == Phase::FamRuleSuggest {
                let fa_br = next_st.belief_fam_accept_branches(data, ctx.crn, 0x4444);
                let mut ch = Vec::with_capacity(fa_br.len());
                for (p2, b_st) in fa_br {
                    let (r2, node) =
                        advance_to_trick_frontier(data, &next_st, b_st, ctx, m_idx, &mut bufs);
                    ch.push((p2, r2, node));
                }
                SearchNode::Chance(ch)
            } else if frontier_lookahead && next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, ctx.crn, 0x4444);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, mut b_st) in boards {
                    b_st.step(data, Action::AcceptBoard.to_index());
                    let r2 = next_st.transition_round_reward(&b_st);
                    let node = if let Some(term) =
                        terminal_or_outcome_node(ctx, &b_st, &mut bufs.leaf_states)
                    {
                        term
                    } else if b_st.phase == Phase::TrickPhase {
                        reserve_frontier(
                            &mut bufs.frontier_queue,
                            &mut bufs.frontier_nodes,
                            m_idx,
                            b_st,
                        )
                    } else {
                        push_leaf(ctx, &mut bufs.leaf_states, b_st)
                    };
                    ch.push((p2, r2, node));
                }
                SearchNode::Chance(ch)
            } else if next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, ctx.crn, 0x4444);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, b_st) in boards {
                    ch.push((p2, 0.0, push_leaf(ctx, &mut bufs.leaf_states, b_st)));
                }
                SearchNode::Chance(ch)
            } else {
                push_leaf(ctx, &mut bufs.leaf_states, next_st)
            };

            subset_nodes.push((root_acts, SearchNode::Chance(vec![(1.0, r1, inner)])));
        }

        resolve_trick_frontiers(
            data,
            backend,
            ctx,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut bufs,
            cache,
        );
        let leaves = eval_leaves_batch(data, backend, &bufs.leaf_states, cache);

        let subset_evals: Vec<(Vec<usize>, TreeEval)> = subset_nodes
            .into_iter()
            .map(|(acts, node)| {
                (
                    acts,
                    eval_tree(&node, &leaves, &bufs.frontier_nodes, ctx.w_bust),
                )
            })
            .collect();

        let mut scored = Vec::with_capacity(legal.len());
        for &act in legal {
            let matching: Vec<TreeEval> = subset_evals
                .iter()
                .filter_map(|(acts, ev)| acts.contains(&act).then_some(*ev))
                .collect();
            if !matching.is_empty() {
                scored.push((act, pick_best_eval(&matching, ctx.w_bust)));
            }
        }
        if !scored.is_empty() {
            return build_search_policy_traced(state, mask, lp, &scored, ctx.w_bust, trace);
        }
    }

    let mut leaf_states = Vec::with_capacity(legal.len());
    let mut root_branches = Vec::with_capacity(legal.len());
    for &act in legal {
        let mut next_st = state.clone();
        next_st.rng = Rng::new(ctx.crn);
        next_st.step(data, act);
        let r = state.transition_round_reward(&next_st);
        let node = if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut leaf_states) {
            term
        } else {
            push_leaf(ctx, &mut leaf_states, next_st)
        };
        root_branches.push((act, SearchNode::Chance(vec![(1.0, r, node)])));
    }
    pick_best_from_nodes(
        data,
        backend,
        state,
        ctx,
        mask,
        lp,
        root_branches,
        leaf_states,
        &[],
        cache,
        trace,
    )
}

/// Enumerates all affordable `SoulShop` purchase subset bitmasks `0..8` respecting
/// `shop_searches_left` (buying souls does not consume search count) and current `coins`.
fn valid_shop_subsets(data: &GameData, state: &ChallengeState) -> Vec<usize> {
    let can_buy = state.shop_searches_left > 0;
    let mut valid_subsets = Vec::with_capacity(8);
    for sub_mask in 0..8usize {
        if !can_buy && sub_mask != 0 {
            continue;
        }
        let mut valid = true;
        let mut total_cost = 0i32;
        for (slot, offer) in state.shop_offers.iter().enumerate() {
            if (sub_mask & (1 << slot)) != 0 {
                if let Some(s_idx) = offer {
                    total_cost += data.souls[*s_idx].required_coin;
                } else {
                    valid = false;
                    break;
                }
            }
        }
        if valid && total_cost <= state.coins {
            valid_subsets.push(sub_mask);
        }
    }
    valid_subsets
}

/// Uniform SoulShop search across all rounds `1..=99` and all offer categories: enumerates all
/// valid purchase subsets (`<= 8`), evaluates post-shop states via the full-horizon Outer/Inner
/// Critic (`v_rounds`, `v_round`, `p_clear`, `p_nd`), and assigns Pareto-undominated action credit.
#[allow(clippy::too_many_arguments)]
fn search_soul_shop<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    root_mask: &[bool],
    lp: &[f32],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let ctx = RootCtx::from_state(data, state);
    let leave_act = Action::LeaveSoulShop.to_index();
    let valid_subsets = valid_shop_subsets(data, state);

    if valid_subsets.is_empty() {
        let act = select_greedy_action(state, lp, root_mask);
        return (act, one_hot_action(act));
    }

    let trip_pending = state.shop_is_lose && state.trip_death_pending;
    let p_td = if trip_pending {
        ctx.trip_death_chance
    } else {
        0.0
    };
    let mut leaf_states = Vec::with_capacity(32);
    let mut subset_nodes: Vec<(usize, SearchNode)> = Vec::with_capacity(valid_subsets.len());
    for &sub_mask in &valid_subsets {
        let mut next_st = state.clone();
        next_st.trip_death_pending = false;
        next_st.rng = Rng::new(ctx.crn);
        for slot in 0..3 {
            if (sub_mask & (1 << slot)) != 0 {
                next_st.step(data, Action::BuySoulOffer(slot).to_index());
            }
        }
        if next_st.phase == Phase::SoulShop {
            next_st.step(data, leave_act);
        }
        let r1 = state.transition_round_reward(&next_st);
        let inner = if let Some(term) = terminal_or_outcome_node(ctx, &next_st, &mut leaf_states) {
            term
        } else if next_st.phase == Phase::BoardReroll {
            let boards = next_st.deal_stratified_next_boards(data, ctx.crn, 0x5555);
            let mut ch = Vec::with_capacity(boards.len());
            for (p2, b_st) in boards {
                ch.push((p2, 0.0, push_leaf(ctx, &mut leaf_states, b_st)));
            }
            SearchNode::Chance(ch)
        } else {
            push_leaf(ctx, &mut leaf_states, next_st)
        };
        let death_eval = TreeEval {
            bust: 0.0,
            v_round: 0.0,
            v_rounds: 0.0,
            p_clear: 0.0,
            p_nd: 0.0,
        };
        let node = if p_td >= 1.0 {
            SearchNode::Terminal(death_eval)
        } else if p_td > 0.0 {
            SearchNode::Chance(vec![
                (p_td, 0.0, SearchNode::Terminal(death_eval)),
                (1.0 - p_td, r1, inner),
            ])
        } else {
            SearchNode::Chance(vec![(1.0, r1, inner)])
        };
        subset_nodes.push((sub_mask, node));
    }
    let leaves = eval_leaves_batch(data, backend, &leaf_states, cache);
    let subset_evals: Vec<(usize, TreeEval)> = subset_nodes
        .into_iter()
        .map(|(sub_mask, node)| (sub_mask, eval_tree(&node, &leaves, &[], ctx.w_bust)))
        .collect();

    let best_for_action = assign_undominated_shop_credits(&subset_evals, ctx.w_bust);

    let mut scored = Vec::with_capacity(4);
    for (k, ev_opt) in best_for_action.iter().enumerate() {
        let act = 44 + k;
        if root_mask[act]
            && let Some(ev) = *ev_opt
        {
            scored.push((act, ev));
        }
    }
    if scored.is_empty() {
        let act = select_greedy_action(state, lp, root_mask);
        return (act, one_hot_action(act));
    }
    if let Some(tr) = trace {
        tr.shop_subsets = subset_evals.iter().map(|&(m, ev)| (m as u8, ev)).collect();
        return build_search_policy_traced(state, root_mask, lp, &scored, ctx.w_bust, Some(tr));
    }
    build_search_policy_traced(state, root_mask, lp, &scored, ctx.w_bust, None)
}

/// Assigns per-action SoulShop credit (`[Buy0, Buy1, Buy2, Leave]`) from all valid evaluated
/// purchase subsets without parasitic credit-stealing:
/// - `Leave` (`0`) and singletons (`|S| == 1`) always score on their exact standalone utility.
/// - Multi-buy subsets (`|S| >= 2`) only credit member slots when `S` strictly beats EVERY proper
///   subset `T ⊂ S`, preventing negative-marginal trash offers from piggybacking on a strong
///   Unique offer in the same shop and poisoning soft KL distillation targets.
pub(crate) fn assign_undominated_shop_credits(
    subset_evals: &[(usize, TreeEval)],
    w_bust: f32,
) -> [Option<TreeEval>; 4] {
    let mut best_for_action: [Option<TreeEval>; 4] = [None; 4];
    let mut mask_u = [f32::NEG_INFINITY; 8];
    for &(sub_mask, ev) in subset_evals {
        mask_u[sub_mask] = ev.utility(w_bust);
    }
    for &(sub_mask, ev) in subset_evals {
        if sub_mask == 0 {
            update_max_eval(&mut best_for_action[3], ev, w_bust);
        } else if sub_mask.count_ones() == 1 {
            let slot = sub_mask.trailing_zeros() as usize;
            update_max_eval(&mut best_for_action[slot], ev, w_bust);
        } else {
            let u_s = ev.utility(w_bust);
            let dominated = mask_u
                .iter()
                .enumerate()
                .take(sub_mask)
                .any(|(t, &ut)| (t & sub_mask) == t && ut >= u_s);
            if !dominated {
                for (slot, dst) in best_for_action.iter_mut().take(3).enumerate() {
                    if (sub_mask & (1 << slot)) != 0 {
                        update_max_eval(dst, ev, w_bust);
                    }
                }
            }
        }
    }
    best_for_action
}

#[inline]
fn update_max_eval(slot: &mut Option<TreeEval>, ev: TreeEval, w_bust: f32) {
    match slot {
        Some(cur) if cur.utility(w_bust) >= ev.utility(w_bust) => {}
        _ => *slot = Some(ev),
    }
}

fn pick_best_eval(evals: &[TreeEval], w_bust: f32) -> TreeEval {
    let mut best = evals[0];
    let mut best_u = best.utility(w_bust);
    for &ev in &evals[1..] {
        let u = ev.utility(w_bust);
        if u > best_u {
            best_u = u;
            best = ev;
        }
    }
    best
}

fn logsumexp_slice(vals: &[f32]) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in vals {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return -1.0e9;
    }
    let sum: f32 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    max_v + sum.ln()
}

/// True KL policy improvement: `pi*(a) prop_to pi_0(a) * exp(U(a) / KL_TAU)`,
/// using `logsumexp` class priors across symmetry equivalence classes and equal within-class splits.
#[cfg(test)]
pub(crate) fn build_search_policy(
    state: &ChallengeState,
    mask: &[bool],
    root_lp: &[f32],
    scored: &[(usize, TreeEval)],
    w_bust: f32,
) -> (usize, [f32; NUM_ACTIONS]) {
    build_search_policy_traced(state, mask, root_lp, scored, w_bust, None)
}

fn build_search_policy_traced(
    state: &ChallengeState,
    mask: &[bool],
    root_lp: &[f32],
    scored: &[(usize, TreeEval)],
    w_bust: f32,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    debug_assert!(
        !scored.is_empty(),
        "build_search_policy called with empty scored actions"
    );
    let mut dedup: Vec<(usize, TreeEval)> = Vec::with_capacity(scored.len());
    for &(act, ev) in scored {
        if let Some(pos) = dedup.iter().position(|(a, _)| *a == act) {
            if ev.utility(w_bust) > dedup[pos].1.utility(w_bust) {
                dedup[pos].1 = ev;
            }
        } else {
            dedup.push((act, ev));
        }
    }

    let tau = phase_kl_tau(state.phase);
    let mut classes: Vec<(usize, TreeEval, Vec<usize>, f32)> = Vec::with_capacity(dedup.len());
    let mut best_act = dedup[0].0;
    let mut best_logit = f32::NEG_INFINITY;
    let mut best_u = f32::NEG_INFINITY;

    for (act, ev) in dedup {
        let equiv = symmetric_equiv_actions(state, mask, act);
        let lps: Vec<f32> = equiv.iter().map(|&a| root_lp[a]).collect();
        let class_lp = logsumexp_slice(&lps);
        let u = ev.utility(w_bust);
        let logit = u / tau + class_lp;
        if logit > best_logit + 1e-6 || ((logit - best_logit).abs() <= 1e-6 && u > best_u) {
            best_logit = logit;
            best_u = u;
            best_act = act;
        }
        classes.push((act, ev, equiv, logit));
    }

    let max_logit = best_logit;

    let mut weights = Vec::with_capacity(classes.len());
    let mut weight_sum = 0.0f32;
    for &(_, _, _, logit) in &classes {
        let w = (logit - max_logit).exp();
        weights.push(w);
        weight_sum += w;
    }
    if weight_sum <= 0.0 || !weight_sum.is_finite() {
        let mut pi = [0.0f32; NUM_ACTIONS];
        let best_equiv = classes
            .iter()
            .find(|(a, ..)| *a == best_act)
            .map(|(_, _, eq, _)| eq.as_slice());
        if let Some(equiv) = best_equiv {
            let share = 1.0 / (equiv.len().max(1) as f32);
            for &a2 in equiv {
                pi[a2] += share;
            }
        } else {
            pi[best_act] = 1.0;
        }
        if let Some(tr) = trace {
            for (act, ev, equiv, _) in classes {
                tr.candidates.push(ActionScore {
                    action: act,
                    utility: ev.utility(w_bust),
                    prob: if act == best_act { 1.0 } else { 0.0 },
                    bust: ev.bust,
                    v_round: ev.v_round,
                    v_rounds: ev.v_rounds,
                    p_clear: ev.p_clear,
                    p_nd: ev.p_nd,
                    equiv_mask: slot_equiv_mask(&equiv),
                });
            }
        }
        return (best_act, pi);
    }

    let mut pi = [0.0f32; NUM_ACTIONS];
    let mut trace = trace;
    for ((act, ev, equiv, _), w) in classes.into_iter().zip(weights) {
        let prob = w / weight_sum;
        let equiv_mask = slot_equiv_mask(&equiv);
        let share = prob / (equiv.len().max(1) as f32);
        for a2 in equiv {
            pi[a2] += share;
        }
        if let Some(ref mut tr) = trace {
            tr.candidates.push(ActionScore {
                action: act,
                utility: ev.utility(w_bust),
                prob,
                bust: ev.bust,
                v_round: ev.v_round,
                v_rounds: ev.v_rounds,
                p_clear: ev.p_clear,
                p_nd: ev.p_nd,
                equiv_mask,
            });
        }
    }
    (best_act, pi)
}

fn eval_tree(
    node: &SearchNode,
    leaves: &LeafEvals,
    frontiers: &[SearchNode],
    w_bust: f32,
) -> TreeEval {
    match node {
        SearchNode::Placeholder => unreachable!("unexpanded frontier placeholder in eval_tree"),
        SearchNode::Terminal(ev) => *ev,
        SearchNode::BustLeaf(idx, bust_flag) => TreeEval {
            bust: *bust_flag,
            v_round: 0.0,
            v_rounds: leaves.v_rounds[*idx],
            p_clear: leaves.p_clear[*idx],
            p_nd: 0.0,
        },
        SearchNode::RoundWinLeaf(idx, turn_disc) => TreeEval {
            bust: 0.0,
            v_round: *turn_disc,
            v_rounds: leaves.v_rounds[*idx],
            p_clear: leaves.p_clear[*idx],
            p_nd: leaves.p_nd[*idx],
        },
        SearchNode::Leaf(idx, turn_disc) => TreeEval {
            bust: 0.0,
            v_round: *turn_disc * leaves.v_round[*idx],
            v_rounds: leaves.v_rounds[*idx],
            p_clear: leaves.p_clear[*idx],
            p_nd: leaves.p_nd[*idx],
        },
        SearchNode::Frontier(idx) => eval_tree(&frontiers[*idx], leaves, frontiers, w_bust),
        SearchNode::Chance(children) => {
            let mut sum_bust = 0.0f32;
            let mut sum_vrnd = 0.0f32;
            let mut sum_vrds = 0.0f32;
            let mut sum_pc = 0.0f32;
            let mut sum_pnd = 0.0f32;
            for (w, edge_r, child) in children {
                let cev = eval_tree(child, leaves, frontiers, w_bust);
                sum_bust += w * cev.bust;
                sum_vrnd += w * cev.v_round;
                sum_vrds += w * (edge_r + cev.v_rounds);
                sum_pc += w * cev.p_clear;
                sum_pnd += w * cev.p_nd;
            }
            TreeEval {
                bust: sum_bust,
                v_round: sum_vrnd,
                v_rounds: sum_vrds,
                p_clear: sum_pc,
                p_nd: sum_pnd,
            }
        }
        SearchNode::Max(children) => {
            if children.is_empty() {
                return TreeEval::default();
            }
            let mut best = eval_tree(&children[0], leaves, frontiers, w_bust);
            let mut best_u = best.utility(w_bust);
            for c in &children[1..] {
                let ev = eval_tree(c, leaves, frontiers, w_bust);
                let u = ev.utility(w_bust);
                if u > best_u {
                    best_u = u;
                    best = ev;
                }
            }
            best
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pick_best_from_nodes<B: SearchBackend>(
    data: &GameData,
    backend: B,
    state: &ChallengeState,
    ctx: RootCtx,
    mask: &[bool],
    root_lp: &[f32],
    branches: Vec<(usize, SearchNode)>,
    leaf_states: Vec<ChallengeState>,
    frontiers: &[SearchNode],
    cache: &mut LeafCache,
    trace: Option<&mut SearchTrace>,
) -> (usize, [f32; NUM_ACTIONS]) {
    let leaves = eval_leaves_batch(data, backend, &leaf_states, cache);
    let scored: Vec<(usize, TreeEval)> = branches
        .into_iter()
        .map(|(act, node)| (act, eval_tree(&node, &leaves, frontiers, ctx.w_bust)))
        .collect();
    build_search_policy_traced(state, mask, root_lp, &scored, ctx.w_bust, trace)
}

fn eval_leaves_batch<B: SearchBackend>(
    data: &GameData,
    backend: B,
    leaves: &[ChallengeState],
    cache: &mut LeafCache,
) -> LeafEvals {
    if leaves.is_empty() {
        return LeafEvals {
            v_rounds: Vec::new(),
            v_round: Vec::new(),
            p_clear: Vec::new(),
            p_nd: Vec::new(),
        };
    }
    let n = leaves.len();
    cache.total += n;
    let mut v_rounds = vec![0.0f32; n];
    let mut v_round = vec![0.0f32; n];
    let mut p_clear = vec![0.0f32; n];
    let mut p_nd = vec![0.0f32; n];

    let mut obs_one = [0.0f32; OBS_DIM];
    cache.miss_obs.clear();
    cache.miss_keys.clear();
    cache.miss_map.clear();
    cache.leaf_miss_slot.clear();
    cache.leaf_miss_slot.resize(n, usize::MAX);

    for (i, st) in leaves.iter().enumerate() {
        st.write_obs(data, &mut obs_one);
        let key = obs_hash128(&obs_one);
        if let Some(&cached) = cache.map.get(&key) {
            v_rounds[i] = cached[0];
            v_round[i] = cached[1];
            p_clear[i] = cached[2];
            p_nd[i] = cached[3];
            cache.hits += 1;
        } else if let Some(&slot) = cache.miss_map.get(&key) {
            cache.leaf_miss_slot[i] = slot;
            cache.hits += 1;
        } else {
            let slot = cache.miss_keys.len();
            cache.miss_map.insert(key, slot);
            cache.miss_keys.push(key);
            cache.miss_obs.extend_from_slice(&obs_one);
            cache.leaf_miss_slot[i] = slot;
        }
    }

    let n_miss = cache.miss_keys.len();
    if n_miss > 0 {
        cache.mv.resize(n_miss, 0.0);
        cache.mr.resize(n_miss, 0.0);
        cache.mc.resize(n_miss, 0.0);
        cache.mnd.resize(n_miss, 0.0);
        backend.infer_batch_critic_seq(
            &cache.miss_obs,
            n_miss,
            &mut cache.mv,
            &mut cache.mr,
            &mut cache.mc,
            &mut cache.mnd,
        );
        for (i, &slot) in cache.leaf_miss_slot.iter().enumerate() {
            if slot != usize::MAX {
                v_rounds[i] = cache.mv[slot];
                v_round[i] = cache.mr[slot];
                p_clear[i] = cache.mc[slot];
                p_nd[i] = cache.mnd[slot];
            }
        }
        if cache.map.len() + n_miss > LEAF_CACHE_CAP {
            cache.map.clear();
        }
        for (slot, &key) in cache.miss_keys.iter().enumerate() {
            cache.map.insert(
                key,
                [
                    cache.mv[slot],
                    cache.mr[slot],
                    cache.mc[slot],
                    cache.mnd[slot],
                ],
            );
        }
    }

    LeafEvals {
        v_rounds,
        v_round,
        p_clear,
        p_nd,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::belief::BoardBelief;

    #[test]
    fn kl_policy_improvement_preserves_prior_on_uniform_utility() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::TrickPhase;
        st.glass_intact = [true, true, true];
        st.glass_opened = [false, false, false];
        st.belief = BoardBelief::from_dealt([0, 1, 1]);

        let mut mask = [false; NUM_ACTIONS];
        mask[2] = true; // EndTrickPhase (singleton)
        mask[9] = true; // UseCheck(0)
        mask[10] = true; // UseCheck(1)  (slots 0,1,2 symmetric)
        mask[11] = true; // UseCheck(2)
        mask[6] = true; // UseDoping (singleton)

        // Arbitrary non-uniform prior (symmetric across equivalent Check slots 9,10,11).
        let p_end = 0.25f32;
        let p_doping = 0.15f32;
        let p_check_slot = 0.20f32; // sum = 0.60
        let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
        root_lp[2] = p_end.ln();
        root_lp[6] = p_doping.ln();
        root_lp[9] = p_check_slot.ln();
        root_lp[10] = p_check_slot.ln();
        root_lp[11] = p_check_slot.ln();

        let same_eval = TreeEval {
            bust: 0.0,
            v_round: 0.90,
            v_rounds: 60.0,
            p_clear: 0.85,
            p_nd: 0.50,
        };
        let scored = [(2, same_eval), (6, same_eval), (9, same_eval)];
        let (act, pi) = build_search_policy(&st, &mask, &root_lp, &scored, W_BUST_NONFATAL);
        assert_eq!(act, 9); // Check family has total prior 0.60 > 0.25 > 0.15
        assert!((pi[2] - p_end).abs() < 1e-5);
        assert!((pi[6] - p_doping).abs() < 1e-5);
        assert!((pi[9] - p_check_slot).abs() < 1e-5);
        assert!((pi[10] - p_check_slot).abs() < 1e-5);
        assert!((pi[11] - p_check_slot).abs() < 1e-5);
    }

    #[test]
    fn non_fatal_bust_uses_bust_leaf_value_and_kl_policy_improvement() {
        use pukey_sim::state::{FAM_DOUBLE, HandBuf, HandCard, TRICK_BELL_OF_CONFUSION};

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 200);
        st.lp = 1;
        st.max_lp = 1;
        st.round = 10;
        st.player_alcohol = 14;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 50;
        st.phase = Phase::SelectGlass;
        let hell = data.hellspirytus_idx as u8;
        st.glass_drinks = [hell, hell, hell];
        st.glass_opened = [true, true, true];
        st.glass_intact = [true, true, true];

        let mut retry_st = st.clone();
        retry_st.step(&data, Action::SelectGlass(0).to_index());
        assert_eq!(retry_st.total_busts, 1);
        assert!(!retry_st.is_terminal());

        let r = st.transition_round_reward(&retry_st);
        assert!(r.abs() < 1e-6);

        let ctx = RootCtx::from_state(&data, &st);
        let mut leaf_states = Vec::new();
        let node = terminal_or_outcome_node(ctx, &retry_st, &mut leaf_states)
            .expect("expected BustLeaf on continuing retry");
        assert_eq!(leaf_states.len(), 1);
        let chance = SearchNode::Chance(vec![(1.0, r, node)]);
        let leaves = LeafEvals {
            v_rounds: vec![52.0],
            v_round: vec![0.75],
            p_clear: vec![0.65],
            p_nd: vec![0.40],
        };
        let ev = eval_tree(&chance, &leaves, &[], ctx.w_bust);
        assert!((ev.bust - 1.0).abs() < 1e-6);
        assert_eq!(ev.v_round, 0.0);
        assert_eq!(ev.p_nd, 0.0);
        assert!((ev.p_clear - 0.65).abs() < 1e-6);
        assert!((ev.v_rounds - 52.0).abs() < 1e-4);

        // build_search_policy overrides a 99.99% wrong prior on fatal bust avoidance (`lp == 0`),
        // while resisting small critic noise that falls within KL regularization.
        let mut st_tr = ChallengeState::new(&data, 201);
        st_tr.lp = 0;
        st_tr.phase = Phase::TrickPhase;
        st_tr.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        st_tr.add_active_fam_rule(FAM_DOUBLE);
        let mut mask = [false; NUM_ACTIONS];
        mask[2] = true; // EndTrickPhase
        mask[5] = true; // UseBellOfConfusion
        let mut root_lp = [-1.0e9f32; NUM_ACTIONS];
        root_lp[2] = 0.9999f32.ln();
        root_lp[5] = 0.0001f32.ln();
        let ev_noisy_end = TreeEval {
            bust: 0.0,
            v_round: 0.80,
            v_rounds: 50.0,
            p_clear: 0.80,
            p_nd: 0.45,
        };
        let ev_noisy_bell = TreeEval {
            bust: 0.0,
            v_round: 0.82,
            v_rounds: 50.0,
            p_clear: 0.82,
            p_nd: 0.46,
        };
        let (act_noise, _) = build_search_policy(
            &st_tr,
            &mask,
            &root_lp,
            &[(2, ev_noisy_end), (5, ev_noisy_bell)],
            W_BUST_FATAL,
        );
        assert_eq!(
            act_noise, 2,
            "tiny critic noise must not override 99.99% prior"
        );

        let ev_risky_end = TreeEval {
            bust: 0.25,
            v_round: 0.60,
            v_rounds: 35.0,
            p_clear: 0.60,
            p_nd: 0.25,
        };
        let ev_safe_bell = TreeEval {
            bust: 0.0,
            v_round: 0.85,
            v_rounds: 55.0,
            p_clear: 0.85,
            p_nd: 0.50,
        };
        let (act_safe, _) = build_search_policy(
            &st_tr,
            &mask,
            &root_lp,
            &[(2, ev_risky_end), (5, ev_safe_bell)],
            W_BUST_FATAL,
        );
        assert_eq!(
            act_safe, 5,
            "fatal bust avoidance must override 99.99% prior"
        );
    }

    #[test]
    fn enumerate_kept_multisets_accepts_exact_cap() {
        let exact = enumerate_kept_multisets(&[1, 1, 1], 2, 3);
        assert_eq!(exact.as_ref().map(|v| v.len()), Some(3));
        let over = enumerate_kept_multisets(&[1, 1, 1], 2, 2);
        assert!(over.is_none());
    }

    #[test]
    fn trick_candidates_include_offensive_combo_tricks() {
        use pukey_sim::belief::BoardBelief;
        use pukey_sim::state::{
            HandBuf, HandCard, TRICK_BELL_OF_CONFUSION, TRICK_DEMONS_BLESSING, TRICK_DOUBLE_FIST,
            TRICK_HEAVEN_OR_HELL,
        };

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 202);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 40;
        st.player_alcohol_max = 80;
        st.fam_alcohol = 10;
        st.fam_alcohol_max = 100;
        st.skill_ranks = [2; pukey_sim::data::NUM_ACTIVE_TRICKS];
        let mouth = 0u8; // +1 (0% bust risk on safe pl=40/80)
        st.glass_drinks = [mouth, mouth, mouth];
        st.glass_intact = [true; 3];
        st.glass_opened = [true, false, false];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st.belief.observe_original_slot(0, mouth);
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        let mut lp = [-1.0e9f32; NUM_ACTIONS];
        for (i, &ok) in mask.iter().enumerate() {
            if ok {
                lp[i] = -5.0;
            }
        }
        lp[Action::EndTrickPhase.to_index()] = -0.1;

        let cands = trick_root_candidates(&data, &st, &obs, &lp, &mask);
        assert!(cands.contains(&Action::UseDoubleFist.to_index()));
        assert!(cands.contains(&Action::UseBellOfConfusion.to_index()));
        assert!(cands.iter().any(|&a| (12..15).contains(&a))); // UseDemonsBlessing
        assert!(cands.iter().any(|&a| (21..24).contains(&a))); // UseHeavenOrHell(want_hell=true)
    }

    #[test]
    fn round99_after_prior_bust_terminal_clear_scores_ones() {
        let data = GameData::load_default().unwrap();
        let mut st_win = ChallengeState::new(&data, 203);
        st_win.round = 99;
        st_win.total_busts = 1;
        st_win.phase = Phase::Terminal { cleared: true };
        let ctx = RootCtx {
            round: 99,
            root_turn: 1,
            turns_elapsed: 0,
            busts: 1,
            is_win_shop: false,
            w_bust: W_BUST_NONFATAL,
            charge_bust: true,
            trip_death_chance: data.trip_death_chance,
            crn: 1,
        };
        let mut leaf_states = Vec::new();
        let node = terminal_or_outcome_node(ctx, &st_win, &mut leaf_states).expect("terminal node");
        let empty = LeafEvals {
            v_rounds: Vec::new(),
            v_round: Vec::new(),
            p_clear: Vec::new(),
            p_nd: Vec::new(),
        };
        let ev = eval_tree(&node, &empty, &[], ctx.w_bust);
        assert_eq!(ev.bust, 0.0);
        assert_eq!(ev.v_round, 1.0);
        assert_eq!(ev.p_clear, 1.0);
        assert_eq!(ev.p_nd, 1.0);
    }

    #[test]
    fn two_turn_lookahead_expands_doping_demons_liver_next_turn() {
        use pukey_sim::state::{HandBuf, HandCard};

        let data = GameData::load_default().unwrap();
        let mouth = 0u8;
        let mut st = ChallengeState::new(&data, 205);
        st.round = 30;
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 18;
        st.player_alcohol_max = 30;
        st.fam_alcohol = 10;
        st.fam_alcohol_max = 100;
        st.hand_limit = 5;
        st.glass_drinks = [mouth, mouth, mouth];
        st.glass_opened = [true; 3];
        st.glass_intact = [true; 3];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_DOPING as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        assert!(should_expand_second_turn(&st));

        // Expanding UseDoping -> EndTrickPhase -> SelectGlass queues Turn t+1 boards with one Demon's Liver.
        let ctx = RootCtx::from_state(&data, &st);
        let mut bufs = SearchTreeBufs::default();
        let (_, mut doping_st) = st
            .belief_trick_branches(&data, Action::UseDoping.to_index(), ctx.crn, 1)
            .into_iter()
            .next()
            .unwrap();
        doping_st.step(&data, Action::EndTrickPhase.to_index());
        let _ = expand_glass_decision(&data, &doping_st, 1, ctx, 0, true, &mut bufs);
        assert!(
            !bufs.turn2_queue.is_empty(),
            "Turn t+1 frontier must be queued after Turn t Cheer"
        );
        assert!(
            bufs.turn2_queue.iter().all(|it| it
                .state
                .hand
                .iter()
                .filter(|c| matches!(c.kind, CardKind::DemonsLiver(_)))
                .count()
                == 1),
            "Doping grants one Demon's Liver for one drink"
        );
    }

    #[test]
    fn symmetric_slots_do_not_trigger_spurious_disagreement() {
        use crate::cpu_infer::CpuNet;

        let data = GameData::load_default().unwrap();
        let cpu_net = CpuNet::new_deterministic_for_test();
        let mut st = ChallengeState::new(&data, 204);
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

        let dec = select_action_for_distill(&data, &cpu_net, &st);
        assert!(!dec.disagreed, "symmetric slot choice must not disagree");
        assert!(
            !dec.low_conf,
            "full symmetry class probability == 1.0 must not be marked low_conf"
        );
    }

    #[test]
    fn turn1_frontier_overflow_pays_bust_penalty_consistently() {
        use crate::cpu_infer::CpuNet;

        let data = GameData::load_default().unwrap();
        let cpu_net = CpuNet::new_deterministic_for_test();
        let strong = data
            .drinks
            .iter()
            .position(|d| d.alcohol >= 4)
            .expect("high-ABV drink") as u8;

        let mut base = ChallengeState::new(&data, 303);
        base.round = 15;
        base.lp = 0;
        base.phase = Phase::TrickPhase;
        base.player_alcohol = 14;
        base.player_alcohol_max = 15;
        base.fam_alcohol = 0;
        base.fam_alcohol_max = 80;
        base.glass_drinks = [strong, strong, strong];
        base.glass_opened = [true; 3];
        base.glass_intact = [true; 3];
        base.belief = BoardBelief::from_dealt([strong, strong, strong]);
        base.hand.clear();

        // Turn 1 (`charge_bust = true`): all 60 frontiers (including 12 overflowing frontier_cap=48)
        // must resolve SelectGlass -> Cheer and pay `bust == 1.0` with no fake `bust == 0.0` escape.
        let ctx_t1 = RootCtx::from_state(&data, &base);
        assert!(ctx_t1.charge_bust);
        let mut bufs_t1 = SearchTreeBufs::default();
        let mut slots_t1 = Vec::new();
        for root_idx in 0..60 {
            let slot = reserve_frontier(
                &mut bufs_t1.frontier_queue,
                &mut bufs_t1.frontier_nodes,
                root_idx,
                base.clone(),
            );
            slots_t1.push(slot);
        }
        let mut cache = LeafCache::new();
        resolve_trick_frontiers(
            &data,
            &cpu_net,
            ctx_t1,
            MAX_LOOKAHEAD_TRICK_PLIES,
            MAX_TRICK_FRONTIER_PER_PLY,
            false,
            &mut bufs_t1,
            &mut cache,
        );
        let leaves_t1 = eval_leaves_batch(&data, &cpu_net, &bufs_t1.leaf_states, &mut cache);
        for (idx, node) in slots_t1.iter().enumerate() {
            let ev = eval_tree(node, &leaves_t1, &bufs_t1.frontier_nodes, ctx_t1.w_bust);
            assert!(
                (ev.bust - 1.0).abs() < 1e-6,
                "Turn-1 frontier slot {idx} escaped bust penalty: bust={}",
                ev.bust
            );
        }

        // Turn 2 (`charge_bust = false`): overflowing slots keep martingale-consistent `Leaf(bust=0)`.
        let ctx_t2 = RootCtx {
            charge_bust: false,
            ..ctx_t1
        };
        let mut bufs_t2 = SearchTreeBufs::default();
        let mut slots_t2 = Vec::new();
        for root_idx in 0..60 {
            let slot = reserve_frontier(
                &mut bufs_t2.frontier_queue,
                &mut bufs_t2.frontier_nodes,
                root_idx,
                base.clone(),
            );
            slots_t2.push(slot);
        }
        resolve_trick_frontiers(
            &data,
            &cpu_net,
            ctx_t2,
            MAX_TURN2_TRICK_PLIES,
            MAX_TURN2_FRONTIER,
            false,
            &mut bufs_t2,
            &mut cache,
        );
        let leaves_t2 = eval_leaves_batch(&data, &cpu_net, &bufs_t2.leaf_states, &mut cache);
        for (idx, node) in slots_t2.iter().enumerate().skip(MAX_TURN2_FRONTIER) {
            let SearchNode::Frontier(slot_id) = *node else {
                panic!("expected Frontier node");
            };
            assert!(
                matches!(bufs_t2.frontier_nodes[slot_id], SearchNode::Leaf(_, _)),
                "Turn-2 overflow slot {idx} must become SearchNode::Leaf, not close_trick_by_end"
            );
            let ev = eval_tree(node, &leaves_t2, &bufs_t2.frontier_nodes, ctx_t2.w_bust);
            assert_eq!(
                ev.bust, 0.0,
                "Turn-2 overflow slot {idx} should stay Leaf(bust=0.0)"
            );
        }
    }

    #[test]
    fn undominated_shop_credits_block_parasitic_piggybacking_and_preserve_synergy() {
        let mk = |vr: f32| TreeEval {
            bust: 0.0,
            v_round: 0.0,
            v_rounds: vr,
            p_clear: 0.0,
            p_nd: 0.0,
        };
        let wb = W_BUST_NONFATAL;

        // Case 1: Strong slot 0 (+3.0) + two negative-marginal trash commons (-0.2 each).
        // Dominated supersets {0,1} (+2.8), {0,2} (+2.8), {0,1,2} (+2.6) must NOT leak credit to 1 or 2.
        let c1 = assign_undominated_shop_credits(
            &[
                (0b000, mk(0.0)),
                (0b001, mk(3.0)),
                (0b010, mk(-0.2)),
                (0b100, mk(-0.2)),
                (0b011, mk(2.8)),
                (0b101, mk(2.8)),
                (0b110, mk(-0.4)),
                (0b111, mk(2.6)),
            ],
            wb,
        );
        assert!((c1[0].unwrap().v_rounds - 3.0).abs() < 1e-6);
        assert!((c1[1].unwrap().v_rounds - (-0.2)).abs() < 1e-6);
        assert!((c1[2].unwrap().v_rounds - (-0.2)).abs() < 1e-6);
        assert!((c1[3].unwrap().v_rounds - 0.0).abs() < 1e-6);

        // Case 2: Both slots 0 and 1 are genuinely good ({0,1} = +5.0), slot 2 is trash (-0.2).
        let c2 = assign_undominated_shop_credits(
            &[
                (0b000, mk(0.0)),
                (0b001, mk(3.0)),
                (0b010, mk(2.0)),
                (0b100, mk(-0.2)),
                (0b011, mk(5.0)),
                (0b101, mk(2.8)),
                (0b110, mk(1.8)),
                (0b111, mk(4.8)),
            ],
            wb,
        );
        assert!((c2[0].unwrap().v_rounds - 5.0).abs() < 1e-6);
        assert!((c2[1].unwrap().v_rounds - 5.0).abs() < 1e-6);
        assert!((c2[2].unwrap().v_rounds - (-0.2)).abs() < 1e-6);

        // Case 3: Pure synergy ({0}=-0.1, {1}=-0.1, {0,1}=+4.0 > all proper subsets).
        let c3 = assign_undominated_shop_credits(
            &[
                (0b000, mk(0.0)),
                (0b001, mk(-0.1)),
                (0b010, mk(-0.1)),
                (0b011, mk(4.0)),
            ],
            wb,
        );
        assert!((c3[0].unwrap().v_rounds - 4.0).abs() < 1e-6);
        assert!((c3[1].unwrap().v_rounds - 4.0).abs() < 1e-6);
    }

    #[derive(Clone, Copy)]
    struct UnitRoundBackend;

    impl SearchBackend for UnitRoundBackend {
        fn infer_actor_one_tls(self, _obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
            let n = mask.iter().filter(|&&b| b).count().max(1) as f32;
            let lp = -(n.ln());
            for (&ok, dst) in mask.iter().zip(out_lp.iter_mut()) {
                *dst = if ok { lp } else { -1.0e9 };
            }
        }

        fn infer_batch_actor_seq(
            self,
            _obs_flat: &[f32],
            mask_flat: &[bool],
            batch: usize,
            out_lp: &mut [f32],
        ) {
            for i in 0..batch {
                self.infer_actor_one_tls(
                    &[],
                    &mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    &mut out_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                );
            }
        }

        fn infer_batch_critic_seq(
            self,
            _obs_flat: &[f32],
            batch: usize,
            out_v: &mut [f32],
            out_pr: &mut [f32],
            out_pc: &mut [f32],
            out_pnd: &mut [f32],
        ) {
            out_v[..batch].fill(10.0);
            out_pr[..batch].fill(1.0);
            out_pc[..batch].fill(0.5);
            out_pnd[..batch].fill(0.5);
        }
    }

    #[test]
    fn win_shop_lose_shop_and_same_turn_combat_win_match_gamma_exponents() {
        let data = GameData::load_default().unwrap();
        let offer_idx = data
            .souls
            .iter()
            .position(|s| s.is_enabled && !s.has_grant_key_items && s.required_souls.is_empty())
            .expect("enabled soul offer");
        let leave_act = Action::LeaveSoulShop.to_index();

        // 1. Win-shop (effective turn 0) -> LeaveSoulShop -> Round r+1 Turn 1 applies ROUND_TURN_GAMMA^1.
        let mut win_shop = ChallengeState::new(&data, 404);
        win_shop.round = 3;
        win_shop.turn_in_round = 0;
        win_shop.phase = Phase::SoulShop;
        win_shop.shop_is_lose = false;
        win_shop.shop_searches_left = 1;
        win_shop.coins = data.souls[offer_idx].required_coin + 100;
        win_shop.shop_offers = [Some(offer_idx), None, None];

        let mut win_next = win_shop.clone();
        win_next.step(&data, leave_act);
        assert_eq!(win_next.round, 4);
        assert_eq!(win_next.turn_in_round, 1);
        let win_ctx = RootCtx::from_state(&data, &win_shop);
        assert!((win_ctx.leaf_turn_disc(&win_next) - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6);

        let mut cache = LeafCache::new();
        let win_adv = advise_cached(&data, UnitRoundBackend, &win_shop, &mut cache);
        let win_leave = win_adv
            .candidates
            .iter()
            .find(|c| c.action == leave_act)
            .expect("LeaveSoulShop candidate in win-shop");
        assert!(
            (win_leave.v_round - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6,
            "win-shop Leave v_round={} expected {}",
            win_leave.v_round,
            ROUND_TURN_GAMMA.powi(1)
        );

        // 2. Lose-shop (turn 0 after StartFromLose reset) -> LeaveSoulShop -> Round r Turn 1 applies ROUND_TURN_GAMMA^1.
        let mut lose_shop = ChallengeState::new(&data, 405);
        lose_shop.round = 3;
        lose_shop.turn_in_round = 0;
        lose_shop.lp = 1;
        lose_shop.max_lp = 1;
        lose_shop.phase = Phase::SoulShop;
        lose_shop.shop_is_lose = true;
        lose_shop.shop_searches_left = 1;
        lose_shop.coins = data.souls[offer_idx].required_coin + 100;
        lose_shop.shop_offers = [Some(offer_idx), None, None];

        let mut lose_next = lose_shop.clone();
        lose_next.step(&data, leave_act);
        assert_eq!(lose_next.round, 3);
        assert_eq!(lose_next.turn_in_round, 1);
        let lose_ctx = RootCtx::from_state(&data, &lose_shop);
        assert!((lose_ctx.leaf_turn_disc(&lose_next) - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6);

        let lose_adv = advise_cached(&data, UnitRoundBackend, &lose_shop, &mut cache);
        let lose_leave = lose_adv
            .candidates
            .iter()
            .find(|c| c.action == leave_act)
            .expect("LeaveSoulShop candidate in lose-shop");
        assert!(
            (lose_leave.v_round - ROUND_TURN_GAMMA.powi(1)).abs() < 1e-6,
            "lose-shop Leave v_round={} expected {}",
            lose_leave.v_round,
            ROUND_TURN_GAMMA.powi(1)
        );

        // 3. Same-turn combat win (SelectGlass at Turn 2) applies ROUND_TURN_GAMMA^0 = 1.0.
        let drink_idx = data
            .drinks
            .iter()
            .position(|d| d.alcohol >= 1 && d.alcohol < 50)
            .expect("moderate drink") as u8;
        let mut combat = ChallengeState::new(&data, 406);
        combat.round = 3;
        combat.turn_in_round = 2;
        combat.phase = Phase::SelectGlass;
        combat.player_alcohol = 0;
        combat.player_alcohol_max = 100;
        combat.fam_alcohol = combat.fam_alcohol_max - 1;
        combat.glass_drinks = [drink_idx, drink_idx, drink_idx];
        combat.glass_opened = [true; 3];
        combat.glass_intact = [true; 3];
        combat.belief = BoardBelief::from_dealt([drink_idx, drink_idx, drink_idx]);

        let mut combat_next = combat.clone();
        combat_next.step(&data, Action::SelectGlass(0).to_index());
        let combat_ctx = RootCtx::from_state(&data, &combat);
        assert!(is_round_won(
            combat_ctx.round,
            combat_ctx.is_win_shop,
            &combat_next
        ));
        assert!((combat_ctx.win_turn_disc(&combat_next) - ROUND_TURN_GAMMA.powi(0)).abs() < 1e-6);

        let combat_adv = advise_cached(&data, UnitRoundBackend, &combat, &mut cache);
        let glass0 = combat_adv
            .candidates
            .iter()
            .find(|c| c.action == Action::SelectGlass(0).to_index())
            .expect("SelectGlass(0) candidate");
        assert!(
            (glass0.v_round - ROUND_TURN_GAMMA.powi(0)).abs() < 1e-6,
            "same-turn win v_round={} expected 1.0",
            glass0.v_round
        );
    }

    #[test]
    fn search_prices_trip_death_and_cool_off_zero_max_filter() {
        use pukey_sim::data::SoulAppearOn;
        use pukey_sim::state::{
            HandBuf, HandCard, TRICK_BELL_OF_CONFUSION, TRICK_COOL_OFF, TRICK_DOUBLE_FIST,
            TRICK_PUKEY_KISS,
        };

        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mouth = 0u8;

        // 1. terminal_or_outcome_node splits overkill bust 50/50 into Terminal death vs BustLeaf.
        let mut st = ChallengeState::new(&data, 501);
        st.round = 5;
        st.lp = 2;
        st.max_lp = 2;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.player_alcohol = st.player_alcohol_max + data.overkill_alcohol_margin - 9; // +9 -> overkill
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [hell, mouth, mouth];
        st.glass_opened = [true; 3];
        st.glass_intact = [true; 3];
        let mut overkill_st = st.clone();
        overkill_st.step(&data, Action::SelectGlass(0).to_index());
        assert!(overkill_st.trip_death_pending);
        let ctx = RootCtx::from_state(&data, &st);
        let mut leaf_states = Vec::new();
        let node = terminal_or_outcome_node(ctx, &overkill_st, &mut leaf_states)
            .expect("TripDeath Chance node");
        assert_eq!(leaf_states.len(), 1);
        assert!(!leaf_states[0].trip_death_pending);
        let leaves = LeafEvals {
            v_rounds: vec![40.0],
            v_round: vec![0.8],
            p_clear: vec![0.6],
            p_nd: vec![0.0],
        };
        let ev = eval_tree(&node, &leaves, &[], ctx.w_bust);
        assert!((ev.v_rounds - 20.0).abs() < 1e-5);
        assert!((ev.p_clear - 0.3).abs() < 1e-5);
        assert!((ev.bust - 1.0).abs() < 1e-5);

        // 2. search_soul_shop discounts Lose-shop utility by (1 - trip_death_chance).
        let offer_idx = data
            .souls
            .iter()
            .position(|s| s.is_enabled && s.appear_on == SoulAppearOn::Lose)
            .expect("lose soul");
        let leave_act = Action::LeaveSoulShop.to_index();
        let mut lose_shop = ChallengeState::new(&data, 502);
        lose_shop.round = 3;
        lose_shop.turn_in_round = 0;
        lose_shop.lp = 1;
        lose_shop.max_lp = 1;
        lose_shop.phase = Phase::SoulShop;
        lose_shop.shop_is_lose = true;
        lose_shop.trip_death_pending = true;
        lose_shop.shop_searches_left = 1;
        lose_shop.coins = 100;
        lose_shop.shop_offers = [Some(offer_idx), None, None];
        let mut cache = LeafCache::new();
        let td_adv = advise_cached(&data, UnitRoundBackend, &lose_shop, &mut cache);
        let td_leave = td_adv
            .candidates
            .iter()
            .find(|c| c.action == leave_act)
            .expect("leave candidate");
        assert!((td_leave.p_clear - 0.25).abs() < 1e-5);

        // 3. trick_root_candidates skips force-adding UseCoolOff only when it drives alcohol_max <= 0.
        let mut cool_st = ChallengeState::new(&data, 503);
        cool_st.phase = Phase::TrickPhase;
        cool_st.player_alcohol = 12;
        cool_st.fam_alcohol_max = 100;
        cool_st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOPING as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_PUKEY_KISS as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        cool_st.glass_drinks = [hell, hell, hell];
        cool_st.belief = BoardBelief::from_dealt([hell, hell, hell]);
        let mut obs = [0.0f32; OBS_DIM];
        let mut mask = [false; NUM_ACTIONS];
        let mut lp = [0.0f32; NUM_ACTIONS];
        // Push UseCoolOff below the top-4 prior slice so inclusion tests the defensive branch.
        lp[Action::UseCoolOff.to_index()] = -10.0;
        cool_st.write_obs(&data, &mut obs);
        cool_st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::UseCoolOff.to_index()]);
        assert!(board_bust_risk(&obs).1 > 0.0);
        let cands_safe = trick_root_candidates(&data, &cool_st, &obs, &lp, &mask);
        assert!(cands_safe.contains(&Action::UseCoolOff.to_index()));

        cool_st.persistent_alcohol_max_bonus = -12; // 15 - 12 = 3 -> Cool Off drives to 0
        cool_st.recompute_player_alcohol_max(&data);
        cool_st.write_obs(&data, &mut obs);
        cool_st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::UseCoolOff.to_index()]);
        assert!(board_bust_risk(&obs).1 > 0.0);
        let cands_fatal = trick_root_candidates(&data, &cool_st, &obs, &lp, &mask);
        assert!(!cands_fatal.contains(&Action::UseCoolOff.to_index()));
    }

    #[test]
    fn symmetric_equiv_actions_rejects_oob_and_truncated_masks() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 7);
        assert!(symmetric_equiv_actions(&st, &[true; NUM_ACTIONS], NUM_ACTIONS).is_empty());
        assert!(symmetric_equiv_actions(&st, &[true; 10], 24).is_empty());
        let short_mask = [true; 11];
        let eq = symmetric_equiv_actions(&st, &short_mask, 9);
        assert!(!eq.contains(&11));
        assert!(eq.contains(&9));
    }

    #[test]
    fn valid_shop_subsets_allows_multi_buy_with_single_search_left() {
        let data = GameData::load_default().unwrap();
        let common_idx = data
            .souls
            .iter()
            .position(|s| s.category == pukey_sim::data::SoulCategory::Common)
            .expect("common soul exists");
        let mut st = ChallengeState::new(&data, 7);
        st.phase = Phase::SoulShop;
        st.shop_is_lose = false;
        st.shop_searches_left = 1;
        st.coins = 500;
        st.shop_offers = [Some(common_idx), Some(common_idx), Some(common_idx)];

        let subsets = valid_shop_subsets(&data, &st);
        assert_eq!(subsets, vec![0, 1, 2, 3, 4, 5, 6, 7]);

        st.shop_searches_left = 0;
        assert_eq!(valid_shop_subsets(&data, &st), vec![0]);
    }

    #[test]
    fn slot_signature_distinguishes_dealt_vs_hoh_water_under_double() {
        let data = GameData::load_default().unwrap();
        let water_idx = data.water_idx as u8;
        let mut st = ChallengeState::new(&data, 7);
        st.phase = Phase::SelectGlass;
        st.add_active_fam_rule(pukey_sim::state::FAM_DOUBLE);
        st.glass_drinks = [0, water_idx, water_idx];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.glass_mult = [1; 3];
        let mut belief = pukey_sim::belief::BoardBelief::from_dealt([0, water_idx, water_idx]);
        for (s, &d) in st.glass_drinks.iter().enumerate() {
            belief.observe_original_slot(s, d);
        }
        belief.set_override(2, water_idx);
        st.belief = belief;

        let mask = [true; NUM_ACTIONS];
        let eq = symmetric_equiv_actions(&st, &mask, Action::SelectGlass(1).to_index());
        assert_eq!(eq, vec![Action::SelectGlass(1).to_index()]);
    }

    #[test]
    fn advise_cached_sets_equiv_mask_for_symmetric_unrevealed_glasses() {
        let data = GameData::load_default().unwrap();
        let net = crate::cpu_infer::CpuNet::new_deterministic_for_test();
        let mut cache = LeafCache::new();
        let mut st = ChallengeState::new(&data, 7);
        let d0 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d1 = data.find_drink_index_by_id(20).unwrap() as u8;
        st.glass_drinks = [d0, d1, d1];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1; 3];
        st.belief = pukey_sim::belief::BoardBelief::from_dealt([d0, d1, d1]);

        st.phase = Phase::SelectGlass;
        let sel_adv = advise_cached(&data, &net, &st, &mut cache);
        assert_eq!(sel_adv.candidates.len(), 1);
        assert_eq!(sel_adv.candidates[0].equiv_mask, 0b111);

        st.phase = Phase::TrickPhase;
        st.player_alcohol = 2;
        st.hand.push(pukey_sim::state::HandCard {
            kind: CardKind::Active(pukey_sim::state::TRICK_CHECK as u8),
            remain_turns: -1,
            sealed: false,
        });
        let check_adv = advise_cached(&data, &net, &st, &mut cache);
        let check_cand = check_adv
            .candidates
            .iter()
            .find(|c| matches!(Action::from_index(c.action), Some(Action::UseCheck(_))))
            .expect("UseCheck candidate present");
        assert_eq!(check_cand.equiv_mask, 0b111);

        // Revealing slot 1 leaves slots 0 and 2 symmetric (`0b101`).
        st.glass_opened[1] = true;
        st.belief.observe_original_slot(1, d1);
        let partial_adv = advise_cached(&data, &net, &st, &mut cache);
        let partial_check = partial_adv
            .candidates
            .iter()
            .find(|c| matches!(Action::from_index(c.action), Some(Action::UseCheck(0 | 2))))
            .expect("unrevealed UseCheck candidate present");
        assert_eq!(partial_check.equiv_mask, 0b101);
    }

    #[test]
    fn advise_cached_deduplicates_symmetric_group_on_nan_backend() {
        #[derive(Clone, Copy)]
        struct NanBackend;
        impl SearchBackend for NanBackend {
            fn infer_actor_one_tls(self, _obs: &[f32], _mask: &[bool], out_lp: &mut [f32]) {
                out_lp.fill(f32::NAN);
            }
            fn infer_batch_actor_seq(
                self,
                _obs_flat: &[f32],
                _mask_flat: &[bool],
                _batch: usize,
                out_lp: &mut [f32],
            ) {
                out_lp.fill(f32::NAN);
            }
            fn infer_batch_critic_seq(
                self,
                _obs_flat: &[f32],
                _batch: usize,
                out_v: &mut [f32],
                out_pr: &mut [f32],
                out_pc: &mut [f32],
                out_pnd: &mut [f32],
            ) {
                out_v.fill(f32::NAN);
                out_pr.fill(f32::NAN);
                out_pc.fill(f32::NAN);
                out_pnd.fill(f32::NAN);
            }
        }

        let data = GameData::load_default().unwrap();
        let mut cache = LeafCache::new();
        let mut st = ChallengeState::new(&data, 7);
        let d0 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d1 = data.find_drink_index_by_id(20).unwrap() as u8;
        st.glass_drinks = [d0, d1, d1];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1; 3];
        st.belief = pukey_sim::belief::BoardBelief::from_dealt([d0, d1, d1]);
        st.phase = Phase::SelectGlass;

        let adv = advise_cached(&data, NanBackend, &st, &mut cache);
        assert_eq!(adv.candidates.len(), 1);
        assert_eq!(adv.candidates[0].equiv_mask, 0b111);
        assert!((adv.candidates[0].prob - 1.0).abs() < 1e-5);
        let sum: f32 = adv.decision.pi[24..=26].iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for &p in &adv.decision.pi[24..=26] {
            assert!((p - 1.0 / 3.0).abs() < 1e-5);
        }
    }

    #[test]
    fn zero_info_check_dominance_excludes_certain_boards_and_keeps_uncertain() {
        use pukey_sim::state::{
            HandBuf, HandCard, TRICK_BREAKTHROUGH, TRICK_CHECK, TRICK_COOL_OFF,
            TRICK_DEMONS_BLESSING,
        };

        #[derive(Clone, Copy)]
        struct HighCheckPriorBackend;

        impl SearchBackend for HighCheckPriorBackend {
            fn infer_actor_one_tls(self, _obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
                out_lp.fill(-1.0e9);
                let end_act = Action::EndTrickPhase.to_index();
                let mut weights = [0.0f32; NUM_ACTIONS];
                let mut sum = 0.0f32;
                for (i, &ok) in mask.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let w = if (9..=11).contains(&i) {
                        30.0
                    } else if i == end_act {
                        8.0
                    } else {
                        0.5
                    };
                    weights[i] = w;
                    sum += w;
                }
                for (i, &ok) in mask.iter().enumerate() {
                    if ok {
                        out_lp[i] = (weights[i] / sum).ln();
                    }
                }
            }

            fn infer_batch_actor_seq(
                self,
                _obs_flat: &[f32],
                mask_flat: &[bool],
                batch: usize,
                out_lp: &mut [f32],
            ) {
                for i in 0..batch {
                    self.infer_actor_one_tls(
                        &[],
                        &mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                        &mut out_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    );
                }
            }

            fn infer_batch_critic_seq(
                self,
                _obs_flat: &[f32],
                batch: usize,
                out_v: &mut [f32],
                out_pr: &mut [f32],
                out_pc: &mut [f32],
                out_pnd: &mut [f32],
            ) {
                out_v[..batch].fill(50.0);
                out_pr[..batch].fill(0.90);
                out_pc[..batch].fill(0.80);
                out_pnd[..batch].fill(0.50);
            }
        }

        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let water = data.water_idx as u8;
        let end_act = Action::EndTrickPhase.to_index();

        let mk_state = |drinks: [u8; 3], opened: [bool; 3], belief: BoardBelief| {
            let mut st = ChallengeState::new(&data, 601);
            st.phase = Phase::TrickPhase;
            st.lp = 0;
            st.max_lp = 1;
            st.player_alcohol = 6;
            st.player_alcohol_max = 20;
            st.fam_alcohol = 0;
            st.fam_alcohol_max = 100;
            st.hand_limit = 3;
            st.glass_drinks = drinks;
            st.glass_intact = [true; 3];
            st.glass_opened = opened;
            st.glass_mult = [1; 3];
            st.belief = belief;
            st.hand = HandBuf::from_slice(&[
                HandCard {
                    kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8),
                    remain_turns: -1,
                    sealed: false,
                },
                HandCard {
                    kind: CardKind::Active(TRICK_COOL_OFF as u8),
                    remain_turns: -1,
                    sealed: false,
                },
                HandCard {
                    kind: CardKind::Active(TRICK_CHECK as u8),
                    remain_turns: -1,
                    sealed: false,
                },
            ]);
            st
        };

        let eval_cands = |st: &ChallengeState| {
            let mut obs = [0.0f32; OBS_DIM];
            let mut mask = [false; NUM_ACTIONS];
            let mut lp = [-1.0e9f32; NUM_ACTIONS];
            st.write_obs(&data, &mut obs);
            st.legal_action_mask(&data, &mut mask);
            HighCheckPriorBackend.infer_actor_one_tls(&obs, &mask, &mut lp);
            let root = trick_root_candidates(&data, st, &obs, &lp, &mask);
            let inner = trick_inner_candidates(&data, st, &obs, &lp, &mask, false);
            (mask, root, inner)
        };

        // 1. 1/1/1 board (dealt=[10,10,10]): UseCheck is legal but strictly zero-info.
        // Even with huge prior mass on UseCheck, advise_cached excludes it, assigns pi[9..=11] == 0.0,
        // and selects EndTrickPhase. trick_inner_candidates also excludes it.
        let st_all_same = mk_state(
            [d10, d10, d10],
            [false; 3],
            BoardBelief::from_dealt([d10, d10, d10]),
        );
        let (mask_same, root_same, inner_same) = eval_cands(&st_all_same);
        assert!(mask_same[Action::UseCheck(0).to_index()]);
        assert!(
            !root_same
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );
        assert!(
            !inner_same
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );
        let mut cache = LeafCache::new();
        let adv_same = advise_cached(&data, HighCheckPriorBackend, &st_all_same, &mut cache);
        assert_eq!(adv_same.decision.action, end_act);
        assert_eq!(adv_same.decision.pi[9..=11], [0.0, 0.0, 0.0]);
        assert!(
            !adv_same
                .candidates
                .iter()
                .any(|c| matches!(Action::from_index(c.action), Some(Action::UseCheck(_))))
        );

        // 2. [10, 10, 20] after slot 0 is revealed as 20: unopened slots 1 and 2 are certain 10.
        let mut belief_det = BoardBelief::from_dealt([d10, d10, d20]);
        belief_det.observe_original_slot(0, d20);
        let st_det = mk_state([d20, d10, d10], [true, false, false], belief_det);
        let (mask_det, root_det, inner_det) = eval_cands(&st_det);
        assert!(mask_det[Action::UseCheck(1).to_index()]);
        assert!(mask_det[Action::UseCheck(2).to_index()]);
        assert!(
            !root_det
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );
        assert!(
            !inner_det
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );
        let adv_det = advise_cached(&data, HighCheckPriorBackend, &st_det, &mut cache);
        assert_eq!(adv_det.decision.action, end_act);
        assert_eq!(adv_det.decision.pi[9..=11], [0.0, 0.0, 0.0]);

        // 3. Unopened uncertain [10, 10, 20]: UseCheck remains in both root and inner candidates.
        let st_unc = mk_state(
            [d10, d10, d20],
            [false; 3],
            BoardBelief::from_dealt([d10, d10, d20]),
        );
        let (_, root_unc, inner_unc) = eval_cands(&st_unc);
        assert!(
            root_unc
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );
        assert!(
            inner_unc
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );

        // 4. [10, 10, 20] with slot 0 overridden by Heaven or Hell while unopened slots 1 and 2
        // remain uncertain: UseCheck still reveals information and stays in both candidate sets.
        let mut belief_hoh = BoardBelief::from_dealt([d10, d10, d20]);
        belief_hoh.set_override(0, water);
        let st_hoh = mk_state([water, d10, d20], [true, false, false], belief_hoh);
        let (_, root_hoh, inner_hoh) = eval_cands(&st_hoh);
        assert!(
            root_hoh
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );
        assert!(
            inner_hoh
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_))))
        );

        // 5. FAM_LIMIT hand-thinning counterexample (Round 55, unlocked IDs 10/20/80, [20,20,20],
        // fam_rule_gauge=2, 1 from player bust, 6 from Fam bust, <200 coins, hand=[Check, BT, BT]):
        // burning Check before Breakthrough prevents FAM_LIMIT from locking Check and sealing the
        // second Breakthrough, turning a next-turn simultaneous bust into a round win.
        let d80 = data.find_drink_index_by_id(80).unwrap() as u8;
        let mut st_lim = ChallengeState::new(&data, 602);
        st_lim.round = 55;
        st_lim.phase = Phase::TrickPhase;
        st_lim.lp = 0;
        st_lim.max_lp = 1;
        st_lim.coins = 0;
        st_lim.fam_rule_gauge = 2;
        st_lim.player_alcohol_max = 15;
        st_lim.player_alcohol = 14;
        st_lim.fam_alcohol_max = 100;
        st_lim.fam_alcohol = 94;
        st_lim.hand_limit = 5;
        st_lim.skill_ranks = [0; pukey_sim::data::NUM_ACTIVE_TRICKS];
        st_lim.unlocked_drinks = (1u16 << d10) | (1u16 << d20) | (1u16 << d80);
        st_lim.glass_drinks = [d20, d20, d20];
        st_lim.glass_intact = [true; 3];
        st_lim.glass_opened = [false; 3];
        st_lim.glass_mult = [1; 3];
        st_lim.belief = BoardBelief::from_dealt([d20, d20, d20]);
        st_lim.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        st_lim.rng = Rng::new(3);

        let (_, root_lim, inner_lim) = eval_cands(&st_lim);
        assert!(
            root_lim
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_)))),
            "UseCheck must stay in root candidates when FAM_LIMIT can trigger"
        );
        assert!(
            inner_lim
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_)))),
            "UseCheck must stay in inner candidates when FAM_LIMIT can trigger"
        );

        // Verify the counterexample outcome directly via ChallengeState::step:
        // Without Check: Breakthrough -> FAM_LIMIT locks Check and seals the 2nd Breakthrough.
        let mut without_check = st_lim.clone();
        without_check.step(&data, Action::UseBreakthrough(0).to_index());
        assert_eq!(without_check.phase, Phase::FamRuleSuggest);
        without_check.step(&data, Action::AcceptFamRule.to_index());
        assert!(without_check.has_active_fam_rule(FAM_LIMIT));
        assert_eq!(without_check.locked_trick_type, Some(TRICK_CHECK as u8));
        assert!(
            without_check
                .hand
                .iter()
                .any(|c| c.kind == CardKind::Active(TRICK_BREAKTHROUGH as u8) && c.sealed)
        );
        without_check.step(&data, Action::AcceptBoard.to_index());
        without_check.step(&data, Action::EndTrickPhase.to_index());
        without_check.step(&data, Action::SelectGlass(0).to_index());
        assert!(
            !is_round_won(55, false, &without_check),
            "direct Breakthrough path cannot win after FAM_LIMIT seals 2nd Breakthrough"
        );

        // With Check first: Check -> Breakthrough -> FAM_LIMIT locks Breakthrough -> 2nd Breakthrough wins.
        let mut with_check = st_lim.clone();
        with_check.step(&data, Action::UseCheck(0).to_index());
        with_check.step(&data, Action::UseBreakthrough(0).to_index());
        assert_eq!(with_check.phase, Phase::FamRuleSuggest);
        with_check.step(&data, Action::AcceptFamRule.to_index());
        assert!(with_check.has_active_fam_rule(FAM_LIMIT));
        assert_eq!(with_check.locked_trick_type, Some(TRICK_BREAKTHROUGH as u8));
        with_check.step(&data, Action::AcceptBoard.to_index());
        with_check.step(&data, Action::UseBreakthrough(0).to_index());
        assert!(
            is_round_won(55, false, &with_check),
            "burning Check first lets 2nd Breakthrough win next turn under FAM_LIMIT"
        );

        // 6. Multi-turn FAM_LIMIT hand-thinning counterexample (fam_rule_gauge=1, fam_alcohol=89/100,
        // hand_limit=7, hand=[Check x 4, Breakthrough x 3], rng=Rng::new(5124)):
        // Even though FAM_LIMIT cannot fire at the end of turn t, turn t+1 only has 3 glasses so at
        // most 3 Checks can be burned then. Keeping all 4 Checks leaves 1 Check when FAM_LIMIT fires
        // after the 2nd Breakthrough, sealing the 3rd Breakthrough -> simultaneous bust; burning 1
        // Check on turn t lets turn t+1 burn the remaining 3 Checks and win with the 3rd Breakthrough.
        let mut st_lim2 = st_lim.clone();
        st_lim2.fam_rule_gauge = 1;
        st_lim2.fam_alcohol = 89;
        st_lim2.hand_limit = 7;
        st_lim2.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        st_lim2.rng = Rng::new(5124);

        let (_, root_lim2, inner_lim2) = eval_cands(&st_lim2);
        assert!(
            root_lim2
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_)))),
            "UseCheck must stay in root candidates across multi-turn FAM_LIMIT rounds"
        );
        assert!(
            inner_lim2
                .iter()
                .any(|&a| matches!(Action::from_index(a), Some(Action::UseCheck(_)))),
            "UseCheck must stay in inner candidates across multi-turn FAM_LIMIT rounds"
        );

        let mut no_burn = st_lim2.clone();
        no_burn.step(&data, Action::UseBreakthrough(0).to_index());
        no_burn.step(&data, Action::AcceptBoard.to_index());
        assert_eq!(no_burn.glass_drinks, [d20, d20, d20]);
        for s in 0..3 {
            no_burn.step(&data, Action::UseCheck(s).to_index());
        }
        no_burn.step(&data, Action::UseBreakthrough(0).to_index());
        assert_eq!(no_burn.phase, Phase::FamRuleSuggest);
        no_burn.step(&data, Action::AcceptFamRule.to_index());
        assert!(no_burn.has_active_fam_rule(FAM_LIMIT));
        assert_eq!(no_burn.locked_trick_type, Some(TRICK_CHECK as u8));
        no_burn.step(&data, Action::AcceptBoard.to_index());
        no_burn.step(&data, Action::EndTrickPhase.to_index());
        no_burn.step(&data, Action::SelectGlass(0).to_index());
        assert!(
            !is_round_won(55, false, &no_burn),
            "skipping Check on turn t leaves 1 Check on turn t+1 and loses to FAM_LIMIT"
        );

        let mut burn_one = st_lim2.clone();
        burn_one.step(&data, Action::UseCheck(0).to_index());
        burn_one.step(&data, Action::UseBreakthrough(0).to_index());
        burn_one.step(&data, Action::AcceptBoard.to_index());
        for s in 0..3 {
            burn_one.step(&data, Action::UseCheck(s).to_index());
        }
        burn_one.step(&data, Action::UseBreakthrough(0).to_index());
        assert_eq!(burn_one.phase, Phase::FamRuleSuggest);
        burn_one.step(&data, Action::AcceptFamRule.to_index());
        assert!(burn_one.has_active_fam_rule(FAM_LIMIT));
        assert_eq!(burn_one.locked_trick_type, Some(TRICK_BREAKTHROUGH as u8));
        burn_one.step(&data, Action::AcceptBoard.to_index());
        burn_one.step(&data, Action::UseBreakthrough(0).to_index());
        assert!(
            is_round_won(55, false, &burn_one),
            "burning 1 Check on turn t lets turn t+1 clear remaining 3 Checks and win under FAM_LIMIT"
        );
    }
}
