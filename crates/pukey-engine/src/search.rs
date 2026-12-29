use pukey_sim::action::{Action, CardKind, NUM_ACTIONS};
use pukey_sim::obs::OBS_DIM;
use pukey_sim::state::{ChallengeState, FAM_LIMIT, Phase};
use pukey_sim::{GameData, Rng};

use crate::cpu_infer::CpuNet;
use crate::{INV_MAX_ROUNDS, Val5, are_slots_symmetric, slot_equiv_mask};

pub const DEFAULT_SEARCH_SIMS: usize = 32;

const ROOT_TOP_K: usize = 8;
const WAVE_WIDTH: usize = 8;
const MAX_DEPTH: usize = 20;
const C_VISIT: f32 = 50.0;
const C_SCALE: f32 = 0.1;
const Q_SPAN_FLOOR: f32 = 0.005;
const Q_SPAN_CAP: f32 = 0.25;
const RESETTING_SHOT_K: usize = 4;

const TAG_REROLL: u64 = 0x1111;
const TAG_TRICK: u64 = 0x2222;
const TAG_SELECT: u64 = 0x3333;
const TAG_DISCARD_DEAL: u64 = 0x4444;
const TAG_FAM_ACCEPT: u64 = 0x5555;
const TAG_FAM_CHANGE: u64 = 0x6666;
const TAG_SHOP_DEAL: u64 = 0x7777;

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn event_crn(root_crn: u64, st: &ChallengeState, depth: usize, tag: u64) -> u64 {
    let mut z = root_crn ^ tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = splitmix64(z ^ ((st.round as u64) << 32) ^ (st.turn_in_round as u64));
    z = splitmix64(
        z ^ ((st.total_busts as u64) << 40)
            ^ ((st.reroll_count as u64) << 20)
            ^ ((st.free_changes_left as u64) << 8)
            ^ (st.fam_change_count as u64),
    );
    splitmix64(z ^ (depth as u64))
}

#[inline]
fn hash_obs_bits(obs: &[f32; OBS_DIM]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in obs {
        h ^= x.to_bits() as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn hash_obs_mask_bits(obs: &[f32; OBS_DIM], mask: &[bool; NUM_ACTIONS]) -> u64 {
    let h = hash_obs_bits(obs);
    let mut m_bits = 0u64;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            m_bits |= 1u64 << i;
        }
    }
    h ^ splitmix64(m_bits)
}

#[inline]
fn obs_bits_eq(a: &[f32; OBS_DIM], b_flat: &[f32]) -> bool {
    a.iter()
        .zip(b_flat.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[inline]
fn sanitize_lp(lp: f32) -> f32 {
    if lp.is_finite() { lp } else { -1.0e9 }
}

#[inline]
fn logaddexp(a: f32, b: f32) -> f32 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if !hi.is_finite() {
        return hi;
    }
    hi + (lo - hi).exp().ln_1p()
}

/// Exact mandatory-discard dominance: returns all legal actions for card types with
/// `cnt > hand_limit`, which must be discarded at least once on every optimal path.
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
                (act < mask.len() && mask[act]).then_some(act)
            } else {
                None
            }
        })
        .collect()
}

/// Returns `true` when `FAM_LIMIT` has positive weight in the current round's Fam table.
pub fn fam_limit_in_round_table(data: &GameData, state: &ChallengeState) -> bool {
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

/// Exact deterministic recommendation rule: `UseCheck` reveals zero hidden information when
/// every intact unopened glass is already certain and `FAM_LIMIT` cannot appear in the current
/// round's Fam rule table (so hand-thinning `Check` cannot affect a `FAM_LIMIT` lock roll).
#[inline]
pub fn is_zero_info_check(data: &GameData, state: &ChallengeState, action: usize) -> bool {
    matches!(Action::from_index(action), Some(Action::UseCheck(_)))
        && (0..3).all(|s| {
            !state.glass_intact[s] || state.glass_opened[s] || state.belief.is_slot_certain(s)
        })
        && !fam_limit_in_round_table(data, state)
}

/// Filters a legal action mask with mandatory-discard and zero-info `UseCheck` reductions.
/// Applied identically at root and every interior node so search and policy stay aligned.
pub fn effective_action_mask(
    data: &GameData,
    state: &ChallengeState,
    legal_mask: &[bool; NUM_ACTIONS],
) -> [bool; NUM_ACTIONS] {
    let mut eff = *legal_mask;
    let mandatory = mandatory_discard_actions(state, legal_mask);
    if !mandatory.is_empty() {
        eff.fill(false);
        for a in mandatory {
            eff[a] = true;
        }
    }
    let has_non_zero_check = eff
        .iter()
        .enumerate()
        .any(|(a, &ok)| ok && !is_zero_info_check(data, state, a));
    if has_non_zero_check {
        for (a, ok) in eff.iter_mut().enumerate() {
            if *ok && is_zero_info_check(data, state, a) {
                *ok = false;
            }
        }
    }
    eff
}

#[inline]
pub fn is_toast_action(parent: &ChallengeState, act: usize) -> bool {
    matches!(Action::from_index(act), Some(Action::UseBreakthrough(_)))
        || (parent.phase == Phase::SelectGlass && parent.double_fist_remaining != 2)
}

fn validate_branches(branches: Vec<(f64, f64, ChallengeState)>) -> Vec<(f64, f64, ChallengeState)> {
    let out: Vec<(f64, f64, ChallengeState)> = branches
        .into_iter()
        .filter(|(w, w_lo, _)| w.is_finite() && *w > 0.0 && w_lo.is_finite())
        .collect();
    assert!(
        !out.is_empty(),
        "chance expansion produced zero valid positive-weight branches"
    );
    let sum: f64 = out.iter().map(|(w, _, _)| *w).sum();
    assert!(
        sum.is_finite() && sum > 0.0,
        "chance expansion weight sum invalid: {sum}"
    );
    out
}

fn expand_chance_outcomes(
    data: &GameData,
    st: &ChallengeState,
    act: usize,
    root_crn: u64,
    depth: usize,
) -> Vec<(f64, f64, ChallengeState)> {
    let lift = |v: Vec<(f64, ChallengeState)>| -> Vec<(f64, f64, ChallengeState)> {
        v.into_iter().map(|(w, s)| (w, 0.0, s)).collect()
    };
    let raw = match st.phase {
        Phase::BoardReroll => {
            let crn = event_crn(root_crn, st, depth, TAG_REROLL);
            lift(st.belief_board_reroll_branches(data, act, crn, TAG_REROLL))
        }
        Phase::TrickPhase => {
            let crn = event_crn(root_crn, st, depth, TAG_TRICK);
            lift(st.belief_trick_branches(data, act, crn, RESETTING_SHOT_K))
        }
        Phase::SelectGlass => {
            let crn = event_crn(root_crn, st, depth, TAG_SELECT);
            lift(st.belief_select_glass_branches(data, act, crn))
        }
        Phase::DiscardExcess => {
            let mut next = st.clone();
            let crn = event_crn(root_crn, st, depth, TAG_DISCARD_DEAL);
            next.rng = Rng::new(crn);
            next.step(data, act);
            if next.phase == Phase::BoardReroll {
                lift(next.deal_stratified_next_boards(data, crn, TAG_DISCARD_DEAL))
            } else {
                vec![(1.0, 0.0, next)]
            }
        }
        Phase::FamRuleSuggest => match Action::from_index(act) {
            Some(Action::AcceptFamRule) => {
                let crn = event_crn(root_crn, st, depth, TAG_FAM_ACCEPT);
                lift(st.belief_fam_accept_branches(data, crn, TAG_FAM_ACCEPT))
            }
            Some(Action::ChangeFamRule) => {
                let crn = event_crn(root_crn, st, depth, TAG_FAM_CHANGE);
                st.belief_fam_change_branches(data, crn)
            }
            _ => Vec::new(),
        },
        Phase::SoulShop => {
            let Some(action) = Action::from_index(act) else {
                panic!("invalid SoulShop action index {act}");
            };
            let crn = event_crn(root_crn, st, depth, TAG_SHOP_DEAL);
            let remaining_offers = st.shop_offers.iter().filter(|o| o.is_some()).count();
            let exits_shop = matches!(action, Action::LeaveSoulShop)
                || (matches!(action, Action::BuySoulOffer(_)) && remaining_offers == 1);
            if exits_shop && st.trip_death_pending {
                let p_td = f64::from(data.trip_death_chance.clamp(0.0, 1.0));
                let mut dead = st.clone();
                dead.trip_death_pending = false;
                dead.shop_is_lose = false;
                dead.shop_searches_left = 0;
                dead.phase = Phase::Terminal { cleared: false };
                if p_td >= 1.0 {
                    vec![(1.0, 0.0, dead)]
                } else {
                    let mut out = Vec::new();
                    let mut surv = st.clone();
                    surv.trip_death_pending = false;
                    surv.rng = Rng::new(crn);
                    surv.step(data, act);
                    if surv.phase == Phase::BoardReroll {
                        let boards = surv.deal_stratified_next_boards(data, crn, TAG_SHOP_DEAL);
                        let board_sum: f64 = boards.iter().map(|(w, _)| *w).sum();
                        if p_td > 0.0 {
                            out.push((p_td * board_sum, 0.0, dead));
                        }
                        for (w_b, b_st) in boards {
                            out.push(((1.0 - p_td) * w_b, 0.0, b_st));
                        }
                    } else {
                        if p_td > 0.0 {
                            out.push((p_td, 0.0, dead));
                        }
                        out.push((1.0 - p_td, 0.0, surv));
                    }
                    out
                }
            } else {
                let mut next = st.clone();
                next.rng = Rng::new(crn);
                next.step(data, act);
                if next.phase == Phase::BoardReroll {
                    lift(next.deal_stratified_next_boards(data, crn, TAG_SHOP_DEAL))
                } else {
                    vec![(1.0, 0.0, next)]
                }
            }
        }
        Phase::Terminal { .. } => Vec::new(),
    };
    validate_branches(raw)
}

/// Root equivalence class summary returned by `Gumbel-CBMCTS`.
#[derive(Clone, Debug)]
pub struct ActionCandidate {
    pub action: usize,
    pub equiv_mask: u8,
    pub prior: f32,
    pub prob: f32,
    pub q_vec: Val5,
    pub visits: u32,
}

/// Complete output of a single pure-tree `Gumbel-CBMCTS` decision.
#[derive(Clone, Debug)]
pub struct SearchResult {
    pub action: usize,
    /// Clean `g = 0` improved policy over all 48 actions (sums to 1.0 on legal actions).
    pub pi_imp: [f32; NUM_ACTIONS],
    pub root_lp: [f32; NUM_ACTIONS],
    pub root_eval: Val5,
    /// All surviving root equivalence classes with `candidates[0].action == action`.
    pub candidates: Vec<ActionCandidate>,
    /// Deterministic sequential `SoulShop` offer slots starting from `action`; empty otherwise.
    pub shop_buy_plan: Vec<usize>,
    /// `true` iff more than one surviving equivalence class was available at root.
    pub is_choice: bool,
}

const WAVE_TABLE_EMPTY: u32 = u32::MAX;
const WAVE_TABLE_INIT_CAP: usize = 64;

/// Deduplicated wave-level neural network evaluation batch shared by CPU and cross-env GPU search.
///
/// Critic inputs deduplicate by exact `obs` f32 bit patterns; actor inputs deduplicate by exact
/// `(obs_bits, mask)` pairs because `BoardReroll` cost saturates in `obs` above 600 coins.
#[derive(Default)]
pub struct WaveBatch {
    critic_obs: Vec<f32>,
    critic_table: Vec<(u64, u32)>,
    critic_used_slots: Vec<usize>,
    actor_obs: Vec<f32>,
    actor_masks: Vec<bool>,
    actor_table: Vec<(u64, u32)>,
    actor_used_slots: Vec<usize>,
}

impl WaveBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.critic_obs.clear();
        for slot in self.critic_used_slots.drain(..) {
            self.critic_table[slot].1 = WAVE_TABLE_EMPTY;
        }
        self.actor_obs.clear();
        self.actor_masks.clear();
        for slot in self.actor_used_slots.drain(..) {
            self.actor_table[slot].1 = WAVE_TABLE_EMPTY;
        }
    }

    #[inline]
    pub fn critic_rows(&self) -> usize {
        self.critic_obs.len() / OBS_DIM
    }

    #[inline]
    pub fn actor_rows(&self) -> usize {
        self.actor_masks.len() / NUM_ACTIONS
    }

    #[inline]
    pub fn critic_obs(&self) -> &[f32] {
        &self.critic_obs
    }

    #[inline]
    pub fn actor_obs(&self) -> &[f32] {
        &self.actor_obs
    }

    #[inline]
    pub fn actor_masks(&self) -> &[bool] {
        &self.actor_masks
    }

    fn ensure_table_cap(
        table: &mut Vec<(u64, u32)>,
        used_slots: &mut Vec<usize>,
        next_rows: usize,
    ) {
        if table.is_empty() {
            table.resize(WAVE_TABLE_INIT_CAP, (0, WAVE_TABLE_EMPTY));
            return;
        }
        if next_rows * 2 <= table.len() {
            return;
        }
        let new_cap = table.len() * 2;
        let mask = new_cap - 1;
        let mut next = vec![(0u64, WAVE_TABLE_EMPTY); new_cap];
        used_slots.clear();
        for &(h, idx) in table.iter() {
            if idx == WAVE_TABLE_EMPTY {
                continue;
            }
            let mut slot = (h as usize) & mask;
            while next[slot].1 != WAVE_TABLE_EMPTY {
                slot = (slot + 1) & mask;
            }
            next[slot] = (h, idx);
            used_slots.push(slot);
        }
        *table = next;
    }

    pub(crate) fn push_critic(&mut self, obs: &[f32; OBS_DIM]) -> usize {
        let rows = self.critic_rows();
        Self::ensure_table_cap(
            &mut self.critic_table,
            &mut self.critic_used_slots,
            rows + 1,
        );
        let h = hash_obs_bits(obs);
        let mask = self.critic_table.len() - 1;
        let mut slot = (h as usize) & mask;
        loop {
            let (eh, ei) = self.critic_table[slot];
            if ei == WAVE_TABLE_EMPTY {
                self.critic_obs.extend_from_slice(obs);
                self.critic_table[slot] = (h, rows as u32);
                self.critic_used_slots.push(slot);
                return rows;
            }
            if eh == h {
                let idx = ei as usize;
                let start = idx * OBS_DIM;
                if obs_bits_eq(obs, &self.critic_obs[start..start + OBS_DIM]) {
                    return idx;
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    pub(crate) fn push_actor(
        &mut self,
        obs: &[f32; OBS_DIM],
        mask_in: &[bool; NUM_ACTIONS],
    ) -> usize {
        let rows = self.actor_rows();
        Self::ensure_table_cap(&mut self.actor_table, &mut self.actor_used_slots, rows + 1);
        let h = hash_obs_mask_bits(obs, mask_in);
        let tmask = self.actor_table.len() - 1;
        let mut slot = (h as usize) & tmask;
        loop {
            let (eh, ei) = self.actor_table[slot];
            if ei == WAVE_TABLE_EMPTY {
                self.actor_obs.extend_from_slice(obs);
                self.actor_masks.extend_from_slice(mask_in);
                self.actor_table[slot] = (h, rows as u32);
                self.actor_used_slots.push(slot);
                return rows;
            }
            if eh == h {
                let idx = ei as usize;
                let os = idx * OBS_DIM;
                let ms = idx * NUM_ACTIONS;
                if self.actor_masks[ms..ms + NUM_ACTIONS] == mask_in[..]
                    && obs_bits_eq(obs, &self.actor_obs[os..os + OBS_DIM])
                {
                    return idx;
                }
            }
            slot = (slot + 1) & tmask;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutcomeKind {
    Fixed,
    BustLeaf,
    WinLeaf,
    Continuing,
}

struct GOutcome {
    weight: f64,
    weight_lo: f64,
    toast_d: f32,
    kind: OutcomeKind,
    child_node: Option<usize>,
    val: Val5,
    visits: u32,
    in_flight: u32,
    resolved: bool,
}

struct GEdge {
    action: usize,
    members: [usize; 3],
    members_len: u8,
    equiv_mask: u8,
    prior: f32,
    prior_logit: f32,
    gumbel: f32,
    expanded: bool,
    expanding_in_wave: bool,
    fully_resolved: bool,
    q_vec: Val5,
    q: f32,
    visits: u32,
    in_flight: u32,
    outcomes: Vec<GOutcome>,
}

struct GNode {
    state: ChallengeState,
    v_init_vec: Val5,
    v_mix_vec: Val5,
    actor_expanded: bool,
    actor_expanding_in_wave: bool,
    fully_resolved: bool,
    total_visits: u32,
    in_flight: u32,
    edges: Vec<GEdge>,
}

enum OutcomeSpec {
    Fixed {
        weight: f64,
        weight_lo: f64,
        val: Val5,
    },
    CriticLeaf {
        weight: f64,
        weight_lo: f64,
        toast_d: f32,
        kind: OutcomeKind,
        c_idx: usize,
    },
    NewChild {
        weight: f64,
        weight_lo: f64,
        toast_d: f32,
        state: Box<ChallengeState>,
        c_idx: usize,
        a_idx: Option<usize>,
        mask: Option<[bool; NUM_ACTIONS]>,
    },
}

const NO_OUTCOME: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct PathStep {
    node: u32,
    edge: u16,
    outcome: u32,
}

#[derive(Clone, Copy)]
struct PathBuf {
    steps: [PathStep; MAX_DEPTH + 1],
    len: u8,
}

impl PathBuf {
    #[inline]
    fn new() -> Self {
        Self {
            steps: [PathStep {
                node: 0,
                edge: 0,
                outcome: NO_OUTCOME,
            }; MAX_DEPTH + 1],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, node: usize, edge: usize, outcome: u32) {
        debug_assert!((self.len as usize) < self.steps.len());
        self.steps[self.len as usize] = PathStep {
            node: node as u32,
            edge: edge as u16,
            outcome,
        };
        self.len += 1;
    }

    #[inline]
    fn as_slice(&self) -> &[PathStep] {
        &self.steps[..self.len as usize]
    }
}

enum WaveJob {
    InitRoot {
        c_idx: usize,
        a_idx: Option<usize>,
        pre_expand: Vec<(usize, Vec<OutcomeSpec>)>,
    },
    ExpandEdge {
        path: PathBuf,
        node_id: usize,
        edge_idx: usize,
        specs: Vec<OutcomeSpec>,
    },
    ExpandNodeActor {
        path: PathBuf,
        child_id: usize,
        a_idx: usize,
        mask: [bool; NUM_ACTIONS],
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SearchPhase {
    InitRoot,
    PreExpand,
    Halving,
    Done,
}

fn build_edges(
    data: &GameData,
    st: &ChallengeState,
    legal_mask: &[bool; NUM_ACTIONS],
    lp: &[f32; NUM_ACTIONS],
) -> Vec<GEdge> {
    let eff_mask = effective_action_mask(data, st, legal_mask);
    let mut class_members: [([usize; 3], u8, f32); NUM_ACTIONS] = [([0; 3], 0, 0.0); NUM_ACTIONS];
    let mut cm_len = 0usize;
    for act in 0..NUM_ACTIONS {
        if !eff_mask[act] {
            continue;
        }
        let act_lp = sanitize_lp(lp[act]);
        if (9..27).contains(&act) {
            let base = 9 + ((act - 9) / 3) * 3;
            let slot = act - base;
            let mut matched = false;
            for entry in &mut class_members[..cm_len] {
                let rep = entry.0[0];
                if (9..27).contains(&rep) && 9 + ((rep - 9) / 3) * 3 == base {
                    let rep_slot = rep - base;
                    if are_slots_symmetric(st, rep_slot, slot) {
                        let pos = entry.1 as usize;
                        if pos < 3 {
                            entry.0[pos] = act;
                            entry.1 += 1;
                        }
                        entry.2 = logaddexp(entry.2, act_lp);
                        matched = true;
                        break;
                    }
                }
            }
            if !matched {
                class_members[cm_len] = ([act, 0, 0], 1, act_lp);
                cm_len += 1;
            }
        } else {
            class_members[cm_len] = ([act, 0, 0], 1, act_lp);
            cm_len += 1;
        }
    }

    if cm_len == 0 {
        return Vec::new();
    }

    let mut max_lp = f32::NEG_INFINITY;
    for &(_, _, clp) in &class_members[..cm_len] {
        if clp > max_lp {
            max_lp = clp;
        }
    }
    let mut sum_e = 0.0f32;
    let mut priors = [0.0f32; NUM_ACTIONS];
    for (i, &(_, _, clp)) in class_members[..cm_len].iter().enumerate() {
        let e = if max_lp.is_finite() {
            (clp - max_lp).exp()
        } else {
            1.0
        };
        priors[i] = e;
        sum_e += e;
    }
    if !sum_e.is_finite() || sum_e <= 0.0 {
        let u = 1.0 / (cm_len as f32);
        priors[..cm_len].fill(u);
    } else {
        let inv = 1.0 / sum_e;
        for p in &mut priors[..cm_len] {
            *p *= inv;
        }
    }

    let mut edges = Vec::with_capacity(cm_len);
    for (i, &(members, members_len, _)) in class_members[..cm_len].iter().enumerate() {
        let prior = priors[i];
        let p_clamped = prior.max(1.0e-12);
        edges.push(GEdge {
            action: members[0],
            members,
            members_len,
            equiv_mask: slot_equiv_mask(&members[..members_len as usize]),
            prior,
            prior_logit: p_clamped.ln(),
            gumbel: 0.0,
            expanded: false,
            expanding_in_wave: false,
            fully_resolved: false,
            q_vec: Val5::ZERO,
            q: 0.0,
            visits: 0,
            in_flight: 0,
            outcomes: Vec::new(),
        });
    }
    edges
}

fn sample_gumbel_open(rng: &mut Rng) -> f32 {
    let u = ((rng.next_u64() >> 12) as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64));
    (-(-u.ln()).ln()) as f32
}

fn softmax_into(scores: &[f32], out: &mut [f32]) {
    let n = scores.len();
    debug_assert!(out.len() >= n);
    if n == 0 {
        return;
    }
    let mut m = f32::NEG_INFINITY;
    for &s in scores {
        if s > m {
            m = s;
        }
    }
    let mut sum = 0.0f32;
    for (dst, &s) in out[..n].iter_mut().zip(scores.iter()) {
        let e = if m.is_finite() && s.is_finite() {
            (s - m).exp()
        } else {
            0.0
        };
        *dst = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for p in &mut out[..n] {
            *p *= inv;
        }
    } else {
        let u = 1.0 / (n as f32);
        out[..n].fill(u);
    }
}

/// Computes Danihelka et al. (ICLR 2022) `prior_logit + sigma(completedQ)` scores and clean
/// `g = 0` improved policy `pi_imp` over all surviving equivalence classes at `node`.
fn improved_policy(node: &GNode) -> ([f32; NUM_ACTIONS], [f32; NUM_ACTIONS]) {
    let n = node.edges.len();
    debug_assert!(n <= NUM_ACTIONS);
    let mut pi = [0.0f32; NUM_ACTIONS];
    let mut scores = [0.0f32; NUM_ACTIONS];
    if n == 0 {
        return (pi, scores);
    }
    let v_mix_u = node.v_mix_vec.utility();
    let mut cq = [0.0f32; NUM_ACTIONS];
    let mut q_max = f32::NEG_INFINITY;
    let mut max_n = 0u32;
    for (i, e) in node.edges.iter().enumerate() {
        let val = if e.visits > 0 { e.q } else { v_mix_u };
        cq[i] = val;
        if val > q_max {
            q_max = val;
        }
        if e.visits > max_n {
            max_n = e.visits;
        }
    }
    if !cq[..n].iter().all(|v| v.is_finite()) {
        for (i, e) in node.edges.iter().enumerate() {
            scores[i] = e.prior_logit;
        }
        softmax_into(&scores[..n], &mut pi[..n]);
        return (pi, scores);
    }
    let q_floor = q_max - Q_SPAN_CAP;
    let mut q_min = f32::INFINITY;
    for &val in &cq[..n] {
        let c = val.max(q_floor);
        if c < q_min {
            q_min = c;
        }
    }
    let span = (q_max - q_min).clamp(Q_SPAN_FLOOR, Q_SPAN_CAP);
    let scale = (C_VISIT + max_n as f32) * C_SCALE / span;

    for (i, e) in node.edges.iter().enumerate() {
        let sigma = scale * (cq[i].max(q_floor) - q_min);
        scores[i] = e.prior_logit + sigma;
    }
    softmax_into(&scores[..n], &mut pi[..n]);
    (pi, scores)
}

/// Exact Mctx raw-prior-weighted mixed value over visited actions (never uses `improved_policy`).
fn recompute_node_v_mix(node: &mut GNode) {
    let mut sum_p = 0.0f32;
    let mut weighted = Val5::ZERO;
    let mut n_tot = 0u32;
    for e in &node.edges {
        if e.visits > 0 {
            sum_p += e.prior;
            weighted = weighted.add_scaled(e.prior, e.q_vec);
            n_tot += e.visits;
        }
    }
    node.v_mix_vec = if n_tot == 0 || sum_p <= 1.0e-12 {
        node.v_init_vec
    } else {
        let inv_p = 1.0 / sum_p;
        let q_bar = Val5 {
            c: weighted.c * inv_p,
            n: weighted.n * inv_p,
            r: weighted.r * inv_p,
            w: weighted.w * inv_p,
            m: weighted.m * inv_p,
        };
        let nf = n_tot as f32;
        let inv = 1.0 / (1.0 + nf);
        Val5 {
            c: (node.v_init_vec.c + nf * q_bar.c) * inv,
            n: (node.v_init_vec.n + nf * q_bar.n) * inv,
            r: (node.v_init_vec.r + nf * q_bar.r) * inv,
            w: (node.v_init_vec.w + nf * q_bar.w) * inv,
            m: (node.v_init_vec.m + nf * q_bar.m) * inv,
        }
    };
}

/// Returns the best resolved action index once every legal action of `node` is fully resolved.
fn best_resolved_edge_idx(node: &GNode) -> Option<usize> {
    if !node.fully_resolved
        || node.edges.is_empty()
        || !node
            .edges
            .iter()
            .all(|e| e.q.is_finite() && e.q_vec.is_finite())
    {
        return None;
    }
    (0..node.edges.len()).max_by(|&a, &b| {
        node.edges[a]
            .q
            .total_cmp(&node.edges[b].q)
            .then_with(|| {
                node.edges[a]
                    .prior_logit
                    .total_cmp(&node.edges[b].prior_logit)
            })
            .then_with(|| node.edges[b].action.cmp(&node.edges[a].action))
    })
}

/// Optimal tie-set policy over a fully resolved node (prior-softmax strictly across max-Q actions).
fn resolved_policy(node: &GNode, best_idx: usize) -> [f32; NUM_ACTIONS] {
    let n = node.edges.len();
    debug_assert!(n <= NUM_ACTIONS);
    let max_q = node.edges[best_idx].q;
    let mut opt_indices = [0usize; NUM_ACTIONS];
    let mut opt_logits = [0.0f32; NUM_ACTIONS];
    let mut opt_len = 0usize;
    for (i, e) in node.edges.iter().enumerate() {
        if e.q == max_q {
            opt_indices[opt_len] = i;
            opt_logits[opt_len] = e.prior_logit;
            opt_len += 1;
        }
    }
    let mut opt_probs = [0.0f32; NUM_ACTIONS];
    softmax_into(&opt_logits[..opt_len], &mut opt_probs[..opt_len]);
    let mut pi = [0.0f32; NUM_ACTIONS];
    for i in 0..opt_len {
        pi[opt_indices[i]] = opt_probs[i];
    }
    pi
}

/// Returns the value propagated from a child node to its parent during Bellman backup.
/// Once every legal action of a node is fully resolved, propagate the exact best action Q instead
/// of the stale critic-blended `v_mix_vec` (which remains strictly for unvisited Q completion).
fn node_backup_val(node: &GNode) -> Val5 {
    best_resolved_edge_idx(node).map_or(node.v_mix_vec, |i| node.edges[i].q_vec)
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn pow2_scale(max_w: f64) -> f64 {
    debug_assert!(max_w.is_finite() && max_w > 0.0);
    let exp = ((max_w.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let shift = (-exp).clamp(-1022, 1023);
    f64::from_bits(((shift + 1023) as u64) << 52)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

fn neumaier_sum_pair(vals: &mut [f64]) -> (f64, f64) {
    vals.sort_unstable_by(|a, b| a.abs().total_cmp(&b.abs()).then_with(|| a.total_cmp(b)));
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for &x in vals.iter() {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    two_sum(sum, comp)
}

#[derive(Default)]
struct WeightedMeanScratch {
    terms: Vec<(u32, f32, f64, f64)>,
    groups: Vec<(u32, f32, f64, f64)>,
    weights: Vec<f64>,
    ws: Vec<f64>,
    dprods: Vec<f64>,
}

thread_local! {
    static WEIGHTED_MEAN_SCRATCH: std::cell::RefCell<WeightedMeanScratch> =
        std::cell::RefCell::new(WeightedMeanScratch::default());
}

fn weighted_mean_f32(outcomes: &[GOutcome], field: fn(Val5) -> f32) -> f32 {
    if outcomes.is_empty() {
        return 0.0;
    }
    let v0_raw = field(outcomes[0].val);
    if outcomes.len() == 1 {
        return if v0_raw == 0.0 { 0.0 } else { v0_raw };
    }
    if v0_raw.is_finite() {
        let key0 = if v0_raw == 0.0 {
            0u32
        } else {
            v0_raw.to_bits()
        };
        if outcomes[1..].iter().all(|o| {
            let vi = field(o.val);
            vi.is_finite() && (if vi == 0.0 { 0u32 } else { vi.to_bits() }) == key0
        }) {
            return if v0_raw == 0.0 { 0.0 } else { v0_raw };
        }
    }
    WEIGHTED_MEAN_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let WeightedMeanScratch {
            terms,
            groups,
            weights,
            ws,
            dprods,
        } = &mut *sc_guard;
        terms.clear();
        let mut non_finite = false;
        for o in outcomes {
            let v = field(o.val);
            if !v.is_finite() {
                non_finite = true;
                break;
            }
            let key = if v == 0.0 { 0u32 } else { v.to_bits() };
            terms.push((key, v, o.weight, o.weight_lo));
        }
        if non_finite {
            let mut sum_w = 0.0f64;
            let mut acc = 0.0f64;
            for o in outcomes {
                sum_w += o.weight;
                acc += o.weight * f64::from(field(o.val));
            }
            return if sum_w > 0.0 && sum_w.is_finite() {
                (acc / sum_w) as f32
            } else {
                acc as f32
            };
        }
        if terms.is_empty() {
            return 0.0;
        }
        terms.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.total_cmp(&b.3))
        });
        groups.clear();
        let mut idx = 0usize;
        while idx < terms.len() {
            let key = terms[idx].0;
            let v = if terms[idx].1 == 0.0 {
                0.0
            } else {
                terms[idx].1
            };
            weights.clear();
            while idx < terms.len() && terms[idx].0 == key {
                weights.push(terms[idx].2);
                if terms[idx].3 != 0.0 {
                    weights.push(terms[idx].3);
                }
                idx += 1;
            }
            let (wh, wl) = neumaier_sum_pair(weights);
            groups.push((key, v, wh, wl));
        }
        if groups.len() == 1 {
            return groups[0].1;
        }
        let max_exact_int = (1u64 << 53) as f64;
        if groups
            .iter()
            .all(|g| g.3 == 0.0 && g.2 > 0.0 && g.2 < max_exact_int && g.2.fract() == 0.0)
        {
            let g = groups.iter().fold(0u64, |acc, e| gcd_u64(acc, e.2 as u64));
            if g > 1 {
                let gf = g as f64;
                for entry in groups.iter_mut() {
                    entry.2 /= gf;
                }
            }
        }
        let max_wt = groups.iter().map(|g| g.2).fold(0.0f64, f64::max);
        let sc = if max_wt > 0.0 {
            pow2_scale(max_wt)
        } else {
            1.0
        };
        let anchor = groups
            .iter()
            .max_by(|a, b| {
                a.2.total_cmp(&b.2)
                    .then_with(|| a.3.total_cmp(&b.3))
                    .then_with(|| a.0.cmp(&b.0))
            })
            .expect("non-empty groups");
        let v0 = f64::from(anchor.1);
        ws.clear();
        dprods.clear();
        for &(_, v, wh, wl) in groups.iter() {
            let whs = wh * sc;
            let wls = wl * sc;
            ws.push(whs);
            if wls != 0.0 {
                ws.push(wls);
            }
            let vf = f64::from(v);
            if vf != v0 {
                let (dv_hi, dv_lo) = two_sum(vf, -v0);
                let p = whs * dv_hi;
                let e = whs.mul_add(dv_hi, -p);
                dprods.push(p);
                if e != 0.0 {
                    dprods.push(e);
                }
                if dv_lo != 0.0 {
                    dprods.push(whs * dv_lo);
                }
                if wls != 0.0 {
                    dprods.push(wls * dv_hi);
                }
            }
        }
        let (sw_hi, sw_lo) = neumaier_sum_pair(ws);
        let (da_hi, da_lo) = neumaier_sum_pair(dprods);
        if sw_hi > 0.0 && sw_hi.is_finite() {
            let q1 = da_hi / sw_hi;
            let r = (-q1).mul_add(sw_hi, da_hi) + da_lo - q1 * sw_lo;
            let (s_hi, s_lo) = two_sum(v0, q1);
            (s_hi + (s_lo + r / sw_hi)) as f32
        } else {
            (v0 + da_hi) as f32
        }
    })
}

fn recompute_edge_q(edge: &mut GEdge) {
    if !edge.expanded || edge.outcomes.is_empty() {
        return;
    }
    let q = Val5 {
        c: weighted_mean_f32(&edge.outcomes, |v| v.c),
        n: weighted_mean_f32(&edge.outcomes, |v| v.n),
        r: weighted_mean_f32(&edge.outcomes, |v| v.r),
        w: weighted_mean_f32(&edge.outcomes, |v| v.w),
        m: weighted_mean_f32(&edge.outcomes, |v| v.m),
    };
    edge.q_vec = q;
    edge.q = q.utility();
}

/// Interior deterministic Eq. 14 action selection matching `pi_imp`, skipping fully resolved arms.
fn select_interior_edge_eq14(node: &GNode) -> Option<usize> {
    let (pi_imp, _) = improved_policy(node);
    let denom = 1.0 + (node.total_visits + node.in_flight) as f32;
    let mut best_idx: Option<usize> = None;
    let mut best_score = f32::NEG_INFINITY;
    for (i, e) in node.edges.iter().enumerate() {
        if e.fully_resolved {
            continue;
        }
        let score = pi_imp[i] - ((e.visits + e.in_flight) as f32) / denom;
        if score > best_score {
            best_score = score;
            best_idx = Some(i);
        }
    }
    best_idx
}

/// Conditional probability-matching selector restricted strictly to unresolved continuing outcomes.
fn select_chance_outcome(nodes: &[GNode], edge: &GEdge) -> Option<usize> {
    let mut w_cont_sum = 0.0f64;
    let mut cont_visits_sum = 0u32;
    for o in &edge.outcomes {
        if !o.resolved
            && let Some(cid) = o.child_node
            && !nodes[cid].fully_resolved
        {
            w_cont_sum += o.weight;
            cont_visits_sum += o.visits + o.in_flight;
        }
    }
    if w_cont_sum <= 0.0 {
        return None;
    }
    let denom = 1.0 + cont_visits_sum as f64;
    let mut best_idx: Option<usize> = None;
    let mut best_score = f64::NEG_INFINITY;
    for (i, o) in edge.outcomes.iter().enumerate() {
        if o.resolved {
            continue;
        }
        let Some(cid) = o.child_node else {
            continue;
        };
        if nodes[cid].fully_resolved {
            continue;
        }
        let p_cond = o.weight / w_cont_sum;
        let score = p_cond - ((o.visits + o.in_flight) as f64) / denom;
        if score > best_score {
            best_score = score;
            best_idx = Some(i);
        }
    }
    best_idx
}

#[inline]
fn backup_continuing_val(child: Val5, toast_d: f32) -> Val5 {
    Val5 {
        c: child.c,
        n: child.n,
        r: child.r,
        w: child.w,
        m: child.m + toast_d * child.w,
    }
}

fn unwind_in_flight(nodes: &mut [GNode], path: &[PathStep]) {
    for &step in path {
        let n = &mut nodes[step.node as usize];
        debug_assert!(n.in_flight > 0);
        n.in_flight -= 1;
        let e = &mut n.edges[step.edge as usize];
        debug_assert!(e.in_flight > 0);
        e.in_flight -= 1;
        if step.outcome != NO_OUTCOME {
            let o = &mut e.outcomes[step.outcome as usize];
            debug_assert!(o.in_flight > 0);
            o.in_flight -= 1;
        }
    }
}

fn build_expand_edge_specs(
    data: &GameData,
    parent_st: &ChallengeState,
    act: usize,
    root_crn: u64,
    next_depth: usize,
    batch: &mut WaveBatch,
) -> Vec<OutcomeSpec> {
    let toast_d = if is_toast_action(parent_st, act) {
        1.0f32
    } else {
        0.0f32
    };
    let branches = expand_chance_outcomes(data, parent_st, act, root_crn, next_depth);
    let is_det = branches.len() == 1;
    let top_cont_idx = if !is_det && next_depth < MAX_DEPTH {
        let mut best_w = f64::NEG_INFINITY;
        let mut best_i = None;
        for (i, (weight, _, next_st)) in branches.iter().enumerate() {
            if !matches!(next_st.phase, Phase::Terminal { .. })
                && next_st.total_busts <= parent_st.total_busts
                && parent_st.transition_round_reward(next_st) <= 0.0
                && *weight > best_w
            {
                best_w = *weight;
                best_i = Some(i);
            }
        }
        best_i
    } else {
        None
    };

    let mut specs = Vec::with_capacity(branches.len());
    let mut obs = [0.0f32; OBS_DIM];
    let mut sim_mask = [false; NUM_ACTIONS];

    for (branch_idx, (weight, weight_lo, next_st)) in branches.into_iter().enumerate() {
        if matches!(next_st.phase, Phase::Terminal { cleared: true }) {
            specs.push(OutcomeSpec::Fixed {
                weight,
                weight_lo,
                val: Val5 {
                    c: 1.0,
                    n: 1.0,
                    r: INV_MAX_ROUNDS,
                    w: 1.0,
                    m: toast_d,
                },
            });
            continue;
        }
        if matches!(next_st.phase, Phase::Terminal { cleared: false }) {
            specs.push(OutcomeSpec::Fixed {
                weight,
                weight_lo,
                val: Val5::ZERO,
            });
            continue;
        }
        if next_st.total_busts > parent_st.total_busts {
            next_st.write_obs(data, &mut obs);
            let c_idx = batch.push_critic(&obs);
            specs.push(OutcomeSpec::CriticLeaf {
                weight,
                weight_lo,
                toast_d,
                kind: OutcomeKind::BustLeaf,
                c_idx,
            });
            continue;
        }
        if parent_st.transition_round_reward(&next_st) > 0.0 {
            next_st.write_obs(data, &mut obs);
            let c_idx = batch.push_critic(&obs);
            specs.push(OutcomeSpec::CriticLeaf {
                weight,
                weight_lo,
                toast_d,
                kind: OutcomeKind::WinLeaf,
                c_idx,
            });
            continue;
        }
        next_st.write_obs(data, &mut obs);
        let c_idx = batch.push_critic(&obs);
        if next_depth >= MAX_DEPTH {
            specs.push(OutcomeSpec::CriticLeaf {
                weight,
                weight_lo,
                toast_d,
                kind: OutcomeKind::Continuing,
                c_idx,
            });
            continue;
        }
        let (a_idx, mask_opt) = if is_det || top_cont_idx == Some(branch_idx) {
            next_st.legal_action_mask(data, &mut sim_mask);
            let a_idx = batch.push_actor(&obs, &sim_mask);
            (Some(a_idx), Some(sim_mask))
        } else {
            (None, None)
        };
        specs.push(OutcomeSpec::NewChild {
            weight,
            weight_lo,
            toast_d,
            state: Box::new(next_st),
            c_idx,
            a_idx,
            mask: mask_opt,
        });
    }

    specs
}

fn materialize_outcomes(
    data: &GameData,
    nodes: &mut Vec<GNode>,
    specs: Vec<OutcomeSpec>,
    critic_out: &[Val5],
    actor_out: &[f32],
) -> Vec<GOutcome> {
    let read_actor = |a_idx: usize| -> [f32; NUM_ACTIONS] {
        let start = a_idx * NUM_ACTIONS;
        let mut lp = [0.0f32; NUM_ACTIONS];
        lp.copy_from_slice(&actor_out[start..start + NUM_ACTIONS]);
        lp
    };
    let mut outcomes = Vec::with_capacity(specs.len());
    for spec in specs {
        match spec {
            OutcomeSpec::Fixed {
                weight,
                weight_lo,
                val,
            } => {
                outcomes.push(GOutcome {
                    weight,
                    weight_lo,
                    toast_d: 0.0,
                    kind: OutcomeKind::Fixed,
                    child_node: None,
                    val,
                    visits: 0,
                    in_flight: 0,
                    resolved: true,
                });
            }
            OutcomeSpec::CriticLeaf {
                weight,
                weight_lo,
                toast_d,
                kind,
                c_idx,
            } => {
                let cv = critic_out[c_idx];
                let val = match kind {
                    OutcomeKind::BustLeaf => Val5 {
                        c: cv.c,
                        n: 0.0,
                        r: cv.r,
                        w: 0.0,
                        m: 0.0,
                    },
                    OutcomeKind::WinLeaf => Val5 {
                        c: cv.c,
                        n: cv.n,
                        r: (INV_MAX_ROUNDS + cv.r).min(1.0),
                        w: 1.0,
                        m: toast_d,
                    },
                    OutcomeKind::Continuing => backup_continuing_val(cv, toast_d),
                    OutcomeKind::Fixed => cv,
                };
                outcomes.push(GOutcome {
                    weight,
                    weight_lo,
                    toast_d,
                    kind,
                    child_node: None,
                    val,
                    visits: 0,
                    in_flight: 0,
                    resolved: true,
                });
            }
            OutcomeSpec::NewChild {
                weight,
                weight_lo,
                toast_d,
                state,
                c_idx,
                a_idx,
                mask,
            } => {
                let cv = critic_out[c_idx];
                let (actor_expanded, edges) = match (a_idx, mask) {
                    (Some(ai), Some(mk)) => {
                        let lp = read_actor(ai);
                        (true, build_edges(data, &state, &mk, &lp))
                    }
                    _ => (false, Vec::new()),
                };
                let resolved = actor_expanded && edges.is_empty();
                let cid = nodes.len();
                nodes.push(GNode {
                    state: *state,
                    v_init_vec: cv,
                    v_mix_vec: cv,
                    actor_expanded,
                    actor_expanding_in_wave: false,
                    fully_resolved: resolved,
                    total_visits: 0,
                    in_flight: 0,
                    edges,
                });
                outcomes.push(GOutcome {
                    weight,
                    weight_lo,
                    toast_d,
                    kind: OutcomeKind::Continuing,
                    child_node: Some(cid),
                    val: backup_continuing_val(cv, toast_d),
                    visits: 0,
                    in_flight: 0,
                    resolved,
                });
            }
        }
    }
    outcomes
}

#[allow(clippy::too_many_arguments)]
fn build_expand_edge_job(
    data: &GameData,
    nodes: &mut [GNode],
    root_crn: u64,
    node_id: usize,
    edge_idx: usize,
    next_depth: usize,
    path: PathBuf,
    batch: &mut WaveBatch,
) -> WaveJob {
    let act = nodes[node_id].edges[edge_idx].action;
    let specs = build_expand_edge_specs(
        data,
        &nodes[node_id].state,
        act,
        root_crn,
        next_depth,
        batch,
    );
    nodes[node_id].edges[edge_idx].expanding_in_wave = true;
    WaveJob::ExpandEdge {
        path,
        node_id,
        edge_idx,
        specs,
    }
}

/// Pure-tree step-by-step `Gumbel-CBMCTS` state machine driven by explicit `prepare_wave` /
/// `apply_wave` calls (shared identically by CPU search and cross-env batched GPU search).
pub struct TreeSearch {
    root_state: ChallengeState,
    root_mask: [bool; NUM_ACTIONS],
    root_lp: [f32; NUM_ACTIONS],
    root_crn: u64,
    root_gumbels: Vec<f32>,
    class_reps: Vec<usize>,
    has_gumbel: bool,
    sims: usize,
    spent: usize,
    phase: SearchPhase,
    nodes: Vec<GNode>,
    active: Vec<usize>,
    num_rounds: usize,
    round_idx: usize,
    targets: [usize; ROOT_TOP_K],
    done: [usize; ROOT_TOP_K],
    rr_cursor: usize,
    pending_jobs: Vec<WaveJob>,
    forced_action: Option<usize>,
}

impl TreeSearch {
    /// Creates a brand-new pure tree for a single decision.
    /// Pass `gumbel_rng = Some(rng)` only during training exploration; pass `None` for
    /// deterministic evaluation and live helper recommendations.
    pub fn new(
        data: &GameData,
        state: &ChallengeState,
        sims: usize,
        mut gumbel_rng: Option<&mut Rng>,
    ) -> Self {
        let mut root_mask = [false; NUM_ACTIONS];
        state.legal_action_mask(data, &mut root_mask);
        let eff_mask = effective_action_mask(data, state, &root_mask);
        let mut root_gumbels = Vec::new();
        let has_gumbel = gumbel_rng.is_some();
        let mut class_reps: Vec<usize> = Vec::with_capacity(16);
        for (act, &ok) in eff_mask.iter().enumerate() {
            if !ok {
                continue;
            }
            if (9..27).contains(&act) {
                let base = 9 + ((act - 9) / 3) * 3;
                let slot = act - base;
                let dup = class_reps.iter().any(|&rep| {
                    (9..27).contains(&rep)
                        && 9 + ((rep - 9) / 3) * 3 == base
                        && are_slots_symmetric(state, rep - base, slot)
                });
                if dup {
                    continue;
                }
            }
            class_reps.push(act);
            if let Some(rng) = gumbel_rng.as_mut() {
                root_gumbels.push(sample_gumbel_open(rng));
            }
        }
        let num_classes = class_reps.len();
        let forced_action = (num_classes == 1).then(|| class_reps[0]);

        let phase = if num_classes == 0 {
            SearchPhase::Done
        } else {
            SearchPhase::InitRoot
        };

        Self {
            root_state: state.clone(),
            root_mask,
            root_lp: [-1.0e9; NUM_ACTIONS],
            root_crn: state.root_crn_seed(),
            root_gumbels,
            class_reps,
            has_gumbel,
            sims,
            spent: 0,
            phase,
            nodes: Vec::new(),
            active: Vec::new(),
            num_rounds: 0,
            round_idx: 0,
            targets: [0; ROOT_TOP_K],
            done: [0; ROOT_TOP_K],
            rr_cursor: 0,
            pending_jobs: Vec::new(),
            forced_action,
        }
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.phase == SearchPhase::Done
    }

    fn init_halving_round(&mut self) {
        let a_len = self.active.len();
        debug_assert!(a_len <= ROOT_TOP_K);
        if a_len <= 1 || self.spent >= self.sims {
            self.phase = SearchPhase::Done;
            return;
        }
        let mut unresolved_pos = [0usize; ROOT_TOP_K];
        let mut u_len = 0usize;
        for pos in 0..a_len {
            if !self.nodes[0].edges[self.active[pos]].fully_resolved {
                unresolved_pos[u_len] = pos;
                u_len += 1;
            }
        }
        if u_len == 0 {
            self.phase = SearchPhase::Done;
            return;
        }
        let rem_sims = self.sims - self.spent;
        let is_last = self.round_idx + 1 >= self.num_rounds || a_len == 2;
        let rounds_left = self.num_rounds.saturating_sub(self.round_idx).max(1);
        let round_budget = if is_last {
            rem_sims
        } else {
            (rem_sims / rounds_left).max(1)
        };
        let per_arm = round_budget / u_len;
        let rem = round_budget % u_len;
        self.targets[..a_len].fill(0);
        for (idx, &pos) in unresolved_pos[..u_len].iter().enumerate() {
            self.targets[pos] = per_arm + usize::from(idx < rem);
        }
        self.done[..a_len].fill(0);
        self.rr_cursor = 0;
        self.phase = SearchPhase::Halving;
    }

    fn finish_halving_round(&mut self) {
        let is_last = self.round_idx + 1 >= self.num_rounds || self.active.len() == 2;
        if is_last || self.active.len() <= 1 || self.spent >= self.sims {
            self.phase = SearchPhase::Done;
            return;
        }
        let (_, scores) = improved_policy(&self.nodes[0]);
        let root = &self.nodes[0];
        self.active.sort_by(|&a, &b| {
            let sa = root.edges[a].gumbel + scores[a];
            let sb = root.edges[b].gumbel + scores[b];
            sb.total_cmp(&sa)
                .then_with(|| root.edges[b].q.total_cmp(&root.edges[a].q))
                .then_with(|| {
                    root.edges[b]
                        .prior_logit
                        .total_cmp(&root.edges[a].prior_logit)
                })
                .then_with(|| root.edges[a].action.cmp(&root.edges[b].action))
        });
        let keep = self.active.len().div_ceil(2).max(1);
        self.active.truncate(keep);
        self.round_idx += 1;
        self.init_halving_round();
    }

    /// Appends all NN requests needed for the next wave of this tree into `batch`.
    pub fn prepare_wave(&mut self, data: &GameData, batch: &mut WaveBatch) {
        debug_assert!(self.pending_jobs.is_empty());
        if self.phase == SearchPhase::Done {
            return;
        }
        let mut obs = [0.0f32; OBS_DIM];
        let mut sim_mask = [false; NUM_ACTIONS];

        match self.phase {
            SearchPhase::InitRoot => {
                self.root_state.write_obs(data, &mut obs);
                let c_idx = batch.push_critic(&obs);
                let a_idx = if self.forced_action.is_none() {
                    Some(batch.push_actor(&obs, &self.root_mask))
                } else {
                    None
                };
                let mut pre_expand = Vec::new();
                if !self.class_reps.is_empty()
                    && self.class_reps.len() <= ROOT_TOP_K
                    && self.sims >= self.class_reps.len()
                {
                    pre_expand.reserve(self.class_reps.len());
                    for &act in &self.class_reps {
                        let specs = build_expand_edge_specs(
                            data,
                            &self.root_state,
                            act,
                            self.root_crn,
                            1,
                            batch,
                        );
                        pre_expand.push((act, specs));
                    }
                }
                self.pending_jobs.push(WaveJob::InitRoot {
                    c_idx,
                    a_idx,
                    pre_expand,
                });
            }
            SearchPhase::PreExpand => {
                let mut jobs = Vec::with_capacity(self.active.len());
                for i in 0..self.active.len() {
                    let arm_idx = self.active[i];
                    if !self.nodes[0].edges[arm_idx].expanded && self.spent < self.sims {
                        self.nodes[0].in_flight += 1;
                        self.nodes[0].edges[arm_idx].in_flight += 1;
                        self.spent += 1;
                        let mut path = PathBuf::new();
                        path.push(0, arm_idx, NO_OUTCOME);
                        let job = build_expand_edge_job(
                            data,
                            &mut self.nodes,
                            self.root_crn,
                            0,
                            arm_idx,
                            1,
                            path,
                            batch,
                        );
                        jobs.push(job);
                    }
                }
                if jobs.is_empty() {
                    self.init_halving_round();
                    if self.phase == SearchPhase::Halving {
                        self.prepare_wave(data, batch);
                    }
                } else {
                    self.pending_jobs = jobs;
                }
            }
            SearchPhase::Halving => {
                let a_len = self.active.len();
                debug_assert!(a_len <= ROOT_TOP_K);
                let mut leftover = 0usize;
                let mut open_pos = [0usize; ROOT_TOP_K];
                let mut open_len = 0usize;
                for pos in 0..a_len {
                    if self.nodes[0].edges[self.active[pos]].fully_resolved {
                        leftover += self.targets[pos].saturating_sub(self.done[pos]);
                        self.targets[pos] = self.done[pos];
                    } else {
                        open_pos[open_len] = pos;
                        open_len += 1;
                    }
                }
                if leftover > 0 && open_len > 0 {
                    for k in 0..leftover {
                        self.targets[open_pos[k % open_len]] += 1;
                    }
                }
                if !self.done[..a_len]
                    .iter()
                    .zip(self.targets[..a_len].iter())
                    .any(|(&d, &t)| d < t)
                    || self.spent >= self.sims
                {
                    self.finish_halving_round();
                    if self.phase == SearchPhase::Halving {
                        self.prepare_wave(data, batch);
                    }
                    return;
                }

                let mut jobs = Vec::with_capacity(WAVE_WIDTH);
                let mut spins = 0usize;
                let mut hit_wave_conflict = false;

                while jobs.len() < WAVE_WIDTH
                    && self.spent < self.sims
                    && spins < a_len
                    && !hit_wave_conflict
                {
                    let pos = self.rr_cursor % a_len;
                    self.rr_cursor += 1;
                    let arm_idx = self.active[pos];
                    if self.nodes[0].edges[arm_idx].fully_resolved {
                        let extra = self.targets[pos].saturating_sub(self.done[pos]);
                        self.targets[pos] = self.done[pos];
                        if extra > 0 {
                            let mut rem_open = [0usize; ROOT_TOP_K];
                            let mut rem_len = 0usize;
                            for p in 0..a_len {
                                if !self.nodes[0].edges[self.active[p]].fully_resolved {
                                    rem_open[rem_len] = p;
                                    rem_len += 1;
                                }
                            }
                            if rem_len > 0 {
                                for k in 0..extra {
                                    self.targets[rem_open[k % rem_len]] += 1;
                                }
                            }
                        }
                        spins += 1;
                        continue;
                    }
                    if self.done[pos] >= self.targets[pos] {
                        spins += 1;
                        continue;
                    }
                    spins = 0;

                    let mut path = PathBuf::new();
                    let mut cur_node = 0usize;
                    let mut cur_edge = arm_idx;
                    let mut depth = 0usize;

                    let maybe_job = loop {
                        self.nodes[cur_node].in_flight += 1;
                        self.nodes[cur_node].edges[cur_edge].in_flight += 1;

                        if !self.nodes[cur_node].edges[cur_edge].expanded {
                            if self.nodes[cur_node].edges[cur_edge].expanding_in_wave {
                                path.push(cur_node, cur_edge, NO_OUTCOME);
                                unwind_in_flight(&mut self.nodes, path.as_slice());
                                hit_wave_conflict = true;
                                break None;
                            }
                            path.push(cur_node, cur_edge, NO_OUTCOME);
                            let job = build_expand_edge_job(
                                data,
                                &mut self.nodes,
                                self.root_crn,
                                cur_node,
                                cur_edge,
                                depth + 1,
                                path,
                                batch,
                            );
                            break Some(job);
                        }

                        depth += 1;
                        let Some(o_idx) = select_chance_outcome(
                            &self.nodes,
                            &self.nodes[cur_node].edges[cur_edge],
                        ) else {
                            path.push(cur_node, cur_edge, NO_OUTCOME);
                            unwind_in_flight(&mut self.nodes, path.as_slice());
                            self.nodes[cur_node].edges[cur_edge].fully_resolved = true;
                            break None;
                        };
                        self.nodes[cur_node].edges[cur_edge].outcomes[o_idx].in_flight += 1;
                        path.push(cur_node, cur_edge, o_idx as u32);

                        let child_id = self.nodes[cur_node].edges[cur_edge].outcomes[o_idx]
                            .child_node
                            .expect("continuing outcome must have child_node");
                        if !self.nodes[child_id].actor_expanded {
                            if self.nodes[child_id].actor_expanding_in_wave {
                                unwind_in_flight(&mut self.nodes, path.as_slice());
                                hit_wave_conflict = true;
                                break None;
                            }
                            self.nodes[child_id].actor_expanding_in_wave = true;
                            self.nodes[child_id].state.write_obs(data, &mut obs);
                            self.nodes[child_id]
                                .state
                                .legal_action_mask(data, &mut sim_mask);
                            let a_idx = batch.push_actor(&obs, &sim_mask);
                            break Some(WaveJob::ExpandNodeActor {
                                path,
                                child_id,
                                a_idx,
                                mask: sim_mask,
                            });
                        }
                        let Some(next_edge) = select_interior_edge_eq14(&self.nodes[child_id])
                        else {
                            unwind_in_flight(&mut self.nodes, path.as_slice());
                            self.nodes[child_id].fully_resolved = true;
                            break None;
                        };
                        cur_node = child_id;
                        cur_edge = next_edge;
                    };

                    if let Some(job) = maybe_job {
                        self.done[pos] += 1;
                        self.spent += 1;
                        jobs.push(job);
                    }
                }

                if jobs.is_empty() {
                    debug_assert!(!hit_wave_conflict, "empty wave cannot conflict with itself");
                    self.finish_halving_round();
                    if self.phase == SearchPhase::Halving {
                        self.prepare_wave(data, batch);
                    }
                } else {
                    self.pending_jobs = jobs;
                }
            }
            SearchPhase::Done => {}
        }
        debug_assert!(!self.pending_jobs.is_empty() || self.phase == SearchPhase::Done);
    }

    /// Applies NN outputs for the previously prepared wave and performs exact bottom-up backups.
    pub fn apply_wave(&mut self, data: &GameData, critic_out: &[Val5], actor_out: &[f32]) {
        if self.pending_jobs.is_empty() {
            return;
        }
        let jobs = std::mem::take(&mut self.pending_jobs);
        let read_actor = |a_idx: usize| -> [f32; NUM_ACTIONS] {
            let start = a_idx * NUM_ACTIONS;
            let mut lp = [0.0f32; NUM_ACTIONS];
            lp.copy_from_slice(&actor_out[start..start + NUM_ACTIONS]);
            lp
        };

        let mut backup_paths: Vec<PathBuf> = Vec::with_capacity(jobs.len());

        for job in jobs {
            match job {
                WaveJob::InitRoot {
                    c_idx,
                    a_idx,
                    pre_expand,
                } => {
                    let root_v = critic_out[c_idx];
                    let (actor_expanded, edges) = if let Some(ai) = a_idx {
                        let lp = read_actor(ai);
                        self.root_lp = lp;
                        let mut edges = build_edges(data, &self.root_state, &self.root_mask, &lp);
                        if self.has_gumbel {
                            debug_assert_eq!(edges.len(), self.root_gumbels.len());
                            for (e, &g) in edges.iter_mut().zip(self.root_gumbels.iter()) {
                                e.gumbel = g;
                            }
                        }
                        (true, edges)
                    } else {
                        let mut forced_lp = [-1.0e9f32; NUM_ACTIONS];
                        let eff_mask =
                            effective_action_mask(data, &self.root_state, &self.root_mask);
                        let eff_cnt = eff_mask.iter().filter(|&&ok| ok).count();
                        if eff_cnt > 0 {
                            let lp_val = -(eff_cnt as f32).ln();
                            for (act, &ok) in eff_mask.iter().enumerate() {
                                if ok {
                                    forced_lp[act] = lp_val;
                                }
                            }
                        }
                        self.root_lp = forced_lp;
                        let edges =
                            build_edges(data, &self.root_state, &self.root_mask, &forced_lp);
                        (true, edges)
                    };
                    let fully_resolved = edges.is_empty();
                    self.nodes.push(GNode {
                        state: self.root_state.clone(),
                        v_init_vec: root_v,
                        v_mix_vec: root_v,
                        actor_expanded,
                        actor_expanding_in_wave: false,
                        fully_resolved,
                        total_visits: 0,
                        in_flight: 0,
                        edges,
                    });

                    if self.nodes[0].edges.is_empty() || self.sims == 0 {
                        self.active = Vec::new();
                        self.phase = SearchPhase::Done;
                        return;
                    }
                    if self.nodes[0].edges.len() == 1 {
                        self.active = vec![0];
                        self.num_rounds = 1;
                        self.round_idx = 0;
                    } else {
                        let mut order: Vec<usize> = (0..self.nodes[0].edges.len()).collect();
                        order.sort_by(|&a, &b| {
                            let ea = &self.nodes[0].edges[a];
                            let eb = &self.nodes[0].edges[b];
                            (eb.gumbel + eb.prior_logit)
                                .total_cmp(&(ea.gumbel + ea.prior_logit))
                                .then_with(|| ea.action.cmp(&eb.action))
                        });
                        let k_cap = order.len().min(ROOT_TOP_K).min(self.sims);
                        let active = order[..k_cap].to_vec();
                        self.num_rounds = (active.len() as f32).log2().ceil().max(1.0) as usize;
                        self.round_idx = 0;
                        self.active = active;
                    }
                    if !pre_expand.is_empty() {
                        for (act, specs) in pre_expand {
                            let edge_idx = self.nodes[0]
                                .edges
                                .iter()
                                .position(|e| e.action == act)
                                .expect("pre-expanded action must exist at root");
                            let outcomes = materialize_outcomes(
                                data,
                                &mut self.nodes,
                                specs,
                                critic_out,
                                actor_out,
                            );
                            let edge = &mut self.nodes[0].edges[edge_idx];
                            edge.outcomes = outcomes;
                            edge.expanded = true;
                            edge.visits = 1;
                            edge.fully_resolved = edge.outcomes.iter().all(|o| o.resolved);
                            recompute_edge_q(edge);
                            self.nodes[0].total_visits += 1;
                            self.spent += 1;
                        }
                        let all_edges_resolved =
                            self.nodes[0].edges.iter().all(|ed| ed.fully_resolved);
                        let root = &mut self.nodes[0];
                        root.fully_resolved = root.actor_expanded && all_edges_resolved;
                        recompute_node_v_mix(root);
                        self.init_halving_round();
                    } else {
                        self.phase = SearchPhase::PreExpand;
                    }
                    return;
                }
                WaveJob::ExpandEdge {
                    path,
                    node_id,
                    edge_idx,
                    specs,
                } => {
                    self.nodes[node_id].edges[edge_idx].expanding_in_wave = false;
                    let outcomes =
                        materialize_outcomes(data, &mut self.nodes, specs, critic_out, actor_out);
                    let edge = &mut self.nodes[node_id].edges[edge_idx];
                    edge.outcomes = outcomes;
                    edge.expanded = true;
                    edge.fully_resolved = edge.outcomes.iter().all(|o| o.resolved);
                    backup_paths.push(path);
                }
                WaveJob::ExpandNodeActor {
                    path,
                    child_id,
                    a_idx,
                    mask,
                } => {
                    self.nodes[child_id].actor_expanding_in_wave = false;
                    let lp = read_actor(a_idx);
                    let edges = build_edges(data, &self.nodes[child_id].state, &mask, &lp);
                    let fully_resolved = edges.is_empty();
                    self.nodes[child_id].edges = edges;
                    self.nodes[child_id].actor_expanded = true;
                    self.nodes[child_id].fully_resolved = fully_resolved;
                    backup_paths.push(path);
                }
            }
        }

        // Clear all virtual in_flight reservations before exact bottom-up backup.
        for path in &backup_paths {
            unwind_in_flight(&mut self.nodes, path.as_slice());
        }
        debug_assert_eq!(self.nodes[0].in_flight, 0);

        // Exact depth-grouped pure-tree Bellman backup: recomputes each touched edge/node once per level.
        debug_assert!(backup_paths.len() <= 16);
        let max_len = backup_paths
            .iter()
            .map(|p| p.len as usize)
            .max()
            .unwrap_or(0);
        for d in (0..max_len).rev() {
            let mut touched_edges = [(0usize, 0usize); 16];
            let mut te_len = 0usize;
            let mut touched_nodes = [0usize; 16];
            let mut tn_len = 0usize;
            for path in &backup_paths {
                if (path.len as usize) <= d {
                    continue;
                }
                let step = path.steps[d];
                let n_id = step.node as usize;
                let e_idx = step.edge as usize;
                let o_idx = step.outcome;
                if o_idx != NO_OUTCOME {
                    let oi = o_idx as usize;
                    let (child_vmix, child_resolved) =
                        match self.nodes[n_id].edges[e_idx].outcomes[oi].child_node {
                            Some(cid) => (
                                Some(node_backup_val(&self.nodes[cid])),
                                self.nodes[cid].fully_resolved,
                            ),
                            None => (None, true),
                        };
                    let o = &mut self.nodes[n_id].edges[e_idx].outcomes[oi];
                    if let Some(vm) = child_vmix
                        && o.kind == OutcomeKind::Continuing
                    {
                        o.val = backup_continuing_val(vm, o.toast_d);
                    }
                    o.resolved = child_resolved;
                    o.visits += 1;
                }
                self.nodes[n_id].edges[e_idx].visits += 1;
                self.nodes[n_id].total_visits += 1;
                if !touched_edges[..te_len].contains(&(n_id, e_idx)) {
                    touched_edges[te_len] = (n_id, e_idx);
                    te_len += 1;
                }
                if !touched_nodes[..tn_len].contains(&n_id) {
                    touched_nodes[tn_len] = n_id;
                    tn_len += 1;
                }
            }
            for &(n_id, e_idx) in &touched_edges[..te_len] {
                let edge = &mut self.nodes[n_id].edges[e_idx];
                recompute_edge_q(edge);
                edge.fully_resolved = edge.expanded && edge.outcomes.iter().all(|o| o.resolved);
            }
            for &n_id in &touched_nodes[..tn_len] {
                let all_edges_resolved = self.nodes[n_id].edges.iter().all(|ed| ed.fully_resolved);
                let n = &mut self.nodes[n_id];
                n.fully_resolved = n.actor_expanded && all_edges_resolved;
                recompute_node_v_mix(n);
            }
        }

        if self.phase == SearchPhase::PreExpand {
            self.init_halving_round();
        } else if self.phase == SearchPhase::Halving {
            let a_len = self.active.len();
            if !self.done[..a_len]
                .iter()
                .zip(self.targets[..a_len].iter())
                .any(|(&d, &t)| d < t)
                || self.spent >= self.sims
            {
                self.finish_halving_round();
            }
        }
    }

    fn build_shop_buy_plan(&self, best_action: usize) -> Vec<usize> {
        if self.root_state.phase != Phase::SoulShop || self.nodes.is_empty() {
            return Vec::new();
        }
        let mut plan = Vec::new();
        let mut cur_node = 0usize;
        let mut cur_action = best_action;
        while let Some(Action::BuySoulOffer(slot)) = Action::from_index(cur_action) {
            plan.push(slot);
            let Some(edge) = self.nodes[cur_node]
                .edges
                .iter()
                .find(|e| e.action == cur_action)
            else {
                break;
            };
            if !edge.expanded || edge.outcomes.len() != 1 {
                break;
            }
            let Some(cid) = edge.outcomes[0].child_node else {
                break;
            };
            let child = &self.nodes[cid];
            if child.state.phase != Phase::SoulShop
                || !child.actor_expanded
                || child.edges.is_empty()
            {
                break;
            }
            let best_idx = best_resolved_edge_idx(child).unwrap_or_else(|| {
                let (_, scores) = improved_policy(child);
                (0..child.edges.len())
                    .max_by(|&a, &b| {
                        scores[a]
                            .total_cmp(&scores[b])
                            .then_with(|| child.edges[a].q.total_cmp(&child.edges[b].q))
                            .then_with(|| {
                                child.edges[a]
                                    .prior_logit
                                    .total_cmp(&child.edges[b].prior_logit)
                            })
                            .then_with(|| child.edges[b].action.cmp(&child.edges[a].action))
                    })
                    .unwrap()
            });
            cur_action = child.edges[best_idx].action;
            cur_node = cid;
        }
        plan
    }

    /// Consumes the completed search and produces the final action, clean `pi_imp`, and candidates.
    pub fn finish(self) -> SearchResult {
        debug_assert!(self.pending_jobs.is_empty());
        if self.nodes.is_empty() || self.nodes[0].edges.is_empty() {
            let root_eval = if matches!(self.root_state.phase, Phase::Terminal { cleared: true }) {
                Val5 {
                    c: 1.0,
                    n: 1.0,
                    r: INV_MAX_ROUNDS,
                    w: 1.0,
                    m: 0.0,
                }
            } else {
                self.nodes.first().map_or(Val5::ZERO, |n| n.v_init_vec)
            };
            return SearchResult {
                action: 0,
                pi_imp: [0.0; NUM_ACTIONS],
                root_lp: self.root_lp,
                root_eval,
                candidates: Vec::new(),
                shop_buy_plan: Vec::new(),
                is_choice: false,
            };
        }

        let root = &self.nodes[0];
        let (imp_pi_cls, scores) = improved_policy(root);
        let resolved_best = best_resolved_edge_idx(root);
        let pi_cls = if let Some(best_res) = resolved_best {
            resolved_policy(root, best_res)
        } else {
            imp_pi_cls
        };
        let is_choice = root.edges.len() > 1;

        let mut pi_imp = [0.0f32; NUM_ACTIONS];
        for (i, e) in root.edges.iter().enumerate() {
            let share = pi_cls[i] / (e.members_len.max(1) as f32);
            for &m in &e.members[..e.members_len as usize] {
                pi_imp[m] = share;
            }
        }

        let best_idx = if !is_choice {
            0
        } else if !self.has_gumbel
            && let Some(best_res) = resolved_best
        {
            best_res
        } else {
            let pool: Vec<usize> = if self.active.is_empty() {
                (0..root.edges.len()).collect()
            } else {
                self.active.clone()
            };
            pool.into_iter()
                .max_by(|&a, &b| {
                    let sa = root.edges[a].gumbel + scores[a];
                    let sb = root.edges[b].gumbel + scores[b];
                    sa.total_cmp(&sb)
                        .then_with(|| root.edges[a].q.total_cmp(&root.edges[b].q))
                        .then_with(|| {
                            root.edges[a]
                                .prior_logit
                                .total_cmp(&root.edges[b].prior_logit)
                        })
                        .then_with(|| root.edges[b].action.cmp(&root.edges[a].action))
                })
                .unwrap_or(0)
        };

        let best_action = root.edges[best_idx].action;
        let shop_buy_plan = self.build_shop_buy_plan(best_action);

        let mut candidates: Vec<ActionCandidate> = root
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| ActionCandidate {
                action: e.action,
                equiv_mask: e.equiv_mask,
                prior: e.prior,
                prob: pi_cls[i],
                q_vec: if e.visits > 0 {
                    e.q_vec
                } else {
                    root.v_mix_vec
                },
                visits: e.visits,
            })
            .collect();
        candidates.sort_by(|a, b| {
            (b.action == best_action)
                .cmp(&(a.action == best_action))
                .then_with(|| b.prob.total_cmp(&a.prob))
                .then_with(|| b.q_vec.utility().total_cmp(&a.q_vec.utility()))
                .then_with(|| b.prior.total_cmp(&a.prior))
                .then_with(|| a.action.cmp(&b.action))
        });

        let root_eval = if root.edges[best_idx].visits > 0 {
            root.edges[best_idx].q_vec
        } else {
            root.v_mix_vec
        };

        SearchResult {
            action: best_action,
            pi_imp,
            root_lp: self.root_lp,
            root_eval,
            candidates,
            shop_buy_plan,
            is_choice,
        }
    }
}

/// Runs a complete pure-tree `Gumbel-CBMCTS` search with custom batched critic/actor callbacks.
pub fn run_search_with<FC, FA>(
    data: &GameData,
    state: &ChallengeState,
    sims: usize,
    gumbel_rng: Option<&mut Rng>,
    mut eval_critic: FC,
    mut eval_actor: FA,
) -> SearchResult
where
    FC: FnMut(&[f32], usize, &mut [Val5]),
    FA: FnMut(&[f32], &[bool], usize, &mut [f32]),
{
    let mut tree = TreeSearch::new(data, state, sims, gumbel_rng);
    let mut batch = WaveBatch::new();
    let mut critic_out = Vec::new();
    let mut actor_out = Vec::new();

    while !tree.is_done() {
        batch.clear();
        tree.prepare_wave(data, &mut batch);
        if tree.is_done() {
            break;
        }
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        critic_out.resize(nc, Val5::ZERO);
        actor_out.resize(na * NUM_ACTIONS, 0.0);
        if nc > 0 {
            eval_critic(batch.critic_obs(), nc, &mut critic_out[..nc]);
        }
        if na > 0 {
            eval_actor(
                batch.actor_obs(),
                batch.actor_masks(),
                na,
                &mut actor_out[..na * NUM_ACTIONS],
            );
        }
        tree.apply_wave(data, &critic_out[..nc], &actor_out[..na * NUM_ACTIONS]);
    }
    tree.finish()
}

/// Runs a complete pure-tree `Gumbel-CBMCTS` search on a pure-Rust [`CpuNet`].
pub fn run_search_cpu(
    data: &GameData,
    net: &CpuNet,
    state: &ChallengeState,
    sims: usize,
    gumbel_rng: Option<&mut Rng>,
) -> SearchResult {
    run_search_with(
        data,
        state,
        sims,
        gumbel_rng,
        |obs, n, out| net.infer_batch_critic_seq(obs, n, out),
        |obs, mask, n, out| net.infer_batch_actor_seq(obs, mask, n, out),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use pukey_sim::BoardBelief;
    use pukey_sim::state::{
        FAM_DOUBLE, HandBuf, HandCard, TRICK_BREAKTHROUGH, TRICK_CHECK, TRICK_COOL_OFF,
        TRICK_DEMONS_BLESSING,
    };

    #[test]
    fn symmetric_equiv_actions_rejects_oob_and_truncated_masks() {
        use crate::symmetric_equiv_actions;
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 1);
        assert!(symmetric_equiv_actions(&st, &[true; NUM_ACTIONS], NUM_ACTIONS).is_empty());
        assert!(symmetric_equiv_actions(&st, &[false; NUM_ACTIONS], 24).is_empty());
        assert!(symmetric_equiv_actions(&st, &[true; 10], 10).is_empty());
        assert_eq!(symmetric_equiv_actions(&st, &[true; 12], 9).len(), 3);
    }

    #[test]
    fn are_slots_symmetric_checks_rule_mult_and_exact_world_counts() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let d80 = data.find_drink_index_by_id(80).unwrap() as u8;
        let water = data.water_idx as u8;

        // Under FAM_DOUBLE, dealt Water (slot_rule_mult=2) is NOT symmetric to HoH override Water (1).
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::SelectGlass;
        st.add_active_fam_rule(FAM_DOUBLE);
        st.glass_intact = [true, true, true];
        st.glass_opened = [true, true, true];
        st.glass_mult = [1, 1, 1];
        st.glass_drinks = [water, water, d10];
        st.belief = BoardBelief::from_dealt([water, d10, d10]);
        st.belief.observe_original_slot(0, water);
        st.belief.set_override(1, water);
        assert!(!are_slots_symmetric(&st, 0, 1));

        // Cyclic 3-world belief {ABC, BCA, CAB} has uniform marginals on all 3 slots,
        // yet is NOT swap-symmetric between slots 0 and 1.
        let mut st_cyc = ChallengeState::new(&data, 2);
        st_cyc.phase = Phase::SelectGlass;
        st_cyc.glass_intact = [true, true, true];
        st_cyc.glass_opened = [false, false, false];
        st_cyc.glass_mult = [1, 1, 1];
        st_cyc.belief = BoardBelief {
            multiset_drinks: [d10, d20, d80],
            // PERMS[0]=[0,1,2], PERMS[3]=[1,2,0], PERMS[4]=[2,0,1]
            valid_mask: (1 << 0) | (1 << 3) | (1 << 4),
            overridden: [None; 3],
        };
        assert!(!are_slots_symmetric(&st_cyc, 0, 1));
        assert!(!are_slots_symmetric(&st_cyc, 1, 2));
        assert!(!are_slots_symmetric(&st_cyc, 0, 2));
    }

    #[test]
    fn zero_info_check_dominance_excludes_certain_boards_and_keeps_uncertain() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let d80 = data.find_drink_index_by_id(80).unwrap() as u8;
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

        let high_check_actor = |_obs: &[f32], mask: &[bool], n: usize, out: &mut [f32]| {
            for row in 0..n {
                let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                o.fill(-1.0e9);
                let mut sum = 0.0f32;
                let mut ws = [0.0f32; NUM_ACTIONS];
                for (i, &ok) in m.iter().enumerate() {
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
                    ws[i] = w;
                    sum += w;
                }
                for (i, &ok) in m.iter().enumerate() {
                    if ok {
                        o[i] = (ws[i] / sum).ln();
                    }
                }
            }
        };
        let const_critic = |_obs: &[f32], n: usize, out: &mut [Val5]| {
            out[..n].fill(Val5 {
                c: 0.80,
                n: 0.50,
                r: 0.40,
                w: 0.90,
                m: 2.0,
            });
        };

        // 1. 1/1/1 board: zero-info Check excluded from effective_action_mask and search pi_imp.
        let st_same = mk_state(
            [d10, d10, d10],
            [false; 3],
            BoardBelief::from_dealt([d10, d10, d10]),
        );
        let mut mask_same = [false; NUM_ACTIONS];
        st_same.legal_action_mask(&data, &mut mask_same);
        assert!(mask_same[Action::UseCheck(0).to_index()]);
        let eff_same = effective_action_mask(&data, &st_same, &mask_same);
        assert!(!eff_same[9] && !eff_same[10] && !eff_same[11]);
        let res_same = run_search_with(&data, &st_same, 16, None, const_critic, high_check_actor);
        assert_eq!(res_same.pi_imp[9..=11], [0.0, 0.0, 0.0]);
        assert!(
            !res_same
                .candidates
                .iter()
                .any(|c| matches!(Action::from_index(c.action), Some(Action::UseCheck(_))))
        );

        // 2. [10, 10, 20] with slot 0 revealed as 20: remaining slots certain 10 -> Check excluded.
        let mut b_det = BoardBelief::from_dealt([d10, d10, d20]);
        b_det.observe_original_slot(0, d20);
        let st_det = mk_state([d20, d10, d10], [true, false, false], b_det);
        let res_det = run_search_with(&data, &st_det, 16, None, const_critic, high_check_actor);
        assert_eq!(res_det.pi_imp[9..=11], [0.0, 0.0, 0.0]);

        // 3. Unopened uncertain [10, 10, 20]: Check kept.
        let st_unc = mk_state(
            [d10, d10, d20],
            [false; 3],
            BoardBelief::from_dealt([d10, d10, d20]),
        );
        let mut mask_unc = [false; NUM_ACTIONS];
        st_unc.legal_action_mask(&data, &mut mask_unc);
        assert!(effective_action_mask(&data, &st_unc, &mask_unc)[9]);

        // 4. HoH override on slot 0 leaves slots 1/2 uncertain -> Check kept.
        let mut b_hoh = BoardBelief::from_dealt([d10, d10, d20]);
        b_hoh.set_override(0, water);
        let st_hoh = mk_state([water, d10, d20], [true, false, false], b_hoh);
        let mut mask_hoh = [false; NUM_ACTIONS];
        st_hoh.legal_action_mask(&data, &mut mask_hoh);
        assert!(effective_action_mask(&data, &st_hoh, &mask_hoh)[10]);

        // 5. Single-turn FAM_LIMIT hand-thinning counterexample.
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
        let mut m_lim = [false; NUM_ACTIONS];
        st_lim.legal_action_mask(&data, &mut m_lim);
        assert!(effective_action_mask(&data, &st_lim, &m_lim)[9]);

        let mut without_check = st_lim.clone();
        without_check.step(&data, Action::UseBreakthrough(0).to_index());
        without_check.step(&data, Action::AcceptFamRule.to_index());
        assert!(without_check.has_active_fam_rule(FAM_LIMIT));
        assert_eq!(without_check.locked_trick_type, Some(TRICK_CHECK as u8));
        without_check.step(&data, Action::AcceptBoard.to_index());
        without_check.step(&data, Action::EndTrickPhase.to_index());
        let res_no = without_check.step(&data, Action::SelectGlass(0).to_index());
        assert!(!res_no.round_cleared);

        let mut with_check = st_lim.clone();
        with_check.step(&data, Action::UseCheck(0).to_index());
        with_check.step(&data, Action::UseBreakthrough(0).to_index());
        with_check.step(&data, Action::AcceptFamRule.to_index());
        assert!(with_check.has_active_fam_rule(FAM_LIMIT));
        assert_eq!(with_check.locked_trick_type, Some(TRICK_BREAKTHROUGH as u8));
        with_check.step(&data, Action::AcceptBoard.to_index());
        let res_yes = with_check.step(&data, Action::UseBreakthrough(0).to_index());
        assert!(res_yes.round_cleared);

        // 6. Multi-turn FAM_LIMIT hand-thinning counterexample.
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
        let mut m_lim2 = [false; NUM_ACTIONS];
        st_lim2.legal_action_mask(&data, &mut m_lim2);
        assert!(effective_action_mask(&data, &st_lim2, &m_lim2)[9]);

        let mut no_burn = st_lim2.clone();
        no_burn.step(&data, Action::UseBreakthrough(0).to_index());
        no_burn.step(&data, Action::AcceptBoard.to_index());
        for s in 0..3 {
            no_burn.step(&data, Action::UseCheck(s).to_index());
        }
        no_burn.step(&data, Action::UseBreakthrough(0).to_index());
        no_burn.step(&data, Action::AcceptFamRule.to_index());
        no_burn.step(&data, Action::AcceptBoard.to_index());
        no_burn.step(&data, Action::EndTrickPhase.to_index());
        assert!(
            !no_burn
                .step(&data, Action::SelectGlass(0).to_index())
                .round_cleared
        );

        let mut burn_one = st_lim2.clone();
        burn_one.step(&data, Action::UseCheck(0).to_index());
        burn_one.step(&data, Action::UseBreakthrough(0).to_index());
        burn_one.step(&data, Action::AcceptBoard.to_index());
        for s in 0..3 {
            burn_one.step(&data, Action::UseCheck(s).to_index());
        }
        burn_one.step(&data, Action::UseBreakthrough(0).to_index());
        burn_one.step(&data, Action::AcceptFamRule.to_index());
        burn_one.step(&data, Action::AcceptBoard.to_index());
        assert!(
            burn_one
                .step(&data, Action::UseBreakthrough(0).to_index())
                .round_cleared
        );
    }

    #[test]
    fn mctx_v_mix_uses_raw_priors_not_improved_policy() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 1);
        let mk_edge = |action: usize, prior: f32, q: f32, visits: u32| GEdge {
            action,
            members: [action, 0, 0],
            members_len: 1,
            equiv_mask: 0,
            prior,
            prior_logit: prior.ln(),
            gumbel: 0.0,
            expanded: true,
            expanding_in_wave: false,
            fully_resolved: false,
            q_vec: Val5 {
                c: q,
                n: 0.0,
                r: 0.0,
                w: 0.0,
                m: 0.0,
            },
            q,
            visits,
            in_flight: 0,
            outcomes: Vec::new(),
        };
        let mut node = GNode {
            state: st,
            v_init_vec: Val5::ZERO,
            v_mix_vec: Val5::ZERO,
            actor_expanded: true,
            actor_expanding_in_wave: false,
            fully_resolved: false,
            total_visits: 2,
            in_flight: 0,
            edges: vec![mk_edge(0, 0.5, 0.0, 1), mk_edge(1, 0.5, 3.0, 1)],
        };
        recompute_node_v_mix(&mut node);
        assert!(
            (node.v_mix_vec.c - 1.0).abs() < 1e-6,
            "expected Mctx v_mix=1.0, got {}",
            node.v_mix_vec.c
        );
    }

    #[test]
    fn chance_selection_renormalizes_over_continuing_outcomes_only() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 1);
        let mk_node = || GNode {
            state: st.clone(),
            v_init_vec: Val5::ZERO,
            v_mix_vec: Val5::ZERO,
            actor_expanded: true,
            actor_expanding_in_wave: false,
            fully_resolved: false,
            total_visits: 0,
            in_flight: 0,
            edges: Vec::new(),
        };
        let nodes = vec![mk_node(), mk_node(), mk_node()];
        let mut edge = GEdge {
            action: 0,
            members: [0, 0, 0],
            members_len: 1,
            equiv_mask: 0,
            prior: 1.0,
            prior_logit: 0.0,
            gumbel: 0.0,
            expanded: true,
            expanding_in_wave: false,
            fully_resolved: false,
            q_vec: Val5::ZERO,
            q: 0.0,
            visits: 0,
            in_flight: 0,
            outcomes: vec![
                GOutcome {
                    weight: 0.6,
                    weight_lo: 0.0,
                    toast_d: 0.0,
                    kind: OutcomeKind::Fixed,
                    child_node: None,
                    val: Val5::ZERO,
                    visits: 0,
                    in_flight: 0,
                    resolved: true,
                },
                GOutcome {
                    weight: 0.3,
                    weight_lo: 0.0,
                    toast_d: 0.0,
                    kind: OutcomeKind::Continuing,
                    child_node: Some(1),
                    val: Val5 {
                        c: 1.0,
                        n: 0.0,
                        r: 0.0,
                        w: 0.0,
                        m: 0.0,
                    },
                    visits: 0,
                    in_flight: 0,
                    resolved: false,
                },
                GOutcome {
                    weight: 0.1,
                    weight_lo: 0.0,
                    toast_d: 0.0,
                    kind: OutcomeKind::Continuing,
                    child_node: Some(2),
                    val: Val5::ZERO,
                    visits: 0,
                    in_flight: 0,
                    resolved: false,
                },
            ],
        };
        let mut c1 = 0usize;
        let mut c2 = 0usize;
        for _ in 0..400 {
            let idx = select_chance_outcome(&nodes, &edge).unwrap();
            edge.outcomes[idx].visits += 1;
            if idx == 1 {
                c1 += 1;
            } else if idx == 2 {
                c2 += 1;
            } else {
                panic!("fixed outcome must not be selected");
            }
        }
        assert!(
            (295..=305).contains(&c1) && (95..=105).contains(&c2),
            "expected ~300/100 (75%/25%), got {c1}/{c2}"
        );
        recompute_edge_q(&mut edge);
        // Original unrenormalized probabilities must be used for Q backup: 0.3 * 1.0 = 0.3.
        assert!((edge.q_vec.c - 0.3).abs() < 1e-6);
    }

    #[test]
    fn budget_strictly_bounded_and_consecutive_rerolls_differ() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 701);
        st.phase = Phase::BoardReroll;
        st.coins = 500;
        st.free_changes_left = 0;
        st.reroll_count = 0;
        let crn = st.root_crn_seed();
        let b1 = expand_chance_outcomes(&data, &st, Action::RerollBoard.to_index(), crn, 1);
        let mut st2 = st.clone();
        st2.coins = 400;
        st2.reroll_count = 1;
        let b2 = expand_chance_outcomes(&data, &st2, Action::RerollBoard.to_index(), crn, 2);
        let drinks1: Vec<[u8; 3]> = b1.iter().map(|(_, _, s)| s.glass_drinks).collect();
        let drinks2: Vec<[u8; 3]> = b2.iter().map(|(_, _, s)| s.glass_drinks).collect();
        assert_ne!(
            drinks1, drinks2,
            "consecutive rerolls must not repeat identical CRN samples"
        );

        // Exact budget test on sims < ROOT_TOP_K (TrickPhase with many legal cards).
        let mut st_tr = ChallengeState::new(&data, 702);
        st_tr.phase = Phase::TrickPhase;
        st_tr.player_alcohol = 50;
        st_tr.player_alcohol_max = 100;
        st_tr.glass_intact = [true; 3];
        st_tr.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        let mut tree = TreeSearch::new(&data, &st_tr, 3, None);
        let mut batch = WaveBatch::new();
        while !tree.is_done() {
            batch.clear();
            tree.prepare_wave(&data, &mut batch);
            if tree.is_done() {
                break;
            }
            let nc = batch.critic_rows();
            let na = batch.actor_rows();
            let c_out = vec![
                Val5 {
                    c: 0.5,
                    n: 0.3,
                    r: 0.2,
                    w: 0.6,
                    m: 1.5,
                };
                nc
            ];
            let a_out = vec![0.0f32; na * NUM_ACTIONS];
            tree.apply_wave(&data, &c_out, &a_out);
        }
        assert!(tree.spent <= 3, "tree spent {} > sims 3", tree.spent);
        assert_eq!(tree.nodes[0].in_flight, 0);
        let res = tree.finish();
        let sum_pi: f32 = res.pi_imp.iter().sum();
        assert!((sum_pi - 1.0).abs() < 1e-5, "sum_pi={sum_pi}");
    }

    #[test]
    fn val5_backups_cover_lethal_nonfatal_win_r99_draw_and_trip_death() {
        let data = GameData::load_default().unwrap();
        let water = data.water_idx as u8;
        let hell = data.hellspirytus_idx as u8;

        // 1. Safe Water vs lethal Hell at lp=0 -> picks Water (0).
        let mut st_lethal = ChallengeState::new(&data, 801);
        st_lethal.phase = Phase::SelectGlass;
        st_lethal.lp = 0;
        st_lethal.max_lp = 1;
        st_lethal.player_alcohol = 10;
        st_lethal.player_alcohol_max = 12;
        st_lethal.glass_drinks = [water, hell, hell];
        st_lethal.glass_intact = [true; 3];
        st_lethal.glass_opened = [true; 3];
        st_lethal.glass_mult = [1; 3];
        st_lethal.belief = BoardBelief::from_dealt([water, hell, hell]);
        st_lethal.belief.observe_original_slot(0, water);
        st_lethal.belief.observe_original_slot(1, hell);
        let res = run_search_with(
            &data,
            &st_lethal,
            16,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.7,
                    n: 0.5,
                    r: 0.4,
                    w: 0.8,
                    m: 1.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if m[24] {
                        o[24] = -5.0;
                    }
                    if m[25] {
                        o[25] = 0.0;
                    }
                    if m[26] {
                        o[26] = 0.0;
                    }
                }
            },
        );
        assert_eq!(res.action, Action::SelectGlass(0).to_index());

        // 2. Round 99 clear after prior bust still evaluates to (1, 1, 1, d=1).
        let mut st_r99 = ChallengeState::new(&data, 802);
        st_r99.round = 99;
        st_r99.total_busts = 2;
        st_r99.phase = Phase::SelectGlass;
        st_r99.player_alcohol = 0;
        st_r99.player_alcohol_max = 100;
        st_r99.fam_alcohol = st_r99.fam_alcohol_max;
        st_r99.glass_drinks = [water, hell, hell];
        st_r99.glass_intact = [true, true, true];
        st_r99.glass_opened = [true, true, true];
        st_r99.glass_mult = [1, 1, 1];
        st_r99.belief = BoardBelief::from_dealt([water, hell, hell]);
        st_r99.belief.observe_original_slot(0, water);
        st_r99.belief.observe_original_slot(1, hell);
        let res_r99 = run_search_with(
            &data,
            &st_r99,
            16,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in m.iter().enumerate() {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert!((res_r99.root_eval.c - 1.0).abs() < 1e-6);
        assert!((res_r99.root_eval.n - 1.0).abs() < 1e-6);
        assert!((res_r99.root_eval.r - INV_MAX_ROUNDS).abs() < 1e-6);
        assert!((res_r99.root_eval.w - 1.0).abs() < 1e-6);
        assert!((res_r99.root_eval.m - 1.0).abs() < 1e-6);

        // 3. Continuing backup formula: Draw rematch adds d * child.w to m.
        let drawn = backup_continuing_val(
            Val5 {
                c: 0.8,
                n: 0.5,
                r: 0.4,
                w: 0.6,
                m: 1.2,
            },
            1.0,
        );
        assert!((drawn.m - 1.8).abs() < 1e-6);

        // 4. Lose-Shop TripDeath exit splits exactly once (p_td=0.5 => c = 0.5 * 0.8 = 0.4).
        let mut td_data = data.clone();
        td_data.trip_death_chance = 0.5;
        let mut st_shop = ChallengeState::new(&td_data, 803);
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = true;
        st_shop.trip_death_pending = true;
        st_shop.shop_searches_left = 1;
        st_shop.shop_offers = [None, None, None];
        let res_td = run_search_with(
            &td_data,
            &st_shop,
            8,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.8,
                    n: 0.0,
                    r: 0.4,
                    w: 0.6,
                    m: 1.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .iter()
                        .enumerate()
                    {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert!(
            (res_td.root_eval.c - 0.4).abs() < 1e-6,
            "expected single TripDeath discount 0.4, got {}",
            res_td.root_eval.c
        );
    }

    #[test]
    fn wave_batch_dedup_distinguishes_masked_board_reroll_at_clamped_cost() {
        let data = GameData::load_default().unwrap();
        let mut st_can = ChallengeState::new(&data, 901);
        st_can.round = 96;
        st_can.phase = Phase::BoardReroll;
        st_can.coins = 800;
        st_can.free_changes_left = 0;
        st_can.reroll_count = 3; // 60 * 3 * 4 = 720 (clamped at 600 in obs)
        st_can.add_active_fam_rule(pukey_sim::state::FAM_TRIPLE);

        let mut st_cant = st_can.clone();
        st_cant.reroll_count = 4; // 60 * 3 * 5 = 900 (also clamped at 600 in obs)

        let mut obs1 = [0.0f32; OBS_DIM];
        let mut obs2 = [0.0f32; OBS_DIM];
        let mut mask1 = [false; NUM_ACTIONS];
        let mut mask2 = [false; NUM_ACTIONS];
        st_can.write_obs(&data, &mut obs1);
        st_cant.write_obs(&data, &mut obs2);
        st_can.legal_action_mask(&data, &mut mask1);
        st_cant.legal_action_mask(&data, &mut mask2);
        assert_eq!(obs1.map(f32::to_bits), obs2.map(f32::to_bits));
        assert!(mask1[Action::RerollBoard.to_index()]);
        assert!(!mask2[Action::RerollBoard.to_index()]);

        let mut batch = WaveBatch::new();
        assert_eq!(batch.push_critic(&obs1), batch.push_critic(&obs2));
        assert_eq!(batch.critic_rows(), 1);
        let a1 = batch.push_actor(&obs1, &mask1);
        let a2 = batch.push_actor(&obs2, &mask2);
        assert_ne!(
            a1, a2,
            "actor dedup must distinguish mask even when obs bits match"
        );
        assert_eq!(batch.actor_rows(), 2);
    }

    #[test]
    fn gumbel_rng_explores_and_pi_imp_stays_valid_and_clean() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 902);
        st.phase = Phase::BoardReroll;
        st.coins = 500;
        st.free_changes_left = 0;
        st.reroll_count = 0;
        let mut seen = [false; 2];
        for seed in 1..40u64 {
            let mut rng = Rng::new(seed);
            let res = run_search_with(
                &data,
                &st,
                2,
                Some(&mut rng),
                |_obs, n, out| {
                    out[..n].fill(Val5 {
                        c: 0.5,
                        n: 0.4,
                        r: 0.3,
                        w: 0.6,
                        m: 1.0,
                    });
                },
                |_obs, mask, n, out| {
                    for row in 0..n {
                        let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        o.fill(-1.0e9);
                        for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                            .iter()
                            .enumerate()
                        {
                            if ok {
                                o[i] = 0.0;
                            }
                        }
                    }
                },
            );
            assert!(res.action < 2);
            seen[res.action] = true;
            let sum: f32 = res.pi_imp.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            assert!(
                (res.pi_imp[0] - 0.5).abs() < 1e-5,
                "clean pi_imp must ignore gumbel noise"
            );
        }
        assert!(
            seen[0] && seen[1],
            "expected gumbel noise to explore both actions at sims=2"
        );

        let mut seen8 = [false; 2];
        for seed in 1..40u64 {
            let mut rng = Rng::new(seed);
            let res = run_search_with(
                &data,
                &st,
                8,
                Some(&mut rng),
                |_obs, n, out| {
                    out[..n].fill(Val5 {
                        c: 0.5,
                        n: 0.4,
                        r: 0.3,
                        w: 0.6,
                        m: 1.0,
                    });
                },
                |_obs, mask, n, out| {
                    for row in 0..n {
                        let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        o.fill(-1.0e9);
                        for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                            .iter()
                            .enumerate()
                        {
                            if ok {
                                o[i] = 0.0;
                            }
                        }
                    }
                },
            );
            assert!(res.action < 2);
            seen8[res.action] = true;
            let sum: f32 = res.pi_imp.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            assert!(res.pi_imp.iter().all(|&p| p >= 0.0 && p.is_finite()));
        }
        assert!(
            seen8[0] && seen8[1],
            "expected gumbel noise to explore both actions at sims=8"
        );
    }

    #[test]
    fn soul_shop_buy_plan_matches_expanded_chain() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 903);
        st.phase = Phase::SoulShop;
        st.shop_is_lose = false;
        st.shop_searches_left = 2;
        st.coins = 999;
        let s0 = (0..data.souls.len())
            .find(|&i| data.souls[i].required_coin > 0 && data.souls[i].required_coin <= 200)
            .unwrap();
        let s1 = (0..data.souls.len())
            .find(|&i| {
                i != s0 && data.souls[i].required_coin > 0 && data.souls[i].required_coin <= 200
            })
            .unwrap();
        st.shop_offers = [Some(s0), Some(s1), None];
        let res = run_search_with(
            &data,
            &st,
            16,
            None,
            |obs, n, out| {
                for row in 0..n {
                    let coins = obs[row * OBS_DIM + 25];
                    // Favor spending coins on offers so buying both beats leaving.
                    let c = (1.0 - coins).clamp(0.1, 0.9);
                    out[row] = Val5 {
                        c,
                        n: c * 0.5,
                        r: 0.3,
                        w: 0.7,
                        m: 1.0,
                    };
                }
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .iter()
                        .enumerate()
                    {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert_eq!(
            res.shop_buy_plan.len(),
            2,
            "expected 2-step buy plan, got {:?}",
            res.shop_buy_plan
        );
        assert!(res.shop_buy_plan.contains(&0) && res.shop_buy_plan.contains(&1));
        assert_eq!(
            Action::from_index(res.action),
            Some(Action::BuySoulOffer(res.shop_buy_plan[0]))
        );
    }

    #[test]
    fn fixed_outcome_only_wave_still_applies_and_drains_pending_jobs() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 999);
        st.round = 99;
        st.phase = Phase::SelectGlass;
        st.lp = 0;
        st.max_lp = 0;
        st.player_alcohol = 14;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.hand.clear();
        let hell = data.hellspirytus_idx as u8;
        st.glass_drinks = [hell, hell, hell];
        st.glass_mult = [1, 2, 3];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.belief = BoardBelief::from_dealt([hell, hell, hell]);
        st.belief.observe_original_slot(0, hell);
        st.belief.observe_original_slot(1, hell);

        let mut critic_calls = 0usize;
        let res = run_search_with(
            &data,
            &st,
            4,
            None,
            |_obs, n, out| {
                critic_calls += n;
                out.fill(Val5 {
                    c: 0.5,
                    n: 0.25,
                    r: 0.3,
                    w: 0.5,
                    m: 2.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .iter()
                        .enumerate()
                    {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert_eq!(
            critic_calls, 1,
            "only root InitRoot should invoke critic when PreExpand emits Fixed-only outcomes"
        );
        assert_eq!(res.root_eval, Val5::ZERO);
        assert_eq!(res.candidates.len(), 3);
        assert!(res.candidates.iter().all(|c| c.visits >= 1));
        let pi_sum: f32 = res.pi_imp.iter().sum();
        assert!((pi_sum - 1.0).abs() < 1e-5, "pi_imp sum={pi_sum}");
    }

    #[test]
    fn resolved_subtree_backup_ignores_stale_v_init_for_forced_loss_and_forced_win() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;

        // 1. Forced Double-Fist loss at R1 with optimistic critic V=(0.8,0.6,0.9,1.0) -> exact ZERO.
        let mut st_loss = ChallengeState::new(&data, 1);
        st_loss.round = 1;
        st_loss.phase = Phase::SelectGlass;
        st_loss.player_alcohol = 14;
        st_loss.player_alcohol_max = 15;
        st_loss.lp = 0;
        st_loss.max_lp = 0;
        st_loss.fam_alcohol = 0;
        st_loss.fam_alcohol_max = 9;
        st_loss.double_fist_remaining = 2;
        st_loss.double_fist_proc_pct = 0;
        st_loss.first_player_pick = None;
        st_loss.glass_drinks = [d10, d10, d20];
        st_loss.glass_intact = [true; 3];
        st_loss.glass_opened = [true; 3];
        st_loss.glass_mult = [1; 3];
        st_loss.belief = BoardBelief::from_dealt([d10, d10, d20]);
        st_loss.belief.observe_original_slot(0, d10);
        st_loss.belief.observe_original_slot(1, d10);

        let loss_res = run_search_with(
            &data,
            &st_loss,
            32,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.8,
                    n: 0.6,
                    r: 0.5,
                    w: 0.9,
                    m: 1.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .iter()
                        .enumerate()
                    {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert_eq!(loss_res.root_eval, Val5::ZERO);

        // 2. Forced R99 Double-Fist win with pessimistic critic V=(0.1,0.05,0.1,5.0) -> exact WIN.
        let mut st_win = st_loss;
        st_win.round = 99;
        st_win.player_alcohol = 0;
        st_win.player_alcohol_max = 100;
        st_win.fam_alcohol = 9;
        st_win.fam_alcohol_max = 10;
        let win_res = run_search_with(
            &data,
            &st_win,
            32,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.1,
                    n: 0.05,
                    r: 0.05,
                    w: 0.1,
                    m: 5.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .iter()
                        .enumerate()
                    {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert_eq!(
            win_res.root_eval,
            Val5 {
                c: 1.0,
                n: 1.0,
                r: INV_MAX_ROUNDS,
                w: 1.0,
                m: 1.0,
            }
        );
    }

    #[test]
    fn sims_one_trick_phase_preserves_top_prior_action() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 1);
        st.round = 1;
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 14;
        st.player_alcohol_max = 15;
        st.lp = 0;
        st.max_lp = 0;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 9;
        st.glass_drinks = [d10, d10, d10];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.glass_mult = [1; 3];
        st.belief = BoardBelief::from_dealt([d10, d10, d10]);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_COOL_OFF as u8),
            remain_turns: -1,
            sealed: false,
        }]);

        let cool_act = Action::UseCoolOff.to_index();
        let end_act = Action::EndTrickPhase.to_index();
        let res = run_search_with(
            &data,
            &st,
            1,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, _mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    o[cool_act] = 0.99f32.ln();
                    o[end_act] = 0.01f32.ln();
                }
            },
        );
        assert_eq!(res.action, cool_act);
    }

    #[test]
    fn halving_uses_full_budget_on_small_sims_and_resolved_arm_reallocation() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let hell = data.hellspirytus_idx as u8;

        // Case 1: sims=4, 3 non-terminal classes -> spends all 4 sims (not 3).
        let mut st4 = ChallengeState::new(&data, 1);
        st4.phase = Phase::SelectGlass;
        st4.player_alcohol = 0;
        st4.player_alcohol_max = 100;
        st4.fam_alcohol = 0;
        st4.fam_alcohol_max = 100;
        st4.glass_drinks = [d10, d10, d10];
        st4.glass_intact = [true; 3];
        st4.glass_opened = [true; 3];
        st4.glass_mult = [1, 2, 3];
        st4.belief = BoardBelief::from_dealt([d10, d10, d10]);
        let mut tree4 = TreeSearch::new(&data, &st4, 4, None);
        let mut batch = WaveBatch::new();
        while !tree4.is_done() {
            batch.clear();
            tree4.prepare_wave(&data, &mut batch);
            if tree4.is_done() {
                break;
            }
            let c_out = vec![
                Val5 {
                    c: 0.5,
                    n: 0.3,
                    r: 0.2,
                    w: 0.6,
                    m: 1.5,
                };
                batch.critic_rows()
            ];
            let a_out = vec![0.0f32; batch.actor_rows() * NUM_ACTIONS];
            tree4.apply_wave(&data, &c_out, &a_out);
        }
        assert_eq!(tree4.spent, 4, "expected full budget 4 spent");

        // Case 2: sims=32, 1 lethal resolved arm + 1 unresolved arm -> reallocates past 17 sims.
        let mut st32 = ChallengeState::new(&data, 2);
        st32.phase = Phase::SelectGlass;
        st32.round = 99;
        st32.lp = 0;
        st32.max_lp = 0;
        st32.player_alcohol = 12;
        st32.player_alcohol_max = 15;
        st32.fam_alcohol = 0;
        st32.fam_alcohol_max = 100;
        st32.glass_drinks = [hell, d10, d10];
        st32.glass_intact = [true; 3];
        st32.glass_opened = [true; 3];
        st32.glass_mult = [1, 1, 1];
        st32.belief = BoardBelief::from_dealt([hell, d10, d10]);
        st32.belief.observe_original_slot(0, hell);
        let mut tree32 = TreeSearch::new(&data, &st32, 32, None);
        while !tree32.is_done() {
            batch.clear();
            tree32.prepare_wave(&data, &mut batch);
            if tree32.is_done() {
                break;
            }
            let c_out = vec![
                Val5 {
                    c: 0.5,
                    n: 0.3,
                    r: 0.2,
                    w: 0.6,
                    m: 1.5,
                };
                batch.critic_rows()
            ];
            let a_out = vec![0.0f32; batch.actor_rows() * NUM_ACTIONS];
            tree32.apply_wave(&data, &c_out, &a_out);
        }
        assert!(
            tree32.spent > 17,
            "expected resolved arm budget reallocated to unresolved arm, got spent={}",
            tree32.spent
        );
    }

    #[test]
    fn terminal_states_do_not_panic_in_tree_search() {
        let data = GameData::load_default().unwrap();
        for cleared in [false, true] {
            let mut st = ChallengeState::new(&data, 1);
            st.phase = Phase::Terminal { cleared };
            let tree = TreeSearch::new(&data, &st, 32, None);
            assert!(tree.is_done());
            let res = tree.finish();
            assert!(!res.is_choice);
            let expected = if cleared {
                Val5 {
                    c: 1.0,
                    n: 1.0,
                    r: INV_MAX_ROUNDS,
                    w: 1.0,
                    m: 0.0,
                }
            } else {
                Val5::ZERO
            };
            assert_eq!(res.root_eval, expected);
        }
    }

    #[test]
    fn resolved_mixed_win_loss_root_matches_backup_across_consecutive_searches() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;

        let mut st = ChallengeState::new(&data, 1);
        st.round = 99;
        st.player_level = 20;
        st.player_alcohol = 31;
        st.player_alcohol_max = 34;
        st.lp = 0;
        st.max_lp = 3;
        st.total_busts = 3;
        st.fam_alcohol = 384;
        st.fam_alcohol_max = 387;
        st.active_fam_rules = 0;
        st.glass_drinks = [d10, d10, d20];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.glass_mult = [1; 3];
        st.belief = BoardBelief::from_dealt([d10, d10, d20]);
        st.belief.observe_original_slot(0, d10);
        st.belief.observe_original_slot(1, d10);
        st.phase = Phase::SelectGlass;
        st.double_fist_remaining = 2;
        st.double_fist_proc_pct = 0;
        st.first_player_pick = None;

        let eval_actor = |_obs: &[f32], mask: &[bool], n: usize, out: &mut [f32]| {
            for row in 0..n {
                let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                o.fill(-1.0e9);
                if m[24] && m[25] && m[26] {
                    o[24] = 0.0;
                    o[25] = 0.0;
                    o[26] = 0.0;
                } else if m[26] && (m[24] || m[25]) {
                    let safe = if m[24] { 24 } else { 25 };
                    o[safe] = 0.001f32.ln();
                    o[26] = 0.999f32.ln();
                } else {
                    for (i, &ok) in m.iter().enumerate() {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            }
        };

        let win_val = Val5 {
            c: 1.0,
            n: 1.0,
            r: INV_MAX_ROUNDS,
            w: 1.0,
            m: 1.0,
        };
        let res1 = run_search_with(
            &data,
            &st,
            32,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            eval_actor,
        );
        assert_eq!(res1.action, Action::SelectGlass(0).to_index());
        assert_eq!(res1.root_eval, win_val);

        st.step(&data, res1.action);
        let res2 = run_search_with(
            &data,
            &st,
            32,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            eval_actor,
        );
        assert_eq!(res2.action, Action::SelectGlass(1).to_index());
        assert_eq!(res2.root_eval, win_val);
        assert!((res2.pi_imp[Action::SelectGlass(1).to_index()] - 1.0).abs() < 1e-6);
        assert_eq!(res2.pi_imp[Action::SelectGlass(2).to_index()], 0.0);

        st.step(&data, res2.action);
        assert_eq!(st.phase, Phase::Terminal { cleared: true });
    }

    #[test]
    fn sample_gumbel_open_stays_finite_on_max_u64_output() {
        let mut rng = Rng::new(0xaf55f34f046b4dbe);
        let g = sample_gumbel_open(&mut rng);
        assert!(g.is_finite(), "expected finite gumbel sample, got {g}");
    }

    #[test]
    fn resolved_equal_wins_with_different_branch_merge_orders_preserve_tie_and_unit_clear() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let hell = data.hellspirytus_idx as u8;

        let mut st = ChallengeState::new(&data, 1);
        st.round = 99;
        st.player_level = 20;
        st.player_alcohol = 34;
        st.player_alcohol_max = 47;
        st.lp = 1;
        st.max_lp = 3;
        st.total_busts = 2;
        st.fam_alcohol = 386;
        st.fam_alcohol_max = 387;
        st.active_fam_rules = 0;
        st.hand = HandBuf::new();
        st.glass_intact = [true; 3];
        st.glass_mult = [1; 3];
        st.double_fist_remaining = 0;
        st.first_player_pick = None;
        st.bell_of_confusion_active = true;
        st.bell_proc_pct = 90;
        st.phase = Phase::SelectGlass;
        st.glass_drinks = [d10, hell, d20];
        st.glass_opened = [false, true, false];
        st.belief = BoardBelief::from_dealt([d10, d20, d20]);
        st.belief.set_override(1, hell);

        let res = run_search_with(
            &data,
            &st,
            32,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, _mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    o[24] = 0.005f32.ln();
                    o[25] = 0.99f32.ln();
                    o[26] = 0.005f32.ln();
                }
            },
        );
        let win_val = Val5 {
            c: 1.0,
            n: 1.0,
            r: INV_MAX_ROUNDS,
            w: 1.0,
            m: 1.0,
        };
        assert_eq!(res.action, Action::SelectGlass(1).to_index());
        assert_eq!(res.root_eval, win_val);
        assert!(
            (res.pi_imp[25] - 0.99).abs() < 1e-5,
            "pi_1={}",
            res.pi_imp[25]
        );
        assert!(
            (res.pi_imp[24] - 0.005).abs() < 1e-5,
            "pi_0={}",
            res.pi_imp[24]
        );
        assert!(
            (res.pi_imp[26] - 0.005).abs() < 1e-5,
            "pi_2={}",
            res.pi_imp[26]
        );
    }

    #[test]
    fn resolved_all_nan_critic_root_preserves_valid_pi_imp_and_exposes_non_finite_q() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;

        let mut st = ChallengeState::new(&data, 1);
        st.round = 1;
        st.phase = Phase::SelectGlass;
        st.player_alcohol = 0;
        st.player_alcohol_max = 100;
        st.fam_alcohol = 9;
        st.fam_alcohol_max = 10;
        st.active_fam_rules = 0;
        st.hand = HandBuf::new();
        st.glass_drinks = [d10, d10, d10];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.glass_mult = [1, 2, 3];
        st.belief = BoardBelief::from_dealt([d10, d10, d10]);

        let res = run_search_with(
            &data,
            &st,
            3,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: f32::NAN,
                    n: 0.0,
                    r: 0.0,
                    w: 0.0,
                    m: 0.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    for (i, &ok) in mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS]
                        .iter()
                        .enumerate()
                    {
                        if ok {
                            o[i] = 0.0;
                        }
                    }
                }
            },
        );
        assert!(res.is_choice);
        let sum: f32 = res.pi_imp.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "pi_imp sum={sum}");
        assert!(res.pi_imp.iter().all(|&p| p.is_finite() && p >= 0.0));
        assert!(!res.root_eval.is_finite());
    }

    #[test]
    fn resolved_mixed_win_leaves_preserve_exact_tie_across_cheer_group_merge_orders() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d50 = data.find_drink_index_by_id(50).unwrap() as u8;
        let d60 = data.find_drink_index_by_id(60).unwrap() as u8;
        let hell = data.hellspirytus_idx as u8;

        let make_state = |player_alcohol: i32, bell_proc_pct: u8| {
            let mut st = ChallengeState::new(&data, 1);
            st.round = 98;
            st.player_level = 20;
            st.max_lp = 3;
            st.lp = 3;
            st.player_alcohol = player_alcohol;
            st.player_alcohol_max = 34;
            st.fam_alcohol = 356;
            st.fam_alcohol_max = 357;
            st.coins = 100;
            st.round_coin_multiplier = 1.0;
            st.active_fam_rules = 0;
            st.hand = HandBuf::new();
            st.glass_intact = [true; 3];
            st.glass_mult = [1; 3];
            st.double_fist_remaining = 0;
            st.first_player_pick = None;
            st.bell_of_confusion_active = true;
            st.bell_proc_pct = bell_proc_pct;
            st.set_drink_unlocked(d50 as usize);
            st.set_drink_unlocked(d60 as usize);
            st.phase = Phase::SelectGlass;
            st.glass_drinks = [d10, hell, d60];
            st.glass_opened = [false, true, false];
            st.belief = BoardBelief::from_dealt([d10, d50, d60]);
            st.belief.set_override(1, hell);
            st.validate(&data).unwrap();
            st
        };

        let run_case = |st: &ChallengeState,
                        coin_thresh: f32,
                        c_hi: f32,
                        c_lo: f32,
                        priors: [f32; 3],
                        expected_c: f32,
                        expected_slot: usize,
                        label: &str| {
            let expected_q_bits = Val5 {
                c: expected_c,
                n: 0.0,
                r: INV_MAX_ROUNDS,
                w: 1.0,
                m: 1.0,
            }
            .utility()
            .to_bits();
            let res = run_search_with(
                &data,
                st,
                32,
                None,
                |obs, n, out| {
                    for row in 0..n {
                        let coins = obs[row * OBS_DIM + 25] * 999.0;
                        let c = if coins > coin_thresh { c_hi } else { c_lo };
                        out[row] = Val5 {
                            c,
                            n: 0.0,
                            r: 0.0,
                            w: 0.0,
                            m: 0.0,
                        };
                    }
                },
                |_obs, _mask, n, out| {
                    for row in 0..n {
                        let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        o.fill(-1.0e9);
                        o[24] = priors[0].ln();
                        o[25] = priors[1].ln();
                        o[26] = priors[2].ln();
                    }
                },
            );
            assert_eq!(res.candidates.len(), 2, "{label}");
            assert_eq!(
                res.candidates[0].q_vec.c, res.candidates[1].q_vec.c,
                "{label}: c0={} c1={}",
                res.candidates[0].q_vec.c, res.candidates[1].q_vec.c
            );
            assert_eq!(res.candidates[0].q_vec.c, expected_c, "{label}");
            assert_eq!(
                res.candidates[0].q_vec.utility().to_bits(),
                expected_q_bits,
                "{label}"
            );
            assert_eq!(
                res.candidates[0].q_vec.utility().to_bits(),
                res.candidates[1].q_vec.utility().to_bits(),
                "{label}"
            );
            assert_eq!(
                res.action,
                Action::SelectGlass(expected_slot).to_index(),
                "{label}"
            );
            for s in 0..3 {
                assert!(
                    (res.pi_imp[24 + s] - priors[s]).abs() < 1e-5,
                    "{label} pi_{s}={}",
                    res.pi_imp[24 + s]
                );
            }
        };

        // Case 1: Bell 50% (R4-01).
        let st_50 = make_state(10, 50);
        run_case(
            &st_50,
            853.0,
            1.0,
            0.0,
            [0.45, 0.10, 0.45],
            0.5,
            0,
            "bell50_1_0",
        );

        // Case 2: Bell 50% exact f32 midpoint (R6-01 Repro 1).
        run_case(
            &st_50,
            853.0,
            0.65f32,
            0.35f32,
            [0.45, 0.10, 0.45],
            0.5,
            0,
            "bell50_065_035",
        );

        // Case 3: Bell 70% (R5-01).
        let st_70 = make_state(22, 70);
        run_case(
            &st_70,
            877.0,
            0.625,
            0.0625,
            [0.05, 0.90, 0.05],
            0.45625f32,
            1,
            "bell70_0625_00625",
        );

        // Case 4: Bell 90% (R6-01 Repro 2).
        let mut st_90 = make_state(34, 90);
        st_90.player_alcohol_max = 47;
        st_90.persistent_alcohol_max_bonus = 13;
        st_90.lp = 1;
        st_90.total_busts = 2;
        let ice1 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE01").unwrap();
        let ice2 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE02").unwrap();
        st_90.insert_owned_soul(ice1);
        st_90.insert_owned_soul(ice2);
        st_90.validate(&data).unwrap();
        run_case(
            &st_90,
            901.0,
            0.30f32,
            0.15f32,
            [0.45, 0.10, 0.45],
            f32::from_bits(0x3e91_eb86),
            0,
            "bell90_030_015",
        );
    }

    #[test]
    fn fam_change_exact_f64_weights_preserve_root_eval_c_bits() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0]);
        st.pending_fam_base_cost = 100;
        st.validate(&data).unwrap();

        let res = run_search_with(
            &data,
            &st,
            1,
            None,
            |obs, n, out| {
                for (row, dst) in out.iter_mut().enumerate().take(n) {
                    let base = row * OBS_DIM;
                    let c = if obs[base + 139] > 0.5 || obs[base + 141] > 0.5 {
                        0.5f32
                    } else {
                        0.05f32
                    };
                    *dst = Val5 {
                        c,
                        n: 0.0,
                        r: 0.0,
                        w: 0.0,
                        m: 0.0,
                    };
                }
            },
            |_obs, _mask, n, out| {
                for row in 0..n {
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    o[42] = 0.1f32.ln();
                    o[43] = 0.9f32.ln();
                }
            },
        );
        assert_eq!(res.root_eval.c.to_bits(), 0x3e26_6666);

        // R7-03: single-only Fam change preserves raw weights and canonical grouping order so
        // default [1,3,8,19,9], moved ID 3 [1,8,19,9,3], and reversed order all round identically
        // to the exact midpoint tie-to-even 0x3ecccccc.
        let eval_midpoint = |d: &GameData| -> u32 {
            let r = run_search_with(
                d,
                &st,
                1,
                None,
                |obs, n, out| {
                    for (row, dst) in out.iter_mut().enumerate().take(n) {
                        let base = row * OBS_DIM;
                        let c = if obs[base + 139] > 0.5 {
                            0.65f32
                        } else {
                            0.35f32
                        };
                        *dst = Val5 {
                            c,
                            n: 0.0,
                            r: 0.0,
                            w: 0.0,
                            m: 0.0,
                        };
                    }
                },
                |_obs, _mask, n, out| {
                    for row in 0..n {
                        let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        o.fill(-1.0e9);
                        o[42] = 0.1f32.ln();
                        o[43] = 0.9f32.ln();
                    }
                },
            );
            r.root_eval.c.to_bits()
        };
        assert_eq!(eval_midpoint(&data), 0x3ecccccc);

        let mut moved = data.clone();
        let pos_id3 = moved.fam_tables[1]
            .skills
            .iter()
            .position(|s| s.skill_idx == 2)
            .unwrap();
        let id3 = moved.fam_tables[1].skills.remove(pos_id3);
        moved.fam_tables[1].skills.push(id3);
        assert_eq!(eval_midpoint(&moved), 0x3ecccccc);

        let mut reversed = data;
        reversed.fam_tables[1].skills.reverse();
        assert_eq!(eval_midpoint(&reversed), 0x3ecccccc);
    }

    #[test]
    fn fam_change_mixed_and_duplicate_tables_are_permutation_invariant() {
        use pukey_sim::data::{FamComboEntry, FamTableEntry, WeightScaling};

        fn for_each_perm<T>(items: &mut [T], k: usize, f: &mut impl FnMut(&[T])) {
            if k == 1 {
                f(items);
                return;
            }
            for_each_perm(items, k - 1, f);
            for i in 0..k - 1 {
                if k.is_multiple_of(2) {
                    items.swap(i, k - 1);
                } else {
                    items.swap(0, k - 1);
                }
                for_each_perm(items, k - 1, f);
            }
        }

        let eval_c_bits = |d: &GameData,
                           st: &ChallengeState,
                           is_hi: fn(&[f32]) -> bool,
                           hi: f32,
                           lo: f32|
         -> u32 {
            let res = run_search_with(
                d,
                st,
                1,
                None,
                |obs, n, out| {
                    for (row, dst) in out.iter_mut().enumerate().take(n) {
                        let base = row * OBS_DIM;
                        let c = if is_hi(&obs[base..base + OBS_DIM]) {
                            hi
                        } else {
                            lo
                        };
                        *dst = Val5 {
                            c,
                            n: 0.0,
                            r: 0.0,
                            w: 0.0,
                            m: 0.0,
                        };
                    }
                },
                |_obs, _mask, n, out| {
                    for row in 0..n {
                        let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        o.fill(-1.0e9);
                        o[42] = 0.1f32.ln();
                        o[43] = 0.9f32.ln();
                    }
                },
            );
            res.root_eval.c.to_bits()
        };

        // Case A: default Round 28 L2 mixed forced combo across all 120 permutations of the
        // 5 eligible singles [0, 2, 7, 18, 8] -> exact midpoint tie-to-even 0x3eeccccc.
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[7, 0]);
        st.pending_fam_base_cost = 140;
        st.validate(&data).unwrap();

        let is_pair_89_or_13 = |obs: &[f32]| -> bool {
            (obs[146] > 0.5 && obs[147] > 0.5) || (obs[139] > 0.5 && obs[141] > 0.5)
        };
        assert_eq!(
            eval_c_bits(&data, &st, is_pair_89_or_13, 0.5f32, 0.45f32),
            0x3eeccccc
        );

        let elig_indices = [0usize, 2, 7, 18, 8];
        let mut elig_rows: Vec<FamTableEntry> = elig_indices
            .iter()
            .map(|&sk| {
                data.fam_tables[1]
                    .skills
                    .iter()
                    .find(|s| s.skill_idx == sk)
                    .unwrap()
                    .clone()
            })
            .collect();
        let rest_rows: Vec<FamTableEntry> = data.fam_tables[1]
            .skills
            .iter()
            .filter(|s| !elig_indices.contains(&s.skill_idx))
            .cloned()
            .collect();
        let mut perm_count = 0usize;
        let len = elig_rows.len();
        for_each_perm(&mut elig_rows, len, &mut |perm| {
            let mut d = data.clone();
            d.fam_tables[1].skills = perm
                .iter()
                .cloned()
                .chain(rest_rows.iter().cloned())
                .collect();
            assert_eq!(
                eval_c_bits(&d, &st, is_pair_89_or_13, 0.5f32, 0.45f32),
                0x3eeccccc,
                "permutation {perm_count} drifted"
            );
            perm_count += 1;
        });
        assert_eq!(perm_count, 120);

        // Case B: duplicate fixed combo rows [1.0, 2^-53, 2^-53] for [0, 18] + [1.0] for [7, 8]
        // across all 24 permutations. With (0.45, 0.35), faithful f64 division yields 0x3ecccccc;
        // with (0x3f7ffffc, 0x33000000), all 24 yield 0x3efffffd (vs 0x3efffffc when dropping 2^-52).
        let mut dup_rows = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: 2.0f32.powi(-53),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: 2.0f32.powi(-53),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(7),
                skill_b: Some(8),
                random_pair: false,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
        ];
        let is_pair_1_19 = |obs: &[f32]| -> bool { obs[139] > 0.5 && obs[157] > 0.5 };
        let mut dup_count = 0usize;
        let dlen = dup_rows.len();
        for_each_perm(&mut dup_rows, dlen, &mut |perm| {
            let mut d = data.clone();
            d.fam_tables[1].combos = perm.to_vec();
            assert_eq!(
                eval_c_bits(&d, &st, is_pair_1_19, 0.45f32, 0.35f32),
                0x3ecccccc,
                "dup permutation {dup_count} drifted"
            );
            assert_eq!(
                eval_c_bits(
                    &d,
                    &st,
                    is_pair_1_19,
                    f32::from_bits(0x3f7ffffc),
                    f32::from_bits(0x33000000),
                ),
                0x3efffffd,
                "distinguishing dup permutation {dup_count} drifted"
            );
            dup_count += 1;
        });
        assert_eq!(dup_count, 24);
    }

    #[test]
    fn fam_change_nonforced_equal_expectation_critics_match_exact_midpoint() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0]);
        st.pending_fam_base_cost = 100;

        let eval_critic = |alc: i32, critic_b: bool, hi: f32, lo: f32| -> u32 {
            let mut s = st.clone();
            s.fam_alcohol = alc;
            let res = run_search_with(
                &data,
                &s,
                1,
                None,
                |obs, n, out| {
                    for (row, dst) in out.iter_mut().enumerate().take(n) {
                        let base = row * OBS_DIM;
                        let sl = &obs[base..base + OBS_DIM];
                        let active = (139..158).filter(|&i| sl[i] > 0.5).count();
                        let pair_hit =
                            (sl[146] > 0.5 && sl[147] > 0.5) || (sl[139] > 0.5 && sl[141] > 0.5);
                        let single_hit = if critic_b {
                            active == 1 && sl[146] > 0.5
                        } else {
                            active == 1 && (sl[139] > 0.5 || sl[141] > 0.5)
                        };
                        *dst = Val5 {
                            c: if pair_hit || single_hit { hi } else { lo },
                            n: 0.0,
                            r: 0.0,
                            w: 0.0,
                            m: 0.0,
                        };
                    }
                },
                |_obs, _mask, n, out| {
                    for row in 0..n {
                        let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                        o.fill(-1.0e9);
                        o[42] = 0.1f32.ln();
                        o[43] = 0.9f32.ln();
                    }
                },
            );
            res.root_eval.c.to_bits()
        };

        for alc in 1..=93 {
            let a = eval_critic(alc, false, 0.5f32, 0.45f32);
            let b = eval_critic(alc, true, 0.5f32, 0.45f32);
            assert_eq!(a, 0x3eeccccc, "alc={alc} critic A got {a:#x}");
            assert_eq!(b, 0x3eeccccc, "alc={alc} critic B got {b:#x}");
            let ra = eval_critic(
                alc,
                false,
                f32::from_bits(0x3f7ffffc),
                f32::from_bits(0x33000000),
            );
            let rb = eval_critic(
                alc,
                true,
                f32::from_bits(0x3f7ffffc),
                f32::from_bits(0x33000000),
            );
            assert_eq!(ra, 0x3e7ffffe, "alc={alc} R10-01 critic A got {ra:#x}");
            assert_eq!(rb, 0x3e7ffffe, "alc={alc} R10-01 critic B got {rb:#x}");
        }
        for alc in [34, 59] {
            assert_eq!(eval_critic(alc, false, 0.45f32, 0.5f32), 0x3ef9999a);
            assert_eq!(eval_critic(alc, true, 0.45f32, 0.5f32), 0x3ef9999a);
        }
    }
}
