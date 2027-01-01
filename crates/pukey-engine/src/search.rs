use pukey_sim::action::{Action, CardKind, NUM_ACTIONS};
use pukey_sim::obs::OBS_DIM;
use pukey_sim::state::{ChallengeState, FAM_LIMIT, Phase};
use pukey_sim::{GameData, Rng};

use crate::cpu_infer::CpuNet;
use crate::{
    INV_MAX_ROUNDS, Val5, action_family_key, build_action_classes, collect_action_class_members,
    logaddexp_f64, select_clean_class_idx,
};

pub const MIN_SEARCH_SIMS: usize = 25;
pub const DEFAULT_SEARCH_SIMS: usize = 32;

const WAVE_WIDTH: usize = 8;
const MAX_DEPTH: usize = 20;
const SEARCH_BETA: f32 = 50.0;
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
            // Fix depth=0 for shop exit deals so leaving immediately and leaving after buying
            // share the same CRN hand/board roll.
            let crn = event_crn(root_crn, st, 0, TAG_SHOP_DEAL);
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
    fully_expanded: bool,
    exact_terminal: bool,
}

struct GEdge {
    action: usize,
    members: [usize; 3],
    members_len: u8,
    equiv_mask: u8,
    family_key: usize,
    prior: f32,
    log_prior: f32,
    expanded: bool,
    expanding_in_wave: bool,
    fully_expanded: bool,
    exact_terminal: bool,
    q_vec: Val5,
    q: f32,
    visits: u32,
    in_flight: u32,
    outcomes_start: u32,
    outcomes_len: u32,
}

struct GNode {
    state: ChallengeState,
    v_init_vec: Val5,
    v_mix_vec: Val5,
    actor_expanded: bool,
    actor_expanding_in_wave: bool,
    fully_expanded: bool,
    exact_terminal: bool,
    total_visits: u32,
    in_flight: u32,
    edges_start: u32,
    edges_len: u16,
}

struct ShopEdge {
    action: usize,
    child_shop: Option<usize>,
    exits_start: u32,
    exits_len: u32,
}

struct ShopNode {
    state: ChallengeState,
    eff_mask: [bool; NUM_ACTIONS],
    a_idx: Option<usize>,
    edges_start: u32,
    edges_len: u16,
    chosen_q_vec: Val5,
    chosen_exact_terminal: bool,
    chosen_plan: [usize; 3],
    chosen_plan_len: u8,
}

#[inline]
fn node_edges<'a>(node: &GNode, edges: &'a [GEdge]) -> &'a [GEdge] {
    let start = node.edges_start as usize;
    &edges[start..start + node.edges_len as usize]
}

#[inline]
fn edge_outcomes<'a>(edge: &GEdge, outcomes: &'a [GOutcome]) -> &'a [GOutcome] {
    let start = edge.outcomes_start as usize;
    &outcomes[start..start + edge.outcomes_len as usize]
}

#[inline]
fn abs_edge_idx(node: &GNode, rel_e_idx: usize) -> usize {
    node.edges_start as usize + rel_e_idx
}

#[inline]
fn abs_outcome_idx(edge: &GEdge, rel_o_idx: usize) -> usize {
    edge.outcomes_start as usize + rel_o_idx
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
    Eq14,
    ShopPrefix,
    Done,
}

fn build_edges_into(
    data: &GameData,
    st: &ChallengeState,
    legal_mask: &[bool; NUM_ACTIONS],
    lp: &[f32; NUM_ACTIONS],
    edges_out: &mut Vec<GEdge>,
) -> (u32, u16) {
    let start = u32::try_from(edges_out.len()).expect("edge arena overflow");
    let eff_mask = effective_action_mask(data, st, legal_mask);
    let classes = build_action_classes(st, &eff_mask, lp);
    edges_out.reserve(classes.len());
    for c in classes {
        edges_out.push(GEdge {
            action: c.rep,
            members: c.members,
            members_len: c.members_len,
            equiv_mask: c.equiv_mask,
            family_key: c.family_key,
            prior: c.prior,
            log_prior: c.log_prior,
            expanded: false,
            expanding_in_wave: false,
            fully_expanded: false,
            exact_terminal: false,
            q_vec: Val5::ZERO,
            q: 0.0,
            visits: 0,
            in_flight: 0,
            outcomes_start: 0,
            outcomes_len: 0,
        });
    }
    (
        start,
        u16::try_from(edges_out.len() - start as usize).expect("edge count overflow"),
    )
}

fn sample_gumbel_open(rng: &mut Rng) -> f32 {
    let u = ((rng.next_u64() >> 12) as f64 + 0.5) * (1.0 / ((1u64 << 52) as f64));
    (-(-u.ln()).ln()) as f32
}

/// Computes fixed-beta (`SEARCH_BETA = 50.0`) improved policy `(log_pi, pi)` in shifted `f64`
/// log-space. When Q values are all equal or contain any non-finite value, copies `(log_priors,
/// priors)` verbatim so zero re-normalization drift can disagree with `select_greedy_action`.
fn compute_improved_policy_into(
    log_priors: &[f32],
    priors: &[f32],
    q_vals: &[f32],
    visits: &[u32],
    v_mix_u: f32,
    log_pi_out: &mut [f32],
    pi_out: &mut [f32],
) {
    let n = log_priors.len();
    debug_assert!(priors.len() >= n && log_pi_out.len() >= n && pi_out.len() >= n);
    if n == 0 {
        return;
    }
    let mut cq = [0.0f32; NUM_ACTIONS];
    let mut q_max = f32::NEG_INFINITY;
    let mut all_finite = true;
    for i in 0..n {
        let val = if visits[i] > 0 { q_vals[i] } else { v_mix_u };
        if !val.is_finite() {
            all_finite = false;
        }
        cq[i] = val;
        if val > q_max {
            q_max = val;
        }
    }
    let all_equal_q = cq[..n].iter().all(|&v| v == cq[0]);
    if !all_finite || !q_max.is_finite() || all_equal_q {
        log_pi_out[..n].copy_from_slice(log_priors);
        pi_out[..n].copy_from_slice(&priors[..n]);
        return;
    }
    let mut lp_max = f64::NEG_INFINITY;
    for &lp in &log_priors[..n] {
        let lpf = f64::from(lp);
        if lpf.is_finite() && lpf > lp_max {
            lp_max = lpf;
        }
    }
    if !lp_max.is_finite() {
        let u = (1.0f64 / (n as f64)) as f32;
        let u_lp = -(n as f64).ln() as f32;
        log_pi_out[..n].fill(u_lp);
        pi_out[..n].fill(u);
        return;
    }
    let mut scores = [f64::NEG_INFINITY; NUM_ACTIONS];
    let mut score_max = f64::NEG_INFINITY;
    let beta = f64::from(SEARCH_BETA);
    let q_max_f64 = f64::from(q_max);
    for i in 0..n {
        if log_priors[i].is_finite() {
            let s = (f64::from(log_priors[i]) - lp_max) + beta * (f64::from(cq[i]) - q_max_f64);
            scores[i] = s;
            if s.is_finite() && s > score_max {
                score_max = s;
            }
        }
    }
    if !score_max.is_finite() {
        let u = (1.0f64 / (n as f64)) as f32;
        let u_lp = -(n as f64).ln() as f32;
        log_pi_out[..n].fill(u_lp);
        pi_out[..n].fill(u);
        return;
    }
    let mut log_z_rel = f64::NEG_INFINITY;
    for &s in &scores[..n] {
        if s.is_finite() {
            log_z_rel = logaddexp_f64(log_z_rel, s - score_max);
        }
    }
    if log_z_rel.is_finite() {
        for i in 0..n {
            if scores[i].is_finite() {
                let lp = (scores[i] - score_max) - log_z_rel;
                log_pi_out[i] = lp as f32;
                pi_out[i] = lp.exp() as f32;
            } else {
                log_pi_out[i] = f32::NEG_INFINITY;
                pi_out[i] = 0.0;
            }
        }
    } else {
        let u = (1.0f64 / (n as f64)) as f32;
        let u_lp = -(n as f64).ln() as f32;
        log_pi_out[..n].fill(u_lp);
        pi_out[..n].fill(u);
    }
}

/// Computes fixed-beta improved policy `(log_pi, pi)` over all surviving classes at `node`.
fn improved_policy(node: &GNode, all_edges: &[GEdge]) -> ([f32; NUM_ACTIONS], [f32; NUM_ACTIONS]) {
    let edges = node_edges(node, all_edges);
    let n = edges.len();
    debug_assert!(n <= NUM_ACTIONS);
    let mut log_pi = [f32::NEG_INFINITY; NUM_ACTIONS];
    let mut pi = [0.0f32; NUM_ACTIONS];
    if n == 0 {
        return (log_pi, pi);
    }
    let mut log_priors = [f32::NEG_INFINITY; NUM_ACTIONS];
    let mut priors = [0.0f32; NUM_ACTIONS];
    let mut q_vals = [0.0f32; NUM_ACTIONS];
    let mut visits = [0u32; NUM_ACTIONS];
    for (i, e) in edges.iter().enumerate() {
        log_priors[i] = e.log_prior;
        priors[i] = e.prior;
        q_vals[i] = e.q;
        visits[i] = e.visits;
    }
    compute_improved_policy_into(
        &log_priors[..n],
        &priors[..n],
        &q_vals[..n],
        &visits[..n],
        node.v_mix_vec.utility(),
        &mut log_pi[..n],
        &mut pi[..n],
    );
    (log_pi, pi)
}

/// Exact Mctx raw-prior-weighted mixed value over visited actions (never uses `improved_policy`).
fn recompute_node_v_mix(node: &mut GNode, all_edges: &[GEdge]) {
    let mut sum_p = 0.0f64;
    let mut c = 0.0f64;
    let mut n = 0.0f64;
    let mut r = 0.0f64;
    let mut w = 0.0f64;
    let mut m = 0.0f64;
    let mut n_tot = 0u32;
    for e in node_edges(node, all_edges) {
        if e.visits > 0 {
            let p = f64::from(e.prior);
            sum_p += p;
            c += p * f64::from(e.q_vec.c);
            n += p * f64::from(e.q_vec.n);
            r += p * f64::from(e.q_vec.r);
            w += p * f64::from(e.q_vec.w);
            m += p * f64::from(e.q_vec.m);
            n_tot += e.visits;
        }
    }
    let v_init = node.v_init_vec;
    node.v_mix_vec = if n_tot == 0 || sum_p <= 1.0e-12 {
        v_init
    } else {
        let inv_p = 1.0 / sum_p;
        let nf = n_tot as f64;
        let inv = 1.0 / (1.0 + nf);
        Val5 {
            c: ((f64::from(v_init.c) + nf * (c * inv_p)) * inv) as f32,
            n: ((f64::from(v_init.n) + nf * (n * inv_p)) * inv) as f32,
            r: ((f64::from(v_init.r) + nf * (r * inv_p)) * inv) as f32,
            w: ((f64::from(v_init.w) + nf * (w * inv_p)) * inv) as f32,
            m: ((f64::from(v_init.m) + nf * (m * inv_p)) * inv) as f32,
        }
    };
}

/// Returns the best exact-terminal action index iff every leaf under `node` is exact terminal.
/// Critic-evaluated leaves (`WinLeaf`, `BustLeaf`, depth-cutoff `Continuing`) never trigger this.
fn best_exact_terminal_edge_idx(node: &GNode, all_edges: &[GEdge]) -> Option<usize> {
    let edges = node_edges(node, all_edges);
    if !node.exact_terminal
        || edges.is_empty()
        || !edges.iter().all(|e| e.q.is_finite() && e.q_vec.is_finite())
    {
        return None;
    }
    (0..edges.len()).max_by(|&a, &b| {
        edges[a]
            .q
            .total_cmp(&edges[b].q)
            .then_with(|| edges[a].log_prior.total_cmp(&edges[b].log_prior))
            .then_with(|| edges[b].action.cmp(&edges[a].action))
    })
}

/// Optimal tie-set policy over exact-terminal max-Q actions.
/// Copies canonical class priors verbatim when every class ties at `max_q` (no re-normalization),
/// and recomputes priors from `raw_lp` restricted to optimal class members otherwise so large
/// negative raw offsets never lose symmetric-slot multiplicity in `f32` rounding.
#[allow(clippy::too_many_arguments)]
fn exact_terminal_policy_into(
    state: &ChallengeState,
    raw_lp: &[f32; NUM_ACTIONS],
    members: &[([usize; 3], u8)],
    log_priors: &[f32],
    priors: &[f32],
    q_vals: &[f32],
    log_pi_out: &mut [f32],
    pi_out: &mut [f32],
) {
    let n = q_vals.len();
    debug_assert_eq!(members.len(), n);
    debug_assert_eq!(log_priors.len(), n);
    debug_assert_eq!(priors.len(), n);
    if n == 0 {
        return;
    }
    let max_q = q_vals
        .iter()
        .copied()
        .max_by(|a, b| a.total_cmp(b))
        .unwrap();
    if q_vals.iter().all(|&q| q == max_q) {
        log_pi_out[..n].copy_from_slice(&log_priors[..n]);
        pi_out[..n].copy_from_slice(&priors[..n]);
        return;
    }

    let mut opt_mask = [false; NUM_ACTIONS];
    for (i, &q) in q_vals.iter().enumerate() {
        if q == max_q {
            let (ms, ml) = members[i];
            for &m in &ms[..ml as usize] {
                opt_mask[m] = true;
            }
        }
    }
    let opt_classes = build_action_classes(state, &opt_mask, raw_lp);
    log_pi_out[..n].fill(f32::NEG_INFINITY);
    pi_out[..n].fill(0.0);
    let mut opt_iter = opt_classes.into_iter();
    for (i, &q) in q_vals.iter().enumerate() {
        if q == max_q {
            let c = opt_iter
                .next()
                .expect("optimal class count must match max-Q classes");
            debug_assert_eq!(c.members, members[i].0);
            debug_assert_eq!(c.members_len, members[i].1);
            log_pi_out[i] = c.log_prior;
            pi_out[i] = c.prior;
        }
    }
    debug_assert!(opt_iter.next().is_none());
}

/// Returns the value propagated from a child node to its parent during Bellman backup.
/// Propagates exact best action Q only when every leaf in the child subtree is exact terminal.
fn node_backup_val(node: &GNode, all_edges: &[GEdge]) -> Val5 {
    best_exact_terminal_edge_idx(node, all_edges)
        .map_or(node.v_mix_vec, |i| node_edges(node, all_edges)[i].q_vec)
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
    if outcomes.len() == 2
        && outcomes[0].weight_lo == 0.0
        && outcomes[1].weight_lo == 0.0
        && outcomes[0].weight == outcomes[1].weight
    {
        let v1_raw = field(outcomes[1].val);
        if v0_raw.is_finite() && v1_raw.is_finite() {
            let e0 = (v0_raw.to_bits() >> 23) & 0xff;
            let e1 = (v1_raw.to_bits() >> 23) & 0xff;
            let exact_in_f64 =
                v0_raw == 0.0 || v1_raw == 0.0 || (e0 > 0 && e1 > 0 && e0.abs_diff(e1) <= 28);
            if exact_in_f64 {
                let res = (0.5 * (f64::from(v0_raw) + f64::from(v1_raw))) as f32;
                return if res == 0.0 { 0.0 } else { res };
            }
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

fn recompute_edge_q(edge: &mut GEdge, all_outcomes: &[GOutcome]) {
    let outcomes = edge_outcomes(edge, all_outcomes);
    if !edge.expanded || outcomes.is_empty() {
        return;
    }
    let q = Val5 {
        c: weighted_mean_f32(outcomes, |v| v.c),
        n: weighted_mean_f32(outcomes, |v| v.n),
        r: weighted_mean_f32(outcomes, |v| v.r),
        w: weighted_mean_f32(outcomes, |v| v.w),
        m: weighted_mean_f32(outcomes, |v| v.m),
    };
    edge.q_vec = q;
    edge.q = q.utility();
}

/// Interior deterministic Eq. 14 action selection matching `pi_imp`, skipping fully expanded arms.
fn select_interior_edge_eq14(node: &GNode, all_edges: &[GEdge]) -> Option<usize> {
    let (_, pi_imp) = improved_policy(node, all_edges);
    let denom = 1.0 + (node.total_visits + node.in_flight) as f32;
    let mut best_idx: Option<usize> = None;
    let mut best_score = f32::NEG_INFINITY;
    for (i, e) in node_edges(node, all_edges).iter().enumerate() {
        if e.fully_expanded {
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

/// Conditional probability-matching selector restricted strictly to unexpanded continuing outcomes.
fn select_chance_outcome(
    nodes: &[GNode],
    edge: &GEdge,
    all_outcomes: &[GOutcome],
) -> Option<usize> {
    let outcomes = edge_outcomes(edge, all_outcomes);
    let mut w_cont_sum = 0.0f64;
    let mut cont_visits_sum = 0u32;
    for o in outcomes {
        if !o.fully_expanded
            && let Some(cid) = o.child_node
            && !nodes[cid].fully_expanded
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
    for (i, o) in outcomes.iter().enumerate() {
        if o.fully_expanded {
            continue;
        }
        let Some(cid) = o.child_node else {
            continue;
        };
        if nodes[cid].fully_expanded {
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

fn unwind_in_flight(
    nodes: &mut [GNode],
    edges: &mut [GEdge],
    outcomes: &mut [GOutcome],
    path: &[PathStep],
) {
    for &step in path {
        let n = &mut nodes[step.node as usize];
        debug_assert!(n.in_flight > 0);
        n.in_flight -= 1;
        let e_abs = abs_edge_idx(n, step.edge as usize);
        let e = &mut edges[e_abs];
        debug_assert!(e.in_flight > 0);
        e.in_flight -= 1;
        if step.outcome != NO_OUTCOME {
            let o_abs = abs_outcome_idx(e, step.outcome as usize);
            let o = &mut outcomes[o_abs];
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
    pending_states: &mut Vec<ChallengeState>,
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
        pending_states.push(next_st);
        specs.push(OutcomeSpec::NewChild {
            weight,
            weight_lo,
            toast_d,
            c_idx,
            a_idx,
            mask: mask_opt,
        });
    }

    specs
}

#[allow(clippy::too_many_arguments)]
fn materialize_outcomes_into(
    data: &GameData,
    nodes: &mut Vec<GNode>,
    edges: &mut Vec<GEdge>,
    outcomes: &mut Vec<GOutcome>,
    st_drain: &mut std::vec::Drain<'_, ChallengeState>,
    specs: Vec<OutcomeSpec>,
    critic_out: &[Val5],
    actor_out: &[f32],
) -> (u32, u32) {
    let read_actor = |a_idx: usize| -> [f32; NUM_ACTIONS] {
        let start = a_idx * NUM_ACTIONS;
        let mut lp = [0.0f32; NUM_ACTIONS];
        lp.copy_from_slice(&actor_out[start..start + NUM_ACTIONS]);
        lp
    };
    let start = u32::try_from(outcomes.len()).expect("outcome arena overflow");
    let count = u32::try_from(specs.len()).expect("outcome count overflow");
    outcomes.reserve(specs.len());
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
                    fully_expanded: true,
                    exact_terminal: true,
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
                    fully_expanded: true,
                    exact_terminal: false,
                });
            }
            OutcomeSpec::NewChild {
                weight,
                weight_lo,
                toast_d,
                c_idx,
                a_idx,
                mask,
            } => {
                let state = st_drain
                    .next()
                    .expect("pending_states must match NewChild order");
                let cv = critic_out[c_idx];
                let (actor_expanded, edges_start, edges_len) = match (a_idx, mask) {
                    (Some(ai), Some(mk)) => {
                        let lp = read_actor(ai);
                        let (es, el) = build_edges_into(data, &state, &mk, &lp, edges);
                        (true, es, el)
                    }
                    _ => (false, 0, 0),
                };
                let full_exp = actor_expanded && edges_len == 0;
                let cid = nodes.len();
                nodes.push(GNode {
                    state,
                    v_init_vec: cv,
                    v_mix_vec: cv,
                    actor_expanded,
                    actor_expanding_in_wave: false,
                    fully_expanded: full_exp,
                    exact_terminal: false,
                    total_visits: 0,
                    in_flight: 0,
                    edges_start,
                    edges_len,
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
                    fully_expanded: full_exp,
                    exact_terminal: false,
                });
            }
        }
    }
    (start, count)
}

#[allow(clippy::too_many_arguments)]
fn build_expand_edge_job(
    data: &GameData,
    nodes: &[GNode],
    edges: &mut [GEdge],
    root_crn: u64,
    node_id: usize,
    edge_idx: usize,
    next_depth: usize,
    path: PathBuf,
    batch: &mut WaveBatch,
    pending_states: &mut Vec<ChallengeState>,
) -> WaveJob {
    let e_abs = abs_edge_idx(&nodes[node_id], edge_idx);
    let act = edges[e_abs].action;
    let specs = build_expand_edge_specs(
        data,
        &nodes[node_id].state,
        act,
        root_crn,
        next_depth,
        batch,
        pending_states,
    );
    edges[e_abs].expanding_in_wave = true;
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
    edges: Vec<GEdge>,
    outcomes: Vec<GOutcome>,
    pending_states: Vec<ChallengeState>,
    pending_jobs: Vec<WaveJob>,
    forced_action: Option<usize>,
    shop_nodes: Vec<ShopNode>,
    shop_edges: Vec<ShopEdge>,
    shop_exits: Vec<GOutcome>,
    shop_exit_c_idx: Vec<Option<usize>>,
    shop_prepared: bool,
    shop_result: Option<SearchResult>,
}

impl TreeSearch {
    /// Creates a brand-new pure tree for a single decision.
    /// Pass `gumbel_rng = Some(rng)` only during training exploration; pass `None` for
    /// deterministic evaluation and live helper recommendations.
    pub fn new(
        data: &GameData,
        state: &ChallengeState,
        sims: usize,
        gumbel_rng: Option<&mut Rng>,
    ) -> Self {
        let mut tree = Self {
            root_state: state.clone(),
            root_mask: [false; NUM_ACTIONS],
            root_lp: [-1.0e9; NUM_ACTIONS],
            root_crn: 0,
            root_gumbels: Vec::new(),
            class_reps: Vec::with_capacity(24),
            has_gumbel: false,
            sims: 0,
            spent: 0,
            phase: SearchPhase::Done,
            nodes: Vec::new(),
            edges: Vec::new(),
            outcomes: Vec::new(),
            pending_states: Vec::new(),
            pending_jobs: Vec::new(),
            forced_action: None,
            shop_nodes: Vec::new(),
            shop_edges: Vec::new(),
            shop_exits: Vec::new(),
            shop_exit_c_idx: Vec::new(),
            shop_prepared: false,
            shop_result: None,
        };
        tree.reset(data, state, sims, gumbel_rng);
        tree
    }

    /// Resets this tree for a new decision while retaining all arena capacities.
    pub fn reset(
        &mut self,
        data: &GameData,
        state: &ChallengeState,
        sims: usize,
        mut gumbel_rng: Option<&mut Rng>,
    ) {
        assert!(
            sims >= MIN_SEARCH_SIMS,
            "TreeSearch requires sims >= {MIN_SEARCH_SIMS}, got {sims}"
        );
        self.nodes.clear();
        self.edges.clear();
        self.outcomes.clear();
        self.pending_states.clear();
        self.pending_jobs.clear();
        self.class_reps.clear();
        self.root_gumbels.clear();
        self.shop_nodes.clear();
        self.shop_edges.clear();
        self.shop_exits.clear();
        self.shop_exit_c_idx.clear();
        self.shop_prepared = false;
        self.shop_result = None;

        state.clone_into(&mut self.root_state);
        self.root_mask = [false; NUM_ACTIONS];
        self.root_state.legal_action_mask(data, &mut self.root_mask);
        let eff_mask = effective_action_mask(data, &self.root_state, &self.root_mask);
        self.has_gumbel = gumbel_rng.is_some();
        for c in collect_action_class_members(&self.root_state, &eff_mask) {
            self.class_reps.push(c.rep());
            if let Some(rng) = gumbel_rng.as_mut() {
                self.root_gumbels.push(sample_gumbel_open(rng));
            }
        }
        let num_classes = self.class_reps.len();
        self.forced_action = (num_classes == 1).then(|| self.class_reps[0]);
        self.root_lp = [-1.0e9; NUM_ACTIONS];
        self.root_crn = self.root_state.root_crn_seed();
        self.sims = sims;
        self.spent = 0;
        self.phase = if num_classes == 0 {
            SearchPhase::Done
        } else if self.root_state.phase == Phase::SoulShop {
            SearchPhase::ShopPrefix
        } else {
            SearchPhase::InitRoot
        };
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.phase == SearchPhase::Done
    }

    fn build_shop_node(
        &mut self,
        data: &GameData,
        st: &ChallengeState,
        batch: &mut WaveBatch,
    ) -> usize {
        let mut legal_mask = [false; NUM_ACTIONS];
        st.legal_action_mask(data, &mut legal_mask);
        let eff_mask = effective_action_mask(data, st, &legal_mask);
        let mut legal_acts = [0usize; 4];
        let mut la_len = 0usize;
        for (a, &ok) in eff_mask.iter().enumerate() {
            if ok {
                legal_acts[la_len] = a;
                la_len += 1;
            }
        }
        let a_idx = if la_len >= 2 {
            let mut obs = [0.0f32; OBS_DIM];
            st.write_obs(data, &mut obs);
            Some(batch.push_actor(&obs, &legal_mask))
        } else {
            None
        };
        let nid = self.shop_nodes.len();
        self.shop_nodes.push(ShopNode {
            state: st.clone(),
            eff_mask,
            a_idx,
            edges_start: 0,
            edges_len: 0,
            chosen_q_vec: Val5::ZERO,
            chosen_exact_terminal: false,
            chosen_plan: [0; 3],
            chosen_plan_len: 0,
        });

        let remaining_offers = st.shop_offers.iter().filter(|o| o.is_some()).count();
        let mut local_edges = Vec::with_capacity(la_len);
        let mut obs = [0.0f32; OBS_DIM];
        for &act in &legal_acts[..la_len] {
            let action = Action::from_index(act).expect("valid SoulShop action");
            let exits_shop = matches!(action, Action::LeaveSoulShop)
                || (matches!(action, Action::BuySoulOffer(_)) && remaining_offers == 1);
            if exits_shop {
                let branches = expand_chance_outcomes(data, st, act, self.root_crn, 0);
                let exits_start = u32::try_from(self.shop_exits.len()).expect("shop exit overflow");
                let exits_len = u32::try_from(branches.len()).expect("shop exit count overflow");
                for (weight, weight_lo, next_st) in branches {
                    if matches!(next_st.phase, Phase::Terminal { cleared: true }) {
                        self.shop_exits.push(GOutcome {
                            weight,
                            weight_lo,
                            toast_d: 0.0,
                            kind: OutcomeKind::Fixed,
                            child_node: None,
                            val: Val5 {
                                c: 1.0,
                                n: 1.0,
                                r: INV_MAX_ROUNDS,
                                w: 1.0,
                                m: 0.0,
                            },
                            visits: 0,
                            in_flight: 0,
                            fully_expanded: true,
                            exact_terminal: true,
                        });
                        self.shop_exit_c_idx.push(None);
                    } else if matches!(next_st.phase, Phase::Terminal { cleared: false }) {
                        self.shop_exits.push(GOutcome {
                            weight,
                            weight_lo,
                            toast_d: 0.0,
                            kind: OutcomeKind::Fixed,
                            child_node: None,
                            val: Val5::ZERO,
                            visits: 0,
                            in_flight: 0,
                            fully_expanded: true,
                            exact_terminal: true,
                        });
                        self.shop_exit_c_idx.push(None);
                    } else {
                        next_st.write_obs(data, &mut obs);
                        let c_idx = batch.push_critic(&obs);
                        self.shop_exits.push(GOutcome {
                            weight,
                            weight_lo,
                            toast_d: 0.0,
                            kind: OutcomeKind::Continuing,
                            child_node: None,
                            val: Val5::ZERO,
                            visits: 0,
                            in_flight: 0,
                            fully_expanded: true,
                            exact_terminal: false,
                        });
                        self.shop_exit_c_idx.push(Some(c_idx));
                    }
                }
                local_edges.push(ShopEdge {
                    action: act,
                    child_shop: None,
                    exits_start,
                    exits_len,
                });
            } else {
                let mut next_st = st.clone();
                next_st.step(data, act);
                assert_eq!(
                    next_st.phase,
                    Phase::SoulShop,
                    "non-final shop buy must stay in SoulShop"
                );
                let cid = self.build_shop_node(data, &next_st, batch);
                local_edges.push(ShopEdge {
                    action: act,
                    child_shop: Some(cid),
                    exits_start: 0,
                    exits_len: 0,
                });
            }
        }
        let edges_start = u32::try_from(self.shop_edges.len()).expect("shop edge overflow");
        let edges_len = u16::try_from(local_edges.len()).expect("shop edge count overflow");
        self.shop_edges.extend(local_edges);
        self.shop_nodes[nid].edges_start = edges_start;
        self.shop_nodes[nid].edges_len = edges_len;
        nid
    }

    fn apply_shop_prefix(&mut self, critic_out: &[Val5], actor_out: &[f32]) {
        for (o, &c_opt) in self.shop_exits.iter_mut().zip(self.shop_exit_c_idx.iter()) {
            if let Some(ci) = c_opt {
                o.val = critic_out[ci];
            }
        }
        let mut root_pi_imp = [0.0f32; NUM_ACTIONS];
        let mut root_candidates = Vec::new();
        let mut root_chosen_action = 0usize;
        let mut root_eval = Val5::ZERO;
        let mut root_is_choice = false;

        const SHOP_VISITS: [u32; 4] = [1; 4];
        let n_nodes = self.shop_nodes.len();
        for nid in (0..n_nodes).rev() {
            let es = self.shop_nodes[nid].edges_start as usize;
            let el = self.shop_nodes[nid].edges_len as usize;
            let mut actions = [0usize; 4];
            let mut family_keys = [0usize; 4];
            let mut log_priors = [f32::NEG_INFINITY; 4];
            let mut priors = [0.0f32; 4];
            let mut members = [([0usize; 3], 0u8); 4];
            let mut q_vecs = [Val5::ZERO; 4];
            let mut q_vals = [0.0f32; 4];
            let mut exacts = [false; 4];
            let mut child_opts = [None; 4];

            for i in 0..el {
                let e = &self.shop_edges[es + i];
                let child_opt = e.child_shop;
                let (q_vec, exact_term) = if let Some(cid) = child_opt {
                    (
                        self.shop_nodes[cid].chosen_q_vec,
                        self.shop_nodes[cid].chosen_exact_terminal,
                    )
                } else {
                    let xs = e.exits_start as usize;
                    let xl = e.exits_len as usize;
                    let outs = &self.shop_exits[xs..xs + xl];
                    let qv = Val5 {
                        c: weighted_mean_f32(outs, |v| v.c),
                        n: weighted_mean_f32(outs, |v| v.n),
                        r: weighted_mean_f32(outs, |v| v.r),
                        w: weighted_mean_f32(outs, |v| v.w),
                        m: weighted_mean_f32(outs, |v| v.m),
                    };
                    (
                        qv,
                        !outs.is_empty() && outs.iter().all(|o| o.exact_terminal),
                    )
                };
                actions[i] = e.action;
                q_vecs[i] = q_vec;
                q_vals[i] = q_vec.utility();
                exacts[i] = exact_term;
                child_opts[i] = child_opt;
            }

            let mut lp = [-1.0e9f32; NUM_ACTIONS];
            if let Some(ai) = self.shop_nodes[nid].a_idx {
                let start = ai * NUM_ACTIONS;
                lp.copy_from_slice(&actor_out[start..start + NUM_ACTIONS]);
            } else if el > 0 {
                let u_lp = -(el as f32).ln();
                for &act in &actions[..el] {
                    lp[act] = u_lp;
                }
            }
            if nid == 0 {
                self.root_lp = lp;
            }
            let classes = build_action_classes(
                &self.shop_nodes[nid].state,
                &self.shop_nodes[nid].eff_mask,
                &lp,
            );
            debug_assert_eq!(classes.len(), el);
            for (i, c) in classes.iter().enumerate() {
                debug_assert_eq!(
                    c.rep, actions[i],
                    "shop edges stay in ascending class order"
                );
                family_keys[i] = c.family_key;
                log_priors[i] = c.log_prior;
                priors[i] = c.prior;
                members[i] = (c.members, c.members_len);
            }
            let all_exact = el > 0
                && exacts[..el].iter().all(|&x| x)
                && q_vals[..el].iter().all(|v| v.is_finite())
                && q_vecs[..el].iter().all(|v| v.is_finite());
            let mut final_log_pi = [f32::NEG_INFINITY; 4];
            let mut final_pi = [0.0f32; 4];
            if all_exact {
                exact_terminal_policy_into(
                    &self.shop_nodes[nid].state,
                    &lp,
                    &members[..el],
                    &log_priors[..el],
                    &priors[..el],
                    &q_vals[..el],
                    &mut final_log_pi[..el],
                    &mut final_pi[..el],
                );
            } else {
                compute_improved_policy_into(
                    &log_priors[..el],
                    &priors[..el],
                    &q_vals[..el],
                    &SHOP_VISITS[..el],
                    0.0,
                    &mut final_log_pi[..el],
                    &mut final_pi[..el],
                );
            }
            let clean_idx =
                select_clean_class_idx(&actions[..el], &family_keys[..el], &final_log_pi[..el]);
            let clean_action = actions[clean_idx];
            let mut plan = [0usize; 3];
            let mut plan_len = 0u8;
            if let Some(Action::BuySoulOffer(slot)) = Action::from_index(clean_action) {
                plan[0] = slot;
                plan_len = 1;
                if let Some(cid) = child_opts[clean_idx] {
                    let cp_len = self.shop_nodes[cid].chosen_plan_len as usize;
                    plan[1..1 + cp_len]
                        .copy_from_slice(&self.shop_nodes[cid].chosen_plan[..cp_len]);
                    plan_len = (1 + cp_len) as u8;
                }
            }
            let node = &mut self.shop_nodes[nid];
            node.chosen_q_vec = q_vecs[clean_idx];
            node.chosen_exact_terminal = exacts[clean_idx];
            node.chosen_plan = plan;
            node.chosen_plan_len = plan_len;

            if nid == 0 {
                root_is_choice = el > 1;
                let chosen_idx = if !root_is_choice {
                    0
                } else if self.has_gumbel {
                    debug_assert_eq!(el, self.root_gumbels.len());
                    let mut best_i = 0usize;
                    let mut best_s = f32::NEG_INFINITY;
                    let mut found = false;
                    for i in 0..el {
                        if final_pi[i] > 0.0 && final_log_pi[i].is_finite() {
                            let s = final_log_pi[i] + self.root_gumbels[i];
                            if !found || s > best_s || (s == best_s && actions[i] < actions[best_i])
                            {
                                best_s = s;
                                best_i = i;
                                found = true;
                            }
                        }
                    }
                    if found { best_i } else { 0 }
                } else {
                    clean_idx
                };
                root_chosen_action = actions[chosen_idx];
                root_eval = q_vecs[chosen_idx];
                for (i, c) in classes.iter().enumerate() {
                    let share = final_pi[i] / (c.members_len.max(1) as f32);
                    for &m in &c.members[..c.members_len as usize] {
                        root_pi_imp[m] = share;
                    }
                }
                let fam_prob = |fk: usize| -> f32 {
                    let mut sum = 0.0f32;
                    for i in 0..el {
                        if family_keys[i] == fk {
                            sum += final_pi[i];
                        }
                    }
                    sum
                };
                root_candidates = classes
                    .iter()
                    .enumerate()
                    .map(|(i, c)| ActionCandidate {
                        action: c.rep,
                        equiv_mask: c.equiv_mask,
                        prior: c.prior,
                        prob: final_pi[i],
                        q_vec: q_vecs[i],
                        visits: 1,
                    })
                    .collect();
                root_candidates.sort_by(|a, b| {
                    (b.action == root_chosen_action)
                        .cmp(&(a.action == root_chosen_action))
                        .then_with(|| {
                            fam_prob(action_family_key(b.action))
                                .total_cmp(&fam_prob(action_family_key(a.action)))
                        })
                        .then_with(|| b.prob.total_cmp(&a.prob))
                        .then_with(|| a.action.cmp(&b.action))
                });
            }
        }

        let mut shop_buy_plan = Vec::new();
        if let Some(Action::BuySoulOffer(slot)) = Action::from_index(root_chosen_action) {
            shop_buy_plan.push(slot);
            let es = self.shop_nodes[0].edges_start as usize;
            let el = self.shop_nodes[0].edges_len as usize;
            if let Some(cid) = self.shop_edges[es..es + el]
                .iter()
                .find(|e| e.action == root_chosen_action)
                .and_then(|e| e.child_shop)
            {
                let cp_len = self.shop_nodes[cid].chosen_plan_len as usize;
                shop_buy_plan.extend_from_slice(&self.shop_nodes[cid].chosen_plan[..cp_len]);
            }
        }

        self.shop_result = Some(SearchResult {
            action: root_chosen_action,
            pi_imp: root_pi_imp,
            root_lp: self.root_lp,
            root_eval,
            candidates: root_candidates,
            shop_buy_plan,
            is_choice: root_is_choice,
        });
        self.phase = SearchPhase::Done;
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
            SearchPhase::ShopPrefix => {
                if !self.shop_prepared {
                    self.shop_prepared = true;
                    let root_st = self.root_state.clone();
                    self.build_shop_node(data, &root_st, batch);
                    let had_nn = self.shop_nodes.iter().any(|n| n.a_idx.is_some())
                        || self.shop_exit_c_idx.iter().any(|c| c.is_some());
                    if !had_nn {
                        self.apply_shop_prefix(&[], &[]);
                    }
                }
            }
            SearchPhase::InitRoot => {
                self.root_state.write_obs(data, &mut obs);
                let c_idx = batch.push_critic(&obs);
                let a_idx = if self.forced_action.is_none() {
                    Some(batch.push_actor(&obs, &self.root_mask))
                } else {
                    None
                };
                let mut pre_expand = Vec::new();
                if !self.class_reps.is_empty() {
                    debug_assert!(
                        self.sims >= self.class_reps.len(),
                        "sims {} < class_reps {}",
                        self.sims,
                        self.class_reps.len()
                    );
                    pre_expand.reserve(self.class_reps.len());
                    for &act in &self.class_reps {
                        let specs = build_expand_edge_specs(
                            data,
                            &self.root_state,
                            act,
                            self.root_crn,
                            1,
                            batch,
                            &mut self.pending_states,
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
            SearchPhase::Eq14 => {
                self.pending_jobs.reserve(WAVE_WIDTH);
                let mut hit_wave_conflict = false;
                while self.pending_jobs.len() < WAVE_WIDTH
                    && self.spent < self.sims
                    && !hit_wave_conflict
                {
                    let Some(arm_idx) = select_interior_edge_eq14(&self.nodes[0], &self.edges)
                    else {
                        self.nodes[0].fully_expanded = true;
                        break;
                    };
                    let mut path = PathBuf::new();
                    let mut cur_node = 0usize;
                    let mut cur_edge = arm_idx;
                    let mut depth = 0usize;

                    let maybe_job = loop {
                        let e_abs = abs_edge_idx(&self.nodes[cur_node], cur_edge);
                        self.nodes[cur_node].in_flight += 1;
                        self.edges[e_abs].in_flight += 1;

                        if !self.edges[e_abs].expanded {
                            if self.edges[e_abs].expanding_in_wave {
                                path.push(cur_node, cur_edge, NO_OUTCOME);
                                unwind_in_flight(
                                    &mut self.nodes,
                                    &mut self.edges,
                                    &mut self.outcomes,
                                    path.as_slice(),
                                );
                                hit_wave_conflict = true;
                                break None;
                            }
                            path.push(cur_node, cur_edge, NO_OUTCOME);
                            let job = build_expand_edge_job(
                                data,
                                &self.nodes,
                                &mut self.edges,
                                self.root_crn,
                                cur_node,
                                cur_edge,
                                depth + 1,
                                path,
                                batch,
                                &mut self.pending_states,
                            );
                            break Some(job);
                        }

                        depth += 1;
                        let Some(o_idx) =
                            select_chance_outcome(&self.nodes, &self.edges[e_abs], &self.outcomes)
                        else {
                            path.push(cur_node, cur_edge, NO_OUTCOME);
                            unwind_in_flight(
                                &mut self.nodes,
                                &mut self.edges,
                                &mut self.outcomes,
                                path.as_slice(),
                            );
                            self.edges[e_abs].fully_expanded = true;
                            break None;
                        };
                        let o_abs = abs_outcome_idx(&self.edges[e_abs], o_idx);
                        self.outcomes[o_abs].in_flight += 1;
                        path.push(cur_node, cur_edge, o_idx as u32);

                        let child_id = self.outcomes[o_abs]
                            .child_node
                            .expect("continuing outcome must have child_node");
                        if !self.nodes[child_id].actor_expanded {
                            if self.nodes[child_id].actor_expanding_in_wave {
                                unwind_in_flight(
                                    &mut self.nodes,
                                    &mut self.edges,
                                    &mut self.outcomes,
                                    path.as_slice(),
                                );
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
                        let Some(next_edge) =
                            select_interior_edge_eq14(&self.nodes[child_id], &self.edges)
                        else {
                            unwind_in_flight(
                                &mut self.nodes,
                                &mut self.edges,
                                &mut self.outcomes,
                                path.as_slice(),
                            );
                            self.nodes[child_id].fully_expanded = true;
                            break None;
                        };
                        cur_node = child_id;
                        cur_edge = next_edge;
                    };

                    if let Some(job) = maybe_job {
                        self.spent += 1;
                        self.pending_jobs.push(job);
                    }
                }
                if self.pending_jobs.is_empty()
                    && (self.spent >= self.sims
                        || self.nodes[0].fully_expanded
                        || !hit_wave_conflict)
                {
                    self.phase = SearchPhase::Done;
                }
            }
            SearchPhase::Done => {}
        }
        debug_assert!(
            !self.pending_jobs.is_empty()
                || self.phase == SearchPhase::ShopPrefix
                || self.phase == SearchPhase::Done
        );
    }

    /// Applies NN outputs for the previously prepared wave and performs exact bottom-up backups.
    pub fn apply_wave(&mut self, data: &GameData, critic_out: &[Val5], actor_out: &[f32]) {
        if self.phase == SearchPhase::ShopPrefix {
            if self.shop_prepared {
                self.apply_shop_prefix(critic_out, actor_out);
            }
            return;
        }
        if self.pending_jobs.is_empty() {
            return;
        }
        let mut jobs = std::mem::take(&mut self.pending_jobs);
        let read_actor = |a_idx: usize| -> [f32; NUM_ACTIONS] {
            let start = a_idx * NUM_ACTIONS;
            let mut lp = [0.0f32; NUM_ACTIONS];
            lp.copy_from_slice(&actor_out[start..start + NUM_ACTIONS]);
            lp
        };

        let mut backup_paths: Vec<PathBuf> = Vec::with_capacity(jobs.len());
        let mut st_drain = self.pending_states.drain(..);
        let mut init_root_done = false;
        let mut init_root_eq14 = false;

        for job in jobs.drain(..) {
            match job {
                WaveJob::InitRoot {
                    c_idx,
                    a_idx,
                    pre_expand,
                } => {
                    let root_v = critic_out[c_idx];
                    let (actor_expanded, edges_start, edges_len) = if let Some(ai) = a_idx {
                        let lp = read_actor(ai);
                        self.root_lp = lp;
                        let (es, el) = build_edges_into(
                            data,
                            &self.root_state,
                            &self.root_mask,
                            &lp,
                            &mut self.edges,
                        );
                        (true, es, el)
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
                        let (es, el) = build_edges_into(
                            data,
                            &self.root_state,
                            &self.root_mask,
                            &forced_lp,
                            &mut self.edges,
                        );
                        (true, es, el)
                    };
                    let full_exp = edges_len == 0;
                    self.nodes.push(GNode {
                        state: self.root_state.clone(),
                        v_init_vec: root_v,
                        v_mix_vec: root_v,
                        actor_expanded,
                        actor_expanding_in_wave: false,
                        fully_expanded: full_exp,
                        exact_terminal: false,
                        total_visits: 0,
                        in_flight: 0,
                        edges_start,
                        edges_len,
                    });

                    if edges_len == 0 {
                        self.phase = SearchPhase::Done;
                        init_root_done = true;
                        break;
                    }
                    if !pre_expand.is_empty() {
                        for (act, specs) in pre_expand {
                            let rel_idx = node_edges(&self.nodes[0], &self.edges)
                                .iter()
                                .position(|e| e.action == act)
                                .expect("pre-expanded action must exist at root");
                            let e_abs = abs_edge_idx(&self.nodes[0], rel_idx);
                            let (o_start, o_len) = materialize_outcomes_into(
                                data,
                                &mut self.nodes,
                                &mut self.edges,
                                &mut self.outcomes,
                                &mut st_drain,
                                specs,
                                critic_out,
                                actor_out,
                            );
                            let edge = &mut self.edges[e_abs];
                            edge.outcomes_start = o_start;
                            edge.outcomes_len = o_len;
                            edge.expanded = true;
                            edge.visits = 1;
                            let outs = edge_outcomes(edge, &self.outcomes);
                            edge.fully_expanded = outs.iter().all(|o| o.fully_expanded);
                            edge.exact_terminal =
                                !outs.is_empty() && outs.iter().all(|o| o.exact_terminal);
                            recompute_edge_q(edge, &self.outcomes);
                            self.nodes[0].total_visits += 1;
                            self.spent += 1;
                        }
                        let root_edges = node_edges(&self.nodes[0], &self.edges);
                        let all_full = root_edges.iter().all(|ed| ed.fully_expanded);
                        let all_exact =
                            !root_edges.is_empty() && root_edges.iter().all(|ed| ed.exact_terminal);
                        let root = &mut self.nodes[0];
                        root.fully_expanded = root.actor_expanded && all_full;
                        root.exact_terminal = root.actor_expanded && all_exact;
                        recompute_node_v_mix(root, &self.edges);
                    }
                    init_root_eq14 = true;
                    init_root_done = true;
                    break;
                }
                WaveJob::ExpandEdge {
                    path,
                    node_id,
                    edge_idx,
                    specs,
                } => {
                    let e_abs = abs_edge_idx(&self.nodes[node_id], edge_idx);
                    self.edges[e_abs].expanding_in_wave = false;
                    let (o_start, o_len) = materialize_outcomes_into(
                        data,
                        &mut self.nodes,
                        &mut self.edges,
                        &mut self.outcomes,
                        &mut st_drain,
                        specs,
                        critic_out,
                        actor_out,
                    );
                    let edge = &mut self.edges[e_abs];
                    edge.outcomes_start = o_start;
                    edge.outcomes_len = o_len;
                    edge.expanded = true;
                    let outs = edge_outcomes(edge, &self.outcomes);
                    edge.fully_expanded = outs.iter().all(|o| o.fully_expanded);
                    edge.exact_terminal = !outs.is_empty() && outs.iter().all(|o| o.exact_terminal);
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
                    let (es, el) = build_edges_into(
                        data,
                        &self.nodes[child_id].state,
                        &mask,
                        &lp,
                        &mut self.edges,
                    );
                    let full_exp = el == 0;
                    let node = &mut self.nodes[child_id];
                    node.edges_start = es;
                    node.edges_len = el;
                    node.actor_expanded = true;
                    node.fully_expanded = full_exp;
                    node.exact_terminal = false;
                    backup_paths.push(path);
                }
            }
        }
        debug_assert!(st_drain.next().is_none());
        drop(st_drain);
        jobs.clear();
        self.pending_jobs = jobs;
        if init_root_done {
            if init_root_eq14 {
                self.phase = if self.spent >= self.sims || self.nodes[0].fully_expanded {
                    SearchPhase::Done
                } else {
                    SearchPhase::Eq14
                };
            }
            return;
        }

        // Clear all virtual in_flight reservations before exact bottom-up backup.
        for path in &backup_paths {
            unwind_in_flight(
                &mut self.nodes,
                &mut self.edges,
                &mut self.outcomes,
                path.as_slice(),
            );
        }
        debug_assert_eq!(self.nodes[0].in_flight, 0);

        // Exact depth-grouped pure-tree Bellman backup: recomputes each touched edge/node once per level.
        let max_len = backup_paths
            .iter()
            .map(|p| p.len as usize)
            .max()
            .unwrap_or(0);
        for d in (0..max_len).rev() {
            let mut touched_edges: Vec<(usize, usize)> = Vec::with_capacity(backup_paths.len());
            let mut touched_nodes: Vec<usize> = Vec::with_capacity(backup_paths.len());
            for path in &backup_paths {
                if (path.len as usize) <= d {
                    continue;
                }
                let step = path.steps[d];
                let n_id = step.node as usize;
                let e_idx = step.edge as usize;
                let o_idx = step.outcome;
                let e_abs = abs_edge_idx(&self.nodes[n_id], e_idx);
                if o_idx != NO_OUTCOME {
                    let o_abs = abs_outcome_idx(&self.edges[e_abs], o_idx as usize);
                    let child_info = self.outcomes[o_abs].child_node.map(|cid| {
                        (
                            node_backup_val(&self.nodes[cid], &self.edges),
                            self.nodes[cid].fully_expanded,
                            self.nodes[cid].exact_terminal,
                        )
                    });
                    let o = &mut self.outcomes[o_abs];
                    if let Some((bval, cf, ce)) = child_info {
                        if o.kind == OutcomeKind::Continuing {
                            o.val = backup_continuing_val(bval, o.toast_d);
                        }
                        o.fully_expanded = cf;
                        o.exact_terminal = ce;
                    } else {
                        o.fully_expanded = true;
                        o.exact_terminal = o.kind == OutcomeKind::Fixed;
                    }
                    o.visits += 1;
                }
                self.edges[e_abs].visits += 1;
                self.nodes[n_id].total_visits += 1;
                if !touched_edges.contains(&(n_id, e_idx)) {
                    touched_edges.push((n_id, e_idx));
                }
                if !touched_nodes.contains(&n_id) {
                    touched_nodes.push(n_id);
                }
            }
            for &(n_id, e_idx) in &touched_edges {
                let e_abs = abs_edge_idx(&self.nodes[n_id], e_idx);
                let edge = &mut self.edges[e_abs];
                recompute_edge_q(edge, &self.outcomes);
                let outs = edge_outcomes(edge, &self.outcomes);
                edge.fully_expanded = edge.expanded && outs.iter().all(|o| o.fully_expanded);
                edge.exact_terminal =
                    edge.expanded && !outs.is_empty() && outs.iter().all(|o| o.exact_terminal);
            }
            for &n_id in &touched_nodes {
                let es = node_edges(&self.nodes[n_id], &self.edges);
                let all_full = es.iter().all(|ed| ed.fully_expanded);
                let all_exact = !es.is_empty() && es.iter().all(|ed| ed.exact_terminal);
                let n = &mut self.nodes[n_id];
                n.fully_expanded = n.actor_expanded && all_full;
                n.exact_terminal = n.actor_expanded && all_exact;
                recompute_node_v_mix(n, &self.edges);
            }
        }

        if self.phase == SearchPhase::Eq14
            && (self.spent >= self.sims || self.nodes[0].fully_expanded)
        {
            self.phase = SearchPhase::Done;
        }
    }

    /// Borrows the completed search and produces the final action, clean `pi_imp`, and candidates
    /// without dropping allocated tree arenas (enabling reuse via [`Self::reset`]).
    pub fn finish_ref(&self) -> SearchResult {
        debug_assert!(self.pending_jobs.is_empty());
        if let Some(ref sr) = self.shop_result {
            return sr.clone();
        }
        if self.nodes.is_empty() || self.nodes[0].edges_len == 0 {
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
        let root_edges = node_edges(root, &self.edges);
        let n = root_edges.len();
        let mut actions = [0usize; NUM_ACTIONS];
        let mut family_keys = [0usize; NUM_ACTIONS];
        let mut log_priors = [f32::NEG_INFINITY; NUM_ACTIONS];
        let mut priors = [0.0f32; NUM_ACTIONS];
        let mut members = [([0usize; 3], 0u8); NUM_ACTIONS];
        let mut q_vals = [0.0f32; NUM_ACTIONS];
        for (i, e) in root_edges.iter().enumerate() {
            actions[i] = e.action;
            family_keys[i] = e.family_key;
            log_priors[i] = e.log_prior;
            priors[i] = e.prior;
            members[i] = (e.members, e.members_len);
            q_vals[i] = e.q;
        }
        let (mut log_pi_cls, mut pi_cls) = improved_policy(root, &self.edges);
        if best_exact_terminal_edge_idx(root, &self.edges).is_some() {
            exact_terminal_policy_into(
                &root.state,
                &self.root_lp,
                &members[..n],
                &log_priors[..n],
                &priors[..n],
                &q_vals[..n],
                &mut log_pi_cls[..n],
                &mut pi_cls[..n],
            );
        }
        let is_choice = n > 1;

        let mut pi_imp = [0.0f32; NUM_ACTIONS];
        for (i, e) in root_edges.iter().enumerate() {
            let share = pi_cls[i] / (e.members_len.max(1) as f32);
            for &m in &e.members[..e.members_len as usize] {
                pi_imp[m] = share;
            }
        }

        let best_idx = if !is_choice {
            0
        } else if self.has_gumbel {
            debug_assert_eq!(n, self.root_gumbels.len());
            let mut pick = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            let mut found = false;
            for (i, e) in root_edges.iter().enumerate() {
                if pi_cls[i] > 0.0 && log_pi_cls[i].is_finite() {
                    let s = log_pi_cls[i] + self.root_gumbels[i];
                    if !found
                        || s > best_score
                        || (s == best_score && e.action < root_edges[pick].action)
                    {
                        best_score = s;
                        pick = i;
                        found = true;
                    }
                }
            }
            if found { pick } else { 0 }
        } else {
            select_clean_class_idx(&actions[..n], &family_keys[..n], &log_pi_cls[..n])
        };

        let best_action = root_edges[best_idx].action;
        let fam_prob = |fk: usize| -> f32 {
            let mut sum = 0.0f32;
            for i in 0..n {
                if family_keys[i] == fk {
                    sum += pi_cls[i];
                }
            }
            sum
        };
        let mut candidates: Vec<ActionCandidate> = root_edges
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
                .then_with(|| {
                    fam_prob(action_family_key(b.action))
                        .total_cmp(&fam_prob(action_family_key(a.action)))
                })
                .then_with(|| b.prob.total_cmp(&a.prob))
                .then_with(|| a.action.cmp(&b.action))
        });

        let root_eval = if root_edges[best_idx].visits > 0 {
            root_edges[best_idx].q_vec
        } else {
            root.v_mix_vec
        };

        SearchResult {
            action: best_action,
            pi_imp,
            root_lp: self.root_lp,
            root_eval,
            candidates,
            shop_buy_plan: Vec::new(),
            is_choice,
        }
    }

    /// Consumes the completed search and produces the final action, clean `pi_imp`, and candidates.
    pub fn finish(self) -> SearchResult {
        self.finish_ref()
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

/// Validates finiteness and probability-sum invariants on a finished [`SearchResult`].
pub fn validate_search_decision(res: &SearchResult) -> anyhow::Result<()> {
    if !res.root_eval.is_finite() {
        anyhow::bail!("non-finite search root_eval: {:?}", res.root_eval);
    }
    if res.root_lp.iter().any(|x| !x.is_finite()) {
        anyhow::bail!("non-finite search root_lp");
    }
    for c in &res.candidates {
        if !c.q_vec.is_finite() || !c.prob.is_finite() || !c.prior.is_finite() {
            anyhow::bail!(
                "non-finite search candidate action {}: q_vec={:?}, prob={}, prior={}",
                c.action,
                c.q_vec,
                c.prob,
                c.prior
            );
        }
    }
    let mut sum = 0.0f64;
    for (a, &p) in res.pi_imp.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            anyhow::bail!("invalid search pi_imp[{a}]={p}");
        }
        sum += f64::from(p);
    }
    let expected_sum = if res.candidates.is_empty() { 0.0 } else { 1.0 };
    if !sum.is_finite() || (sum - expected_sum).abs() > 1.0e-5 {
        anyhow::bail!("search pi_imp sum out of bounds: {sum} (expected {expected_sum})");
    }
    Ok(())
}

/// Runs a complete pure-tree `Gumbel-CBMCTS` search on a pure-Rust [`CpuNet`], rejecting any
/// non-finite raw wave output or invalid final decision before returning.
#[allow(clippy::too_many_arguments)]
pub fn run_search_cpu_checked(
    data: &GameData,
    net: &CpuNet,
    state: &ChallengeState,
    sims: usize,
    gumbel_rng: Option<&mut Rng>,
    batch: &mut WaveBatch,
    critic_out: &mut Vec<Val5>,
    actor_out: &mut Vec<f32>,
) -> anyhow::Result<SearchResult> {
    let shop_one_by_one = state.phase == Phase::SoulShop;
    let mut tree = TreeSearch::new(data, state, sims, gumbel_rng);
    while !tree.is_done() {
        batch.clear();
        tree.prepare_wave(data, batch);
        if tree.is_done() {
            break;
        }
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        critic_out.resize(nc, Val5::ZERO);
        actor_out.resize(na * NUM_ACTIONS, 0.0);
        if nc > 0 {
            if shop_one_by_one {
                net.infer_batch_critic_one_by_one(batch.critic_obs(), nc, &mut critic_out[..nc]);
            } else {
                net.infer_batch_critic_seq(batch.critic_obs(), nc, &mut critic_out[..nc]);
            }
            if critic_out[..nc].iter().any(|v| !v.is_finite()) {
                anyhow::bail!("non-finite critic output in CPU search wave");
            }
        }
        if na > 0 {
            if shop_one_by_one {
                net.infer_batch_actor_one_by_one(
                    batch.actor_obs(),
                    batch.actor_masks(),
                    na,
                    &mut actor_out[..na * NUM_ACTIONS],
                );
            } else {
                net.infer_batch_actor_seq(
                    batch.actor_obs(),
                    batch.actor_masks(),
                    na,
                    &mut actor_out[..na * NUM_ACTIONS],
                );
            }
            if actor_out[..na * NUM_ACTIONS].iter().any(|x| !x.is_finite()) {
                anyhow::bail!("non-finite actor output in CPU search wave");
            }
        }
        tree.apply_wave(data, &critic_out[..nc], &actor_out[..na * NUM_ACTIONS]);
    }
    let res = tree.finish();
    validate_search_decision(&res)?;
    Ok(res)
}

/// Runs a complete pure-tree `Gumbel-CBMCTS` search on a pure-Rust [`CpuNet`].
pub fn run_search_cpu(
    data: &GameData,
    net: &CpuNet,
    state: &ChallengeState,
    sims: usize,
    gumbel_rng: Option<&mut Rng>,
) -> SearchResult {
    let shop_one_by_one = state.phase == Phase::SoulShop;
    run_search_with(
        data,
        state,
        sims,
        gumbel_rng,
        |obs, n, out| {
            if shop_one_by_one {
                net.infer_batch_critic_one_by_one(obs, n, out);
            } else {
                net.infer_batch_critic_seq(obs, n, out);
            }
        },
        |obs, mask, n, out| {
            if shop_one_by_one {
                net.infer_batch_actor_one_by_one(obs, mask, n, out);
            } else {
                net.infer_batch_actor_seq(obs, mask, n, out);
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::are_slots_symmetric;
    use pukey_sim::BoardBelief;
    use pukey_sim::state::{
        FAM_DOUBLE, HandBuf, HandCard, TRICK_BELL_OF_CONFUSION, TRICK_BREAKTHROUGH, TRICK_CHECK,
        TRICK_COOL_OFF, TRICK_DEMONS_BLESSING, TRICK_DOUBLE_FIST, TRICK_HEAVEN_OR_HELL,
        TRICK_PUKEY_KISS,
    };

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
        let res_same = run_search_with(
            &data,
            &st_same,
            DEFAULT_SEARCH_SIMS,
            None,
            const_critic,
            high_check_actor,
        );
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
        let res_det = run_search_with(
            &data,
            &st_det,
            DEFAULT_SEARCH_SIMS,
            None,
            const_critic,
            high_check_actor,
        );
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
            family_key: action_family_key(action),
            prior,
            log_prior: prior.ln(),
            expanded: true,
            expanding_in_wave: false,
            fully_expanded: false,
            exact_terminal: false,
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
            outcomes_start: 0,
            outcomes_len: 0,
        };
        let edges = vec![mk_edge(0, 0.5, 0.0, 1), mk_edge(1, 0.5, 3.0, 1)];
        let mut node = GNode {
            state: st,
            v_init_vec: Val5::ZERO,
            v_mix_vec: Val5::ZERO,
            actor_expanded: true,
            actor_expanding_in_wave: false,
            fully_expanded: false,
            exact_terminal: false,
            total_visits: 2,
            in_flight: 0,
            edges_start: 0,
            edges_len: edges.len() as u16,
        };
        recompute_node_v_mix(&mut node, &edges);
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
            fully_expanded: false,
            exact_terminal: false,
            total_visits: 0,
            in_flight: 0,
            edges_start: 0,
            edges_len: 0,
        };
        let nodes = vec![mk_node(), mk_node(), mk_node()];
        let mut outcomes = vec![
            GOutcome {
                weight: 0.6,
                weight_lo: 0.0,
                toast_d: 0.0,
                kind: OutcomeKind::Fixed,
                child_node: None,
                val: Val5::ZERO,
                visits: 0,
                in_flight: 0,
                fully_expanded: true,
                exact_terminal: true,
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
                fully_expanded: false,
                exact_terminal: false,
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
                fully_expanded: false,
                exact_terminal: false,
            },
        ];
        let mut edge = GEdge {
            action: 0,
            members: [0, 0, 0],
            members_len: 1,
            equiv_mask: 0,
            family_key: action_family_key(0),
            prior: 1.0,
            log_prior: 0.0,
            expanded: true,
            expanding_in_wave: false,
            fully_expanded: false,
            exact_terminal: false,
            q_vec: Val5::ZERO,
            q: 0.0,
            visits: 0,
            in_flight: 0,
            outcomes_start: 0,
            outcomes_len: outcomes.len() as u32,
        };
        let mut c1 = 0usize;
        let mut c2 = 0usize;
        for _ in 0..400 {
            let idx = select_chance_outcome(&nodes, &edge, &outcomes).unwrap();
            outcomes[idx].visits += 1;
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
        recompute_edge_q(&mut edge, &outcomes);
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

        // Exact budget test at MIN_SEARCH_SIMS (TrickPhase with multiple legal cards).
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
        let mut tree = TreeSearch::new(&data, &st_tr, MIN_SEARCH_SIMS, None);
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
        assert!(
            tree.spent <= MIN_SEARCH_SIMS,
            "tree spent {} > sims {MIN_SEARCH_SIMS}",
            tree.spent
        );
        assert_eq!(tree.nodes[0].in_flight, 0);
        let res = tree.finish();
        assert!(
            res.candidates.iter().all(|c| c.visits >= 1),
            "all root classes must be expanded at sims={MIN_SEARCH_SIMS}"
        );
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
            DEFAULT_SEARCH_SIMS,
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
            DEFAULT_SEARCH_SIMS,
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
            DEFAULT_SEARCH_SIMS,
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
        let eval_c = |_obs: &[f32], n: usize, out: &mut [Val5]| {
            out[..n].fill(Val5 {
                c: 0.5,
                n: 0.4,
                r: 0.3,
                w: 0.6,
                m: 1.0,
            });
        };
        let eval_a = |_obs: &[f32], mask: &[bool], n: usize, out: &mut [f32]| {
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
        };
        let clean = run_search_with(&data, &st, MIN_SEARCH_SIMS, None, eval_c, eval_a);
        let mut seen = [false; 2];
        for seed in 1..40u64 {
            let mut rng = Rng::new(seed);
            let res = run_search_with(&data, &st, MIN_SEARCH_SIMS, Some(&mut rng), eval_c, eval_a);
            assert!(res.action < 2);
            seen[res.action] = true;
            let sum: f32 = res.pi_imp.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            // Gumbel noise must NEVER affect search waves, pi_imp, or Q estimates (bit-exact).
            for a in 0..NUM_ACTIONS {
                assert_eq!(res.pi_imp[a].to_bits(), clean.pi_imp[a].to_bits());
            }
            assert_eq!(res.candidates.len(), clean.candidates.len());
            for c in &res.candidates {
                let cc = clean
                    .candidates
                    .iter()
                    .find(|x| x.action == c.action)
                    .unwrap();
                assert_eq!(c.visits, cc.visits);
                assert_eq!(c.prior.to_bits(), cc.prior.to_bits());
                assert_eq!(c.prob.to_bits(), cc.prob.to_bits());
                assert_eq!(c.q_vec.c.to_bits(), cc.q_vec.c.to_bits());
                assert_eq!(c.q_vec.n.to_bits(), cc.q_vec.n.to_bits());
                assert_eq!(c.q_vec.r.to_bits(), cc.q_vec.r.to_bits());
                assert_eq!(c.q_vec.w.to_bits(), cc.q_vec.w.to_bits());
                assert_eq!(c.q_vec.m.to_bits(), cc.q_vec.m.to_bits());
            }
        }
        assert!(
            seen[0] && seen[1],
            "expected gumbel noise to explore both actions at sims={MIN_SEARCH_SIMS}"
        );

        let mut seen32 = [false; 2];
        for seed in 1..40u64 {
            let mut rng = Rng::new(seed);
            let res = run_search_with(
                &data,
                &st,
                DEFAULT_SEARCH_SIMS,
                Some(&mut rng),
                eval_c,
                eval_a,
            );
            assert!(res.action < 2);
            seen32[res.action] = true;
            let sum: f32 = res.pi_imp.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");
            assert!(res.pi_imp.iter().all(|&p| p >= 0.0 && p.is_finite()));
        }
        assert!(
            seen32[0] && seen32[1],
            "expected gumbel noise to explore both actions at sims={DEFAULT_SEARCH_SIMS}"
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
            DEFAULT_SEARCH_SIMS,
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
            DEFAULT_SEARCH_SIMS,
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
            "only root InitRoot should invoke critic when initial root expansion emits Fixed-only outcomes"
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
    #[should_panic(expected = "TreeSearch requires sims >= 25")]
    fn sims_below_min_panics() {
        let data = GameData::load_default().unwrap();
        let st = ChallengeState::new(&data, 1);
        let _ = TreeSearch::new(&data, &st, MIN_SEARCH_SIMS - 1, None);
    }

    #[test]
    fn all_root_expanded_budget_bounded_and_exact_terminal_reallocation() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let hell = data.hellspirytus_idx as u8;

        // Case 1: sims=MIN_SEARCH_SIMS (25), 3 non-terminal classes -> spends all 25 sims.
        let mut st25 = ChallengeState::new(&data, 1);
        st25.phase = Phase::SelectGlass;
        st25.player_alcohol = 0;
        st25.player_alcohol_max = 100;
        st25.fam_alcohol = 0;
        st25.fam_alcohol_max = 100;
        st25.glass_drinks = [d10, d10, d10];
        st25.glass_intact = [true; 3];
        st25.glass_opened = [true; 3];
        st25.glass_mult = [1, 2, 3];
        st25.belief = BoardBelief::from_dealt([d10, d10, d10]);
        let mut tree25 = TreeSearch::new(&data, &st25, MIN_SEARCH_SIMS, None);
        let mut batch = WaveBatch::new();
        while !tree25.is_done() {
            batch.clear();
            tree25.prepare_wave(&data, &mut batch);
            if tree25.is_done() {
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
            tree25.apply_wave(&data, &c_out, &a_out);
        }
        assert_eq!(
            tree25.spent, MIN_SEARCH_SIMS,
            "expected full budget 25 spent"
        );

        // Case 2: sims=32, 1 lethal fixed arm + 1 unresolved arm -> reallocates past 17 sims.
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
    fn p0_win_leaf_does_not_trigger_exact_terminal_hard_policy() {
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
            DEFAULT_SEARCH_SIMS,
            None,
            |obs, n, out| {
                for row in 0..n {
                    // Emit 0.00001 Critic noise distinguishing the 3 WinLeaf outcomes.
                    let c = 0.5 + 1.0e-5 * obs[row * OBS_DIM + 25];
                    out[row] = Val5 {
                        c,
                        n: 0.0,
                        r: 0.0,
                        w: 0.0,
                        m: 0.0,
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
        // Ensure distinct Q values actually exist so this test is non-vacuous.
        let q_bits: Vec<u32> = res
            .candidates
            .iter()
            .map(|c| c.q_vec.utility().to_bits())
            .collect();
        assert!(
            q_bits.windows(2).any(|w| w[0] != w[1]),
            "expected distinct WinLeaf Q values across candidates, got {q_bits:?}"
        );
        // WinLeaf relies on Critic prediction, so policy must stay smooth (~1/3 each), never 0/1.
        for s in 0..3 {
            let p = res.pi_imp[24 + s];
            assert!(
                (0.30..=0.36).contains(&p),
                "expected smooth policy on WinLeaf noise, got pi[{}]={p}",
                24 + s
            );
        }
    }

    #[test]
    fn soul_shop_prefix_6perm_zero_intermediate_critic_and_plan_parity() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 904);
        st.phase = Phase::SoulShop;
        st.shop_is_lose = false;
        st.shop_searches_left = 1;
        st.coins = 999;
        let affordable: Vec<usize> = (0..data.souls.len())
            .filter(|&i| {
                if data.souls[i].required_coin <= 0 || data.souls[i].required_coin > 200 {
                    return false;
                }
                let mut probe = st.clone();
                probe.shop_offers = [Some(i), None, None];
                probe.validate(&data).is_ok()
            })
            .take(3)
            .collect();
        assert_eq!(affordable.len(), 3);
        st.shop_offers = [
            Some(affordable[0]),
            Some(affordable[1]),
            Some(affordable[2]),
        ];
        st.validate(&data).unwrap();

        let eval_critic = |obs: &[f32], n: usize, out: &mut [Val5]| {
            for row in 0..n {
                // Shop phase one-hot is index 5: ensure zero intermediate SoulShop Critic calls.
                assert!(
                    obs[row * OBS_DIM + 5] < 0.5,
                    "SoulShop Critic must never be queried"
                );
                let coins = obs[row * OBS_DIM + 25];
                let c = (1.0 - coins).clamp(0.1, 0.9);
                out[row] = Val5 {
                    c,
                    n: c * 0.5,
                    r: 0.3,
                    w: 0.7,
                    m: 1.0,
                };
            }
        };
        let eval_actor = |_obs: &[f32], mask: &[bool], n: usize, out: &mut [f32]| {
            for row in 0..n {
                let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let legal_cnt = m.iter().filter(|&&ok| ok).count();
                assert!(
                    legal_cnt >= 2,
                    "Actor must only be queried for >=2 legal actions, got {legal_cnt}"
                );
                let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                o.fill(-1.0e9);
                for (i, &ok) in m.iter().enumerate() {
                    if ok {
                        o[i] = 0.0;
                    }
                }
            }
        };

        // 1. All 6 buy orders of [0,1,2] share bit-exact exit obs bits & weights inside one prepared tree.
        let mut tree6 = TreeSearch::new(&data, &st, DEFAULT_SEARCH_SIMS, None);
        let mut batch6 = WaveBatch::new();
        tree6.prepare_wave(&data, &mut batch6);
        let final_buy_edges: Vec<&ShopEdge> = tree6
            .shop_edges
            .iter()
            .filter(|e| {
                e.child_shop.is_none()
                    && matches!(Action::from_index(e.action), Some(Action::BuySoulOffer(_)))
            })
            .collect();
        assert_eq!(final_buy_edges.len(), 6);
        let exit_sig = |edge: &ShopEdge| -> Vec<(u64, Vec<u32>)> {
            let xs = edge.exits_start as usize;
            let xl = edge.exits_len as usize;
            (xs..xs + xl)
                .map(|xi| {
                    let w_bits = tree6.shop_exits[xi].weight.to_bits();
                    let ci = tree6.shop_exit_c_idx[xi].expect("win shop exit queries critic");
                    let obs_bits = batch6.critic_obs()[ci * OBS_DIM..(ci + 1) * OBS_DIM]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect();
                    (w_bits, obs_bits)
                })
                .collect()
        };
        let sig0 = exit_sig(final_buy_edges[0]);
        for (idx, edge) in final_buy_edges.iter().enumerate().skip(1) {
            assert_eq!(
                exit_sig(edge),
                sig0,
                "final Buy edge {idx} exit obs/weight signature diverged"
            );
        }
        // Also verify raw expanded hand/board parity across all 6 permutations.
        let perms = [
            [0usize, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let root_crn = st.root_crn_seed();
        let mut perm_ref = None;
        for perm in perms {
            let mut cur = st.clone();
            cur.step(&data, Action::BuySoulOffer(perm[0]).to_index());
            cur.step(&data, Action::BuySoulOffer(perm[1]).to_index());
            let outs = expand_chance_outcomes(
                &data,
                &cur,
                Action::BuySoulOffer(perm[2]).to_index(),
                root_crn,
                0,
            );
            let snap: Vec<(u64, Vec<HandCard>, [u8; 3])> = outs
                .iter()
                .map(|(w, _, s)| {
                    (
                        w.to_bits(),
                        s.hand.iter().copied().collect(),
                        s.glass_drinks,
                    )
                })
                .collect();
            if let Some(ref r) = perm_ref {
                assert_eq!(&snap, r, "6-perm raw exit state diverged on {perm:?}");
            } else {
                perm_ref = Some(snap);
            }
        }

        // 2. shop_buy_plan matches step-by-step clean re-search 100%, with 0 SoulShop Critic calls.
        let mut critic_shop_calls = 0usize;
        let mut res = run_search_with(
            &data,
            &st,
            DEFAULT_SEARCH_SIMS,
            None,
            |obs, n, out| {
                for row in 0..n {
                    // Check phase == BoardReroll (obs[0] == 1.0) or non-SoulShop.
                    if obs[row * OBS_DIM + 5] > 0.5 {
                        critic_shop_calls += 1;
                    }
                }
                eval_critic(obs, n, out);
            },
            eval_actor,
        );
        assert_eq!(critic_shop_calls, 0);
        let plan = res.shop_buy_plan.clone();
        assert_eq!(plan.len(), 3);
        let mut walk = st.clone();
        for (idx, &slot) in plan.iter().enumerate() {
            assert_eq!(
                res.action,
                Action::BuySoulOffer(slot).to_index(),
                "step {idx} disagreed with shop_buy_plan {plan:?}"
            );
            walk.step(&data, res.action);
            if walk.phase == Phase::SoulShop {
                res = run_search_with(
                    &data,
                    &walk,
                    DEFAULT_SEARCH_SIMS,
                    None,
                    eval_critic,
                    eval_actor,
                );
            }
        }

        // 3. Equal Q with .2/.2/.2/.4 prior orders candidates [44, 45, 46, 47] and picks 44.
        let eq_res = run_search_with(
            &data,
            &st,
            DEFAULT_SEARCH_SIMS,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.5,
                    n: 0.25,
                    r: 0.3,
                    w: 0.7,
                    m: 1.0,
                });
            },
            |_obs, mask, n, out| {
                for row in 0..n {
                    let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if m[44] && m[45] && m[46] && m[47] {
                        o[44] = 0.20f32.ln();
                        o[45] = 0.20f32.ln();
                        o[46] = 0.20f32.ln();
                        o[47] = 0.40f32.ln();
                    } else {
                        for (i, &ok) in m.iter().enumerate() {
                            if ok {
                                o[i] = 0.0;
                            }
                        }
                    }
                }
            },
        );
        let order: Vec<usize> = eq_res.candidates.iter().map(|c| c.action).collect();
        assert_eq!(order, vec![44, 45, 46, 47]);
        assert_eq!(eq_res.action, 44);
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
            DEFAULT_SEARCH_SIMS,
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

    fn run_depth1_search_with<FC, FA>(
        data: &GameData,
        state: &ChallengeState,
        mut eval_critic: FC,
        mut eval_actor: FA,
    ) -> SearchResult
    where
        FC: FnMut(&[f32], usize, &mut [Val5]),
        FA: FnMut(&[f32], &[bool], usize, &mut [f32]),
    {
        let mut tree = TreeSearch::new(data, state, MIN_SEARCH_SIMS, None);
        let mut batch = WaveBatch::new();
        tree.prepare_wave(data, &mut batch);
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        let mut critic_out = vec![Val5::ZERO; nc];
        let mut actor_out = vec![0.0f32; na * NUM_ACTIONS];
        if nc > 0 {
            eval_critic(batch.critic_obs(), nc, &mut critic_out);
        }
        if na > 0 {
            eval_actor(batch.actor_obs(), batch.actor_masks(), na, &mut actor_out);
        }
        tree.apply_wave(data, &critic_out, &actor_out);
        tree.finish()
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

        let res = run_depth1_search_with(
            &data,
            &st,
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
            let r = run_depth1_search_with(
                d,
                &st,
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
            let res = run_depth1_search_with(
                d,
                st,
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
            let res = run_depth1_search_with(
                &data,
                &s,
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

    #[test]
    fn tree_search_reset_matches_fresh_search_bit_for_bit() {
        let data = GameData::load_default().unwrap();
        let st_board = ChallengeState::new(&data, 42);
        assert_eq!(st_board.phase, Phase::BoardReroll);

        let mut st_trick = ChallengeState::new(&data, 42);
        st_trick.step(&data, Action::AcceptBoard.to_index());
        assert_eq!(st_trick.phase, Phase::TrickPhase);

        let mut st_select = st_trick.clone();
        st_select.step(&data, Action::EndTrickPhase.to_index());
        assert_eq!(st_select.phase, Phase::SelectGlass);

        let mut st_shop = ChallengeState::new(&data, 77);
        st_shop.round = 1;
        st_shop.coins = 500;
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = false;
        st_shop.shop_searches_left = 1;
        st_shop.trip_death_pending = false;
        st_shop.shop_offers = [
            data.find_soul_index_by_id("SOULS_COMMON_BLESSED01"),
            data.find_soul_index_by_id("SOULS_COMMON_DRUNKARD01"),
            None,
        ];
        st_shop.validate(&data).unwrap();

        let mut st_shop_forced = ChallengeState::new(&data, 78);
        st_shop_forced.round = 2;
        st_shop_forced.coins = 0;
        st_shop_forced.phase = Phase::SoulShop;
        st_shop_forced.shop_is_lose = false;
        st_shop_forced.shop_searches_left = 1;
        st_shop_forced.trip_death_pending = false;
        st_shop_forced.shop_offers = [
            data.find_soul_index_by_id("SOULS_COMMON_BLESSED01"),
            None,
            None,
        ];
        st_shop_forced.validate(&data).unwrap();

        let critic = |obs: &[f32], n: usize, out: &mut [Val5]| {
            for i in 0..n {
                let s = obs[i * OBS_DIM] * 0.1 + obs[i * OBS_DIM + 2] * 0.07 + 0.3;
                let c = (s.sin() * 0.25 + 0.5).clamp(0.05, 0.95);
                let n_v = c * 0.4;
                let r = (s.cos() * 0.2 + 0.4).clamp(0.05, 0.95);
                let w = n_v + (1.0 - n_v) * 0.5;
                out[i] = Val5 {
                    c,
                    n: n_v,
                    r,
                    w,
                    m: w * 2.0,
                };
            }
        };
        let actor = |obs: &[f32], mask: &[bool], n: usize, out: &mut [f32]| {
            for row in 0..n {
                let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                o.fill(-1.0e9);
                let mut scores = [0.0f32; NUM_ACTIONS];
                let mut max_s = f32::NEG_INFINITY;
                for (a, &ok) in m.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    let sc = ((a as f32) * 0.37 + obs[row * OBS_DIM + a % 16]).sin();
                    scores[a] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum = 0.0f32;
                for (a, &ok) in m.iter().enumerate() {
                    if ok {
                        sum += (scores[a] - max_s).exp();
                    }
                }
                let lse = max_s + sum.ln();
                for (a, &ok) in m.iter().enumerate() {
                    if ok {
                        o[a] = scores[a] - lse;
                    }
                }
            }
        };

        let states = [
            st_shop.clone(),
            st_trick,
            st_select,
            st_board,
            st_shop_forced,
        ];
        let mut reusable = TreeSearch::new(&data, &states[0], DEFAULT_SEARCH_SIMS, None);
        let mut batch = WaveBatch::new();
        let mut c_out = Vec::new();
        let mut a_out = Vec::new();
        let mut peak_nodes_cap = 0usize;
        let mut peak_edges_cap = 0usize;
        let mut peak_shop_cap = 0usize;

        for (idx, st) in states.iter().enumerate() {
            for explored in [false, true] {
                let mut rng_re = explored.then(|| Rng::new(9001 + idx as u64));
                let mut rng_fr = explored.then(|| Rng::new(9001 + idx as u64));
                reusable.reset(&data, st, DEFAULT_SEARCH_SIMS, rng_re.as_mut());
                assert!(reusable.nodes.capacity() >= peak_nodes_cap);
                assert!(reusable.edges.capacity() >= peak_edges_cap);
                assert!(reusable.shop_nodes.capacity() >= peak_shop_cap);
                while !reusable.is_done() {
                    batch.clear();
                    reusable.prepare_wave(&data, &mut batch);
                    if reusable.is_done() {
                        break;
                    }
                    let nc = batch.critic_rows();
                    let na = batch.actor_rows();
                    c_out.resize(nc, Val5::ZERO);
                    a_out.resize(na * NUM_ACTIONS, 0.0);
                    if nc > 0 {
                        critic(batch.critic_obs(), nc, &mut c_out[..nc]);
                    }
                    if na > 0 {
                        actor(
                            batch.actor_obs(),
                            batch.actor_masks(),
                            na,
                            &mut a_out[..na * NUM_ACTIONS],
                        );
                    }
                    reusable.apply_wave(&data, &c_out[..nc], &a_out[..na * NUM_ACTIONS]);
                    assert!(reusable.nodes.iter().all(|n| n.in_flight == 0));
                }
                peak_nodes_cap = peak_nodes_cap.max(reusable.nodes.capacity());
                peak_edges_cap = peak_edges_cap.max(reusable.edges.capacity());
                peak_shop_cap = peak_shop_cap.max(reusable.shop_nodes.capacity());
                let r_reuse = reusable.finish_ref();
                let r_fresh = run_search_with(
                    &data,
                    st,
                    DEFAULT_SEARCH_SIMS,
                    rng_fr.as_mut(),
                    critic,
                    actor,
                );

                assert_eq!(r_reuse.action, r_fresh.action, "state {idx} exp={explored}");
                assert_eq!(
                    r_reuse.is_choice, r_fresh.is_choice,
                    "state {idx} exp={explored} is_choice"
                );
                assert_eq!(
                    r_reuse.shop_buy_plan, r_fresh.shop_buy_plan,
                    "state {idx} exp={explored} shop_buy_plan"
                );
                assert_eq!(r_reuse.root_eval.c.to_bits(), r_fresh.root_eval.c.to_bits());
                assert_eq!(r_reuse.root_eval.n.to_bits(), r_fresh.root_eval.n.to_bits());
                assert_eq!(r_reuse.root_eval.r.to_bits(), r_fresh.root_eval.r.to_bits());
                assert_eq!(r_reuse.root_eval.w.to_bits(), r_fresh.root_eval.w.to_bits());
                assert_eq!(r_reuse.root_eval.m.to_bits(), r_fresh.root_eval.m.to_bits());
                for a in 0..NUM_ACTIONS {
                    assert_eq!(
                        r_reuse.root_lp[a].to_bits(),
                        r_fresh.root_lp[a].to_bits(),
                        "state {idx} exp={explored} root_lp[{a}]"
                    );
                    assert_eq!(
                        r_reuse.pi_imp[a].to_bits(),
                        r_fresh.pi_imp[a].to_bits(),
                        "state {idx} exp={explored} pi_imp[{a}]"
                    );
                }
                assert_eq!(r_reuse.candidates.len(), r_fresh.candidates.len());
                for (c1, c2) in r_reuse.candidates.iter().zip(r_fresh.candidates.iter()) {
                    assert_eq!(c1.action, c2.action);
                    assert_eq!(c1.equiv_mask, c2.equiv_mask);
                    assert_eq!(c1.visits, c2.visits);
                    assert_eq!(c1.prior.to_bits(), c2.prior.to_bits());
                    assert_eq!(c1.prob.to_bits(), c2.prob.to_bits());
                    assert_eq!(c1.q_vec.c.to_bits(), c2.q_vec.c.to_bits());
                    assert_eq!(c1.q_vec.n.to_bits(), c2.q_vec.n.to_bits());
                    assert_eq!(c1.q_vec.r.to_bits(), c2.q_vec.r.to_bits());
                    assert_eq!(c1.q_vec.w.to_bits(), c2.q_vec.w.to_bits());
                    assert_eq!(c1.q_vec.m.to_bits(), c2.q_vec.m.to_bits());
                }
            }
        }

        // Shared-WaveBatch check (a): identical second tree deduplicates 100% of rows yet had_nn==true.
        batch.clear();
        let mut t1 = TreeSearch::new(&data, &st_shop, DEFAULT_SEARCH_SIMS, None);
        let mut t2 = TreeSearch::new(&data, &st_shop, DEFAULT_SEARCH_SIMS, None);
        t1.prepare_wave(&data, &mut batch);
        let c1 = batch.critic_rows();
        let a1 = batch.actor_rows();
        t2.prepare_wave(&data, &mut batch);
        assert_eq!(batch.critic_rows(), c1);
        assert_eq!(batch.actor_rows(), a1);
        assert!(!t2.is_done());
        c_out.resize(c1, Val5::ZERO);
        a_out.resize(a1 * NUM_ACTIONS, 0.0);
        critic(batch.critic_obs(), c1, &mut c_out);
        actor(batch.actor_obs(), batch.actor_masks(), a1, &mut a_out);
        t1.apply_wave(&data, &c_out, &a_out);
        t2.apply_wave(&data, &c_out, &a_out);
        assert_eq!(t1.finish().action, t2.finish().action);

        // Shared-WaveBatch check (b): forced TripDeath p=1.0 shop completes in prepare_wave (had_nn==false).
        let mut td_data = data.clone();
        td_data.trip_death_chance = 1.0;
        let mut st_td = ChallengeState::new(&td_data, 79);
        st_td.phase = Phase::SoulShop;
        st_td.shop_is_lose = true;
        st_td.trip_death_pending = true;
        st_td.shop_searches_left = 1;
        st_td.coins = 0;
        st_td.shop_offers = [None, None, None];
        batch.clear();
        let mut t_td = TreeSearch::new(&td_data, &st_td, DEFAULT_SEARCH_SIMS, None);
        t_td.prepare_wave(&td_data, &mut batch);
        assert_eq!(batch.critic_rows(), 0);
        assert_eq!(batch.actor_rows(), 0);
        assert!(t_td.is_done());
        t_td.apply_wave(&td_data, &[], &[]);
        assert_eq!(t_td.finish().root_eval, Val5::ZERO);
    }

    #[test]
    fn soul_shop_crn_ignores_depth_between_leave_and_buy_then_leave() {
        let data = GameData::load_default().unwrap();
        let miser_idx = data
            .souls
            .iter()
            .position(|s| s.soul_id == "SOULS_COMMON_MISER01")
            .expect("SOULS_COMMON_MISER01 must exist");
        let mut st = ChallengeState::new(&data, 777);
        st.phase = Phase::SoulShop;
        st.shop_is_lose = false;
        st.shop_searches_left = 0;
        st.trip_death_pending = false;
        st.coins = 200;
        st.shop_offers = [Some(miser_idx), Some(miser_idx), None];

        let root_crn = st.root_crn_seed();
        let leave_d1 =
            expand_chance_outcomes(&data, &st, Action::LeaveSoulShop.to_index(), root_crn, 1);

        let mut after_buy = st.clone();
        after_buy.step(&data, Action::BuySoulOffer(0).to_index());
        assert_eq!(after_buy.phase, Phase::SoulShop);
        let leave_d2 = expand_chance_outcomes(
            &data,
            &after_buy,
            Action::LeaveSoulShop.to_index(),
            root_crn,
            2,
        );

        assert_eq!(leave_d1.len(), leave_d2.len());
        for ((w1, _, s1), (w2, _, s2)) in leave_d1.iter().zip(leave_d2.iter()) {
            assert_eq!(w1.to_bits(), w2.to_bits());
            assert_eq!(
                s1.hand.iter().copied().collect::<Vec<_>>(),
                s2.hand.iter().copied().collect::<Vec<_>>()
            );
            assert_eq!(s1.glass_drinks, s2.glass_drinks);
            assert_eq!(s1.belief, s2.belief);
        }
    }

    #[test]
    fn exact_terminal_policy_handles_large_negative_logs_and_double_fist_r99() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let mut st_dir = ChallengeState::new(&data, 1);
        st_dir.phase = Phase::SelectGlass;
        st_dir.glass_drinks = [d10, d10, d20];
        st_dir.glass_intact = [true; 3];
        st_dir.glass_opened = [true; 3];
        st_dir.glass_mult = [1, 2, 1];
        st_dir.belief = BoardBelief::from_dealt([d10, d10, d20]);
        st_dir.belief.observe_original_slot(0, d10);
        st_dir.belief.observe_original_slot(1, d10);
        st_dir.belief.observe_original_slot(2, d20);
        let mut dir_mask = [false; NUM_ACTIONS];
        st_dir.legal_action_mask(&data, &mut dir_mask);
        let dir_eff = effective_action_mask(&data, &st_dir, &dir_mask);
        for neg in [-1_000.0f32, -1.0e6, -1.0e9] {
            let mut raw_lp = [-1.0e9f32; NUM_ACTIONS];
            raw_lp[24] = neg;
            raw_lp[25] = neg;
            raw_lp[26] = 0.0;
            let classes = build_action_classes(&st_dir, &dir_eff, &raw_lp);
            assert_eq!(classes.len(), 3);
            let members: Vec<_> = classes.iter().map(|c| (c.members, c.members_len)).collect();
            let log_priors: Vec<_> = classes.iter().map(|c| c.log_prior).collect();
            let priors: Vec<_> = classes.iter().map(|c| c.prior).collect();
            let mut log_pi = [0.0f32; 3];
            let mut pi = [0.0f32; 3];
            exact_terminal_policy_into(
                &st_dir,
                &raw_lp,
                &members,
                &log_priors,
                &priors,
                &[1.0, 1.0, 0.0],
                &mut log_pi,
                &mut pi,
            );
            assert!((pi[0] - 0.5).abs() < 1e-6, "neg={neg} pi={pi:?}");
            assert!((pi[1] - 0.5).abs() < 1e-6, "neg={neg} pi={pi:?}");
            assert_eq!(pi[2], 0.0);
            let sum: f32 = pi.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "neg={neg} sum={sum}");
        }

        let mut st = ChallengeState::new(&data, 1);
        st.round = 99;
        st.player_level = 20;
        st.player_alcohol = 30;
        st.player_alcohol_max = 34;
        st.lp = 0;
        st.max_lp = 3;
        st.total_busts = 3;
        st.fam_alcohol = 384;
        st.fam_alcohol_max = 387;
        st.active_fam_rules = 0;
        st.hand = HandBuf::new();
        st.glass_drinks = [d10, d10, d20];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.glass_mult = [1, 2, 1];
        st.belief = BoardBelief::from_dealt([d10, d10, d20]);
        st.belief.observe_original_slot(0, d10);
        st.belief.observe_original_slot(1, d10);
        st.belief.observe_original_slot(2, d20);
        st.phase = Phase::SelectGlass;
        st.double_fist_remaining = 2;
        st.double_fist_proc_pct = 0;
        st.first_player_pick = None;

        let mut is_root = true;
        let res = run_search_with(
            &data,
            &st,
            MIN_SEARCH_SIMS,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, mask, n, out| {
                for row in 0..n {
                    let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if is_root && m[24] && m[25] && m[26] {
                        o[24] = -1.0e9;
                        o[25] = -1.0e9;
                        o[26] = 0.0;
                        is_root = false;
                    } else {
                        for (a, &ok) in m.iter().enumerate() {
                            if ok {
                                o[a] = 0.0;
                            }
                        }
                    }
                }
            },
        );
        validate_search_decision(&res).unwrap();
        assert!(
            (res.pi_imp[24] - 0.5).abs() < 1e-6,
            "pi_imp={:?} cands={:?}",
            &res.pi_imp[24..27],
            res.candidates
        );
        assert!(
            (res.pi_imp[25] - 0.5).abs() < 1e-6,
            "pi_imp={:?} cands={:?}",
            &res.pi_imp[24..27],
            res.candidates
        );
        assert_eq!(res.pi_imp[26], 0.0);
    }

    #[test]
    fn clean_selection_tie_breaks_by_action_and_handles_nan_q_and_equal_q_parity() {
        let data = GameData::load_default().unwrap();
        let blessed = data
            .find_soul_index_by_id("SOULS_COMMON_BLESSED01")
            .unwrap();
        let drunkard = data
            .find_soul_index_by_id("SOULS_COMMON_DRUNKARD01")
            .unwrap();
        let miser = data.find_soul_index_by_id("SOULS_COMMON_MISER01").unwrap();

        // E03a: exact dyadic score tie (50 * 2^-7 = 0.390625) with higher Q on 45 picks 44.
        let mut lp_out = [0.0f32; 3];
        let mut pi_out = [0.0f32; 3];
        let log_priors = [0.0f32, -0.390625, -2.0];
        let priors = [0.0f32.exp(), (-0.390625f32).exp(), (-2.0f32).exp()];
        compute_improved_policy_into(
            &log_priors,
            &priors,
            &[0.0, 0.0078125, 0.0],
            &[1, 1, 1],
            0.0,
            &mut lp_out,
            &mut pi_out,
        );
        assert_eq!(lp_out[0].to_bits(), lp_out[1].to_bits());
        assert_eq!(
            select_clean_class_idx(&[44, 45, 47], &[44, 44, 47], &lp_out),
            0
        );

        // E03b: +NaN in q_vals falls back to prior and picks 44 (never 45).
        let u_p = 1.0f32 / 3.0;
        let u_lp = u_p.ln();
        compute_improved_policy_into(
            &[u_lp, u_lp, u_lp],
            &[u_p, u_p, u_p],
            &[0.0, f32::NAN, 0.0],
            &[1, 1, 1],
            0.0,
            &mut lp_out,
            &mut pi_out,
        );
        assert_eq!(lp_out, [u_lp, u_lp, u_lp]);
        assert_eq!(
            select_clean_class_idx(&[44, 45, 47], &[44, 44, 47], &lp_out),
            0
        );

        // E04: equal Q on exact bit pattern [0.10, 0.37, 0.03, 0.50].map(ln).
        // Under shifted f64 logsumexp, Leave (exp(0xbf317218)) strictly exceeds the Buy sum,
        // so both select_greedy_action and run_search_with agree on 47 with zero drift.
        let mut st = ChallengeState::new(&data, 905);
        st.phase = Phase::SoulShop;
        st.shop_is_lose = false;
        st.trip_death_pending = false;
        st.shop_searches_left = 1;
        st.coins = 999;
        st.shop_offers = [Some(blessed), Some(drunkard), Some(miser)];
        st.validate(&data).unwrap();

        let mut raw_lp = [-1.0e9f32; NUM_ACTIONS];
        raw_lp[44] = f32::from_bits(0xc013_5d8e);
        raw_lp[45] = f32::from_bits(0xbf7e_8751);
        raw_lp[46] = f32::from_bits(0xc060_6b72);
        raw_lp[47] = f32::from_bits(0xbf31_7218);
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        let eff = effective_action_mask(&data, &st, &mask);
        let greedy = crate::select_greedy_action(&st, &raw_lp, &eff);
        assert_eq!(greedy, 47);
        let srch = run_search_with(
            &data,
            &st,
            DEFAULT_SEARCH_SIMS,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.5,
                    n: 0.25,
                    r: 0.3,
                    w: 0.7,
                    m: 1.0,
                });
            },
            |_obs, m_flat, n, out| {
                for row in 0..n {
                    let m = &m_flat[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if m[44] && m[45] && m[46] && m[47] {
                        o[44] = raw_lp[44];
                        o[45] = raw_lp[45];
                        o[46] = raw_lp[46];
                        o[47] = raw_lp[47];
                    } else {
                        for (a, &ok) in m.iter().enumerate() {
                            if ok {
                                o[a] = 0.0;
                            }
                        }
                    }
                }
            },
        );
        assert_eq!(srch.action, greedy);

        // Equal-Q [0.25, 0.125, 0.125, 0.50].map(f32::ln): f32::ln rounds Leave slightly above
        // the Buy sum in exact f64, so both greedy and search pick 47 and preserve prior bits.
        let mut tie_lp = [-1.0e9f32; NUM_ACTIONS];
        tie_lp[44] = 0.25f32.ln();
        tie_lp[45] = 0.125f32.ln();
        tie_lp[46] = 0.125f32.ln();
        tie_lp[47] = 0.50f32.ln();
        let greedy_tie = crate::select_greedy_action(&st, &tie_lp, &eff);
        assert_eq!(greedy_tie, 47);
        let cls_tie = build_action_classes(&st, &eff, &tie_lp);
        let srch_tie = run_search_with(
            &data,
            &st,
            DEFAULT_SEARCH_SIMS,
            None,
            |_obs, n, out| {
                out[..n].fill(Val5 {
                    c: 0.5,
                    n: 0.25,
                    r: 0.3,
                    w: 0.7,
                    m: 1.0,
                });
            },
            |_obs, m_flat, n, out| {
                for row in 0..n {
                    let m = &m_flat[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if m[44] && m[45] && m[46] && m[47] {
                        o[44] = tie_lp[44];
                        o[45] = tie_lp[45];
                        o[46] = tie_lp[46];
                        o[47] = tie_lp[47];
                    } else {
                        for (a, &ok) in m.iter().enumerate() {
                            if ok {
                                o[a] = 0.0;
                            }
                        }
                    }
                }
            },
        );
        assert_eq!(srch_tie.action, greedy_tie);
        for c in &cls_tie {
            assert_eq!(
                srch_tie.pi_imp[c.rep].to_bits(),
                c.prior.to_bits(),
                "equal-Q search pi_imp drifted from prior at action {}",
                c.rep
            );
        }
    }

    #[test]
    fn empty_edge_non_terminal_child_does_not_propagate_exact_terminal() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::TrickPhase;
        st.glass_drinks = [d10, d10, d20];
        st.glass_intact = [true, false, false];
        st.glass_opened = [false, false, false];
        st.first_player_pick = Some(0);
        st.player_alcohol = 10;
        st.player_alcohol_max = 20;
        st.trick_coin_cost = 0;
        st.belief = BoardBelief::from_dealt([d10, d10, d20]);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
            remain_turns: -1,
            sealed: false,
        }]);

        let mut tree = TreeSearch::new(&data, &st, MIN_SEARCH_SIMS, None);
        let mut batch = WaveBatch::new();
        while !tree.is_done() {
            batch.clear();
            tree.prepare_wave(&data, &mut batch);
            if tree.is_done() {
                break;
            }
            let nc = batch.critic_rows();
            let na = batch.actor_rows();
            let mut c_out = vec![Val5::ZERO; nc];
            for (row, dst) in c_out.iter_mut().enumerate().take(nc) {
                let c = 0.5 + 1.0e-5 * batch.critic_obs()[row * OBS_DIM + 40];
                *dst = Val5 {
                    c,
                    n: 0.0,
                    r: 0.0,
                    w: 0.0,
                    m: 0.0,
                };
            }
            let mut a_out = vec![-1.0e9f32; na * NUM_ACTIONS];
            for row in 0..na {
                let m = &batch.actor_masks()[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                for (a, &ok) in m.iter().enumerate() {
                    if ok {
                        a_out[row * NUM_ACTIONS + a] = 0.0;
                    }
                }
            }
            tree.apply_wave(&data, &c_out, &a_out);
        }
        assert!(!tree.nodes[0].exact_terminal);
        let res = tree.finish();
        assert_eq!(res.candidates.len(), 2);
        for c in &res.candidates {
            assert!(
                (0.45..=0.55).contains(&c.prob),
                "expected smooth policy on empty non-terminal child, got {}",
                c.prob
            );
        }
    }

    #[test]
    fn wide_trick_phase_expands_all_root_classes_in_wave1_with_clean_in_flight() {
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 123);
        st.phase = Phase::TrickPhase;
        st.round = 10;
        st.player_alcohol = 20;
        st.player_alcohol_max = 100;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        st.coins = 500;
        st.trick_coin_cost = 0;
        st.glass_drinks = [d10, d10, d20];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1, 2, 3];
        st.belief = BoardBelief::from_dealt([d10, d10, d20]);
        st.skill_ranks[TRICK_HEAVEN_OR_HELL] = 1;
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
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
            HandCard {
                kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        let mut legal = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut legal);
        let eff = effective_action_mask(&data, &st, &legal);
        let expected_reps: Vec<usize> = collect_action_class_members(&st, &eff)
            .into_iter()
            .map(|c| c.rep())
            .collect();
        assert!(
            expected_reps.len() >= 19,
            "expected >= 19 classes, got {} ({expected_reps:?})",
            expected_reps.len()
        );

        for sims in [MIN_SEARCH_SIMS, DEFAULT_SEARCH_SIMS] {
            let mut tree = TreeSearch::new(&data, &st, sims, None);
            let mut batch = WaveBatch::new();
            let mut wave = 0usize;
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
                wave += 1;
                assert!(tree.nodes.iter().all(|n| n.in_flight == 0));
                assert!(tree.edges.iter().all(|e| e.in_flight == 0));
                assert!(tree.outcomes.iter().all(|o| o.in_flight == 0));
                if wave == 1 {
                    let root_edges = node_edges(&tree.nodes[0], &tree.edges);
                    let got_reps: Vec<usize> = root_edges.iter().map(|e| e.action).collect();
                    assert_eq!(got_reps, expected_reps);
                    assert!(root_edges.iter().all(|e| e.visits == 1));
                    assert_eq!(tree.spent, expected_reps.len());
                }
            }
            assert_eq!(
                tree.spent, sims,
                "open wide root must consume full budget {sims}"
            );
        }
    }

    #[test]
    fn exact_terminal_preserves_symmetric_multiplicity_under_large_suboptimal_prior() {
        // R2-01: End (2) loses with raw lp 0.0 while optimal Pukey Kiss (7) and symmetric Check
        // class {9,10,11} share raw lp -1e9. Recomputing priors on optimal members restores 1:3.
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let d20 = data.find_drink_index_by_id(20).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 1);
        st.round = 99;
        st.player_level = 20;
        st.player_alcohol = 33;
        st.player_alcohol_max = 34;
        st.fam_alcohol = 381;
        st.fam_alcohol_max = 387;
        st.lp = 0;
        st.max_lp = 3;
        st.total_busts = 3;
        st.active_fam_rules = 0;
        st.trick_coin_cost = 0;
        st.phase = Phase::TrickPhase;
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_PUKEY_KISS as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        st.glass_drinks = [d10, d20, d20];
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_mult = [1; 3];
        st.belief = BoardBelief::from_dealt([d10, d20, d20]);
        st.validate(&data).unwrap();

        let mut is_root = true;
        let res = run_search_with(
            &data,
            &st,
            MIN_SEARCH_SIMS,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, mask, n, out| {
                for row in 0..n {
                    let m = &mask[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if is_root && m[2] && m[7] && m[9] && m[10] && m[11] {
                        o[2] = 0.0;
                        o[7] = -1.0e9;
                        o[9] = -1.0e9;
                        o[10] = -1.0e9;
                        o[11] = -1.0e9;
                        is_root = false;
                    } else {
                        for (a, &ok) in m.iter().enumerate() {
                            if ok {
                                o[a] = 0.0;
                            }
                        }
                    }
                }
            },
        );
        validate_search_decision(&res).unwrap();
        assert_eq!(res.action, 9, "cands={:?}", res.candidates);
        assert_eq!(res.pi_imp[2], 0.0);
        assert!(
            (res.pi_imp[7] - 0.25).abs() < 1e-6,
            "pi_imp[7]={}",
            res.pi_imp[7]
        );
        for (slot, &p) in res.pi_imp.iter().enumerate().take(12).skip(9) {
            assert!((p - 0.25).abs() < 1e-6, "pi_imp[{slot}]={p}");
        }
        let check_cand = res.candidates.iter().find(|c| c.action == 9).unwrap();
        let kiss_cand = res.candidates.iter().find(|c| c.action == 7).unwrap();
        assert!((check_cand.prob - 0.75).abs() < 1e-6);
        assert!((kiss_cand.prob - 0.25).abs() < 1e-6);
    }

    #[test]
    fn exact_terminal_all_tied_root_copies_prior_bits_without_renormalization() {
        // R2-02: all five classes win on R99 with identical Q; copying canonical priors avoids
        // the 1-ULP re-normalization flip from greedy action 16 (Breakthrough) to 2 (End).
        let data = GameData::load_default().unwrap();
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;
        let mut st = ChallengeState::new(&data, 1);
        st.round = 99;
        st.player_level = 20;
        st.player_alcohol = 10;
        st.player_alcohol_max = 34;
        st.fam_alcohol = 386;
        st.fam_alcohol_max = 387;
        st.lp = 0;
        st.max_lp = 3;
        st.total_busts = 3;
        st.active_fam_rules = 0;
        st.trick_coin_cost = 0;
        st.phase = Phase::TrickPhase;
        st.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        st.glass_drinks = [d10, d10, d10];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.glass_mult = [1, 2, 3];
        st.belief = BoardBelief::from_dealt([d10, d10, d10]);
        st.belief.observe_original_slot(0, d10);
        st.belief.observe_original_slot(1, d10);
        st.belief.observe_original_slot(2, d10);
        st.validate(&data).unwrap();

        let mut raw_lp = [-1.0e9f32; NUM_ACTIONS];
        let root_acts = [2usize, 5, 15, 16, 17];
        let root_logs = [
            0xbf64_052fu32,
            0xbfdc_044c,
            0xc07d_0f43,
            0xbfbb_bea3,
            0xbfea_2845,
        ];
        for (&a, &bits) in root_acts.iter().zip(&root_logs) {
            raw_lp[a] = f32::from_bits(bits);
        }
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        let eff = effective_action_mask(&data, &st, &mask);
        let classes = build_action_classes(&st, &eff, &raw_lp);
        assert_eq!(
            classes.iter().map(|c| c.rep).collect::<Vec<_>>(),
            root_acts.to_vec()
        );
        let greedy = crate::select_greedy_action(&st, &raw_lp, &eff);
        assert_eq!(greedy, 16);

        let mut is_root = true;
        let res = run_search_with(
            &data,
            &st,
            MIN_SEARCH_SIMS,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, m_flat, n, out| {
                for row in 0..n {
                    let m = &m_flat[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    let o = &mut out[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
                    o.fill(-1.0e9);
                    if is_root && root_acts.iter().all(|&a| m[a]) {
                        o.copy_from_slice(&raw_lp);
                        is_root = false;
                    } else {
                        for (a, &ok) in m.iter().enumerate() {
                            if ok {
                                o[a] = 0.0;
                            }
                        }
                    }
                }
            },
        );
        validate_search_decision(&res).unwrap();
        assert_eq!(res.action, 16);
        for c in &classes {
            assert_eq!(
                res.pi_imp[c.rep].to_bits(),
                c.prior.to_bits(),
                "all-tied exact terminal drifted at action {}",
                c.rep
            );
        }
    }

    #[test]
    fn validate_search_decision_checks_forced_terminal_and_tight_sum_tolerance() {
        let data = GameData::load_default().unwrap();
        let mut st_forced = ChallengeState::new(&data, 78);
        st_forced.round = 2;
        st_forced.coins = 0;
        st_forced.phase = Phase::SoulShop;
        st_forced.shop_is_lose = false;
        st_forced.shop_searches_left = 1;
        st_forced.trip_death_pending = false;
        st_forced.shop_offers = [
            data.find_soul_index_by_id("SOULS_COMMON_BLESSED01"),
            None,
            None,
        ];
        st_forced.validate(&data).unwrap();

        let forced_ok = run_search_with(
            &data,
            &st_forced,
            MIN_SEARCH_SIMS,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, _m, n, out| out[..n * NUM_ACTIONS].fill(0.0),
        );
        assert!(!forced_ok.is_choice);
        assert_eq!(forced_ok.candidates.len(), 1);
        assert_eq!(forced_ok.pi_imp[47], 1.0);
        assert!(validate_search_decision(&forced_ok).is_ok());

        let mut forced_nan = forced_ok.clone();
        forced_nan.pi_imp[47] = f32::NAN;
        assert!(validate_search_decision(&forced_nan).is_err());

        let mut forced_neg = forced_ok.clone();
        forced_neg.pi_imp[47] = -0.1;
        assert!(validate_search_decision(&forced_neg).is_err());

        let mut forced_zero = forced_ok.clone();
        forced_zero.pi_imp.fill(0.0);
        assert!(validate_search_decision(&forced_zero).is_err());

        let mut st_term = ChallengeState::new(&data, 79);
        st_term.phase = Phase::Terminal { cleared: true };
        let term_ok = run_search_with(
            &data,
            &st_term,
            MIN_SEARCH_SIMS,
            None,
            |_obs, n, out| out[..n].fill(Val5::ZERO),
            |_obs, _m, n, out| out[..n * NUM_ACTIONS].fill(0.0),
        );
        assert!(!term_ok.is_choice);
        assert!(term_ok.candidates.is_empty());
        assert!(validate_search_decision(&term_ok).is_ok());

        let mut term_nan = term_ok.clone();
        term_nan.pi_imp[0] = f32::NAN;
        assert!(validate_search_decision(&term_nan).is_err());

        let mut term_one = term_ok.clone();
        term_one.pi_imp[0] = 1.0;
        assert!(validate_search_decision(&term_one).is_err());

        let mut choice_bad_sum = forced_ok;
        choice_bad_sum.is_choice = true;
        choice_bad_sum.candidates.push(ActionCandidate {
            action: 44,
            equiv_mask: 0,
            prior: 0.5,
            prob: 0.5,
            q_vec: Val5::ZERO,
            visits: 1,
        });
        choice_bad_sum.pi_imp.fill(0.0);
        choice_bad_sum.pi_imp[44] = 0.5;
        choice_bad_sum.pi_imp[47] = 0.5005;
        assert!(validate_search_decision(&choice_bad_sum).is_err());
    }
}
