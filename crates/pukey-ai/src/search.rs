use pukey_sim::action::CardKind;
use pukey_sim::data::NUM_DRINKS;
use pukey_sim::{
    Action, ChallengeState, GLOBAL_DIM, GameData, NUM_ACTIONS, OBS_DIM, Phase, Rng, SLOT_DIM,
    SLOT_FIRST_PICK_OFFSET, SLOT_INTACT_OFFSET, SLOT_P_BUST_OFFSET,
};

use crate::cpu_infer::{CpuNet, CpuScratch};
use crate::model::select_greedy_action;

// Heuristic Zero-Death risk tie-breaking & phase-aware KL search calibration:
// `KL_TAU_COMBAT = 2.0` keeps 4-ply tactical search calibrated without chasing critic noise,
// while softer `KL_TAU_MACRO = 3.0` shields multi-round SoulShop/BoardReroll policy from 1-step noise.
const W_ND: f32 = 25.0;
const W_BUST: f32 = 200.0;
const KL_TAU_COMBAT: f32 = 2.0;
const KL_TAU_MACRO: f32 = 3.0;
const BUST_EPS: f32 = 1e-4;

#[inline]
fn phase_kl_tau(phase: Phase) -> f32 {
    match phase {
        Phase::TrickPhase | Phase::SelectGlass => KL_TAU_COMBAT,
        _ => KL_TAU_MACRO,
    }
}

const MAX_TRICK_ROOT_EXTRA_PLIES: usize = 3; // Total 4 plies (root + 3 frontier plies)
const MAX_LOOKAHEAD_TRICK_PLIES: usize = 2; // 2 trick plies after BoardReroll / FamSuggest / Discard
const MAX_TRICK_FRONTIER_PER_PLY: usize = 48;
const MAX_KEPT_MULTISETS: usize = 64;
const RESETTING_SHOT_ROOT_K: usize = 6;
const RESETTING_SHOT_INNER_K: usize = 3;
const FAM_CHANGE_TOP_K: usize = 6;

pub struct SearchDecision {
    pub action: usize,
    pub pi: [f32; NUM_ACTIONS],
    pub root_lp: [f32; NUM_ACTIONS],
    pub disagreed: bool,
    pub low_conf: bool,
    pub has_bust_risk: bool,
}

#[derive(Clone, Copy)]
struct TreeEval {
    bust: f32,
    p_nd: f32,
    q: f32,
}

impl TreeEval {
    #[inline]
    fn utility(self) -> f32 {
        W_ND * self.p_nd + self.q - W_BUST * self.bust
    }
}

enum SearchNode {
    Placeholder,
    Terminal(TreeEval),
    BustLeaf(usize),
    Leaf(usize),
    Frontier(usize),
    Chance(Vec<(f32, f32, f32, SearchNode)>),
    Max(Vec<SearchNode>),
}

type SlotSig = (bool, bool, i32, bool, [i64; NUM_DRINKS]);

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

/// Selects the search-optimal legal action using Expectimax with fast early-exit shortcuts enabled.
pub fn select_best_action(data: &GameData, cpu_net: &CpuNet, state: &ChallengeState) -> usize {
    select_action_internal(data, cpu_net, state, true).action
}

/// Computes exact unshort-circuited search targets and KL policy `pi` for distillation & diagnostics.
pub fn select_action_for_distill(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
) -> SearchDecision {
    select_action_internal(data, cpu_net, state, false)
}

fn select_action_internal(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    allow_fast_exit: bool,
) -> SearchDecision {
    let mut mask = [false; NUM_ACTIONS];
    state.legal_action_mask(data, &mut mask);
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

    let mut obs = [0.0f32; OBS_DIM];
    state.write_obs(data, &mut obs);
    let mut lp = [0.0f32; NUM_ACTIONS];
    let mut scratch = CpuScratch::new();
    cpu_net.infer_actor_one(&obs, &mask, &mut lp, &mut scratch);

    let (action, pi) = match state.phase {
        Phase::SelectGlass => search_select_glass(data, cpu_net, state, &legal, &mask, &lp),
        Phase::TrickPhase => search_trick_phase(data, cpu_net, state, &obs, &mask, &lp),
        Phase::BoardReroll => {
            search_board_reroll(data, cpu_net, state, &mask, &lp, allow_fast_exit)
        }
        Phase::FamRuleSuggest => search_fam_rule_suggest(data, cpu_net, state, &mask, &lp),
        Phase::DiscardExcess => search_discard_excess(data, cpu_net, state, &legal, &mask, &lp),
        Phase::SoulShop => search_soul_shop(data, cpu_net, state, &mask, &lp),
        Phase::Terminal { .. } => (legal[0], one_hot_action(legal[0])),
    };

    let pol_act = select_greedy_action(&lp, &mask);
    let equiv_chosen = symmetric_equiv_actions(state, &mask, action);
    let disagreed = !equiv_chosen.contains(&pol_act);
    // Heuristic DAgger criticality gate: mark states whose symmetry-class policy mass < 0.85
    // as low-confidence for search distillation up-weighting.
    let class_lps: Vec<f32> = equiv_chosen.iter().map(|&a| lp[a]).collect();
    let low_conf = logsumexp_slice(&class_lps).exp() < 0.85;
    let has_bust_risk = state.is_board_phase() && board_bust_risk(&obs).1 > 0.0;
    SearchDecision {
        action,
        pi,
        root_lp: lp,
        disagreed,
        low_conf,
        has_bust_risk,
    }
}

#[inline]
fn terminal_or_bust_node(
    root_busts: u16,
    st: &ChallengeState,
    leaf_states: &mut Vec<ChallengeState>,
) -> Option<SearchNode> {
    if matches!(st.phase, Phase::Terminal { cleared: false }) {
        Some(SearchNode::Terminal(TreeEval {
            bust: 1.0,
            p_nd: 0.0,
            q: 0.0,
        }))
    } else if matches!(st.phase, Phase::Terminal { cleared: true }) {
        // Critic `P_nodeath` predicts P(clear with zero FURTHER busts from search root);
        // any in-tree bust already returned `BustLeaf`, so reaching cleared Terminal => p_nd = 1.0.
        Some(SearchNode::Terminal(TreeEval {
            bust: 0.0,
            p_nd: 1.0,
            q: 0.0,
        }))
    } else if st.total_busts > root_busts {
        let idx = leaf_states.len();
        leaf_states.push(st.clone());
        Some(SearchNode::BustLeaf(idx))
    } else {
        None
    }
}

#[inline]
fn push_leaf(leaf_states: &mut Vec<ChallengeState>, st: ChallengeState) -> SearchNode {
    let idx = leaf_states.len();
    leaf_states.push(st);
    SearchNode::Leaf(idx)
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

fn slot_signature(st: &ChallengeState, slot: usize) -> SlotSig {
    let dist = st.belief.slot_drink_distribution(slot);
    let mut q = [0i64; NUM_DRINKS];
    for (i, &p) in dist.iter().enumerate() {
        q[i] = (p * 1_000_000.0).round() as i64;
    }
    (
        st.glass_intact[slot],
        st.glass_opened[slot],
        st.glass_mult[slot],
        st.first_player_pick == Some(slot),
        q,
    )
}

/// Returns all legal actions sharing the exact symmetry equivalence class with `act`.
fn symmetric_equiv_actions(state: &ChallengeState, mask: &[bool], act: usize) -> Vec<usize> {
    if (9..=23).contains(&act) {
        let family = (act - 9) / 3;
        let base = 9 + family * 3;
        let sig = slot_signature(state, (act - 9) % 3);
        let equiv: Vec<usize> = (base..base + 3)
            .filter(|&a2| mask[a2] && slot_signature(state, (a2 - 9) % 3) == sig)
            .collect();
        if !equiv.is_empty() {
            return equiv;
        }
    } else if (24..=26).contains(&act) {
        let sig = slot_signature(state, act - 24);
        let equiv: Vec<usize> = (24..=26)
            .filter(|&a2| mask[a2] && slot_signature(state, a2 - 24) == sig)
            .collect();
        if !equiv.is_empty() {
            return equiv;
        }
    }
    vec![act]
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

fn trick_root_candidates(
    data: &GameData,
    state: &ChallengeState,
    obs: &[f32],
    lp: &[f32],
    mask: &[bool],
) -> Vec<usize> {
    let mut legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&i| mask[i]).collect();
    legal.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    let dedup = filter_symmetric_trick_actions(state, &legal);

    let mut out: Vec<usize> = dedup.iter().copied().take(4).collect();
    let mut maybe_push = |a: usize| {
        if mask[a] && !out.contains(&a) {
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
        if state.cool_off_uses + 1 < data.self_destruct_use_count {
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
    let mut legal: Vec<usize> = (0..NUM_ACTIONS)
        .filter(|&i| mask[i] && (!is_last_ply || i != reset_act))
        .collect();
    legal.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
    let dedup = filter_symmetric_trick_actions(state, &legal);

    let mut out: Vec<usize> = dedup.into_iter().take(2).collect();
    let mut maybe_push = |a: usize| {
        if mask[a] && (!is_last_ply || a != reset_act) && !out.contains(&a) {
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
        for r in [9..12, 18..21] {
            if let Some(a) = best_slot_in_range(mask, lp, r) {
                maybe_push(a);
            }
        }
    }
    if min_bust > 0.0 {
        if !is_last_ply {
            maybe_push(reset_act);
        }
        maybe_push(Action::UsePukeyKiss.to_index());
        if state.cool_off_uses + 1 < data.self_destruct_use_count {
            maybe_push(Action::UseCoolOff.to_index());
        }
        if let Some(a) = best_slot_in_range(mask, lp, 15..18) {
            maybe_push(a);
        }
    }
    filter_symmetric_trick_actions(state, &out)
}

fn expand_glass_decision(
    data: &GameData,
    st: &ChallengeState,
    steps_taken: u8,
    root_busts: u16,
    root_crn: u64,
    leaf_states: &mut Vec<ChallengeState>,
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
            root_busts,
            root_crn,
            leaf_states,
        ));
    }
    SearchNode::Max(children)
}

fn expand_glass_action(
    data: &GameData,
    st: &ChallengeState,
    action: usize,
    steps_taken: u8,
    root_busts: u16,
    root_crn: u64,
    leaf_states: &mut Vec<ChallengeState>,
) -> SearchNode {
    let branches = st.belief_select_glass_branches(data, action, root_crn);
    let mut children = Vec::with_capacity(branches.len());
    for (prob, next_st) in branches {
        let (r, g) = st.transition_reward_gamma(data, &next_st);
        let node = if let Some(term) = terminal_or_bust_node(root_busts, &next_st, leaf_states) {
            term
        } else if next_st.phase == Phase::SelectGlass && steps_taken < 2 {
            expand_glass_decision(
                data,
                &next_st,
                steps_taken + 1,
                root_busts,
                root_crn,
                leaf_states,
            )
        } else {
            push_leaf(leaf_states, next_st)
        };
        children.push((prob, r, g, node));
    }
    SearchNode::Chance(children)
}

fn close_trick_by_end(
    data: &GameData,
    st: &ChallengeState,
    root_busts: u16,
    root_crn: u64,
    leaf_states: &mut Vec<ChallengeState>,
) -> SearchNode {
    let end_br = st.belief_trick_branches(data, Action::EndTrickPhase.to_index(), root_crn, 1);
    let (_, st_glass) = end_br.into_iter().next().expect("EndTrickPhase branch");
    let (r, g) = st.transition_reward_gamma(data, &st_glass);
    let inner = if let Some(term) = terminal_or_bust_node(root_busts, &st_glass, leaf_states) {
        term
    } else if st_glass.phase == Phase::SelectGlass {
        expand_glass_decision(data, &st_glass, 1, root_busts, root_crn, leaf_states)
    } else {
        push_leaf(leaf_states, st_glass)
    };
    SearchNode::Chance(vec![(1.0, r, g, inner)])
}

#[derive(Default)]
struct SearchTreeBufs {
    frontier_queue: Vec<FrontierItem>,
    frontier_nodes: Vec<SearchNode>,
    leaf_states: Vec<ChallengeState>,
}

/// Steps `next_st` past `Phase::BoardReroll` (AcceptBoard) and queues it into `bufs.frontier_queue`
/// under `root_idx` if it enters `Phase::TrickPhase`.
fn advance_to_trick_frontier(
    data: &GameData,
    parent: &ChallengeState,
    mut next_st: ChallengeState,
    root_busts: u16,
    root_idx: usize,
    bufs: &mut SearchTreeBufs,
) -> (f32, f32, SearchNode) {
    let (r1, g1) = parent.transition_reward_gamma(data, &next_st);
    if let Some(term) = terminal_or_bust_node(root_busts, &next_st, &mut bufs.leaf_states) {
        return (r1, g1, term);
    }
    if next_st.phase == Phase::BoardReroll {
        let prev = next_st.clone();
        next_st.step(data, Action::AcceptBoard.to_index());
        let (r2, g2) = prev.transition_reward_gamma(data, &next_st);
        let node = if let Some(term) =
            terminal_or_bust_node(root_busts, &next_st, &mut bufs.leaf_states)
        {
            term
        } else if next_st.phase == Phase::TrickPhase {
            reserve_frontier(
                &mut bufs.frontier_queue,
                &mut bufs.frontier_nodes,
                root_idx,
                next_st,
            )
        } else {
            push_leaf(&mut bufs.leaf_states, next_st)
        };
        (r1 + g1 * r2, g1 * g2, node)
    } else if next_st.phase == Phase::TrickPhase {
        (
            r1,
            g1,
            reserve_frontier(
                &mut bufs.frontier_queue,
                &mut bufs.frontier_nodes,
                root_idx,
                next_st,
            ),
        )
    } else {
        (r1, g1, push_leaf(&mut bufs.leaf_states, next_st))
    }
}

/// Multi-ply iterative batched `TrickPhase` frontier expander using actor-only `CpuNet`.
/// Balances `MAX_TRICK_FRONTIER_PER_PLY` round-robin across `root_idx` branches so late branches
/// receive equal expansion depth instead of tail truncation.
fn resolve_trick_frontiers(
    data: &GameData,
    cpu_net: &CpuNet,
    root_busts: u16,
    root_crn: u64,
    max_extra_plies: usize,
    bufs: &mut SearchTreeBufs,
) {
    let mut current_queue = std::mem::take(&mut bufs.frontier_queue);
    for ply in 0..max_extra_plies {
        if current_queue.is_empty() {
            break;
        }
        let is_last_ply = ply + 1 == max_extra_plies;
        if current_queue.len() > MAX_TRICK_FRONTIER_PER_PLY {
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
            for item in current_queue.drain(MAX_TRICK_FRONTIER_PER_PLY..) {
                bufs.frontier_nodes[item.slot_id] = close_trick_by_end(
                    data,
                    &item.state,
                    root_busts,
                    root_crn,
                    &mut bufs.leaf_states,
                );
            }
        }

        let nf = current_queue.len();
        let mut f_obs = vec![0.0f32; nf * OBS_DIM];
        let mut f_mask = vec![false; nf * NUM_ACTIONS];
        let mut f_lp = vec![0.0f32; nf * NUM_ACTIONS];
        for (i, item) in current_queue.iter().enumerate() {
            debug_assert_eq!(item.state.phase, Phase::TrickPhase);
            item.state
                .write_obs(data, &mut f_obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
            item.state
                .legal_action_mask(data, &mut f_mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
        }
        cpu_net.infer_batch_actor(&f_obs, &f_mask, nf, &mut f_lp);

        let ply_crn = root_crn ^ ((ply as u64 + 1).wrapping_mul(0x1000_0000_01b3));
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
                    let (r, g) = item.state.transition_reward_gamma(data, &next_st);
                    let node = if let Some(term) =
                        terminal_or_bust_node(root_busts, &next_st, &mut bufs.leaf_states)
                    {
                        term
                    } else if next_st.phase == Phase::SelectGlass {
                        expand_glass_decision(
                            data,
                            &next_st,
                            1,
                            root_busts,
                            root_crn,
                            &mut bufs.leaf_states,
                        )
                    } else if next_st.phase == Phase::TrickPhase {
                        if is_last_ply {
                            close_trick_by_end(
                                data,
                                &next_st,
                                root_busts,
                                root_crn,
                                &mut bufs.leaf_states,
                            )
                        } else {
                            reserve_frontier(
                                &mut next_queue,
                                &mut bufs.frontier_nodes,
                                item.root_idx,
                                next_st,
                            )
                        }
                    } else {
                        push_leaf(&mut bufs.leaf_states, next_st)
                    };
                    chance_children.push((prob, r, g, node));
                }
                max_children.push(SearchNode::Chance(chance_children));
            }
            bufs.frontier_nodes[item.slot_id] = SearchNode::Max(max_children);
        }

        current_queue = next_queue;
    }

    for item in current_queue {
        bufs.frontier_nodes[item.slot_id] = close_trick_by_end(
            data,
            &item.state,
            root_busts,
            root_crn,
            &mut bufs.leaf_states,
        );
    }
}

fn search_select_glass(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    legal: &[usize],
    mask: &[bool],
    lp: &[f32],
) -> (usize, [f32; NUM_ACTIONS]) {
    let root_busts = state.total_busts;
    let root_crn = state.root_crn_seed();
    let mut seen: Vec<SlotSig> = Vec::with_capacity(3);
    let mut root_branches = Vec::with_capacity(3);
    let mut leaf_states = Vec::new();
    for &act in legal {
        let sig = slot_signature(state, act - 24);
        if seen.contains(&sig) {
            continue;
        }
        seen.push(sig);
        let node = expand_glass_action(data, state, act, 1, root_busts, root_crn, &mut leaf_states);
        root_branches.push((act, node));
    }
    pick_best_from_nodes(
        data,
        cpu_net,
        state,
        mask,
        lp,
        root_branches,
        leaf_states,
        &[],
    )
}

fn search_trick_phase(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    obs: &[f32],
    mask: &[bool],
    lp: &[f32],
) -> (usize, [f32; NUM_ACTIONS]) {
    let root_busts = state.total_busts;
    let root_crn = state.root_crn_seed();
    let candidates = trick_root_candidates(data, state, obs, lp, mask);
    let mut bufs = SearchTreeBufs::default();
    let mut root_branches = Vec::with_capacity(candidates.len());

    for (root_idx, act) in candidates.into_iter().enumerate() {
        let branches = state.belief_trick_branches(data, act, root_crn, RESETTING_SHOT_ROOT_K);
        let mut children = Vec::with_capacity(branches.len());
        for (prob, next_st) in branches {
            let (r, g) = state.transition_reward_gamma(data, &next_st);
            let node = if let Some(term) =
                terminal_or_bust_node(root_busts, &next_st, &mut bufs.leaf_states)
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
                expand_glass_decision(
                    data,
                    &next_st,
                    1,
                    root_busts,
                    root_crn,
                    &mut bufs.leaf_states,
                )
            } else {
                push_leaf(&mut bufs.leaf_states, next_st)
            };
            children.push((prob, r, g, node));
        }
        root_branches.push((act, SearchNode::Chance(children)));
    }

    resolve_trick_frontiers(
        data,
        cpu_net,
        root_busts,
        root_crn,
        MAX_TRICK_ROOT_EXTRA_PLIES,
        &mut bufs,
    );
    pick_best_from_nodes(
        data,
        cpu_net,
        state,
        mask,
        lp,
        root_branches,
        bufs.leaf_states,
        &bufs.frontier_nodes,
    )
}

fn search_board_reroll(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
    allow_fast_exit: bool,
) -> (usize, [f32; NUM_ACTIONS]) {
    let root_busts = state.total_busts;
    let root_crn = state.root_crn_seed();
    let accept_act = Action::AcceptBoard.to_index();
    let reroll_act = Action::RerollBoard.to_index();

    // Heuristic eval-only fast-exit (disabled during distillation): skip paid reroll tree
    // expansion when policy confidence on AcceptBoard exceeds ~80% (`exp(-0.22)`) and the
    // accepted board has zero bust probability across all 2-ply trick escapes.
    if allow_fast_exit && state.free_changes_left == 0 && lp[accept_act] > -0.22 {
        let mut fast_bufs = SearchTreeBufs::default();
        let acc_branches = state.belief_board_reroll_branches(data, accept_act, root_crn, 0);
        let (_, acc_st) = acc_branches.into_iter().next().expect("AcceptBoard branch");
        let (acc_r, acc_g, acc_inner) =
            advance_to_trick_frontier(data, state, acc_st, root_busts, 0, &mut fast_bufs);
        let acc_node = SearchNode::Chance(vec![(1.0, acc_r, acc_g, acc_inner)]);
        resolve_trick_frontiers(
            data,
            cpu_net,
            root_busts,
            root_crn,
            MAX_LOOKAHEAD_TRICK_PLIES,
            &mut fast_bufs,
        );
        let (l_vals, l_probs) = eval_leaves_batch(data, cpu_net, &fast_bufs.leaf_states);
        let acc_eval = eval_tree(&acc_node, &l_vals, &l_probs, &fast_bufs.frontier_nodes);
        if acc_eval.bust <= BUST_EPS {
            return (accept_act, one_hot_action(accept_act));
        }
    }

    let mut bufs = SearchTreeBufs::default();

    // Accept branch (`root_idx = 0`)
    let acc_branches = state.belief_board_reroll_branches(data, accept_act, root_crn, 0);
    let (_, acc_st) = acc_branches.into_iter().next().expect("AcceptBoard branch");
    let (acc_r, acc_g, acc_inner) =
        advance_to_trick_frontier(data, state, acc_st, root_busts, 0, &mut bufs);
    let acc_node = SearchNode::Chance(vec![(1.0, acc_r, acc_g, acc_inner)]);

    // Multi-reroll DP (`reroll_depth = 2`, `root_idx = 1 + r_idx`)
    let rer_branches = state.belief_board_reroll_branches(data, reroll_act, root_crn, 0x1111);
    let mut rer_children = Vec::with_capacity(rer_branches.len());
    for (r_idx, (prob, next_st)) in rer_branches.into_iter().enumerate() {
        let root_idx = 1 + r_idx;
        let (r1, g1) = state.transition_reward_gamma(data, &next_st);
        let mut choices = Vec::with_capacity(2);
        let acc1_br = next_st.belief_board_reroll_branches(data, accept_act, root_crn, 0);
        let (_, acc1_st) = acc1_br.into_iter().next().expect("AcceptBoard branch");
        let (r_a1, g_a1, node_a1) =
            advance_to_trick_frontier(data, &next_st, acc1_st, root_busts, root_idx, &mut bufs);
        choices.push(SearchNode::Chance(vec![(1.0, r_a1, g_a1, node_a1)]));

        if next_st.phase == Phase::BoardReroll
            && (next_st.free_changes_left > 0
                || next_st.coins >= next_st.current_board_reroll_cost(data))
        {
            let rr2_branches =
                next_st.belief_board_reroll_branches(data, reroll_act, root_crn, 0x2222);
            let mut rr2_children = Vec::with_capacity(rr2_branches.len());
            for (p2, rr2_st) in rr2_branches {
                let (r2, g2, node2) = advance_to_trick_frontier(
                    data, &next_st, rr2_st, root_busts, root_idx, &mut bufs,
                );
                rr2_children.push((p2, r2, g2, node2));
            }
            choices.push(SearchNode::Chance(rr2_children));
        }

        rer_children.push((prob, r1, g1, SearchNode::Max(choices)));
    }
    let rer_node = SearchNode::Chance(rer_children);

    resolve_trick_frontiers(
        data,
        cpu_net,
        root_busts,
        root_crn,
        MAX_LOOKAHEAD_TRICK_PLIES,
        &mut bufs,
    );
    pick_best_from_nodes(
        data,
        cpu_net,
        state,
        mask,
        lp,
        vec![(accept_act, acc_node), (reroll_act, rer_node)],
        bufs.leaf_states,
        &bufs.frontier_nodes,
    )
}

fn search_fam_rule_suggest(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    mask: &[bool],
    lp: &[f32],
) -> (usize, [f32; NUM_ACTIONS]) {
    let root_busts = state.total_busts;
    let root_crn = state.root_crn_seed();
    let accept_act = Action::AcceptFamRule.to_index();
    let change_act = Action::ChangeFamRule.to_index();

    let mut bufs = SearchTreeBufs::default();

    // AcceptFamRule -> 4-pattern stratified boards -> 2 trick plies -> SelectGlass (`root_idx = 0`)
    let acc_branches = state.belief_fam_accept_branches(data, root_crn, 0x3333);
    let mut acc_children = Vec::with_capacity(acc_branches.len());
    for (prob, next_st) in acc_branches {
        let (r, g, node) =
            advance_to_trick_frontier(data, state, next_st, root_busts, 0, &mut bufs);
        acc_children.push((prob, r, g, node));
    }
    let acc_node = SearchNode::Chance(acc_children);

    // ChangeFamRule -> analytical top-6 proposals (`root_idx = 1 + p_idx`) -> SAME AcceptFamRule + 4-pattern + 2 trick plies!
    let proposals = state.belief_fam_change_branches(data, root_crn, FAM_CHANGE_TOP_K);
    let mut chg_children = Vec::with_capacity(proposals.len());
    for (p_idx, (prob, pst)) in proposals.into_iter().enumerate() {
        let (r1, g1) = state.transition_reward_gamma(data, &pst);
        let sub_accept = pst.belief_fam_accept_branches(data, root_crn, 0x3333);
        let mut sub_ch = Vec::with_capacity(sub_accept.len());
        for (p2, b_st) in sub_accept {
            let (r2, g2, node) =
                advance_to_trick_frontier(data, &pst, b_st, root_busts, 1 + p_idx, &mut bufs);
            sub_ch.push((p2, r2, g2, node));
        }
        chg_children.push((prob, r1, g1, SearchNode::Chance(sub_ch)));
    }
    let chg_node = SearchNode::Chance(chg_children);

    resolve_trick_frontiers(
        data,
        cpu_net,
        root_busts,
        root_crn,
        MAX_LOOKAHEAD_TRICK_PLIES,
        &mut bufs,
    );
    pick_best_from_nodes(
        data,
        cpu_net,
        state,
        mask,
        lp,
        vec![(accept_act, acc_node), (change_act, chg_node)],
        bufs.leaf_states,
        &bufs.frontier_nodes,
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

/// Conservative upper bound on a single non-mirroring unlocked drink (floor 5 = Hellquila
/// base strong-drink ABV) used to gate next-turn danger lookahead during DiscardExcess.
fn max_unlocked_single_drink_alc(data: &GameData, state: &ChallengeState) -> i32 {
    let mut max_drink = 5i32;
    for d_idx in 0..NUM_DRINKS {
        let d = data.drink(d_idx);
        if state.is_drink_unlocked(d_idx) && !d.alcohol_follows_bartender {
            max_drink = max_drink.max(state.preview_fam_drink_delta(d, 1, 1));
        }
    }
    max_drink
}

fn search_discard_excess(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    legal: &[usize],
    mask: &[bool],
    lp: &[f32],
) -> (usize, [f32; NUM_ACTIONS]) {
    let root_busts = state.total_busts;
    let root_crn = state.root_crn_seed();
    let keep_target = state.hand_limit as usize;
    if state.hand.len() <= keep_target {
        let act = legal[0];
        return (act, one_hot_action(act));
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

    // Exact dominance: any card type with `cnt > keep_target` MUST be discarded at least
    // `cnt - keep_target` times on every optimal path, and excess discards are commutative.
    let mandatory: Vec<usize> = groups
        .iter()
        .filter_map(|&(kind, cnt)| {
            if cnt > keep_target {
                let act = Action::DiscardCardType(kind).to_index();
                mask[act].then_some(act)
            } else {
                None
            }
        })
        .collect();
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
        return (best_act, pi);
    }

    let counts: Vec<usize> = groups.iter().map(|&(_, c)| c).collect();

    if let Some(multisets) = enumerate_kept_multisets(&counts, keep_target, MAX_KEPT_MULTISETS) {
        let max_drink = max_unlocked_single_drink_alc(data, state);
        let bad_buzz_offset: i32 = state
            .hand
            .iter()
            .map(|c| c.kind.alcohol_offset().max(0))
            .sum();
        let fam_rule_pending =
            state.fam_triple_forced_next || state.fam_rule_gauge >= data.fam_rule_gauge_max;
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
            next_st.rng = Rng::new(root_crn ^ 0x4444_0001);
            for (i, &(kind, cnt)) in groups.iter().enumerate() {
                let d_act = Action::DiscardCardType(kind).to_index();
                for _ in 0..(cnt - kept[i]) {
                    next_st.step(data, d_act);
                }
            }
            let (r1, g1) = state.transition_reward_gamma(data, &next_st);

            let inner = if let Some(term) =
                terminal_or_bust_node(root_busts, &next_st, &mut bufs.leaf_states)
            {
                term
            } else if frontier_lookahead && next_st.phase == Phase::FamRuleSuggest {
                let fa_br = next_st.belief_fam_accept_branches(data, root_crn, 0x4444);
                let mut ch = Vec::with_capacity(fa_br.len());
                for (p2, b_st) in fa_br {
                    let (r2, g2, node) = advance_to_trick_frontier(
                        data, &next_st, b_st, root_busts, m_idx, &mut bufs,
                    );
                    ch.push((p2, r2, g2, node));
                }
                SearchNode::Chance(ch)
            } else if frontier_lookahead && next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, root_crn, 0x4444);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, mut b_st) in boards {
                    b_st.step(data, Action::AcceptBoard.to_index());
                    let (r2, g2) = next_st.transition_reward_gamma(data, &b_st);
                    let node = if let Some(term) =
                        terminal_or_bust_node(root_busts, &b_st, &mut bufs.leaf_states)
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
                        push_leaf(&mut bufs.leaf_states, b_st)
                    };
                    ch.push((p2, r2, g2, node));
                }
                SearchNode::Chance(ch)
            } else if next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, root_crn, 0x4444);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, b_st) in boards {
                    ch.push((p2, 0.0, 1.0, push_leaf(&mut bufs.leaf_states, b_st)));
                }
                SearchNode::Chance(ch)
            } else {
                push_leaf(&mut bufs.leaf_states, next_st)
            };

            subset_nodes.push((root_acts, SearchNode::Chance(vec![(1.0, r1, g1, inner)])));
        }

        resolve_trick_frontiers(
            data,
            cpu_net,
            root_busts,
            root_crn,
            MAX_LOOKAHEAD_TRICK_PLIES,
            &mut bufs,
        );
        let (leaf_vals, leaf_probs) = eval_leaves_batch(data, cpu_net, &bufs.leaf_states);

        let subset_evals: Vec<(Vec<usize>, TreeEval)> = subset_nodes
            .into_iter()
            .map(|(acts, node)| {
                (
                    acts,
                    eval_tree(&node, &leaf_vals, &leaf_probs, &bufs.frontier_nodes),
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
                scored.push((act, pick_best_eval(&matching)));
            }
        }
        if !scored.is_empty() {
            return build_search_policy(state, mask, lp, &scored);
        }
    }

    let mut leaf_states = Vec::with_capacity(legal.len());
    let mut root_branches = Vec::with_capacity(legal.len());
    for &act in legal {
        let mut next_st = state.clone();
        next_st.rng = Rng::new(root_crn);
        next_st.step(data, act);
        let (r, g) = state.transition_reward_gamma(data, &next_st);
        let node = if let Some(term) = terminal_or_bust_node(root_busts, &next_st, &mut leaf_states)
        {
            term
        } else {
            push_leaf(&mut leaf_states, next_st)
        };
        root_branches.push((act, SearchNode::Chance(vec![(1.0, r, g, node)])));
    }
    pick_best_from_nodes(
        data,
        cpu_net,
        state,
        mask,
        lp,
        root_branches,
        leaf_states,
        &[],
    )
}

fn search_soul_shop(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    root_mask: &[bool],
    lp: &[f32],
) -> (usize, [f32; NUM_ACTIONS]) {
    let root_busts = state.total_busts;
    let root_crn = state.root_crn_seed();
    let max_buys = state.shop_searches_left.max(0) as usize;
    let leave_act = Action::LeaveSoulShop.to_index();

    let mut leaf_states = Vec::with_capacity(32);
    let mut subset_nodes: Vec<(usize, SearchNode)> = Vec::with_capacity(8);

    for sub_mask in 0..8usize {
        if sub_mask.count_ones() as usize > max_buys {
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
        if !valid || total_cost > state.coins {
            continue;
        }

        let mut next_st = state.clone();
        next_st.rng = Rng::new(root_crn);
        for slot in 0..3 {
            if (sub_mask & (1 << slot)) != 0 {
                next_st.step(data, Action::BuySoulOffer(slot).to_index());
            }
        }
        if next_st.phase == Phase::SoulShop {
            next_st.step(data, leave_act);
        }
        let (r1, g1) = state.transition_reward_gamma(data, &next_st);
        let inner =
            if let Some(term) = terminal_or_bust_node(root_busts, &next_st, &mut leaf_states) {
                term
            } else if next_st.phase == Phase::BoardReroll {
                let boards = next_st.deal_stratified_next_boards(data, root_crn, 0x5555);
                let mut ch = Vec::with_capacity(boards.len());
                for (p2, b_st) in boards {
                    ch.push((p2, 0.0, 1.0, push_leaf(&mut leaf_states, b_st)));
                }
                SearchNode::Chance(ch)
            } else {
                push_leaf(&mut leaf_states, next_st)
            };
        subset_nodes.push((sub_mask, SearchNode::Chance(vec![(1.0, r1, g1, inner)])));
    }

    if subset_nodes.is_empty() {
        let act = select_greedy_action(lp, root_mask);
        return (act, one_hot_action(act));
    }

    let (leaf_vals, leaf_probs) = eval_leaves_batch(data, cpu_net, &leaf_states);
    let mut best_for_action: [Option<TreeEval>; 4] = [None; 4]; // [Buy0, Buy1, Buy2, Leave]
    for (sub_mask, node) in subset_nodes {
        let ev = eval_tree(&node, &leaf_vals, &leaf_probs, &[]);
        if sub_mask == 0 {
            update_max_eval(&mut best_for_action[3], ev);
        } else {
            for (slot, dst) in best_for_action.iter_mut().take(3).enumerate() {
                if (sub_mask & (1 << slot)) != 0 {
                    update_max_eval(dst, ev);
                }
            }
        }
    }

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
        let act = select_greedy_action(lp, root_mask);
        return (act, one_hot_action(act));
    }
    build_search_policy(state, root_mask, lp, &scored)
}

#[inline]
fn update_max_eval(slot: &mut Option<TreeEval>, ev: TreeEval) {
    match slot {
        Some(cur) if cur.utility() >= ev.utility() => {}
        _ => *slot = Some(ev),
    }
}

fn pick_best_eval(evals: &[TreeEval]) -> TreeEval {
    let mut best = evals[0];
    let mut best_u = best.utility();
    for &ev in &evals[1..] {
        let u = ev.utility();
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
fn build_search_policy(
    state: &ChallengeState,
    mask: &[bool],
    root_lp: &[f32],
    scored: &[(usize, TreeEval)],
) -> (usize, [f32; NUM_ACTIONS]) {
    debug_assert!(
        !scored.is_empty(),
        "build_search_policy called with empty scored actions"
    );
    let mut dedup: Vec<(usize, TreeEval)> = Vec::with_capacity(scored.len());
    for &(act, ev) in scored {
        if let Some(pos) = dedup.iter().position(|(a, _)| *a == act) {
            if ev.utility() > dedup[pos].1.utility() {
                dedup[pos].1 = ev;
            }
        } else {
            dedup.push((act, ev));
        }
    }

    let tau = phase_kl_tau(state.phase);
    let mut classes: Vec<(usize, Vec<usize>, f32)> = Vec::with_capacity(dedup.len());
    let mut best_act = dedup[0].0;
    let mut best_logit = f32::NEG_INFINITY;
    let mut best_u = f32::NEG_INFINITY;

    for (act, ev) in dedup {
        let equiv = symmetric_equiv_actions(state, mask, act);
        let lps: Vec<f32> = equiv.iter().map(|&a| root_lp[a]).collect();
        let class_lp = logsumexp_slice(&lps);
        let u = ev.utility();
        let logit = u / tau + class_lp;
        if logit > best_logit + 1e-6 || ((logit - best_logit).abs() <= 1e-6 && u > best_u) {
            best_logit = logit;
            best_u = u;
            best_act = act;
        }
        classes.push((act, equiv, logit));
    }

    let max_logit = best_logit;

    let mut weights = Vec::with_capacity(classes.len());
    let mut weight_sum = 0.0f32;
    for &(_, _, logit) in &classes {
        let w = (logit - max_logit).exp();
        weights.push(w);
        weight_sum += w;
    }
    if weight_sum <= 0.0 || !weight_sum.is_finite() {
        return (best_act, one_hot_action(best_act));
    }

    let mut pi = [0.0f32; NUM_ACTIONS];
    for ((_, equiv, _), w) in classes.into_iter().zip(weights) {
        let prob = w / weight_sum;
        let share = prob / (equiv.len().max(1) as f32);
        for a2 in equiv {
            pi[a2] += share;
        }
    }
    (best_act, pi)
}

fn eval_tree(
    node: &SearchNode,
    leaf_vals: &[f32],
    leaf_probs: &[f32],
    frontiers: &[SearchNode],
) -> TreeEval {
    match node {
        SearchNode::Placeholder => unreachable!("unexpanded frontier placeholder in eval_tree"),
        SearchNode::Terminal(ev) => *ev,
        SearchNode::BustLeaf(idx) => TreeEval {
            bust: 1.0,
            p_nd: 0.0,
            q: leaf_vals[*idx],
        },
        SearchNode::Leaf(idx) => TreeEval {
            bust: 0.0,
            p_nd: leaf_probs[*idx],
            q: leaf_vals[*idx],
        },
        SearchNode::Frontier(idx) => eval_tree(&frontiers[*idx], leaf_vals, leaf_probs, frontiers),
        SearchNode::Chance(children) => {
            let mut sum_bust = 0.0f32;
            let mut sum_p = 0.0f32;
            let mut sum_q = 0.0f32;
            for (w, edge_r, edge_g, child) in children {
                let cev = eval_tree(child, leaf_vals, leaf_probs, frontiers);
                sum_bust += w * cev.bust;
                sum_p += w * cev.p_nd;
                sum_q += w * (edge_r + edge_g * cev.q);
            }
            TreeEval {
                bust: sum_bust,
                p_nd: sum_p,
                q: sum_q,
            }
        }
        SearchNode::Max(children) => {
            let evals: Vec<TreeEval> = children
                .iter()
                .map(|c| eval_tree(c, leaf_vals, leaf_probs, frontiers))
                .collect();
            pick_best_eval(&evals)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pick_best_from_nodes(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    mask: &[bool],
    root_lp: &[f32],
    branches: Vec<(usize, SearchNode)>,
    leaves: Vec<ChallengeState>,
    frontiers: &[SearchNode],
) -> (usize, [f32; NUM_ACTIONS]) {
    let (leaf_vals, leaf_probs) = eval_leaves_batch(data, cpu_net, &leaves);
    let scored: Vec<(usize, TreeEval)> = branches
        .into_iter()
        .map(|(act, node)| (act, eval_tree(&node, &leaf_vals, &leaf_probs, frontiers)))
        .collect();
    build_search_policy(state, mask, root_lp, &scored)
}

fn eval_leaves_batch(
    data: &GameData,
    cpu_net: &CpuNet,
    leaves: &[ChallengeState],
) -> (Vec<f32>, Vec<f32>) {
    if leaves.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let n = leaves.len();
    let mut obs_buf = vec![0.0f32; n * OBS_DIM];
    for (i, st) in leaves.iter().enumerate() {
        st.write_obs(data, &mut obs_buf[i * OBS_DIM..(i + 1) * OBS_DIM]);
    }
    let mut vals = vec![0.0f32; n];
    let mut nodeath_probs = vec![0.0f32; n];
    cpu_net.infer_batch_critic(&obs_buf, n, &mut vals, &mut nodeath_probs);
    (vals, nodeath_probs)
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
            p_nd: 0.85,
            q: 42.0,
        };
        let scored = [(2, same_eval), (6, same_eval), (9, same_eval)];
        let (act, pi) = build_search_policy(&st, &mask, &root_lp, &scored);
        assert_eq!(act, 9); // Check family has total prior 0.60 > 0.25 > 0.15
        assert!((pi[2] - p_end).abs() < 1e-5);
        assert!((pi[6] - p_doping).abs() < 1e-5);
        assert!((pi[9] - p_check_slot).abs() < 1e-5);
        assert!((pi[10] - p_check_slot).abs() < 1e-5);
        assert!((pi[11] - p_check_slot).abs() < 1e-5);
    }

    #[test]
    fn non_fatal_bust_uses_bust_leaf_value_and_kl_policy_improvement() {
        use pukey_sim::state::{
            FAM_DOUBLE, GAMMA_INTRA, HandBuf, HandCard, TRICK_BELL_OF_CONFUSION,
        };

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

        let (r, g) = st.transition_reward_gamma(&data, &retry_st);
        assert!((r - (-25.0)).abs() < 1e-6);
        assert!((g - GAMMA_INTRA).abs() < 1e-6);

        let mut leaves = Vec::new();
        let node = terminal_or_bust_node(st.total_busts, &retry_st, &mut leaves)
            .expect("expected BustLeaf on continuing retry");
        assert_eq!(leaves.len(), 1);
        let chance = SearchNode::Chance(vec![(1.0, r, g, node)]);
        let ev = eval_tree(&chance, &[18.0], &[0.0], &[]);
        assert!((ev.bust - 1.0).abs() < 1e-6);
        assert_eq!(ev.p_nd, 0.0);
        assert!((ev.q - (r + GAMMA_INTRA * 18.0)).abs() < 1e-4);

        // build_search_policy overrides a 99.99% wrong prior on real bust avoidance,
        // while resisting small critic noise that falls within KL regularization.
        let mut st_tr = ChallengeState::new(&data, 201);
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
            p_nd: 0.80,
            q: 20.0,
        };
        let ev_noisy_bell = TreeEval {
            bust: 0.0,
            p_nd: 0.82,
            q: 20.0,
        };
        let (act_noise, _) = build_search_policy(
            &st_tr,
            &mask,
            &root_lp,
            &[(2, ev_noisy_end), (5, ev_noisy_bell)],
        );
        assert_eq!(
            act_noise, 2,
            "tiny critic noise must not override 99.99% prior"
        );

        let ev_risky_end = TreeEval {
            bust: 0.25,
            p_nd: 0.60,
            q: 15.0,
        };
        let ev_safe_bell = TreeEval {
            bust: 0.0,
            p_nd: 0.85,
            q: 20.0,
        };
        let (act_safe, _) = build_search_policy(
            &st_tr,
            &mask,
            &root_lp,
            &[(2, ev_risky_end), (5, ev_safe_bell)],
        );
        assert_eq!(
            act_safe, 5,
            "real bust avoidance must override 99.99% prior"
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
    fn round99_after_prior_bust_terminal_clear_scores_p_nd_one() {
        let data = GameData::load_default().unwrap();
        let mut st_win = ChallengeState::new(&data, 203);
        st_win.round = 99;
        st_win.total_busts = 1;
        st_win.phase = Phase::Terminal { cleared: true };
        let mut leaves = Vec::new();
        let node = terminal_or_bust_node(1, &st_win, &mut leaves).expect("terminal node");
        let ev = eval_tree(&node, &[], &[], &[]);
        assert_eq!(ev.bust, 0.0);
        assert_eq!(ev.p_nd, 1.0);
    }

    #[test]
    fn symmetric_slots_do_not_trigger_spurious_disagreement() {
        use crate::model::PolicyValueNet;
        use tch::Device;

        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new(Device::Cpu);
        let cpu_net = CpuNet::from_net(&net);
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
}
