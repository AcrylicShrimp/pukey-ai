use pukey_engine::cpu_infer::{CpuNet, CpuScratch};
use pukey_engine::search::{
    SlotSig, W_CLEAR, W_ND, W_ROUND, W_ROUNDS, is_round_won, mandatory_discard_actions,
    obs_hash128, slot_signature, w_bust_for_lp,
};
use pukey_sim::{ChallengeState, GameData, NUM_ACTIONS, OBS_DIM, Phase, ROUND_TURN_GAMMA, Rng};

/// MCTS exploration & progressive-widening parameters:
/// - `C_PUCT = 1.5`: standard AlphaZero exploration scale over normalized Q in `[0, 1]`.
/// - `FPU_ROOT = 0.35`, `FPU_INNER = 0.20`: pessimistic FPU relative to single-edge midpoint `0.5`
///   so unvisited zero-prior actions never invert above a proven visited action.
/// - `Q_SPAN_FLOOR = 3.0`, `Q_SPAN_CAP = 25.0`: prevents both tiny-variance noise amplification
///   and fatal-bust (`-100.0`) scale collapse among surviving sibling lines.
const C_PUCT: f32 = 1.5;
const MAX_MCTS_DEPTH: usize = 28;
const MAX_INTERIOR_OUTCOMES: usize = 6;
const FPU_ROOT: f32 = 0.35;
const FPU_INNER: f32 = 0.20;
const Q_SPAN_FLOOR: f32 = 3.0;
const Q_SPAN_CAP: f32 = 25.0;

struct MctsOutcome {
    sig: u128,
    child: usize,
    state: ChallengeState,
    edge_r: f32,
    visits: u32,
}

struct MctsEdge {
    action: usize,
    prior: f32,
    visits: u32,
    total_u: f32,
    outcomes: Vec<MctsOutcome>,
}

struct MctsNode {
    total_visits: u32,
    edges: Vec<MctsEdge>,
}

impl MctsNode {
    fn select_edge(&self, is_root: bool) -> usize {
        let mut min_q = f32::INFINITY;
        let mut max_q = f32::NEG_INFINITY;
        for e in &self.edges {
            if e.visits > 0 {
                let q = e.total_u / (e.visits as f32);
                min_q = min_q.min(q);
                max_q = max_q.max(q);
            }
        }
        let has_visited = min_q.is_finite();
        // Clamp lower bound to `max_q - Q_SPAN_CAP` so one fatal-bust (`-100.0`) sibling does not
        // crush discrimination among surviving lines; score a single visited edge at midpoint `0.5`.
        let bounded_min = if has_visited {
            min_q.max(max_q - Q_SPAN_CAP)
        } else {
            0.0
        };
        let multi_distinct = has_visited && (max_q - bounded_min) > 1.0e-5;
        let inv_span = if multi_distinct {
            1.0 / (max_q - bounded_min).max(Q_SPAN_FLOOR)
        } else {
            1.0
        };
        let fpu = if is_root { FPU_ROOT } else { FPU_INNER };
        let sqrt_n = ((self.total_visits.max(1)) as f32).sqrt();

        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in self.edges.iter().enumerate() {
            let q_norm = if e.visits > 0 {
                if multi_distinct {
                    (((e.total_u / (e.visits as f32)) - bounded_min) * inv_span).clamp(0.0, 1.0)
                } else {
                    0.5
                }
            } else {
                fpu
            };
            let u = C_PUCT * e.prior * sqrt_n / (1.0 + e.visits as f32);
            let score = q_norm + u;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        best_idx
    }
}

/// Exact observable-state + action-legality signature (`obs_hash128` XOR packed legal mask).
/// Guarantees states differing in any observable field or legal action (including `FAM_PROHIBITION`
/// sealed cards, coin costs, Doping eligibility, or unseen board belief) never share an MCTS node.
#[inline]
fn mcts_state_sig(obs: &[f32], mask: &[bool]) -> u128 {
    let mut mask_bits = 0u128;
    for (i, &ok) in mask.iter().enumerate() {
        if ok {
            mask_bits |= 1u128 << i;
        }
    }
    obs_hash128(obs) ^ mask_bits.wrapping_mul(0x9e37_79b9_7f4a_7c15_6c62_272e_07bb_0142)
}

/// Resamples a hidden board permutation consistent with `st.belief` using `st.rng`, preventing
/// frozen interior board permutations when progressive widening re-traverses a stored outcome.
fn resample_interior_board(st: &mut ChallengeState) {
    if !st.is_board_phase() {
        return;
    }
    let worlds = st.belief.consistent_worlds();
    if worlds.len <= 1 {
        if let Some(&(w, _)) = worlds.as_slice().first() {
            st.glass_drinks = w;
        }
        return;
    }
    let total_p: f32 = worlds.as_slice().iter().map(|&(_, p)| p).sum();
    if total_p <= 0.0 {
        return;
    }
    let mut u = st.rng.next_f32() * total_p;
    for &(w, p) in worlds.as_slice() {
        if u <= p {
            st.glass_drinks = w;
            return;
        }
        u -= p;
    }
    st.glass_drinks = worlds.as_slice().last().unwrap().0;
}

/// Builds deduplicated PUCT edges from actor log-probabilities, pooling symmetry-equivalent
/// board slot actions so simulations are never split across identical closed glasses.
fn build_edges(st: &ChallengeState, mask: &[bool], lp: &[f32]) -> Vec<MctsEdge> {
    let mut edges: Vec<MctsEdge> = Vec::with_capacity(12);
    let mut seen_slots: Vec<(usize, SlotSig, usize)> = Vec::new();

    for (act, &ok) in mask.iter().enumerate() {
        if !ok {
            continue;
        }
        let prob = lp[act].exp();
        if (9..=23).contains(&act) {
            let fam = (act - 9) / 3;
            let sig = slot_signature(st, (act - 9) % 3);
            if let Some(&(_, _, idx)) = seen_slots.iter().find(|&&(f, s, _)| f == fam && s == sig) {
                edges[idx].prior += prob;
                continue;
            }
            let idx = edges.len();
            seen_slots.push((fam, sig, idx));
            edges.push(MctsEdge {
                action: act,
                prior: prob,
                visits: 0,
                total_u: 0.0,
                outcomes: Vec::new(),
            });
        } else if (24..=26).contains(&act) {
            let sig = slot_signature(st, act - 24);
            if let Some(&(_, _, idx)) = seen_slots.iter().find(|&&(f, s, _)| f == 99 && s == sig) {
                edges[idx].prior += prob;
                continue;
            }
            let idx = edges.len();
            seen_slots.push((99, sig, idx));
            edges.push(MctsEdge {
                action: act,
                prior: prob,
                visits: 0,
                total_u: 0.0,
                outcomes: Vec::new(),
            });
        } else {
            edges.push(MctsEdge {
                action: act,
                prior: prob,
                visits: 0,
                total_u: 0.0,
                outcomes: Vec::new(),
            });
        }
    }

    let sum_p: f32 = edges.iter().map(|e| e.prior).sum();
    if sum_p > 0.0 && sum_p.is_finite() {
        let inv = 1.0 / sum_p;
        for e in &mut edges {
            e.prior *= inv;
        }
    } else if !edges.is_empty() {
        let u = 1.0 / (edges.len() as f32);
        for e in &mut edges {
            e.prior = u;
        }
    }
    edges
}

/// Multi-turn Progressive-Widening Belief MCTS with exact root belief stratification and
/// Inner/Outer Critic (`v_rounds`, `v_round`, `p_clear`, `p_nd`) leaf evaluation.
pub fn select_action_mcts(
    data: &GameData,
    cpu_net: &CpuNet,
    state: &ChallengeState,
    num_sims: usize,
) -> usize {
    let mut mask = [false; NUM_ACTIONS];
    state.legal_action_mask(data, &mut mask);
    let legal: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    if legal.len() <= 1 {
        return legal.first().copied().unwrap_or(0);
    }

    let mut obs = [0.0f32; OBS_DIM];
    state.write_obs(data, &mut obs);
    let mut lp = [0.0f32; NUM_ACTIONS];
    let mut scratch = CpuScratch::new();
    cpu_net.infer_actor_one(&obs, &mask, &mut lp, &mut scratch);

    let mandatory = mandatory_discard_actions(state, &mask);
    if !mandatory.is_empty() {
        return mandatory
            .into_iter()
            .max_by(|&a, &b| lp[a].total_cmp(&lp[b]))
            .unwrap_or(legal[0]);
    }

    let root_edges = build_edges(state, &mask, &lp);
    if root_edges.len() <= 1 {
        return root_edges.first().map_or(legal[0], |e| e.action);
    }

    let root_round = state.round;
    let root_turn = state.turn_in_round;
    let root_elapsed = state.round_elapsed_turns;
    let root_eff_turn = state.effective_turn_in_round();
    let root_busts = state.total_busts;
    let root_is_win_shop = state.phase == Phase::SoulShop && !state.shop_is_lose;
    // Macro phases (`FamRuleSuggest`, `DiscardExcess`, Lose `SoulShop`) call `setup_turn_board`
    // which increments `round_elapsed_turns`/`turn_in_round` before the upcoming Turn-1 Cheer; match `search.rs`.
    let bust_target_eff_turn = if state.is_board_phase() {
        root_eff_turn
    } else {
        root_eff_turn.saturating_add(1)
    };
    let target_round = if root_is_win_shop {
        root_round + 1
    } else {
        root_round
    };
    let w_bust = w_bust_for_lp(state.lp);
    let root_crn = state.root_crn_seed();

    // Analytical root belief worlds with cumulative distribution for zero-variance stratification.
    let worlds: Vec<([u8; 3], f32)> = if state.is_board_phase() {
        let w = state.belief.consistent_worlds();
        if w.is_empty() {
            vec![(state.glass_drinks, 1.0)]
        } else {
            w.as_slice().to_vec()
        }
    } else {
        vec![(state.glass_drinks, 1.0)]
    };
    let mut world_cdf = Vec::with_capacity(worlds.len());
    let mut acc_w = 0.0f32;
    for &(_, p) in &worlds {
        acc_w += p;
        world_cdf.push(acc_w);
    }
    if acc_w > 0.0 {
        for c in &mut world_cdf {
            *c /= acc_w;
        }
    }

    let sims = num_sims.max(1);
    let mut arena = Vec::with_capacity(sims + 1);
    arena.push(MctsNode {
        total_visits: 0,
        edges: root_edges,
    });

    let mut path: Vec<(usize, usize, f32)> = Vec::with_capacity(MAX_MCTS_DEPTH);
    let mut sim_mask = [false; NUM_ACTIONS];
    let mut sim_lp = [0.0f32; NUM_ACTIONS];

    for sim in 0..sims {
        path.clear();

        // Interleaved golden-ratio low-discrepancy world schedule: preserves exact analytical
        // belief stratification without biasing early PUCT growth toward `worlds[0]`.
        let u_world = ((((sim as f64) + 0.5) * 0.618_033_988_749_894_9).fract()) as f32;
        let w_idx = world_cdf
            .iter()
            .position(|&c| u_world <= c)
            .unwrap_or(worlds.len() - 1);

        let mut sim_st = state.clone();
        if state.is_board_phase() {
            sim_st.glass_drinks = worlds[w_idx].0;
        }
        let sim_seed = root_crn
            ^ ((sim as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15));
        sim_st.rng = Rng::new(sim_seed);

        let mut node_idx = 0usize;
        let mut depth = 0usize;

        let (leaf_bust, leaf_vrnd, leaf_pc, leaf_pnd, mut vr_val) = loop {
            let edge_idx = arena[node_idx].select_edge(node_idx == 0);
            let act = arena[node_idx].edges[edge_idx].action;

            // Step from the current simulated state (zero ChallengeState clone).
            let prev_round = sim_st.round;
            let prev_eff_turn = sim_st.effective_turn_in_round();
            let on_bust_turn = !root_is_win_shop
                && prev_round == root_round
                && prev_eff_turn == bust_target_eff_turn;
            let res = sim_st.step(data, act);
            let edge_r = res.reward;
            path.push((node_idx, edge_idx, edge_r));
            depth += 1;

            // 1. Terminal, non-fatal bust, round clear, or depth cap -> evaluate immediately.
            let bust_flag = if on_bust_turn { 1.0f32 } else { 0.0f32 };
            let turn_disc =
                ROUND_TURN_GAMMA.powi(prev_eff_turn.saturating_sub(root_eff_turn) as i32);
            if matches!(sim_st.phase, Phase::Terminal { cleared: true }) {
                let p_nd = if sim_st.total_busts == root_busts {
                    1.0
                } else {
                    0.0
                };
                break (0.0f32, turn_disc, 1.0f32, p_nd, 0.0f32);
            }
            if matches!(sim_st.phase, Phase::Terminal { cleared: false }) {
                break (bust_flag, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            }
            if sim_st.total_busts > root_busts {
                sim_st.write_obs(data, &mut obs);
                let (v, _, pc, _) = cpu_net.infer_critic_one(&obs, &mut scratch);
                break (bust_flag, 0.0f32, pc, 0.0f32, v);
            }
            let exited_win_shop = !root_is_win_shop || sim_st.round > root_round;
            if exited_win_shop && is_round_won(target_round, false, &sim_st) {
                sim_st.write_obs(data, &mut obs);
                let (v, _, pc, pnd) = cpu_net.infer_critic_one(&obs, &mut scratch);
                break (0.0f32, turn_disc, pc, pnd, v);
            }
            if depth >= MAX_MCTS_DEPTH {
                sim_st.write_obs(data, &mut obs);
                let (v, pr, pc, pnd) = cpu_net.infer_critic_one(&obs, &mut scratch);
                let leaf_disc = ROUND_TURN_GAMMA.powi(
                    sim_st
                        .effective_turn_in_round()
                        .saturating_sub(root_eff_turn) as i32,
                );
                break (0.0f32, leaf_disc * pr, pc, pnd, v);
            }

            // 2. Interior chance matching / progressive widening keyed by exact (obs, legal mask).
            sim_st.write_obs(data, &mut obs);
            sim_st.legal_action_mask(data, &mut sim_mask);
            let sig = mcts_state_sig(&obs, &sim_mask);
            let existing = arena[node_idx].edges[edge_idx]
                .outcomes
                .iter()
                .position(|o| o.sig == sig);

            if let Some(o_idx) = existing {
                let out = &mut arena[node_idx].edges[edge_idx].outcomes[o_idx];
                out.visits += 1;
                let child = out.child;
                node_idx = child;
                continue;
            }

            let edge_visits = arena[node_idx].edges[edge_idx].visits;
            let max_out =
                (((edge_visits + 1) as f32).sqrt().ceil() as usize).clamp(1, MAX_INTERIOR_OUTCOMES);
            let cur_len = arena[node_idx].edges[edge_idx].outcomes.len();

            if cur_len < max_out {
                // Expand a brand-new interior node with Actor + Critic evaluation.
                let (v, pr, pc, pnd) =
                    cpu_net.infer_full_one(&obs, &sim_mask, &mut sim_lp, &mut scratch);
                let child_edges = build_edges(&sim_st, &sim_mask, &sim_lp);
                let leaf_disc = ROUND_TURN_GAMMA.powi(
                    sim_st
                        .effective_turn_in_round()
                        .saturating_sub(root_eff_turn) as i32,
                );
                if !child_edges.is_empty() {
                    let child_idx = arena.len();
                    arena.push(MctsNode {
                        total_visits: 0,
                        edges: child_edges,
                    });
                    arena[node_idx].edges[edge_idx].outcomes.push(MctsOutcome {
                        sig,
                        child: child_idx,
                        state: sim_st,
                        edge_r,
                        visits: 1,
                    });
                }
                break (0.0f32, leaf_disc * pr, pc, pnd, v);
            } else {
                // Progressive-widening cap reached: DPW visit-proportional sampling among stored
                // outcomes (preserves empirical chance weights) + resample hidden interior board.
                let outcomes = &mut arena[node_idx].edges[edge_idx].outcomes;
                let total_v: u32 = outcomes.iter().map(|o| o.visits).sum();
                let mut pick_idx = 0usize;
                if total_v > 0 {
                    let mut draw = sim_st.rng.gen_range(total_v as usize) as u32;
                    for (i, o) in outcomes.iter().enumerate() {
                        if draw < o.visits {
                            pick_idx = i;
                            break;
                        }
                        draw -= o.visits;
                    }
                }
                let out = &mut outcomes[pick_idx];
                out.visits += 1;
                let child = out.child;
                if let Some(last) = path.last_mut() {
                    last.2 = out.edge_r;
                }
                sim_st = out.state.clone();
                sim_st.rng =
                    Rng::new(sim_seed ^ ((depth as u64).wrapping_mul(0x2545_f491_4f6c_dd1d)));
                if state.is_board_phase()
                    && sim_st.round == root_round
                    && sim_st.turn_in_round == root_turn
                    && sim_st.round_elapsed_turns == root_elapsed
                    && sim_st
                        .belief
                        .consistent_worlds()
                        .as_slice()
                        .iter()
                        .any(|&(w, _)| w == worlds[w_idx].0)
                {
                    sim_st.glass_drinks = worlds[w_idx].0;
                } else {
                    resample_interior_board(&mut sim_st);
                }
                node_idx = child;
            }
        };

        // Exact undiscounted remaining-rounds backup along the traversed path.
        for &(n_idx, e_idx, edge_r) in path.iter().rev() {
            vr_val += edge_r;
            let u = W_ROUND * leaf_vrnd + W_ROUNDS * vr_val + W_CLEAR * leaf_pc + W_ND * leaf_pnd
                - w_bust * leaf_bust;
            arena[n_idx].total_visits += 1;
            let edge = &mut arena[n_idx].edges[e_idx];
            edge.visits += 1;
            edge.total_u += u;
        }
    }

    // Standard AlphaZero visit-count selection, breaking ties by mean utility then prior.
    let best_edge = arena[0]
        .edges
        .iter()
        .max_by(|a, b| {
            a.visits
                .cmp(&b.visits)
                .then_with(|| {
                    let qa = if a.visits > 0 {
                        a.total_u / (a.visits as f32)
                    } else {
                        f32::NEG_INFINITY
                    };
                    let qb = if b.visits > 0 {
                        b.total_u / (b.visits as f32)
                    } else {
                        f32::NEG_INFINITY
                    };
                    qa.total_cmp(&qb)
                })
                .then_with(|| a.prior.total_cmp(&b.prior))
        })
        .expect("root MCTS edges non-empty");

    best_edge.action
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::PolicyValueNet;
    use pukey_sim::Action;
    use pukey_sim::action::CardKind;
    use pukey_sim::belief::BoardBelief;
    use tch::Device;

    #[test]
    fn mcts_finds_guaranteed_lethal_and_avoids_immediate_bust() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::ModelArch::STUDENT_256);
        let cpu_net = crate::model::cpu_net_from_model(&net);

        let water = data.water_idx as u8; // +0
        let hell = data.hellspirytus_idx as u8; // +10

        // Slot 0 = Water (safe, Fam drinks Hell -> lethal!), Slots 1,2 = Hell (immediate player bust!)
        let mut st = ChallengeState::new(&data, 301);
        st.phase = Phase::SelectGlass;
        st.lp = 0;
        st.player_alcohol = 10;
        st.player_alcohol_max = 15;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = 6;
        st.glass_drinks = [water, hell, hell];
        st.glass_intact = [true; 3];
        st.glass_opened = [true; 3];
        st.belief = BoardBelief::from_dealt([water, hell, hell]);
        st.belief.observe_original_slot(0, water);
        st.belief.observe_original_slot(1, hell);
        st.belief.observe_original_slot(2, hell);

        let act = select_action_mcts(&data, &cpu_net, &st, 64);
        assert_eq!(
            act,
            Action::SelectGlass(0).to_index(),
            "MCTS must pick the guaranteed safe lethal slot over immediate bust"
        );
    }

    #[test]
    fn mcts_respects_mandatory_discard_dominance() {
        use pukey_sim::state::{HandBuf, HandCard};

        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::ModelArch::STUDENT_256);
        let cpu_net = crate::model::cpu_net_from_model(&net);

        let mut st = ChallengeState::new(&data, 302);
        st.phase = Phase::DiscardExcess;
        st.hand_limit = 5;
        st.hand = HandBuf::from_slice(&[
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
                kind: CardKind::Active(0),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        let act = select_action_mcts(&data, &cpu_net, &st, 32);
        assert_eq!(
            act,
            Action::DiscardCardType(CardKind::DemonsLiver(1)).to_index(),
            "MCTS must discard mandatory excess card type immediately"
        );
    }

    #[test]
    fn mcts_state_sig_distinguishes_boards_fam_rules_and_sealed_cards() {
        use pukey_sim::state::{HandBuf, HandCard};

        let data = GameData::load_default().unwrap();
        let water = data.water_idx as u8;
        let hell = data.hellspirytus_idx as u8;
        let sig_of = |st: &ChallengeState| {
            let mut o = [0.0f32; OBS_DIM];
            let mut m = [false; NUM_ACTIONS];
            st.write_obs(&data, &mut o);
            st.legal_action_mask(&data, &mut m);
            mcts_state_sig(&o, &m)
        };

        let mut st_a = ChallengeState::new(&data, 303);
        st_a.phase = Phase::BoardReroll;
        st_a.glass_opened = [false; 3];
        st_a.glass_drinks = [water, water, water];
        st_a.belief = BoardBelief::from_dealt([water, water, water]);

        let mut st_b = st_a.clone();
        st_b.glass_drinks = [hell, hell, hell];
        st_b.belief = BoardBelief::from_dealt([hell, hell, hell]);

        assert_ne!(
            sig_of(&st_a),
            sig_of(&st_b),
            "unopened boards with different drink multisets must not collide"
        );

        let mut st_r = st_a.clone();
        st_r.phase = Phase::FamRuleSuggest;
        st_r.set_pending_fam_rules(&[0]);
        let mut st_r2 = st_r.clone();
        st_r2.set_pending_fam_rules(&[1]);
        assert_ne!(
            sig_of(&st_r),
            sig_of(&st_r2),
            "different pending Fam rules must not collide"
        );

        // Sealed vs unsealed card under FAM_PROHIBITION must never share a child node.
        let mut st_s1 = ChallengeState::new(&data, 304);
        st_s1.phase = Phase::TrickPhase;
        st_s1.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(0),
            remain_turns: -1,
            sealed: false,
        }]);
        let mut st_s2 = st_s1.clone();
        st_s2.hand[0].sealed = true;
        assert_ne!(
            sig_of(&st_s1),
            sig_of(&st_s2),
            "sealed vs unsealed active trick card must produce distinct MCTS signatures"
        );
    }

    #[test]
    fn mcts_handles_saturated_round_elapsed_turns_without_overflow() {
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(Device::Cpu, crate::model::ModelArch::STUDENT_256);
        let cpu_net = crate::model::cpu_net_from_model(&net);

        let mut st = ChallengeState::new(&data, 305);
        st.phase = Phase::FamRuleSuggest;
        st.coins = 500;
        st.pending_fam_base_cost = 100;
        st.set_pending_fam_rules(&[0]);
        st.turn_in_round = 3;
        st.round_elapsed_turns = u16::MAX;
        st.validate(&data).unwrap();

        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        assert_eq!(mask.iter().filter(|&&ok| ok).count(), 2);

        let act = select_action_mcts(&data, &cpu_net, &st, 4);
        assert!(mask[act], "MCTS returned illegal action {act}");
    }
}
