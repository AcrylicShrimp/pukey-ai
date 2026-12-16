pub mod advisor;
pub mod cpu_infer;
pub mod search;

use pukey_sim::GLOBAL_DIM;

pub const HIDDEN_DIM: i64 = 256;
pub const ENTITY_DIM: i64 = 64;
pub const ATTN_HEADS: i64 = 4;
pub const HEAD_DIM: i64 = ENTITY_DIM / ATTN_HEADS;
pub const TOKEN_FFN_DIM: i64 = 128;
pub const ENTITY_HEAD_HIDDEN: i64 = 64;
pub const CRITIC_HEAD_HIDDEN: i64 = 128;

pub const MOE_EXPERTS: i64 = 4;
pub const MOE_EXPERT_DIM: i64 = 64;
pub const MOE_SPEC_DIM: i64 = MOE_EXPERTS * MOE_EXPERT_DIM;
pub const MOE_TOTAL_DIM: i64 = HIDDEN_DIM + MOE_SPEC_DIM;

pub const NUM_VALUE_BINS: i64 = 65;
pub const VALUE_MIN: f32 = 0.0;
pub const VALUE_MAX: f32 = 99.0;
pub const BIN_WIDTH: f32 = (VALUE_MAX - VALUE_MIN) / ((NUM_VALUE_BINS - 1) as f32);
pub const HL_GAUSS_SIGMA: f32 = 0.75 * BIN_WIDTH;

pub const TRUNK_IN_DIM: i64 = GLOBAL_DIM as i64 + 5 * ENTITY_DIM;

/// Hierarchical 2-stage greedy selection on factorized log-probabilities:
/// picks the highest-probability action family across all active phases (e.g. each
/// `TrickPhase` family or `SoulShop` Buy vs Leave), then picks the best slot/offer within it.
pub fn select_greedy_action(log_probs: &[f32], mask: &[bool]) -> usize {
    let mut best_prob = -1.0f32;
    let mut best_act = 0usize;

    let mut check_group = |start: usize, len: usize| {
        let mut group_prob = 0.0f32;
        let mut group_best = usize::MAX;
        let mut group_best_lp = f32::NEG_INFINITY;
        for offset in 0..len {
            let idx = start + offset;
            if mask[idx] {
                let lp = log_probs[idx];
                group_prob += lp.exp();
                if lp > group_best_lp {
                    group_best_lp = lp;
                    group_best = idx;
                }
            }
        }
        if group_best != usize::MAX && group_prob > best_prob {
            best_prob = group_prob;
            best_act = group_best;
        }
    };

    for idx in 0..9 {
        check_group(idx, 1);
    }
    for fam in 0..5 {
        check_group(9 + fam * 3, 3);
    }
    for idx in 24..44 {
        check_group(idx, 1);
    }
    check_group(44, 3);
    check_group(47, 1);

    best_act
}
