use pukey_sim::{
    GLOBAL_DIM, NUM_ACTIONS, OBS_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET,
};
use rayon::prelude::*;
use std::cell::RefCell;
use tch::{Device, nn};

use crate::model::{
    ATTN_HEADS, BIN_WIDTH, CRITIC_HEAD_HIDDEN, ENTITY_DIM, ENTITY_HEAD_HIDDEN, HEAD_DIM,
    HIDDEN_DIM, NUM_VALUE_BINS, PolicyValueNet, TOKEN_FFN_DIM, VALUE_MIN,
};

const NEG_MASK_F32: f32 = -1.0e9;
const TILE: usize = 8;
const MAX_TILE_TOKENS: usize = TILE * 7;
const MAX_TILE_ENTITIES: usize = TILE * 3;
const CAT_DIM: usize = GLOBAL_DIM + 5 * ENTITY_DIM as usize;

#[derive(Clone, Debug)]
struct LinearW {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LinearW {
    fn from_tch(l: &nn::Linear) -> Self {
        let size = l.ws.size();
        assert_eq!(size.len(), 2);
        let out_dim = size[0] as usize;
        let in_dim = size[1] as usize;
        let (w, b) = tch::no_grad(|| {
            let w_cpu = l.ws.to_device(Device::Cpu).contiguous().flatten(0, -1);
            let w = Vec::<f32>::try_from(&w_cpu).expect("linear weight to Vec<f32>");
            let b = if let Some(bias) = &l.bs {
                let b_cpu = bias.to_device(Device::Cpu).contiguous().flatten(0, -1);
                Vec::<f32>::try_from(&b_cpu).expect("linear bias to Vec<f32>")
            } else {
                vec![0.0; out_dim]
            };
            (w, b)
        });
        Self {
            in_dim,
            out_dim,
            w,
            b,
        }
    }
}

#[derive(Clone, Debug)]
struct LayerNormW {
    dim: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNormW {
    fn from_tch(ln: &nn::LayerNorm) -> Self {
        let dim = ln.normalized_shape[0] as usize;
        let (w, b) = tch::no_grad(|| {
            let w = if let Some(ws) = &ln.ws {
                let c = ws.to_device(Device::Cpu).contiguous().flatten(0, -1);
                Vec::<f32>::try_from(&c).expect("ln weight to Vec<f32>")
            } else {
                vec![1.0; dim]
            };
            let b = if let Some(bs) = &ln.bs {
                let c = bs.to_device(Device::Cpu).contiguous().flatten(0, -1);
                Vec::<f32>::try_from(&c).expect("ln bias to Vec<f32>")
            } else {
                vec![0.0; dim]
            };
            (w, b)
        });
        Self { dim, w, b }
    }
}

#[derive(Clone, Debug)]
struct CpuTrunk {
    global_enc: LinearW,
    slot_enc: LinearW,
    offer_enc: LinearW,
    attn_ln: LayerNormW,
    attn_qkv: LinearW,
    attn_out: LinearW,
    tok_ffn_ln: LayerNormW,
    tok_ffn1: LinearW,
    tok_ffn2: LinearW,
    in_proj: LinearW,
    res1_ln: LayerNormW,
    res1_fc1: LinearW,
    res1_fc2: LinearW,
    res2_ln: LayerNormW,
    res2_fc1: LinearW,
    res2_fc2: LinearW,
    final_ln: LayerNormW,
}

impl CpuTrunk {
    fn from_tch(t: &crate::model::EquivariantTrunk) -> Self {
        Self {
            global_enc: LinearW::from_tch(&t.global_enc),
            slot_enc: LinearW::from_tch(&t.slot_enc),
            offer_enc: LinearW::from_tch(&t.offer_enc),
            attn_ln: LayerNormW::from_tch(&t.attn_ln),
            attn_qkv: LinearW::from_tch(&t.attn_qkv),
            attn_out: LinearW::from_tch(&t.attn_out),
            tok_ffn_ln: LayerNormW::from_tch(&t.tok_ffn_ln),
            tok_ffn1: LinearW::from_tch(&t.tok_ffn1),
            tok_ffn2: LinearW::from_tch(&t.tok_ffn2),
            in_proj: LinearW::from_tch(&t.in_proj),
            res1_ln: LayerNormW::from_tch(&t.res1_ln),
            res1_fc1: LinearW::from_tch(&t.res1_fc1),
            res1_fc2: LinearW::from_tch(&t.res1_fc2),
            res2_ln: LayerNormW::from_tch(&t.res2_ln),
            res2_fc1: LinearW::from_tch(&t.res2_fc1),
            res2_fc2: LinearW::from_tch(&t.res2_fc2),
            final_ln: LayerNormW::from_tch(&t.final_ln),
        }
    }

    fn forward_one(
        &self,
        obs: &[f32],
        scratch: &mut CpuScratch,
        h_out: &mut [f32; HIDDEN_DIM as usize],
    ) {
        let global = &obs[..GLOBAL_DIM];
        let mut active_indices = [0usize; 7];
        active_indices[0] = 0;
        let mut active_len = 1usize;

        matvec_bias(&self.global_enc, global, &mut scratch.tokens[0]);

        let mut slot_valid = [false; 3];
        for (s, valid_flag) in slot_valid.iter_mut().enumerate() {
            let start = GLOBAL_DIM + s * SLOT_DIM;
            let sl = &obs[start..start + SLOT_DIM];
            if sl[SLOT_INTACT_OFFSET] > 0.5 {
                *valid_flag = true;
                active_indices[active_len] = 1 + s;
                active_len += 1;
                matvec_bias(&self.slot_enc, sl, &mut scratch.tokens[1 + s]);
            } else {
                scratch.tokens[1 + s].fill(0.0);
            }
        }

        let mut offer_valid = [false; 3];
        for (k, valid_flag) in offer_valid.iter_mut().enumerate() {
            let start = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
            let of = &obs[start..start + OFFER_DIM];
            if of[OFFER_PRESENT_OFFSET] > 0.5 {
                *valid_flag = true;
                active_indices[active_len] = 4 + k;
                active_len += 1;
                matvec_bias(&self.offer_enc, of, &mut scratch.tokens[4 + k]);
            } else {
                scratch.tokens[4 + k].fill(0.0);
            }
        }

        for (a, &tok_idx) in active_indices[..active_len].iter().enumerate() {
            layer_norm_into(&scratch.tokens[tok_idx], &self.attn_ln, &mut scratch.tok_64);
            matvec_bias(&self.attn_qkv, &scratch.tok_64, &mut scratch.qkv[a]);
        }

        attention_active_tokens(active_len, &scratch.qkv, &mut scratch.attn_ctx);

        for (a, &tok_idx) in active_indices[..active_len].iter().enumerate() {
            matvec_bias(&self.attn_out, &scratch.attn_ctx[a], &mut scratch.tok_64);
            add_inplace(&mut scratch.tokens[tok_idx], &scratch.tok_64);

            layer_norm_into(
                &scratch.tokens[tok_idx],
                &self.tok_ffn_ln,
                &mut scratch.tok_64,
            );
            matvec_bias(&self.tok_ffn1, &scratch.tok_64, &mut scratch.tok_128);
            silu_inplace(&mut scratch.tok_128);
            matvec_bias(&self.tok_ffn2, &scratch.tok_128, &mut scratch.tok_64);
            add_inplace(&mut scratch.tokens[tok_idx], &scratch.tok_64);
        }

        let ed = ENTITY_DIM as usize;
        let mut off = 0usize;
        scratch.cat_502[off..off + GLOBAL_DIM].copy_from_slice(global);
        off += GLOBAL_DIM;
        scratch.cat_502[off..off + ed].copy_from_slice(&scratch.tokens[0]);
        off += ed;

        pool_entities(
            &scratch.tokens[1..4],
            &slot_valid,
            &mut scratch.cat_502[off..off + 2 * ed],
        );
        off += 2 * ed;
        pool_entities(
            &scratch.tokens[4..7],
            &offer_valid,
            &mut scratch.cat_502[off..off + 2 * ed],
        );

        matvec_bias(&self.in_proj, &scratch.cat_502, h_out);

        layer_norm_into(h_out, &self.res1_ln, &mut scratch.h_256_a);
        matvec_bias(&self.res1_fc1, &scratch.h_256_a, &mut scratch.h_256_b);
        silu_inplace(&mut scratch.h_256_b);
        matvec_bias(&self.res1_fc2, &scratch.h_256_b, &mut scratch.h_256_a);
        add_inplace(h_out, &scratch.h_256_a);

        layer_norm_into(h_out, &self.res2_ln, &mut scratch.h_256_a);
        matvec_bias(&self.res2_fc1, &scratch.h_256_a, &mut scratch.h_256_b);
        silu_inplace(&mut scratch.h_256_b);
        matvec_bias(&self.res2_fc2, &scratch.h_256_b, &mut scratch.h_256_a);
        add_inplace(h_out, &scratch.h_256_a);

        layer_norm_into(h_out, &self.final_ln, &mut scratch.h_256_a);
        h_out.copy_from_slice(&scratch.h_256_a);
    }

    fn forward_tile8(
        &self,
        obs_chunk: &[f32],
        count: usize,
        scatter_entities: bool,
        sc: &mut CpuTileScratch,
    ) {
        let ed = ENTITY_DIM as usize;

        // 1. Project global tokens for all `count` samples in one GEMM.
        for k in 0..GLOBAL_DIM {
            let mut v = [0.0f32; TILE];
            for i in 0..count {
                v[i] = obs_chunk[i * OBS_DIM + k];
            }
            sc.in_182_t[k] = v;
        }
        gemm_tile8(&self.global_enc, &sc.in_182_t, &mut sc.tok_64_t);

        let mut n_toks = 0usize;
        let mut n_slots = 0usize;
        let mut n_offers = 0usize;
        let mut slot_list = [(0usize, 0usize); MAX_TILE_ENTITIES];
        let mut offer_list = [(0usize, 0usize); MAX_TILE_ENTITIES];
        let mut sample_tok_len = [1usize; TILE];
        let mut sample_tok_ids = [[0usize; 7]; TILE];
        let mut slot_valid = [[false; 3]; TILE];
        let mut offer_valid = [[false; 3]; TILE];
        let mut sample_slot_tok_idx = [[usize::MAX; 3]; TILE];
        let mut sample_offer_tok_idx = [[usize::MAX; 3]; TILE];

        for i in 0..count {
            let tid = n_toks;
            n_toks += 1;
            sample_tok_ids[i][0] = tid;
            for d in 0..ed {
                sc.all_toks[tid][d] = sc.tok_64_t[d][i];
            }
            let base_obs = i * OBS_DIM;
            for s in 0..3 {
                if obs_chunk[base_obs + GLOBAL_DIM + s * SLOT_DIM + SLOT_INTACT_OFFSET] > 0.5 {
                    slot_valid[i][s] = true;
                    slot_list[n_slots] = (i, s);
                    n_slots += 1;
                }
            }
            for k in 0..3 {
                if obs_chunk
                    [base_obs + GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM + OFFER_PRESENT_OFFSET]
                    > 0.5
                {
                    offer_valid[i][k] = true;
                    offer_list[n_offers] = (i, k);
                    n_offers += 1;
                }
            }
        }

        // 2. Project active slots and offers in packed tiles of 8.
        for c_start in (0..n_slots).step_by(TILE) {
            let c_len = (n_slots - c_start).min(TILE);
            for d in 0..SLOT_DIM {
                let mut v = [0.0f32; TILE];
                for lane in 0..c_len {
                    let (si, ss) = slot_list[c_start + lane];
                    v[lane] = obs_chunk[si * OBS_DIM + GLOBAL_DIM + ss * SLOT_DIM + d];
                }
                sc.in_24_t[d] = v;
            }
            gemm_tile8(&self.slot_enc, &sc.in_24_t, &mut sc.tok_64_t);
            for lane in 0..c_len {
                let (si, ss) = slot_list[c_start + lane];
                let tid = n_toks;
                n_toks += 1;
                let pos = sample_tok_len[si];
                sample_tok_ids[si][pos] = tid;
                sample_tok_len[si] = pos + 1;
                sample_slot_tok_idx[si][ss] = tid;
                for d in 0..ed {
                    sc.all_toks[tid][d] = sc.tok_64_t[d][lane];
                }
            }
        }

        for c_start in (0..n_offers).step_by(TILE) {
            let c_len = (n_offers - c_start).min(TILE);
            for d in 0..OFFER_DIM {
                let mut v = [0.0f32; TILE];
                for lane in 0..c_len {
                    let (si, ok) = offer_list[c_start + lane];
                    v[lane] =
                        obs_chunk[si * OBS_DIM + GLOBAL_DIM + 3 * SLOT_DIM + ok * OFFER_DIM + d];
                }
                sc.in_48_t[d] = v;
            }
            gemm_tile8(&self.offer_enc, &sc.in_48_t, &mut sc.tok_64_t);
            for lane in 0..c_len {
                let (si, ok) = offer_list[c_start + lane];
                let tid = n_toks;
                n_toks += 1;
                let pos = sample_tok_len[si];
                sample_tok_ids[si][pos] = tid;
                sample_tok_len[si] = pos + 1;
                sample_offer_tok_idx[si][ok] = tid;
                for d in 0..ed {
                    sc.all_toks[tid][d] = sc.tok_64_t[d][lane];
                }
            }
        }

        // 3. Batched Attn LN + QKV projection across all active tokens in chunks of 8.
        for c_start in (0..n_toks).step_by(TILE) {
            let c_len = (n_toks - c_start).min(TILE);
            for d in 0..ed {
                let mut v = [0.0f32; TILE];
                for lane in 0..c_len {
                    v[lane] = sc.all_toks[c_start + lane][d];
                }
                sc.tok_64_t[d] = v;
            }
            layer_norm_tile8(&sc.tok_64_t, &self.attn_ln, &mut sc.tok_norm_64_t);
            gemm_tile8(&self.attn_qkv, &sc.tok_norm_64_t, &mut sc.qkv_192_t);
            for d in 0..(3 * ed) {
                let v = sc.qkv_192_t[d];
                for lane in 0..c_len {
                    sc.all_qkv[c_start + lane][d] = v[lane];
                }
            }
        }

        // 4. Per-sample 4-head attention over each sample's active tokens.
        for i in 0..count {
            let tlen = sample_tok_len[i];
            for (qa, &tid) in sample_tok_ids[i][..tlen].iter().enumerate() {
                sc.local_qkv[qa].copy_from_slice(&sc.all_qkv[tid]);
            }
            attention_active_tokens(tlen, &sc.local_qkv, &mut sc.local_ctx);
            for (qa, &tid) in sample_tok_ids[i][..tlen].iter().enumerate() {
                sc.all_ctx[tid].copy_from_slice(&sc.local_ctx[qa]);
            }
        }

        // 5. Batched Attn Out + residual + Token FFN LN/FC1/SiLU/FC2 + residual across chunks of 8.
        for c_start in (0..n_toks).step_by(TILE) {
            let c_len = (n_toks - c_start).min(TILE);
            for d in 0..ed {
                let mut vr = [0.0f32; TILE];
                let mut vc = [0.0f32; TILE];
                for lane in 0..c_len {
                    vr[lane] = sc.all_toks[c_start + lane][d];
                    vc[lane] = sc.all_ctx[c_start + lane][d];
                }
                sc.tok_res_64_t[d] = vr;
                sc.tok_64_t[d] = vc;
            }
            gemm_tile8(&self.attn_out, &sc.tok_64_t, &mut sc.tok_out_64_t);
            add_tile8_inplace(&mut sc.tok_res_64_t, &sc.tok_out_64_t);
            layer_norm_tile8(&sc.tok_res_64_t, &self.tok_ffn_ln, &mut sc.tok_norm_64_t);
            gemm_tile8(&self.tok_ffn1, &sc.tok_norm_64_t, &mut sc.tok_128_t);
            silu_tile8_inplace(&mut sc.tok_128_t);
            gemm_tile8(&self.tok_ffn2, &sc.tok_128_t, &mut sc.tok_out_64_t);
            add_tile8_inplace(&mut sc.tok_res_64_t, &sc.tok_out_64_t);
            for d in 0..ed {
                let v = sc.tok_res_64_t[d];
                for lane in 0..c_len {
                    sc.all_toks[c_start + lane][d] = v[lane];
                }
            }
        }

        // 6. Scatter post-attention entity tokens (if actor needs them) & pool into `cat_502_t`.
        for k in 0..GLOBAL_DIM {
            let mut v = [0.0f32; TILE];
            for i in 0..count {
                v[i] = obs_chunk[i * OBS_DIM + k];
            }
            sc.cat_502_t[k] = v;
        }
        for d in 0..ed {
            let mut v = [0.0f32; TILE];
            for i in 0..count {
                v[i] = sc.all_toks[sample_tok_ids[i][0]][d];
            }
            sc.cat_502_t[GLOBAL_DIM + d] = v;
        }

        let mut slot_pooled_tmp = [0.0f32; 2 * ENTITY_DIM as usize];
        let mut offer_pooled_tmp = [0.0f32; 2 * ENTITY_DIM as usize];

        for i in 0..count {
            let mut slot_tmp = [[0.0f32; ENTITY_DIM as usize]; 3];
            let mut offer_tmp = [[0.0f32; ENTITY_DIM as usize]; 3];
            for s in 0..3 {
                let tid = sample_slot_tok_idx[i][s];
                if tid != usize::MAX {
                    slot_tmp[s].copy_from_slice(&sc.all_toks[tid]);
                }
            }
            for k in 0..3 {
                let tid = sample_offer_tok_idx[i][k];
                if tid != usize::MAX {
                    offer_tmp[k].copy_from_slice(&sc.all_toks[tid]);
                }
            }

            pool_entities(&slot_tmp, &slot_valid[i], &mut slot_pooled_tmp);
            pool_entities(&offer_tmp, &offer_valid[i], &mut offer_pooled_tmp);

            let s_off = GLOBAL_DIM + ed;
            let o_off = GLOBAL_DIM + 3 * ed;
            for d in 0..(2 * ed) {
                sc.cat_502_t[s_off + d][i] = slot_pooled_tmp[d];
                sc.cat_502_t[o_off + d][i] = offer_pooled_tmp[d];
            }
            if scatter_entities {
                sc.slot_toks[i] = slot_tmp;
                sc.offer_toks[i] = offer_tmp;
            }
        }
        if count < TILE {
            for row in &mut sc.cat_502_t[(GLOBAL_DIM + ed)..CAT_DIM] {
                row[count..TILE].fill(0.0);
            }
        }

        // 7. 2-Block Pre-Norm ResNet + Final LN directly in `[256][8]`.
        gemm_tile8(&self.in_proj, &sc.cat_502_t, &mut sc.h_out_t);

        layer_norm_tile8(&sc.h_out_t, &self.res1_ln, &mut sc.h_a_t);
        gemm_tile8(&self.res1_fc1, &sc.h_a_t, &mut sc.h_b_t);
        silu_tile8_inplace(&mut sc.h_b_t);
        gemm_tile8(&self.res1_fc2, &sc.h_b_t, &mut sc.h_a_t);
        add_tile8_inplace(&mut sc.h_out_t, &sc.h_a_t);

        layer_norm_tile8(&sc.h_out_t, &self.res2_ln, &mut sc.h_a_t);
        gemm_tile8(&self.res2_fc1, &sc.h_a_t, &mut sc.h_b_t);
        silu_tile8_inplace(&mut sc.h_b_t);
        gemm_tile8(&self.res2_fc2, &sc.h_b_t, &mut sc.h_a_t);
        add_tile8_inplace(&mut sc.h_out_t, &sc.h_a_t);

        layer_norm_tile8(&sc.h_out_t, &self.final_ln, &mut sc.h_a_t);
        sc.h_out_t.copy_from_slice(&sc.h_a_t);
    }
}

/// Pure-Rust `Send + Sync` inference snapshot of `PolicyValueNet` using safe auto-vectorized kernels.
#[derive(Clone, Debug)]
pub struct CpuNet {
    actor_trunk: CpuTrunk,
    actor_board: LinearW,
    actor_trick_family: LinearW,
    actor_slot_fc1: LinearW,
    actor_slot_fc2: LinearW,
    actor_discard: LinearW,
    actor_fam_rule: LinearW,
    actor_shop_decision: LinearW,
    actor_offer_fc1: LinearW,
    actor_offer_fc2: LinearW,
    critic_trunk: CpuTrunk,
    value_fc1: LinearW,
    value_fc2: LinearW,
    clear_fc1: LinearW,
    clear_fc2: LinearW,
    bin_centers: [f32; NUM_VALUE_BINS as usize],
}

/// Reusable zero-allocation scratch buffer for single-sample `CpuNet` calls.
#[derive(Clone, Debug)]
pub struct CpuScratch {
    tokens: [[f32; ENTITY_DIM as usize]; 7],
    qkv: [[f32; 3 * ENTITY_DIM as usize]; 7],
    attn_ctx: [[f32; ENTITY_DIM as usize]; 7],
    tok_64: [f32; ENTITY_DIM as usize],
    tok_128: [f32; TOKEN_FFN_DIM as usize],
    cat_502: [f32; CAT_DIM],
    h_256_a: [f32; HIDDEN_DIM as usize],
    h_256_b: [f32; HIDDEN_DIM as usize],
    ent_in: [f32; (HIDDEN_DIM + ENTITY_DIM) as usize],
    ent_hidden: [f32; ENTITY_HEAD_HIDDEN as usize],
    critic_hidden: [f32; CRITIC_HEAD_HIDDEN as usize],
    val_logits: [f32; NUM_VALUE_BINS as usize],
}

impl Default for CpuScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuScratch {
    pub fn new() -> Self {
        Self {
            tokens: [[0.0; ENTITY_DIM as usize]; 7],
            qkv: [[0.0; 3 * ENTITY_DIM as usize]; 7],
            attn_ctx: [[0.0; ENTITY_DIM as usize]; 7],
            tok_64: [0.0; ENTITY_DIM as usize],
            tok_128: [0.0; TOKEN_FFN_DIM as usize],
            cat_502: [0.0; CAT_DIM],
            h_256_a: [0.0; HIDDEN_DIM as usize],
            h_256_b: [0.0; HIDDEN_DIM as usize],
            ent_in: [0.0; (HIDDEN_DIM + ENTITY_DIM) as usize],
            ent_hidden: [0.0; ENTITY_HEAD_HIDDEN as usize],
            critic_hidden: [0.0; CRITIC_HEAD_HIDDEN as usize],
            val_logits: [0.0; NUM_VALUE_BINS as usize],
        }
    }
}

/// Reusable zero-allocation scratch buffer for 8-sample micro-tiled `CpuNet` batch calls.
/// Heap-backed once per thread via `thread_local!` to avoid macOS 512 KB worker stack overflow.
#[derive(Clone, Debug)]
struct CpuTileScratch {
    in_182_t: Box<[[f32; TILE]]>,
    in_24_t: Box<[[f32; TILE]]>,
    in_48_t: Box<[[f32; TILE]]>,
    tok_64_t: Box<[[f32; TILE]]>,
    tok_norm_64_t: Box<[[f32; TILE]]>,
    tok_res_64_t: Box<[[f32; TILE]]>,
    tok_out_64_t: Box<[[f32; TILE]]>,
    tok_128_t: Box<[[f32; TILE]]>,
    qkv_192_t: Box<[[f32; TILE]]>,
    all_toks: Box<[[f32; ENTITY_DIM as usize]]>,
    all_qkv: Box<[[f32; 3 * ENTITY_DIM as usize]]>,
    all_ctx: Box<[[f32; ENTITY_DIM as usize]]>,
    local_qkv: Box<[[f32; 3 * ENTITY_DIM as usize]]>,
    local_ctx: Box<[[f32; ENTITY_DIM as usize]]>,
    cat_502_t: Box<[[f32; TILE]]>,
    h_a_t: Box<[[f32; TILE]]>,
    h_b_t: Box<[[f32; TILE]]>,
    h_out_t: Box<[[f32; TILE]]>,
    slot_toks: Box<[[[f32; ENTITY_DIM as usize]; 3]]>,
    offer_toks: Box<[[[f32; ENTITY_DIM as usize]; 3]]>,
    ent_in: [f32; (HIDDEN_DIM + ENTITY_DIM) as usize],
    ent_hidden: [f32; ENTITY_HEAD_HIDDEN as usize],
    critic_h_t: Box<[[f32; TILE]]>,
    val_logits_t: Box<[[f32; TILE]]>,
    clear_logit_t: [[f32; TILE]; 1],
}

impl CpuTileScratch {
    fn new() -> Self {
        Self {
            in_182_t: vec![[0.0; TILE]; GLOBAL_DIM].into_boxed_slice(),
            in_24_t: vec![[0.0; TILE]; SLOT_DIM].into_boxed_slice(),
            in_48_t: vec![[0.0; TILE]; OFFER_DIM].into_boxed_slice(),
            tok_64_t: vec![[0.0; TILE]; ENTITY_DIM as usize].into_boxed_slice(),
            tok_norm_64_t: vec![[0.0; TILE]; ENTITY_DIM as usize].into_boxed_slice(),
            tok_res_64_t: vec![[0.0; TILE]; ENTITY_DIM as usize].into_boxed_slice(),
            tok_out_64_t: vec![[0.0; TILE]; ENTITY_DIM as usize].into_boxed_slice(),
            tok_128_t: vec![[0.0; TILE]; TOKEN_FFN_DIM as usize].into_boxed_slice(),
            qkv_192_t: vec![[0.0; TILE]; 3 * ENTITY_DIM as usize].into_boxed_slice(),
            all_toks: vec![[0.0; ENTITY_DIM as usize]; MAX_TILE_TOKENS].into_boxed_slice(),
            all_qkv: vec![[0.0; 3 * ENTITY_DIM as usize]; MAX_TILE_TOKENS].into_boxed_slice(),
            all_ctx: vec![[0.0; ENTITY_DIM as usize]; MAX_TILE_TOKENS].into_boxed_slice(),
            local_qkv: vec![[0.0; 3 * ENTITY_DIM as usize]; 7].into_boxed_slice(),
            local_ctx: vec![[0.0; ENTITY_DIM as usize]; 7].into_boxed_slice(),
            cat_502_t: vec![[0.0; TILE]; CAT_DIM].into_boxed_slice(),
            h_a_t: vec![[0.0; TILE]; HIDDEN_DIM as usize].into_boxed_slice(),
            h_b_t: vec![[0.0; TILE]; HIDDEN_DIM as usize].into_boxed_slice(),
            h_out_t: vec![[0.0; TILE]; HIDDEN_DIM as usize].into_boxed_slice(),
            slot_toks: vec![[[0.0; ENTITY_DIM as usize]; 3]; TILE].into_boxed_slice(),
            offer_toks: vec![[[0.0; ENTITY_DIM as usize]; 3]; TILE].into_boxed_slice(),
            ent_in: [0.0; (HIDDEN_DIM + ENTITY_DIM) as usize],
            ent_hidden: [0.0; ENTITY_HEAD_HIDDEN as usize],
            critic_h_t: vec![[0.0; TILE]; CRITIC_HEAD_HIDDEN as usize].into_boxed_slice(),
            val_logits_t: vec![[0.0; TILE]; NUM_VALUE_BINS as usize].into_boxed_slice(),
            clear_logit_t: [[0.0; TILE]; 1],
        }
    }
}

thread_local! {
    static TILE_SCRATCH: RefCell<CpuTileScratch> = RefCell::new(CpuTileScratch::new());
}

impl CpuNet {
    pub fn from_net(net: &PolicyValueNet) -> Self {
        let mut bin_centers = [0.0f32; NUM_VALUE_BINS as usize];
        for (k, c) in bin_centers.iter_mut().enumerate() {
            *c = VALUE_MIN + (k as f32) * BIN_WIDTH;
        }
        Self {
            actor_trunk: CpuTrunk::from_tch(&net.actor_trunk),
            actor_board: LinearW::from_tch(&net.actor_board),
            actor_trick_family: LinearW::from_tch(&net.actor_trick_family),
            actor_slot_fc1: LinearW::from_tch(&net.actor_slot_fc1),
            actor_slot_fc2: LinearW::from_tch(&net.actor_slot_fc2),
            actor_discard: LinearW::from_tch(&net.actor_discard),
            actor_fam_rule: LinearW::from_tch(&net.actor_fam_rule),
            actor_shop_decision: LinearW::from_tch(&net.actor_shop_decision),
            actor_offer_fc1: LinearW::from_tch(&net.actor_offer_fc1),
            actor_offer_fc2: LinearW::from_tch(&net.actor_offer_fc2),
            critic_trunk: CpuTrunk::from_tch(&net.critic_trunk),
            value_fc1: LinearW::from_tch(&net.value_fc1),
            value_fc2: LinearW::from_tch(&net.value_fc2),
            clear_fc1: LinearW::from_tch(&net.clear_fc1),
            clear_fc2: LinearW::from_tch(&net.clear_fc2),
            bin_centers,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_actor_heads(
        &self,
        h_a: &[f32; HIDDEN_DIM as usize],
        slot_toks: &[[f32; ENTITY_DIM as usize]; 3],
        offer_toks: &[[f32; ENTITY_DIM as usize]; 3],
        mask: &[bool],
        out_lp: &mut [f32],
        ent_in: &mut [f32],
        ent_hidden: &mut [f32],
    ) {
        let hd = HIDDEN_DIM as usize;
        let ed = ENTITY_DIM as usize;
        out_lp.fill(NEG_MASK_F32);

        let has_board = mask[0] || mask[1];
        let has_trick = mask[2..24].iter().any(|&x| x);
        let has_trick_slots = mask[9..24].iter().any(|&x| x);
        let has_sg = mask[24] || mask[25] || mask[26];
        let has_disc = mask[27..42].iter().any(|&x| x);
        let has_fam = mask[42] || mask[43];
        let any_buy = mask[44] || mask[45] || mask[46];
        let leave_ok = mask[47];
        let has_shop = any_buy || leave_ok;

        if has_board {
            let mut board_logits = [0.0f32; 2];
            matvec_bias(&self.actor_board, h_a, &mut board_logits);
            masked_log_softmax_slice(&board_logits, &mask[0..2], &mut out_lp[0..2]);
        }

        let mut slot_scores = [[0.0f32; 6]; 3];
        if has_trick_slots || has_sg {
            ent_in[..hd].copy_from_slice(h_a);
            for s in 0..3 {
                let slot_needed = (has_trick_slots
                    && (mask[9 + s]
                        || mask[12 + s]
                        || mask[15 + s]
                        || mask[18 + s]
                        || mask[21 + s]))
                    || mask[24 + s];
                if slot_needed {
                    ent_in[hd..hd + ed].copy_from_slice(&slot_toks[s]);
                    matvec_bias(&self.actor_slot_fc1, ent_in, ent_hidden);
                    silu_inplace(ent_hidden);
                    matvec_bias(&self.actor_slot_fc2, ent_hidden, &mut slot_scores[s]);
                }
            }
        }

        if has_trick {
            let mut fam_logits = [0.0f32; 12];
            matvec_bias(&self.actor_trick_family, h_a, &mut fam_logits);
            let mut fam_mask = [false; 12];
            fam_mask[..7].copy_from_slice(&mask[2..9]);
            for f in 0..5 {
                fam_mask[7 + f] = mask[9 + f * 3] || mask[10 + f * 3] || mask[11 + f * 3];
            }
            let mut fam_lp = [0.0f32; 12];
            masked_log_softmax_slice(&fam_logits, &fam_mask, &mut fam_lp);
            out_lp[2..9].copy_from_slice(&fam_lp[..7]);
            for f in 0..5 {
                if fam_mask[7 + f] {
                    let l_s = [slot_scores[0][f], slot_scores[1][f], slot_scores[2][f]];
                    let mut within = [0.0f32; 3];
                    masked_log_softmax_slice(&l_s, &mask[9 + f * 3..12 + f * 3], &mut within);
                    for s in 0..3 {
                        out_lp[9 + f * 3 + s] = fam_lp[7 + f] + within[s];
                    }
                }
            }
        }

        if has_sg {
            let sg_logits = [slot_scores[0][5], slot_scores[1][5], slot_scores[2][5]];
            masked_log_softmax_slice(&sg_logits, &mask[24..27], &mut out_lp[24..27]);
        }

        if has_disc {
            let mut disc_logits = [0.0f32; 15];
            matvec_bias(&self.actor_discard, h_a, &mut disc_logits);
            masked_log_softmax_slice(&disc_logits, &mask[27..42], &mut out_lp[27..42]);
        }

        if has_fam {
            let mut fr_logits = [0.0f32; 2];
            matvec_bias(&self.actor_fam_rule, h_a, &mut fr_logits);
            masked_log_softmax_slice(&fr_logits, &mask[42..44], &mut out_lp[42..44]);
        }

        if has_shop {
            let mut offer_logits = [0.0f32; 3];
            if any_buy {
                ent_in[..hd].copy_from_slice(h_a);
                for k in 0..3 {
                    if mask[44 + k] {
                        ent_in[hd..hd + ed].copy_from_slice(&offer_toks[k]);
                        matvec_bias(&self.actor_offer_fc1, ent_in, ent_hidden);
                        silu_inplace(ent_hidden);
                        let mut one = [0.0f32; 1];
                        matvec_bias(&self.actor_offer_fc2, ent_hidden, &mut one);
                        offer_logits[k] = one[0];
                    }
                }
            }
            let mut shop_dec_logits = [0.0f32; 2];
            matvec_bias(&self.actor_shop_decision, h_a, &mut shop_dec_logits);
            let mut shop_dec_lp = [0.0f32; 2];
            masked_log_softmax_slice(&shop_dec_logits, &[any_buy, leave_ok], &mut shop_dec_lp);
            if any_buy {
                let mut within_offer_lp = [0.0f32; 3];
                masked_log_softmax_slice(&offer_logits, &mask[44..47], &mut within_offer_lp);
                for k in 0..3 {
                    out_lp[44 + k] = shop_dec_lp[0] + within_offer_lp[k];
                }
            }
            out_lp[47] = shop_dec_lp[1];
        }

        let active_phases = usize::from(has_board)
            + usize::from(has_trick)
            + usize::from(has_sg)
            + usize::from(has_disc)
            + usize::from(has_fam)
            + usize::from(has_shop);
        let shift = if active_phases > 1 {
            (active_phases as f32).ln()
        } else {
            0.0
        };
        for (lp, &ok) in out_lp.iter_mut().zip(mask.iter()) {
            if ok {
                *lp -= shift;
            } else {
                *lp = NEG_MASK_F32;
            }
        }
    }

    pub fn infer_actor_one(
        &self,
        obs: &[f32],
        mask: &[bool],
        out_lp: &mut [f32],
        scratch: &mut CpuScratch,
    ) {
        debug_assert_eq!(obs.len(), OBS_DIM);
        debug_assert_eq!(mask.len(), NUM_ACTIONS);
        debug_assert_eq!(out_lp.len(), NUM_ACTIONS);

        let mut h_a = [0.0f32; HIDDEN_DIM as usize];
        self.actor_trunk.forward_one(obs, scratch, &mut h_a);
        let mut slots = [[0.0f32; ENTITY_DIM as usize]; 3];
        let mut offers = [[0.0f32; ENTITY_DIM as usize]; 3];
        slots.copy_from_slice(&scratch.tokens[1..4]);
        offers.copy_from_slice(&scratch.tokens[4..7]);
        self.infer_actor_heads(
            &h_a,
            &slots,
            &offers,
            mask,
            out_lp,
            &mut scratch.ent_in,
            &mut scratch.ent_hidden,
        );
    }

    /// Returns `(value_expectation, p_nodeath)`.
    pub fn infer_critic_one(&self, obs: &[f32], scratch: &mut CpuScratch) -> (f32, f32) {
        debug_assert_eq!(obs.len(), OBS_DIM);
        let mut h_c = [0.0f32; HIDDEN_DIM as usize];
        self.critic_trunk.forward_one(obs, scratch, &mut h_c);

        matvec_bias(&self.value_fc1, &h_c, &mut scratch.critic_hidden);
        silu_inplace(&mut scratch.critic_hidden);
        matvec_bias(
            &self.value_fc2,
            &scratch.critic_hidden,
            &mut scratch.val_logits,
        );
        let val = hl_expectation(&scratch.val_logits, &self.bin_centers);

        matvec_bias(&self.clear_fc1, &h_c, &mut scratch.critic_hidden);
        silu_inplace(&mut scratch.critic_hidden);
        let mut clr_logit = [0.0f32; 1];
        matvec_bias(&self.clear_fc2, &scratch.critic_hidden, &mut clr_logit);
        let clr_p = 1.0f32 / (1.0f32 + (-clr_logit[0]).exp());
        (val, clr_p)
    }

    #[cfg(test)]
    pub fn infer_full_one(
        &self,
        obs: &[f32],
        mask: &[bool],
        out_lp: &mut [f32],
        scratch: &mut CpuScratch,
    ) -> (f32, f32) {
        self.infer_actor_one(obs, mask, out_lp, scratch);
        self.infer_critic_one(obs, scratch)
    }

    pub fn infer_batch_actor(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        assert!(obs_flat.len() >= batch * OBS_DIM);
        assert!(mask_flat.len() >= batch * NUM_ACTIONS);
        assert!(out_lp.len() >= batch * NUM_ACTIONS);

        if batch == 1 {
            let mut sc = CpuScratch::new();
            self.infer_actor_one(
                &obs_flat[..OBS_DIM],
                &mask_flat[..NUM_ACTIONS],
                &mut out_lp[..NUM_ACTIONS],
                &mut sc,
            );
            return;
        }

        let hd = HIDDEN_DIM as usize;
        out_lp[..batch * NUM_ACTIONS]
            .par_chunks_mut(TILE * NUM_ACTIONS)
            .enumerate()
            .for_each(|(tile_idx, lp_chunk)| {
                TILE_SCRATCH.with_borrow_mut(|sc| {
                    let start = tile_idx * TILE;
                    let count = lp_chunk.len() / NUM_ACTIONS;
                    let obs_chunk = &obs_flat[start * OBS_DIM..(start + count) * OBS_DIM];
                    let mask_chunk = &mask_flat[start * NUM_ACTIONS..(start + count) * NUM_ACTIONS];

                    self.actor_trunk.forward_tile8(obs_chunk, count, true, sc);
                    for lane in 0..count {
                        let mut h_a = [0.0f32; HIDDEN_DIM as usize];
                        for d in 0..hd {
                            h_a[d] = sc.h_out_t[d][lane];
                        }
                        self.infer_actor_heads(
                            &h_a,
                            &sc.slot_toks[lane],
                            &sc.offer_toks[lane],
                            &mask_chunk[lane * NUM_ACTIONS..(lane + 1) * NUM_ACTIONS],
                            &mut lp_chunk[lane * NUM_ACTIONS..(lane + 1) * NUM_ACTIONS],
                            &mut sc.ent_in,
                            &mut sc.ent_hidden,
                        );
                    }
                });
            });
    }

    pub fn infer_batch_critic(
        &self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_cp: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        assert!(obs_flat.len() >= batch * OBS_DIM);
        assert!(out_v.len() >= batch && out_cp.len() >= batch);

        if batch == 1 {
            let mut sc = CpuScratch::new();
            let (v, cp) = self.infer_critic_one(&obs_flat[..OBS_DIM], &mut sc);
            out_v[0] = v;
            out_cp[0] = cp;
            return;
        }

        out_v[..batch]
            .par_chunks_mut(TILE)
            .zip(out_cp[..batch].par_chunks_mut(TILE))
            .enumerate()
            .for_each(|(tile_idx, (v_chunk, cp_chunk))| {
                TILE_SCRATCH.with_borrow_mut(|sc| {
                    let start = tile_idx * TILE;
                    let count = v_chunk.len();
                    let obs_chunk = &obs_flat[start * OBS_DIM..(start + count) * OBS_DIM];

                    self.critic_trunk.forward_tile8(obs_chunk, count, false, sc);

                    gemm_tile8(&self.value_fc1, &sc.h_out_t, &mut sc.critic_h_t);
                    silu_tile8_inplace(&mut sc.critic_h_t);
                    gemm_tile8(&self.value_fc2, &sc.critic_h_t, &mut sc.val_logits_t);

                    gemm_tile8(&self.clear_fc1, &sc.h_out_t, &mut sc.critic_h_t);
                    silu_tile8_inplace(&mut sc.critic_h_t);
                    gemm_tile8(&self.clear_fc2, &sc.critic_h_t, &mut sc.clear_logit_t);

                    for lane in 0..count {
                        let mut logits = [0.0f32; NUM_VALUE_BINS as usize];
                        for k in 0..(NUM_VALUE_BINS as usize) {
                            logits[k] = sc.val_logits_t[k][lane];
                        }
                        v_chunk[lane] = hl_expectation(&logits, &self.bin_centers);
                        cp_chunk[lane] = 1.0f32 / (1.0f32 + (-sc.clear_logit_t[0][lane]).exp());
                    }
                });
            });
    }

    pub fn infer_batch_full(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
        out_v: &mut [f32],
        out_cp: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        self.infer_batch_actor(obs_flat, mask_flat, batch, out_lp);
        self.infer_batch_critic(obs_flat, batch, out_v, out_cp);
    }
}

/// Safe 4-row-tiled auto-vectorized matrix-vector multiply + bias.
fn matvec_bias(lw: &LinearW, x: &[f32], out: &mut [f32]) {
    let in_dim = lw.in_dim;
    let out_dim = lw.out_dim;
    assert_eq!(x.len(), in_dim);
    assert_eq!(out.len(), out_dim);

    let (x_chunks, x_rem) = x.as_chunks::<4>();

    let mut r = 0usize;
    while r + 4 <= out_dim {
        let base = r * in_dim;
        let r0 = &lw.w[base..base + in_dim];
        let r1 = &lw.w[base + in_dim..base + 2 * in_dim];
        let r2 = &lw.w[base + 2 * in_dim..base + 3 * in_dim];
        let r3 = &lw.w[base + 3 * in_dim..base + 4 * in_dim];

        let mut a0 = [0.0f32; 4];
        let mut a1 = [0.0f32; 4];
        let mut a2 = [0.0f32; 4];
        let mut a3 = [0.0f32; 4];

        for ((((xc, c0), c1), c2), c3) in x_chunks
            .iter()
            .zip(r0.as_chunks::<4>().0.iter())
            .zip(r1.as_chunks::<4>().0.iter())
            .zip(r2.as_chunks::<4>().0.iter())
            .zip(r3.as_chunks::<4>().0.iter())
        {
            for j in 0..4 {
                let xj = xc[j];
                a0[j] += c0[j] * xj;
                a1[j] += c1[j] * xj;
                a2[j] += c2[j] * xj;
                a3[j] += c3[j] * xj;
            }
        }

        let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]) + lw.b[r];
        let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]) + lw.b[r + 1];
        let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]) + lw.b[r + 2];
        let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]) + lw.b[r + 3];

        let rem_off = in_dim - x_rem.len();
        for (j, &xj) in x_rem.iter().enumerate() {
            s0 += r0[rem_off + j] * xj;
            s1 += r1[rem_off + j] * xj;
            s2 += r2[rem_off + j] * xj;
            s3 += r3[rem_off + j] * xj;
        }

        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }

    while r < out_dim {
        let row = &lw.w[r * in_dim..(r + 1) * in_dim];
        let mut a = [0.0f32; 4];
        for (xc, rc) in x_chunks.iter().zip(row.as_chunks::<4>().0.iter()) {
            for j in 0..4 {
                a[j] += rc[j] * xc[j];
            }
        }
        let mut s = (a[0] + a[1]) + (a[2] + a[3]) + lw.b[r];
        let rem_off = in_dim - x_rem.len();
        for (j, &xj) in x_rem.iter().enumerate() {
            s += row[rem_off + j] * xj;
        }
        out[r] = s;
        r += 1;
    }
}

/// Safe 8-sample micro-tiled GEMM across 4 output rows simultaneously.
fn gemm_tile8(lw: &LinearW, x_t: &[[f32; TILE]], out_t: &mut [[f32; TILE]]) {
    let in_dim = lw.in_dim;
    let out_dim = lw.out_dim;
    assert_eq!(x_t.len(), in_dim);
    assert_eq!(out_t.len(), out_dim);

    let mut r = 0usize;
    while r + 4 <= out_dim {
        let base = r * in_dim;
        let r0 = &lw.w[base..base + in_dim];
        let r1 = &lw.w[base + in_dim..base + 2 * in_dim];
        let r2 = &lw.w[base + 2 * in_dim..base + 3 * in_dim];
        let r3 = &lw.w[base + 3 * in_dim..base + 4 * in_dim];

        let mut a0 = [lw.b[r]; TILE];
        let mut a1 = [lw.b[r + 1]; TILE];
        let mut a2 = [lw.b[r + 2]; TILE];
        let mut a3 = [lw.b[r + 3]; TILE];

        for ((((xv, &w0), &w1), &w2), &w3) in x_t
            .iter()
            .zip(r0.iter())
            .zip(r1.iter())
            .zip(r2.iter())
            .zip(r3.iter())
        {
            for t in 0..TILE {
                let x = xv[t];
                a0[t] += w0 * x;
                a1[t] += w1 * x;
                a2[t] += w2 * x;
                a3[t] += w3 * x;
            }
        }

        out_t[r] = a0;
        out_t[r + 1] = a1;
        out_t[r + 2] = a2;
        out_t[r + 3] = a3;
        r += 4;
    }

    while r < out_dim {
        let row = &lw.w[r * in_dim..(r + 1) * in_dim];
        let mut a = [lw.b[r]; TILE];
        for (xv, &w) in x_t.iter().zip(row.iter()) {
            for t in 0..TILE {
                a[t] += w * xv[t];
            }
        }
        out_t[r] = a;
        r += 1;
    }
}

fn layer_norm_into(x: &[f32], ln: &LayerNormW, out: &mut [f32]) {
    let n = ln.dim;
    assert_eq!(x.len(), n);
    assert_eq!(out.len(), n);
    let nf = n as f32;
    let mean = x.iter().copied().sum::<f32>() / nf;
    let mut var = 0.0f32;
    for &xi in x {
        let d = xi - mean;
        var += d * d;
    }
    let inv_std = 1.0f32 / (var / nf + 1.0e-5f32).sqrt();
    for ((dst, &xi), (&w, &b)) in out
        .iter_mut()
        .zip(x.iter())
        .zip(ln.w.iter().zip(ln.b.iter()))
    {
        *dst = ((xi - mean) * inv_std) * w + b;
    }
}

fn layer_norm_tile8(x_t: &[[f32; TILE]], ln: &LayerNormW, out_t: &mut [[f32; TILE]]) {
    let n = ln.dim;
    assert_eq!(x_t.len(), n);
    assert_eq!(out_t.len(), n);
    let inv_n = 1.0f32 / (n as f32);

    let mut mean = [0.0f32; TILE];
    for xv in x_t.iter() {
        for t in 0..TILE {
            mean[t] += xv[t];
        }
    }
    for m in &mut mean {
        *m *= inv_n;
    }

    let mut var = [0.0f32; TILE];
    for xv in x_t.iter() {
        for t in 0..TILE {
            let d = xv[t] - mean[t];
            var[t] += d * d;
        }
    }
    let mut inv_std = [0.0f32; TILE];
    for t in 0..TILE {
        inv_std[t] = 1.0f32 / (var[t] * inv_n + 1.0e-5f32).sqrt();
    }

    for ((dst, xv), (&w, &b)) in out_t
        .iter_mut()
        .zip(x_t.iter())
        .zip(ln.w.iter().zip(ln.b.iter()))
    {
        for t in 0..TILE {
            dst[t] = ((xv[t] - mean[t]) * inv_std[t]) * w + b;
        }
    }
}

#[inline]
fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let xv = *v;
        *v = xv / (1.0f32 + (-xv).exp());
    }
}

#[inline]
fn silu_tile8_inplace(x_t: &mut [[f32; TILE]]) {
    for xv in x_t.iter_mut() {
        for x in xv.iter_mut() {
            let v = *x;
            *x = v / (1.0f32 + (-v).exp());
        }
    }
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
fn add_tile8_inplace(dst_t: &mut [[f32; TILE]], src_t: &[[f32; TILE]]) {
    for (dv, sv) in dst_t.iter_mut().zip(src_t.iter()) {
        for t in 0..TILE {
            dv[t] += sv[t];
        }
    }
}

#[inline]
fn dot_small(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

fn attention_active_tokens(
    active_len: usize,
    qkv: &[[f32; 3 * ENTITY_DIM as usize]],
    attn_ctx: &mut [[f32; ENTITY_DIM as usize]],
) {
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let ed = ENTITY_DIM as usize;
    let hd = HEAD_DIM as usize;
    let n_heads = ATTN_HEADS as usize;
    for qa in 0..active_len {
        attn_ctx[qa].fill(0.0);
        for head in 0..n_heads {
            let off = head * hd;
            let q = &qkv[qa][off..off + hd];
            let mut scores = [0.0f32; 7];
            let mut max_s = f32::NEG_INFINITY;
            for ka in 0..active_len {
                let k = &qkv[ka][ed + off..ed + off + hd];
                let s = dot_small(q, k) * scale;
                scores[ka] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_w = 0.0f32;
            for sc in &mut scores[..active_len] {
                let w = (*sc - max_s).exp();
                *sc = w;
                sum_w += w;
            }
            let inv_sum = 1.0f32 / sum_w.max(1.0e-12);
            let out_h = &mut attn_ctx[qa][off..off + hd];
            for (ka, &w_raw) in scores[..active_len].iter().enumerate() {
                let w = w_raw * inv_sum;
                let v = &qkv[ka][2 * ed + off..2 * ed + off + hd];
                for (dst, &vj) in out_h.iter_mut().zip(v.iter()) {
                    *dst += w * vj;
                }
            }
        }
    }
}

fn hl_expectation(
    val_logits: &[f32; NUM_VALUE_BINS as usize],
    bin_centers: &[f32; NUM_VALUE_BINS as usize],
) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &x in val_logits.iter() {
        if x > max_v {
            max_v = x;
        }
    }
    let mut sum_e = 0.0f32;
    let mut weighted = 0.0f32;
    for (&logit, &center) in val_logits.iter().zip(bin_centers.iter()) {
        let e = (logit - max_v).exp();
        sum_e += e;
        weighted += e * center;
    }
    weighted / sum_e.max(1.0e-12)
}

fn pool_entities(toks: &[[f32; ENTITY_DIM as usize]], valid: &[bool], out_mean_max: &mut [f32]) {
    let ed = ENTITY_DIM as usize;
    let (mean_out, max_out) = out_mean_max.split_at_mut(ed);
    mean_out.fill(0.0);
    let mut count = 0usize;
    let mut first = true;
    for (tok, &ok) in toks.iter().zip(valid.iter()) {
        if !ok {
            continue;
        }
        count += 1;
        if first {
            first = false;
            max_out.copy_from_slice(tok);
        } else {
            for (m, &t) in max_out.iter_mut().zip(tok.iter()) {
                if t > *m {
                    *m = t;
                }
            }
        }
        for (s, &t) in mean_out.iter_mut().zip(tok.iter()) {
            *s += t;
        }
    }
    if count == 0 {
        max_out.fill(0.0);
    } else {
        let inv = 1.0f32 / (count as f32);
        for s in mean_out.iter_mut() {
            *s *= inv;
        }
    }
}

fn masked_log_softmax_slice(logits: &[f32], mask: &[bool], out: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for (&l, &ok) in logits.iter().zip(mask.iter()) {
        let m = if ok { l } else { NEG_MASK_F32 };
        if m > max_v {
            max_v = m;
        }
    }
    let mut sum_exp = 0.0f32;
    for ((dst, &l), &ok) in out.iter_mut().zip(logits.iter()).zip(mask.iter()) {
        let m = if ok { l } else { NEG_MASK_F32 };
        let d = m - max_v;
        *dst = d;
        sum_exp += d.exp();
    }
    let lse = sum_exp.ln();
    for dst in out.iter_mut() {
        *dst -= lse;
    }
}
