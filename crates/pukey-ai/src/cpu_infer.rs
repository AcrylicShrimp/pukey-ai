use pukey_blas::{sgemm_nt, sgemm_nt_add};
use pukey_sim::{
    GLOBAL_DIM, NUM_ACTIONS, OBS_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET,
};
use rayon::prelude::*;
use std::cell::RefCell;
use tch::{Device, nn};

use crate::model::{
    ATTN_HEADS, BIN_WIDTH, CRITIC_HEAD_HIDDEN, ENTITY_DIM, ENTITY_HEAD_HIDDEN, HEAD_DIM,
    HIDDEN_DIM, MOE_EXPERT_DIM, MOE_EXPERTS, MOE_TOTAL_DIM, MoeResBlock, NUM_VALUE_BINS,
    PolicyValueNet, TOKEN_FFN_DIM, VALUE_MIN,
};

const NEG_MASK_F32: f32 = -1.0e9;
const MIN_PAR_CHUNK: usize = 16;
const SEQ_BLAS_TILE: usize = 256;
const CAT_DIM: usize = GLOBAL_DIM + 5 * ENTITY_DIM as usize;
const N_EXP: usize = MOE_EXPERTS as usize;
const EXP_D: usize = MOE_EXPERT_DIM as usize;
const MOE_D: usize = MOE_TOTAL_DIM as usize;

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
struct CpuMoeBlock {
    ln: LayerNormW,
    router: LinearW,
    fc1: LinearW, // HIDDEN_DIM -> MOE_TOTAL_DIM
    fc2: LinearW, // MOE_TOTAL_DIM -> HIDDEN_DIM
}

impl CpuMoeBlock {
    fn from_tch(m: &MoeResBlock) -> Self {
        Self {
            ln: LayerNormW::from_tch(&m.ln),
            router: LinearW::from_tch(&m.router),
            fc1: LinearW::from_tch(&m.fc1),
            fc2: LinearW::from_tch(&m.fc2),
        }
    }

    /// Returns `(probs, gates)` where `probs = softmax(logits)` and `gates = probs / ||probs||_2`.
    #[inline]
    fn soft_gates(logits: &[f32; N_EXP]) -> ([f32; N_EXP], [f32; N_EXP]) {
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut probs = [0.0f32; N_EXP];
        let mut sum_e = 0.0f32;
        for (dst, &v) in probs.iter_mut().zip(logits.iter()) {
            let e = fast_exp_f32(v - max_l);
            *dst = e;
            sum_e += e;
        }
        let inv_sum = 1.0f32 / sum_e.max(1.0e-12);
        let mut sum_sq = 0.0f32;
        for p in &mut probs {
            *p *= inv_sum;
            sum_sq += (*p) * (*p);
        }
        let inv_norm = 1.0f32 / sum_sq.max(1.0e-12).sqrt();
        let mut gates = [0.0f32; N_EXP];
        for (g, &p) in gates.iter_mut().zip(probs.iter()) {
            *g = p * inv_norm;
        }
        (probs, gates)
    }

    fn forward_one(
        &self,
        h: &mut [f32; HIDDEN_DIM as usize],
        scratch: &mut CpuScratch,
    ) -> [f32; N_EXP] {
        layer_norm_into(h, &self.ln, &mut scratch.h_256_a);
        let mut r_logits = [0.0f32; N_EXP];
        matvec_bias(&self.router, &scratch.h_256_a, &mut r_logits);
        let (probs, gates) = Self::soft_gates(&r_logits);

        matvec_bias(&self.fc1, &scratch.h_256_a, &mut scratch.moe_h);
        silu_inplace(&mut scratch.moe_h);
        let spec_off = HIDDEN_DIM as usize;
        for (e, &g) in gates.iter().enumerate() {
            let chunk = &mut scratch.moe_h[spec_off + e * EXP_D..spec_off + (e + 1) * EXP_D];
            for v in chunk {
                *v *= g;
            }
        }
        matvec_bias(&self.fc2, &scratch.moe_h, &mut scratch.h_256_b);
        add_inplace(h, &scratch.h_256_b);
        probs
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
    moe1: CpuMoeBlock,
    moe2: CpuMoeBlock,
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
            moe1: CpuMoeBlock::from_tch(&t.moe1),
            moe2: CpuMoeBlock::from_tch(&t.moe2),
            final_ln: LayerNormW::from_tch(&t.final_ln),
        }
    }

    fn forward_one(
        &self,
        obs: &[f32],
        scratch: &mut CpuScratch,
        h_out: &mut [f32; HIDDEN_DIM as usize],
    ) -> ([f32; N_EXP], [f32; N_EXP]) {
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
        let p1 = self.moe1.forward_one(h_out, scratch);
        let p2 = self.moe2.forward_one(h_out, scratch);

        layer_norm_into(h_out, &self.final_ln, &mut scratch.h_256_a);
        h_out.copy_from_slice(&scratch.h_256_a);
        (p1, p2)
    }

    /// Row-major batched trunk forward (`batch >= 2`) backed by `pukey-blas` (`Accelerate` M4
    /// SME/AMX `cblas_sgemm`). Writes `[batch, HIDDEN_DIM]` into `bs.h_out` (and entity tokens
    /// into `bs.slot_toks` / `bs.offer_toks` if requested).
    fn forward_batch_blas(
        &self,
        obs_flat: &[f32],
        batch: usize,
        scatter_entities: bool,
        bs: &mut BlasBatchScratch,
    ) {
        let ed = ENTITY_DIM as usize;
        let hd = HIDDEN_DIM as usize;
        let ffn_d = TOKEN_FFN_DIM as usize;

        bs.ensure_capacity(batch);

        // 1. Pack global, active slot, and active offer inputs into contiguous row-major buffers.
        bs.slot_in.clear();
        bs.offer_in.clear();
        let mut n_toks = 0usize;
        let mut n_slots = 0usize;
        let mut n_offers = 0usize;

        for i in 0..batch {
            let base = i * OBS_DIM;
            bs.global_in[i * GLOBAL_DIM..(i + 1) * GLOBAL_DIM]
                .copy_from_slice(&obs_flat[base..base + GLOBAL_DIM]);
            bs.tok_ids[i][0] = n_toks;
            let mut len = 1usize;
            n_toks += 1;
            for s in 0..3 {
                let sb = base + GLOBAL_DIM + s * SLOT_DIM;
                if obs_flat[sb + SLOT_INTACT_OFFSET] > 0.5 {
                    bs.slot_valid[i][s] = true;
                    bs.slot_tok_idx[i][s] = n_toks;
                    bs.tok_ids[i][len] = n_toks;
                    len += 1;
                    n_toks += 1;
                    bs.slot_in.extend_from_slice(&obs_flat[sb..sb + SLOT_DIM]);
                    n_slots += 1;
                } else {
                    bs.slot_valid[i][s] = false;
                    bs.slot_tok_idx[i][s] = usize::MAX;
                }
            }
            for k in 0..3 {
                let ob = base + GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
                if obs_flat[ob + OFFER_PRESENT_OFFSET] > 0.5 {
                    bs.offer_valid[i][k] = true;
                    bs.offer_tok_idx[i][k] = n_toks;
                    bs.tok_ids[i][len] = n_toks;
                    len += 1;
                    n_toks += 1;
                    bs.offer_in.extend_from_slice(&obs_flat[ob..ob + OFFER_DIM]);
                    n_offers += 1;
                } else {
                    bs.offer_valid[i][k] = false;
                    bs.offer_tok_idx[i][k] = usize::MAX;
                }
            }
            bs.tok_lens[i] = len;
        }

        // 2. Project active tokens via 3 large BLAS GEMMs and scatter into `all_toks [n_toks, 64]`.
        linear_blas(
            &self.global_enc,
            &bs.global_in[..batch * GLOBAL_DIM],
            batch,
            &mut bs.tok_g[..batch * ed],
        );
        if n_slots > 0 {
            linear_blas(
                &self.slot_enc,
                &bs.slot_in[..n_slots * SLOT_DIM],
                n_slots,
                &mut bs.tok_s[..n_slots * ed],
            );
        }
        if n_offers > 0 {
            linear_blas(
                &self.offer_enc,
                &bs.offer_in[..n_offers * OFFER_DIM],
                n_offers,
                &mut bs.tok_o[..n_offers * ed],
            );
        }

        let mut s_cur = 0usize;
        let mut o_cur = 0usize;
        for i in 0..batch {
            let g_tid = bs.tok_ids[i][0];
            bs.all_toks[g_tid * ed..(g_tid + 1) * ed]
                .copy_from_slice(&bs.tok_g[i * ed..(i + 1) * ed]);
            for s in 0..3 {
                let tid = bs.slot_tok_idx[i][s];
                if tid != usize::MAX {
                    bs.all_toks[tid * ed..(tid + 1) * ed]
                        .copy_from_slice(&bs.tok_s[s_cur * ed..(s_cur + 1) * ed]);
                    s_cur += 1;
                }
            }
            for k in 0..3 {
                let tid = bs.offer_tok_idx[i][k];
                if tid != usize::MAX {
                    bs.all_toks[tid * ed..(tid + 1) * ed]
                        .copy_from_slice(&bs.tok_o[o_cur * ed..(o_cur + 1) * ed]);
                    o_cur += 1;
                }
            }
        }

        // 3. Pre-Norm 4-Head Self-Attention across all active tokens.
        layer_norm_rows(
            &bs.all_toks[..n_toks * ed],
            n_toks,
            &self.attn_ln,
            &mut bs.all_toks_norm[..n_toks * ed],
        );
        linear_blas(
            &self.attn_qkv,
            &bs.all_toks_norm[..n_toks * ed],
            n_toks,
            &mut bs.all_qkv[..n_toks * 3 * ed],
        );
        let mut local_qkv = [[0.0f32; 3 * ENTITY_DIM as usize]; 7];
        let mut local_ctx = [[0.0f32; ENTITY_DIM as usize]; 7];
        for i in 0..batch {
            let len = bs.tok_lens[i];
            for (dst, &tid) in local_qkv.iter_mut().zip(bs.tok_ids[i].iter()).take(len) {
                dst.copy_from_slice(&bs.all_qkv[tid * 3 * ed..(tid + 1) * 3 * ed]);
            }
            attention_active_tokens(len, &local_qkv, &mut local_ctx);
            for (src, &tid) in local_ctx.iter().zip(bs.tok_ids[i].iter()).take(len) {
                bs.all_ctx[tid * ed..(tid + 1) * ed].copy_from_slice(src);
            }
        }
        linear_blas_add(
            &self.attn_out,
            &bs.all_ctx[..n_toks * ed],
            n_toks,
            &mut bs.all_toks[..n_toks * ed],
        );

        // 4. Pre-Norm Token FFN across all active tokens.
        layer_norm_rows(
            &bs.all_toks[..n_toks * ed],
            n_toks,
            &self.tok_ffn_ln,
            &mut bs.all_toks_norm[..n_toks * ed],
        );
        linear_blas(
            &self.tok_ffn1,
            &bs.all_toks_norm[..n_toks * ed],
            n_toks,
            &mut bs.all_ffn[..n_toks * ffn_d],
        );
        silu_inplace(&mut bs.all_ffn[..n_toks * ffn_d]);
        linear_blas_add(
            &self.tok_ffn2,
            &bs.all_ffn[..n_toks * ffn_d],
            n_toks,
            &mut bs.all_toks[..n_toks * ed],
        );

        // 5. Pool entity tokens into `cat [batch, CAT_DIM]`.
        let mut slot_tmp = [[0.0f32; ENTITY_DIM as usize]; 3];
        let mut offer_tmp = [[0.0f32; ENTITY_DIM as usize]; 3];
        for i in 0..batch {
            let g_tid = bs.tok_ids[i][0];
            let dst = &mut bs.cat[i * CAT_DIM..(i + 1) * CAT_DIM];
            dst[..GLOBAL_DIM].copy_from_slice(&bs.global_in[i * GLOBAL_DIM..(i + 1) * GLOBAL_DIM]);
            dst[GLOBAL_DIM..GLOBAL_DIM + ed]
                .copy_from_slice(&bs.all_toks[g_tid * ed..(g_tid + 1) * ed]);

            for (dst_s, &tid) in slot_tmp.iter_mut().zip(bs.slot_tok_idx[i].iter()) {
                if tid != usize::MAX {
                    dst_s.copy_from_slice(&bs.all_toks[tid * ed..(tid + 1) * ed]);
                } else {
                    dst_s.fill(0.0);
                }
            }
            for (dst_o, &tid) in offer_tmp.iter_mut().zip(bs.offer_tok_idx[i].iter()) {
                if tid != usize::MAX {
                    dst_o.copy_from_slice(&bs.all_toks[tid * ed..(tid + 1) * ed]);
                } else {
                    dst_o.fill(0.0);
                }
            }

            pool_entities(
                &slot_tmp,
                &bs.slot_valid[i],
                &mut dst[GLOBAL_DIM + ed..GLOBAL_DIM + 3 * ed],
            );
            pool_entities(
                &offer_tmp,
                &bs.offer_valid[i],
                &mut dst[GLOBAL_DIM + 3 * ed..GLOBAL_DIM + 5 * ed],
            );
            if scatter_entities {
                bs.slot_toks[i] = slot_tmp;
                bs.offer_toks[i] = offer_tmp;
            }
        }

        // 6. `in_proj` + 2-Block Shared+Soft Residual MoE + Final LN via large BLAS GEMMs.
        linear_blas(
            &self.in_proj,
            &bs.cat[..batch * CAT_DIM],
            batch,
            &mut bs.h_buf[..batch * hd],
        );
        for moe in [&self.moe1, &self.moe2] {
            layer_norm_rows(
                &bs.h_buf[..batch * hd],
                batch,
                &moe.ln,
                &mut bs.h_norm[..batch * hd],
            );
            linear_blas(
                &moe.router,
                &bs.h_norm[..batch * hd],
                batch,
                &mut bs.router_out[..batch * N_EXP],
            );
            linear_blas(
                &moe.fc1,
                &bs.h_norm[..batch * hd],
                batch,
                &mut bs.moe_h[..batch * MOE_D],
            );
            silu_inplace(&mut bs.moe_h[..batch * MOE_D]);
            for i in 0..batch {
                let mut logits = [0.0f32; N_EXP];
                logits.copy_from_slice(&bs.router_out[i * N_EXP..(i + 1) * N_EXP]);
                let (_, gates) = CpuMoeBlock::soft_gates(&logits);
                let row = &mut bs.moe_h[i * MOE_D + hd..(i + 1) * MOE_D];
                for (e, &g) in gates.iter().enumerate() {
                    for v in &mut row[e * EXP_D..(e + 1) * EXP_D] {
                        *v *= g;
                    }
                }
            }
            linear_blas_add(
                &moe.fc2,
                &bs.moe_h[..batch * MOE_D],
                batch,
                &mut bs.h_buf[..batch * hd],
            );
        }
        layer_norm_rows(
            &bs.h_buf[..batch * hd],
            batch,
            &self.final_ln,
            &mut bs.h_out[..batch * hd],
        );
    }
}

/// `Send + Sync` CPU inference snapshot of `PolicyValueNet` backed by `pukey-blas` (`cblas_sgemm`).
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
    survival_fc1: LinearW,
    survival_fc2: LinearW,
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
    moe_h: [f32; MOE_D],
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
            moe_h: [0.0; MOE_D],
            ent_in: [0.0; (HIDDEN_DIM + ENTITY_DIM) as usize],
            ent_hidden: [0.0; ENTITY_HEAD_HIDDEN as usize],
            critic_hidden: [0.0; CRITIC_HEAD_HIDDEN as usize],
            val_logits: [0.0; NUM_VALUE_BINS as usize],
        }
    }
}

thread_local! {
    static ONE_SCRATCH: RefCell<CpuScratch> = RefCell::new(CpuScratch::new());
    static BLAS_SCRATCH: RefCell<BlasBatchScratch> = RefCell::new(BlasBatchScratch::new());
}

#[inline]
fn adaptive_blas_chunk(batch: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    batch
        .div_ceil(threads)
        .max(MIN_PAR_CHUNK)
        .div_ceil(MIN_PAR_CHUNK)
        * MIN_PAR_CHUNK
}

/// Reusable row-major scratch buffer for large-batch `pukey-blas` (`cblas_sgemm`) inference.
#[derive(Clone, Debug)]
struct BlasBatchScratch {
    cap: usize,
    global_in: Vec<f32>,
    slot_in: Vec<f32>,
    offer_in: Vec<f32>,
    tok_g: Vec<f32>,
    tok_s: Vec<f32>,
    tok_o: Vec<f32>,
    all_toks: Vec<f32>,
    all_toks_norm: Vec<f32>,
    all_qkv: Vec<f32>,
    all_ctx: Vec<f32>,
    all_ffn: Vec<f32>,
    tok_ids: Vec<[usize; 7]>,
    tok_lens: Vec<usize>,
    slot_valid: Vec<[bool; 3]>,
    offer_valid: Vec<[bool; 3]>,
    slot_tok_idx: Vec<[usize; 3]>,
    offer_tok_idx: Vec<[usize; 3]>,
    slot_toks: Vec<[[f32; ENTITY_DIM as usize]; 3]>,
    offer_toks: Vec<[[f32; ENTITY_DIM as usize]; 3]>,
    cat: Vec<f32>,
    h_buf: Vec<f32>,
    h_norm: Vec<f32>,
    h_out: Vec<f32>,
    router_out: Vec<f32>,
    moe_h: Vec<f32>,
    critic_h: Vec<f32>,
    val_logits: Vec<f32>,
    surv_logits: Vec<f32>,
    act_slot_in: Vec<f32>,
    act_slot_h: Vec<f32>,
    act_slot_out: Vec<f32>,
    act_slot_idx: Vec<[usize; 3]>,
    act_offer_in: Vec<f32>,
    act_offer_h: Vec<f32>,
    act_offer_out: Vec<f32>,
    act_offer_idx: Vec<[usize; 3]>,
}

impl BlasBatchScratch {
    fn new() -> Self {
        Self {
            cap: 0,
            global_in: Vec::new(),
            slot_in: Vec::new(),
            offer_in: Vec::new(),
            tok_g: Vec::new(),
            tok_s: Vec::new(),
            tok_o: Vec::new(),
            all_toks: Vec::new(),
            all_toks_norm: Vec::new(),
            all_qkv: Vec::new(),
            all_ctx: Vec::new(),
            all_ffn: Vec::new(),
            tok_ids: Vec::new(),
            tok_lens: Vec::new(),
            slot_valid: Vec::new(),
            offer_valid: Vec::new(),
            slot_tok_idx: Vec::new(),
            offer_tok_idx: Vec::new(),
            slot_toks: Vec::new(),
            offer_toks: Vec::new(),
            cat: Vec::new(),
            h_buf: Vec::new(),
            h_norm: Vec::new(),
            h_out: Vec::new(),
            router_out: Vec::new(),
            moe_h: Vec::new(),
            critic_h: Vec::new(),
            val_logits: Vec::new(),
            surv_logits: Vec::new(),
            act_slot_in: Vec::new(),
            act_slot_h: Vec::new(),
            act_slot_out: Vec::new(),
            act_slot_idx: Vec::new(),
            act_offer_in: Vec::new(),
            act_offer_h: Vec::new(),
            act_offer_out: Vec::new(),
            act_offer_idx: Vec::new(),
        }
    }

    fn ensure_capacity(&mut self, batch: usize) {
        if batch <= self.cap {
            return;
        }
        let ed = ENTITY_DIM as usize;
        let hd = HIDDEN_DIM as usize;
        let ffn_d = TOKEN_FFN_DIM as usize;
        let ent_in_d = hd + ed;
        let ent_h_d = ENTITY_HEAD_HIDDEN as usize;
        let max_toks = batch * 7;
        let max_ent = batch * 3;
        self.cap = batch;
        self.global_in.resize(batch * GLOBAL_DIM, 0.0);
        self.slot_in.reserve(max_ent * SLOT_DIM);
        self.offer_in.reserve(max_ent * OFFER_DIM);
        self.tok_g.resize(batch * ed, 0.0);
        self.tok_s.resize(max_ent * ed, 0.0);
        self.tok_o.resize(max_ent * ed, 0.0);
        self.all_toks.resize(max_toks * ed, 0.0);
        self.all_toks_norm.resize(max_toks * ed, 0.0);
        self.all_qkv.resize(max_toks * 3 * ed, 0.0);
        self.all_ctx.resize(max_toks * ed, 0.0);
        self.all_ffn.resize(max_toks * ffn_d, 0.0);
        self.tok_ids.resize(batch, [0; 7]);
        self.tok_lens.resize(batch, 0);
        self.slot_valid.resize(batch, [false; 3]);
        self.offer_valid.resize(batch, [false; 3]);
        self.slot_tok_idx.resize(batch, [usize::MAX; 3]);
        self.offer_tok_idx.resize(batch, [usize::MAX; 3]);
        self.slot_toks
            .resize(batch, [[0.0; ENTITY_DIM as usize]; 3]);
        self.offer_toks
            .resize(batch, [[0.0; ENTITY_DIM as usize]; 3]);
        self.cat.resize(batch * CAT_DIM, 0.0);
        self.h_buf.resize(batch * hd, 0.0);
        self.h_norm.resize(batch * hd, 0.0);
        self.h_out.resize(batch * hd, 0.0);
        self.router_out.resize(batch * N_EXP, 0.0);
        self.moe_h.resize(batch * MOE_D, 0.0);
        self.critic_h
            .resize(batch * CRITIC_HEAD_HIDDEN as usize, 0.0);
        self.val_logits.resize(batch * NUM_VALUE_BINS as usize, 0.0);
        self.surv_logits.resize(batch * 3, 0.0);
        self.act_slot_in.reserve(max_ent * ent_in_d);
        self.act_slot_h.resize(max_ent * ent_h_d, 0.0);
        self.act_slot_out.resize(max_ent * 6, 0.0);
        self.act_slot_idx.resize(batch, [usize::MAX; 3]);
        self.act_offer_in.reserve(max_ent * ent_in_d);
        self.act_offer_h.resize(max_ent * ent_h_d, 0.0);
        self.act_offer_out.resize(max_ent, 0.0);
        self.act_offer_idx.resize(batch, [usize::MAX; 3]);
    }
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
            survival_fc1: LinearW::from_tch(&net.survival_fc1),
            survival_fc2: LinearW::from_tch(&net.survival_fc2),
            bin_centers,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_actor_heads(
        &self,
        h_a: &[f32],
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

        for (lp, &ok) in out_lp.iter_mut().zip(mask.iter()) {
            if !ok {
                *lp = NEG_MASK_F32;
            }
        }
    }

    /// Returns `(actor_moe1_probs, actor_moe2_probs, critic_moe1_probs, critic_moe2_probs)` for MoE diagnostics.
    pub fn routing_probs_one(
        &self,
        obs: &[f32],
        scratch: &mut CpuScratch,
    ) -> ([f32; N_EXP], [f32; N_EXP], [f32; N_EXP], [f32; N_EXP]) {
        let mut h = [0.0f32; HIDDEN_DIM as usize];
        let (a1, a2) = self.actor_trunk.forward_one(obs, scratch, &mut h);
        let (c1, c2) = self.critic_trunk.forward_one(obs, scratch, &mut h);
        (a1, a2, c1, c2)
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

    /// Returns `(v_rounds, v_round, p_clear, p_nd)`.
    pub fn infer_critic_one(&self, obs: &[f32], scratch: &mut CpuScratch) -> (f32, f32, f32, f32) {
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

        matvec_bias(&self.survival_fc1, &h_c, &mut scratch.critic_hidden);
        silu_inplace(&mut scratch.critic_hidden);
        let mut surv_logits = [0.0f32; 3];
        matvec_bias(&self.survival_fc2, &scratch.critic_hidden, &mut surv_logits);
        let v_round = 1.0f32 / (1.0f32 + fast_exp_f32(-surv_logits[0]));
        let p_clear = 1.0f32 / (1.0f32 + fast_exp_f32(-surv_logits[1]));
        let p_nd = 1.0f32 / (1.0f32 + fast_exp_f32(-surv_logits[2]));
        (val, v_round, p_clear, p_nd)
    }

    pub fn infer_full_one(
        &self,
        obs: &[f32],
        mask: &[bool],
        out_lp: &mut [f32],
        scratch: &mut CpuScratch,
    ) -> (f32, f32, f32, f32) {
        self.infer_actor_one(obs, mask, out_lp, scratch);
        self.infer_critic_one(obs, scratch)
    }

    /// Single-sample actor inference using thread-local scratch (zero stack init overhead).
    pub fn infer_actor_one_tls(&self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        ONE_SCRATCH.with_borrow_mut(|sc| {
            self.infer_actor_one(obs, mask, out_lp, sc);
        });
    }

    fn infer_actor_chunk_blas(&self, obs_c: &[f32], mask_c: &[bool], lp_c: &mut [f32]) {
        let hd = HIDDEN_DIM as usize;
        let ent_h_d = ENTITY_HEAD_HIDDEN as usize;
        let n = lp_c.len() / NUM_ACTIONS;
        BLAS_SCRATCH.with_borrow_mut(|bs| {
            self.actor_trunk.forward_batch_blas(obs_c, n, true, bs);

            // Pack active entity-head rows across the chunk so `slot_fc1/2` and `offer_fc1/2`
            // execute via batched BLAS GEMM instead of per-lane scalar matvec loops.
            bs.act_slot_in.clear();
            bs.act_offer_in.clear();
            let mut n_slots = 0usize;
            let mut n_offers = 0usize;
            for lane in 0..n {
                let mask = &mask_c[lane * NUM_ACTIONS..(lane + 1) * NUM_ACTIONS];
                let h_a = &bs.h_out[lane * hd..(lane + 1) * hd];
                let has_trick_slots = mask[9..24].iter().any(|&x| x);
                let has_sg = mask[24] || mask[25] || mask[26];
                if has_trick_slots || has_sg {
                    for s in 0..3 {
                        let slot_needed = (has_trick_slots
                            && (mask[9 + s]
                                || mask[12 + s]
                                || mask[15 + s]
                                || mask[18 + s]
                                || mask[21 + s]))
                            || mask[24 + s];
                        if slot_needed {
                            bs.act_slot_idx[lane][s] = n_slots;
                            bs.act_slot_in.extend_from_slice(h_a);
                            bs.act_slot_in.extend_from_slice(&bs.slot_toks[lane][s]);
                            n_slots += 1;
                        } else {
                            bs.act_slot_idx[lane][s] = usize::MAX;
                        }
                    }
                } else {
                    bs.act_slot_idx[lane] = [usize::MAX; 3];
                }

                if mask[44] || mask[45] || mask[46] {
                    for k in 0..3 {
                        if mask[44 + k] {
                            bs.act_offer_idx[lane][k] = n_offers;
                            bs.act_offer_in.extend_from_slice(h_a);
                            bs.act_offer_in.extend_from_slice(&bs.offer_toks[lane][k]);
                            n_offers += 1;
                        } else {
                            bs.act_offer_idx[lane][k] = usize::MAX;
                        }
                    }
                } else {
                    bs.act_offer_idx[lane] = [usize::MAX; 3];
                }
            }

            if n_slots > 0 {
                linear_blas(
                    &self.actor_slot_fc1,
                    &bs.act_slot_in,
                    n_slots,
                    &mut bs.act_slot_h[..n_slots * ent_h_d],
                );
                silu_inplace(&mut bs.act_slot_h[..n_slots * ent_h_d]);
                linear_blas(
                    &self.actor_slot_fc2,
                    &bs.act_slot_h[..n_slots * ent_h_d],
                    n_slots,
                    &mut bs.act_slot_out[..n_slots * 6],
                );
            }
            if n_offers > 0 {
                linear_blas(
                    &self.actor_offer_fc1,
                    &bs.act_offer_in,
                    n_offers,
                    &mut bs.act_offer_h[..n_offers * ent_h_d],
                );
                silu_inplace(&mut bs.act_offer_h[..n_offers * ent_h_d]);
                linear_blas(
                    &self.actor_offer_fc2,
                    &bs.act_offer_h[..n_offers * ent_h_d],
                    n_offers,
                    &mut bs.act_offer_out[..n_offers],
                );
            }

            for lane in 0..n {
                let h_a = &bs.h_out[lane * hd..(lane + 1) * hd];
                let mask = &mask_c[lane * NUM_ACTIONS..(lane + 1) * NUM_ACTIONS];
                let out_lp = &mut lp_c[lane * NUM_ACTIONS..(lane + 1) * NUM_ACTIONS];
                out_lp.fill(NEG_MASK_F32);

                let has_board = mask[0] || mask[1];
                let has_trick = mask[2..24].iter().any(|&x| x);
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
                for (dst, &idx) in slot_scores.iter_mut().zip(bs.act_slot_idx[lane].iter()) {
                    if idx != usize::MAX {
                        dst.copy_from_slice(&bs.act_slot_out[idx * 6..(idx + 1) * 6]);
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
                            masked_log_softmax_slice(
                                &l_s,
                                &mask[9 + f * 3..12 + f * 3],
                                &mut within,
                            );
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
                        for (dst, &idx) in
                            offer_logits.iter_mut().zip(bs.act_offer_idx[lane].iter())
                        {
                            if idx != usize::MAX {
                                *dst = bs.act_offer_out[idx];
                            }
                        }
                    }
                    let mut shop_dec_logits = [0.0f32; 2];
                    matvec_bias(&self.actor_shop_decision, h_a, &mut shop_dec_logits);
                    let mut shop_dec_lp = [0.0f32; 2];
                    masked_log_softmax_slice(
                        &shop_dec_logits,
                        &[any_buy, leave_ok],
                        &mut shop_dec_lp,
                    );
                    if any_buy {
                        let mut within_offer_lp = [0.0f32; 3];
                        masked_log_softmax_slice(
                            &offer_logits,
                            &mask[44..47],
                            &mut within_offer_lp,
                        );
                        for k in 0..3 {
                            out_lp[44 + k] = shop_dec_lp[0] + within_offer_lp[k];
                        }
                    }
                    out_lp[47] = shop_dec_lp[1];
                }

                for (lp, &ok) in out_lp.iter_mut().zip(mask.iter()) {
                    if !ok {
                        *lp = NEG_MASK_F32;
                    }
                }
            }
        });
    }

    /// Single-thread batched actor inference (never enters Rayon; used inside outer-parallel search).
    pub fn infer_batch_actor_seq(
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
            ONE_SCRATCH.with_borrow_mut(|sc| {
                self.infer_actor_one(
                    &obs_flat[..OBS_DIM],
                    &mask_flat[..NUM_ACTIONS],
                    &mut out_lp[..NUM_ACTIONS],
                    sc,
                );
            });
            return;
        }

        let mut off = 0usize;
        while off < batch {
            let n = SEQ_BLAS_TILE.min(batch - off);
            self.infer_actor_chunk_blas(
                &obs_flat[off * OBS_DIM..(off + n) * OBS_DIM],
                &mask_flat[off * NUM_ACTIONS..(off + n) * NUM_ACTIONS],
                &mut out_lp[off * NUM_ACTIONS..(off + n) * NUM_ACTIONS],
            );
            off += n;
        }
    }

    pub fn infer_batch_actor(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        if batch <= MIN_PAR_CHUNK {
            self.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
            return;
        }
        assert!(obs_flat.len() >= batch * OBS_DIM);
        assert!(mask_flat.len() >= batch * NUM_ACTIONS);
        assert!(out_lp.len() >= batch * NUM_ACTIONS);

        let chunk = adaptive_blas_chunk(batch);
        if chunk >= batch {
            self.infer_actor_chunk_blas(
                &obs_flat[..batch * OBS_DIM],
                &mask_flat[..batch * NUM_ACTIONS],
                &mut out_lp[..batch * NUM_ACTIONS],
            );
        } else {
            out_lp[..batch * NUM_ACTIONS]
                .par_chunks_mut(chunk * NUM_ACTIONS)
                .enumerate()
                .for_each(|(c_idx, lp_c)| {
                    let start = c_idx * chunk;
                    let n = lp_c.len() / NUM_ACTIONS;
                    self.infer_actor_chunk_blas(
                        &obs_flat[start * OBS_DIM..(start + n) * OBS_DIM],
                        &mask_flat[start * NUM_ACTIONS..(start + n) * NUM_ACTIONS],
                        lp_c,
                    );
                });
        }
    }

    fn infer_critic_chunk_blas(
        &self,
        obs_c: &[f32],
        v_c: &mut [f32],
        pr_c: &mut [f32],
        pc_c: &mut [f32],
        pnd_c: &mut [f32],
    ) {
        let hd = HIDDEN_DIM as usize;
        let ch = CRITIC_HEAD_HIDDEN as usize;
        let nb = NUM_VALUE_BINS as usize;
        let n = v_c.len();
        BLAS_SCRATCH.with_borrow_mut(|bs| {
            self.critic_trunk.forward_batch_blas(obs_c, n, false, bs);

            linear_blas(
                &self.value_fc1,
                &bs.h_out[..n * hd],
                n,
                &mut bs.critic_h[..n * ch],
            );
            silu_inplace(&mut bs.critic_h[..n * ch]);
            linear_blas(
                &self.value_fc2,
                &bs.critic_h[..n * ch],
                n,
                &mut bs.val_logits[..n * nb],
            );

            linear_blas(
                &self.survival_fc1,
                &bs.h_out[..n * hd],
                n,
                &mut bs.critic_h[..n * ch],
            );
            silu_inplace(&mut bs.critic_h[..n * ch]);
            linear_blas(
                &self.survival_fc2,
                &bs.critic_h[..n * ch],
                n,
                &mut bs.surv_logits[..n * 3],
            );

            for lane in 0..n {
                let v_slice = &bs.val_logits[lane * nb..(lane + 1) * nb];
                let mut logits = [0.0f32; NUM_VALUE_BINS as usize];
                logits.copy_from_slice(v_slice);
                v_c[lane] = hl_expectation(&logits, &self.bin_centers);
                pr_c[lane] = 1.0f32 / (1.0f32 + fast_exp_f32(-bs.surv_logits[lane * 3]));
                pc_c[lane] = 1.0f32 / (1.0f32 + fast_exp_f32(-bs.surv_logits[lane * 3 + 1]));
                pnd_c[lane] = 1.0f32 / (1.0f32 + fast_exp_f32(-bs.surv_logits[lane * 3 + 2]));
            }
        });
    }

    /// Single-thread batched critic inference (never enters Rayon; used inside outer-parallel search).
    pub fn infer_batch_critic_seq(
        &self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        assert!(obs_flat.len() >= batch * OBS_DIM);
        assert!(
            out_v.len() >= batch
                && out_pr.len() >= batch
                && out_pc.len() >= batch
                && out_pnd.len() >= batch
        );

        if batch == 1 {
            ONE_SCRATCH.with_borrow_mut(|sc| {
                let (v, pr, pc, pnd) = self.infer_critic_one(&obs_flat[..OBS_DIM], sc);
                out_v[0] = v;
                out_pr[0] = pr;
                out_pc[0] = pc;
                out_pnd[0] = pnd;
            });
            return;
        }

        let mut off = 0usize;
        while off < batch {
            let n = SEQ_BLAS_TILE.min(batch - off);
            self.infer_critic_chunk_blas(
                &obs_flat[off * OBS_DIM..(off + n) * OBS_DIM],
                &mut out_v[off..off + n],
                &mut out_pr[off..off + n],
                &mut out_pc[off..off + n],
                &mut out_pnd[off..off + n],
            );
            off += n;
        }
    }

    pub fn infer_batch_critic(
        &self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        if batch <= MIN_PAR_CHUNK {
            self.infer_batch_critic_seq(obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
            return;
        }
        assert!(obs_flat.len() >= batch * OBS_DIM);
        assert!(
            out_v.len() >= batch
                && out_pr.len() >= batch
                && out_pc.len() >= batch
                && out_pnd.len() >= batch
        );

        let chunk = adaptive_blas_chunk(batch);
        if chunk >= batch {
            self.infer_critic_chunk_blas(
                &obs_flat[..batch * OBS_DIM],
                &mut out_v[..batch],
                &mut out_pr[..batch],
                &mut out_pc[..batch],
                &mut out_pnd[..batch],
            );
        } else {
            out_v[..batch]
                .par_chunks_mut(chunk)
                .zip(out_pr[..batch].par_chunks_mut(chunk))
                .zip(out_pc[..batch].par_chunks_mut(chunk))
                .zip(out_pnd[..batch].par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(c_idx, (((v_c, pr_c), pc_c), pnd_c))| {
                    let start = c_idx * chunk;
                    let n = v_c.len();
                    self.infer_critic_chunk_blas(
                        &obs_flat[start * OBS_DIM..(start + n) * OBS_DIM],
                        v_c,
                        pr_c,
                        pc_c,
                        pnd_c,
                    );
                });
        }
    }

    /// Single-thread batched actor+critic inference (never enters Rayon; used inside outer-parallel workers).
    #[allow(clippy::too_many_arguments)]
    pub fn infer_batch_full_seq(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        self.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp);
        self.infer_batch_critic_seq(obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn infer_batch_full(
        &self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        if batch == 0 {
            return;
        }
        rayon::join(
            || self.infer_batch_actor(obs_flat, mask_flat, batch, out_lp),
            || self.infer_batch_critic(obs_flat, batch, out_v, out_pr, out_pc, out_pnd),
        );
    }
}

/// Safe 4-row-tiled 8-wide auto-vectorized (AVX2 FMA / NEON) matrix-vector multiply + bias.
fn matvec_bias(lw: &LinearW, x: &[f32], out: &mut [f32]) {
    let in_dim = lw.in_dim;
    let out_dim = lw.out_dim;
    assert_eq!(x.len(), in_dim);
    assert_eq!(out.len(), out_dim);

    let (x_chunks, x_rem) = x.as_chunks::<8>();

    let mut r = 0usize;
    while r + 4 <= out_dim {
        let base = r * in_dim;
        let r0 = &lw.w[base..base + in_dim];
        let r1 = &lw.w[base + in_dim..base + 2 * in_dim];
        let r2 = &lw.w[base + 2 * in_dim..base + 3 * in_dim];
        let r3 = &lw.w[base + 3 * in_dim..base + 4 * in_dim];

        let mut a0 = [0.0f32; 8];
        let mut a1 = [0.0f32; 8];
        let mut a2 = [0.0f32; 8];
        let mut a3 = [0.0f32; 8];

        for ((((xc, c0), c1), c2), c3) in x_chunks
            .iter()
            .zip(r0.as_chunks::<8>().0.iter())
            .zip(r1.as_chunks::<8>().0.iter())
            .zip(r2.as_chunks::<8>().0.iter())
            .zip(r3.as_chunks::<8>().0.iter())
        {
            for j in 0..8 {
                let xj = xc[j];
                a0[j] = c0[j].mul_add(xj, a0[j]);
                a1[j] = c1[j].mul_add(xj, a1[j]);
                a2[j] = c2[j].mul_add(xj, a2[j]);
                a3[j] = c3[j].mul_add(xj, a3[j]);
            }
        }

        let mut s0 =
            ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7])) + lw.b[r];
        let mut s1 =
            ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7])) + lw.b[r + 1];
        let mut s2 =
            ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7])) + lw.b[r + 2];
        let mut s3 =
            ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7])) + lw.b[r + 3];

        let rem_off = in_dim - x_rem.len();
        for (j, &xj) in x_rem.iter().enumerate() {
            s0 = r0[rem_off + j].mul_add(xj, s0);
            s1 = r1[rem_off + j].mul_add(xj, s1);
            s2 = r2[rem_off + j].mul_add(xj, s2);
            s3 = r3[rem_off + j].mul_add(xj, s3);
        }

        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }

    while r < out_dim {
        let row = &lw.w[r * in_dim..(r + 1) * in_dim];
        let mut a = [0.0f32; 8];
        for (xc, rc) in x_chunks.iter().zip(row.as_chunks::<8>().0.iter()) {
            for j in 0..8 {
                a[j] = rc[j].mul_add(xc[j], a[j]);
            }
        }
        let mut s = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])) + lw.b[r];
        let rem_off = in_dim - x_rem.len();
        for (j, &xj) in x_rem.iter().enumerate() {
            s = row[rem_off + j].mul_add(xj, s);
        }
        out[r] = s;
        r += 1;
    }
}

/// Row-major BLAS linear `Y[batch, out] = X[batch, in] @ W[out, in]^T + b`.
#[inline]
fn linear_blas(lw: &LinearW, x: &[f32], batch: usize, out: &mut [f32]) {
    let out_dim = lw.out_dim;
    sgemm_nt(batch, out_dim, lw.in_dim, x, &lw.w, out);
    for row in out.chunks_exact_mut(out_dim).take(batch) {
        for (dst, &b) in row.iter_mut().zip(lw.b.iter()) {
            *dst += b;
        }
    }
}

/// Row-major BLAS residual linear `Y[batch, out] += X[batch, in] @ W[out, in]^T + b`.
#[inline]
fn linear_blas_add(lw: &LinearW, x: &[f32], batch: usize, out: &mut [f32]) {
    let out_dim = lw.out_dim;
    sgemm_nt_add(batch, out_dim, lw.in_dim, x, &lw.w, out);
    for row in out.chunks_exact_mut(out_dim).take(batch) {
        for (dst, &b) in row.iter_mut().zip(lw.b.iter()) {
            *dst += b;
        }
    }
}

/// Row-major LayerNorm over `[batch, dim]`.
#[inline]
fn layer_norm_rows(x: &[f32], batch: usize, ln: &LayerNormW, out: &mut [f32]) {
    let n = ln.dim;
    for (src, dst) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).take(batch) {
        layer_norm_into(src, ln, dst);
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

/// Safe auto-vectorizable FP32 `exp(x)` via Cody-Waite range reduction + degree-6 Taylor polynomial
/// (~1-2 ulp max error on `[-87, 87]`, avoiding scalar libm `expf` calls inside SIMD loops).
#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let xc = x.clamp(-87.0f32, 87.0f32);
    let n = (xc * std::f32::consts::LOG2_E).round_ties_even();
    let r = n.mul_add(2.121_944_4e-4f32, n.mul_add(-0.693_359_4f32, xc));
    let poly = r.mul_add(
        r.mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(
                        r.mul_add(1.388_888_9e-3f32, 8.333_334e-3f32),
                        4.166_666_8e-2f32,
                    ),
                    1.666_666_7e-1f32,
                ),
                0.5f32,
            ),
            1.0f32,
        ),
        1.0f32,
    );
    let pow2n = f32::from_bits(((n as i32 + 127) as u32) << 23);
    poly * pow2n
}

#[inline]
fn silu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let xv = *v;
        *v = xv / (1.0f32 + fast_exp_f32(-xv));
    }
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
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
                let w = fast_exp_f32(*sc - max_s);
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
        let e = fast_exp_f32(logit - max_v);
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
        sum_exp += fast_exp_f32(d);
    }
    let lse = sum_exp.ln();
    for dst in out.iter_mut() {
        *dst -= lse;
    }
}
