use anyhow::{Result, bail};
use pukey_blas::{sgemm_nt, sgemm_nt_add};
use pukey_sim::{
    GLOBAL_DIM, NUM_ACTIONS, OBS_DIM, OFFER_DIM, OFFER_PRESENT_OFFSET, SLOT_DIM, SLOT_INTACT_OFFSET,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::fs;
use std::io::Read;
use std::path::Path;

use crate::{BIN_WIDTH, MAX_PUKEY_BYTES, ModelArch, NUM_VALUE_BINS, VALUE_MIN};

const PUK_MAGIC: &[u8; 8] = b"PUKEYWT1";
const PUK_VERSION: u32 = 1;
const PUKEY_HEADER_BYTES: usize = 8 + 4 + 14 * 4;

const NEG_MASK_F32: f32 = -1.0e9;
const MIN_PAR_CHUNK: usize = 16;
const SEQ_BLAS_TILE: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct LinearW {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LinearW {
    pub fn new(in_dim: usize, out_dim: usize, w: Vec<f32>, b: Vec<f32>) -> Result<Self> {
        if w.len() != out_dim.saturating_mul(in_dim) {
            bail!(
                "LinearW weight len mismatch: got {}, expected {out_dim}x{in_dim}",
                w.len()
            );
        }
        if b.len() != out_dim {
            bail!(
                "LinearW bias len mismatch: got {}, expected {out_dim}",
                b.len()
            );
        }
        Ok(Self {
            in_dim,
            out_dim,
            w,
            b,
        })
    }

    fn zeros(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            w: vec![0.0; out_dim * in_dim],
            b: vec![0.0; out_dim],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerNormW {
    pub dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LayerNormW {
    pub fn new(dim: usize, w: Vec<f32>, b: Vec<f32>) -> Result<Self> {
        if w.len() != dim || b.len() != dim {
            bail!(
                "LayerNormW len mismatch: got ({}, {}), expected {dim}",
                w.len(),
                b.len()
            );
        }
        Ok(Self { dim, w, b })
    }

    fn ones(dim: usize) -> Self {
        Self {
            dim,
            w: vec![1.0; dim],
            b: vec![0.0; dim],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpuMoeBlock {
    arch: ModelArch,
    ln: LayerNormW,
    router: LinearW,
    fc1: LinearW, // hidden_dim -> moe_total_dim
    fc2: LinearW, // moe_total_dim -> hidden_dim
}

impl CpuMoeBlock {
    #[inline]
    pub const fn arch(&self) -> ModelArch {
        self.arch
    }

    pub fn new(
        ln: LayerNormW,
        router: LinearW,
        fc1: LinearW,
        fc2: LinearW,
        arch: ModelArch,
    ) -> Result<Self> {
        arch.validate()?;
        let hd = arch.hidden_dim as usize;
        let n_exp = arch.moe_experts as usize;
        let moe_d = arch.moe_total_dim() as usize;
        if ln.dim != hd {
            bail!("CpuMoeBlock ln dim mismatch: got {}, expected {hd}", ln.dim);
        }
        if router.in_dim != hd || router.out_dim != n_exp {
            bail!(
                "CpuMoeBlock router shape mismatch: got {}x{}, expected {n_exp}x{hd}",
                router.out_dim,
                router.in_dim
            );
        }
        if fc1.in_dim != hd || fc1.out_dim != moe_d {
            bail!(
                "CpuMoeBlock fc1 shape mismatch: got {}x{}, expected {moe_d}x{hd}",
                fc1.out_dim,
                fc1.in_dim
            );
        }
        if fc2.in_dim != moe_d || fc2.out_dim != hd {
            bail!(
                "CpuMoeBlock fc2 shape mismatch: got {}x{}, expected {hd}x{moe_d}",
                fc2.out_dim,
                fc2.in_dim
            );
        }
        Ok(Self {
            arch,
            ln,
            router,
            fc1,
            fc2,
        })
    }

    fn identity_test(arch: ModelArch) -> Self {
        let hd = arch.hidden_dim as usize;
        let n_exp = arch.moe_experts as usize;
        let moe_d = arch.moe_total_dim() as usize;
        Self {
            arch,
            ln: LayerNormW::ones(hd),
            router: LinearW::zeros(hd, n_exp),
            fc1: LinearW::zeros(hd, moe_d),
            fc2: LinearW::zeros(moe_d, hd),
        }
    }

    /// Writes `probs = softmax(logits)` and `gates = probs / ||probs||_2`.
    #[inline]
    fn soft_gates(logits: &[f32], probs: &mut [f32], gates: &mut [f32]) {
        debug_assert_eq!(logits.len(), probs.len());
        debug_assert_eq!(logits.len(), gates.len());
        let mut max_l = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_l {
                max_l = v;
            }
        }
        let mut sum_e = 0.0f32;
        for (dst, &v) in probs.iter_mut().zip(logits.iter()) {
            let e = fast_exp_f32(v - max_l);
            *dst = e;
            sum_e += e;
        }
        let inv_sum = 1.0f32 / sum_e.max(1.0e-12);
        let mut sum_sq = 0.0f32;
        for p in probs.iter_mut() {
            *p *= inv_sum;
            sum_sq += (*p) * (*p);
        }
        let inv_norm = 1.0f32 / sum_sq.max(1.0e-12).sqrt();
        for (g, &p) in gates.iter_mut().zip(probs.iter()) {
            *g = p * inv_norm;
        }
    }

    fn forward_one(&self, scratch: &mut CpuScratch) {
        let hd = self.arch.hidden_dim as usize;
        let exp_d = self.arch.moe_expert_dim as usize;
        layer_norm_into(&scratch.h_out, &self.ln, &mut scratch.h_a);
        matvec_bias(&self.router, &scratch.h_a, &mut scratch.router_logits);
        Self::soft_gates(
            &scratch.router_logits,
            &mut scratch.moe_probs_tmp,
            &mut scratch.moe_gates,
        );

        matvec_bias(&self.fc1, &scratch.h_a, &mut scratch.moe_h);
        silu_inplace(&mut scratch.moe_h);
        for (e, &g) in scratch.moe_gates.iter().enumerate() {
            let chunk = &mut scratch.moe_h[hd + e * exp_d..hd + (e + 1) * exp_d];
            for v in chunk {
                *v *= g;
            }
        }
        matvec_bias(&self.fc2, &scratch.moe_h, &mut scratch.h_b);
        add_inplace(&mut scratch.h_out, &scratch.h_b);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpuTrunk {
    arch: ModelArch,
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
    #[inline]
    pub const fn arch(&self) -> ModelArch {
        self.arch
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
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
        arch: ModelArch,
    ) -> Result<Self> {
        arch.validate()?;
        let ed = arch.entity_dim as usize;
        let ffn_d = arch.token_ffn_dim as usize;
        let hd = arch.hidden_dim as usize;
        let cat_d = arch.trunk_in_dim() as usize;
        if global_enc.in_dim != GLOBAL_DIM || global_enc.out_dim != ed {
            bail!("CpuTrunk global_enc shape mismatch");
        }
        if slot_enc.in_dim != SLOT_DIM || slot_enc.out_dim != ed {
            bail!("CpuTrunk slot_enc shape mismatch");
        }
        if offer_enc.in_dim != OFFER_DIM || offer_enc.out_dim != ed {
            bail!("CpuTrunk offer_enc shape mismatch");
        }
        if attn_ln.dim != ed || tok_ffn_ln.dim != ed || final_ln.dim != hd {
            bail!("CpuTrunk layernorm dim mismatch");
        }
        if attn_qkv.in_dim != ed || attn_qkv.out_dim != 3 * ed {
            bail!("CpuTrunk attn_qkv shape mismatch");
        }
        if attn_out.in_dim != ed || attn_out.out_dim != ed {
            bail!("CpuTrunk attn_out shape mismatch");
        }
        if tok_ffn1.in_dim != ed || tok_ffn1.out_dim != ffn_d {
            bail!("CpuTrunk tok_ffn1 shape mismatch");
        }
        if tok_ffn2.in_dim != ffn_d || tok_ffn2.out_dim != ed {
            bail!("CpuTrunk tok_ffn2 shape mismatch");
        }
        if in_proj.in_dim != cat_d || in_proj.out_dim != hd {
            bail!("CpuTrunk in_proj shape mismatch");
        }
        if moe1.arch() != arch || moe2.arch() != arch {
            bail!("CpuTrunk MoE block arch mismatch");
        }
        Ok(Self {
            arch,
            global_enc,
            slot_enc,
            offer_enc,
            attn_ln,
            attn_qkv,
            attn_out,
            tok_ffn_ln,
            tok_ffn1,
            tok_ffn2,
            in_proj,
            moe1,
            moe2,
            final_ln,
        })
    }

    fn zeros_test(arch: ModelArch) -> Self {
        let ed = arch.entity_dim as usize;
        let ffn_d = arch.token_ffn_dim as usize;
        let hd = arch.hidden_dim as usize;
        let cat_d = arch.trunk_in_dim() as usize;
        Self {
            arch,
            global_enc: LinearW::zeros(GLOBAL_DIM, ed),
            slot_enc: LinearW::zeros(SLOT_DIM, ed),
            offer_enc: LinearW::zeros(OFFER_DIM, ed),
            attn_ln: LayerNormW::ones(ed),
            attn_qkv: LinearW::zeros(ed, 3 * ed),
            attn_out: LinearW::zeros(ed, ed),
            tok_ffn_ln: LayerNormW::ones(ed),
            tok_ffn1: LinearW::zeros(ed, ffn_d),
            tok_ffn2: LinearW::zeros(ffn_d, ed),
            in_proj: LinearW::zeros(cat_d, hd),
            moe1: CpuMoeBlock::identity_test(arch),
            moe2: CpuMoeBlock::identity_test(arch),
            final_ln: LayerNormW::ones(hd),
        }
    }

    fn forward_one(&self, obs: &[f32], scratch: &mut CpuScratch) {
        scratch.ensure_arch(self.arch);
        let ed = self.arch.entity_dim as usize;
        let n_heads = self.arch.attn_heads as usize;
        let head_dim = self.arch.head_dim() as usize;

        let global = &obs[..GLOBAL_DIM];
        let mut active_indices = [0usize; 7];
        active_indices[0] = 0;
        let mut active_len = 1usize;

        matvec_bias(&self.global_enc, global, &mut scratch.tokens[..ed]);

        let mut slot_valid = [false; 3];
        for (s, valid_flag) in slot_valid.iter_mut().enumerate() {
            let start = GLOBAL_DIM + s * SLOT_DIM;
            let sl = &obs[start..start + SLOT_DIM];
            let tok_dst = &mut scratch.tokens[(1 + s) * ed..(2 + s) * ed];
            if sl[SLOT_INTACT_OFFSET] > 0.5 {
                *valid_flag = true;
                active_indices[active_len] = 1 + s;
                active_len += 1;
                matvec_bias(&self.slot_enc, sl, tok_dst);
            } else {
                tok_dst.fill(0.0);
            }
        }

        let mut offer_valid = [false; 3];
        for (k, valid_flag) in offer_valid.iter_mut().enumerate() {
            let start = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
            let of = &obs[start..start + OFFER_DIM];
            let tok_dst = &mut scratch.tokens[(4 + k) * ed..(5 + k) * ed];
            if of[OFFER_PRESENT_OFFSET] > 0.5 {
                *valid_flag = true;
                active_indices[active_len] = 4 + k;
                active_len += 1;
                matvec_bias(&self.offer_enc, of, tok_dst);
            } else {
                tok_dst.fill(0.0);
            }
        }

        for (a, &tok_idx) in active_indices[..active_len].iter().enumerate() {
            layer_norm_into(
                &scratch.tokens[tok_idx * ed..(tok_idx + 1) * ed],
                &self.attn_ln,
                &mut scratch.tok_ed,
            );
            matvec_bias(
                &self.attn_qkv,
                &scratch.tok_ed,
                &mut scratch.qkv[a * 3 * ed..(a + 1) * 3 * ed],
            );
        }

        attention_active_tokens(
            active_len,
            ed,
            n_heads,
            head_dim,
            &scratch.qkv,
            &mut scratch.attn_ctx,
        );

        for (a, &tok_idx) in active_indices[..active_len].iter().enumerate() {
            matvec_bias(
                &self.attn_out,
                &scratch.attn_ctx[a * ed..(a + 1) * ed],
                &mut scratch.tok_ed,
            );
            add_inplace(
                &mut scratch.tokens[tok_idx * ed..(tok_idx + 1) * ed],
                &scratch.tok_ed,
            );

            layer_norm_into(
                &scratch.tokens[tok_idx * ed..(tok_idx + 1) * ed],
                &self.tok_ffn_ln,
                &mut scratch.tok_ed,
            );
            matvec_bias(&self.tok_ffn1, &scratch.tok_ed, &mut scratch.tok_ffn);
            silu_inplace(&mut scratch.tok_ffn);
            matvec_bias(&self.tok_ffn2, &scratch.tok_ffn, &mut scratch.tok_ed);
            add_inplace(
                &mut scratch.tokens[tok_idx * ed..(tok_idx + 1) * ed],
                &scratch.tok_ed,
            );
        }

        let mut off = 0usize;
        scratch.cat[off..off + GLOBAL_DIM].copy_from_slice(global);
        off += GLOBAL_DIM;
        scratch.cat[off..off + ed].copy_from_slice(&scratch.tokens[..ed]);
        off += ed;

        pool_entities(
            &scratch.tokens[ed..4 * ed],
            &slot_valid,
            ed,
            &mut scratch.cat[off..off + 2 * ed],
        );
        off += 2 * ed;
        pool_entities(
            &scratch.tokens[4 * ed..7 * ed],
            &offer_valid,
            ed,
            &mut scratch.cat[off..off + 2 * ed],
        );

        matvec_bias(&self.in_proj, &scratch.cat, &mut scratch.h_out);
        self.moe1.forward_one(scratch);
        scratch.moe_probs1.copy_from_slice(&scratch.moe_probs_tmp);
        self.moe2.forward_one(scratch);
        scratch.moe_probs2.copy_from_slice(&scratch.moe_probs_tmp);

        layer_norm_into(&scratch.h_out, &self.final_ln, &mut scratch.h_a);
        scratch.h_out.copy_from_slice(&scratch.h_a);
    }

    /// Row-major batched trunk forward (`batch >= 2`) backed by `pukey-blas` (`Accelerate` M4
    /// SME/AMX `cblas_sgemm`). Writes `[batch, hidden_dim]` into `bs.h_out` (and entity tokens
    /// into `bs.slot_toks` / `bs.offer_toks` if requested).
    fn forward_batch_blas(
        &self,
        obs_flat: &[f32],
        batch: usize,
        scatter_entities: bool,
        bs: &mut BlasBatchScratch,
    ) {
        let ed = self.arch.entity_dim as usize;
        let hd = self.arch.hidden_dim as usize;
        let ffn_d = self.arch.token_ffn_dim as usize;
        let n_heads = self.arch.attn_heads as usize;
        let head_dim = self.arch.head_dim() as usize;
        let cat_d = self.arch.trunk_in_dim() as usize;
        let n_exp = self.arch.moe_experts as usize;
        let exp_d = self.arch.moe_expert_dim as usize;
        let moe_d = self.arch.moe_total_dim() as usize;

        bs.ensure_capacity(batch, self.arch);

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

        // 2. Project active tokens via 3 large BLAS GEMMs and scatter into `all_toks [n_toks, ed]`.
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

        // 3. Pre-Norm Multi-Head Self-Attention across all active tokens.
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
        for i in 0..batch {
            let len = bs.tok_lens[i];
            for (a, &tid) in bs.tok_ids[i].iter().take(len).enumerate() {
                bs.local_qkv[a * 3 * ed..(a + 1) * 3 * ed]
                    .copy_from_slice(&bs.all_qkv[tid * 3 * ed..(tid + 1) * 3 * ed]);
            }
            attention_active_tokens(len, ed, n_heads, head_dim, &bs.local_qkv, &mut bs.local_ctx);
            for (a, &tid) in bs.tok_ids[i].iter().take(len).enumerate() {
                bs.all_ctx[tid * ed..(tid + 1) * ed]
                    .copy_from_slice(&bs.local_ctx[a * ed..(a + 1) * ed]);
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

        // 5. Pool entity tokens into `cat [batch, cat_d]`.
        for i in 0..batch {
            let g_tid = bs.tok_ids[i][0];
            let dst = &mut bs.cat[i * cat_d..(i + 1) * cat_d];
            dst[..GLOBAL_DIM].copy_from_slice(&bs.global_in[i * GLOBAL_DIM..(i + 1) * GLOBAL_DIM]);
            dst[GLOBAL_DIM..GLOBAL_DIM + ed]
                .copy_from_slice(&bs.all_toks[g_tid * ed..(g_tid + 1) * ed]);

            for (s, &tid) in bs.slot_tok_idx[i].iter().enumerate() {
                let dst_s = &mut bs.slot_tmp[s * ed..(s + 1) * ed];
                if tid != usize::MAX {
                    dst_s.copy_from_slice(&bs.all_toks[tid * ed..(tid + 1) * ed]);
                } else {
                    dst_s.fill(0.0);
                }
            }
            for (k, &tid) in bs.offer_tok_idx[i].iter().enumerate() {
                let dst_o = &mut bs.offer_tmp[k * ed..(k + 1) * ed];
                if tid != usize::MAX {
                    dst_o.copy_from_slice(&bs.all_toks[tid * ed..(tid + 1) * ed]);
                } else {
                    dst_o.fill(0.0);
                }
            }

            pool_entities(
                &bs.slot_tmp,
                &bs.slot_valid[i],
                ed,
                &mut dst[GLOBAL_DIM + ed..GLOBAL_DIM + 3 * ed],
            );
            pool_entities(
                &bs.offer_tmp,
                &bs.offer_valid[i],
                ed,
                &mut dst[GLOBAL_DIM + 3 * ed..GLOBAL_DIM + 5 * ed],
            );
            if scatter_entities {
                bs.slot_toks[i * 3 * ed..(i + 1) * 3 * ed].copy_from_slice(&bs.slot_tmp);
                bs.offer_toks[i * 3 * ed..(i + 1) * 3 * ed].copy_from_slice(&bs.offer_tmp);
            }
        }

        // 6. `in_proj` + 2-Block Shared+Soft Residual MoE + Final LN via large BLAS GEMMs.
        linear_blas(
            &self.in_proj,
            &bs.cat[..batch * cat_d],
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
                &mut bs.router_out[..batch * n_exp],
            );
            linear_blas(
                &moe.fc1,
                &bs.h_norm[..batch * hd],
                batch,
                &mut bs.moe_h[..batch * moe_d],
            );
            silu_inplace(&mut bs.moe_h[..batch * moe_d]);
            for i in 0..batch {
                CpuMoeBlock::soft_gates(
                    &bs.router_out[i * n_exp..(i + 1) * n_exp],
                    &mut bs.moe_probs,
                    &mut bs.moe_gates,
                );
                let row = &mut bs.moe_h[i * moe_d + hd..(i + 1) * moe_d];
                for (e, &g) in bs.moe_gates.iter().enumerate() {
                    for v in &mut row[e * exp_d..(e + 1) * exp_d] {
                        *v *= g;
                    }
                }
            }
            linear_blas_add(
                &moe.fc2,
                &bs.moe_h[..batch * moe_d],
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
#[derive(Clone, Debug, PartialEq)]
pub struct CpuNet {
    arch: ModelArch,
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
    arch: Option<ModelArch>,
    tokens: Vec<f32>,
    qkv: Vec<f32>,
    attn_ctx: Vec<f32>,
    tok_ed: Vec<f32>,
    tok_ffn: Vec<f32>,
    cat: Vec<f32>,
    h_out: Vec<f32>,
    h_a: Vec<f32>,
    h_b: Vec<f32>,
    router_logits: Vec<f32>,
    moe_gates: Vec<f32>,
    moe_probs_tmp: Vec<f32>,
    moe_probs1: Vec<f32>,
    moe_probs2: Vec<f32>,
    moe_h: Vec<f32>,
    ent_in: Vec<f32>,
    ent_hidden: Vec<f32>,
    critic_hidden: Vec<f32>,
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
            arch: None,
            tokens: Vec::new(),
            qkv: Vec::new(),
            attn_ctx: Vec::new(),
            tok_ed: Vec::new(),
            tok_ffn: Vec::new(),
            cat: Vec::new(),
            h_out: Vec::new(),
            h_a: Vec::new(),
            h_b: Vec::new(),
            router_logits: Vec::new(),
            moe_gates: Vec::new(),
            moe_probs_tmp: Vec::new(),
            moe_probs1: Vec::new(),
            moe_probs2: Vec::new(),
            moe_h: Vec::new(),
            ent_in: Vec::new(),
            ent_hidden: Vec::new(),
            critic_hidden: Vec::new(),
            val_logits: [0.0; NUM_VALUE_BINS as usize],
        }
    }

    fn ensure_arch(&mut self, arch: ModelArch) {
        if self.arch == Some(arch) {
            return;
        }
        let ed = arch.entity_dim as usize;
        let ffn_d = arch.token_ffn_dim as usize;
        let hd = arch.hidden_dim as usize;
        let n_exp = arch.moe_experts as usize;
        let moe_d = arch.moe_total_dim() as usize;
        let eh = arch.entity_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let cat_d = arch.trunk_in_dim() as usize;

        self.arch = Some(arch);
        self.tokens.resize(7 * ed, 0.0);
        self.qkv.resize(7 * 3 * ed, 0.0);
        self.attn_ctx.resize(7 * ed, 0.0);
        self.tok_ed.resize(ed, 0.0);
        self.tok_ffn.resize(ffn_d, 0.0);
        self.cat.resize(cat_d, 0.0);
        self.h_out.resize(hd, 0.0);
        self.h_a.resize(hd, 0.0);
        self.h_b.resize(hd, 0.0);
        self.router_logits.resize(n_exp, 0.0);
        self.moe_gates.resize(n_exp, 0.0);
        self.moe_probs_tmp.resize(n_exp, 0.0);
        self.moe_probs1.resize(n_exp, 0.0);
        self.moe_probs2.resize(n_exp, 0.0);
        self.moe_h.resize(moe_d, 0.0);
        self.ent_in.resize(hd + ed, 0.0);
        self.ent_hidden.resize(eh, 0.0);
        self.critic_hidden.resize(ch, 0.0);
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
    arch: Option<ModelArch>,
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
    local_qkv: Vec<f32>,
    local_ctx: Vec<f32>,
    slot_tmp: Vec<f32>,
    offer_tmp: Vec<f32>,
    tok_ids: Vec<[usize; 7]>,
    tok_lens: Vec<usize>,
    slot_valid: Vec<[bool; 3]>,
    offer_valid: Vec<[bool; 3]>,
    slot_tok_idx: Vec<[usize; 3]>,
    offer_tok_idx: Vec<[usize; 3]>,
    slot_toks: Vec<f32>,
    offer_toks: Vec<f32>,
    cat: Vec<f32>,
    h_buf: Vec<f32>,
    h_norm: Vec<f32>,
    h_out: Vec<f32>,
    router_out: Vec<f32>,
    moe_probs: Vec<f32>,
    moe_gates: Vec<f32>,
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
            arch: None,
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
            local_qkv: Vec::new(),
            local_ctx: Vec::new(),
            slot_tmp: Vec::new(),
            offer_tmp: Vec::new(),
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
            moe_probs: Vec::new(),
            moe_gates: Vec::new(),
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

    fn ensure_capacity(&mut self, batch: usize, arch: ModelArch) {
        if batch <= self.cap && self.arch == Some(arch) {
            return;
        }
        let alloc_cap = self.cap.max(batch);
        let ed = arch.entity_dim as usize;
        let hd = arch.hidden_dim as usize;
        let ffn_d = arch.token_ffn_dim as usize;
        let ent_in_d = hd + ed;
        let ent_h_d = arch.entity_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let cat_d = arch.trunk_in_dim() as usize;
        let n_exp = arch.moe_experts as usize;
        let moe_d = arch.moe_total_dim() as usize;
        let max_toks = alloc_cap * 7;
        let max_ent = alloc_cap * 3;

        self.cap = alloc_cap;
        self.arch = Some(arch);
        self.global_in.resize(alloc_cap * GLOBAL_DIM, 0.0);
        self.slot_in.reserve(max_ent * SLOT_DIM);
        self.offer_in.reserve(max_ent * OFFER_DIM);
        self.tok_g.resize(alloc_cap * ed, 0.0);
        self.tok_s.resize(max_ent * ed, 0.0);
        self.tok_o.resize(max_ent * ed, 0.0);
        self.all_toks.resize(max_toks * ed, 0.0);
        self.all_toks_norm.resize(max_toks * ed, 0.0);
        self.all_qkv.resize(max_toks * 3 * ed, 0.0);
        self.all_ctx.resize(max_toks * ed, 0.0);
        self.all_ffn.resize(max_toks * ffn_d, 0.0);
        self.local_qkv.resize(7 * 3 * ed, 0.0);
        self.local_ctx.resize(7 * ed, 0.0);
        self.slot_tmp.resize(3 * ed, 0.0);
        self.offer_tmp.resize(3 * ed, 0.0);
        self.tok_ids.resize(alloc_cap, [0; 7]);
        self.tok_lens.resize(alloc_cap, 0);
        self.slot_valid.resize(alloc_cap, [false; 3]);
        self.offer_valid.resize(alloc_cap, [false; 3]);
        self.slot_tok_idx.resize(alloc_cap, [usize::MAX; 3]);
        self.offer_tok_idx.resize(alloc_cap, [usize::MAX; 3]);
        self.slot_toks.resize(max_ent * ed, 0.0);
        self.offer_toks.resize(max_ent * ed, 0.0);
        self.cat.resize(alloc_cap * cat_d, 0.0);
        self.h_buf.resize(alloc_cap * hd, 0.0);
        self.h_norm.resize(alloc_cap * hd, 0.0);
        self.h_out.resize(alloc_cap * hd, 0.0);
        self.router_out.resize(alloc_cap * n_exp, 0.0);
        self.moe_probs.resize(n_exp, 0.0);
        self.moe_gates.resize(n_exp, 0.0);
        self.moe_h.resize(alloc_cap * moe_d, 0.0);
        self.critic_h.resize(alloc_cap * ch, 0.0);
        self.val_logits
            .resize(alloc_cap * NUM_VALUE_BINS as usize, 0.0);
        self.surv_logits.resize(alloc_cap * 3, 0.0);
        self.act_slot_in.reserve(max_ent * ent_in_d);
        self.act_slot_h.resize(max_ent * ent_h_d, 0.0);
        self.act_slot_out.resize(max_ent * 6, 0.0);
        self.act_slot_idx.resize(alloc_cap, [usize::MAX; 3]);
        self.act_offer_in.reserve(max_ent * ent_in_d);
        self.act_offer_h.resize(max_ent * ent_h_d, 0.0);
        self.act_offer_out.resize(max_ent, 0.0);
        self.act_offer_idx.resize(alloc_cap, [usize::MAX; 3]);
    }
}

impl CpuNet {
    #[inline]
    pub const fn arch(&self) -> ModelArch {
        self.arch
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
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
    ) -> Result<Self> {
        let arch = actor_trunk.arch();
        arch.validate()?;
        if critic_trunk.arch() != arch {
            bail!("CpuNet trunk arch mismatch");
        }
        let hd = arch.hidden_dim as usize;
        let ed = arch.entity_dim as usize;
        let eh = arch.entity_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let nb = NUM_VALUE_BINS as usize;

        let check = |l: &LinearW, i: usize, o: usize, name: &str| -> Result<()> {
            if l.in_dim != i || l.out_dim != o {
                bail!(
                    "{name} shape mismatch: got {}x{}, expected {o}x{i}",
                    l.out_dim,
                    l.in_dim
                );
            }
            Ok(())
        };
        check(&actor_board, hd, 2, "actor_board")?;
        check(&actor_trick_family, hd, 12, "actor_trick_family")?;
        check(&actor_slot_fc1, hd + ed, eh, "actor_slot_fc1")?;
        check(&actor_slot_fc2, eh, 6, "actor_slot_fc2")?;
        check(&actor_discard, hd, 15, "actor_discard")?;
        check(&actor_fam_rule, hd, 2, "actor_fam_rule")?;
        check(&actor_shop_decision, hd, 2, "actor_shop_decision")?;
        check(&actor_offer_fc1, hd + ed, eh, "actor_offer_fc1")?;
        check(&actor_offer_fc2, eh, 1, "actor_offer_fc2")?;
        check(&value_fc1, hd, ch, "value_fc1")?;
        check(&value_fc2, ch, nb, "value_fc2")?;
        check(&survival_fc1, hd, ch, "survival_fc1")?;
        check(&survival_fc2, ch, 3, "survival_fc2")?;

        let mut bin_centers = [0.0f32; NUM_VALUE_BINS as usize];
        for (k, c) in bin_centers.iter_mut().enumerate() {
            *c = VALUE_MIN + (k as f32) * BIN_WIDTH;
        }
        Ok(Self {
            arch,
            actor_trunk,
            actor_board,
            actor_trick_family,
            actor_slot_fc1,
            actor_slot_fc2,
            actor_discard,
            actor_fam_rule,
            actor_shop_decision,
            actor_offer_fc1,
            actor_offer_fc2,
            critic_trunk,
            value_fc1,
            value_fc2,
            survival_fc1,
            survival_fc2,
            bin_centers,
        })
    }

    #[doc(hidden)]
    pub fn new_deterministic_for_test_with_arch(arch: ModelArch) -> Self {
        arch.validate().expect("valid test ModelArch");
        let hd = arch.hidden_dim as usize;
        let ed = arch.entity_dim as usize;
        let eh = arch.entity_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let nb = NUM_VALUE_BINS as usize;
        let mut net = Self::from_parts(
            CpuTrunk::zeros_test(arch),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd, 12),
            LinearW::zeros(hd + ed, eh),
            LinearW::zeros(eh, 6),
            LinearW::zeros(hd, 15),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd + ed, eh),
            LinearW::zeros(eh, 1),
            CpuTrunk::zeros_test(arch),
            LinearW::zeros(hd, ch),
            LinearW::zeros(ch, nb),
            LinearW::zeros(hd, ch),
            LinearW::zeros(ch, 3),
        )
        .expect("deterministic test shapes");
        // Seed small non-zero weights on output biases so roundtrip tests see distinct bits.
        for (i, v) in net.actor_board.b.iter_mut().enumerate() {
            *v = 0.05 * (i as f32 + 1.0);
        }
        for (i, v) in net.survival_fc2.b.iter_mut().enumerate() {
            *v = -0.1 * (i as f32);
        }
        net
    }

    #[doc(hidden)]
    pub fn new_deterministic_for_test() -> Self {
        Self::new_deterministic_for_test_with_arch(ModelArch::STUDENT_256)
    }

    /// Exports all FP32 actor/critic weights to the LibTorch-free `.pukey` binary format
    /// with exact header metadata and trailing FNV-1a checksum. Returns the checksum.
    pub fn save_pukey(&self, path: &Path) -> Result<u64> {
        let expected_bytes = self.arch.expected_pukey_bytes()?;
        let mut buf = Vec::with_capacity(expected_bytes);
        buf.extend_from_slice(PUK_MAGIC);
        push_u32(&mut buf, PUK_VERSION);
        for d in pukey_arch_header(self.arch)? {
            push_u32(&mut buf, d);
        }

        write_trunk(&mut buf, &self.actor_trunk)?;
        for l in [
            &self.actor_board,
            &self.actor_trick_family,
            &self.actor_slot_fc1,
            &self.actor_slot_fc2,
            &self.actor_discard,
            &self.actor_fam_rule,
            &self.actor_shop_decision,
            &self.actor_offer_fc1,
            &self.actor_offer_fc2,
        ] {
            write_linear(&mut buf, l)?;
        }

        write_trunk(&mut buf, &self.critic_trunk)?;
        for l in [
            &self.value_fc1,
            &self.value_fc2,
            &self.survival_fc1,
            &self.survival_fc2,
        ] {
            write_linear(&mut buf, l)?;
        }

        write_f32s(&mut buf, &self.bin_centers);
        let csum = fnv1a64(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        if buf.len() != expected_bytes {
            bail!(
                "internal .pukey size mismatch: wrote {} bytes, expected {expected_bytes}",
                buf.len()
            );
        }

        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &buf)?;
        Ok(csum)
    }

    /// Loads FP32 weights from a verified `.pukey` file without any LibTorch dependency.
    pub fn load_pukey(path: &Path) -> Result<Self> {
        let mut file = fs::File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            bail!("{} is not a regular file", path.display());
        }
        let file_len = meta.len();
        if file_len > MAX_PUKEY_BYTES {
            bail!(
                "{} size {file_len} bytes exceeds max {MAX_PUKEY_BYTES} bytes",
                path.display()
            );
        }
        if file_len < (PUKEY_HEADER_BYTES + 8) as u64 {
            bail!("{} is too small to be a valid .pukey file", path.display());
        }

        let mut header = [0u8; PUKEY_HEADER_BYTES];
        file.read_exact(&mut header)?;

        let mut hdr_cur: &[u8] = &header;
        let magic = take_bytes(&mut hdr_cur, 8)?;
        if magic != PUK_MAGIC {
            bail!("{} has invalid magic header", path.display());
        }
        let ver = take_u32(&mut hdr_cur)?;
        if ver != PUK_VERSION {
            bail!(
                "{} unsupported .pukey version {ver} (expected {PUK_VERSION})",
                path.display()
            );
        }
        let mut hdr = [0u32; 14];
        for slot in &mut hdr {
            *slot = take_u32(&mut hdr_cur)?;
        }
        let game_checks = [
            (0usize, OBS_DIM as u32),
            (1usize, GLOBAL_DIM as u32),
            (2usize, SLOT_DIM as u32),
            (3usize, OFFER_DIM as u32),
            (4usize, NUM_ACTIONS as u32),
            (13usize, NUM_VALUE_BINS as u32),
        ];
        for (idx, exp) in game_checks {
            if hdr[idx] != exp {
                bail!(
                    "{} game constant mismatch at header field {idx}: got {}, expected {exp}",
                    path.display(),
                    hdr[idx]
                );
            }
        }
        let arch = ModelArch {
            hidden_dim: i64::from(hdr[5]),
            entity_dim: i64::from(hdr[6]),
            attn_heads: i64::from(hdr[7]),
            token_ffn_dim: i64::from(hdr[8]),
            entity_head_hidden: i64::from(hdr[9]),
            critic_head_hidden: i64::from(hdr[10]),
            moe_experts: i64::from(hdr[11]),
            moe_expert_dim: i64::from(hdr[12]),
        };
        arch.validate()?;
        let expected_bytes = arch.expected_pukey_bytes()?;
        if expected_bytes < PUKEY_HEADER_BYTES + 8 {
            bail!(
                "internal error: expected .pukey size {expected_bytes} below minimum header+checksum"
            );
        }
        if file_len != expected_bytes as u64 {
            bail!(
                "{} size mismatch: file length {file_len} bytes, expected {expected_bytes} bytes for {arch:?}",
                path.display()
            );
        }

        let mut buf = vec![0u8; expected_bytes];
        buf[..PUKEY_HEADER_BYTES].copy_from_slice(&header);
        file.read_exact(&mut buf[PUKEY_HEADER_BYTES..])?;

        let mut extra = [0u8; 1];
        loop {
            match file.read(&mut extra) {
                Ok(0) => break,
                Ok(_) => bail!(
                    "{} grew past expected {expected_bytes} bytes during read",
                    path.display()
                ),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }

        let (payload, csum_bytes) = buf.split_at(buf.len() - 8);
        let expected_csum = u64::from_le_bytes(csum_bytes.try_into().expect("8 bytes"));
        let actual_csum = fnv1a64(payload);
        if actual_csum != expected_csum {
            bail!(
                "{} checksum mismatch (expected {expected_csum:#018x}, got {actual_csum:#018x})",
                path.display()
            );
        }

        let mut cur = &payload[PUKEY_HEADER_BYTES..];
        let actor_trunk = read_trunk(&mut cur, arch)?;
        let actor_board = read_linear(&mut cur)?;
        let actor_trick_family = read_linear(&mut cur)?;
        let actor_slot_fc1 = read_linear(&mut cur)?;
        let actor_slot_fc2 = read_linear(&mut cur)?;
        let actor_discard = read_linear(&mut cur)?;
        let actor_fam_rule = read_linear(&mut cur)?;
        let actor_shop_decision = read_linear(&mut cur)?;
        let actor_offer_fc1 = read_linear(&mut cur)?;
        let actor_offer_fc2 = read_linear(&mut cur)?;

        let critic_trunk = read_trunk(&mut cur, arch)?;
        let value_fc1 = read_linear(&mut cur)?;
        let value_fc2 = read_linear(&mut cur)?;
        let survival_fc1 = read_linear(&mut cur)?;
        let survival_fc2 = read_linear(&mut cur)?;

        let bins = take_f32s(&mut cur, NUM_VALUE_BINS as usize)?;
        if !cur.is_empty() {
            bail!(
                "{} has {} trailing unparsed bytes",
                path.display(),
                cur.len()
            );
        }
        let mut net = Self::from_parts(
            actor_trunk,
            actor_board,
            actor_trick_family,
            actor_slot_fc1,
            actor_slot_fc2,
            actor_discard,
            actor_fam_rule,
            actor_shop_decision,
            actor_offer_fc1,
            actor_offer_fc2,
            critic_trunk,
            value_fc1,
            value_fc2,
            survival_fc1,
            survival_fc2,
        )?;
        net.bin_centers.copy_from_slice(&bins);
        Ok(net)
    }

    #[allow(clippy::too_many_arguments)]
    fn infer_actor_heads(
        &self,
        h_a: &[f32],
        slot_toks: &[f32],
        offer_toks: &[f32],
        mask: &[bool],
        out_lp: &mut [f32],
        ent_in: &mut [f32],
        ent_hidden: &mut [f32],
    ) {
        let hd = self.arch.hidden_dim as usize;
        let ed = self.arch.entity_dim as usize;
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
            for (s, dst_scores) in slot_scores.iter_mut().enumerate() {
                let slot_needed = (has_trick_slots
                    && (mask[9 + s]
                        || mask[12 + s]
                        || mask[15 + s]
                        || mask[18 + s]
                        || mask[21 + s]))
                    || mask[24 + s];
                if slot_needed {
                    ent_in[hd..hd + ed].copy_from_slice(&slot_toks[s * ed..(s + 1) * ed]);
                    matvec_bias(&self.actor_slot_fc1, ent_in, ent_hidden);
                    silu_inplace(ent_hidden);
                    matvec_bias(&self.actor_slot_fc2, ent_hidden, dst_scores);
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
                for (k, dst_logit) in offer_logits.iter_mut().enumerate() {
                    if mask[44 + k] {
                        ent_in[hd..hd + ed].copy_from_slice(&offer_toks[k * ed..(k + 1) * ed]);
                        matvec_bias(&self.actor_offer_fc1, ent_in, ent_hidden);
                        silu_inplace(ent_hidden);
                        let mut one = [0.0f32; 1];
                        matvec_bias(&self.actor_offer_fc2, ent_hidden, &mut one);
                        *dst_logit = one[0];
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

    /// Returns `[actor_moe1_probs, actor_moe2_probs, critic_moe1_probs, critic_moe2_probs]` for MoE diagnostics.
    pub fn routing_probs_one(&self, obs: &[f32], scratch: &mut CpuScratch) -> [Vec<f32>; 4] {
        scratch.ensure_arch(self.arch);
        self.actor_trunk.forward_one(obs, scratch);
        let a1 = scratch.moe_probs1.clone();
        let a2 = scratch.moe_probs2.clone();
        self.critic_trunk.forward_one(obs, scratch);
        let c1 = scratch.moe_probs1.clone();
        let c2 = scratch.moe_probs2.clone();
        [a1, a2, c1, c2]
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

        scratch.ensure_arch(self.arch);
        self.actor_trunk.forward_one(obs, scratch);
        let ed = self.arch.entity_dim as usize;
        self.infer_actor_heads(
            &scratch.h_out,
            &scratch.tokens[ed..4 * ed],
            &scratch.tokens[4 * ed..7 * ed],
            mask,
            out_lp,
            &mut scratch.ent_in,
            &mut scratch.ent_hidden,
        );
    }

    /// Returns `(v_rounds, v_round, p_clear, p_nd)`.
    pub fn infer_critic_one(&self, obs: &[f32], scratch: &mut CpuScratch) -> (f32, f32, f32, f32) {
        debug_assert_eq!(obs.len(), OBS_DIM);
        scratch.ensure_arch(self.arch);
        self.critic_trunk.forward_one(obs, scratch);

        matvec_bias(&self.value_fc1, &scratch.h_out, &mut scratch.critic_hidden);
        silu_inplace(&mut scratch.critic_hidden);
        matvec_bias(
            &self.value_fc2,
            &scratch.critic_hidden,
            &mut scratch.val_logits,
        );
        let val = hl_expectation(&scratch.val_logits, &self.bin_centers);

        matvec_bias(
            &self.survival_fc1,
            &scratch.h_out,
            &mut scratch.critic_hidden,
        );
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
        let hd = self.arch.hidden_dim as usize;
        let ed = self.arch.entity_dim as usize;
        let ent_h_d = self.arch.entity_head_hidden as usize;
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
                            bs.act_slot_in.extend_from_slice(
                                &bs.slot_toks[(lane * 3 + s) * ed..(lane * 3 + s + 1) * ed],
                            );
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
                            bs.act_offer_in.extend_from_slice(
                                &bs.offer_toks[(lane * 3 + k) * ed..(lane * 3 + k + 1) * ed],
                            );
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
        let hd = self.arch.hidden_dim as usize;
        let ch = self.arch.critic_head_hidden as usize;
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
                v_c[lane] = hl_expectation(v_slice, &self.bin_centers);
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
    ed: usize,
    n_heads: usize,
    head_dim: usize,
    qkv: &[f32],
    attn_ctx: &mut [f32],
) {
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let qkv_stride = 3 * ed;
    for qa in 0..active_len {
        let ctx_row = &mut attn_ctx[qa * ed..(qa + 1) * ed];
        ctx_row.fill(0.0);
        for head in 0..n_heads {
            let off = head * head_dim;
            let q = &qkv[qa * qkv_stride + off..qa * qkv_stride + off + head_dim];
            let mut scores = [0.0f32; 7];
            let mut max_s = f32::NEG_INFINITY;
            for ka in 0..active_len {
                let k = &qkv[ka * qkv_stride + ed + off..ka * qkv_stride + ed + off + head_dim];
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
            let out_h = &mut ctx_row[off..off + head_dim];
            for (ka, &w_raw) in scores[..active_len].iter().enumerate() {
                let w = w_raw * inv_sum;
                let v =
                    &qkv[ka * qkv_stride + 2 * ed + off..ka * qkv_stride + 2 * ed + off + head_dim];
                for (dst, &vj) in out_h.iter_mut().zip(v.iter()) {
                    *dst += w * vj;
                }
            }
        }
    }
}

fn hl_expectation(val_logits: &[f32], bin_centers: &[f32]) -> f32 {
    debug_assert_eq!(val_logits.len(), bin_centers.len());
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

fn pool_entities(toks: &[f32], valid: &[bool], ed: usize, out_mean_max: &mut [f32]) {
    let (mean_out, max_out) = out_mean_max.split_at_mut(ed);
    mean_out.fill(0.0);
    let mut count = 0usize;
    let mut first = true;
    for (i, &ok) in valid.iter().enumerate() {
        if !ok {
            continue;
        }
        let tok = &toks[i * ed..(i + 1) * ed];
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

fn pukey_arch_header(arch: ModelArch) -> Result<[u32; 14]> {
    Ok([
        u32::try_from(OBS_DIM)?,
        u32::try_from(GLOBAL_DIM)?,
        u32::try_from(SLOT_DIM)?,
        u32::try_from(OFFER_DIM)?,
        u32::try_from(NUM_ACTIONS)?,
        u32::try_from(arch.hidden_dim)?,
        u32::try_from(arch.entity_dim)?,
        u32::try_from(arch.attn_heads)?,
        u32::try_from(arch.token_ffn_dim)?,
        u32::try_from(arch.entity_head_hidden)?,
        u32::try_from(arch.critic_head_hidden)?,
        u32::try_from(arch.moe_experts)?,
        u32::try_from(arch.moe_expert_dim)?,
        u32::try_from(NUM_VALUE_BINS)?,
    ])
}

#[inline]
fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32s(buf: &mut Vec<u8>, vals: &[f32]) {
    buf.reserve(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_linear(buf: &mut Vec<u8>, l: &LinearW) -> Result<()> {
    push_u32(buf, u32::try_from(l.in_dim)?);
    push_u32(buf, u32::try_from(l.out_dim)?);
    write_f32s(buf, &l.w);
    write_f32s(buf, &l.b);
    Ok(())
}

fn write_ln(buf: &mut Vec<u8>, ln: &LayerNormW) -> Result<()> {
    push_u32(buf, u32::try_from(ln.dim)?);
    write_f32s(buf, &ln.w);
    write_f32s(buf, &ln.b);
    Ok(())
}

fn write_moe(buf: &mut Vec<u8>, m: &CpuMoeBlock) -> Result<()> {
    write_ln(buf, &m.ln)?;
    write_linear(buf, &m.router)?;
    write_linear(buf, &m.fc1)?;
    write_linear(buf, &m.fc2)?;
    Ok(())
}

fn write_trunk(buf: &mut Vec<u8>, t: &CpuTrunk) -> Result<()> {
    write_linear(buf, &t.global_enc)?;
    write_linear(buf, &t.slot_enc)?;
    write_linear(buf, &t.offer_enc)?;
    write_ln(buf, &t.attn_ln)?;
    write_linear(buf, &t.attn_qkv)?;
    write_linear(buf, &t.attn_out)?;
    write_ln(buf, &t.tok_ffn_ln)?;
    write_linear(buf, &t.tok_ffn1)?;
    write_linear(buf, &t.tok_ffn2)?;
    write_linear(buf, &t.in_proj)?;
    write_moe(buf, &t.moe1)?;
    write_moe(buf, &t.moe2)?;
    write_ln(buf, &t.final_ln)?;
    Ok(())
}

fn take_bytes<'a>(cur: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    if cur.len() < n {
        bail!(
            "unexpected EOF in .pukey file (need {n}, have {})",
            cur.len()
        );
    }
    let (head, rest) = cur.split_at(n);
    *cur = rest;
    Ok(head)
}

fn take_u32(cur: &mut &[u8]) -> Result<u32> {
    let b = take_bytes(cur, 4)?;
    Ok(u32::from_le_bytes(b.try_into().expect("4 bytes")))
}

fn take_f32s(cur: &mut &[u8], count: usize) -> Result<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("f32 count overflow"))?;
    let b = take_bytes(cur, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for &chunk in b.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn read_linear(cur: &mut &[u8]) -> Result<LinearW> {
    let in_dim = take_u32(cur)? as usize;
    let out_dim = take_u32(cur)? as usize;
    let w_len = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| anyhow::anyhow!("linear shape overflow"))?;
    let w = take_f32s(cur, w_len)?;
    let b = take_f32s(cur, out_dim)?;
    LinearW::new(in_dim, out_dim, w, b)
}

fn read_ln(cur: &mut &[u8]) -> Result<LayerNormW> {
    let dim = take_u32(cur)? as usize;
    let w = take_f32s(cur, dim)?;
    let b = take_f32s(cur, dim)?;
    LayerNormW::new(dim, w, b)
}

fn read_moe(cur: &mut &[u8], arch: ModelArch) -> Result<CpuMoeBlock> {
    let ln = read_ln(cur)?;
    let router = read_linear(cur)?;
    let fc1 = read_linear(cur)?;
    let fc2 = read_linear(cur)?;
    CpuMoeBlock::new(ln, router, fc1, fc2, arch)
}

fn read_trunk(cur: &mut &[u8], arch: ModelArch) -> Result<CpuTrunk> {
    let global_enc = read_linear(cur)?;
    let slot_enc = read_linear(cur)?;
    let offer_enc = read_linear(cur)?;
    let attn_ln = read_ln(cur)?;
    let attn_qkv = read_linear(cur)?;
    let attn_out = read_linear(cur)?;
    let tok_ffn_ln = read_ln(cur)?;
    let tok_ffn1 = read_linear(cur)?;
    let tok_ffn2 = read_linear(cur)?;
    let in_proj = read_linear(cur)?;
    let moe1 = read_moe(cur, arch)?;
    let moe2 = read_moe(cur, arch)?;
    let final_ln = read_ln(cur)?;
    CpuTrunk::new(
        global_enc, slot_enc, offer_enc, attn_ln, attn_qkv, attn_out, tok_ffn_ln, tok_ffn1,
        tok_ffn2, in_proj, moe1, moe2, final_ln, arch,
    )
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3u64);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn rand_f32(state: &mut u64, scale: f32) -> f32 {
        let u = ((next_u64(state) >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn fill_linear(lw: &mut LinearW, state: &mut u64) {
        let scale = 0.2 / (lw.in_dim as f32).sqrt();
        for w in &mut lw.w {
            *w = rand_f32(state, scale);
        }
        for b in &mut lw.b {
            *b = rand_f32(state, 0.05);
        }
    }

    fn fill_ln(ln: &mut LayerNormW, state: &mut u64) {
        for w in &mut ln.w {
            *w = 1.0 + rand_f32(state, 0.2);
        }
        for b in &mut ln.b {
            *b = rand_f32(state, 0.1);
        }
    }

    fn fill_moe(moe: &mut CpuMoeBlock, state: &mut u64) {
        fill_ln(&mut moe.ln, state);
        fill_linear(&mut moe.router, state);
        fill_linear(&mut moe.fc1, state);
        fill_linear(&mut moe.fc2, state);
    }

    fn fill_trunk(trunk: &mut CpuTrunk, state: &mut u64) {
        fill_linear(&mut trunk.global_enc, state);
        fill_linear(&mut trunk.slot_enc, state);
        fill_linear(&mut trunk.offer_enc, state);
        fill_ln(&mut trunk.attn_ln, state);
        fill_linear(&mut trunk.attn_qkv, state);
        fill_linear(&mut trunk.attn_out, state);
        fill_ln(&mut trunk.tok_ffn_ln, state);
        fill_linear(&mut trunk.tok_ffn1, state);
        fill_linear(&mut trunk.tok_ffn2, state);
        fill_linear(&mut trunk.in_proj, state);
        fill_moe(&mut trunk.moe1, state);
        fill_moe(&mut trunk.moe2, state);
        fill_ln(&mut trunk.final_ln, state);
    }

    fn nonzero_test_net(arch: ModelArch, mut seed: u64) -> CpuNet {
        let mut net = CpuNet::new_deterministic_for_test_with_arch(arch);
        fill_trunk(&mut net.actor_trunk, &mut seed);
        fill_linear(&mut net.actor_board, &mut seed);
        fill_linear(&mut net.actor_trick_family, &mut seed);
        fill_linear(&mut net.actor_slot_fc1, &mut seed);
        fill_linear(&mut net.actor_slot_fc2, &mut seed);
        fill_linear(&mut net.actor_discard, &mut seed);
        fill_linear(&mut net.actor_fam_rule, &mut seed);
        fill_linear(&mut net.actor_shop_decision, &mut seed);
        fill_linear(&mut net.actor_offer_fc1, &mut seed);
        fill_linear(&mut net.actor_offer_fc2, &mut seed);
        fill_trunk(&mut net.critic_trunk, &mut seed);
        fill_linear(&mut net.value_fc1, &mut seed);
        fill_linear(&mut net.value_fc2, &mut seed);
        fill_linear(&mut net.survival_fc1, &mut seed);
        fill_linear(&mut net.survival_fc2, &mut seed);
        net
    }

    fn make_batch_inputs(batch: usize, mut seed: u64) -> (Vec<f32>, Vec<bool>) {
        let mut obs = vec![0.0f32; batch * OBS_DIM];
        let mut mask = vec![false; batch * NUM_ACTIONS];
        for i in 0..batch {
            let row = &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM];
            for v in row.iter_mut() {
                *v = rand_f32(&mut seed, 1.0);
            }
            for s in 0..3 {
                let sb = GLOBAL_DIM + s * SLOT_DIM;
                row[sb + SLOT_INTACT_OFFSET] = if (i + s) % 2 == 0 { 1.0 } else { 0.0 };
            }
            for k in 0..3 {
                let ob = GLOBAL_DIM + 3 * SLOT_DIM + k * OFFER_DIM;
                row[ob + OFFER_PRESENT_OFFSET] = if (i + k) % 3 != 0 { 1.0 } else { 0.0 };
            }
            let m = &mut mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            match i % 4 {
                0 => {
                    m[0] = true;
                    m[1] = true;
                }
                1 => {
                    m[2] = true;
                    m[4] = true;
                    m[9] = true;
                    m[11] = true;
                    m[15] = true;
                    m[16] = true;
                    m[24] = true;
                    m[26] = true;
                }
                2 => {
                    m[27] = true;
                    m[30] = true;
                    m[41] = true;
                    m[42] = true;
                    m[43] = true;
                }
                _ => {
                    m[44] = true;
                    m[46] = true;
                    m[47] = true;
                }
            }
        }
        (obs, mask)
    }

    #[test]
    fn pukey_save_load_roundtrip_and_checksum_rejection_both_arches() {
        let dir = std::env::temp_dir().join(format!("pukey_wt_test_{}", std::process::id()));
        for (tag, arch) in [
            ("student_256", ModelArch::STUDENT_256),
            ("teacher_512", ModelArch::TEACHER_512),
        ] {
            let path = dir.join(format!("{tag}.pukey"));
            let net = nonzero_test_net(arch, 0x1234_5678 + arch.hidden_dim as u64);
            let csum = net.save_pukey(&path).expect("save_pukey");
            assert_ne!(csum, 0);

            let loaded = CpuNet::load_pukey(&path).expect("load_pukey");
            assert_eq!(loaded.arch(), arch);
            assert_eq!(loaded.actor_trunk.arch(), arch);
            assert_eq!(loaded.actor_trunk.moe1.arch(), arch);
            assert_eq!(net, loaded);

            let mut corrupted = fs::read(&path).expect("read written file");
            corrupted[100] ^= 0xFF;
            fs::write(&path, &corrupted).expect("write corrupted file");
            assert!(CpuNet::load_pukey(&path).is_err());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pukey_header_validation_rejects_invalid_model_arch() {
        let mut bad_div = ModelArch::STUDENT_256;
        bad_div.attn_heads = 3;
        assert!(bad_div.validate().is_err());

        let mut bad_exp = ModelArch::STUDENT_256;
        bad_exp.moe_experts = 17;
        assert!(bad_exp.validate().is_err());

        let dir = std::env::temp_dir().join(format!("pukey_hdr_test_{}", std::process::id()));
        let path = dir.join("base.pukey");
        let net = CpuNet::new_deterministic_for_test_with_arch(ModelArch::STUDENT_256);
        net.save_pukey(&path).expect("save base");
        let orig = fs::read(&path).expect("read base");

        for (hdr_idx, bad_val) in [(7usize, 3u32), (11usize, 17u32)] {
            let mut tampered = orig.clone();
            let field_off = 8 + 4 + hdr_idx * 4;
            tampered[field_off..field_off + 4].copy_from_slice(&bad_val.to_le_bytes());
            let payload_len = tampered.len() - 8;
            let new_csum = fnv1a64(&tampered[..payload_len]);
            tampered[payload_len..].copy_from_slice(&new_csum.to_le_bytes());
            let bad_path = dir.join(format!("bad_{hdr_idx}.pukey"));
            fs::write(&bad_path, &tampered).expect("write tampered");
            assert!(
                CpuNet::load_pukey(&bad_path).is_err(),
                "expected invalid ModelArch at header index {hdr_idx} to fail load_pukey"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scalar_and_blas_parity_both_arches() {
        let batch = 24usize;
        let (obs, mask) = make_batch_inputs(batch, 0x9e37_79b9_7f4a_7c15);

        for arch in [ModelArch::STUDENT_256, ModelArch::TEACHER_512] {
            let net = nonzero_test_net(arch, 0xfeed_cafe_0001 + arch.hidden_dim as u64);
            let mut sc = CpuScratch::new();

            let mut scalar_lp = vec![0.0f32; batch * NUM_ACTIONS];
            let mut scalar_v = vec![0.0f32; batch];
            let mut scalar_pr = vec![0.0f32; batch];
            let mut scalar_pc = vec![0.0f32; batch];
            let mut scalar_pnd = vec![0.0f32; batch];
            for i in 0..batch {
                let (v, pr, pc, pnd) = net.infer_full_one(
                    &obs[i * OBS_DIM..(i + 1) * OBS_DIM],
                    &mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    &mut scalar_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    &mut sc,
                );
                scalar_v[i] = v;
                scalar_pr[i] = pr;
                scalar_pc[i] = pc;
                scalar_pnd[i] = pnd;
            }

            let mut batch_lp = vec![0.0f32; batch * NUM_ACTIONS];
            let mut batch_v = vec![0.0f32; batch];
            let mut batch_pr = vec![0.0f32; batch];
            let mut batch_pc = vec![0.0f32; batch];
            let mut batch_pnd = vec![0.0f32; batch];
            net.infer_batch_full(
                &obs,
                &mask,
                batch,
                &mut batch_lp,
                &mut batch_v,
                &mut batch_pr,
                &mut batch_pc,
                &mut batch_pnd,
            );

            let mut seq_v = vec![0.0f32; batch];
            let mut seq_pr = vec![0.0f32; batch];
            let mut seq_pc = vec![0.0f32; batch];
            let mut seq_pnd = vec![0.0f32; batch];
            net.infer_batch_critic_seq(
                &obs,
                batch,
                &mut seq_v,
                &mut seq_pr,
                &mut seq_pc,
                &mut seq_pnd,
            );

            for i in 0..batch * NUM_ACTIONS {
                let d = (scalar_lp[i] - batch_lp[i]).abs();
                assert!(d <= 1.0e-5, "arch={arch:?} lp[{i}] diff={d}");
            }
            for i in 0..batch {
                assert!(
                    (scalar_v[i] - batch_v[i]).abs() <= 1.0e-5,
                    "arch={arch:?} v[{i}] diff={}",
                    (scalar_v[i] - batch_v[i]).abs()
                );
                assert!((scalar_pr[i] - batch_pr[i]).abs() <= 1.0e-5);
                assert!((scalar_pc[i] - batch_pc[i]).abs() <= 1.0e-5);
                assert!((scalar_pnd[i] - batch_pnd[i]).abs() <= 1.0e-5);
                assert!((scalar_v[i] - seq_v[i]).abs() <= 1.0e-5);
                assert!((scalar_pr[i] - seq_pr[i]).abs() <= 1.0e-5);
                assert!((scalar_pc[i] - seq_pc[i]).abs() <= 1.0e-5);
                assert!((scalar_pnd[i] - seq_pnd[i]).abs() <= 1.0e-5);
            }
        }
    }

    #[test]
    fn same_thread_interleaved_multi_arch_tls_safety() {
        let student = nonzero_test_net(ModelArch::STUDENT_256, 0x1111_2222_3333_4444);
        let teacher = nonzero_test_net(ModelArch::TEACHER_512, 0x5555_6666_7777_8888);
        let (obs, mask) = make_batch_inputs(8, 0xaaaa_bbbb_cccc_dddd);

        // Compute clean per-arch references using fresh local CpuScratch instances.
        let mut s_ref_sc = CpuScratch::new();
        let mut t_ref_sc = CpuScratch::new();
        let mut s_ref_lp1 = vec![0.0f32; NUM_ACTIONS];
        let mut t_ref_lp1 = vec![0.0f32; NUM_ACTIONS];
        let s_ref_c1 = student.infer_full_one(
            &obs[..OBS_DIM],
            &mask[..NUM_ACTIONS],
            &mut s_ref_lp1,
            &mut s_ref_sc,
        );
        let t_ref_c1 = teacher.infer_full_one(
            &obs[..OBS_DIM],
            &mask[..NUM_ACTIONS],
            &mut t_ref_lp1,
            &mut t_ref_sc,
        );
        let s_ref_rp = student.routing_probs_one(&obs[..OBS_DIM], &mut s_ref_sc);
        let t_ref_rp = teacher.routing_probs_one(&obs[..OBS_DIM], &mut t_ref_sc);

        let mut s_ref_lp_b = vec![0.0f32; 8 * NUM_ACTIONS];
        let mut s_ref_v_b = [0.0f32; 8];
        let mut s_ref_pr_b = [0.0f32; 8];
        let mut s_ref_pc_b = [0.0f32; 8];
        let mut s_ref_pnd_b = [0.0f32; 8];
        let mut t_ref_lp_b = vec![0.0f32; 8 * NUM_ACTIONS];
        let mut t_ref_v_b = [0.0f32; 8];
        let mut t_ref_pr_b = [0.0f32; 8];
        let mut t_ref_pc_b = [0.0f32; 8];
        let mut t_ref_pnd_b = [0.0f32; 8];
        for i in 0..8 {
            let (v, pr, pc, pnd) = student.infer_full_one(
                &obs[i * OBS_DIM..(i + 1) * OBS_DIM],
                &mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut s_ref_lp_b[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut s_ref_sc,
            );
            s_ref_v_b[i] = v;
            s_ref_pr_b[i] = pr;
            s_ref_pc_b[i] = pc;
            s_ref_pnd_b[i] = pnd;

            let (v, pr, pc, pnd) = teacher.infer_full_one(
                &obs[i * OBS_DIM..(i + 1) * OBS_DIM],
                &mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut t_ref_lp_b[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut t_ref_sc,
            );
            t_ref_v_b[i] = v;
            t_ref_pr_b[i] = pr;
            t_ref_pc_b[i] = pc;
            t_ref_pnd_b[i] = pnd;
        }

        // Interleave STUDENT_256 -> TEACHER_512 -> STUDENT_256 on ONE_SCRATCH (TLS scalar path).
        let mut lp = vec![0.0f32; NUM_ACTIONS];
        student.infer_actor_one_tls(&obs[..OBS_DIM], &mask[..NUM_ACTIONS], &mut lp);
        assert_eq!(lp, s_ref_lp1);
        teacher.infer_actor_one_tls(&obs[..OBS_DIM], &mask[..NUM_ACTIONS], &mut lp);
        assert_eq!(lp, t_ref_lp1);
        student.infer_actor_one_tls(&obs[..OBS_DIM], &mask[..NUM_ACTIONS], &mut lp);
        assert_eq!(lp, s_ref_lp1);

        // Interleave on a single shared CpuScratch (including routing_probs_one).
        let mut shared_sc = CpuScratch::new();
        assert_eq!(
            student.routing_probs_one(&obs[..OBS_DIM], &mut shared_sc),
            s_ref_rp
        );
        assert_eq!(
            teacher.routing_probs_one(&obs[..OBS_DIM], &mut shared_sc),
            t_ref_rp
        );
        assert_eq!(
            student.routing_probs_one(&obs[..OBS_DIM], &mut shared_sc),
            s_ref_rp
        );
        assert_eq!(
            teacher.infer_critic_one(&obs[..OBS_DIM], &mut shared_sc),
            t_ref_c1
        );
        assert_eq!(
            student.infer_critic_one(&obs[..OBS_DIM], &mut shared_sc),
            s_ref_c1
        );

        // Interleave STUDENT_256 (8) -> TEACHER_512 (4) -> STUDENT_256 (6) on BLAS_SCRATCH (TLS batch path).
        let mut b_lp = vec![0.0f32; 8 * NUM_ACTIONS];
        let mut b_v = vec![0.0f32; 8];
        let mut b_pr = vec![0.0f32; 8];
        let mut b_pc = vec![0.0f32; 8];
        let mut b_pnd = vec![0.0f32; 8];

        student.infer_batch_full_seq(
            &obs, &mask, 8, &mut b_lp, &mut b_v, &mut b_pr, &mut b_pc, &mut b_pnd,
        );
        for i in 0..8 * NUM_ACTIONS {
            assert!((b_lp[i] - s_ref_lp_b[i]).abs() <= 1.0e-5);
        }
        for i in 0..8 {
            assert!((b_v[i] - s_ref_v_b[i]).abs() <= 1.0e-5);
        }

        // Smaller batch on TEACHER_512 while BLAS_SCRATCH.cap == 8 exercises cap >= batch && arch != Some(arch).
        teacher.infer_batch_full_seq(
            &obs[..4 * OBS_DIM],
            &mask[..4 * NUM_ACTIONS],
            4,
            &mut b_lp[..4 * NUM_ACTIONS],
            &mut b_v[..4],
            &mut b_pr[..4],
            &mut b_pc[..4],
            &mut b_pnd[..4],
        );
        for i in 0..4 * NUM_ACTIONS {
            assert!((b_lp[i] - t_ref_lp_b[i]).abs() <= 1.0e-5);
        }
        for i in 0..4 {
            assert!((b_v[i] - t_ref_v_b[i]).abs() <= 1.0e-5);
        }

        // Switch back to STUDENT_256 with batch == 6 <= cap (8).
        student.infer_batch_full_seq(
            &obs[..6 * OBS_DIM],
            &mask[..6 * NUM_ACTIONS],
            6,
            &mut b_lp[..6 * NUM_ACTIONS],
            &mut b_v[..6],
            &mut b_pr[..6],
            &mut b_pc[..6],
            &mut b_pnd[..6],
        );
        for i in 0..6 * NUM_ACTIONS {
            assert!((b_lp[i] - s_ref_lp_b[i]).abs() <= 1.0e-5);
        }
        for i in 0..6 {
            assert!((b_v[i] - s_ref_v_b[i]).abs() <= 1.0e-5);
            assert!((b_pr[i] - s_ref_pr_b[i]).abs() <= 1.0e-5);
            assert!((b_pc[i] - s_ref_pc_b[i]).abs() <= 1.0e-5);
            assert!((b_pnd[i] - s_ref_pnd_b[i]).abs() <= 1.0e-5);
        }
    }

    #[test]
    fn pukey_bounds_oversized_and_truncated_payloads_rejected() {
        // 1. validate() rejects oversized token_ffn_dim, entity_head_hidden, critic_head_hidden.
        for bad_val in [4097, 1_000_000_000] {
            let mut a = ModelArch::STUDENT_256;
            a.token_ffn_dim = bad_val;
            assert!(a.validate().is_err());
        }
        for bad_val in [1025, 1_000_000_000] {
            let mut a = ModelArch::STUDENT_256;
            a.entity_head_hidden = bad_val;
            assert!(a.validate().is_err());
        }
        for bad_val in [2049, 1_000_000_000] {
            let mut a = ModelArch::STUDENT_256;
            a.critic_head_hidden = bad_val;
            assert!(a.validate().is_err());
        }

        // 2. Individually-bounded arch whose total parameter bytes exceed MAX_PUKEY_BYTES is rejected.
        let huge_valid_fields = ModelArch {
            hidden_dim: 2048,
            entity_dim: 512,
            attn_heads: 8,
            token_ffn_dim: 4096,
            entity_head_hidden: 1024,
            critic_head_hidden: 2048,
            moe_experts: 16,
            moe_expert_dim: 2048,
        };
        assert!(huge_valid_fields.validate().is_ok());
        assert!(huge_valid_fields.expected_pukey_bytes().is_err());

        // 3. expected_pukey_bytes matches actual saved byte count for STUDENT_256 and TEACHER_512.
        let dir = std::env::temp_dir().join(format!("pukey_bounds_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        for (tag, arch) in [
            ("student", ModelArch::STUDENT_256),
            ("teacher", ModelArch::TEACHER_512),
        ] {
            let path = dir.join(format!("{tag}.pukey"));
            let net = CpuNet::new_deterministic_for_test_with_arch(arch);
            net.save_pukey(&path).expect("save_pukey");
            let len = fs::metadata(&path).expect("metadata").len() as usize;
            assert_eq!(len, arch.expected_pukey_bytes().expect("expected bytes"));
        }

        // 4. Tampered header with 1_000_000_000 and valid checksum is rejected before allocation.
        let base_path = dir.join("student.pukey");
        let orig = fs::read(&base_path).expect("read student");
        for hdr_idx in [8usize, 9usize, 10usize] {
            let mut tampered = orig.clone();
            let field_off = 8 + 4 + hdr_idx * 4;
            tampered[field_off..field_off + 4].copy_from_slice(&1_000_000_000u32.to_le_bytes());
            let payload_len = tampered.len() - 8;
            let new_csum = fnv1a64(&tampered[..payload_len]);
            tampered[payload_len..].copy_from_slice(&new_csum.to_le_bytes());
            let bad_path = dir.join(format!("oversized_hdr_{hdr_idx}.pukey"));
            fs::write(&bad_path, &tampered).expect("write oversized hdr");
            assert!(
                CpuNet::load_pukey(&bad_path).is_err(),
                "expected oversized header field {hdr_idx} to fail"
            );
        }

        // 5. Small truncated payloads (both sub-header and checksum-valid truncated body) fail cleanly.
        let tiny_path = dir.join("tiny.pukey");
        fs::write(&tiny_path, b"PUKEYWT1short").expect("write tiny");
        assert!(CpuNet::load_pukey(&tiny_path).is_err());

        let mut trunc = orig[..128].to_vec();
        let trunc_csum = fnv1a64(&trunc[..120]);
        trunc[120..128].copy_from_slice(&trunc_csum.to_le_bytes());
        let trunc_path = dir.join("trunc_valid_csum.pukey");
        fs::write(&trunc_path, &trunc).expect("write trunc");
        assert!(CpuNet::load_pukey(&trunc_path).is_err());

        // 6. Metadata file size > MAX_PUKEY_BYTES is rejected before reading.
        let sparse_path = dir.join("too_big.pukey");
        {
            let f = fs::File::create(&sparse_path).expect("create sparse");
            f.set_len(MAX_PUKEY_BYTES + 1).expect("set_len");
        }
        assert!(CpuNet::load_pukey(&sparse_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pukey_padded_header_and_directory_rejected() {
        let dir = std::env::temp_dir().join(format!("pukey_pad_dir_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");

        // 1. Passing a directory (non-regular file) fails cleanly.
        assert!(CpuNet::load_pukey(&dir).is_err());

        let base_path = dir.join("student.pukey");
        let net = CpuNet::new_deterministic_for_test_with_arch(ModelArch::STUDENT_256);
        net.save_pukey(&base_path).expect("save student");
        let orig = fs::read(&base_path).expect("read student");

        // 2. Valid student 68-byte header padded with extra trailing bytes (both small and 512 MiB sparse)
        // is rejected cleanly after reading the header without allocating/hashing the tail.
        let mut small_padded = orig[..PUKEY_HEADER_BYTES].to_vec();
        small_padded.extend_from_slice(&[0u8; 256]);
        let small_padded_path = dir.join("small_padded_hdr.pukey");
        fs::write(&small_padded_path, &small_padded).expect("write small padded");
        assert!(CpuNet::load_pukey(&small_padded_path).is_err());

        let mut full_padded = orig.clone();
        full_padded.extend_from_slice(&[0u8; 64]);
        let full_padded_path = dir.join("full_padded.pukey");
        fs::write(&full_padded_path, &full_padded).expect("write full padded");
        assert!(CpuNet::load_pukey(&full_padded_path).is_err());

        let sparse_hdr_path = dir.join("sparse_padded_hdr.pukey");
        {
            use std::io::Write;
            let mut f = fs::File::create(&sparse_hdr_path).expect("create sparse padded");
            f.write_all(&orig[..PUKEY_HEADER_BYTES])
                .expect("write 68-byte header");
            f.set_len(MAX_PUKEY_BYTES).expect("set_len MAX_PUKEY_BYTES");
        }
        assert!(CpuNet::load_pukey(&sparse_hdr_path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_parts_validates_trunks_and_heads() {
        let a1 = ModelArch::STUDENT_256;
        let a2 = ModelArch {
            hidden_dim: 256,
            entity_dim: 128,
            attn_heads: 8,
            token_ffn_dim: 384,
            entity_head_hidden: 96,
            critic_head_hidden: 192,
            moe_experts: 8,
            moe_expert_dim: 32,
        };
        let hd = a1.hidden_dim as usize;
        let ed = a1.entity_dim as usize;
        let eh = a1.entity_head_hidden as usize;
        let ch = a1.critic_head_hidden as usize;
        let nb = NUM_VALUE_BINS as usize;

        let bad_trunks = CpuNet::from_parts(
            CpuTrunk::zeros_test(a1),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd, 12),
            LinearW::zeros(hd + ed, eh),
            LinearW::zeros(eh, 6),
            LinearW::zeros(hd, 15),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd + ed, eh),
            LinearW::zeros(eh, 1),
            CpuTrunk::zeros_test(a2),
            LinearW::zeros(hd, ch),
            LinearW::zeros(ch, nb),
            LinearW::zeros(hd, ch),
            LinearW::zeros(ch, 3),
        );
        assert!(bad_trunks.is_err());

        let bad_head = CpuNet::from_parts(
            CpuTrunk::zeros_test(a1),
            LinearW::zeros(hd, 3),
            LinearW::zeros(hd, 12),
            LinearW::zeros(hd + ed, eh),
            LinearW::zeros(eh, 6),
            LinearW::zeros(hd, 15),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd, 2),
            LinearW::zeros(hd + ed, eh),
            LinearW::zeros(eh, 1),
            CpuTrunk::zeros_test(a1),
            LinearW::zeros(hd, ch),
            LinearW::zeros(ch, nb),
            LinearW::zeros(hd, ch),
            LinearW::zeros(ch, 3),
        );
        assert!(bad_head.is_err());
    }

    #[test]
    fn from_parts_public_api_rejects_mismatched_components() {
        let pub_linear = |in_d: usize, out_d: usize| {
            LinearW::new(in_d, out_d, vec![0.0; out_d * in_d], vec![0.0; out_d]).unwrap()
        };
        let pub_ln = |dim: usize| LayerNormW::new(dim, vec![1.0; dim], vec![0.0; dim]).unwrap();
        let pub_moe = |arch: ModelArch| {
            let hd = arch.hidden_dim as usize;
            let n_exp = arch.moe_experts as usize;
            let moe_d = arch.moe_total_dim() as usize;
            CpuMoeBlock::new(
                pub_ln(hd),
                pub_linear(hd, n_exp),
                pub_linear(hd, moe_d),
                pub_linear(moe_d, hd),
                arch,
            )
            .unwrap()
        };
        let pub_trunk = |arch: ModelArch| {
            let ed = arch.entity_dim as usize;
            let ffn_d = arch.token_ffn_dim as usize;
            let hd = arch.hidden_dim as usize;
            let cat_d = arch.trunk_in_dim() as usize;
            CpuTrunk::new(
                pub_linear(GLOBAL_DIM, ed),
                pub_linear(SLOT_DIM, ed),
                pub_linear(OFFER_DIM, ed),
                pub_ln(ed),
                pub_linear(ed, 3 * ed),
                pub_linear(ed, ed),
                pub_ln(ed),
                pub_linear(ed, ffn_d),
                pub_linear(ffn_d, ed),
                pub_linear(cat_d, hd),
                pub_moe(arch),
                pub_moe(arch),
                pub_ln(hd),
                arch,
            )
            .unwrap()
        };

        let a1 = ModelArch::STUDENT_256;
        let a2 = ModelArch {
            hidden_dim: 256,
            entity_dim: 128,
            attn_heads: 8,
            token_ffn_dim: 384,
            entity_head_hidden: 96,
            critic_head_hidden: 192,
            moe_experts: 8,
            moe_expert_dim: 32,
        };

        // 1. CpuMoeBlock::new rejects incompatible layer shape.
        assert!(
            CpuMoeBlock::new(
                pub_ln(a1.hidden_dim as usize),
                pub_linear(a1.hidden_dim as usize, a2.moe_experts as usize),
                pub_linear(a1.hidden_dim as usize, a1.moe_total_dim() as usize),
                pub_linear(a1.moe_total_dim() as usize, a1.hidden_dim as usize),
                a1,
            )
            .is_err()
        );

        // 2. CpuTrunk::new rejects a MoE block with same hidden_dim but different arch.
        let ed = a1.entity_dim as usize;
        let ffn_d = a1.token_ffn_dim as usize;
        let hd = a1.hidden_dim as usize;
        let cat_d = a1.trunk_in_dim() as usize;
        assert!(
            CpuTrunk::new(
                pub_linear(GLOBAL_DIM, ed),
                pub_linear(SLOT_DIM, ed),
                pub_linear(OFFER_DIM, ed),
                pub_ln(ed),
                pub_linear(ed, 3 * ed),
                pub_linear(ed, ed),
                pub_ln(ed),
                pub_linear(ed, ffn_d),
                pub_linear(ffn_d, ed),
                pub_linear(cat_d, hd),
                pub_moe(a1),
                pub_moe(a2),
                pub_ln(hd),
                a1,
            )
            .is_err()
        );

        let eh = a1.entity_head_hidden as usize;
        let ch = a1.critic_head_hidden as usize;
        let nb = NUM_VALUE_BINS as usize;

        // 3. CpuNet::from_parts rejects mismatched trunk arches sharing hidden_dim.
        assert!(
            CpuNet::from_parts(
                pub_trunk(a1),
                pub_linear(hd, 2),
                pub_linear(hd, 12),
                pub_linear(hd + ed, eh),
                pub_linear(eh, 6),
                pub_linear(hd, 15),
                pub_linear(hd, 2),
                pub_linear(hd, 2),
                pub_linear(hd + ed, eh),
                pub_linear(eh, 1),
                pub_trunk(a2),
                pub_linear(hd, ch),
                pub_linear(ch, nb),
                pub_linear(hd, ch),
                pub_linear(ch, 3),
            )
            .is_err()
        );

        // 4. CpuNet::from_parts rejects heads incompatible with trunk arch.
        assert!(
            CpuNet::from_parts(
                pub_trunk(a1),
                pub_linear(hd, 2),
                pub_linear(hd, 12),
                pub_linear(hd + a2.entity_dim as usize, eh),
                pub_linear(eh, 6),
                pub_linear(hd, 15),
                pub_linear(hd, 2),
                pub_linear(hd, 2),
                pub_linear(hd + ed, eh),
                pub_linear(eh, 1),
                pub_trunk(a1),
                pub_linear(hd, ch),
                pub_linear(ch, nb),
                pub_linear(hd, ch),
                pub_linear(ch, 3),
            )
            .is_err()
        );

        // 5. Valid public-API assembly succeeds.
        assert!(
            CpuNet::from_parts(
                pub_trunk(a1),
                pub_linear(hd, 2),
                pub_linear(hd, 12),
                pub_linear(hd + ed, eh),
                pub_linear(eh, 6),
                pub_linear(hd, 15),
                pub_linear(hd, 2),
                pub_linear(hd, 2),
                pub_linear(hd + ed, eh),
                pub_linear(eh, 1),
                pub_trunk(a1),
                pub_linear(hd, ch),
                pub_linear(ch, nb),
                pub_linear(hd, ch),
                pub_linear(ch, 3),
            )
            .is_ok()
        );
    }

    #[test]
    fn same_hidden_dim_varying_widths_tls_safety() {
        let arch_a = ModelArch::STUDENT_256;
        let arch_b = ModelArch {
            hidden_dim: 256,
            entity_dim: 128,
            attn_heads: 8,
            token_ffn_dim: 384,
            entity_head_hidden: 96,
            critic_head_hidden: 192,
            moe_experts: 8,
            moe_expert_dim: 32,
        };
        assert_eq!(arch_a.hidden_dim, arch_b.hidden_dim);

        let net_a = nonzero_test_net(arch_a, 0x1010_2020_3030_4040);
        let net_b = nonzero_test_net(arch_b, 0x5050_6060_7070_8080);
        let (obs, mask) = make_batch_inputs(8, 0x9999_8888_7777_6666);

        let mut sc_a = CpuScratch::new();
        let mut sc_b = CpuScratch::new();
        let mut ref_a_lp = vec![0.0f32; 8 * NUM_ACTIONS];
        let mut ref_a_v = [0.0f32; 8];
        let mut ref_a_pr = [0.0f32; 8];
        let mut ref_a_pc = [0.0f32; 8];
        let mut ref_a_pnd = [0.0f32; 8];
        let mut ref_b_lp = vec![0.0f32; 8 * NUM_ACTIONS];
        let mut ref_b_v = [0.0f32; 8];
        let mut ref_b_pr = [0.0f32; 8];
        let mut ref_b_pc = [0.0f32; 8];
        let mut ref_b_pnd = [0.0f32; 8];

        for i in 0..8 {
            let (v, pr, pc, pnd) = net_a.infer_full_one(
                &obs[i * OBS_DIM..(i + 1) * OBS_DIM],
                &mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut ref_a_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut sc_a,
            );
            ref_a_v[i] = v;
            ref_a_pr[i] = pr;
            ref_a_pc[i] = pc;
            ref_a_pnd[i] = pnd;

            let (v, pr, pc, pnd) = net_b.infer_full_one(
                &obs[i * OBS_DIM..(i + 1) * OBS_DIM],
                &mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut ref_b_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                &mut sc_b,
            );
            ref_b_v[i] = v;
            ref_b_pr[i] = pr;
            ref_b_pc[i] = pc;
            ref_b_pnd[i] = pnd;
        }
        let ref_a_rp = net_a.routing_probs_one(&obs[..OBS_DIM], &mut sc_a);
        let ref_b_rp = net_b.routing_probs_one(&obs[..OBS_DIM], &mut sc_b);
        assert!(
            ref_a_rp
                .iter()
                .all(|v| v.len() == arch_a.moe_experts as usize)
        );
        assert!(
            ref_b_rp
                .iter()
                .all(|v| v.len() == arch_b.moe_experts as usize)
        );

        // Interleave on ONE_SCRATCH (TLS scalar path) and shared CpuScratch.
        let mut lp1 = vec![0.0f32; NUM_ACTIONS];
        net_a.infer_actor_one_tls(&obs[..OBS_DIM], &mask[..NUM_ACTIONS], &mut lp1);
        assert_eq!(lp1, ref_a_lp[..NUM_ACTIONS]);
        net_b.infer_actor_one_tls(&obs[..OBS_DIM], &mask[..NUM_ACTIONS], &mut lp1);
        assert_eq!(lp1, ref_b_lp[..NUM_ACTIONS]);
        net_a.infer_actor_one_tls(&obs[..OBS_DIM], &mask[..NUM_ACTIONS], &mut lp1);
        assert_eq!(lp1, ref_a_lp[..NUM_ACTIONS]);

        let mut shared_sc = CpuScratch::new();
        assert_eq!(
            net_b.routing_probs_one(&obs[..OBS_DIM], &mut shared_sc),
            ref_b_rp
        );
        assert_eq!(
            net_a.routing_probs_one(&obs[..OBS_DIM], &mut shared_sc),
            ref_a_rp
        );
        assert_eq!(
            net_b.infer_critic_one(&obs[..OBS_DIM], &mut shared_sc),
            (ref_b_v[0], ref_b_pr[0], ref_b_pc[0], ref_b_pnd[0])
        );
        assert_eq!(
            net_a.infer_critic_one(&obs[..OBS_DIM], &mut shared_sc),
            (ref_a_v[0], ref_a_pr[0], ref_a_pc[0], ref_a_pnd[0])
        );

        // Interleave on BLAS_SCRATCH with shrinking batch sizes: A(8) -> B(5) -> A(3) -> B(7) -> A(2).
        struct BatchRef<'a> {
            net: &'a CpuNet,
            bs: usize,
            lp: &'a [f32],
            v: &'a [f32],
            pr: &'a [f32],
            pc: &'a [f32],
            pnd: &'a [f32],
        }

        let mut b_lp = vec![0.0f32; 8 * NUM_ACTIONS];
        let mut b_v = [0.0f32; 8];
        let mut b_pr = [0.0f32; 8];
        let mut b_pc = [0.0f32; 8];
        let mut b_pnd = [0.0f32; 8];

        let steps = [
            BatchRef {
                net: &net_a,
                bs: 8,
                lp: &ref_a_lp,
                v: &ref_a_v,
                pr: &ref_a_pr,
                pc: &ref_a_pc,
                pnd: &ref_a_pnd,
            },
            BatchRef {
                net: &net_b,
                bs: 5,
                lp: &ref_b_lp,
                v: &ref_b_v,
                pr: &ref_b_pr,
                pc: &ref_b_pc,
                pnd: &ref_b_pnd,
            },
            BatchRef {
                net: &net_a,
                bs: 3,
                lp: &ref_a_lp,
                v: &ref_a_v,
                pr: &ref_a_pr,
                pc: &ref_a_pc,
                pnd: &ref_a_pnd,
            },
            BatchRef {
                net: &net_b,
                bs: 7,
                lp: &ref_b_lp,
                v: &ref_b_v,
                pr: &ref_b_pr,
                pc: &ref_b_pc,
                pnd: &ref_b_pnd,
            },
            BatchRef {
                net: &net_a,
                bs: 2,
                lp: &ref_a_lp,
                v: &ref_a_v,
                pr: &ref_a_pr,
                pc: &ref_a_pc,
                pnd: &ref_a_pnd,
            },
        ];
        for s in steps {
            s.net.infer_batch_full_seq(
                &obs[..s.bs * OBS_DIM],
                &mask[..s.bs * NUM_ACTIONS],
                s.bs,
                &mut b_lp[..s.bs * NUM_ACTIONS],
                &mut b_v[..s.bs],
                &mut b_pr[..s.bs],
                &mut b_pc[..s.bs],
                &mut b_pnd[..s.bs],
            );
            for i in 0..s.bs * NUM_ACTIONS {
                assert!((b_lp[i] - s.lp[i]).abs() <= 1.0e-5);
            }
            for i in 0..s.bs {
                assert!(
                    (b_v[i] - s.v[i]).abs() <= 5.0e-5,
                    "bs={} i={} b_v={} s_v={} diff={}",
                    s.bs,
                    i,
                    b_v[i],
                    s.v[i],
                    (b_v[i] - s.v[i]).abs()
                );
                assert!((b_pr[i] - s.pr[i]).abs() <= 1.0e-5);
                assert!((b_pc[i] - s.pc[i]).abs() <= 1.0e-5);
                assert!((b_pnd[i] - s.pnd[i]).abs() <= 1.0e-5);
            }
        }
    }
}
