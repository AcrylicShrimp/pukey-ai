use anyhow::{Result, bail};
use pukey_blas::{sgemm_nt, sgemm_nt_add};
use pukey_sim::data::NUM_ACTIVE_TRICKS;
use pukey_sim::{
    COND_DIM, COND_INDICES, FAM_RULE_DIM, FAM_RULE_PRESENT_OFFSET, FAM_RULES_OFFSET, NUM_ACTIONS,
    NUM_TOKENS, OBS_DIM, OFFER_DIM, OFFER_FOURIER_INDICES, OFFER_PRESENT_OFFSET, OFFERS_OFFSET,
    SLOT_DIM, SLOT_FOURIER_INDICES, SLOT_INTACT_OFFSET, SLOTS_OFFSET, STATUS_DIM,
    STATUS_FOURIER_INDICES, TRICK_DIM, TRICK_PRESENT_OFFSET, TRICKS_OFFSET,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::f32::consts::TAU;
use std::fs;
use std::io::Read;
use std::path::Path;

use crate::{
    BIN_WIDTH, COND_EMB_DIM, MAX_PUKEY_BYTES, ModelArch, NUM_TOKEN_TYPES, NUM_VALUE_BINS,
    TARGETED_FAM_TO_UNIQUE, TARGETED_UNIQUE_TRICKS, VALUE_MIN,
};

const PUK_MAGIC: &[u8; 8] = b"PUKEYWT2";
const PUK_VERSION: u32 = 2;
const PUKEY_HEADER_BYTES: usize = 8 + 4 + 15 * 4;

const NEG_MASK_F32: f32 = -1.0e9;
const MIN_PAR_CHUNK: usize = 16;
const SEQ_BLAS_TILE: usize = 256;

const TOK_TYPE_STATUS: usize = 0;
const TOK_TYPE_SLOT: usize = 1;
const TOK_TYPE_OFFER: usize = 2;
const TOK_TYPE_TRICK: usize = 3;
const TOK_TYPE_FAM_RULE: usize = 4;

const TOK_SLOTS_START: usize = 1;
const TOK_OFFERS_START: usize = 4;
const TOK_TRICKS_START: usize = 7;
const TOK_FAM_RULES_START: usize = 17;
const TOK_PENDING_FAM: usize = 18;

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
pub struct MatrixW {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl MatrixW {
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != rows.saturating_mul(cols) {
            bail!(
                "MatrixW len mismatch: got {}, expected {rows}x{cols}",
                data.len()
            );
        }
        Ok(Self { rows, cols, data })
    }

    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpuTransformerBlock {
    arch: ModelArch,
    ada_proj: LinearW,
    attn_qkv: LinearW,
    attn_out: LinearW,
    ffn_w12: LinearW,
    ffn_w3: LinearW,
}

impl CpuTransformerBlock {
    pub fn new(
        ada_proj: LinearW,
        attn_qkv: LinearW,
        attn_out: LinearW,
        ffn_w12: LinearW,
        ffn_w3: LinearW,
        arch: ModelArch,
    ) -> Result<Self> {
        arch.validate()?;
        let d = arch.d_model as usize;
        let ffn_d = arch.ffn_dim as usize;
        let ce = COND_EMB_DIM as usize;
        let check = |l: &LinearW, i: usize, o: usize, name: &str| -> Result<()> {
            if l.in_dim != i || l.out_dim != o {
                bail!(
                    "CpuTransformerBlock {name} shape mismatch: got {}x{}, expected {o}x{i}",
                    l.out_dim,
                    l.in_dim
                );
            }
            Ok(())
        };
        check(&ada_proj, ce, 6 * d, "ada_proj")?;
        check(&attn_qkv, d, 3 * d, "attn_qkv")?;
        check(&attn_out, d, d, "attn_out")?;
        check(&ffn_w12, d, 2 * ffn_d, "ffn_w12")?;
        check(&ffn_w3, ffn_d, d, "ffn_w3")?;
        Ok(Self {
            arch,
            ada_proj,
            attn_qkv,
            attn_out,
            ffn_w12,
            ffn_w3,
        })
    }

    fn zeros(arch: ModelArch) -> Self {
        let d = arch.d_model as usize;
        let ffn_d = arch.ffn_dim as usize;
        let ce = COND_EMB_DIM as usize;
        Self {
            arch,
            ada_proj: LinearW::zeros(ce, 6 * d),
            attn_qkv: LinearW::zeros(d, 3 * d),
            attn_out: LinearW::zeros(d, d),
            ffn_w12: LinearW::zeros(d, 2 * ffn_d),
            ffn_w3: LinearW::zeros(ffn_d, d),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CpuEntityTrunk {
    arch: ModelArch,
    status_freqs: MatrixW,
    status_enc: LinearW,
    slot_freqs: MatrixW,
    slot_enc: LinearW,
    offer_freqs: MatrixW,
    offer_enc: LinearW,
    trick_enc: LinearW,
    trick_id_emb: MatrixW,
    fam_rule_enc: LinearW,
    type_emb: MatrixW,
    cond_fc1: LinearW,
    cond_fc2: LinearW,
    layers: Vec<CpuTransformerBlock>,
    final_ln: LayerNormW,
}

impl CpuEntityTrunk {
    #[inline]
    pub const fn arch(&self) -> ModelArch {
        self.arch
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        status_freqs: MatrixW,
        status_enc: LinearW,
        slot_freqs: MatrixW,
        slot_enc: LinearW,
        offer_freqs: MatrixW,
        offer_enc: LinearW,
        trick_enc: LinearW,
        trick_id_emb: MatrixW,
        fam_rule_enc: LinearW,
        type_emb: MatrixW,
        cond_fc1: LinearW,
        cond_fc2: LinearW,
        layers: Vec<CpuTransformerBlock>,
        final_ln: LayerNormW,
        arch: ModelArch,
    ) -> Result<Self> {
        arch.validate()?;
        let d = arch.d_model as usize;
        let k = arch.fourier_freqs as usize;
        let ce = COND_EMB_DIM as usize;
        let nl = arch.num_layers as usize;

        let check_mat = |m: &MatrixW, r: usize, c: usize, name: &str| -> Result<()> {
            if m.rows != r || m.cols != c {
                bail!(
                    "CpuEntityTrunk {name} shape mismatch: got {}x{}, expected {r}x{c}",
                    m.rows,
                    m.cols
                );
            }
            Ok(())
        };
        let check_lin = |l: &LinearW, i: usize, o: usize, name: &str| -> Result<()> {
            if l.in_dim != i || l.out_dim != o {
                bail!(
                    "CpuEntityTrunk {name} shape mismatch: got {}x{}, expected {o}x{i}",
                    l.out_dim,
                    l.in_dim
                );
            }
            Ok(())
        };

        check_mat(
            &status_freqs,
            STATUS_FOURIER_INDICES.len(),
            k,
            "status_freqs",
        )?;
        check_lin(
            &status_enc,
            arch.status_enc_in_dim() as usize,
            d,
            "status_enc",
        )?;
        check_mat(&slot_freqs, SLOT_FOURIER_INDICES.len(), k, "slot_freqs")?;
        check_lin(&slot_enc, arch.slot_enc_in_dim() as usize, d, "slot_enc")?;
        check_mat(&offer_freqs, OFFER_FOURIER_INDICES.len(), k, "offer_freqs")?;
        check_lin(&offer_enc, arch.offer_enc_in_dim() as usize, d, "offer_enc")?;
        check_lin(&trick_enc, TRICK_DIM, d, "trick_enc")?;
        check_mat(&trick_id_emb, NUM_ACTIVE_TRICKS, d, "trick_id_emb")?;
        check_lin(&fam_rule_enc, FAM_RULE_DIM, d, "fam_rule_enc")?;
        check_mat(&type_emb, NUM_TOKEN_TYPES, d, "type_emb")?;
        check_lin(&cond_fc1, COND_DIM, ce, "cond_fc1")?;
        check_lin(&cond_fc2, ce, ce, "cond_fc2")?;
        if layers.len() != nl {
            bail!(
                "CpuEntityTrunk layers len mismatch: got {}, expected {nl}",
                layers.len()
            );
        }
        for (idx, blk) in layers.iter().enumerate() {
            if blk.arch != arch {
                bail!("CpuEntityTrunk layer {idx} arch mismatch");
            }
        }
        if final_ln.dim != d {
            bail!(
                "CpuEntityTrunk final_ln dim mismatch: got {}, expected {d}",
                final_ln.dim
            );
        }

        Ok(Self {
            arch,
            status_freqs,
            status_enc,
            slot_freqs,
            slot_enc,
            offer_freqs,
            offer_enc,
            trick_enc,
            trick_id_emb,
            fam_rule_enc,
            type_emb,
            cond_fc1,
            cond_fc2,
            layers,
            final_ln,
        })
    }

    fn zeros(arch: ModelArch) -> Self {
        let d = arch.d_model as usize;
        let k = arch.fourier_freqs as usize;
        let ce = COND_EMB_DIM as usize;
        let layers = (0..arch.num_layers as usize)
            .map(|_| CpuTransformerBlock::zeros(arch))
            .collect();
        Self {
            arch,
            status_freqs: MatrixW::zeros(STATUS_FOURIER_INDICES.len(), k),
            status_enc: LinearW::zeros(arch.status_enc_in_dim() as usize, d),
            slot_freqs: MatrixW::zeros(SLOT_FOURIER_INDICES.len(), k),
            slot_enc: LinearW::zeros(arch.slot_enc_in_dim() as usize, d),
            offer_freqs: MatrixW::zeros(OFFER_FOURIER_INDICES.len(), k),
            offer_enc: LinearW::zeros(arch.offer_enc_in_dim() as usize, d),
            trick_enc: LinearW::zeros(TRICK_DIM, d),
            trick_id_emb: MatrixW::zeros(NUM_ACTIVE_TRICKS, d),
            fam_rule_enc: LinearW::zeros(FAM_RULE_DIM, d),
            type_emb: MatrixW::zeros(NUM_TOKEN_TYPES, d),
            cond_fc1: LinearW::zeros(COND_DIM, ce),
            cond_fc2: LinearW::zeros(ce, ce),
            layers,
            final_ln: LayerNormW::ones(d),
        }
    }

    fn forward_one(&self, obs: &[f32], scratch: &mut CpuScratch) {
        scratch.ensure_arch(self.arch);
        let d = self.arch.d_model as usize;
        let ffn_d = self.arch.ffn_dim as usize;
        let n_heads = self.arch.attn_heads as usize;
        let head_dim = self.arch.head_dim() as usize;

        scratch.tokens.fill(0.0);
        scratch.tok_valid.fill(false);

        let mut active_indices = [0usize; NUM_TOKENS];
        let mut active_len = 0usize;

        // 0. Status token (always active)
        let status = &obs[..STATUS_DIM];
        append_fourier(
            status,
            &STATUS_FOURIER_INDICES,
            &self.status_freqs,
            &mut scratch.status_enc_in,
        );
        matvec_bias(
            &self.status_enc,
            &scratch.status_enc_in,
            &mut scratch.tokens[..d],
        );
        add_inplace(
            &mut scratch.tokens[..d],
            &self.type_emb.data[TOK_TYPE_STATUS * d..(TOK_TYPE_STATUS + 1) * d],
        );
        scratch.tok_valid[0] = true;
        active_indices[active_len] = 0;
        active_len += 1;

        // 1..=3. Glass Slot tokens
        for s in 0..3 {
            let start = SLOTS_OFFSET + s * SLOT_DIM;
            let sl = &obs[start..start + SLOT_DIM];
            if sl[SLOT_INTACT_OFFSET] > 0.5 {
                let lid = TOK_SLOTS_START + s;
                append_fourier(
                    sl,
                    &SLOT_FOURIER_INDICES,
                    &self.slot_freqs,
                    &mut scratch.slot_enc_in,
                );
                let dst = &mut scratch.tokens[lid * d..(lid + 1) * d];
                matvec_bias(&self.slot_enc, &scratch.slot_enc_in, dst);
                add_inplace(
                    dst,
                    &self.type_emb.data[TOK_TYPE_SLOT * d..(TOK_TYPE_SLOT + 1) * d],
                );
                scratch.tok_valid[lid] = true;
                active_indices[active_len] = lid;
                active_len += 1;
            }
        }

        // 4..=6. Shop Offer tokens
        for k in 0..3 {
            let start = OFFERS_OFFSET + k * OFFER_DIM;
            let of = &obs[start..start + OFFER_DIM];
            if of[OFFER_PRESENT_OFFSET] > 0.5 {
                let lid = TOK_OFFERS_START + k;
                append_fourier(
                    of,
                    &OFFER_FOURIER_INDICES,
                    &self.offer_freqs,
                    &mut scratch.offer_enc_in,
                );
                let dst = &mut scratch.tokens[lid * d..(lid + 1) * d];
                matvec_bias(&self.offer_enc, &scratch.offer_enc_in, dst);
                add_inplace(
                    dst,
                    &self.type_emb.data[TOK_TYPE_OFFER * d..(TOK_TYPE_OFFER + 1) * d],
                );
                scratch.tok_valid[lid] = true;
                active_indices[active_len] = lid;
                active_len += 1;
            }
        }

        // 7..=16. Trick tokens
        for t in 0..NUM_ACTIVE_TRICKS {
            let start = TRICKS_OFFSET + t * TRICK_DIM;
            let tr = &obs[start..start + TRICK_DIM];
            if tr[TRICK_PRESENT_OFFSET] > 0.5 {
                let lid = TOK_TRICKS_START + t;
                let dst = &mut scratch.tokens[lid * d..(lid + 1) * d];
                matvec_bias(&self.trick_enc, tr, dst);
                add_inplace(dst, &self.trick_id_emb.data[t * d..(t + 1) * d]);
                add_inplace(
                    dst,
                    &self.type_emb.data[TOK_TYPE_TRICK * d..(TOK_TYPE_TRICK + 1) * d],
                );
                scratch.tok_valid[lid] = true;
                active_indices[active_len] = lid;
                active_len += 1;
            }
        }

        // 17..=18. FamRule tokens
        for r in 0..2 {
            let start = FAM_RULES_OFFSET + r * FAM_RULE_DIM;
            let fr = &obs[start..start + FAM_RULE_DIM];
            if fr[FAM_RULE_PRESENT_OFFSET] > 0.5 {
                let lid = TOK_FAM_RULES_START + r;
                let dst = &mut scratch.tokens[lid * d..(lid + 1) * d];
                matvec_bias(&self.fam_rule_enc, fr, dst);
                add_inplace(
                    dst,
                    &self.type_emb.data[TOK_TYPE_FAM_RULE * d..(TOK_TYPE_FAM_RULE + 1) * d],
                );
                scratch.tok_valid[lid] = true;
                active_indices[active_len] = lid;
                active_len += 1;
            }
        }

        // AdaLN conditioning embedding
        let mut cond = [0.0f32; COND_DIM];
        for (dst, &idx) in cond.iter_mut().zip(COND_INDICES.iter()) {
            *dst = status[idx];
        }
        matvec_bias(&self.cond_fc1, &cond, &mut scratch.cond_h);
        silu_inplace(&mut scratch.cond_h);
        matvec_bias(&self.cond_fc2, &scratch.cond_h, &mut scratch.cond_emb);
        silu_inplace(&mut scratch.cond_emb);

        // Transformer blocks over active tokens only
        for blk in &self.layers {
            matvec_bias(&blk.ada_proj, &scratch.cond_emb, &mut scratch.ada_mods);
            let shift_a = &scratch.ada_mods[0..d];
            let scale_a = &scratch.ada_mods[d..2 * d];
            let gate_a = &scratch.ada_mods[2 * d..3 * d];
            let shift_f = &scratch.ada_mods[3 * d..4 * d];
            let scale_f = &scratch.ada_mods[4 * d..5 * d];
            let gate_f = &scratch.ada_mods[5 * d..6 * d];

            for (a, &lid) in active_indices[..active_len].iter().enumerate() {
                layer_norm_ada_into(
                    &scratch.tokens[lid * d..(lid + 1) * d],
                    shift_a,
                    scale_a,
                    &mut scratch.tok_d,
                );
                matvec_bias(
                    &blk.attn_qkv,
                    &scratch.tok_d,
                    &mut scratch.qkv[a * 3 * d..(a + 1) * 3 * d],
                );
            }

            attention_active_tokens(
                active_len,
                d,
                n_heads,
                head_dim,
                &scratch.qkv,
                &mut scratch.attn_ctx,
            );

            for (a, &lid) in active_indices[..active_len].iter().enumerate() {
                matvec_bias(
                    &blk.attn_out,
                    &scratch.attn_ctx[a * d..(a + 1) * d],
                    &mut scratch.tok_d,
                );
                let tok = &mut scratch.tokens[lid * d..(lid + 1) * d];
                for ((dst, &g), &v) in tok.iter_mut().zip(gate_a.iter()).zip(scratch.tok_d.iter()) {
                    *dst += g * v;
                }

                layer_norm_ada_into(tok, shift_f, scale_f, &mut scratch.tok_d);
                matvec_bias(&blk.ffn_w12, &scratch.tok_d, &mut scratch.ffn_gu);
                for j in 0..ffn_d {
                    let gv = scratch.ffn_gu[j];
                    let uv = scratch.ffn_gu[ffn_d + j];
                    scratch.ffn_act[j] = (gv / (1.0f32 + fast_exp_f32(-gv))) * uv;
                }
                matvec_bias(&blk.ffn_w3, &scratch.ffn_act, &mut scratch.tok_d);
                for ((dst, &g), &v) in tok.iter_mut().zip(gate_f.iter()).zip(scratch.tok_d.iter()) {
                    *dst += g * v;
                }
            }
        }

        // Final LayerNorm on active tokens only; inactive stay zero.
        for &lid in &active_indices[..active_len] {
            layer_norm_into(
                &scratch.tokens[lid * d..(lid + 1) * d],
                &self.final_ln,
                &mut scratch.tok_d,
            );
            scratch.tokens[lid * d..(lid + 1) * d].copy_from_slice(&scratch.tok_d);
        }
    }

    fn forward_batch_blas(
        &self,
        obs_flat: &[f32],
        batch: usize,
        only_status_final_ln: bool,
        bs: &mut BlasBatchScratch,
    ) {
        let d = self.arch.d_model as usize;
        let ffn_d = self.arch.ffn_dim as usize;
        let n_heads = self.arch.attn_heads as usize;
        let head_dim = self.arch.head_dim() as usize;
        let ce = COND_EMB_DIM as usize;
        let status_in_d = self.arch.status_enc_in_dim() as usize;
        let slot_in_d = self.arch.slot_enc_in_dim() as usize;
        let offer_in_d = self.arch.offer_enc_in_dim() as usize;

        bs.ensure_capacity(batch, self.arch);

        // 1. Pack active tokens per sample contiguously so attention runs directly in-place.
        bs.slot_in.clear();
        bs.offer_in.clear();
        bs.trick_in.clear();
        bs.trick_ids.clear();
        bs.fam_in.clear();
        bs.tok_sample.clear();

        let mut n_toks = 0usize;
        let mut n_slots = 0usize;
        let mut n_offers = 0usize;
        let mut n_tricks = 0usize;
        let mut n_fams = 0usize;

        for i in 0..batch {
            let base = i * OBS_DIM;
            let status = &obs_flat[base..base + STATUS_DIM];
            append_fourier(
                status,
                &STATUS_FOURIER_INDICES,
                &self.status_freqs,
                &mut bs.status_in[i * status_in_d..(i + 1) * status_in_d],
            );
            let c_dst = &mut bs.cond_in[i * COND_DIM..(i + 1) * COND_DIM];
            for (dst, &idx) in c_dst.iter_mut().zip(COND_INDICES.iter()) {
                *dst = status[idx];
            }

            bs.tok_map[i].fill(usize::MAX);
            bs.tok_offset[i] = n_toks;
            let mut len = 0usize;

            bs.tok_map[i][0] = n_toks;
            bs.tok_sample.push(i);
            n_toks += 1;
            len += 1;

            for s in 0..3 {
                let sb = base + SLOTS_OFFSET + s * SLOT_DIM;
                let sl = &obs_flat[sb..sb + SLOT_DIM];
                if sl[SLOT_INTACT_OFFSET] > 0.5 {
                    let old_len = bs.slot_in.len();
                    bs.slot_in.resize(old_len + slot_in_d, 0.0);
                    append_fourier(
                        sl,
                        &SLOT_FOURIER_INDICES,
                        &self.slot_freqs,
                        &mut bs.slot_in[old_len..],
                    );
                    bs.tok_map[i][TOK_SLOTS_START + s] = n_toks;
                    bs.tok_sample.push(i);
                    n_toks += 1;
                    n_slots += 1;
                    len += 1;
                }
            }

            for k in 0..3 {
                let ob = base + OFFERS_OFFSET + k * OFFER_DIM;
                let of = &obs_flat[ob..ob + OFFER_DIM];
                if of[OFFER_PRESENT_OFFSET] > 0.5 {
                    let old_len = bs.offer_in.len();
                    bs.offer_in.resize(old_len + offer_in_d, 0.0);
                    append_fourier(
                        of,
                        &OFFER_FOURIER_INDICES,
                        &self.offer_freqs,
                        &mut bs.offer_in[old_len..],
                    );
                    bs.tok_map[i][TOK_OFFERS_START + k] = n_toks;
                    bs.tok_sample.push(i);
                    n_toks += 1;
                    n_offers += 1;
                    len += 1;
                }
            }

            for t in 0..NUM_ACTIVE_TRICKS {
                let tb = base + TRICKS_OFFSET + t * TRICK_DIM;
                let tr = &obs_flat[tb..tb + TRICK_DIM];
                if tr[TRICK_PRESENT_OFFSET] > 0.5 {
                    bs.trick_in.extend_from_slice(tr);
                    bs.trick_ids.push(t);
                    bs.tok_map[i][TOK_TRICKS_START + t] = n_toks;
                    bs.tok_sample.push(i);
                    n_toks += 1;
                    n_tricks += 1;
                    len += 1;
                }
            }

            for r in 0..2 {
                let fb = base + FAM_RULES_OFFSET + r * FAM_RULE_DIM;
                let fr = &obs_flat[fb..fb + FAM_RULE_DIM];
                if fr[FAM_RULE_PRESENT_OFFSET] > 0.5 {
                    bs.fam_in.extend_from_slice(fr);
                    bs.tok_map[i][TOK_FAM_RULES_START + r] = n_toks;
                    bs.tok_sample.push(i);
                    n_toks += 1;
                    n_fams += 1;
                    len += 1;
                }
            }

            bs.tok_len[i] = len;
        }

        // 2. Project active tokens via BLAS GEMMs and scatter with type + trick_id embeddings.
        linear_blas(
            &self.status_enc,
            &bs.status_in[..batch * status_in_d],
            batch,
            &mut bs.tok_status[..batch * d],
        );
        if n_slots > 0 {
            linear_blas(
                &self.slot_enc,
                &bs.slot_in[..n_slots * slot_in_d],
                n_slots,
                &mut bs.tok_slot[..n_slots * d],
            );
        }
        if n_offers > 0 {
            linear_blas(
                &self.offer_enc,
                &bs.offer_in[..n_offers * offer_in_d],
                n_offers,
                &mut bs.tok_offer[..n_offers * d],
            );
        }
        if n_tricks > 0 {
            linear_blas(
                &self.trick_enc,
                &bs.trick_in[..n_tricks * TRICK_DIM],
                n_tricks,
                &mut bs.tok_trick[..n_tricks * d],
            );
        }
        if n_fams > 0 {
            linear_blas(
                &self.fam_rule_enc,
                &bs.fam_in[..n_fams * FAM_RULE_DIM],
                n_fams,
                &mut bs.tok_fam[..n_fams * d],
            );
        }

        let mut s_cur = 0usize;
        let mut o_cur = 0usize;
        let mut t_cur = 0usize;
        let mut f_cur = 0usize;
        let te_status = &self.type_emb.data[TOK_TYPE_STATUS * d..(TOK_TYPE_STATUS + 1) * d];
        let te_slot = &self.type_emb.data[TOK_TYPE_SLOT * d..(TOK_TYPE_SLOT + 1) * d];
        let te_offer = &self.type_emb.data[TOK_TYPE_OFFER * d..(TOK_TYPE_OFFER + 1) * d];
        let te_trick = &self.type_emb.data[TOK_TYPE_TRICK * d..(TOK_TYPE_TRICK + 1) * d];
        let te_fam = &self.type_emb.data[TOK_TYPE_FAM_RULE * d..(TOK_TYPE_FAM_RULE + 1) * d];

        for i in 0..batch {
            let map = &bs.tok_map[i];
            let dst = &mut bs.all_toks[map[0] * d..(map[0] + 1) * d];
            dst.copy_from_slice(&bs.tok_status[i * d..(i + 1) * d]);
            add_inplace(dst, te_status);

            for s in 0..3 {
                let tid = map[TOK_SLOTS_START + s];
                if tid != usize::MAX {
                    let dst = &mut bs.all_toks[tid * d..(tid + 1) * d];
                    dst.copy_from_slice(&bs.tok_slot[s_cur * d..(s_cur + 1) * d]);
                    add_inplace(dst, te_slot);
                    s_cur += 1;
                }
            }
            for k in 0..3 {
                let tid = map[TOK_OFFERS_START + k];
                if tid != usize::MAX {
                    let dst = &mut bs.all_toks[tid * d..(tid + 1) * d];
                    dst.copy_from_slice(&bs.tok_offer[o_cur * d..(o_cur + 1) * d]);
                    add_inplace(dst, te_offer);
                    o_cur += 1;
                }
            }
            for t in 0..NUM_ACTIVE_TRICKS {
                let tid = map[TOK_TRICKS_START + t];
                if tid != usize::MAX {
                    let dst = &mut bs.all_toks[tid * d..(tid + 1) * d];
                    dst.copy_from_slice(&bs.tok_trick[t_cur * d..(t_cur + 1) * d]);
                    add_inplace(dst, &self.trick_id_emb.data[t * d..(t + 1) * d]);
                    add_inplace(dst, te_trick);
                    t_cur += 1;
                }
            }
            for r in 0..2 {
                let tid = map[TOK_FAM_RULES_START + r];
                if tid != usize::MAX {
                    let dst = &mut bs.all_toks[tid * d..(tid + 1) * d];
                    dst.copy_from_slice(&bs.tok_fam[f_cur * d..(f_cur + 1) * d]);
                    add_inplace(dst, te_fam);
                    f_cur += 1;
                }
            }
        }

        // 3. Conditioning MLP `[batch, COND_DIM] -> [batch, COND_EMB_DIM]`
        linear_blas(
            &self.cond_fc1,
            &bs.cond_in[..batch * COND_DIM],
            batch,
            &mut bs.cond_h[..batch * ce],
        );
        silu_inplace(&mut bs.cond_h[..batch * ce]);
        linear_blas(
            &self.cond_fc2,
            &bs.cond_h[..batch * ce],
            batch,
            &mut bs.cond_emb[..batch * ce],
        );
        silu_inplace(&mut bs.cond_emb[..batch * ce]);

        // 4. AdaLN-Zero Transformer layers
        for blk in &self.layers {
            linear_blas(
                &blk.ada_proj,
                &bs.cond_emb[..batch * ce],
                batch,
                &mut bs.ada_mods[..batch * 6 * d],
            );

            for tid in 0..n_toks {
                let si = bs.tok_sample[tid];
                let mods = &bs.ada_mods[si * 6 * d..(si + 1) * 6 * d];
                layer_norm_ada_into(
                    &bs.all_toks[tid * d..(tid + 1) * d],
                    &mods[0..d],
                    &mods[d..2 * d],
                    &mut bs.all_norm[tid * d..(tid + 1) * d],
                );
            }
            linear_blas(
                &blk.attn_qkv,
                &bs.all_norm[..n_toks * d],
                n_toks,
                &mut bs.all_qkv[..n_toks * 3 * d],
            );
            for i in 0..batch {
                let off = bs.tok_offset[i];
                let len = bs.tok_len[i];
                attention_active_tokens(
                    len,
                    d,
                    n_heads,
                    head_dim,
                    &bs.all_qkv[off * 3 * d..(off + len) * 3 * d],
                    &mut bs.all_ctx[off * d..(off + len) * d],
                );
            }
            linear_blas(
                &blk.attn_out,
                &bs.all_ctx[..n_toks * d],
                n_toks,
                &mut bs.all_proj[..n_toks * d],
            );
            for tid in 0..n_toks {
                let si = bs.tok_sample[tid];
                let mods = &bs.ada_mods[si * 6 * d..(si + 1) * 6 * d];
                let gate_a = &mods[2 * d..3 * d];
                let tok = &mut bs.all_toks[tid * d..(tid + 1) * d];
                let proj = &bs.all_proj[tid * d..(tid + 1) * d];
                for ((dst, &g), &v) in tok.iter_mut().zip(gate_a.iter()).zip(proj.iter()) {
                    *dst += g * v;
                }
                layer_norm_ada_into(
                    tok,
                    &mods[3 * d..4 * d],
                    &mods[4 * d..5 * d],
                    &mut bs.all_norm[tid * d..(tid + 1) * d],
                );
            }
            linear_blas(
                &blk.ffn_w12,
                &bs.all_norm[..n_toks * d],
                n_toks,
                &mut bs.all_ffn_gu[..n_toks * 2 * ffn_d],
            );
            for tid in 0..n_toks {
                let gu = &bs.all_ffn_gu[tid * 2 * ffn_d..(tid + 1) * 2 * ffn_d];
                let act = &mut bs.all_ffn_act[tid * ffn_d..(tid + 1) * ffn_d];
                for j in 0..ffn_d {
                    let gv = gu[j];
                    let uv = gu[ffn_d + j];
                    act[j] = (gv / (1.0f32 + fast_exp_f32(-gv))) * uv;
                }
            }
            linear_blas(
                &blk.ffn_w3,
                &bs.all_ffn_act[..n_toks * ffn_d],
                n_toks,
                &mut bs.all_proj[..n_toks * d],
            );
            for tid in 0..n_toks {
                let si = bs.tok_sample[tid];
                let gate_f = &bs.ada_mods[si * 6 * d + 5 * d..(si + 1) * 6 * d];
                let tok = &mut bs.all_toks[tid * d..(tid + 1) * d];
                let proj = &bs.all_proj[tid * d..(tid + 1) * d];
                for ((dst, &g), &v) in tok.iter_mut().zip(gate_f.iter()).zip(proj.iter()) {
                    *dst += g * v;
                }
            }
        }

        // 5. Final LayerNorm
        if only_status_final_ln {
            for i in 0..batch {
                let tid = bs.tok_offset[i];
                layer_norm_into(
                    &bs.all_toks[tid * d..(tid + 1) * d],
                    &self.final_ln,
                    &mut bs.h_out[i * d..(i + 1) * d],
                );
            }
        } else {
            layer_norm_rows(
                &bs.all_toks[..n_toks * d],
                n_toks,
                &self.final_ln,
                &mut bs.all_norm[..n_toks * d],
            );
            for i in 0..batch {
                let tid = bs.tok_offset[i];
                bs.h_out[i * d..(i + 1) * d].copy_from_slice(&bs.all_norm[tid * d..(tid + 1) * d]);
            }
        }
    }
}

/// `Send + Sync` CPU inference snapshot of `PolicyValueNet` backed by `pukey-blas` (`cblas_sgemm`).
#[derive(Clone, Debug, PartialEq)]
pub struct CpuNet {
    arch: ModelArch,
    actor_trunk: CpuEntityTrunk,
    actor_board: LinearW,
    actor_trick_family: LinearW,
    actor_pair_fc1: LinearW,
    actor_pair_fc2: LinearW,
    actor_slot_fc1: LinearW,
    actor_slot_fc2: LinearW,
    actor_discard_trick_fc1: LinearW,
    actor_discard_trick_fc2: LinearW,
    actor_discard_buff: LinearW,
    actor_fam_rule: LinearW,
    actor_shop_decision: LinearW,
    actor_offer_fc1: LinearW,
    actor_offer_fc2: LinearW,
    critic_trunk: CpuEntityTrunk,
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
    status_enc_in: Vec<f32>,
    slot_enc_in: Vec<f32>,
    offer_enc_in: Vec<f32>,
    tokens: Vec<f32>,
    tok_valid: [bool; NUM_TOKENS],
    cond_h: Vec<f32>,
    cond_emb: Vec<f32>,
    ada_mods: Vec<f32>,
    qkv: Vec<f32>,
    attn_ctx: Vec<f32>,
    tok_d: Vec<f32>,
    ffn_gu: Vec<f32>,
    ffn_act: Vec<f32>,
    zero_tok: Vec<f32>,
    pair_in: Vec<f32>,
    pair_hidden: Vec<f32>,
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
            status_enc_in: Vec::new(),
            slot_enc_in: Vec::new(),
            offer_enc_in: Vec::new(),
            tokens: Vec::new(),
            tok_valid: [false; NUM_TOKENS],
            cond_h: Vec::new(),
            cond_emb: Vec::new(),
            ada_mods: Vec::new(),
            qkv: Vec::new(),
            attn_ctx: Vec::new(),
            tok_d: Vec::new(),
            ffn_gu: Vec::new(),
            ffn_act: Vec::new(),
            zero_tok: Vec::new(),
            pair_in: Vec::new(),
            pair_hidden: Vec::new(),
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
        let d = arch.d_model as usize;
        let ffn_d = arch.ffn_dim as usize;
        let ph = arch.pair_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let ce = COND_EMB_DIM as usize;

        self.arch = Some(arch);
        self.status_enc_in
            .resize(arch.status_enc_in_dim() as usize, 0.0);
        self.slot_enc_in
            .resize(arch.slot_enc_in_dim() as usize, 0.0);
        self.offer_enc_in
            .resize(arch.offer_enc_in_dim() as usize, 0.0);
        self.tokens.resize(NUM_TOKENS * d, 0.0);
        self.cond_h.resize(ce, 0.0);
        self.cond_emb.resize(ce, 0.0);
        self.ada_mods.resize(6 * d, 0.0);
        self.qkv.resize(NUM_TOKENS * 3 * d, 0.0);
        self.attn_ctx.resize(NUM_TOKENS * d, 0.0);
        self.tok_d.resize(d, 0.0);
        self.ffn_gu.resize(2 * ffn_d, 0.0);
        self.ffn_act.resize(ffn_d, 0.0);
        self.zero_tok.resize(d, 0.0);
        self.pair_in.resize(4 * d, 0.0);
        self.pair_hidden.resize(ph, 0.0);
        self.ent_in.resize(2 * d, 0.0);
        self.ent_hidden.resize(ph, 0.0);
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

#[derive(Clone, Debug)]
struct BlasBatchScratch {
    cap: usize,
    arch: Option<ModelArch>,
    status_in: Vec<f32>,
    slot_in: Vec<f32>,
    offer_in: Vec<f32>,
    trick_in: Vec<f32>,
    trick_ids: Vec<usize>,
    fam_in: Vec<f32>,
    cond_in: Vec<f32>,
    cond_h: Vec<f32>,
    cond_emb: Vec<f32>,
    ada_mods: Vec<f32>,
    tok_status: Vec<f32>,
    tok_slot: Vec<f32>,
    tok_offer: Vec<f32>,
    tok_trick: Vec<f32>,
    tok_fam: Vec<f32>,
    all_toks: Vec<f32>,
    all_norm: Vec<f32>,
    all_qkv: Vec<f32>,
    all_ctx: Vec<f32>,
    all_proj: Vec<f32>,
    all_ffn_gu: Vec<f32>,
    all_ffn_act: Vec<f32>,
    tok_map: Vec<[usize; NUM_TOKENS]>,
    tok_offset: Vec<usize>,
    tok_len: Vec<usize>,
    tok_sample: Vec<usize>,
    h_out: Vec<f32>,
    zero_tok: Vec<f32>,
    critic_h: Vec<f32>,
    val_logits: Vec<f32>,
    surv_logits: Vec<f32>,
    act_pair_in: Vec<f32>,
    act_pair_h: Vec<f32>,
    act_pair_out: Vec<f32>,
    act_pair_idx: Vec<[[usize; 3]; 4]>,
    act_slot_in: Vec<f32>,
    act_slot_h: Vec<f32>,
    act_slot_out: Vec<f32>,
    act_slot_idx: Vec<[usize; 3]>,
    act_disc_in: Vec<f32>,
    act_disc_h: Vec<f32>,
    act_disc_out: Vec<f32>,
    act_disc_idx: Vec<[usize; NUM_ACTIVE_TRICKS]>,
    act_offer_in: Vec<f32>,
    act_offer_h: Vec<f32>,
    act_offer_out: Vec<f32>,
    act_offer_idx: Vec<[usize; 3]>,
    fam_rule_in: Vec<f32>,
}

impl BlasBatchScratch {
    fn new() -> Self {
        Self {
            cap: 0,
            arch: None,
            status_in: Vec::new(),
            slot_in: Vec::new(),
            offer_in: Vec::new(),
            trick_in: Vec::new(),
            trick_ids: Vec::new(),
            fam_in: Vec::new(),
            cond_in: Vec::new(),
            cond_h: Vec::new(),
            cond_emb: Vec::new(),
            ada_mods: Vec::new(),
            tok_status: Vec::new(),
            tok_slot: Vec::new(),
            tok_offer: Vec::new(),
            tok_trick: Vec::new(),
            tok_fam: Vec::new(),
            all_toks: Vec::new(),
            all_norm: Vec::new(),
            all_qkv: Vec::new(),
            all_ctx: Vec::new(),
            all_proj: Vec::new(),
            all_ffn_gu: Vec::new(),
            all_ffn_act: Vec::new(),
            tok_map: Vec::new(),
            tok_offset: Vec::new(),
            tok_len: Vec::new(),
            tok_sample: Vec::new(),
            h_out: Vec::new(),
            zero_tok: Vec::new(),
            critic_h: Vec::new(),
            val_logits: Vec::new(),
            surv_logits: Vec::new(),
            act_pair_in: Vec::new(),
            act_pair_h: Vec::new(),
            act_pair_out: Vec::new(),
            act_pair_idx: Vec::new(),
            act_slot_in: Vec::new(),
            act_slot_h: Vec::new(),
            act_slot_out: Vec::new(),
            act_slot_idx: Vec::new(),
            act_disc_in: Vec::new(),
            act_disc_h: Vec::new(),
            act_disc_out: Vec::new(),
            act_disc_idx: Vec::new(),
            act_offer_in: Vec::new(),
            act_offer_h: Vec::new(),
            act_offer_out: Vec::new(),
            act_offer_idx: Vec::new(),
            fam_rule_in: Vec::new(),
        }
    }

    fn ensure_capacity(&mut self, batch: usize, arch: ModelArch) {
        if batch <= self.cap && self.arch == Some(arch) {
            return;
        }
        let alloc_cap = self.cap.max(batch);
        let d = arch.d_model as usize;
        let ffn_d = arch.ffn_dim as usize;
        let ph = arch.pair_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let ce = COND_EMB_DIM as usize;
        let status_in_d = arch.status_enc_in_dim() as usize;
        let slot_in_d = arch.slot_enc_in_dim() as usize;
        let offer_in_d = arch.offer_enc_in_dim() as usize;
        let max_toks = alloc_cap * NUM_TOKENS;
        let max_ent3 = alloc_cap * 3;
        let max_tricks = alloc_cap * NUM_ACTIVE_TRICKS;
        let max_pairs = alloc_cap * 4 * 3;

        self.cap = alloc_cap;
        self.arch = Some(arch);
        self.status_in.resize(alloc_cap * status_in_d, 0.0);
        self.slot_in.reserve(max_ent3 * slot_in_d);
        self.offer_in.reserve(max_ent3 * offer_in_d);
        self.trick_in.reserve(max_tricks * TRICK_DIM);
        self.trick_ids.reserve(max_tricks);
        self.fam_in.reserve(alloc_cap * 2 * FAM_RULE_DIM);
        self.cond_in.resize(alloc_cap * COND_DIM, 0.0);
        self.cond_h.resize(alloc_cap * ce, 0.0);
        self.cond_emb.resize(alloc_cap * ce, 0.0);
        self.ada_mods.resize(alloc_cap * 6 * d, 0.0);
        self.tok_status.resize(alloc_cap * d, 0.0);
        self.tok_slot.resize(max_ent3 * d, 0.0);
        self.tok_offer.resize(max_ent3 * d, 0.0);
        self.tok_trick.resize(max_tricks * d, 0.0);
        self.tok_fam.resize(alloc_cap * 2 * d, 0.0);
        self.all_toks.resize(max_toks * d, 0.0);
        self.all_norm.resize(max_toks * d, 0.0);
        self.all_qkv.resize(max_toks * 3 * d, 0.0);
        self.all_ctx.resize(max_toks * d, 0.0);
        self.all_proj.resize(max_toks * d, 0.0);
        self.all_ffn_gu.resize(max_toks * 2 * ffn_d, 0.0);
        self.all_ffn_act.resize(max_toks * ffn_d, 0.0);
        self.tok_map.resize(alloc_cap, [usize::MAX; NUM_TOKENS]);
        self.tok_offset.resize(alloc_cap, 0);
        self.tok_len.resize(alloc_cap, 0);
        self.tok_sample.reserve(max_toks);
        self.h_out.resize(alloc_cap * d, 0.0);
        self.zero_tok.resize(d, 0.0);
        self.critic_h.resize(alloc_cap * ch, 0.0);
        self.val_logits
            .resize(alloc_cap * NUM_VALUE_BINS as usize, 0.0);
        self.surv_logits.resize(alloc_cap * 3, 0.0);
        self.act_pair_in.reserve(max_pairs * 4 * d);
        self.act_pair_h.resize(max_pairs * ph, 0.0);
        self.act_pair_out.resize(max_pairs * 5, 0.0);
        self.act_pair_idx.resize(alloc_cap, [[usize::MAX; 3]; 4]);
        self.act_slot_in.reserve(max_ent3 * 2 * d);
        self.act_slot_h.resize(max_ent3 * ph, 0.0);
        self.act_slot_out.resize(max_ent3, 0.0);
        self.act_slot_idx.resize(alloc_cap, [usize::MAX; 3]);
        self.act_disc_in.reserve(max_tricks * 2 * d);
        self.act_disc_h.resize(max_tricks * ph, 0.0);
        self.act_disc_out.resize(max_tricks, 0.0);
        self.act_disc_idx
            .resize(alloc_cap, [usize::MAX; NUM_ACTIVE_TRICKS]);
        self.act_offer_in.reserve(max_ent3 * 2 * d);
        self.act_offer_h.resize(max_ent3 * ph, 0.0);
        self.act_offer_out.resize(max_ent3, 0.0);
        self.act_offer_idx.resize(alloc_cap, [usize::MAX; 3]);
        self.fam_rule_in.resize(2 * d, 0.0);
    }
}

impl CpuNet {
    #[inline]
    pub const fn arch(&self) -> ModelArch {
        self.arch
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        actor_trunk: CpuEntityTrunk,
        actor_board: LinearW,
        actor_trick_family: LinearW,
        actor_pair_fc1: LinearW,
        actor_pair_fc2: LinearW,
        actor_slot_fc1: LinearW,
        actor_slot_fc2: LinearW,
        actor_discard_trick_fc1: LinearW,
        actor_discard_trick_fc2: LinearW,
        actor_discard_buff: LinearW,
        actor_fam_rule: LinearW,
        actor_shop_decision: LinearW,
        actor_offer_fc1: LinearW,
        actor_offer_fc2: LinearW,
        critic_trunk: CpuEntityTrunk,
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
        let d = arch.d_model as usize;
        let ph = arch.pair_head_hidden as usize;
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
        check(&actor_board, d, 2, "actor_board")?;
        check(&actor_trick_family, d, 12, "actor_trick_family")?;
        check(&actor_pair_fc1, 4 * d, ph, "actor_pair_fc1")?;
        check(&actor_pair_fc2, ph, 5, "actor_pair_fc2")?;
        check(&actor_slot_fc1, 2 * d, ph, "actor_slot_fc1")?;
        check(&actor_slot_fc2, ph, 1, "actor_slot_fc2")?;
        check(
            &actor_discard_trick_fc1,
            2 * d,
            ph,
            "actor_discard_trick_fc1",
        )?;
        check(&actor_discard_trick_fc2, ph, 1, "actor_discard_trick_fc2")?;
        check(&actor_discard_buff, d, 5, "actor_discard_buff")?;
        check(&actor_fam_rule, 2 * d, 2, "actor_fam_rule")?;
        check(&actor_shop_decision, d, 2, "actor_shop_decision")?;
        check(&actor_offer_fc1, 2 * d, ph, "actor_offer_fc1")?;
        check(&actor_offer_fc2, ph, 1, "actor_offer_fc2")?;
        check(&value_fc1, d, ch, "value_fc1")?;
        check(&value_fc2, ch, nb, "value_fc2")?;
        check(&survival_fc1, d, ch, "survival_fc1")?;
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
            actor_pair_fc1,
            actor_pair_fc2,
            actor_slot_fc1,
            actor_slot_fc2,
            actor_discard_trick_fc1,
            actor_discard_trick_fc2,
            actor_discard_buff,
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
        let d = arch.d_model as usize;
        let ph = arch.pair_head_hidden as usize;
        let ch = arch.critic_head_hidden as usize;
        let nb = NUM_VALUE_BINS as usize;
        let mut net = Self::from_parts(
            CpuEntityTrunk::zeros(arch),
            LinearW::zeros(d, 2),
            LinearW::zeros(d, 12),
            LinearW::zeros(4 * d, ph),
            LinearW::zeros(ph, 5),
            LinearW::zeros(2 * d, ph),
            LinearW::zeros(ph, 1),
            LinearW::zeros(2 * d, ph),
            LinearW::zeros(ph, 1),
            LinearW::zeros(d, 5),
            LinearW::zeros(2 * d, 2),
            LinearW::zeros(d, 2),
            LinearW::zeros(2 * d, ph),
            LinearW::zeros(ph, 1),
            CpuEntityTrunk::zeros(arch),
            LinearW::zeros(d, ch),
            LinearW::zeros(ch, nb),
            LinearW::zeros(d, ch),
            LinearW::zeros(ch, 3),
        )
        .expect("deterministic test shapes");
        let mut seed = 0x51e7_cafe_1234_5678u64 ^ (d as u64);
        seed_trunk_det(&mut net.actor_trunk, &mut seed);
        seed_trunk_det(&mut net.critic_trunk, &mut seed);
        for lw in [
            &mut net.actor_board,
            &mut net.actor_trick_family,
            &mut net.actor_pair_fc1,
            &mut net.actor_pair_fc2,
            &mut net.actor_slot_fc1,
            &mut net.actor_slot_fc2,
            &mut net.actor_discard_trick_fc1,
            &mut net.actor_discard_trick_fc2,
            &mut net.actor_discard_buff,
            &mut net.actor_fam_rule,
            &mut net.actor_shop_decision,
            &mut net.actor_offer_fc1,
            &mut net.actor_offer_fc2,
            &mut net.value_fc1,
            &mut net.value_fc2,
            &mut net.survival_fc1,
            &mut net.survival_fc2,
        ] {
            seed_linear_det(lw, &mut seed);
        }
        net
    }

    #[doc(hidden)]
    pub fn new_deterministic_for_test() -> Self {
        Self::new_deterministic_for_test_with_arch(ModelArch::V11_DEFAULT)
    }

    /// Exports all FP32 actor/critic weights to the LibTorch-free `.pukey` v2 binary format
    /// with exact header metadata and trailing FNV-1a checksum. Returns the checksum.
    pub fn save_pukey(&self, path: &Path) -> Result<u64> {
        let expected_bytes = self.arch.expected_pukey_bytes()?;
        let mut buf = Vec::with_capacity(expected_bytes);
        buf.extend_from_slice(PUK_MAGIC);
        push_u32(&mut buf, PUK_VERSION);
        for field in pukey_arch_header(self.arch)? {
            push_u32(&mut buf, field);
        }

        write_trunk(&mut buf, &self.actor_trunk)?;
        for l in [
            &self.actor_board,
            &self.actor_trick_family,
            &self.actor_pair_fc1,
            &self.actor_pair_fc2,
            &self.actor_slot_fc1,
            &self.actor_slot_fc2,
            &self.actor_discard_trick_fc1,
            &self.actor_discard_trick_fc2,
            &self.actor_discard_buff,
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

    /// Loads FP32 weights from a verified `.pukey` v2 file without any LibTorch dependency.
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
        let mut hdr = [0u32; 15];
        for slot in &mut hdr {
            *slot = take_u32(&mut hdr_cur)?;
        }
        let game_checks = [
            (0usize, OBS_DIM as u32),
            (1usize, STATUS_DIM as u32),
            (2usize, SLOT_DIM as u32),
            (3usize, OFFER_DIM as u32),
            (4usize, TRICK_DIM as u32),
            (5usize, FAM_RULE_DIM as u32),
            (6usize, NUM_ACTIONS as u32),
            (7usize, NUM_VALUE_BINS as u32),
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
            d_model: i64::from(hdr[8]),
            num_layers: i64::from(hdr[9]),
            attn_heads: i64::from(hdr[10]),
            ffn_dim: i64::from(hdr[11]),
            pair_head_hidden: i64::from(hdr[12]),
            critic_head_hidden: i64::from(hdr[13]),
            fourier_freqs: i64::from(hdr[14]),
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
        let actor_pair_fc1 = read_linear(&mut cur)?;
        let actor_pair_fc2 = read_linear(&mut cur)?;
        let actor_slot_fc1 = read_linear(&mut cur)?;
        let actor_slot_fc2 = read_linear(&mut cur)?;
        let actor_discard_trick_fc1 = read_linear(&mut cur)?;
        let actor_discard_trick_fc2 = read_linear(&mut cur)?;
        let actor_discard_buff = read_linear(&mut cur)?;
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
            actor_pair_fc1,
            actor_pair_fc2,
            actor_slot_fc1,
            actor_slot_fc2,
            actor_discard_trick_fc1,
            actor_discard_trick_fc2,
            actor_discard_buff,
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
        let d = self.arch.d_model as usize;
        let h_a = &scratch.tokens[..d];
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

            if has_trick_slots {
                let mut pair_scores = [[[0.0f32; 5]; 3]; 4];
                for (u, &t_idx) in TARGETED_UNIQUE_TRICKS.iter().enumerate() {
                    let t_lid = TOK_TRICKS_START + t_idx;
                    let t_tok = if scratch.tok_valid[t_lid] {
                        &scratch.tokens[t_lid * d..(t_lid + 1) * d]
                    } else {
                        &scratch.zero_tok[..d]
                    };
                    for s in 0..3 {
                        let needed = if u < 3 {
                            mask[9 + u * 3 + s]
                        } else {
                            mask[18 + s] || mask[21 + s]
                        };
                        if !needed {
                            continue;
                        }
                        let s_lid = TOK_SLOTS_START + s;
                        let s_tok = if scratch.tok_valid[s_lid] {
                            &scratch.tokens[s_lid * d..(s_lid + 1) * d]
                        } else {
                            &scratch.zero_tok[..d]
                        };
                        scratch.pair_in[..d].copy_from_slice(h_a);
                        scratch.pair_in[d..2 * d].copy_from_slice(t_tok);
                        scratch.pair_in[2 * d..3 * d].copy_from_slice(s_tok);
                        for j in 0..d {
                            scratch.pair_in[3 * d + j] = t_tok[j] * s_tok[j];
                        }
                        matvec_bias(
                            &self.actor_pair_fc1,
                            &scratch.pair_in,
                            &mut scratch.pair_hidden,
                        );
                        silu_inplace(&mut scratch.pair_hidden);
                        matvec_bias(
                            &self.actor_pair_fc2,
                            &scratch.pair_hidden,
                            &mut pair_scores[u][s],
                        );
                    }
                }
                for f in 0..5 {
                    if fam_mask[7 + f] {
                        let u = TARGETED_FAM_TO_UNIQUE[f];
                        let l_s = [
                            pair_scores[u][0][f],
                            pair_scores[u][1][f],
                            pair_scores[u][2][f],
                        ];
                        let mut within = [0.0f32; 3];
                        masked_log_softmax_slice(&l_s, &mask[9 + f * 3..12 + f * 3], &mut within);
                        for s in 0..3 {
                            out_lp[9 + f * 3 + s] = fam_lp[7 + f] + within[s];
                        }
                    }
                }
            }
        }

        if has_sg {
            let mut sg_logits = [0.0f32; 3];
            scratch.ent_in[..d].copy_from_slice(h_a);
            for (s, dst) in sg_logits.iter_mut().enumerate() {
                if mask[24 + s] {
                    let s_lid = TOK_SLOTS_START + s;
                    let s_tok = if scratch.tok_valid[s_lid] {
                        &scratch.tokens[s_lid * d..(s_lid + 1) * d]
                    } else {
                        &scratch.zero_tok[..d]
                    };
                    scratch.ent_in[d..2 * d].copy_from_slice(s_tok);
                    matvec_bias(
                        &self.actor_slot_fc1,
                        &scratch.ent_in,
                        &mut scratch.ent_hidden,
                    );
                    silu_inplace(&mut scratch.ent_hidden);
                    let mut one = [0.0f32; 1];
                    matvec_bias(&self.actor_slot_fc2, &scratch.ent_hidden, &mut one);
                    *dst = one[0];
                }
            }
            masked_log_softmax_slice(&sg_logits, &mask[24..27], &mut out_lp[24..27]);
        }

        if has_disc {
            let mut disc_logits = [0.0f32; 15];
            scratch.ent_in[..d].copy_from_slice(h_a);
            for (t, dst) in disc_logits[..NUM_ACTIVE_TRICKS].iter_mut().enumerate() {
                if mask[27 + t] {
                    let t_lid = TOK_TRICKS_START + t;
                    let t_tok = if scratch.tok_valid[t_lid] {
                        &scratch.tokens[t_lid * d..(t_lid + 1) * d]
                    } else {
                        &scratch.zero_tok[..d]
                    };
                    scratch.ent_in[d..2 * d].copy_from_slice(t_tok);
                    matvec_bias(
                        &self.actor_discard_trick_fc1,
                        &scratch.ent_in,
                        &mut scratch.ent_hidden,
                    );
                    silu_inplace(&mut scratch.ent_hidden);
                    let mut one = [0.0f32; 1];
                    matvec_bias(&self.actor_discard_trick_fc2, &scratch.ent_hidden, &mut one);
                    *dst = one[0];
                }
            }
            if mask[37..42].iter().any(|&x| x) {
                matvec_bias(&self.actor_discard_buff, h_a, &mut disc_logits[10..15]);
            }
            masked_log_softmax_slice(&disc_logits, &mask[27..42], &mut out_lp[27..42]);
        }

        if has_fam {
            scratch.ent_in[..d].copy_from_slice(h_a);
            let p_tok = if scratch.tok_valid[TOK_PENDING_FAM] {
                &scratch.tokens[TOK_PENDING_FAM * d..(TOK_PENDING_FAM + 1) * d]
            } else {
                &scratch.zero_tok[..d]
            };
            scratch.ent_in[d..2 * d].copy_from_slice(p_tok);
            let mut fr_logits = [0.0f32; 2];
            matvec_bias(&self.actor_fam_rule, &scratch.ent_in, &mut fr_logits);
            masked_log_softmax_slice(&fr_logits, &mask[42..44], &mut out_lp[42..44]);
        }

        if has_shop {
            let mut offer_logits = [0.0f32; 3];
            if any_buy {
                scratch.ent_in[..d].copy_from_slice(h_a);
                for (k, dst) in offer_logits.iter_mut().enumerate() {
                    if mask[44 + k] {
                        let o_lid = TOK_OFFERS_START + k;
                        let o_tok = if scratch.tok_valid[o_lid] {
                            &scratch.tokens[o_lid * d..(o_lid + 1) * d]
                        } else {
                            &scratch.zero_tok[..d]
                        };
                        scratch.ent_in[d..2 * d].copy_from_slice(o_tok);
                        matvec_bias(
                            &self.actor_offer_fc1,
                            &scratch.ent_in,
                            &mut scratch.ent_hidden,
                        );
                        silu_inplace(&mut scratch.ent_hidden);
                        let mut one = [0.0f32; 1];
                        matvec_bias(&self.actor_offer_fc2, &scratch.ent_hidden, &mut one);
                        *dst = one[0];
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

    /// Returns `(v_rounds, v_round, p_clear, p_nd)` with `p_nd = p_clear * sigmoid(z_nd_cond)`.
    pub fn infer_critic_one(&self, obs: &[f32], scratch: &mut CpuScratch) -> (f32, f32, f32, f32) {
        debug_assert_eq!(obs.len(), OBS_DIM);
        scratch.ensure_arch(self.arch);
        self.critic_trunk.forward_one(obs, scratch);
        let d = self.arch.d_model as usize;
        let h_c = &scratch.tokens[..d];

        matvec_bias(&self.value_fc1, h_c, &mut scratch.critic_hidden);
        silu_inplace(&mut scratch.critic_hidden);
        matvec_bias(
            &self.value_fc2,
            &scratch.critic_hidden,
            &mut scratch.val_logits,
        );
        let val = hl_expectation(&scratch.val_logits, &self.bin_centers);

        matvec_bias(&self.survival_fc1, h_c, &mut scratch.critic_hidden);
        silu_inplace(&mut scratch.critic_hidden);
        let mut surv_logits = [0.0f32; 3];
        matvec_bias(&self.survival_fc2, &scratch.critic_hidden, &mut surv_logits);
        let v_round = sigmoid_f32(surv_logits[0]);
        let p_clear = sigmoid_f32(surv_logits[1]);
        let p_nd = p_clear * sigmoid_f32(surv_logits[2]);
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
        let d = self.arch.d_model as usize;
        let ph = self.arch.pair_head_hidden as usize;
        let n = lp_c.len() / NUM_ACTIONS;
        BLAS_SCRATCH.with_borrow_mut(|bs| {
            self.actor_trunk.forward_batch_blas(obs_c, n, false, bs);

            bs.act_pair_in.clear();
            bs.act_slot_in.clear();
            bs.act_disc_in.clear();
            bs.act_offer_in.clear();
            let mut n_pairs = 0usize;
            let mut n_slots = 0usize;
            let mut n_discs = 0usize;
            let mut n_offers = 0usize;

            for lane in 0..n {
                let mask = &mask_c[lane * NUM_ACTIONS..(lane + 1) * NUM_ACTIONS];
                let h_a = &bs.h_out[lane * d..(lane + 1) * d];
                let map = &bs.tok_map[lane];

                bs.act_pair_idx[lane] = [[usize::MAX; 3]; 4];
                if mask[9..24].iter().any(|&x| x) {
                    for (u, &t_idx) in TARGETED_UNIQUE_TRICKS.iter().enumerate() {
                        let t_tid = map[TOK_TRICKS_START + t_idx];
                        let t_tok = if t_tid != usize::MAX {
                            &bs.all_norm[t_tid * d..(t_tid + 1) * d]
                        } else {
                            &bs.zero_tok[..d]
                        };
                        for s in 0..3 {
                            let needed = if u < 3 {
                                mask[9 + u * 3 + s]
                            } else {
                                mask[18 + s] || mask[21 + s]
                            };
                            if needed {
                                let s_tid = map[TOK_SLOTS_START + s];
                                let s_tok = if s_tid != usize::MAX {
                                    &bs.all_norm[s_tid * d..(s_tid + 1) * d]
                                } else {
                                    &bs.zero_tok[..d]
                                };
                                bs.act_pair_idx[lane][u][s] = n_pairs;
                                bs.act_pair_in.extend_from_slice(h_a);
                                bs.act_pair_in.extend_from_slice(t_tok);
                                bs.act_pair_in.extend_from_slice(s_tok);
                                let p_start = bs.act_pair_in.len();
                                bs.act_pair_in.resize(p_start + d, 0.0);
                                for j in 0..d {
                                    bs.act_pair_in[p_start + j] = t_tok[j] * s_tok[j];
                                }
                                n_pairs += 1;
                            }
                        }
                    }
                }

                bs.act_slot_idx[lane] = [usize::MAX; 3];
                if mask[24] || mask[25] || mask[26] {
                    for s in 0..3 {
                        if mask[24 + s] {
                            let s_tid = map[TOK_SLOTS_START + s];
                            let s_tok = if s_tid != usize::MAX {
                                &bs.all_norm[s_tid * d..(s_tid + 1) * d]
                            } else {
                                &bs.zero_tok[..d]
                            };
                            bs.act_slot_idx[lane][s] = n_slots;
                            bs.act_slot_in.extend_from_slice(h_a);
                            bs.act_slot_in.extend_from_slice(s_tok);
                            n_slots += 1;
                        }
                    }
                }

                bs.act_disc_idx[lane] = [usize::MAX; NUM_ACTIVE_TRICKS];
                if mask[27..37].iter().any(|&x| x) {
                    for t in 0..NUM_ACTIVE_TRICKS {
                        if mask[27 + t] {
                            let t_tid = map[TOK_TRICKS_START + t];
                            let t_tok = if t_tid != usize::MAX {
                                &bs.all_norm[t_tid * d..(t_tid + 1) * d]
                            } else {
                                &bs.zero_tok[..d]
                            };
                            bs.act_disc_idx[lane][t] = n_discs;
                            bs.act_disc_in.extend_from_slice(h_a);
                            bs.act_disc_in.extend_from_slice(t_tok);
                            n_discs += 1;
                        }
                    }
                }

                bs.act_offer_idx[lane] = [usize::MAX; 3];
                if mask[44] || mask[45] || mask[46] {
                    for k in 0..3 {
                        if mask[44 + k] {
                            let o_tid = map[TOK_OFFERS_START + k];
                            let o_tok = if o_tid != usize::MAX {
                                &bs.all_norm[o_tid * d..(o_tid + 1) * d]
                            } else {
                                &bs.zero_tok[..d]
                            };
                            bs.act_offer_idx[lane][k] = n_offers;
                            bs.act_offer_in.extend_from_slice(h_a);
                            bs.act_offer_in.extend_from_slice(o_tok);
                            n_offers += 1;
                        }
                    }
                }
            }

            if n_pairs > 0 {
                linear_blas(
                    &self.actor_pair_fc1,
                    &bs.act_pair_in,
                    n_pairs,
                    &mut bs.act_pair_h[..n_pairs * ph],
                );
                silu_inplace(&mut bs.act_pair_h[..n_pairs * ph]);
                linear_blas(
                    &self.actor_pair_fc2,
                    &bs.act_pair_h[..n_pairs * ph],
                    n_pairs,
                    &mut bs.act_pair_out[..n_pairs * 5],
                );
            }
            if n_slots > 0 {
                linear_blas(
                    &self.actor_slot_fc1,
                    &bs.act_slot_in,
                    n_slots,
                    &mut bs.act_slot_h[..n_slots * ph],
                );
                silu_inplace(&mut bs.act_slot_h[..n_slots * ph]);
                linear_blas(
                    &self.actor_slot_fc2,
                    &bs.act_slot_h[..n_slots * ph],
                    n_slots,
                    &mut bs.act_slot_out[..n_slots],
                );
            }
            if n_discs > 0 {
                linear_blas(
                    &self.actor_discard_trick_fc1,
                    &bs.act_disc_in,
                    n_discs,
                    &mut bs.act_disc_h[..n_discs * ph],
                );
                silu_inplace(&mut bs.act_disc_h[..n_discs * ph]);
                linear_blas(
                    &self.actor_discard_trick_fc2,
                    &bs.act_disc_h[..n_discs * ph],
                    n_discs,
                    &mut bs.act_disc_out[..n_discs],
                );
            }
            if n_offers > 0 {
                linear_blas(
                    &self.actor_offer_fc1,
                    &bs.act_offer_in,
                    n_offers,
                    &mut bs.act_offer_h[..n_offers * ph],
                );
                silu_inplace(&mut bs.act_offer_h[..n_offers * ph]);
                linear_blas(
                    &self.actor_offer_fc2,
                    &bs.act_offer_h[..n_offers * ph],
                    n_offers,
                    &mut bs.act_offer_out[..n_offers],
                );
            }

            for lane in 0..n {
                let h_a = &bs.h_out[lane * d..(lane + 1) * d];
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
                            let u = TARGETED_FAM_TO_UNIQUE[f];
                            let mut l_s = [0.0f32; 3];
                            for (s, dst) in l_s.iter_mut().enumerate() {
                                let pidx = bs.act_pair_idx[lane][u][s];
                                if pidx != usize::MAX {
                                    *dst = bs.act_pair_out[pidx * 5 + f];
                                }
                            }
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
                    let mut sg_logits = [0.0f32; 3];
                    for (s, dst) in sg_logits.iter_mut().enumerate() {
                        let sidx = bs.act_slot_idx[lane][s];
                        if sidx != usize::MAX {
                            *dst = bs.act_slot_out[sidx];
                        }
                    }
                    masked_log_softmax_slice(&sg_logits, &mask[24..27], &mut out_lp[24..27]);
                }

                if has_disc {
                    let mut disc_logits = [0.0f32; 15];
                    for (t, dst) in disc_logits[..NUM_ACTIVE_TRICKS].iter_mut().enumerate() {
                        let didx = bs.act_disc_idx[lane][t];
                        if didx != usize::MAX {
                            *dst = bs.act_disc_out[didx];
                        }
                    }
                    if mask[37..42].iter().any(|&x| x) {
                        matvec_bias(&self.actor_discard_buff, h_a, &mut disc_logits[10..15]);
                    }
                    masked_log_softmax_slice(&disc_logits, &mask[27..42], &mut out_lp[27..42]);
                }

                if has_fam {
                    let p_tid = bs.tok_map[lane][TOK_PENDING_FAM];
                    let p_tok = if p_tid != usize::MAX {
                        &bs.all_norm[p_tid * d..(p_tid + 1) * d]
                    } else {
                        &bs.zero_tok[..d]
                    };
                    bs.fam_rule_in[..d].copy_from_slice(h_a);
                    bs.fam_rule_in[d..2 * d].copy_from_slice(p_tok);
                    let mut fr_logits = [0.0f32; 2];
                    matvec_bias(&self.actor_fam_rule, &bs.fam_rule_in, &mut fr_logits);
                    masked_log_softmax_slice(&fr_logits, &mask[42..44], &mut out_lp[42..44]);
                }

                if has_shop {
                    let mut offer_logits = [0.0f32; 3];
                    if any_buy {
                        for (k, dst) in offer_logits.iter_mut().enumerate() {
                            let oidx = bs.act_offer_idx[lane][k];
                            if oidx != usize::MAX {
                                *dst = bs.act_offer_out[oidx];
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
        let d = self.arch.d_model as usize;
        let ch = self.arch.critic_head_hidden as usize;
        let nb = NUM_VALUE_BINS as usize;
        let n = v_c.len();
        BLAS_SCRATCH.with_borrow_mut(|bs| {
            self.critic_trunk.forward_batch_blas(obs_c, n, true, bs);

            linear_blas(
                &self.value_fc1,
                &bs.h_out[..n * d],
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
                &bs.h_out[..n * d],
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
                let pr = sigmoid_f32(bs.surv_logits[lane * 3]);
                let pc = sigmoid_f32(bs.surv_logits[lane * 3 + 1]);
                let pnd = pc * sigmoid_f32(bs.surv_logits[lane * 3 + 2]);
                pr_c[lane] = pr;
                pc_c[lane] = pc;
                pnd_c[lane] = pnd;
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

fn append_fourier(raw: &[f32], indices: &[usize], freqs: &MatrixW, dst: &mut [f32]) {
    let k = freqs.cols;
    debug_assert_eq!(indices.len(), freqs.rows);
    debug_assert_eq!(dst.len(), raw.len() + indices.len() * 2 * k);
    dst[..raw.len()].copy_from_slice(raw);
    for (p, &col) in indices.iter().enumerate() {
        let val = raw[col];
        let base = raw.len() + p * 2 * k;
        let frow = &freqs.data[p * k..(p + 1) * k];
        for (j, &freq) in frow.iter().enumerate() {
            let (s, c) = (TAU * val * freq).sin_cos();
            dst[base + j] = s;
            dst[base + k + j] = c;
        }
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
#[allow(dead_code)]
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

fn layer_norm_ada_into(x: &[f32], shift: &[f32], scale: &[f32], out: &mut [f32]) {
    let n = x.len();
    debug_assert_eq!(shift.len(), n);
    debug_assert_eq!(scale.len(), n);
    debug_assert_eq!(out.len(), n);
    let nf = n as f32;
    let mean = x.iter().copied().sum::<f32>() / nf;
    let mut var = 0.0f32;
    for &xi in x {
        let d = xi - mean;
        var += d * d;
    }
    let inv_std = 1.0f32 / (var / nf + 1.0e-5f32).sqrt();
    for ((dst, &xi), (&sh, &sc)) in out
        .iter_mut()
        .zip(x.iter())
        .zip(shift.iter().zip(scale.iter()))
    {
        *dst = ((xi - mean) * inv_std) * (1.0f32 + sc) + sh;
    }
}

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

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0f32 / (1.0f32 + fast_exp_f32(-x))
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
    d: usize,
    n_heads: usize,
    head_dim: usize,
    qkv: &[f32],
    attn_ctx: &mut [f32],
) {
    debug_assert!(active_len <= NUM_TOKENS);
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let qkv_stride = 3 * d;
    for qa in 0..active_len {
        let ctx_row = &mut attn_ctx[qa * d..(qa + 1) * d];
        ctx_row.fill(0.0);
        for head in 0..n_heads {
            let off = head * head_dim;
            let q = &qkv[qa * qkv_stride + off..qa * qkv_stride + off + head_dim];
            let mut scores = [0.0f32; NUM_TOKENS];
            let mut max_s = f32::NEG_INFINITY;
            for (ka, slot) in scores[..active_len].iter_mut().enumerate() {
                let k = &qkv[ka * qkv_stride + d + off..ka * qkv_stride + d + off + head_dim];
                let s = dot_small(q, k) * scale;
                *slot = s;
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
                    &qkv[ka * qkv_stride + 2 * d + off..ka * qkv_stride + 2 * d + off + head_dim];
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

fn pukey_arch_header(arch: ModelArch) -> Result<[u32; 15]> {
    Ok([
        u32::try_from(OBS_DIM)?,
        u32::try_from(STATUS_DIM)?,
        u32::try_from(SLOT_DIM)?,
        u32::try_from(OFFER_DIM)?,
        u32::try_from(TRICK_DIM)?,
        u32::try_from(FAM_RULE_DIM)?,
        u32::try_from(NUM_ACTIONS)?,
        u32::try_from(NUM_VALUE_BINS)?,
        u32::try_from(arch.d_model)?,
        u32::try_from(arch.num_layers)?,
        u32::try_from(arch.attn_heads)?,
        u32::try_from(arch.ffn_dim)?,
        u32::try_from(arch.pair_head_hidden)?,
        u32::try_from(arch.critic_head_hidden)?,
        u32::try_from(arch.fourier_freqs)?,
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

fn write_matrix(buf: &mut Vec<u8>, m: &MatrixW) -> Result<()> {
    push_u32(buf, u32::try_from(m.rows)?);
    push_u32(buf, u32::try_from(m.cols)?);
    write_f32s(buf, &m.data);
    Ok(())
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

fn write_block(buf: &mut Vec<u8>, b: &CpuTransformerBlock) -> Result<()> {
    write_linear(buf, &b.ada_proj)?;
    write_linear(buf, &b.attn_qkv)?;
    write_linear(buf, &b.attn_out)?;
    write_linear(buf, &b.ffn_w12)?;
    write_linear(buf, &b.ffn_w3)?;
    Ok(())
}

fn write_trunk(buf: &mut Vec<u8>, t: &CpuEntityTrunk) -> Result<()> {
    write_matrix(buf, &t.status_freqs)?;
    write_linear(buf, &t.status_enc)?;
    write_matrix(buf, &t.slot_freqs)?;
    write_linear(buf, &t.slot_enc)?;
    write_matrix(buf, &t.offer_freqs)?;
    write_linear(buf, &t.offer_enc)?;
    write_linear(buf, &t.trick_enc)?;
    write_matrix(buf, &t.trick_id_emb)?;
    write_linear(buf, &t.fam_rule_enc)?;
    write_matrix(buf, &t.type_emb)?;
    write_linear(buf, &t.cond_fc1)?;
    write_linear(buf, &t.cond_fc2)?;
    for blk in &t.layers {
        write_block(buf, blk)?;
    }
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

fn read_matrix(cur: &mut &[u8]) -> Result<MatrixW> {
    let rows = take_u32(cur)? as usize;
    let cols = take_u32(cur)? as usize;
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| anyhow::anyhow!("matrix shape overflow"))?;
    let data = take_f32s(cur, len)?;
    MatrixW::new(rows, cols, data)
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

fn read_block(cur: &mut &[u8], arch: ModelArch) -> Result<CpuTransformerBlock> {
    let ada_proj = read_linear(cur)?;
    let attn_qkv = read_linear(cur)?;
    let attn_out = read_linear(cur)?;
    let ffn_w12 = read_linear(cur)?;
    let ffn_w3 = read_linear(cur)?;
    CpuTransformerBlock::new(ada_proj, attn_qkv, attn_out, ffn_w12, ffn_w3, arch)
}

fn read_trunk(cur: &mut &[u8], arch: ModelArch) -> Result<CpuEntityTrunk> {
    let status_freqs = read_matrix(cur)?;
    let status_enc = read_linear(cur)?;
    let slot_freqs = read_matrix(cur)?;
    let slot_enc = read_linear(cur)?;
    let offer_freqs = read_matrix(cur)?;
    let offer_enc = read_linear(cur)?;
    let trick_enc = read_linear(cur)?;
    let trick_id_emb = read_matrix(cur)?;
    let fam_rule_enc = read_linear(cur)?;
    let type_emb = read_matrix(cur)?;
    let cond_fc1 = read_linear(cur)?;
    let cond_fc2 = read_linear(cur)?;
    let mut layers = Vec::with_capacity(arch.num_layers as usize);
    for _ in 0..arch.num_layers as usize {
        layers.push(read_block(cur, arch)?);
    }
    let final_ln = read_ln(cur)?;
    CpuEntityTrunk::new(
        status_freqs,
        status_enc,
        slot_freqs,
        slot_enc,
        offer_freqs,
        offer_enc,
        trick_enc,
        trick_id_emb,
        fam_rule_enc,
        type_emb,
        cond_fc1,
        cond_fc2,
        layers,
        final_ln,
        arch,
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

fn next_u64_det(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn rand_f32_det(state: &mut u64, scale: f32) -> f32 {
    let u = ((next_u64_det(state) >> 40) as f32) / ((1u64 << 24) as f32);
    (u * 2.0 - 1.0) * scale
}

fn seed_linear_det(lw: &mut LinearW, state: &mut u64) {
    let scale = 0.25 / (lw.in_dim as f32).sqrt();
    for w in &mut lw.w {
        *w = rand_f32_det(state, scale);
    }
    for b in &mut lw.b {
        *b = rand_f32_det(state, 0.08);
    }
}

fn seed_matrix_det(m: &mut MatrixW, state: &mut u64, scale: f32) {
    for v in &mut m.data {
        *v = rand_f32_det(state, scale);
    }
}

fn seed_ln_det(ln: &mut LayerNormW, state: &mut u64) {
    for w in &mut ln.w {
        *w = 1.0 + rand_f32_det(state, 0.2);
    }
    for b in &mut ln.b {
        *b = rand_f32_det(state, 0.1);
    }
}

fn seed_trunk_det(trunk: &mut CpuEntityTrunk, state: &mut u64) {
    seed_matrix_det(&mut trunk.status_freqs, state, 2.0);
    seed_linear_det(&mut trunk.status_enc, state);
    seed_matrix_det(&mut trunk.slot_freqs, state, 2.0);
    seed_linear_det(&mut trunk.slot_enc, state);
    seed_matrix_det(&mut trunk.offer_freqs, state, 2.0);
    seed_linear_det(&mut trunk.offer_enc, state);
    seed_linear_det(&mut trunk.trick_enc, state);
    seed_matrix_det(&mut trunk.trick_id_emb, state, 0.1);
    seed_linear_det(&mut trunk.fam_rule_enc, state);
    seed_matrix_det(&mut trunk.type_emb, state, 0.1);
    seed_linear_det(&mut trunk.cond_fc1, state);
    seed_linear_det(&mut trunk.cond_fc2, state);
    for blk in &mut trunk.layers {
        seed_linear_det(&mut blk.ada_proj, state);
        seed_linear_det(&mut blk.attn_qkv, state);
        seed_linear_det(&mut blk.attn_out, state);
        seed_linear_det(&mut blk.ffn_w12, state);
        seed_linear_det(&mut blk.ffn_w3, state);
    }
    seed_ln_det(&mut trunk.final_ln, state);
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL_ARCH: ModelArch = ModelArch {
        d_model: 64,
        num_layers: 2,
        attn_heads: 4,
        ffn_dim: 128,
        pair_head_hidden: 32,
        critic_head_hidden: 64,
        fourier_freqs: 4,
    };

    fn synthetic_obs_and_mask(seed: &mut u64, phase_idx: usize) -> (Vec<f32>, Vec<bool>) {
        let mut obs = vec![0.0f32; OBS_DIM];
        obs[phase_idx] = 1.0;
        for v in &mut obs[6..STATUS_DIM] {
            *v = rand_f32_det(seed, 0.8);
        }
        obs[24] = if phase_idx.is_multiple_of(2) {
            1.0
        } else {
            0.0
        };
        obs[53] = if phase_idx == 5 { 1.0 } else { 0.0 };

        let mut mask = vec![false; NUM_ACTIONS];
        match phase_idx {
            0 => {
                mask[0] = true;
                mask[1] = true;
            }
            1 => {
                for s in 0..3 {
                    let sb = SLOTS_OFFSET + s * SLOT_DIM;
                    obs[sb + SLOT_INTACT_OFFSET] = 1.0;
                    for j in 0..SLOT_DIM {
                        if j != SLOT_INTACT_OFFSET {
                            obs[sb + j] = rand_f32_det(seed, 0.6);
                        }
                    }
                }
                for t in [0usize, 3, 5, 7, 1, 2] {
                    let tb = TRICKS_OFFSET + t * TRICK_DIM;
                    obs[tb + TRICK_PRESENT_OFFSET] = 1.0;
                    for j in 1..TRICK_DIM {
                        obs[tb + j] = rand_f32_det(seed, 0.6);
                    }
                }
                mask[2] = true;
                mask[3] = true;
                mask[9..24].fill(true);
            }
            2 => {
                for s in 0..2 {
                    let sb = SLOTS_OFFSET + s * SLOT_DIM;
                    obs[sb + SLOT_INTACT_OFFSET] = 1.0;
                    for j in 0..SLOT_DIM {
                        if j != SLOT_INTACT_OFFSET {
                            obs[sb + j] = rand_f32_det(seed, 0.6);
                        }
                    }
                    mask[24 + s] = true;
                }
            }
            3 => {
                for t in 0..4 {
                    let tb = TRICKS_OFFSET + t * TRICK_DIM;
                    obs[tb + TRICK_PRESENT_OFFSET] = 1.0;
                    for j in 1..TRICK_DIM {
                        obs[tb + j] = rand_f32_det(seed, 0.6);
                    }
                    mask[27 + t] = true;
                }
                mask[37] = true;
                mask[41] = true;
            }
            4 => {
                for r in 0..2 {
                    let fb = FAM_RULES_OFFSET + r * FAM_RULE_DIM;
                    obs[fb + FAM_RULE_PRESENT_OFFSET] = 1.0;
                    for j in 1..FAM_RULE_DIM {
                        obs[fb + j] = rand_f32_det(seed, 0.6);
                    }
                }
                mask[42] = true;
                mask[43] = true;
            }
            _ => {
                for k in 0..3 {
                    let ob = OFFERS_OFFSET + k * OFFER_DIM;
                    obs[ob + OFFER_PRESENT_OFFSET] = 1.0;
                    for j in 1..OFFER_DIM {
                        obs[ob + j] = rand_f32_det(seed, 0.6);
                    }
                }
                for t in 0..NUM_ACTIVE_TRICKS {
                    let tb = TRICKS_OFFSET + t * TRICK_DIM;
                    obs[tb + TRICK_PRESENT_OFFSET] = 1.0;
                    for j in 1..TRICK_DIM {
                        obs[tb + j] = rand_f32_det(seed, 0.6);
                    }
                }
                mask[44] = true;
                mask[45] = true;
                mask[46] = true;
                mask[47] = true;
            }
        }
        (obs, mask)
    }

    #[test]
    fn pukey_save_load_roundtrip_and_checksum_rejection_both_arches() {
        let tmp_dir = std::env::temp_dir().join("pukey_v11_roundtrip_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        for (tag, arch) in [
            ("v11_default", ModelArch::V11_DEFAULT),
            ("small", SMALL_ARCH),
        ] {
            let net = CpuNet::new_deterministic_for_test_with_arch(arch);
            let path = tmp_dir.join(format!("{tag}.pukey"));
            let _csum = net.save_pukey(&path).unwrap();
            assert_eq!(
                std::fs::metadata(&path).unwrap().len() as usize,
                arch.expected_pukey_bytes().unwrap()
            );
            let reloaded = CpuNet::load_pukey(&path).unwrap();
            assert_eq!(net, reloaded);

            let mut bytes = std::fs::read(&path).unwrap();
            let mid = bytes.len() / 2;
            bytes[mid] ^= 0x01;
            let bad_path = tmp_dir.join(format!("{tag}_corrupt.pukey"));
            std::fs::write(&bad_path, &bytes).unwrap();
            assert!(CpuNet::load_pukey(&bad_path).is_err());
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn pukey_header_validation_rejects_invalid_model_arch() {
        let tmp_dir = std::env::temp_dir().join("pukey_v11_bad_header");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let net = CpuNet::new_deterministic_for_test_with_arch(SMALL_ARCH);
        let base_path = tmp_dir.join("base.pukey");
        net.save_pukey(&base_path).unwrap();
        let base_bytes = std::fs::read(&base_path).unwrap();

        for (field_idx, bad_val) in [
            (8usize, 0u32),
            (8, 1025),
            (9, 25),
            (10, 3),
            (14, 0),
            (14, 33),
        ] {
            let mut b = base_bytes.clone();
            let off = 12 + field_idx * 4;
            b[off..off + 4].copy_from_slice(&bad_val.to_le_bytes());
            let new_csum = fnv1a64(&b[..b.len() - 8]);
            let end = b.len();
            b[end - 8..end].copy_from_slice(&new_csum.to_le_bytes());
            let bad_p = tmp_dir.join(format!("bad_{field_idx}_{bad_val}.pukey"));
            std::fs::write(&bad_p, &b).unwrap();
            assert!(
                CpuNet::load_pukey(&bad_p).is_err(),
                "expected rejection for field {field_idx} = {bad_val}"
            );
        }

        // Legacy PUKEYWT1 magic rejected.
        let mut legacy = base_bytes.clone();
        legacy[..8].copy_from_slice(b"PUKEYWT1");
        let leg_p = tmp_dir.join("legacy.pukey");
        std::fs::write(&leg_p, &legacy).unwrap();
        assert!(CpuNet::load_pukey(&leg_p).is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn scalar_and_blas_parity_both_arches() {
        let mut seed = 0xfeed_face_1234_5678u64;
        let batch = 30usize;
        let mut obs_flat = Vec::with_capacity(batch * OBS_DIM);
        let mut mask_flat = Vec::with_capacity(batch * NUM_ACTIONS);
        for i in 0..batch {
            let (o, m) = synthetic_obs_and_mask(&mut seed, i % 6);
            obs_flat.extend_from_slice(&o);
            mask_flat.extend_from_slice(&m);
        }

        for arch in [ModelArch::V11_DEFAULT, SMALL_ARCH] {
            let net = CpuNet::new_deterministic_for_test_with_arch(arch);
            let mut sc = CpuScratch::new();
            let mut lp_s = vec![0.0f32; batch * NUM_ACTIONS];
            let mut v_s = vec![0.0f32; batch];
            let mut pr_s = vec![0.0f32; batch];
            let mut pc_s = vec![0.0f32; batch];
            let mut pnd_s = vec![0.0f32; batch];
            for i in 0..batch {
                let (v, pr, pc, pnd) = net.infer_full_one(
                    &obs_flat[i * OBS_DIM..(i + 1) * OBS_DIM],
                    &mask_flat[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    &mut lp_s[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS],
                    &mut sc,
                );
                assert!(pnd >= 0.0 && pnd <= pc + 1e-6 && pc <= 1.0);
                v_s[i] = v;
                pr_s[i] = pr;
                pc_s[i] = pc;
                pnd_s[i] = pnd;
            }

            let mut lp_b = vec![0.0f32; batch * NUM_ACTIONS];
            let mut v_b = vec![0.0f32; batch];
            let mut pr_b = vec![0.0f32; batch];
            let mut pc_b = vec![0.0f32; batch];
            let mut pnd_b = vec![0.0f32; batch];
            net.infer_batch_full_seq(
                &obs_flat, &mask_flat, batch, &mut lp_b, &mut v_b, &mut pr_b, &mut pc_b, &mut pnd_b,
            );

            for i in 0..batch * NUM_ACTIONS {
                assert!(
                    (lp_s[i] - lp_b[i]).abs() < 1e-4,
                    "actor mismatch arch={arch:?} idx={i}: scalar={} blas={}",
                    lp_s[i],
                    lp_b[i]
                );
            }
            for i in 0..batch {
                assert!((v_s[i] - v_b[i]).abs() < 1e-3);
                assert!((pr_s[i] - pr_b[i]).abs() < 1e-4);
                assert!((pc_s[i] - pc_b[i]).abs() < 1e-4);
                assert!((pnd_s[i] - pnd_b[i]).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn same_thread_interleaved_multi_arch_tls_safety() {
        let mut seed = 0xabcd_ef01_2345_6789u64;
        let (obs, mask) = synthetic_obs_and_mask(&mut seed, 1);
        let obs2: Vec<f32> = obs.iter().chain(obs.iter()).copied().collect();
        let mask2: Vec<bool> = mask.iter().chain(mask.iter()).copied().collect();

        let big = CpuNet::new_deterministic_for_test_with_arch(ModelArch::V11_DEFAULT);
        let small = CpuNet::new_deterministic_for_test_with_arch(SMALL_ARCH);

        let mut big_lp_ref = vec![0.0f32; NUM_ACTIONS * 2];
        let mut small_lp_ref = vec![0.0f32; NUM_ACTIONS * 2];
        big.infer_batch_actor_seq(&obs2, &mask2, 2, &mut big_lp_ref);
        small.infer_batch_actor_seq(&obs2, &mask2, 2, &mut small_lp_ref);

        let mut big_lp = vec![0.0f32; NUM_ACTIONS * 2];
        let mut small_lp = vec![0.0f32; NUM_ACTIONS * 2];
        for _ in 0..3 {
            big.infer_batch_actor_seq(&obs2, &mask2, 2, &mut big_lp);
            assert_eq!(big_lp, big_lp_ref);
            small.infer_batch_actor_seq(&obs2, &mask2, 2, &mut small_lp);
            assert_eq!(small_lp, small_lp_ref);
        }
    }

    #[test]
    fn pukey_bounds_oversized_and_truncated_payloads_rejected() {
        let tmp_dir = std::env::temp_dir().join("pukey_v11_bounds");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let net = CpuNet::new_deterministic_for_test_with_arch(SMALL_ARCH);
        let path = tmp_dir.join("ok.pukey");
        net.save_pukey(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();

        let trunc = tmp_dir.join("trunc.pukey");
        std::fs::write(&trunc, &bytes[..bytes.len() - 1]).unwrap();
        assert!(CpuNet::load_pukey(&trunc).is_err());

        let padded = tmp_dir.join("padded.pukey");
        let mut pb = bytes.clone();
        pb.push(0);
        std::fs::write(&padded, &pb).unwrap();
        assert!(CpuNet::load_pukey(&padded).is_err());

        let tiny = tmp_dir.join("tiny.pukey");
        std::fs::write(&tiny, [0u8; 8]).unwrap();
        assert!(CpuNet::load_pukey(&tiny).is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn pukey_directory_rejected() {
        let tmp_dir = std::env::temp_dir().join("pukey_v11_dir_reject");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        assert!(CpuNet::load_pukey(&tmp_dir).is_err());
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn from_parts_validates_trunks_and_heads() {
        let net = CpuNet::new_deterministic_for_test_with_arch(SMALL_ARCH);
        let mut bad_board = net.actor_board.clone();
        bad_board.out_dim = 3;
        bad_board.w.resize(3 * bad_board.in_dim, 0.0);
        bad_board.b.resize(3, 0.0);
        assert!(
            CpuNet::from_parts(
                net.actor_trunk.clone(),
                bad_board,
                net.actor_trick_family.clone(),
                net.actor_pair_fc1.clone(),
                net.actor_pair_fc2.clone(),
                net.actor_slot_fc1.clone(),
                net.actor_slot_fc2.clone(),
                net.actor_discard_trick_fc1.clone(),
                net.actor_discard_trick_fc2.clone(),
                net.actor_discard_buff.clone(),
                net.actor_fam_rule.clone(),
                net.actor_shop_decision.clone(),
                net.actor_offer_fc1.clone(),
                net.actor_offer_fc2.clone(),
                net.critic_trunk.clone(),
                net.value_fc1.clone(),
                net.value_fc2.clone(),
                net.survival_fc1.clone(),
                net.survival_fc2.clone(),
            )
            .is_err()
        );

        let small_critic = CpuNet::new_deterministic_for_test_with_arch(ModelArch::V11_DEFAULT);
        assert!(
            CpuNet::from_parts(
                net.actor_trunk.clone(),
                net.actor_board.clone(),
                net.actor_trick_family.clone(),
                net.actor_pair_fc1.clone(),
                net.actor_pair_fc2.clone(),
                net.actor_slot_fc1.clone(),
                net.actor_slot_fc2.clone(),
                net.actor_discard_trick_fc1.clone(),
                net.actor_discard_trick_fc2.clone(),
                net.actor_discard_buff.clone(),
                net.actor_fam_rule.clone(),
                net.actor_shop_decision.clone(),
                net.actor_offer_fc1.clone(),
                net.actor_offer_fc2.clone(),
                small_critic.critic_trunk,
                net.value_fc1.clone(),
                net.value_fc2.clone(),
                net.survival_fc1.clone(),
                net.survival_fc2.clone(),
            )
            .is_err()
        );
    }

    #[test]
    fn same_d_model_varying_widths_tls_safety() {
        let arch_b = ModelArch {
            ffn_dim: 256,
            pair_head_hidden: 48,
            critic_head_hidden: 96,
            fourier_freqs: 6,
            ..SMALL_ARCH
        };
        let mut seed = 0x9999_1111_2222_3333u64;
        let (obs, mask) = synthetic_obs_and_mask(&mut seed, 5);
        let obs2: Vec<f32> = obs.iter().chain(obs.iter()).copied().collect();
        let mask2: Vec<bool> = mask.iter().chain(mask.iter()).copied().collect();

        let na = CpuNet::new_deterministic_for_test_with_arch(SMALL_ARCH);
        let nb = CpuNet::new_deterministic_for_test_with_arch(arch_b);
        let mut a_ref = vec![0.0f32; NUM_ACTIONS * 2];
        let mut b_ref = vec![0.0f32; NUM_ACTIONS * 2];
        na.infer_batch_actor_seq(&obs2, &mask2, 2, &mut a_ref);
        nb.infer_batch_actor_seq(&obs2, &mask2, 2, &mut b_ref);

        let mut a_out = vec![0.0f32; NUM_ACTIONS * 2];
        let mut b_out = vec![0.0f32; NUM_ACTIONS * 2];
        na.infer_batch_actor_seq(&obs2, &mask2, 2, &mut a_out);
        nb.infer_batch_actor_seq(&obs2, &mask2, 2, &mut b_out);
        assert_eq!(a_out, a_ref);
        assert_eq!(b_out, b_ref);
    }
}
