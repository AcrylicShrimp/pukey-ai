#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int kObsDim = 398;
constexpr int kGlobalDim = 182;
constexpr int kSlotDim = 24;
constexpr int kSlotIntactOff = 12;
constexpr int kOfferDim = 48;
constexpr int kOfferPresentOff = 0;
constexpr int kNumActions = 48;
constexpr int kValueBins = 65;
constexpr int kMaxAttnHeads = 16;
constexpr int kMaxHeadDim = 64;
constexpr int kMaxMoeExperts = 16;
constexpr float kNegMask = -1.0e9f;

__global__ void build_tokens_kernel(
    const float* __restrict__ obs,
    const float* __restrict__ tok_g,
    const float* __restrict__ tok_s,
    const float* __restrict__ tok_o,
    float* __restrict__ out_tokens,
    uint8_t* __restrict__ out_valid,
    int batch,
    int entity_dim) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const size_t b_sz = static_cast<size_t>(b);
  if (tid < 7) {
    uint8_t v = 1;
    if (tid >= 1 && tid <= 3) {
      int s = tid - 1;
      v = obs[b_sz * kObsDim + kGlobalDim + s * kSlotDim + kSlotIntactOff] > 0.5f ? 1 : 0;
    } else if (tid >= 4) {
      int o = tid - 4;
      v = obs[b_sz * kObsDim + kGlobalDim + 3 * kSlotDim + o * kOfferDim + kOfferPresentOff] > 0.5f
              ? 1
              : 0;
    }
    sv[tid] = v;
    out_valid[b_sz * 7 + tid] = v;
  }
  __syncthreads();

  const int row_elems = 7 * entity_dim;
  const size_t ed = static_cast<size_t>(entity_dim);
  float* dst = out_tokens + b_sz * static_cast<size_t>(row_elems);
  for (int idx = tid; idx < row_elems; idx += blockDim.x) {
    const int t = idx / entity_dim;
    const int d = idx % entity_dim;
    float val = 0.0f;
    if (t == 0) {
      val = tok_g[b_sz * ed + d];
    } else if (t <= 3) {
      val = sv[t] ? tok_s[(b_sz * 3 + static_cast<size_t>(t - 1)) * ed + d] : 0.0f;
    } else {
      val = sv[t] ? tok_o[(b_sz * 3 + static_cast<size_t>(t - 4)) * ed + d] : 0.0f;
    }
    dst[idx] = val;
  }
}

// 1-2 warps per batch row: threads 0..(AttnHeads * 7 - 1) compute (head = tid / 7, q_pos = tid % 7).
template <int EntityDim, int AttnHeads>
__global__ void attn7_kernel(
    const float* __restrict__ qkv,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_ctx,
    int batch) {
  static_assert(EntityDim % AttnHeads == 0, "EntityDim must be divisible by AttnHeads");
  constexpr int HeadDim = EntityDim / AttnHeads;
  constexpr int QkvStride = 3 * EntityDim;
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const size_t b_sz = static_cast<size_t>(b);
  if (tid < 7) {
    sv[tid] = tok_valid[b_sz * 7 + tid];
  }
  __syncthreads();
  if (tid >= AttnHeads * 7) return;

  const int h = tid / 7;
  const int qi = tid - h * 7;
  const float scale = rsqrtf(static_cast<float>(HeadDim));
  const float* row_qkv = qkv + b_sz * static_cast<size_t>(7 * QkvStride);
  const float* q_ptr = row_qkv + qi * QkvStride + h * HeadDim;

  float q_reg[HeadDim];
  #pragma unroll
  for (int d = 0; d < HeadDim; ++d) {
    q_reg[d] = q_ptr[d];
  }

  float scores[7];
  float max_s = -1.0e30f;
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    float s;
    if (sv[ki]) {
      const float* k_ptr = row_qkv + ki * QkvStride + EntityDim + h * HeadDim;
      float dot = 0.0f;
      #pragma unroll
      for (int d = 0; d < HeadDim; ++d) {
        dot = fmaf(q_reg[d], k_ptr[d], dot);
      }
      s = dot * scale;
    } else {
      s = kNegMask;
    }
    scores[ki] = s;
    if (s > max_s) max_s = s;
  }

  float sum = 0.0f;
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    float e = expf(scores[ki] - max_s);
    scores[ki] = e;
    sum += e;
  }
  const float inv_sum = 1.0f / sum;

  float acc[HeadDim];
  #pragma unroll
  for (int d = 0; d < HeadDim; ++d) {
    acc[d] = 0.0f;
  }
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    const float w = scores[ki] * inv_sum;
    const float* v_ptr = row_qkv + ki * QkvStride + 2 * EntityDim + h * HeadDim;
    #pragma unroll
    for (int d = 0; d < HeadDim; ++d) {
      acc[d] = fmaf(w, v_ptr[d], acc[d]);
    }
  }

  float* dst =
      out_ctx + (b_sz * 7 + static_cast<size_t>(qi)) * static_cast<size_t>(EntityDim) + h * HeadDim;
  #pragma unroll
  for (int d = 0; d < HeadDim; ++d) {
    dst[d] = acc[d];
  }
}

__global__ void attn7_generic_kernel(
    const float* __restrict__ qkv,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_ctx,
    int batch,
    int entity_dim,
    int attn_heads) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const size_t b_sz = static_cast<size_t>(b);
  if (tid < 7) {
    sv[tid] = tok_valid[b_sz * 7 + tid];
  }
  __syncthreads();
  if (tid >= attn_heads * 7) return;

  const int head_dim = entity_dim / attn_heads;
  if (head_dim <= 0 || head_dim > kMaxHeadDim) return;
  const int qkv_stride = 3 * entity_dim;
  const int h = tid / 7;
  const int qi = tid - h * 7;
  const float scale = rsqrtf(static_cast<float>(head_dim));
  const float* row_qkv = qkv + b_sz * static_cast<size_t>(7 * qkv_stride);
  const float* q_ptr = row_qkv + qi * qkv_stride + h * head_dim;

  float q_reg[kMaxHeadDim];
  for (int d = 0; d < head_dim; ++d) {
    q_reg[d] = q_ptr[d];
  }

  float scores[7];
  float max_s = -1.0e30f;
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    float s;
    if (sv[ki]) {
      const float* k_ptr = row_qkv + ki * qkv_stride + entity_dim + h * head_dim;
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        dot = fmaf(q_reg[d], k_ptr[d], dot);
      }
      s = dot * scale;
    } else {
      s = kNegMask;
    }
    scores[ki] = s;
    if (s > max_s) max_s = s;
  }

  float sum = 0.0f;
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    float e = expf(scores[ki] - max_s);
    scores[ki] = e;
    sum += e;
  }
  const float inv_sum = 1.0f / sum;

  float acc[kMaxHeadDim];
  for (int d = 0; d < head_dim; ++d) {
    acc[d] = 0.0f;
  }
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    const float w = scores[ki] * inv_sum;
    const float* v_ptr = row_qkv + ki * qkv_stride + 2 * entity_dim + h * head_dim;
    for (int d = 0; d < head_dim; ++d) {
      acc[d] = fmaf(w, v_ptr[d], acc[d]);
    }
  }

  float* dst = out_ctx + (b_sz * 7 + static_cast<size_t>(qi)) * static_cast<size_t>(entity_dim) +
               h * head_dim;
  for (int d = 0; d < head_dim; ++d) {
    dst[d] = acc[d];
  }
}

__global__ void residual_mask_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b_in,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out,
    int batch,
    int entity_dim) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const size_t b_sz = static_cast<size_t>(b);
  if (tid < 7) {
    sv[tid] = tok_valid[b_sz * 7 + tid];
  }
  __syncthreads();
  const int row_elems = 7 * entity_dim;
  const size_t base = b_sz * static_cast<size_t>(row_elems);
  for (int idx = tid; idx < row_elems; idx += blockDim.x) {
    const int t = idx / entity_dim;
    out[base + idx] = sv[t] ? (a[base + idx] + b_in[base + idx]) : 0.0f;
  }
}

__global__ void entity_pool_cat_kernel(
    const float* __restrict__ obs,
    const float* __restrict__ tokens,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_cat,
    int batch,
    int entity_dim) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const size_t b_sz = static_cast<size_t>(b);
  if (tid < 7) {
    sv[tid] = tok_valid[b_sz * 7 + tid];
  }
  __syncthreads();

  const int cat_dim = kGlobalDim + 5 * entity_dim;
  float* dst = out_cat + b_sz * static_cast<size_t>(cat_dim);
  const float* row_obs = obs + b_sz * static_cast<size_t>(kObsDim);
  for (int d = tid; d < kGlobalDim; d += blockDim.x) {
    dst[d] = row_obs[d];
  }
  const float* row_tok = tokens + b_sz * static_cast<size_t>(7 * entity_dim);
  for (int d = tid; d < entity_dim; d += blockDim.x) {
    dst[kGlobalDim + d] = row_tok[d];

    int sc = 0;
    float ss = 0.0f;
    float sm = kNegMask;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
      if (sv[1 + s]) {
        float v = row_tok[(1 + s) * entity_dim + d];
        sc += 1;
        ss += v;
        if (v > sm) sm = v;
      }
    }
    dst[kGlobalDim + entity_dim + d] = sc > 0 ? (ss / static_cast<float>(sc)) : 0.0f;
    dst[kGlobalDim + 2 * entity_dim + d] = sc > 0 ? sm : 0.0f;

    int oc = 0;
    float os = 0.0f;
    float om = kNegMask;
    #pragma unroll
    for (int o = 0; o < 3; ++o) {
      if (sv[4 + o]) {
        float v = row_tok[(4 + o) * entity_dim + d];
        oc += 1;
        os += v;
        if (v > om) om = v;
      }
    }
    dst[kGlobalDim + 3 * entity_dim + d] = oc > 0 ? (os / static_cast<float>(oc)) : 0.0f;
    dst[kGlobalDim + 4 * entity_dim + d] = oc > 0 ? om : 0.0f;
  }
}

__global__ void moe_gate_silu_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ fc1_out,
    float* __restrict__ out_comb,
    int batch,
    int hidden_dim,
    int moe_experts,
    int moe_expert_dim) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ float sg[kMaxMoeExperts];
  const int tid = threadIdx.x;
  const size_t b_sz = static_cast<size_t>(b);
  if (tid == 0) {
    const float* rl = router_logits + b_sz * static_cast<size_t>(moe_experts);
    float mx = rl[0];
    for (int k = 1; k < moe_experts; ++k) {
      if (rl[k] > mx) mx = rl[k];
    }
    float p[kMaxMoeExperts];
    float s = 0.0f;
    for (int k = 0; k < moe_experts; ++k) {
      p[k] = expf(rl[k] - mx);
      s += p[k];
    }
    const float inv_s = 1.0f / s;
    float sq = 0.0f;
    for (int k = 0; k < moe_experts; ++k) {
      p[k] *= inv_s;
      sq = fmaf(p[k], p[k], sq);
    }
    const float inv_l2 = 1.0f / sqrtf(fmaxf(sq, 1.0e-12f));
    for (int k = 0; k < moe_experts; ++k) {
      sg[k] = p[k] * inv_l2;
    }
  }
  __syncthreads();

  const int moe_total_dim = hidden_dim + moe_experts * moe_expert_dim;
  const size_t base = b_sz * static_cast<size_t>(moe_total_dim);
  for (int j = tid; j < moe_total_dim; j += blockDim.x) {
    const float x = fc1_out[base + j];
    const float act = x / (1.0f + expf(-x));
    const float g = (j < hidden_dim) ? 1.0f : sg[(j - hidden_dim) / moe_expert_dim];
    out_comb[base + j] = act * g;
  }
}

__device__ __forceinline__ void masked_lsm_small(
    const float* logits,
    const uint8_t* m,
    int n,
    float* dst) {
  float mx = -1.0e30f;
  for (int i = 0; i < n; ++i) {
    float v = m[i] ? logits[i] : kNegMask;
    if (v > mx) mx = v;
  }
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    float v = m[i] ? logits[i] : kNegMask;
    sum += expf(v - mx);
  }
  float lse = mx + logf(sum);
  for (int i = 0; i < n; ++i) {
    float v = m[i] ? logits[i] : kNegMask;
    dst[i] = v - lse;
  }
}

__global__ void actor_heads_lsm_kernel(
    const float* __restrict__ raw_b,
    const float* __restrict__ raw_tf,
    const float* __restrict__ raw_slot,
    const float* __restrict__ raw_disc,
    const float* __restrict__ raw_fr,
    const float* __restrict__ raw_sd,
    const float* __restrict__ raw_off,
    const uint8_t* __restrict__ mask,
    float* __restrict__ out_lp,
    int batch) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch) return;

  const uint8_t* m = mask + b * kNumActions;
  float* dst = out_lp + b * kNumActions;

  // 1. BoardReroll (0..2)
  float lp_board[2];
  masked_lsm_small(raw_b + b * 2, m, 2, lp_board);
  dst[0] = m[0] ? lp_board[0] : kNegMask;
  dst[1] = m[1] ? lp_board[1] : kNegMask;

  // 2. TrickPhase (2..24)
  uint8_t fam_mask[12];
  #pragma unroll
  for (int i = 0; i < 7; ++i) fam_mask[i] = m[2 + i];
  #pragma unroll
  for (int f = 0; f < 5; ++f) {
    fam_mask[7 + f] = (m[9 + f * 3] | m[9 + f * 3 + 1] | m[9 + f * 3 + 2]) ? 1 : 0;
  }
  float fam_lp[12];
  masked_lsm_small(raw_tf + b * 12, fam_mask, 12, fam_lp);
  #pragma unroll
  for (int i = 0; i < 7; ++i) {
    dst[2 + i] = m[2 + i] ? fam_lp[i] : kNegMask;
  }
  const float* slot_row = raw_slot + b * 18;  // [3 slots x 6 heads]
  #pragma unroll
  for (int f = 0; f < 5; ++f) {
    float s_logits[3] = {slot_row[f], slot_row[6 + f], slot_row[12 + f]};
    float s_lp[3];
    masked_lsm_small(s_logits, m + 9 + f * 3, 3, s_lp);
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
      int a = 9 + f * 3 + s;
      dst[a] = m[a] ? (fam_lp[7 + f] + s_lp[s]) : kNegMask;
    }
  }

  // 3. SelectGlass (24..27)
  float sg_logits[3] = {slot_row[5], slot_row[11], slot_row[17]};
  float sg_lp[3];
  masked_lsm_small(sg_logits, m + 24, 3, sg_lp);
  #pragma unroll
  for (int s = 0; s < 3; ++s) {
    dst[24 + s] = m[24 + s] ? sg_lp[s] : kNegMask;
  }

  // 4. DiscardExcess (27..42)
  float disc_lp[15];
  masked_lsm_small(raw_disc + b * 15, m + 27, 15, disc_lp);
  #pragma unroll
  for (int i = 0; i < 15; ++i) {
    dst[27 + i] = m[27 + i] ? disc_lp[i] : kNegMask;
  }

  // 5. FamRuleSuggest (42..44)
  float fr_lp[2];
  masked_lsm_small(raw_fr + b * 2, m + 42, 2, fr_lp);
  dst[42] = m[42] ? fr_lp[0] : kNegMask;
  dst[43] = m[43] ? fr_lp[1] : kNegMask;

  // 6. SoulShop (44..48)
  uint8_t sd_mask[2] = {static_cast<uint8_t>((m[44] | m[45] | m[46]) ? 1 : 0), m[47]};
  float sd_lp[2];
  masked_lsm_small(raw_sd + b * 2, sd_mask, 2, sd_lp);
  float off_lp[3];
  masked_lsm_small(raw_off + b * 3, m + 44, 3, off_lp);
  #pragma unroll
  for (int o = 0; o < 3; ++o) {
    dst[44 + o] = m[44 + o] ? (sd_lp[0] + off_lp[o]) : kNegMask;
  }
  dst[47] = m[47] ? sd_lp[1] : kNegMask;
}

__global__ void critic_pack_kernel(
    const float* __restrict__ v_logits,
    const float* __restrict__ bin_centers,
    const float* __restrict__ surv_logits,
    float* __restrict__ out_crit,
    int batch) {
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= batch) return;

  const float* vl = v_logits + b * kValueBins;
  float mx = vl[0];
  for (int k = 1; k < kValueBins; ++k) {
    if (vl[k] > mx) mx = vl[k];
  }
  float sum = 0.0f;
  float weighted = 0.0f;
  for (int k = 0; k < kValueBins; ++k) {
    float e = expf(vl[k] - mx);
    sum += e;
    weighted = fmaf(e, bin_centers[k], weighted);
  }
  reinterpret_cast<float4*>(out_crit)[b] = make_float4(
      weighted / sum,
      1.0f / (1.0f + expf(-surv_logits[b * 3])),
      1.0f / (1.0f + expf(-surv_logits[b * 3 + 1])),
      1.0f / (1.0f + expf(-surv_logits[b * 3 + 2])));
}

}  // namespace

extern "C" {

cudaError_t pukey_launch_build_tokens(
    const float* obs,
    const float* tok_g,
    const float* tok_s,
    const float* tok_o,
    float* out_tokens,
    uint8_t* out_valid,
    int batch,
    int entity_dim,
    cudaStream_t stream) {
  if (entity_dim <= 0) return cudaErrorInvalidValue;
  if (batch <= 0) return cudaSuccess;
  build_tokens_kernel<<<batch, 256, 0, stream>>>(
      obs, tok_g, tok_s, tok_o, out_tokens, out_valid, batch, entity_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_attn7(
    const float* qkv,
    const uint8_t* tok_valid,
    float* out_ctx,
    int batch,
    int entity_dim,
    int attn_heads,
    cudaStream_t stream) {
  if (entity_dim <= 0 || attn_heads <= 0 || attn_heads > kMaxAttnHeads ||
      entity_dim % attn_heads != 0 || (entity_dim / attn_heads) > kMaxHeadDim) {
    return cudaErrorInvalidValue;
  }
  if (batch <= 0) return cudaSuccess;
  if (entity_dim == 64 && attn_heads == 4) {
    attn7_kernel<64, 4><<<batch, 32, 0, stream>>>(qkv, tok_valid, out_ctx, batch);
  } else if (entity_dim == 128 && attn_heads == 8) {
    attn7_kernel<128, 8><<<batch, 64, 0, stream>>>(qkv, tok_valid, out_ctx, batch);
  } else if (entity_dim == 128 && attn_heads == 4) {
    attn7_kernel<128, 4><<<batch, 32, 0, stream>>>(qkv, tok_valid, out_ctx, batch);
  } else {
    const int threads = ((attn_heads * 7 + 31) / 32) * 32;
    attn7_generic_kernel<<<batch, threads, 0, stream>>>(
        qkv, tok_valid, out_ctx, batch, entity_dim, attn_heads);
  }
  return cudaGetLastError();
}

cudaError_t pukey_launch_residual_mask(
    const float* a,
    const float* b_in,
    const uint8_t* tok_valid,
    float* out,
    int batch,
    int entity_dim,
    cudaStream_t stream) {
  if (entity_dim <= 0) return cudaErrorInvalidValue;
  if (batch <= 0) return cudaSuccess;
  residual_mask_kernel<<<batch, 256, 0, stream>>>(
      a, b_in, tok_valid, out, batch, entity_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_entity_pool_cat(
    const float* obs,
    const float* tokens,
    const uint8_t* tok_valid,
    float* out_cat,
    int batch,
    int entity_dim,
    cudaStream_t stream) {
  if (entity_dim <= 0) return cudaErrorInvalidValue;
  if (batch <= 0) return cudaSuccess;
  entity_pool_cat_kernel<<<batch, 256, 0, stream>>>(
      obs, tokens, tok_valid, out_cat, batch, entity_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_moe_gate_silu(
    const float* router_logits,
    const float* fc1_out,
    float* out_comb,
    int batch,
    int hidden_dim,
    int moe_experts,
    int moe_expert_dim,
    cudaStream_t stream) {
  if (hidden_dim <= 0 || moe_experts < 1 || moe_experts > kMaxMoeExperts ||
      moe_expert_dim <= 0 || hidden_dim % moe_expert_dim != 0) {
    return cudaErrorInvalidValue;
  }
  if (batch <= 0) return cudaSuccess;
  moe_gate_silu_kernel<<<batch, 256, 0, stream>>>(
      router_logits, fc1_out, out_comb, batch, hidden_dim, moe_experts, moe_expert_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_actor_heads_lsm(
    const float* raw_b,
    const float* raw_tf,
    const float* raw_slot,
    const float* raw_disc,
    const float* raw_fr,
    const float* raw_sd,
    const float* raw_off,
    const uint8_t* mask,
    float* out_lp,
    int batch,
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  int blocks = (batch + 63) / 64;
  actor_heads_lsm_kernel<<<blocks, 64, 0, stream>>>(
      raw_b, raw_tf, raw_slot, raw_disc, raw_fr, raw_sd, raw_off, mask, out_lp, batch);
  return cudaGetLastError();
}

cudaError_t pukey_launch_critic_pack(
    const float* v_logits,
    const float* bin_centers,
    const float* surv_logits,
    float* out_crit,
    int batch,
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  int blocks = (batch + 63) / 64;
  critic_pack_kernel<<<blocks, 64, 0, stream>>>(v_logits, bin_centers, surv_logits, out_crit, batch);
  return cudaGetLastError();
}

}  // extern "C"
