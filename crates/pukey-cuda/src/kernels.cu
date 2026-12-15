#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int kObsDim = 398;
constexpr int kGlobalDim = 182;
constexpr int kSlotDim = 24;
constexpr int kSlotIntactOff = 12;
constexpr int kOfferDim = 48;
constexpr int kOfferPresentOff = 0;
constexpr int kEntityDim = 64;
constexpr int kNumActions = 48;
constexpr int kValueBins = 65;
constexpr float kNegMask = -1.0e9f;

__global__ void build_tokens_kernel(
    const float* __restrict__ obs,
    const float* __restrict__ tok_g,
    const float* __restrict__ tok_s,
    const float* __restrict__ tok_o,
    float* __restrict__ out_tokens,
    uint8_t* __restrict__ out_valid,
    int batch) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  if (tid < 7) {
    uint8_t v = 1;
    if (tid >= 1 && tid <= 3) {
      int s = tid - 1;
      v = obs[b * kObsDim + kGlobalDim + s * kSlotDim + kSlotIntactOff] > 0.5f ? 1 : 0;
    } else if (tid >= 4) {
      int o = tid - 4;
      v = obs[b * kObsDim + kGlobalDim + 3 * kSlotDim + o * kOfferDim + kOfferPresentOff] > 0.5f ? 1 : 0;
    }
    sv[tid] = v;
    out_valid[b * 7 + tid] = v;
  }
  __syncthreads();

  for (int idx = tid; idx < 7 * kEntityDim; idx += blockDim.x) {
    const int t = idx >> 6;
    const int d = idx & 63;
    float val = 0.0f;
    if (t == 0) {
      val = tok_g[b * kEntityDim + d];
    } else if (t <= 3) {
      val = sv[t] ? tok_s[(b * 3 + (t - 1)) * kEntityDim + d] : 0.0f;
    } else {
      val = sv[t] ? tok_o[(b * 3 + (t - 4)) * kEntityDim + d] : 0.0f;
    }
    out_tokens[b * (7 * kEntityDim) + idx] = val;
  }
}

// 1 warp (32 threads) per batch row: threads 0..27 compute (head = tid / 7, q_pos = tid % 7).
__global__ void attn7_kernel(
    const float* __restrict__ qkv,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_ctx,
    int batch) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  if (tid < 7) {
    sv[tid] = tok_valid[b * 7 + tid];
  }
  __syncthreads();
  if (tid >= 28) return;

  const int h = tid / 7;
  const int qi = tid - h * 7;
  const float* row_qkv = qkv + b * (7 * 192);
  const float* q_ptr = row_qkv + qi * 192 + h * 16;

  float q_reg[16];
  #pragma unroll
  for (int d = 0; d < 16; ++d) {
    q_reg[d] = q_ptr[d];
  }

  float scores[7];
  float max_s = -1.0e30f;
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    float s;
    if (sv[ki]) {
      const float* k_ptr = row_qkv + ki * 192 + 64 + h * 16;
      float dot = 0.0f;
      #pragma unroll
      for (int d = 0; d < 16; ++d) {
        dot = fmaf(q_reg[d], k_ptr[d], dot);
      }
      s = dot * 0.25f;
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

  float acc[16];
  #pragma unroll
  for (int d = 0; d < 16; ++d) {
    acc[d] = 0.0f;
  }
  #pragma unroll
  for (int ki = 0; ki < 7; ++ki) {
    const float w = scores[ki] * inv_sum;
    const float* v_ptr = row_qkv + ki * 192 + 128 + h * 16;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
      acc[d] = fmaf(w, v_ptr[d], acc[d]);
    }
  }

  float* dst = out_ctx + (b * 7 + qi) * kEntityDim + h * 16;
  #pragma unroll
  for (int d = 0; d < 16; ++d) {
    dst[d] = acc[d];
  }
}

__global__ void residual_mask_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b_in,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out,
    int batch) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  if (tid < 7) {
    sv[tid] = tok_valid[b * 7 + tid];
  }
  __syncthreads();
  const int base = b * (7 * kEntityDim);
  for (int idx = tid; idx < 7 * kEntityDim; idx += blockDim.x) {
    const int t = idx >> 6;
    out[base + idx] = sv[t] ? (a[base + idx] + b_in[base + idx]) : 0.0f;
  }
}

__global__ void entity_pool_cat_kernel(
    const float* __restrict__ obs,
    const float* __restrict__ tokens,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_cat,
    int batch) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  if (tid < 7) {
    sv[tid] = tok_valid[b * 7 + tid];
  }
  __syncthreads();

  float* dst = out_cat + b * (kGlobalDim + 5 * kEntityDim);
  if (tid < kGlobalDim) {
    dst[tid] = obs[b * kObsDim + tid];
  }
  if (tid < kEntityDim) {
    const int d = tid;
    const float* row_tok = tokens + b * (7 * kEntityDim);
    dst[kGlobalDim + d] = row_tok[d];

    int sc = 0;
    float ss = 0.0f;
    float sm = kNegMask;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
      if (sv[1 + s]) {
        float v = row_tok[(1 + s) * kEntityDim + d];
        sc += 1;
        ss += v;
        if (v > sm) sm = v;
      }
    }
    dst[kGlobalDim + kEntityDim + d] = sc > 0 ? (ss / static_cast<float>(sc)) : 0.0f;
    dst[kGlobalDim + 2 * kEntityDim + d] = sc > 0 ? sm : 0.0f;

    int oc = 0;
    float os = 0.0f;
    float om = kNegMask;
    #pragma unroll
    for (int o = 0; o < 3; ++o) {
      if (sv[4 + o]) {
        float v = row_tok[(4 + o) * kEntityDim + d];
        oc += 1;
        os += v;
        if (v > om) om = v;
      }
    }
    dst[kGlobalDim + 3 * kEntityDim + d] = oc > 0 ? (os / static_cast<float>(oc)) : 0.0f;
    dst[kGlobalDim + 4 * kEntityDim + d] = oc > 0 ? om : 0.0f;
  }
}

__global__ void moe_gate_silu_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ fc1_out,
    float* __restrict__ out_comb,
    int batch) {
  const int b = blockIdx.x;
  if (b >= batch) return;
  __shared__ float sg[4];
  const int tid = threadIdx.x;
  if (tid == 0) {
    const float* rl = router_logits + b * 4;
    float mx = rl[0];
    if (rl[1] > mx) mx = rl[1];
    if (rl[2] > mx) mx = rl[2];
    if (rl[3] > mx) mx = rl[3];
    float p[4];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      p[k] = expf(rl[k] - mx);
      s += p[k];
    }
    float inv_s = 1.0f / s;
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      p[k] *= inv_s;
      sq = fmaf(p[k], p[k], sq);
    }
    float inv_l2 = 1.0f / sqrtf(fmaxf(sq, 1.0e-12f));
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      sg[k] = p[k] * inv_l2;
    }
  }
  __syncthreads();

  const int base = b * 512;
  #pragma unroll
  for (int j = tid; j < 512; j += 256) {
    float x = fc1_out[base + j];
    float act = x / (1.0f + expf(-x));
    float g = (j < 256) ? 1.0f : sg[(j - 256) >> 6];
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
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  build_tokens_kernel<<<batch, 256, 0, stream>>>(obs, tok_g, tok_s, tok_o, out_tokens, out_valid, batch);
  return cudaGetLastError();
}

cudaError_t pukey_launch_attn7(
    const float* qkv,
    const uint8_t* tok_valid,
    float* out_ctx,
    int batch,
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  attn7_kernel<<<batch, 32, 0, stream>>>(qkv, tok_valid, out_ctx, batch);
  return cudaGetLastError();
}

cudaError_t pukey_launch_residual_mask(
    const float* a,
    const float* b_in,
    const uint8_t* tok_valid,
    float* out,
    int batch,
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  residual_mask_kernel<<<batch, 256, 0, stream>>>(a, b_in, tok_valid, out, batch);
  return cudaGetLastError();
}

cudaError_t pukey_launch_entity_pool_cat(
    const float* obs,
    const float* tokens,
    const uint8_t* tok_valid,
    float* out_cat,
    int batch,
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  entity_pool_cat_kernel<<<batch, 256, 0, stream>>>(obs, tokens, tok_valid, out_cat, batch);
  return cudaGetLastError();
}

cudaError_t pukey_launch_moe_gate_silu(
    const float* router_logits,
    const float* fc1_out,
    float* out_comb,
    int batch,
    cudaStream_t stream) {
  if (batch <= 0) return cudaSuccess;
  moe_gate_silu_kernel<<<batch, 256, 0, stream>>>(router_logits, fc1_out, out_comb, batch);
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
