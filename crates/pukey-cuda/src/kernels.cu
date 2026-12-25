#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int kObsDim = 420;
constexpr int kGlobalDim = 198;
constexpr int kSlotDim = 26;
constexpr int kSlotIntactOff = 12;
constexpr int kOfferDim = 48;
constexpr int kOfferPresentOff = 0;
constexpr int kNumActions = 48;
constexpr int kValueBins = 65;
constexpr int kMaxEntityDim = 512;
constexpr int kMaxHiddenDim = 2048;
constexpr int kMaxFfnDim = 4096;
constexpr int kMaxAttnHeads = 16;
constexpr int kMaxHeadDim = 64;
constexpr int64_t kMaxGridX = 2147483647LL;
constexpr float kNegMask = -1.0e9f;

inline unsigned int grid_x_for_rows(int64_t batch) {
  return static_cast<unsigned int>(batch < kMaxGridX ? batch : kMaxGridX);
}

inline unsigned int grid_x_for_blocks64(int64_t batch) {
  const int64_t blocks = (batch - 1LL) / 64LL + 1LL;
  return static_cast<unsigned int>(blocks < kMaxGridX ? blocks : kMaxGridX);
}

__global__ void build_tokens_kernel(
    const float* __restrict__ obs,
    const float* __restrict__ tok_g,
    const float* __restrict__ tok_s,
    const float* __restrict__ tok_o,
    float* __restrict__ out_tokens,
    uint8_t* __restrict__ out_valid,
    int64_t batch,
    int entity_dim) {
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const int64_t ed = static_cast<int64_t>(entity_dim);
  const int64_t row_elems = 7LL * ed;
  for (int64_t b = static_cast<int64_t>(blockIdx.x); b < batch; b += static_cast<int64_t>(gridDim.x)) {
    if (tid < 7) {
      uint8_t v = 1;
      if (tid >= 1 && tid <= 3) {
        int64_t s = static_cast<int64_t>(tid - 1);
        v = obs[b * kObsDim + kGlobalDim + s * kSlotDim + kSlotIntactOff] > 0.5f ? 1 : 0;
      } else if (tid >= 4) {
        int64_t o = static_cast<int64_t>(tid - 4);
        v = obs[b * kObsDim + kGlobalDim + 3LL * kSlotDim + o * kOfferDim + kOfferPresentOff] > 0.5f
                ? 1
                : 0;
      }
      sv[tid] = v;
      out_valid[b * 7LL + tid] = v;
    }
    __syncthreads();

    float* dst = out_tokens + b * row_elems;
    for (int64_t idx = tid; idx < row_elems; idx += blockDim.x) {
      const int64_t t = idx / ed;
      const int64_t d = idx % ed;
      float val = 0.0f;
      if (t == 0) {
        val = tok_g[b * ed + d];
      } else if (t <= 3) {
        val = sv[t] ? tok_s[(b * 3LL + (t - 1LL)) * ed + d] : 0.0f;
      } else {
        val = sv[t] ? tok_o[(b * 3LL + (t - 4LL)) * ed + d] : 0.0f;
      }
      dst[idx] = val;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void head_layer_norm(
    const float* src,
    const float* w,
    const float* b,
    float* dst,
    int dim) {
  float mean = 0.0f;
  for (int d = 0; d < dim; ++d) {
    mean += src[d];
  }
  mean /= static_cast<float>(dim);
  float var = 0.0f;
  for (int d = 0; d < dim; ++d) {
    const float diff = src[d] - mean;
    var = fmaf(diff, diff, var);
  }
  const float inv_std = rsqrtf(var / static_cast<float>(dim) + 1.0e-5f);
  for (int d = 0; d < dim; ++d) {
    dst[d] = fmaf((src[d] - mean) * inv_std, w[d], b[d]);
  }
}

// 1-2 warps per batch row: threads 0..(AttnHeads * 7 - 1) compute (head = tid / 7, q_pos = tid % 7).
template <int EntityDim, int AttnHeads>
__global__ void attn7_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_ln_w,
    const float* __restrict__ q_ln_b,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ k_ln_b,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_ctx,
    int64_t batch) {
  static_assert(EntityDim % AttnHeads == 0, "EntityDim must be divisible by AttnHeads");
  constexpr int HeadDim = EntityDim / AttnHeads;
  constexpr int64_t Ed64 = static_cast<int64_t>(EntityDim);
  constexpr int64_t QkvStride = 3LL * Ed64;
  __shared__ uint8_t sv[7];
  __shared__ float sk[AttnHeads][7][HeadDim];
  const int tid = threadIdx.x;
  const int h = tid / 7;
  const int qi = tid - h * 7;
  const float scale = rsqrtf(static_cast<float>(HeadDim));

  for (int64_t b = static_cast<int64_t>(blockIdx.x); b < batch; b += static_cast<int64_t>(gridDim.x)) {
    if (tid < 7) {
      sv[tid] = tok_valid[b * 7LL + tid];
    }
    __syncthreads();

    const bool any_valid = (sv[0] | sv[1] | sv[2] | sv[3] | sv[4] | sv[5] | sv[6]) != 0;
    const float* row_qkv = qkv + b * (7LL * QkvStride);
    float q_reg[HeadDim];
    if (tid < AttnHeads * 7) {
      if (any_valid) {
        const float* q_ptr =
            row_qkv + static_cast<int64_t>(qi) * QkvStride + static_cast<int64_t>(h * HeadDim);
        head_layer_norm(q_ptr, q_ln_w, q_ln_b, q_reg, HeadDim);
        if (sv[qi]) {
          head_layer_norm(q_ptr + Ed64, k_ln_w, k_ln_b, sk[h][qi], HeadDim);
        }
      }
    }
    __syncthreads();

    if (tid < AttnHeads * 7) {
      float acc[HeadDim];
      #pragma unroll
      for (int d = 0; d < HeadDim; ++d) {
        acc[d] = 0.0f;
      }

      if (any_valid) {
        float scores[7];
        float max_s = -INFINITY;
        #pragma unroll
        for (int ki = 0; ki < 7; ++ki) {
          float s;
          if (sv[ki]) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < HeadDim; ++d) {
              dot = fmaf(q_reg[d], sk[h][ki][d], dot);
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
          const float e = expf(scores[ki] - max_s);
          scores[ki] = e;
          sum += e;
        }

        const float inv_sum = 1.0f / sum;
        #pragma unroll
        for (int ki = 0; ki < 7; ++ki) {
          const float w = scores[ki] * inv_sum;
          const float* v_ptr = row_qkv + static_cast<int64_t>(ki) * QkvStride + 2LL * Ed64 +
                               static_cast<int64_t>(h * HeadDim);
          #pragma unroll
          for (int d = 0; d < HeadDim; ++d) {
            acc[d] = fmaf(w, v_ptr[d], acc[d]);
          }
        }
      }

      float* dst = out_ctx + (b * 7LL + static_cast<int64_t>(qi)) * Ed64 +
                   static_cast<int64_t>(h * HeadDim);
      #pragma unroll
      for (int d = 0; d < HeadDim; ++d) {
        dst[d] = acc[d];
      }
    }
    __syncthreads();
  }
}

__global__ void attn7_generic_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_ln_w,
    const float* __restrict__ q_ln_b,
    const float* __restrict__ k_ln_w,
    const float* __restrict__ k_ln_b,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_ctx,
    int64_t batch,
    int entity_dim,
    int attn_heads) {
  const int head_dim = entity_dim / attn_heads;
  if (head_dim <= 0 || head_dim > kMaxHeadDim) return;
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const int64_t ed = static_cast<int64_t>(entity_dim);
  const int64_t hd = static_cast<int64_t>(head_dim);
  const int64_t qkv_stride = 3LL * ed;
  const int h = tid / 7;
  const int qi = tid - h * 7;
  const float scale = rsqrtf(static_cast<float>(head_dim));

  for (int64_t b = static_cast<int64_t>(blockIdx.x); b < batch; b += static_cast<int64_t>(gridDim.x)) {
    if (tid < 7) {
      sv[tid] = tok_valid[b * 7LL + tid];
    }
    __syncthreads();

    if (tid < attn_heads * 7) {
      const bool any_valid = (sv[0] | sv[1] | sv[2] | sv[3] | sv[4] | sv[5] | sv[6]) != 0;
      float acc[kMaxHeadDim];
      for (int d = 0; d < head_dim; ++d) {
        acc[d] = 0.0f;
      }

      if (any_valid) {
        const float* row_qkv = qkv + b * (7LL * qkv_stride);
        const float* q_ptr =
            row_qkv + static_cast<int64_t>(qi) * qkv_stride + static_cast<int64_t>(h) * hd;

        float q_reg[kMaxHeadDim];
        float k_reg[kMaxHeadDim];
        head_layer_norm(q_ptr, q_ln_w, q_ln_b, q_reg, head_dim);

        float scores[7];
        float max_s = -INFINITY;
        #pragma unroll
        for (int ki = 0; ki < 7; ++ki) {
          float s;
          if (sv[ki]) {
            const float* k_ptr = row_qkv + static_cast<int64_t>(ki) * qkv_stride + ed +
                                 static_cast<int64_t>(h) * hd;
            head_layer_norm(k_ptr, k_ln_w, k_ln_b, k_reg, head_dim);
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
              dot = fmaf(q_reg[d], k_reg[d], dot);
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
          const float e = expf(scores[ki] - max_s);
          scores[ki] = e;
          sum += e;
        }

        const float inv_sum = 1.0f / sum;
        #pragma unroll
        for (int ki = 0; ki < 7; ++ki) {
          const float w = scores[ki] * inv_sum;
          const float* v_ptr = row_qkv + static_cast<int64_t>(ki) * qkv_stride + 2LL * ed +
                               static_cast<int64_t>(h) * hd;
          for (int d = 0; d < head_dim; ++d) {
            acc[d] = fmaf(w, v_ptr[d], acc[d]);
          }
        }
      }

      float* dst = out_ctx + (b * 7LL + static_cast<int64_t>(qi)) * ed +
                   static_cast<int64_t>(h) * hd;
      for (int d = 0; d < head_dim; ++d) {
        dst[d] = acc[d];
      }
    }
    __syncthreads();
  }
}

__global__ void residual_mask_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b_in,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out,
    int64_t batch,
    int entity_dim) {
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const int64_t ed = static_cast<int64_t>(entity_dim);
  const int64_t row_elems = 7LL * ed;
  for (int64_t b = static_cast<int64_t>(blockIdx.x); b < batch; b += static_cast<int64_t>(gridDim.x)) {
    if (tid < 7) {
      sv[tid] = tok_valid[b * 7LL + tid];
    }
    __syncthreads();
    const int64_t base = b * row_elems;
    for (int64_t idx = tid; idx < row_elems; idx += blockDim.x) {
      const int64_t t = idx / ed;
      out[base + idx] = sv[t] ? (a[base + idx] + b_in[base + idx]) : 0.0f;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void pool3_mean_max(
    const float* row_tok,
    const uint8_t* valid,
    int64_t ed,
    int64_t d,
    float* out_mean,
    float* out_max) {
  int cnt = 0;
  float sum = 0.0f;
  float mx = -INFINITY;
  #pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (valid[i]) {
      const float v = row_tok[static_cast<int64_t>(i) * ed + d];
      cnt += 1;
      sum += v;
      mx = fmaxf(mx, v);
    } else {
      mx = fmaxf(mx, kNegMask);
    }
  }
  *out_mean = cnt > 0 ? (sum / static_cast<float>(cnt)) : 0.0f;
  *out_max = cnt > 0 ? mx : 0.0f;
}

__global__ void entity_pool_cat_kernel(
    const float* __restrict__ obs,
    const float* __restrict__ tokens,
    const uint8_t* __restrict__ tok_valid,
    float* __restrict__ out_cat,
    int64_t batch,
    int entity_dim) {
  __shared__ uint8_t sv[7];
  const int tid = threadIdx.x;
  const int64_t ed = static_cast<int64_t>(entity_dim);
  const int64_t cat_dim = static_cast<int64_t>(kGlobalDim) + 5LL * ed;
  for (int64_t b = static_cast<int64_t>(blockIdx.x); b < batch; b += static_cast<int64_t>(gridDim.x)) {
    if (tid < 7) {
      sv[tid] = tok_valid[b * 7LL + tid];
    }
    __syncthreads();

    float* dst = out_cat + b * cat_dim;
    const float* row_obs = obs + b * static_cast<int64_t>(kObsDim);
    for (int64_t d = tid; d < kGlobalDim; d += blockDim.x) {
      dst[d] = row_obs[d];
    }
    const float* row_tok = tokens + b * (7LL * ed);
    for (int64_t d = tid; d < ed; d += blockDim.x) {
      dst[kGlobalDim + d] = row_tok[d];
      pool3_mean_max(
          row_tok + ed,
          sv + 1,
          ed,
          d,
          &dst[kGlobalDim + ed + d],
          &dst[kGlobalDim + 2LL * ed + d]);
      pool3_mean_max(
          row_tok + 4LL * ed,
          sv + 4,
          ed,
          d,
          &dst[kGlobalDim + 3LL * ed + d],
          &dst[kGlobalDim + 4LL * ed + d]);
    }
    __syncthreads();
  }
}

__global__ void swiglu_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int64_t batch,
    int ffn_dim) {
  const int64_t fd = static_cast<int64_t>(ffn_dim);
  const int64_t total = batch * fd;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       idx < total;
       idx += stride) {
    const int64_t b = idx / fd;
    const int64_t d = idx - b * fd;
    const int64_t row_base = b * (2LL * fd);
    const float g = gate_up[row_base + d];
    const float u = gate_up[row_base + fd + d];
    out[idx] = (g / (1.0f + expf(-g))) * u;
  }
}

__device__ __forceinline__ void masked_lsm_small(
    const float* logits,
    const uint8_t* m,
    int n,
    float* dst) {
  float mx = -INFINITY;
  for (int i = 0; i < n; ++i) {
    float v = m[i] ? logits[i] : kNegMask;
    if (v > mx) mx = v;
  }
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    float v = m[i] ? logits[i] : kNegMask;
    sum += expf(v - mx);
  }
  const float log_sum = logf(sum);
  for (int i = 0; i < n; ++i) {
    float v = m[i] ? logits[i] : kNegMask;
    dst[i] = (v - mx) - log_sum;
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
    int64_t batch) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t b = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       b < batch;
       b += stride) {
    const uint8_t* m = mask + b * static_cast<int64_t>(kNumActions);
    float* dst = out_lp + b * static_cast<int64_t>(kNumActions);

    // 1. BoardReroll (0..2)
    float lp_board[2];
    masked_lsm_small(raw_b + b * 2LL, m, 2, lp_board);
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
    masked_lsm_small(raw_tf + b * 12LL, fam_mask, 12, fam_lp);
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
      dst[2 + i] = m[2 + i] ? fam_lp[i] : kNegMask;
    }
    const float* slot_row = raw_slot + b * 18LL;  // [3 slots x 6 heads]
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
    masked_lsm_small(raw_disc + b * 15LL, m + 27, 15, disc_lp);
    #pragma unroll
    for (int i = 0; i < 15; ++i) {
      dst[27 + i] = m[27 + i] ? disc_lp[i] : kNegMask;
    }

    // 5. FamRuleSuggest (42..44)
    float fr_lp[2];
    masked_lsm_small(raw_fr + b * 2LL, m + 42, 2, fr_lp);
    dst[42] = m[42] ? fr_lp[0] : kNegMask;
    dst[43] = m[43] ? fr_lp[1] : kNegMask;

    // 6. SoulShop (44..48)
    uint8_t sd_mask[2] = {static_cast<uint8_t>((m[44] | m[45] | m[46]) ? 1 : 0), m[47]};
    float sd_lp[2];
    masked_lsm_small(raw_sd + b * 2LL, sd_mask, 2, sd_lp);
    float off_lp[3];
    masked_lsm_small(raw_off + b * 3LL, m + 44, 3, off_lp);
    #pragma unroll
    for (int o = 0; o < 3; ++o) {
      dst[44 + o] = m[44 + o] ? (sd_lp[0] + off_lp[o]) : kNegMask;
    }
    dst[47] = m[47] ? sd_lp[1] : kNegMask;
  }
}

__global__ void critic_pack_kernel(
    const float* __restrict__ v_logits,
    const float* __restrict__ bin_centers,
    const float* __restrict__ surv_logits,
    float* __restrict__ out_crit,
    int64_t batch) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  for (int64_t b = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                     static_cast<int64_t>(threadIdx.x);
       b < batch;
       b += stride) {
    const float* vl = v_logits + b * static_cast<int64_t>(kValueBins);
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
    const int64_t surv_base = b * 3LL;
    const int64_t out_base = b * 4LL;
    const float pc = 1.0f / (1.0f + expf(-surv_logits[surv_base + 1]));
    const float pnd_cond = 1.0f / (1.0f + expf(-surv_logits[surv_base + 2]));
    out_crit[out_base + 0] = weighted / sum;
    out_crit[out_base + 1] = 1.0f / (1.0f + expf(-surv_logits[surv_base + 0]));
    out_crit[out_base + 2] = pc;
    out_crit[out_base + 3] = pc * pnd_cond;
  }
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
    int64_t batch,
    int entity_dim,
    cudaStream_t stream) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim) return cudaErrorInvalidValue;
  if (batch == 0) return cudaSuccess;
  build_tokens_kernel<<<grid_x_for_rows(batch), 256, 0, stream>>>(
      obs, tok_g, tok_s, tok_o, out_tokens, out_valid, batch, entity_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_attn7(
    const float* qkv,
    const float* q_ln_w,
    const float* q_ln_b,
    const float* k_ln_w,
    const float* k_ln_b,
    const uint8_t* tok_valid,
    float* out_ctx,
    int64_t batch,
    int entity_dim,
    int attn_heads,
    cudaStream_t stream) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim || attn_heads <= 0 ||
      attn_heads > kMaxAttnHeads || entity_dim % attn_heads != 0 ||
      (entity_dim / attn_heads) > kMaxHeadDim) {
    return cudaErrorInvalidValue;
  }
  if (batch == 0) return cudaSuccess;
  const unsigned int grid = grid_x_for_rows(batch);
  if (entity_dim == 64 && attn_heads == 4) {
    attn7_kernel<64, 4><<<grid, 32, 0, stream>>>(
        qkv, q_ln_w, q_ln_b, k_ln_w, k_ln_b, tok_valid, out_ctx, batch);
  } else if (entity_dim == 128 && attn_heads == 8) {
    attn7_kernel<128, 8><<<grid, 64, 0, stream>>>(
        qkv, q_ln_w, q_ln_b, k_ln_w, k_ln_b, tok_valid, out_ctx, batch);
  } else if (entity_dim == 128 && attn_heads == 4) {
    attn7_kernel<128, 4><<<grid, 32, 0, stream>>>(
        qkv, q_ln_w, q_ln_b, k_ln_w, k_ln_b, tok_valid, out_ctx, batch);
  } else {
    const int threads = ((attn_heads * 7 + 31) / 32) * 32;
    attn7_generic_kernel<<<grid, threads, 0, stream>>>(
        qkv, q_ln_w, q_ln_b, k_ln_w, k_ln_b, tok_valid, out_ctx, batch, entity_dim, attn_heads);
  }
  return cudaGetLastError();
}

cudaError_t pukey_launch_residual_mask(
    const float* a,
    const float* b_in,
    const uint8_t* tok_valid,
    float* out,
    int64_t batch,
    int entity_dim,
    cudaStream_t stream) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim) return cudaErrorInvalidValue;
  if (batch == 0) return cudaSuccess;
  residual_mask_kernel<<<grid_x_for_rows(batch), 256, 0, stream>>>(
      a, b_in, tok_valid, out, batch, entity_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_entity_pool_cat(
    const float* obs,
    const float* tokens,
    const uint8_t* tok_valid,
    float* out_cat,
    int64_t batch,
    int entity_dim,
    cudaStream_t stream) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim) return cudaErrorInvalidValue;
  if (batch == 0) return cudaSuccess;
  entity_pool_cat_kernel<<<grid_x_for_rows(batch), 256, 0, stream>>>(
      obs, tokens, tok_valid, out_cat, batch, entity_dim);
  return cudaGetLastError();
}

cudaError_t pukey_launch_swiglu(
    const float* gate_up,
    float* out,
    int64_t batch,
    int ffn_dim,
    cudaStream_t stream) {
  if (batch < 0 || ffn_dim <= 0 || ffn_dim > kMaxFfnDim) {
    return cudaErrorInvalidValue;
  }
  if (batch == 0) return cudaSuccess;
  const int64_t total = batch * static_cast<int64_t>(ffn_dim);
  const int64_t blocks = (total - 1LL) / 256LL + 1LL;
  const unsigned int grid = static_cast<unsigned int>(blocks < kMaxGridX ? blocks : kMaxGridX);
  swiglu_kernel<<<grid, 256, 0, stream>>>(gate_up, out, batch, ffn_dim);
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
    int64_t batch,
    cudaStream_t stream) {
  if (batch < 0) return cudaErrorInvalidValue;
  if (batch == 0) return cudaSuccess;
  actor_heads_lsm_kernel<<<grid_x_for_blocks64(batch), 64, 0, stream>>>(
      raw_b, raw_tf, raw_slot, raw_disc, raw_fr, raw_sd, raw_off, mask, out_lp, batch);
  return cudaGetLastError();
}

cudaError_t pukey_launch_critic_pack(
    const float* v_logits,
    const float* bin_centers,
    const float* surv_logits,
    float* out_crit,
    int64_t batch,
    cudaStream_t stream) {
  if (batch < 0) return cudaErrorInvalidValue;
  if (batch == 0) return cudaSuccess;
  critic_pack_kernel<<<grid_x_for_blocks64(batch), 64, 0, stream>>>(
      v_logits, bin_centers, surv_logits, out_crit, batch);
  return cudaGetLastError();
}

}  // extern "C"
