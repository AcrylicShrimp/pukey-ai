#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <exception>

namespace {

constexpr int kMaxEntityDim = 512;
constexpr int kMaxHiddenDim = 2048;
constexpr int kMaxAttnHeads = 16;
constexpr int kMaxHeadDim = 64;
constexpr int kMaxMoeExperts = 16;

struct PukeyStreamScope {
  c10::cuda::CUDAGuard dev_guard;
  c10::cuda::CUDAStream prev_stream;
  c10::cuda::CUDAStream side_stream;
  c10::cuda::CUDAStreamGuard guard;

  explicit PukeyStreamScope(int dev_idx)
      : dev_guard(static_cast<c10::DeviceIndex>(dev_idx)),
        prev_stream(c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx))),
        side_stream(c10::cuda::getStreamFromPool(false, static_cast<c10::DeviceIndex>(dev_idx))),
        guard(side_stream) {
    at::cuda::CUDAEvent ev;
    ev.record(prev_stream);
    ev.block(side_stream);
  }

  ~PukeyStreamScope() {
    try {
      at::cuda::CUDAEvent ev;
      ev.record(side_stream);
      ev.block(prev_stream);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "~PukeyStreamScope failed: %s\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "~PukeyStreamScope failed: unknown C++ exception\n");
    }
  }
};

struct PukeyStream {
  c10::cuda::CUDAStream stream;
  explicit PukeyStream(int dev_idx)
      : stream(c10::cuda::getStreamFromPool(false, static_cast<c10::DeviceIndex>(dev_idx))) {}
};

struct PukeyStreamGuardBox {
  c10::cuda::CUDAStreamGuard guard;
  explicit PukeyStreamGuardBox(c10::cuda::CUDAStream s) : guard(s) {}
};

struct PukeyEvent {
  int dev_idx = 0;
  cudaEvent_t ev = nullptr;

  explicit PukeyEvent(int dev_idx_) : dev_idx(dev_idx_) {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) {
      std::fprintf(
          stderr, "cudaEventCreateWithFlags(dev=%d) failed: %s\n", dev_idx, cudaGetErrorString(err));
      ev = nullptr;
    }
  }

  ~PukeyEvent() {
    if (ev) {
      try {
        c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
        cudaError_t err = cudaEventDestroy(ev);
        if (err != cudaSuccess) {
          std::fprintf(
              stderr, "cudaEventDestroy(dev=%d) failed: %s\n", dev_idx, cudaGetErrorString(err));
        }
      } catch (const std::exception& e) {
        std::fprintf(stderr, "~PukeyEvent failed: %s\n", e.what());
      } catch (...) {
        std::fprintf(stderr, "~PukeyEvent failed: unknown C++ exception\n");
      }
    }
  }
};

struct PukeyAutocastBf16Guard {
  bool prev_enabled;
  at::ScalarType prev_dtype;
  bool prev_cache;

  PukeyAutocastBf16Guard()
      : prev_enabled(at::autocast::is_autocast_enabled(at::kCUDA)),
        prev_dtype(at::autocast::get_autocast_dtype(at::kCUDA)),
        prev_cache(at::autocast::is_autocast_cache_enabled()) {
    at::autocast::clear_cache();
    at::autocast::set_autocast_cache_enabled(false);
    at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
    at::autocast::set_autocast_enabled(at::kCUDA, true);
  }

  ~PukeyAutocastBf16Guard() {
    try {
      at::autocast::clear_cache();
      at::autocast::set_autocast_enabled(at::kCUDA, prev_enabled);
      at::autocast::set_autocast_dtype(at::kCUDA, prev_dtype);
      at::autocast::set_autocast_cache_enabled(prev_cache);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "~PukeyAutocastBf16Guard failed: %s\n", e.what());
    } catch (...) {
      std::fprintf(stderr, "~PukeyAutocastBf16Guard failed: unknown C++ exception\n");
    }
  }
};

}  // namespace

extern "C" {

struct PukeyPoolId {
  uint64_t a;
  uint64_t b;
};

void pukey_cuda_enable_tf32() {
  try {
    at::globalContext().setAllowTF32CuBLAS(true);
    at::globalContext().setAllowTF32CuDNN(true);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_enable_tf32 failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_enable_tf32 failed: unknown C++ exception\n");
  }
}

PukeyPoolId pukey_cuda_graph_pool_handle() {
  try {
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    auto id = at::cuda::graph_pool_handle();
    return PukeyPoolId{static_cast<uint64_t>(id.first), static_cast<uint64_t>(id.second)};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_graph_pool_handle failed: %s\n", e.what());
    return PukeyPoolId{0, 0};
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_graph_pool_handle failed: unknown C++ exception\n");
    return PukeyPoolId{0, 0};
  }
}

void* pukey_cuda_graph_new() {
  try {
    return new at::cuda::CUDAGraph();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_graph_new failed: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_graph_new failed: unknown C++ exception\n");
    return nullptr;
  }
}

void pukey_cuda_graph_drop(void* g) {
  if (!g) return;
  try {
    delete static_cast<at::cuda::CUDAGraph*>(g);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_graph_drop failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_graph_drop failed: unknown C++ exception\n");
  }
}

void* pukey_cuda_side_stream_enter(int dev_idx) {
  try {
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    return new PukeyStreamScope(dev_idx);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_side_stream_enter failed: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_side_stream_enter failed: unknown C++ exception\n");
    return nullptr;
  }
}

void pukey_cuda_side_stream_exit(void* s) {
  if (!s) return;
  try {
    delete static_cast<PukeyStreamScope*>(s);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_side_stream_exit failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_side_stream_exit failed: unknown C++ exception\n");
  }
}

int pukey_cuda_graph_capture_begin(void* g, PukeyPoolId pool) {
  try {
    at::cuda::MempoolId_t mp{
        static_cast<at::cuda::CaptureId_t>(pool.a),
        static_cast<at::cuda::CaptureId_t>(pool.b),
    };
    static_cast<at::cuda::CUDAGraph*>(g)->capture_begin(mp, cudaStreamCaptureModeThreadLocal);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_graph_capture_begin failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_graph_capture_begin failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_graph_capture_end(void* g) {
  try {
    static_cast<at::cuda::CUDAGraph*>(g)->capture_end();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_graph_capture_end failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_graph_capture_end failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_graph_replay(void* g) {
  try {
    static_cast<at::cuda::CUDAGraph*>(g)->replay();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_graph_replay failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_graph_replay failed: unknown C++ exception\n");
    return 1;
  }
}

void* pukey_cuda_stream_new(int dev_idx) {
  try {
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    return new PukeyStream(dev_idx);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_stream_new failed: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_stream_new failed: unknown C++ exception\n");
    return nullptr;
  }
}

void pukey_cuda_stream_drop(void* s) {
  if (!s) return;
  try {
    delete static_cast<PukeyStream*>(s);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_stream_drop failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_stream_drop failed: unknown C++ exception\n");
  }
}

void* pukey_cuda_stream_guard_enter(void* s) {
  try {
    auto* ps = static_cast<PukeyStream*>(s);
    return new PukeyStreamGuardBox(ps->stream);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_stream_guard_enter failed: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_stream_guard_enter failed: unknown C++ exception\n");
    return nullptr;
  }
}

void pukey_cuda_stream_guard_exit(void* g) {
  if (!g) return;
  try {
    delete static_cast<PukeyStreamGuardBox*>(g);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_stream_guard_exit failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_stream_guard_exit failed: unknown C++ exception\n");
  }
}

int pukey_cuda_stream_sync_current(int dev_idx) {
  if (dev_idx < 0) return 1;
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaStreamSynchronize(st.stream());
    if (err != cudaSuccess) {
      std::fprintf(
          stderr, "cudaStreamSynchronize(dev=%d) failed: %s\n", dev_idx, cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_stream_sync_current failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_stream_sync_current failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_device_synchronize(int dev_idx) {
  if (dev_idx < 0) return 1;
  try {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      std::fprintf(
          stderr, "cudaDeviceSynchronize(dev=%d) failed: %s\n", dev_idx, cudaGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_device_synchronize failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_device_synchronize failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_event_create(int dev_idx, void** out_ev) {
  if (!out_ev || dev_idx < 0) return 1;
  *out_ev = nullptr;
  try {
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    auto* pe = new PukeyEvent(dev_idx);
    if (!pe->ev) {
      delete pe;
      return 1;
    }
    *out_ev = pe;
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_event_create failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_event_create failed: unknown C++ exception\n");
    return 1;
  }
}

void pukey_cuda_event_drop(void* e) {
  if (!e) return;
  try {
    delete static_cast<PukeyEvent*>(e);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "pukey_cuda_event_drop failed: %s\n", ex.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_event_drop failed: unknown C++ exception\n");
  }
}

int pukey_cuda_event_record_current(void* e, int dev_idx) {
  if (!e || dev_idx < 0) return 1;
  try {
    auto* pe = static_cast<PukeyEvent*>(e);
    if (pe->dev_idx != dev_idx) {
      std::fprintf(
          stderr,
          "pukey_cuda_event_record_current device mismatch: event dev=%d vs record dev=%d\n",
          pe->dev_idx,
          dev_idx);
      return 1;
    }
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaEventRecord(pe->ev, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaEventRecord failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "pukey_cuda_event_record_current failed: %s\n", ex.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_event_record_current failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_event_wait_current(void* e, int dev_idx) {
  if (!e || dev_idx < 0) return 1;
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaStreamWaitEvent(st.stream(), static_cast<PukeyEvent*>(e)->ev, 0);
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaStreamWaitEvent failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "pukey_cuda_event_wait_current failed: %s\n", ex.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_event_wait_current failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_event_sync(void* e) {
  if (!e) return 1;
  try {
    auto* pe = static_cast<PukeyEvent*>(e);
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(pe->dev_idx));
    cudaError_t err = cudaEventSynchronize(pe->ev);
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaEventSynchronize failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "pukey_cuda_event_sync failed: %s\n", ex.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_event_sync failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_event_query(void* e) {
  if (!e) return -1;
  try {
    auto* pe = static_cast<PukeyEvent*>(e);
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(pe->dev_idx));
    cudaError_t err = cudaEventQuery(pe->ev);
    if (err == cudaSuccess) {
      return 1;
    }
    if (err == cudaErrorNotReady) {
      return 0;
    }
    std::fprintf(stderr, "cudaEventQuery failed: %s\n", cudaGetErrorString(err));
    return -1;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "pukey_cuda_event_query failed: %s\n", ex.what());
    return -1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_event_query failed: unknown C++ exception\n");
    return -1;
  }
}

void* pukey_cuda_autocast_bf16_enter() {
  try {
    return new PukeyAutocastBf16Guard();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_autocast_bf16_enter failed: %s\n", e.what());
    return nullptr;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_autocast_bf16_enter failed: unknown C++ exception\n");
    return nullptr;
  }
}

void pukey_cuda_autocast_bf16_exit(void* g) {
  if (!g) return;
  try {
    delete static_cast<PukeyAutocastBf16Guard*>(g);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_autocast_bf16_exit failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_autocast_bf16_exit failed: unknown C++ exception\n");
  }
}

bool pukey_cuda_autocast_disable_enter() {
  try {
    bool prev = at::autocast::is_autocast_enabled(at::kCUDA);
    at::autocast::set_autocast_enabled(at::kCUDA, false);
    return prev;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_autocast_disable_enter failed: %s\n", e.what());
    return false;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_autocast_disable_enter failed: unknown C++ exception\n");
    return false;
  }
}

void pukey_cuda_autocast_disable_exit(bool prev_enabled) {
  try {
    at::autocast::set_autocast_enabled(at::kCUDA, prev_enabled);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_autocast_disable_exit failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_autocast_disable_exit failed: unknown C++ exception\n");
  }
}

void* pukey_cuda_host_alloc_pinned(size_t bytes) {
  if (bytes == 0) return nullptr;
  void* ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "cudaHostAlloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
    return nullptr;
  }
  return ptr;
}

void pukey_cuda_host_free_pinned(void* ptr) {
  if (!ptr) return;
  cudaError_t err = cudaFreeHost(ptr);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "cudaFreeHost failed: %s\n", cudaGetErrorString(err));
  }
}

int pukey_cuda_memcpy_h2d_async(void* dst_gpu, const void* src_host, size_t bytes, int dev_idx) {
  if (bytes == 0) return 0;
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaMemcpyAsync(dst_gpu, src_host, bytes, cudaMemcpyHostToDevice, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaMemcpyAsync(H2D, %zu) failed: %s\n", bytes, cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_memcpy_h2d_async failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_memcpy_h2d_async failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_memcpy_d2h_async(void* dst_host, const void* src_gpu, size_t bytes, int dev_idx) {
  if (bytes == 0) return 0;
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaMemcpyAsync(dst_host, src_gpu, bytes, cudaMemcpyDeviceToHost, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaMemcpyAsync(D2H, %zu) failed: %s\n", bytes, cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_memcpy_d2h_async failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_memcpy_d2h_async failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_memcpy_d2h_sync(void* dst_host, const void* src_gpu, size_t bytes, int dev_idx) {
  if (bytes == 0) return 0;
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = cudaMemcpyAsync(dst_host, src_gpu, bytes, cudaMemcpyDeviceToHost, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaMemcpyAsync(D2H sync, %zu) failed: %s\n", bytes, cudaGetErrorString(err));
      return 1;
    }
    err = cudaStreamSynchronize(st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "cudaStreamSynchronize(D2H) failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_memcpy_d2h_sync failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_memcpy_d2h_sync failed: unknown C++ exception\n");
    return 1;
  }
}

#ifdef PUKEY_HAS_CUDA_KERNELS
cudaError_t pukey_launch_build_tokens(
    const float* obs, const float* tok_g, const float* tok_s, const float* tok_o,
    float* out_tokens, uint8_t* out_valid, int64_t batch, int entity_dim, cudaStream_t stream);
cudaError_t pukey_launch_attn7(
    const float* qkv, const uint8_t* tok_valid, float* out_ctx, int64_t batch,
    int entity_dim, int attn_heads, cudaStream_t stream);
cudaError_t pukey_launch_residual_mask(
    const float* a, const float* b_in, const uint8_t* tok_valid, float* out, int64_t batch,
    int entity_dim, cudaStream_t stream);
cudaError_t pukey_launch_entity_pool_cat(
    const float* obs, const float* tokens, const uint8_t* tok_valid, float* out_cat, int64_t batch,
    int entity_dim, cudaStream_t stream);
cudaError_t pukey_launch_moe_gate_silu(
    const float* router_logits, const float* fc1_out, float* out_comb, int64_t batch,
    int hidden_dim, int moe_experts, int moe_expert_dim, cudaStream_t stream);
cudaError_t pukey_launch_actor_heads_lsm(
    const float* raw_b, const float* raw_tf, const float* raw_slot, const float* raw_disc,
    const float* raw_fr, const float* raw_sd, const float* raw_off, const uint8_t* mask,
    float* out_lp, int64_t batch, cudaStream_t stream);
cudaError_t pukey_launch_critic_pack(
    const float* v_logits, const float* bin_centers, const float* surv_logits, float* out_crit,
    int64_t batch, cudaStream_t stream);

int pukey_cuda_build_tokens(
    const float* obs, const float* tok_g, const float* tok_s, const float* tok_o,
    float* out_tokens, uint8_t* out_valid, int64_t batch, int entity_dim, int dev_idx) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim) {
    std::fprintf(
        stderr,
        "pukey_cuda_build_tokens invalid batch=%lld entity_dim=%d\n",
        static_cast<long long>(batch),
        entity_dim);
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_build_tokens(
        obs, tok_g, tok_s, tok_o, out_tokens, out_valid, batch, entity_dim, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_build_tokens failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_build_tokens failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_build_tokens failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_attn7(
    const float* qkv, const uint8_t* tok_valid, float* out_ctx, int64_t batch,
    int entity_dim, int attn_heads, int dev_idx) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim || attn_heads <= 0 ||
      attn_heads > kMaxAttnHeads || entity_dim % attn_heads != 0 ||
      (entity_dim / attn_heads) > kMaxHeadDim) {
    std::fprintf(
        stderr,
        "pukey_cuda_attn7 invalid batch=%lld entity_dim=%d attn_heads=%d\n",
        static_cast<long long>(batch),
        entity_dim,
        attn_heads);
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_attn7(
        qkv, tok_valid, out_ctx, batch, entity_dim, attn_heads, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_attn7 failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_attn7 failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_attn7 failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_residual_mask(
    const float* a, const float* b_in, const uint8_t* tok_valid, float* out, int64_t batch,
    int entity_dim, int dev_idx) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim) {
    std::fprintf(
        stderr,
        "pukey_cuda_residual_mask invalid batch=%lld entity_dim=%d\n",
        static_cast<long long>(batch),
        entity_dim);
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_residual_mask(
        a, b_in, tok_valid, out, batch, entity_dim, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_residual_mask failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_residual_mask failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_residual_mask failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_entity_pool_cat(
    const float* obs, const float* tokens, const uint8_t* tok_valid, float* out_cat, int64_t batch,
    int entity_dim, int dev_idx) {
  if (batch < 0 || entity_dim <= 0 || entity_dim > kMaxEntityDim) {
    std::fprintf(
        stderr,
        "pukey_cuda_entity_pool_cat invalid batch=%lld entity_dim=%d\n",
        static_cast<long long>(batch),
        entity_dim);
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_entity_pool_cat(
        obs, tokens, tok_valid, out_cat, batch, entity_dim, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_entity_pool_cat failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_entity_pool_cat failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_entity_pool_cat failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_moe_gate_silu(
    const float* router_logits, const float* fc1_out, float* out_comb, int64_t batch,
    int hidden_dim, int moe_experts, int moe_expert_dim, int dev_idx) {
  if (batch < 0 || hidden_dim <= 0 || hidden_dim > kMaxHiddenDim || moe_experts < 1 ||
      moe_experts > kMaxMoeExperts || moe_expert_dim <= 0 || hidden_dim % moe_expert_dim != 0) {
    std::fprintf(
        stderr,
        "pukey_cuda_moe_gate_silu invalid batch=%lld hidden_dim=%d moe_experts=%d moe_expert_dim=%d\n",
        static_cast<long long>(batch),
        hidden_dim,
        moe_experts,
        moe_expert_dim);
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_moe_gate_silu(
        router_logits, fc1_out, out_comb, batch, hidden_dim, moe_experts, moe_expert_dim, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_moe_gate_silu failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_moe_gate_silu failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_moe_gate_silu failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_actor_heads_lsm(
    const float* raw_b, const float* raw_tf, const float* raw_slot, const float* raw_disc,
    const float* raw_fr, const float* raw_sd, const float* raw_off, const uint8_t* mask,
    float* out_lp, int64_t batch, int dev_idx) {
  if (batch < 0) {
    std::fprintf(stderr, "pukey_cuda_actor_heads_lsm invalid batch=%lld\n", static_cast<long long>(batch));
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_actor_heads_lsm(
        raw_b, raw_tf, raw_slot, raw_disc, raw_fr, raw_sd, raw_off, mask, out_lp, batch, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_actor_heads_lsm failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_actor_heads_lsm failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_actor_heads_lsm failed: unknown C++ exception\n");
    return 1;
  }
}

int pukey_cuda_critic_pack(
    const float* v_logits, const float* bin_centers, const float* surv_logits, float* out_crit,
    int64_t batch, int dev_idx) {
  if (batch < 0) {
    std::fprintf(stderr, "pukey_cuda_critic_pack invalid batch=%lld\n", static_cast<long long>(batch));
    return 1;
  }
  try {
    c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev_idx));
    auto st = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_idx));
    cudaError_t err = pukey_launch_critic_pack(v_logits, bin_centers, surv_logits, out_crit, batch, st.stream());
    if (err != cudaSuccess) {
      std::fprintf(stderr, "pukey_launch_critic_pack failed: %s\n", cudaGetErrorString(err));
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "pukey_cuda_critic_pack failed: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "pukey_cuda_critic_pack failed: unknown C++ exception\n");
    return 1;
  }
}
#endif

}  // extern "C"
