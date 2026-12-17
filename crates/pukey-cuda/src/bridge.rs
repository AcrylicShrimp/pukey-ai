//! Isolated FFI bridge to LibTorch `at::cuda::CUDAGraph`, `c10::cuda::CUDAStreamGuard`,
//! CUDA events, BF16 autocast (cache disabled for graph capture), TF32 flags, and page-locked
//! (pinned) CUDA host buffers.

#[cfg(has_cuda_graph)]
use std::cell::Cell;
#[cfg(not(has_cuda_graph))]
use std::marker::PhantomData;
use tch::{Device, Kind, Tensor};

#[cfg(has_cuda_kernels)]
const MAX_KERNEL_BATCH: usize = 1_000_000;

#[cfg(has_cuda_kernels)]
#[inline]
fn check_kernel_batch(b: usize) -> i32 {
    assert!(
        b <= MAX_KERNEL_BATCH,
        "CUDA kernel batch {b} exceeds MAX_KERNEL_BATCH ({MAX_KERNEL_BATCH})"
    );
    b as i32
}

#[cfg(has_cuda_graph)]
mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct PukeyPoolId {
        pub a: u64,
        pub b: u64,
    }

    #[allow(unsafe_code)]
    unsafe extern "C" {
        pub fn pukey_cuda_enable_tf32();
        pub fn pukey_cuda_graph_pool_handle() -> PukeyPoolId;
        pub fn pukey_cuda_graph_new() -> *mut c_void;
        pub fn pukey_cuda_graph_drop(g: *mut c_void);
        pub fn pukey_cuda_side_stream_enter(dev_idx: i32) -> *mut c_void;
        pub fn pukey_cuda_side_stream_exit(s: *mut c_void);
        pub fn pukey_cuda_graph_capture_begin(g: *mut c_void, pool: PukeyPoolId) -> i32;
        pub fn pukey_cuda_graph_capture_end(g: *mut c_void) -> i32;
        pub fn pukey_cuda_graph_replay(g: *mut c_void) -> i32;
        pub fn pukey_cuda_stream_new(dev_idx: i32) -> *mut c_void;
        pub fn pukey_cuda_stream_drop(s: *mut c_void);
        pub fn pukey_cuda_stream_guard_enter(s: *mut c_void) -> *mut c_void;
        pub fn pukey_cuda_stream_guard_exit(g: *mut c_void);
        pub fn pukey_cuda_event_new() -> *mut c_void;
        pub fn pukey_cuda_event_drop(e: *mut c_void);
        pub fn pukey_cuda_event_record_current(e: *mut c_void, dev_idx: i32) -> i32;
        pub fn pukey_cuda_event_wait_current(e: *mut c_void, dev_idx: i32) -> i32;
        pub fn pukey_cuda_event_sync(e: *mut c_void) -> i32;
        pub fn pukey_cuda_event_query(e: *mut c_void) -> i32;
        pub fn pukey_cuda_autocast_bf16_enter() -> *mut c_void;
        pub fn pukey_cuda_autocast_bf16_exit(g: *mut c_void);
        pub fn pukey_cuda_host_alloc_pinned(bytes: usize) -> *mut c_void;
        pub fn pukey_cuda_host_free_pinned(ptr: *mut c_void);
        pub fn pukey_cuda_memcpy_h2d_async(
            dst_gpu: *mut c_void,
            src_host: *const c_void,
            bytes: usize,
            dev_idx: i32,
        ) -> i32;
        pub fn pukey_cuda_memcpy_d2h_async(
            dst_host: *mut c_void,
            src_gpu: *const c_void,
            bytes: usize,
            dev_idx: i32,
        ) -> i32;
        pub fn pukey_cuda_memcpy_d2h_sync(
            dst_host: *mut c_void,
            src_gpu: *const c_void,
            bytes: usize,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_build_tokens(
            obs: *const f32,
            tok_g: *const f32,
            tok_s: *const f32,
            tok_o: *const f32,
            out_tokens: *mut f32,
            out_valid: *mut u8,
            batch: i32,
            entity_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_attn7(
            qkv: *const f32,
            tok_valid: *const u8,
            out_ctx: *mut f32,
            batch: i32,
            entity_dim: i32,
            attn_heads: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_residual_mask(
            a: *const f32,
            b_in: *const f32,
            tok_valid: *const u8,
            out: *mut f32,
            batch: i32,
            entity_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_entity_pool_cat(
            obs: *const f32,
            tokens: *const f32,
            tok_valid: *const u8,
            out_cat: *mut f32,
            batch: i32,
            entity_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_moe_gate_silu(
            router_logits: *const f32,
            fc1_out: *const f32,
            out_comb: *mut f32,
            batch: i32,
            hidden_dim: i32,
            moe_experts: i32,
            moe_expert_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_actor_heads_lsm(
            raw_b: *const f32,
            raw_tf: *const f32,
            raw_slot: *const f32,
            raw_disc: *const f32,
            raw_fr: *const f32,
            raw_sd: *const f32,
            raw_off: *const f32,
            mask: *const u8,
            out_lp: *mut f32,
            batch: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_critic_pack(
            v_logits: *const f32,
            bin_centers: *const f32,
            surv_logits: *const f32,
            out_crit: *mut f32,
            batch: i32,
            dev_idx: i32,
        ) -> i32;
    }
}

/// Returns `true` if fused CUDA inference kernels were compiled via `nvcc` and CUDA is available.
#[inline]
pub fn has_fused_kernels() -> bool {
    #[cfg(has_cuda_kernels)]
    {
        tch::Cuda::is_available()
    }
    #[cfg(not(has_cuda_kernels))]
    {
        false
    }
}

/// Returns `true` if compiled against Linux LibTorch CUDA Graph headers AND a CUDA device is available.
#[inline]
pub fn is_available() -> bool {
    #[cfg(has_cuda_graph)]
    {
        tch::Cuda::is_available()
    }
    #[cfg(not(has_cuda_graph))]
    {
        false
    }
}

/// Enables TensorFloat-32 (TF32) on cuBLAS and cuDNN matmuls.
pub fn enable_tf32() {
    #[cfg(has_cuda_graph)]
    {
        #[allow(unsafe_code)]
        // SAFETY: Process-global LibTorch context setter; C++ side catches all exceptions.
        unsafe {
            ffi::pukey_cuda_enable_tf32();
        }
    }
}

/// Non-default CUDA stream drawn from LibTorch's CUDA stream pool (`!Send + !Sync`).
pub struct CudaStream {
    #[cfg(has_cuda_graph)]
    raw: *mut std::ffi::c_void,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl CudaStream {
    pub fn new(dev_idx: usize) -> Self {
        #[cfg(has_cuda_graph)]
        {
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            #[allow(unsafe_code)]
            let raw = unsafe { ffi::pukey_cuda_stream_new(idx) };
            assert!(!raw.is_null(), "pukey_cuda_stream_new({dev_idx}) failed");
            Self { raw }
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
            panic!("CudaStream::new called without CUDA Graph support")
        }
    }

    /// Runs `f` with this stream installed as LibTorch's current CUDA stream (restored on drop).
    pub fn with_current<R, F: FnOnce() -> R>(&self, f: F) -> R {
        #[cfg(has_cuda_graph)]
        {
            struct Guard(*mut std::ffi::c_void);
            impl Drop for Guard {
                fn drop(&mut self) {
                    #[allow(unsafe_code)]
                    // SAFETY: Allocated by `pukey_cuda_stream_guard_enter`, dropped once.
                    unsafe {
                        ffi::pukey_cuda_stream_guard_exit(self.0);
                    }
                }
            }
            #[allow(unsafe_code)]
            let g = unsafe { ffi::pukey_cuda_stream_guard_enter(self.raw) };
            assert!(!g.is_null(), "pukey_cuda_stream_guard_enter failed");
            let _guard = Guard(g);
            f()
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = f;
            panic!("CudaStream::with_current called without CUDA Graph support")
        }
    }
}

#[cfg(has_cuda_graph)]
impl Drop for CudaStream {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: Allocated by `pukey_cuda_stream_new`, dropped once.
        unsafe {
            ffi::pukey_cuda_stream_drop(self.raw);
        }
    }
}

/// Lightweight timing-disabled CUDA event for stream fork/join and async DMA completion (`!Send + !Sync`).
pub struct CudaEvent {
    #[cfg(has_cuda_graph)]
    raw: *mut std::ffi::c_void,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl CudaEvent {
    pub fn new() -> Self {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            let raw = unsafe { ffi::pukey_cuda_event_new() };
            assert!(!raw.is_null(), "pukey_cuda_event_new failed");
            Self { raw }
        }
        #[cfg(not(has_cuda_graph))]
        {
            panic!("CudaEvent::new called without CUDA Graph support")
        }
    }

    #[inline]
    pub fn record_current(&self, dev_idx: usize) {
        #[cfg(has_cuda_graph)]
        {
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            #[allow(unsafe_code)]
            let rc = unsafe { ffi::pukey_cuda_event_record_current(self.raw, idx) };
            assert_eq!(rc, 0, "pukey_cuda_event_record_current failed");
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
        }
    }

    #[inline]
    pub fn wait_on_current(&self, dev_idx: usize) {
        #[cfg(has_cuda_graph)]
        {
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            #[allow(unsafe_code)]
            let rc = unsafe { ffi::pukey_cuda_event_wait_current(self.raw, idx) };
            assert_eq!(rc, 0, "pukey_cuda_event_wait_current failed");
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
        }
    }

    #[inline]
    pub fn synchronize(&self) {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            let rc = unsafe { ffi::pukey_cuda_event_sync(self.raw) };
            assert_eq!(rc, 0, "pukey_cuda_event_sync failed");
        }
    }

    /// Non-blocking completion check (`true` when all preceding work on the recorded stream finished).
    #[inline]
    pub fn query(&self) -> bool {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            let rc = unsafe { ffi::pukey_cuda_event_query(self.raw) };
            assert!(rc >= 0, "pukey_cuda_event_query failed");
            rc != 0
        }
        #[cfg(not(has_cuda_graph))]
        {
            true
        }
    }
}

impl Default for CudaEvent {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(has_cuda_graph)]
impl Drop for CudaEvent {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: Allocated by `pukey_cuda_event_new`, dropped once.
        unsafe {
            ffi::pukey_cuda_event_drop(self.raw);
        }
    }
}

/// RAII guard enabling CUDA BF16 autocast with weight-cast caching disabled (mandatory during
/// CUDA Graph warmup/capture so replays cast live updated FP32 master weights rather than
/// replaying stale warmup caches).
pub struct AutocastBf16Guard {
    #[cfg(has_cuda_graph)]
    raw: *mut std::ffi::c_void,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl AutocastBf16Guard {
    pub fn enter() -> Self {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            let raw = unsafe { ffi::pukey_cuda_autocast_bf16_enter() };
            assert!(!raw.is_null(), "pukey_cuda_autocast_bf16_enter failed");
            Self { raw }
        }
        #[cfg(not(has_cuda_graph))]
        {
            Self {
                _nosend: PhantomData,
            }
        }
    }
}

#[cfg(has_cuda_graph)]
impl Drop for AutocastBf16Guard {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: Allocated by `pukey_cuda_autocast_bf16_enter`, dropped once.
        unsafe {
            ffi::pukey_cuda_autocast_bf16_exit(self.raw);
        }
    }
}

/// Shared memory-pool handle allowing multiple `CudaGraph` instances to reuse private VRAM blocks.
/// Graphs sharing a pool MUST NOT replay concurrently on separate streams.
#[derive(Clone, Copy, Debug)]
pub struct GraphPool {
    #[cfg(has_cuda_graph)]
    id: ffi::PukeyPoolId,
}

impl GraphPool {
    pub fn new() -> Self {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            // SAFETY: Initializes CUDA lazily and returns a value-copied MempoolId_t pair.
            let id = unsafe { ffi::pukey_cuda_graph_pool_handle() };
            assert!(id.a != 0 || id.b != 0, "failed to allocate CUDA graph pool");
            Self { id }
        }
        #[cfg(not(has_cuda_graph))]
        {
            Self {}
        }
    }
}

impl Default for GraphPool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(has_cuda_graph)]
struct SideStreamGuard {
    ptr: *mut std::ffi::c_void,
}

#[cfg(has_cuda_graph)]
impl SideStreamGuard {
    fn enter(dev_idx: usize) -> Self {
        let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let ptr = unsafe { ffi::pukey_cuda_side_stream_enter(idx) };
        assert!(!ptr.is_null(), "pukey_cuda_side_stream_enter failed");
        Self { ptr }
    }
}

#[cfg(has_cuda_graph)]
impl Drop for SideStreamGuard {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: `self.ptr` was allocated by `pukey_cuda_side_stream_enter` and is dropped once.
        unsafe {
            ffi::pukey_cuda_side_stream_exit(self.ptr);
        }
    }
}

/// Captured LibTorch CUDA Graph (`at::cuda::CUDAGraph`, `!Send + !Sync`).
pub struct CudaGraph {
    #[cfg(has_cuda_graph)]
    raw: *mut std::ffi::c_void,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl CudaGraph {
    /// Warms up `warmup_steps` times on a non-default CUDA stream, then captures `body` using
    /// `cudaStreamCaptureModeThreadLocal` into `pool`.
    pub fn capture<W, B>(
        dev_idx: usize,
        pool: GraphPool,
        warmup_steps: usize,
        mut warmup: W,
        body: B,
    ) -> Self
    where
        W: FnMut(),
        B: FnOnce(),
    {
        #[cfg(has_cuda_graph)]
        {
            struct CaptureGuard {
                raw: *mut std::ffi::c_void,
                active: bool,
            }
            impl Drop for CaptureGuard {
                fn drop(&mut self) {
                    if self.active {
                        #[allow(unsafe_code)]
                        // SAFETY: Ends active capture during unwind before SideStreamGuard drops.
                        unsafe {
                            let _ = ffi::pukey_cuda_graph_capture_end(self.raw);
                        }
                    }
                }
            }

            #[allow(unsafe_code)]
            let raw = unsafe { ffi::pukey_cuda_graph_new() };
            assert!(!raw.is_null(), "pukey_cuda_graph_new failed");
            let graph = Self { raw };
            let _stream = SideStreamGuard::enter(dev_idx);
            for _ in 0..warmup_steps {
                warmup();
            }
            #[allow(unsafe_code)]
            let rc_begin = unsafe { ffi::pukey_cuda_graph_capture_begin(graph.raw, pool.id) };
            assert_eq!(rc_begin, 0, "pukey_cuda_graph_capture_begin failed");
            let mut cap_guard = CaptureGuard {
                raw: graph.raw,
                active: true,
            };
            body();
            cap_guard.active = false;
            #[allow(unsafe_code)]
            let rc_end = unsafe { ffi::pukey_cuda_graph_capture_end(graph.raw) };
            assert_eq!(rc_end, 0, "pukey_cuda_graph_capture_end failed");
            drop(_stream);
            graph
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = (dev_idx, pool, warmup_steps);
            let _ = &mut warmup;
            let _ = body;
            panic!("CudaGraph::capture called without CUDA Graph support")
        }
    }

    /// Replays the captured CUDA Graph on the current CUDA stream.
    #[inline]
    pub fn replay(&self) {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            // SAFETY: `self.raw` is a live captured `at::cuda::CUDAGraph`.
            let rc = unsafe { ffi::pukey_cuda_graph_replay(self.raw) };
            assert_eq!(rc, 0, "pukey_cuda_graph_replay failed");
        }
    }
}

#[cfg(has_cuda_graph)]
impl Drop for CudaGraph {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: `self.raw` was allocated by `pukey_cuda_graph_new` and is dropped once.
        unsafe {
            ffi::pukey_cuda_graph_drop(self.raw);
        }
    }
}

#[cfg(has_cuda_graph)]
enum PinnedF32Storage {
    Cuda(*mut f32, usize),
    Heap(Vec<f32>),
}

/// Page-locked (pinned) host buffer for fast async DMA transfers with CUDA tensors (`!Send + !Sync`).
/// Falls back to a normal heap `Vec<f32>` when CUDA is unavailable at compile or runtime.
/// Tracks an internal CUDA event for every async DMA so safe slice access and `Drop` cannot race
/// with in-flight host/device copies.
pub struct PinnedF32Buf {
    #[cfg(has_cuda_graph)]
    storage: PinnedF32Storage,
    #[cfg(has_cuda_graph)]
    dma_ev: Option<CudaEvent>,
    #[cfg(has_cuda_graph)]
    dma_pending: Cell<bool>,
    #[cfg(not(has_cuda_graph))]
    buf: Vec<f32>,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl PinnedF32Buf {
    pub fn new(len: usize) -> Self {
        #[cfg(has_cuda_graph)]
        {
            if len == 0 || !is_available() {
                return Self {
                    storage: PinnedF32Storage::Heap(vec![0.0; len]),
                    dma_ev: None,
                    dma_pending: Cell::new(false),
                };
            }
            let bytes = len
                .checked_mul(std::mem::size_of::<f32>())
                .expect("pinned size overflow");
            #[allow(unsafe_code)]
            let raw = unsafe { ffi::pukey_cuda_host_alloc_pinned(bytes) };
            assert!(
                !raw.is_null(),
                "pukey_cuda_host_alloc_pinned({bytes}) failed"
            );
            let ptr = raw.cast::<f32>();
            #[allow(unsafe_code)]
            // SAFETY: `ptr` points to `len` writable `f32` elements allocated by `cudaHostAlloc`.
            unsafe {
                std::ptr::write_bytes(ptr, 0, len);
            }
            Self {
                storage: PinnedF32Storage::Cuda(ptr, len),
                dma_ev: Some(CudaEvent::new()),
                dma_pending: Cell::new(false),
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            Self {
                buf: vec![0.0; len],
                _nosend: PhantomData,
            }
        }
    }

    #[inline]
    pub fn wait_dma(&self) {
        #[cfg(has_cuda_graph)]
        {
            if self.dma_pending.replace(false)
                && let Some(ref ev) = self.dma_ev
            {
                ev.synchronize();
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        #[cfg(has_cuda_graph)]
        {
            match &self.storage {
                PinnedF32Storage::Cuda(_, len) => *len,
                PinnedF32Storage::Heap(v) => v.len(),
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            self.buf.len()
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self.wait_dma();
        #[cfg(has_cuda_graph)]
        {
            match &self.storage {
                PinnedF32Storage::Cuda(ptr, len) => {
                    #[allow(unsafe_code)]
                    // SAFETY: `*ptr` is valid for `*len` initialized `f32` values and no DMA is in flight.
                    unsafe {
                        std::slice::from_raw_parts(*ptr, *len)
                    }
                }
                PinnedF32Storage::Heap(v) => v,
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            &self.buf
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self.wait_dma();
        #[cfg(has_cuda_graph)]
        {
            match &mut self.storage {
                PinnedF32Storage::Cuda(ptr, len) => {
                    #[allow(unsafe_code)]
                    // SAFETY: `*ptr` is uniquely borrowed, valid for `*len` initialized `f32` values,
                    // and no DMA is in flight.
                    unsafe {
                        std::slice::from_raw_parts_mut(*ptr, *len)
                    }
                }
                PinnedF32Storage::Heap(v) => v,
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            &mut self.buf
        }
    }

    /// Asynchronously copies the first `count` `f32` elements from this pinned host buffer into
    /// a contiguous FP32 CUDA tensor on the current stream. Subsequent host reads/writes or `Drop`
    /// automatically synchronize on the recorded DMA event if still in flight.
    pub fn copy_to_tensor_async(&self, dst: &Tensor, count: usize) {
        if count == 0 {
            return;
        }
        assert!(
            count <= self.len(),
            "PinnedF32Buf H2D count {count} > len {}",
            self.len()
        );
        assert_eq!(dst.kind(), Kind::Float, "H2D dst tensor must be Float");
        assert!(dst.is_contiguous(), "H2D dst tensor must be contiguous");
        assert!(
            dst.numel() >= count,
            "H2D dst numel {} < count {count}",
            dst.numel()
        );
        let Device::Cuda(dev_idx) = dst.device() else {
            panic!("PinnedF32Buf::copy_to_tensor_async requires a CUDA tensor");
        };
        #[cfg(has_cuda_graph)]
        {
            self.wait_dma();
            let bytes = count * std::mem::size_of::<f32>();
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            let src_ptr = match &self.storage {
                PinnedF32Storage::Cuda(ptr, _) => (*ptr).cast::<std::ffi::c_void>(),
                PinnedF32Storage::Heap(v) => v.as_ptr().cast::<std::ffi::c_void>(),
            };
            #[allow(unsafe_code)]
            // SAFETY: Bounds, dtype (`Float`), contiguity, and CUDA device verified above.
            let rc =
                unsafe { ffi::pukey_cuda_memcpy_h2d_async(dst.data_ptr(), src_ptr, bytes, idx) };
            assert_eq!(rc, 0, "pukey_cuda_memcpy_h2d_async failed");
            if let Some(ref ev) = self.dma_ev {
                ev.record_current(dev_idx);
                self.dma_pending.set(true);
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
            panic!("PinnedF32Buf::copy_to_tensor_async called without CUDA Graph support");
        }
    }

    /// Asynchronously copies the first `count` `f32` elements from a contiguous FP32 CUDA tensor
    /// into this pinned host buffer on the current stream. Subsequent host reads/writes or `Drop`
    /// automatically synchronize on the recorded DMA event if still in flight.
    pub fn copy_from_tensor_async(&mut self, src: &Tensor, count: usize) {
        if count == 0 {
            return;
        }
        assert!(
            count <= self.len(),
            "PinnedF32Buf D2H count {count} > len {}",
            self.len()
        );
        assert_eq!(src.kind(), Kind::Float, "D2H src tensor must be Float");
        assert!(src.is_contiguous(), "D2H src tensor must be contiguous");
        assert!(
            src.numel() >= count,
            "D2H src numel {} < count {count}",
            src.numel()
        );
        let Device::Cuda(dev_idx) = src.device() else {
            panic!("PinnedF32Buf::copy_from_tensor_async requires a CUDA tensor");
        };
        #[cfg(has_cuda_graph)]
        {
            self.wait_dma();
            let bytes = count * std::mem::size_of::<f32>();
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            let dst_ptr = match &mut self.storage {
                PinnedF32Storage::Cuda(ptr, _) => (*ptr).cast::<std::ffi::c_void>(),
                PinnedF32Storage::Heap(v) => v.as_mut_ptr().cast::<std::ffi::c_void>(),
            };
            #[allow(unsafe_code)]
            // SAFETY: Bounds, dtype (`Float`), contiguity, and CUDA device verified above.
            let rc = unsafe {
                ffi::pukey_cuda_memcpy_d2h_async(
                    dst_ptr,
                    src.data_ptr() as *const std::ffi::c_void,
                    bytes,
                    idx,
                )
            };
            assert_eq!(rc, 0, "pukey_cuda_memcpy_d2h_async failed");
            if let Some(ref ev) = self.dma_ev {
                ev.record_current(dev_idx);
                self.dma_pending.set(true);
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
            panic!("PinnedF32Buf::copy_from_tensor_async called without CUDA Graph support");
        }
    }

    /// Copies the first `count` `f32` elements from a contiguous FP32 CUDA tensor into this
    /// pinned host buffer and synchronizes the current stream before returning.
    pub fn copy_from_tensor_sync(&mut self, src: &Tensor, count: usize) {
        if count == 0 {
            return;
        }
        assert!(
            count <= self.len(),
            "PinnedF32Buf D2H count {count} > len {}",
            self.len()
        );
        assert_eq!(src.kind(), Kind::Float, "D2H src tensor must be Float");
        assert!(src.is_contiguous(), "D2H src tensor must be contiguous");
        assert!(
            src.numel() >= count,
            "D2H src numel {} < count {count}",
            src.numel()
        );
        let Device::Cuda(dev_idx) = src.device() else {
            panic!("PinnedF32Buf::copy_from_tensor_sync requires a CUDA tensor");
        };
        #[cfg(has_cuda_graph)]
        {
            self.wait_dma();
            let bytes = count * std::mem::size_of::<f32>();
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            let dst_ptr = match &mut self.storage {
                PinnedF32Storage::Cuda(ptr, _) => (*ptr).cast::<std::ffi::c_void>(),
                PinnedF32Storage::Heap(v) => v.as_mut_ptr().cast::<std::ffi::c_void>(),
            };
            #[allow(unsafe_code)]
            // SAFETY: Bounds, dtype (`Float`), contiguity, and CUDA device verified above.
            let rc = unsafe {
                ffi::pukey_cuda_memcpy_d2h_sync(
                    dst_ptr,
                    src.data_ptr() as *const std::ffi::c_void,
                    bytes,
                    idx,
                )
            };
            assert_eq!(rc, 0, "pukey_cuda_memcpy_d2h_sync failed");
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
            panic!("PinnedF32Buf::copy_from_tensor_sync called without CUDA Graph support");
        }
    }
}

#[cfg(has_cuda_graph)]
impl Drop for PinnedF32Buf {
    fn drop(&mut self) {
        self.wait_dma();
        if let PinnedF32Storage::Cuda(ptr, len) = self.storage
            && len > 0
        {
            #[allow(unsafe_code)]
            // SAFETY: `ptr` was allocated by `cudaHostAlloc`, all DMA finished, and freed once.
            unsafe {
                ffi::pukey_cuda_host_free_pinned(ptr.cast::<std::ffi::c_void>());
            }
        }
    }
}

#[cfg(has_cuda_graph)]
enum PinnedBoolStorage {
    Cuda(*mut bool, usize),
    Heap(Vec<bool>),
}

/// Page-locked (pinned) host buffer for `bool` (`u8`) masks transferred to CUDA `Kind::Bool` tensors.
/// Automatically synchronizes any in-flight async DMA before host access or `Drop`.
pub struct PinnedBoolBuf {
    #[cfg(has_cuda_graph)]
    storage: PinnedBoolStorage,
    #[cfg(has_cuda_graph)]
    dma_ev: Option<CudaEvent>,
    #[cfg(has_cuda_graph)]
    dma_pending: Cell<bool>,
    #[cfg(not(has_cuda_graph))]
    buf: Vec<bool>,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl PinnedBoolBuf {
    pub fn new(len: usize) -> Self {
        #[cfg(has_cuda_graph)]
        {
            if len == 0 || !is_available() {
                return Self {
                    storage: PinnedBoolStorage::Heap(vec![false; len]),
                    dma_ev: None,
                    dma_pending: Cell::new(false),
                };
            }
            #[allow(unsafe_code)]
            let raw = unsafe { ffi::pukey_cuda_host_alloc_pinned(len) };
            assert!(!raw.is_null(), "pukey_cuda_host_alloc_pinned({len}) failed");
            let ptr = raw.cast::<bool>();
            #[allow(unsafe_code)]
            // SAFETY: Zero bytes represent valid `false` booleans (`size_of::<bool>() == 1`).
            unsafe {
                std::ptr::write_bytes(raw.cast::<u8>(), 0, len);
            }
            Self {
                storage: PinnedBoolStorage::Cuda(ptr, len),
                dma_ev: Some(CudaEvent::new()),
                dma_pending: Cell::new(false),
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            Self {
                buf: vec![false; len],
                _nosend: PhantomData,
            }
        }
    }

    #[inline]
    pub fn wait_dma(&self) {
        #[cfg(has_cuda_graph)]
        {
            if self.dma_pending.replace(false)
                && let Some(ref ev) = self.dma_ev
            {
                ev.synchronize();
            }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        #[cfg(has_cuda_graph)]
        {
            match &self.storage {
                PinnedBoolStorage::Cuda(_, len) => *len,
                PinnedBoolStorage::Heap(v) => v.len(),
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            self.buf.len()
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[bool] {
        self.wait_dma();
        #[cfg(has_cuda_graph)]
        {
            match &self.storage {
                PinnedBoolStorage::Cuda(ptr, len) => {
                    #[allow(unsafe_code)]
                    // SAFETY: `*ptr` is valid for `*len` initialized `bool` values and no DMA is in flight.
                    unsafe {
                        std::slice::from_raw_parts(*ptr, *len)
                    }
                }
                PinnedBoolStorage::Heap(v) => v,
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            &self.buf
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [bool] {
        self.wait_dma();
        #[cfg(has_cuda_graph)]
        {
            match &mut self.storage {
                PinnedBoolStorage::Cuda(ptr, len) => {
                    #[allow(unsafe_code)]
                    // SAFETY: `*ptr` is uniquely borrowed, holds valid `bool` values (`0`/`1`),
                    // and no DMA is in flight.
                    unsafe {
                        std::slice::from_raw_parts_mut(*ptr, *len)
                    }
                }
                PinnedBoolStorage::Heap(v) => v,
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            &mut self.buf
        }
    }

    /// Asynchronously copies `count` booleans into a contiguous `Kind::Bool` CUDA tensor.
    /// Subsequent host reads/writes or `Drop` automatically synchronize on the recorded DMA event.
    pub fn copy_to_tensor_async(&self, dst: &Tensor, count: usize) {
        if count == 0 {
            return;
        }
        assert!(
            count <= self.len(),
            "PinnedBoolBuf H2D count {count} > len {}",
            self.len()
        );
        assert_eq!(dst.kind(), Kind::Bool, "H2D dst tensor must be Bool");
        assert!(dst.is_contiguous(), "H2D dst tensor must be contiguous");
        assert!(
            dst.numel() >= count,
            "H2D dst numel {} < count {count}",
            dst.numel()
        );
        let Device::Cuda(dev_idx) = dst.device() else {
            panic!("PinnedBoolBuf::copy_to_tensor_async requires a CUDA tensor");
        };
        #[cfg(has_cuda_graph)]
        {
            self.wait_dma();
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            let src_ptr = match &self.storage {
                PinnedBoolStorage::Cuda(ptr, _) => (*ptr).cast::<std::ffi::c_void>(),
                PinnedBoolStorage::Heap(v) => v.as_ptr().cast::<std::ffi::c_void>(),
            };
            #[allow(unsafe_code)]
            // SAFETY: Bounds, dtype (`Bool` == 1 byte), contiguity, and CUDA device verified above.
            let rc =
                unsafe { ffi::pukey_cuda_memcpy_h2d_async(dst.data_ptr(), src_ptr, count, idx) };
            assert_eq!(rc, 0, "pukey_cuda_memcpy_h2d_async(bool) failed");
            if let Some(ref ev) = self.dma_ev {
                ev.record_current(dev_idx);
                self.dma_pending.set(true);
            }
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
            panic!("PinnedBoolBuf::copy_to_tensor_async called without CUDA Graph support");
        }
    }
}

#[cfg(has_cuda_graph)]
impl Drop for PinnedBoolBuf {
    fn drop(&mut self) {
        self.wait_dma();
        if let PinnedBoolStorage::Cuda(ptr, len) = self.storage
            && len > 0
        {
            #[allow(unsafe_code)]
            // SAFETY: `ptr` was allocated by `cudaHostAlloc`, all DMA finished, and freed once.
            unsafe {
                ffi::pukey_cuda_host_free_pinned(ptr.cast::<std::ffi::c_void>());
            }
        }
    }
}

#[cfg(has_cuda_kernels)]
#[inline]
fn cuda_f32_ptr(t: &Tensor, expected_numel: usize, dev_idx: usize) -> *const f32 {
    assert_eq!(t.device(), Device::Cuda(dev_idx));
    assert_eq!(t.kind(), Kind::Float);
    assert!(t.is_contiguous());
    assert_eq!(t.numel(), expected_numel);
    t.data_ptr().cast::<f32>()
}

#[cfg(has_cuda_kernels)]
#[inline]
fn cuda_f32_mut_ptr(t: &Tensor, expected_numel: usize, dev_idx: usize) -> *mut f32 {
    assert_eq!(t.device(), Device::Cuda(dev_idx));
    assert_eq!(t.kind(), Kind::Float);
    assert!(t.is_contiguous());
    assert_eq!(t.numel(), expected_numel);
    t.data_ptr().cast::<f32>()
}

#[cfg(has_cuda_kernels)]
#[inline]
fn cuda_bool_ptr(t: &Tensor, expected_numel: usize, dev_idx: usize) -> *const u8 {
    assert_eq!(t.device(), Device::Cuda(dev_idx));
    assert_eq!(t.kind(), Kind::Bool);
    assert!(t.is_contiguous());
    assert_eq!(t.numel(), expected_numel);
    t.data_ptr().cast::<u8>()
}

#[cfg(has_cuda_kernels)]
#[inline]
fn cuda_bool_mut_ptr(t: &Tensor, expected_numel: usize, dev_idx: usize) -> *mut u8 {
    assert_eq!(t.device(), Device::Cuda(dev_idx));
    assert_eq!(t.kind(), Kind::Bool);
    assert!(t.is_contiguous());
    assert_eq!(t.numel(), expected_numel);
    t.data_ptr().cast::<u8>()
}

/// Fused token masking + concatenation (`obs [B,398]`, `tok_g [B,D]`,
/// `tok_s [B*3,D]|[B,3,D]`, `tok_o [B*3,D]|[B,3,D]` -> `tokens [B,7,D]`, `valid [B,7]`).
pub fn fused_build_tokens(
    obs: &Tensor,
    tok_g: &Tensor,
    tok_s: &Tensor,
    tok_o: &Tensor,
) -> (Tensor, Tensor) {
    #[cfg(has_cuda_kernels)]
    {
        let obs_sz = obs.size();
        assert_eq!(
            obs_sz.len(),
            2,
            "fused_build_tokens obs must be 2D, got {obs_sz:?}"
        );
        let b_i64 = obs_sz[0];
        assert_eq!(
            obs_sz[1], 398,
            "fused_build_tokens obs dim 1 must be 398, got {obs_sz:?}"
        );
        let tok_g_sz = tok_g.size();
        assert_eq!(
            tok_g_sz.len(),
            2,
            "fused_build_tokens tok_g must be 2D, got {tok_g_sz:?}"
        );
        assert_eq!(
            tok_g_sz[0], b_i64,
            "fused_build_tokens tok_g batch mismatch: {tok_g_sz:?} vs {b_i64}"
        );
        let entity_dim = tok_g_sz[1];
        assert!(
            entity_dim > 0,
            "fused_build_tokens invalid entity_dim={entity_dim}"
        );
        let check_tok_shape = |t: &Tensor, name: &str| {
            let sz = t.size();
            assert!(
                sz == [b_i64 * 3, entity_dim] || sz == [b_i64, 3, entity_dim],
                "fused_build_tokens {name} shape {sz:?} != [{}, {entity_dim}] or [{b_i64}, 3, {entity_dim}]",
                b_i64 * 3
            );
        };
        check_tok_shape(tok_s, "tok_s");
        check_tok_shape(tok_o, "tok_o");

        let b = usize::try_from(b_i64).expect("batch fits usize");
        let ed_usize = usize::try_from(entity_dim).expect("entity_dim fits usize");
        let ed_i32 = i32::try_from(entity_dim).expect("entity_dim fits i32");
        let Device::Cuda(dev_idx) = obs.device() else {
            panic!("fused_build_tokens requires CUDA tensor");
        };
        let dev = Device::Cuda(dev_idx);
        let out_tokens = Tensor::empty([b_i64, 7, entity_dim], (Kind::Float, dev));
        let out_valid = Tensor::empty([b_i64, 7], (Kind::Bool, dev));
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_build_tokens(
                cuda_f32_ptr(obs, b * 398, dev_idx),
                cuda_f32_ptr(tok_g, b * ed_usize, dev_idx),
                cuda_f32_ptr(tok_s, b * 3 * ed_usize, dev_idx),
                cuda_f32_ptr(tok_o, b * 3 * ed_usize, dev_idx),
                cuda_f32_mut_ptr(&out_tokens, b * 7 * ed_usize, dev_idx),
                cuda_bool_mut_ptr(&out_valid, b * 7, dev_idx),
                bi,
                ed_i32,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_build_tokens failed");
        (out_tokens, out_valid)
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (obs, tok_g, tok_s, tok_o);
        panic!("fused_build_tokens called without CUDA kernels");
    }
}

/// Fused 7-token multi-head masked self-attention (`qkv [B,7,3*D]`, `tok_valid [B,7]`,
/// `attn_heads` -> `ctx [B,7,D]`).
pub fn fused_attn7(qkv: &Tensor, tok_valid: &Tensor, attn_heads: i64) -> Tensor {
    #[cfg(has_cuda_kernels)]
    {
        let qkv_sz = qkv.size();
        assert_eq!(
            qkv_sz.len(),
            3,
            "fused_attn7 qkv must be 3D, got {qkv_sz:?}"
        );
        let b_i64 = qkv_sz[0];
        assert_eq!(
            qkv_sz[1], 7,
            "fused_attn7 qkv dim 1 must be 7, got {qkv_sz:?}"
        );
        assert!(
            qkv_sz[2] > 0 && qkv_sz[2] % 3 == 0,
            "fused_attn7 qkv dim 2 must be positive multiple of 3, got {}",
            qkv_sz[2]
        );
        let entity_dim = qkv_sz[2] / 3;
        assert!(
            (1..=16).contains(&attn_heads),
            "fused_attn7 invalid attn_heads={attn_heads}"
        );
        assert_eq!(
            entity_dim % attn_heads,
            0,
            "fused_attn7 entity_dim={entity_dim} not divisible by attn_heads={attn_heads}"
        );
        assert!(
            entity_dim / attn_heads <= 64,
            "fused_attn7 head_dim={} exceeds 64",
            entity_dim / attn_heads
        );
        assert_eq!(
            tok_valid.size(),
            [b_i64, 7],
            "fused_attn7 tok_valid shape mismatch: {:?} vs [{b_i64}, 7]",
            tok_valid.size()
        );

        let b = usize::try_from(b_i64).expect("batch fits usize");
        let ed_usize = usize::try_from(entity_dim).expect("entity_dim fits usize");
        let ed_i32 = i32::try_from(entity_dim).expect("entity_dim fits i32");
        let heads_i32 = i32::try_from(attn_heads).expect("attn_heads fits i32");
        let Device::Cuda(dev_idx) = qkv.device() else {
            panic!("fused_attn7 requires CUDA tensor");
        };
        let out_ctx = Tensor::empty([b_i64, 7, entity_dim], (Kind::Float, Device::Cuda(dev_idx)));
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_attn7(
                cuda_f32_ptr(qkv, b * 7 * 3 * ed_usize, dev_idx),
                cuda_bool_ptr(tok_valid, b * 7, dev_idx),
                cuda_f32_mut_ptr(&out_ctx, b * 7 * ed_usize, dev_idx),
                bi,
                ed_i32,
                heads_i32,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_attn7 failed");
        out_ctx
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (qkv, tok_valid, attn_heads);
        panic!("fused_attn7 called without CUDA kernels");
    }
}

/// Fused masked residual addition `(a + b) * tok_valid` on `[B, 7, D]`.
pub fn fused_residual_mask(a: &Tensor, b_in: &Tensor, tok_valid: &Tensor) -> Tensor {
    #[cfg(has_cuda_kernels)]
    {
        let a_sz = a.size();
        assert_eq!(
            a_sz.len(),
            3,
            "fused_residual_mask a must be 3D, got {a_sz:?}"
        );
        let b_i64 = a_sz[0];
        assert_eq!(
            a_sz[1], 7,
            "fused_residual_mask a dim 1 must be 7, got {a_sz:?}"
        );
        let entity_dim = a_sz[2];
        assert!(
            entity_dim > 0,
            "fused_residual_mask invalid entity_dim={entity_dim}"
        );
        assert_eq!(
            b_in.size(),
            [b_i64, 7, entity_dim],
            "fused_residual_mask b_in shape mismatch: {:?} vs [{b_i64}, 7, {entity_dim}]",
            b_in.size()
        );
        assert_eq!(
            tok_valid.size(),
            [b_i64, 7],
            "fused_residual_mask tok_valid shape mismatch: {:?} vs [{b_i64}, 7]",
            tok_valid.size()
        );

        let b = usize::try_from(b_i64).expect("batch fits usize");
        let ed_usize = usize::try_from(entity_dim).expect("entity_dim fits usize");
        let ed_i32 = i32::try_from(entity_dim).expect("entity_dim fits i32");
        let Device::Cuda(dev_idx) = a.device() else {
            panic!("fused_residual_mask requires CUDA tensor");
        };
        let out = Tensor::empty([b_i64, 7, entity_dim], (Kind::Float, Device::Cuda(dev_idx)));
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_residual_mask(
                cuda_f32_ptr(a, b * 7 * ed_usize, dev_idx),
                cuda_f32_ptr(b_in, b * 7 * ed_usize, dev_idx),
                cuda_bool_ptr(tok_valid, b * 7, dev_idx),
                cuda_f32_mut_ptr(&out, b * 7 * ed_usize, dev_idx),
                bi,
                ed_i32,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_residual_mask failed");
        out
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (a, b_in, tok_valid);
        panic!("fused_residual_mask called without CUDA kernels");
    }
}

/// Fused entity mean/max pooling + concatenation
/// (`obs [B,398]`, `tokens [B,7,D]`, `valid [B,7]` -> `[B, 182 + 5*D]`).
pub fn fused_entity_pool_cat(obs: &Tensor, tokens: &Tensor, tok_valid: &Tensor) -> Tensor {
    #[cfg(has_cuda_kernels)]
    {
        let obs_sz = obs.size();
        assert_eq!(
            obs_sz.len(),
            2,
            "fused_entity_pool_cat obs must be 2D, got {obs_sz:?}"
        );
        let b_i64 = obs_sz[0];
        assert_eq!(
            obs_sz[1], 398,
            "fused_entity_pool_cat obs dim 1 must be 398, got {obs_sz:?}"
        );
        let tok_sz = tokens.size();
        assert_eq!(
            tok_sz.len(),
            3,
            "fused_entity_pool_cat tokens must be 3D, got {tok_sz:?}"
        );
        assert_eq!(
            tok_sz[0], b_i64,
            "fused_entity_pool_cat tokens batch mismatch: {tok_sz:?} vs {b_i64}"
        );
        assert_eq!(
            tok_sz[1], 7,
            "fused_entity_pool_cat tokens dim 1 must be 7, got {tok_sz:?}"
        );
        let entity_dim = tok_sz[2];
        assert!(
            entity_dim > 0,
            "fused_entity_pool_cat invalid entity_dim={entity_dim}"
        );
        assert_eq!(
            tok_valid.size(),
            [b_i64, 7],
            "fused_entity_pool_cat tok_valid shape mismatch: {:?} vs [{b_i64}, 7]",
            tok_valid.size()
        );

        let cat_dim = 182 + 5 * entity_dim;
        let b = usize::try_from(b_i64).expect("batch fits usize");
        let ed_usize = usize::try_from(entity_dim).expect("entity_dim fits usize");
        let cat_usize = usize::try_from(cat_dim).expect("cat_dim fits usize");
        let ed_i32 = i32::try_from(entity_dim).expect("entity_dim fits i32");
        let Device::Cuda(dev_idx) = obs.device() else {
            panic!("fused_entity_pool_cat requires CUDA tensor");
        };
        let out_cat = Tensor::empty([b_i64, cat_dim], (Kind::Float, Device::Cuda(dev_idx)));
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_entity_pool_cat(
                cuda_f32_ptr(obs, b * 398, dev_idx),
                cuda_f32_ptr(tokens, b * 7 * ed_usize, dev_idx),
                cuda_bool_ptr(tok_valid, b * 7, dev_idx),
                cuda_f32_mut_ptr(&out_cat, b * cat_usize, dev_idx),
                bi,
                ed_i32,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_entity_pool_cat failed");
        out_cat
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (obs, tokens, tok_valid);
        panic!("fused_entity_pool_cat called without CUDA kernels");
    }
}

/// Fused MoE L2-normalized softmax router + SiLU + specialist gating
/// (`router_logits [B,E]`, `fc1_out [B, hidden_dim + E * moe_expert_dim]` -> `[B, hidden_dim + E * moe_expert_dim]`).
pub fn fused_moe_gate_silu(
    router_logits: &Tensor,
    fc1_out: &Tensor,
    hidden_dim: i64,
    moe_expert_dim: i64,
) -> Tensor {
    #[cfg(has_cuda_kernels)]
    {
        let rl_sz = router_logits.size();
        assert_eq!(
            rl_sz.len(),
            2,
            "fused_moe_gate_silu router_logits must be 2D, got {rl_sz:?}"
        );
        let b_i64 = rl_sz[0];
        let moe_experts = rl_sz[1];
        assert!(
            (1..=16).contains(&moe_experts),
            "fused_moe_gate_silu invalid moe_experts={moe_experts}"
        );
        assert!(
            hidden_dim > 0,
            "fused_moe_gate_silu invalid hidden_dim={hidden_dim}"
        );
        assert!(
            moe_expert_dim > 0,
            "fused_moe_gate_silu invalid moe_expert_dim={moe_expert_dim}"
        );
        assert_eq!(
            hidden_dim % moe_expert_dim,
            0,
            "fused_moe_gate_silu hidden_dim={hidden_dim} not divisible by moe_expert_dim={moe_expert_dim}"
        );
        let moe_total_dim = hidden_dim + moe_experts * moe_expert_dim;
        assert_eq!(
            fc1_out.size(),
            [b_i64, moe_total_dim],
            "fused_moe_gate_silu fc1_out shape mismatch: {:?} vs [{b_i64}, {moe_total_dim}]",
            fc1_out.size()
        );

        let b = usize::try_from(b_i64).expect("batch fits usize");
        let experts_usize = usize::try_from(moe_experts).expect("moe_experts fits usize");
        let total_usize = usize::try_from(moe_total_dim).expect("moe_total_dim fits usize");
        let hidden_i32 = i32::try_from(hidden_dim).expect("hidden_dim fits i32");
        let experts_i32 = i32::try_from(moe_experts).expect("moe_experts fits i32");
        let expert_dim_i32 = i32::try_from(moe_expert_dim).expect("moe_expert_dim fits i32");
        let Device::Cuda(dev_idx) = router_logits.device() else {
            panic!("fused_moe_gate_silu requires CUDA tensor");
        };
        let out_comb = Tensor::empty([b_i64, moe_total_dim], (Kind::Float, Device::Cuda(dev_idx)));
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_moe_gate_silu(
                cuda_f32_ptr(router_logits, b * experts_usize, dev_idx),
                cuda_f32_ptr(fc1_out, b * total_usize, dev_idx),
                cuda_f32_mut_ptr(&out_comb, b * total_usize, dev_idx),
                bi,
                hidden_i32,
                experts_i32,
                expert_dim_i32,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_moe_gate_silu failed");
        out_comb
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (router_logits, fc1_out, hidden_dim, moe_expert_dim);
        panic!("fused_moe_gate_silu called without CUDA kernels");
    }
}

/// Fused hierarchical factorized masked log-softmax across all 6 actor heads -> `out_lp [B, 48]`.
#[allow(clippy::too_many_arguments)]
pub fn fused_actor_heads_lsm(
    raw_b: &Tensor,
    raw_tf: &Tensor,
    raw_slot: &Tensor,
    raw_disc: &Tensor,
    raw_fr: &Tensor,
    raw_sd: &Tensor,
    raw_off: &Tensor,
    mask: &Tensor,
    out_lp: &Tensor,
) {
    #[cfg(has_cuda_kernels)]
    {
        let b = mask.size()[0] as usize;
        let Device::Cuda(dev_idx) = mask.device() else {
            panic!("fused_actor_heads_lsm requires CUDA tensor");
        };
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_actor_heads_lsm(
                cuda_f32_ptr(raw_b, b * 2, dev_idx),
                cuda_f32_ptr(raw_tf, b * 12, dev_idx),
                cuda_f32_ptr(raw_slot, b * 18, dev_idx),
                cuda_f32_ptr(raw_disc, b * 15, dev_idx),
                cuda_f32_ptr(raw_fr, b * 2, dev_idx),
                cuda_f32_ptr(raw_sd, b * 2, dev_idx),
                cuda_f32_ptr(raw_off, b * 3, dev_idx),
                cuda_bool_ptr(mask, b * 48, dev_idx),
                cuda_f32_mut_ptr(out_lp, b * 48, dev_idx),
                bi,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_actor_heads_lsm failed");
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (
            raw_b, raw_tf, raw_slot, raw_disc, raw_fr, raw_sd, raw_off, mask, out_lp,
        );
        panic!("fused_actor_heads_lsm called without CUDA kernels");
    }
}

/// Fused HL-Gauss expected remaining rounds + 3 survival sigmoids -> `out_crit [B, 4]`
/// (`[v_rounds, v_round, p_clear, p_nd]`).
pub fn fused_critic_pack(
    v_logits: &Tensor,
    bin_centers: &Tensor,
    surv_logits: &Tensor,
    out_crit: &Tensor,
) {
    #[cfg(has_cuda_kernels)]
    {
        let b = v_logits.size()[0] as usize;
        let Device::Cuda(dev_idx) = v_logits.device() else {
            panic!("fused_critic_pack requires CUDA tensor");
        };
        let bi = check_kernel_batch(b);
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_critic_pack(
                cuda_f32_ptr(v_logits, b * 65, dev_idx),
                cuda_f32_ptr(bin_centers, 65, dev_idx),
                cuda_f32_ptr(surv_logits, b * 3, dev_idx),
                cuda_f32_mut_ptr(out_crit, b * 4, dev_idx),
                bi,
                di,
            )
        };
        assert_eq!(rc, 0, "pukey_cuda_critic_pack failed");
    }
    #[cfg(not(has_cuda_kernels))]
    {
        let _ = (v_logits, bin_centers, surv_logits, out_crit);
        panic!("fused_critic_pack called without CUDA kernels");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eager_trunk_ops_parity(
        batch: i64,
        entity_dim: i64,
        attn_heads: i64,
        hidden_dim: i64,
        moe_experts: i64,
        moe_expert_dim: i64,
    ) {
        let dev = Device::Cuda(0);
        let obs_cpu = Tensor::randn([batch, 398], (Kind::Float, Device::Cpu));
        // Set slot intact flags (182 + s*24 + 12) and offer present flags (182 + 72 + o*48)
        // deterministically across batch rows, including all-empty slots/offers on row 0.
        let mut obs_vec = Vec::<f32>::try_from(&obs_cpu.flatten(0, -1)).unwrap();
        for b in 0..batch as usize {
            for s in 0..3 {
                obs_vec[b * 398 + 182 + s * 24 + 12] = if b > 0 && ((b + s) % 2 == 0) {
                    1.0
                } else {
                    0.0
                };
            }
            for o in 0..3 {
                obs_vec[b * 398 + 182 + 72 + o * 48] = if b > 0 && ((b + o) % 3 != 0) {
                    1.0
                } else {
                    0.0
                };
            }
        }
        let obs = Tensor::from_slice(&obs_vec)
            .view([batch, 398])
            .to_device(dev);
        let tok_g = Tensor::randn([batch, entity_dim], (Kind::Float, dev));
        let tok_s = Tensor::randn([batch * 3, entity_dim], (Kind::Float, dev));
        let tok_o = Tensor::randn([batch * 3, entity_dim], (Kind::Float, dev));

        let (tokens, tok_valid) = fused_build_tokens(&obs, &tok_g, &tok_s, &tok_o);
        assert_eq!(tokens.size(), [batch, 7, entity_dim]);
        assert_eq!(tok_valid.size(), [batch, 7]);

        let qkv = Tensor::randn([batch, 7, 3 * entity_dim], (Kind::Float, dev));
        let ctx = fused_attn7(&qkv, &tok_valid, attn_heads);
        assert_eq!(ctx.size(), [batch, 7, entity_dim]);

        let res = fused_residual_mask(&tokens, &ctx, &tok_valid);
        assert_eq!(res.size(), [batch, 7, entity_dim]);

        let cat = fused_entity_pool_cat(&obs, &res, &tok_valid);
        assert_eq!(cat.size(), [batch, 182 + 5 * entity_dim]);

        if batch == 0 {
            return;
        }

        let head_dim = entity_dim / attn_heads;
        let qkv_v = qkv.view([batch, 7, 3, attn_heads, head_dim]);
        let q = qkv_v.select(2, 0).transpose(1, 2);
        let k = qkv_v.select(2, 1).transpose(1, 2);
        let v = qkv_v.select(2, 2).transpose(1, 2);
        let scores = q.matmul(&k.transpose(-2, -1)) * (head_dim as f64).sqrt().recip();
        let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
        let attn = scores
            .where_scalarother(&key_mask, -1.0e9)
            .softmax(-1, Kind::Float);
        let ctx_ref = attn
            .matmul(&v)
            .transpose(1, 2)
            .reshape([batch, 7, entity_dim]);
        let attn_diff = (&ctx - &ctx_ref).abs().max().double_value(&[]);
        assert!(
            attn_diff < 1.0e-4,
            "fused_attn7 parity mismatch ({entity_dim}, {attn_heads}): {attn_diff}"
        );

        let res_ref = (&tokens + &ctx) * tok_valid.to_kind(Kind::Float).unsqueeze(-1);
        let res_diff = (&res - &res_ref).abs().max().double_value(&[]);
        assert!(
            res_diff < 1.0e-5,
            "fused_residual_mask mismatch: {res_diff}"
        );
        let g = obs.narrow(1, 0, 182);
        let g_tok = res.select(1, 0);
        let s_tok = res.narrow(1, 1, 3);
        let o_tok = res.narrow(1, 4, 3);
        let s_valid = tok_valid.narrow(1, 1, 3);
        let o_valid = tok_valid.narrow(1, 4, 3);
        let s_cnt = s_valid
            .to_kind(Kind::Float)
            .sum_dim_intlist([1].as_slice(), false, Kind::Float)
            .clamp_min(1.0)
            .unsqueeze(-1);
        let o_cnt = o_valid
            .to_kind(Kind::Float)
            .sum_dim_intlist([1].as_slice(), false, Kind::Float)
            .clamp_min(1.0)
            .unsqueeze(-1);
        let s_mean = s_tok.sum_dim_intlist([1].as_slice(), false, Kind::Float) / &s_cnt;
        let o_mean = o_tok.sum_dim_intlist([1].as_slice(), false, Kind::Float) / &o_cnt;
        let s_max = s_tok
            .where_scalarother(&s_valid.unsqueeze(-1), -1.0e9)
            .max_dim(1, false)
            .0
            * s_valid.any_dim(1, true).to_kind(Kind::Float);
        let o_max = o_tok
            .where_scalarother(&o_valid.unsqueeze(-1), -1.0e9)
            .max_dim(1, false)
            .0
            * o_valid.any_dim(1, true).to_kind(Kind::Float);
        let cat_ref = Tensor::cat(&[&g, &g_tok, &s_mean, &s_max, &o_mean, &o_max], 1);
        let cat_diff = (&cat - &cat_ref).abs().max().double_value(&[]);
        assert!(
            cat_diff < 1.0e-5,
            "fused_entity_pool_cat mismatch ({entity_dim}): {cat_diff}"
        );

        let router_logits = Tensor::randn([batch, moe_experts], (Kind::Float, dev));
        let moe_total_dim = hidden_dim + moe_experts * moe_expert_dim;
        let fc1_out = Tensor::randn([batch, moe_total_dim], (Kind::Float, dev));
        let comb = fused_moe_gate_silu(&router_logits, &fc1_out, hidden_dim, moe_expert_dim);
        assert_eq!(comb.size(), [batch, moe_total_dim]);
        let probs = router_logits.softmax(-1, Kind::Float);
        let l2 = (&probs * &probs)
            .sum_dim_intlist([-1].as_slice(), true, Kind::Float)
            .clamp_min(1.0e-12)
            .sqrt();
        let gates = &probs / l2;
        let shared_ones = Tensor::ones([batch, hidden_dim / moe_expert_dim], (Kind::Float, dev));
        let full_gates = Tensor::cat(&[&shared_ones, &gates], 1).unsqueeze(-1);
        let comb_ref =
            (fc1_out
                .silu()
                .view([batch, moe_total_dim / moe_expert_dim, moe_expert_dim])
                * full_gates)
                .view([batch, moe_total_dim]);
        let moe_diff = (&comb - &comb_ref).abs().max().double_value(&[]);
        assert!(
            moe_diff < 1.0e-4,
            "fused_moe_gate_silu mismatch ({hidden_dim}, {moe_experts}, {moe_expert_dim}): {moe_diff}"
        );
    }

    #[test]
    fn parameterized_trunk_kernels_parity() {
        if !has_fused_kernels() {
            return;
        }
        // STUDENT_256
        eager_trunk_ops_parity(8, 64, 4, 256, 4, 64);
        // TEACHER_512
        eager_trunk_ops_parity(8, 128, 8, 512, 4, 128);
        // Alternate 128/4 fast path + 8 experts
        eager_trunk_ops_parity(8, 128, 4, 512, 8, 64);
        // Generic attn7 fallback + >256 entity_dim pooling + 6 experts
        eager_trunk_ops_parity(4, 320, 10, 384, 6, 64);
        // Zero-batch no-op
        eager_trunk_ops_parity(0, 128, 8, 512, 4, 128);
    }
}
