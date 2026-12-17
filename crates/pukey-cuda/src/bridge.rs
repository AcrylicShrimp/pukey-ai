//! Isolated FFI bridge to LibTorch `at::cuda::CUDAGraph`, `c10::cuda::CUDAStreamGuard`,
//! CUDA events, BF16 autocast (cache disabled for graph capture), scoped autocast disable for
//! FP32 fused inference kernels, TF32 flags, and page-locked (pinned) CUDA host buffers.

#[cfg(has_cuda_graph)]
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use tch::{Device, Kind, Tensor};

#[cfg(any(has_cuda_kernels, test))]
const MAX_KERNEL_BATCH: usize = 1_000_000;
#[cfg(any(has_cuda_kernels, test))]
const MAX_ENTITY_DIM: i64 = 512;
#[cfg(any(has_cuda_kernels, test))]
const MAX_HIDDEN_DIM: i64 = 2048;
#[cfg(any(has_cuda_kernels, test))]
const MAX_ATTN_HEADS: i64 = 16;
#[cfg(any(has_cuda_kernels, test))]
const MAX_HEAD_DIM: i64 = 64;
#[cfg(any(has_cuda_kernels, test))]
const MAX_MOE_EXPERTS: i64 = 16;

#[cfg(any(has_cuda_kernels, test))]
#[inline]
fn check_kernel_batch(b: usize) -> i64 {
    assert!(
        b <= MAX_KERNEL_BATCH,
        "CUDA kernel batch {b} exceeds MAX_KERNEL_BATCH ({MAX_KERNEL_BATCH})"
    );
    i64::try_from(b).expect("batch fits i64")
}

#[cfg(any(has_cuda_kernels, test))]
#[inline]
fn checked_mul_usize(a: usize, b: usize, ctx: &str) -> usize {
    a.checked_mul(b)
        .unwrap_or_else(|| panic!("{ctx}: element count overflow ({a} * {b})"))
}

#[cfg(any(has_cuda_kernels, test))]
#[inline]
fn validate_entity_dim(entity_dim: i64, ctx: &str) -> (usize, i32) {
    assert!(
        (1..=MAX_ENTITY_DIM).contains(&entity_dim),
        "{ctx} entity_dim={entity_dim} out of range 1..={MAX_ENTITY_DIM}"
    );
    (entity_dim as usize, entity_dim as i32)
}

#[cfg(any(has_cuda_kernels, test))]
#[inline]
fn validate_attn_dims(entity_dim: i64, attn_heads: i64) -> (usize, i32, i32) {
    let (ed_usize, ed_i32) = validate_entity_dim(entity_dim, "fused_attn7");
    assert!(
        (1..=MAX_ATTN_HEADS).contains(&attn_heads),
        "fused_attn7 attn_heads={attn_heads} out of range 1..={MAX_ATTN_HEADS}"
    );
    assert_eq!(
        entity_dim % attn_heads,
        0,
        "fused_attn7 entity_dim={entity_dim} not divisible by attn_heads={attn_heads}"
    );
    let head_dim = entity_dim / attn_heads;
    assert!(
        (1..=MAX_HEAD_DIM).contains(&head_dim),
        "fused_attn7 head_dim={head_dim} out of range 1..={MAX_HEAD_DIM}"
    );
    (ed_usize, ed_i32, attn_heads as i32)
}

#[cfg(any(has_cuda_kernels, test))]
#[inline]
fn validate_moe_dims(
    hidden_dim: i64,
    moe_experts: i64,
    moe_expert_dim: i64,
) -> (usize, usize, i32, i32, i32, i64) {
    assert!(
        (1..=MAX_HIDDEN_DIM).contains(&hidden_dim),
        "fused_moe_gate_silu hidden_dim={hidden_dim} out of range 1..={MAX_HIDDEN_DIM}"
    );
    assert!(
        (1..=MAX_MOE_EXPERTS).contains(&moe_experts),
        "fused_moe_gate_silu moe_experts={moe_experts} out of range 1..={MAX_MOE_EXPERTS}"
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
    let moe_total_dim = hidden_dim
        .checked_add(
            moe_experts
                .checked_mul(moe_expert_dim)
                .expect("moe_experts * moe_expert_dim overflow"),
        )
        .expect("moe_total_dim overflow");
    (
        moe_experts as usize,
        usize::try_from(moe_total_dim).expect("moe_total_dim fits usize"),
        hidden_dim as i32,
        moe_experts as i32,
        i32::try_from(moe_expert_dim).expect("moe_expert_dim fits i32"),
        moe_total_dim,
    )
}

#[cfg(any(has_cuda_kernels, test))]
#[inline]
fn ranges_overlap(a_ptr: usize, a_bytes: usize, b_ptr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    let a_end = a_ptr.checked_add(a_bytes).expect("address range overflow");
    let b_end = b_ptr.checked_add(b_bytes).expect("address range overflow");
    a_ptr < b_end && b_ptr < a_end
}

#[cfg(has_cuda_kernels)]
#[inline]
fn assert_no_alias(out: &Tensor, out_bytes: usize, input: &Tensor, in_bytes: usize, name: &str) {
    if out.device() != input.device() {
        return;
    }
    assert!(
        !ranges_overlap(
            out.data_ptr() as usize,
            out_bytes,
            input.data_ptr() as usize,
            in_bytes,
        ),
        "output tensor aliases input tensor `{name}`"
    );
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
        pub fn pukey_cuda_stream_sync_current(dev_idx: i32) -> i32;
        pub fn pukey_cuda_device_synchronize(dev_idx: i32) -> i32;
        pub fn pukey_cuda_event_create(dev_idx: i32, out_ev: *mut *mut c_void) -> i32;
        pub fn pukey_cuda_event_drop(e: *mut c_void);
        pub fn pukey_cuda_event_record_current(e: *mut c_void, dev_idx: i32) -> i32;
        pub fn pukey_cuda_event_wait_current(e: *mut c_void, dev_idx: i32) -> i32;
        pub fn pukey_cuda_event_sync(e: *mut c_void) -> i32;
        pub fn pukey_cuda_event_query(e: *mut c_void) -> i32;
        pub fn pukey_cuda_autocast_bf16_enter() -> *mut c_void;
        pub fn pukey_cuda_autocast_bf16_exit(g: *mut c_void);
        pub fn pukey_cuda_autocast_disable_enter() -> bool;
        pub fn pukey_cuda_autocast_disable_exit(prev_enabled: bool);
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
            batch: i64,
            entity_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_attn7(
            qkv: *const f32,
            tok_valid: *const u8,
            out_ctx: *mut f32,
            batch: i64,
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
            batch: i64,
            entity_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_entity_pool_cat(
            obs: *const f32,
            tokens: *const f32,
            tok_valid: *const u8,
            out_cat: *mut f32,
            batch: i64,
            entity_dim: i32,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_moe_gate_silu(
            router_logits: *const f32,
            fc1_out: *const f32,
            out_comb: *mut f32,
            batch: i64,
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
            batch: i64,
            dev_idx: i32,
        ) -> i32;
        #[cfg(has_cuda_kernels)]
        pub fn pukey_cuda_critic_pack(
            v_logits: *const f32,
            bin_centers: *const f32,
            surv_logits: *const f32,
            out_crit: *mut f32,
            batch: i64,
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

#[cfg(all(test, has_cuda_graph))]
mod test_faults {
    use std::cell::Cell;

    thread_local! {
        static FAIL_EVENT_RECORD: Cell<bool> = const { Cell::new(false) };
        static FAIL_STREAM_SYNC: Cell<bool> = const { Cell::new(false) };
        static FAIL_D2H_SYNC: Cell<bool> = const { Cell::new(false) };
        static FAIL_DEVICE_SYNC: Cell<bool> = const { Cell::new(false) };
        static DEVICE_SYNC_CALLS: Cell<usize> = const { Cell::new(0) };
        static STREAM_SYNC_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub struct FaultGuard;

    impl Drop for FaultGuard {
        fn drop(&mut self) {
            clear_all();
        }
    }

    pub fn arm_guard() -> FaultGuard {
        clear_all();
        reset_counts();
        FaultGuard
    }

    pub fn clear_all() {
        FAIL_EVENT_RECORD.with(|c| c.set(false));
        FAIL_STREAM_SYNC.with(|c| c.set(false));
        FAIL_D2H_SYNC.with(|c| c.set(false));
        FAIL_DEVICE_SYNC.with(|c| c.set(false));
    }

    pub fn reset_counts() {
        DEVICE_SYNC_CALLS.with(|c| c.set(0));
        STREAM_SYNC_CALLS.with(|c| c.set(0));
    }

    pub fn set_fail_event_record(v: bool) {
        FAIL_EVENT_RECORD.with(|c| c.set(v));
    }

    pub fn set_fail_stream_sync(v: bool) {
        FAIL_STREAM_SYNC.with(|c| c.set(v));
    }

    pub fn set_fail_d2h_sync(v: bool) {
        FAIL_D2H_SYNC.with(|c| c.set(v));
    }

    pub fn set_fail_device_sync(v: bool) {
        FAIL_DEVICE_SYNC.with(|c| c.set(v));
    }

    pub fn fail_event_record() -> bool {
        FAIL_EVENT_RECORD.with(|c| c.get())
    }

    pub fn fail_stream_sync() -> bool {
        FAIL_STREAM_SYNC.with(|c| c.get())
    }

    pub fn fail_d2h_sync() -> bool {
        FAIL_D2H_SYNC.with(|c| c.get())
    }

    pub fn fail_device_sync() -> bool {
        FAIL_DEVICE_SYNC.with(|c| c.get())
    }

    pub fn record_device_sync_call() {
        DEVICE_SYNC_CALLS.with(|c| c.set(c.get() + 1));
    }

    pub fn record_stream_sync_call() {
        STREAM_SYNC_CALLS.with(|c| c.set(c.get() + 1));
    }

    pub fn device_sync_calls() -> usize {
        DEVICE_SYNC_CALLS.with(|c| c.get())
    }

    pub fn stream_sync_calls() -> usize {
        STREAM_SYNC_CALLS.with(|c| c.get())
    }
}

#[cfg(has_cuda_graph)]
#[inline]
fn try_device_synchronize(dev_idx: usize) -> i32 {
    #[cfg(test)]
    {
        test_faults::record_device_sync_call();
        if test_faults::fail_device_sync() {
            return 1;
        }
    }
    let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
    #[allow(unsafe_code)]
    // SAFETY: Synchronizes CUDA device `dev_idx` after setting `CUDAGuard`.
    unsafe {
        ffi::pukey_cuda_device_synchronize(idx)
    }
}

#[cfg(has_cuda_graph)]
#[inline]
fn record_event_current_raw(ev_raw: *mut std::ffi::c_void, idx: i32) -> i32 {
    #[cfg(test)]
    if test_faults::fail_event_record() {
        return 1;
    }
    #[allow(unsafe_code)]
    // SAFETY: `ev_raw` is a live `PukeyEvent` bound to device `idx`.
    unsafe {
        ffi::pukey_cuda_event_record_current(ev_raw, idx)
    }
}

#[cfg(has_cuda_graph)]
#[inline]
fn sync_current_stream_raw(idx: i32) -> i32 {
    #[cfg(test)]
    {
        test_faults::record_stream_sync_call();
        if test_faults::fail_stream_sync() {
            return 1;
        }
    }
    #[allow(unsafe_code)]
    // SAFETY: Synchronizes LibTorch's current CUDA stream on device `idx`.
    unsafe {
        ffi::pukey_cuda_stream_sync_current(idx)
    }
}

#[cfg(has_cuda_graph)]
#[inline]
fn memcpy_d2h_sync_raw(
    dst_host: *mut std::ffi::c_void,
    src_gpu: *const std::ffi::c_void,
    bytes: usize,
    idx: i32,
) -> i32 {
    #[cfg(test)]
    if test_faults::fail_d2h_sync() {
        #[allow(unsafe_code)]
        // SAFETY: Caller verified bounds, dtype, contiguity, and CUDA device `idx`.
        let async_rc = unsafe { ffi::pukey_cuda_memcpy_d2h_async(dst_host, src_gpu, bytes, idx) };
        assert_eq!(
            async_rc, 0,
            "pukey_cuda_memcpy_d2h_async during fault injection failed"
        );
        return 1;
    }
    #[allow(unsafe_code)]
    // SAFETY: Caller verified bounds, dtype, contiguity, and CUDA device `idx`.
    unsafe {
        ffi::pukey_cuda_memcpy_d2h_sync(dst_host, src_gpu, bytes, idx)
    }
}

/// Synchronizes all streams on CUDA device `dev_idx`.
pub fn device_synchronize(dev_idx: usize) {
    #[cfg(has_cuda_graph)]
    {
        let rc = try_device_synchronize(dev_idx);
        assert_eq!(
            rc, 0,
            "pukey_cuda_device_synchronize(dev={dev_idx}) failed (rc={rc})"
        );
    }
    #[cfg(not(has_cuda_graph))]
    {
        let _ = dev_idx;
        panic!("device_synchronize called without CUDA Graph support")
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

/// Lightweight timing-disabled CUDA event bound to a specific CUDA device index (`!Send + !Sync`).
pub struct CudaEvent {
    #[cfg(has_cuda_graph)]
    raw: *mut std::ffi::c_void,
    dev_idx: usize,
    #[cfg(not(has_cuda_graph))]
    _nosend: PhantomData<*mut ()>,
}

impl CudaEvent {
    pub fn new(dev_idx: usize) -> Self {
        #[cfg(has_cuda_graph)]
        {
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            #[allow(unsafe_code)]
            // SAFETY: `out_ev` is a valid aligned pointer to `*mut c_void`.
            let rc = unsafe { ffi::pukey_cuda_event_create(idx, &mut raw) };
            assert!(
                rc == 0 && !raw.is_null(),
                "pukey_cuda_event_create({dev_idx}) failed (rc={rc})"
            );
            Self { raw, dev_idx }
        }
        #[cfg(not(has_cuda_graph))]
        {
            let _ = dev_idx;
            panic!("CudaEvent::new called without CUDA Graph support")
        }
    }

    #[inline]
    pub fn device_index(&self) -> usize {
        self.dev_idx
    }

    #[inline]
    pub fn record_current(&self, dev_idx: usize) {
        assert_eq!(
            self.dev_idx, dev_idx,
            "CudaEvent::record_current on device {dev_idx} but event is bound to device {}",
            self.dev_idx
        );
        #[cfg(has_cuda_graph)]
        {
            let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
            #[allow(unsafe_code)]
            let rc = unsafe { ffi::pukey_cuda_event_record_current(self.raw, idx) };
            assert_eq!(rc, 0, "pukey_cuda_event_record_current failed");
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

#[cfg(has_cuda_graph)]
impl Drop for CudaEvent {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: Allocated by `pukey_cuda_event_create`, dropped once.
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

/// RAII guard temporarily disabling CUDA autocast while preserving its prior enabled state
/// (`!Send + !Sync`).
///
/// # FP32 Contract for Fused Kernels
/// All fused inference kernels (`fused_build_tokens`, `fused_attn7`, `fused_residual_mask`,
/// `fused_entity_pool_cat`, `fused_moe_gate_silu`, `fused_actor_heads_lsm`,
/// `fused_critic_pack`) operate exclusively on contiguous `Kind::Float` (FP32) tensors and
/// receive raw `float*` pointers without dtype metadata. Callers entering a fused inference
/// path from an outer BF16/FP16 autocast scope must hold `CudaAutocastDisableGuard::enter()`
/// across all preceding linear projections and fused kernel launches so intermediate
/// activations stay FP32, restoring the outer autocast state on drop.
pub struct CudaAutocastDisableGuard {
    #[cfg(has_cuda_graph)]
    prev_enabled: bool,
    _nosend: PhantomData<*mut ()>,
}

impl CudaAutocastDisableGuard {
    pub fn enter() -> Self {
        #[cfg(has_cuda_graph)]
        {
            #[allow(unsafe_code)]
            let prev_enabled = unsafe { ffi::pukey_cuda_autocast_disable_enter() };
            Self {
                prev_enabled,
                _nosend: PhantomData,
            }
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
impl Drop for CudaAutocastDisableGuard {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        // SAFETY: Restores the CUDA autocast enabled flag captured by
        // `pukey_cuda_autocast_disable_enter`.
        unsafe {
            ffi::pukey_cuda_autocast_disable_exit(self.prev_enabled);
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DmaSyncState {
    Idle,
    PendingEvent,
    UnconfirmedStream(usize),
}

#[cfg(has_cuda_graph)]
struct DmaEventSlot {
    ev: RefCell<Option<CudaEvent>>,
    state: Cell<DmaSyncState>,
}

#[cfg(has_cuda_graph)]
impl DmaEventSlot {
    fn new() -> Self {
        Self {
            ev: RefCell::new(None),
            state: Cell::new(DmaSyncState::Idle),
        }
    }

    #[inline]
    fn wait(&self) {
        match self.state.get() {
            DmaSyncState::Idle => {}
            DmaSyncState::PendingEvent => {
                // Keep PendingEvent until synchronize() succeeds so failures stay fail-closed.
                let slot = self.ev.borrow();
                let ev = slot.as_ref().expect("dma_ev missing in PendingEvent");
                ev.synchronize();
                self.state.set(DmaSyncState::Idle);
            }
            DmaSyncState::UnconfirmedStream(dev_idx) => {
                // Keep UnconfirmedStream until full-device synchronization succeeds: unwinding
                // through `CudaStream::with_current` may have changed the thread's current stream.
                let rc = try_device_synchronize(dev_idx);
                assert_eq!(
                    rc, 0,
                    "pukey_cuda_device_synchronize(dev={dev_idx}) failed (rc={rc})"
                );
                self.state.set(DmaSyncState::Idle);
            }
        }
    }

    #[inline]
    fn prepare(&self, dev_idx: usize) {
        self.wait();
        let mut slot = self.ev.borrow_mut();
        let needs_new = slot.as_ref().is_none_or(|ev| ev.device_index() != dev_idx);
        if needs_new {
            *slot = Some(CudaEvent::new(dev_idx));
        }
    }

    #[inline]
    fn mark_unconfirmed(&self, dev_idx: usize) {
        self.state.set(DmaSyncState::UnconfirmedStream(dev_idx));
    }

    #[inline]
    fn record_or_sync(&self, dev_idx: usize) {
        let idx = i32::try_from(dev_idx).expect("dev_idx fits i32");
        let slot = self.ev.borrow();
        let ev = slot.as_ref().expect("dma_ev prepared");
        assert_eq!(ev.device_index(), dev_idx);
        let rc = record_event_current_raw(ev.raw, idx);
        if rc != 0 {
            // Async DMA was already enqueued on `dev_idx`'s current stream; drain it before
            // unwinding so host pinned memory cannot race with Drop/subsequent reads.
            let sync_rc = sync_current_stream_raw(idx);
            if sync_rc != 0 {
                self.state.set(DmaSyncState::UnconfirmedStream(dev_idx));
            }
            panic!(
                "pukey_cuda_event_record_current(dev={dev_idx}) failed (rc={rc}, stream_sync_rc={sync_rc})"
            );
        }
        self.state.set(DmaSyncState::PendingEvent);
    }
}

#[cfg(has_cuda_graph)]
enum PinnedF32Storage {
    Cuda(*mut f32, usize),
    Heap(Vec<f32>),
}

/// Page-locked (pinned) host buffer for fast async DMA transfers with CUDA tensors (`!Send + !Sync`).
/// Falls back to a normal heap `Vec<f32>` when CUDA is unavailable at compile or runtime.
/// Tracks an internal CUDA event bound to the active tensor's CUDA device for every async DMA so
/// safe slice access and `Drop` cannot race with in-flight host/device copies.
pub struct PinnedF32Buf {
    #[cfg(has_cuda_graph)]
    storage: PinnedF32Storage,
    #[cfg(has_cuda_graph)]
    dma: DmaEventSlot,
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
                    dma: DmaEventSlot::new(),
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
                dma: DmaEventSlot::new(),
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
            self.dma.wait();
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
            self.dma.prepare(dev_idx);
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
            self.dma.record_or_sync(dev_idx);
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
            self.dma.prepare(dev_idx);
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
            self.dma.record_or_sync(dev_idx);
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
            let rc = memcpy_d2h_sync_raw(
                dst_ptr,
                src.data_ptr() as *const std::ffi::c_void,
                bytes,
                idx,
            );
            if rc != 0 {
                self.dma.mark_unconfirmed(dev_idx);
                panic!("pukey_cuda_memcpy_d2h_sync failed");
            }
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
    dma: DmaEventSlot,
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
                    dma: DmaEventSlot::new(),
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
                dma: DmaEventSlot::new(),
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
            self.dma.wait();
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
            self.dma.prepare(dev_idx);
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
            self.dma.record_or_sync(dev_idx);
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
        let (ed_usize, ed_i32) = validate_entity_dim(entity_dim, "fused_build_tokens");
        let b = usize::try_from(b_i64).expect("batch fits usize");
        let bi = check_kernel_batch(b);
        let b3_i64 = b_i64.checked_mul(3).expect("batch * 3 overflow");
        let check_tok_shape = |t: &Tensor, name: &str| {
            let sz = t.size();
            assert!(
                sz == [b3_i64, entity_dim] || sz == [b_i64, 3, entity_dim],
                "fused_build_tokens {name} shape {sz:?} != [{b3_i64}, {entity_dim}] or [{b_i64}, 3, {entity_dim}]",
            );
        };
        check_tok_shape(tok_s, "tok_s");
        check_tok_shape(tok_o, "tok_o");

        let obs_numel = checked_mul_usize(b, 398, "fused_build_tokens obs");
        let tok_g_numel = checked_mul_usize(b, ed_usize, "fused_build_tokens tok_g");
        let tok_3_numel = checked_mul_usize(
            checked_mul_usize(b, 3, "fused_build_tokens tok_3"),
            ed_usize,
            "fused_build_tokens tok_3",
        );
        let out_tokens_numel = checked_mul_usize(
            checked_mul_usize(b, 7, "fused_build_tokens out_tokens"),
            ed_usize,
            "fused_build_tokens out_tokens",
        );
        let out_valid_numel = checked_mul_usize(b, 7, "fused_build_tokens out_valid");

        let Device::Cuda(dev_idx) = obs.device() else {
            panic!("fused_build_tokens requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        let obs_ptr = cuda_f32_ptr(obs, obs_numel, dev_idx);
        let tok_g_ptr = cuda_f32_ptr(tok_g, tok_g_numel, dev_idx);
        let tok_s_ptr = cuda_f32_ptr(tok_s, tok_3_numel, dev_idx);
        let tok_o_ptr = cuda_f32_ptr(tok_o, tok_3_numel, dev_idx);

        let dev = Device::Cuda(dev_idx);
        let out_tokens = Tensor::empty([b_i64, 7, entity_dim], (Kind::Float, dev));
        let out_valid = Tensor::empty([b_i64, 7], (Kind::Bool, dev));
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_build_tokens(
                obs_ptr,
                tok_g_ptr,
                tok_s_ptr,
                tok_o_ptr,
                cuda_f32_mut_ptr(&out_tokens, out_tokens_numel, dev_idx),
                cuda_bool_mut_ptr(&out_valid, out_valid_numel, dev_idx),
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
        let (ed_usize, ed_i32, heads_i32) = validate_attn_dims(entity_dim, attn_heads);
        assert_eq!(
            tok_valid.size(),
            [b_i64, 7],
            "fused_attn7 tok_valid shape mismatch: {:?} vs [{b_i64}, 7]",
            tok_valid.size()
        );

        let b = usize::try_from(b_i64).expect("batch fits usize");
        let bi = check_kernel_batch(b);
        let out_numel = checked_mul_usize(
            checked_mul_usize(b, 7, "fused_attn7 out"),
            ed_usize,
            "fused_attn7 out",
        );
        let qkv_numel = checked_mul_usize(out_numel, 3, "fused_attn7 qkv");
        let valid_numel = checked_mul_usize(b, 7, "fused_attn7 tok_valid");

        let Device::Cuda(dev_idx) = qkv.device() else {
            panic!("fused_attn7 requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        let qkv_ptr = cuda_f32_ptr(qkv, qkv_numel, dev_idx);
        let valid_ptr = cuda_bool_ptr(tok_valid, valid_numel, dev_idx);

        let out_ctx = Tensor::empty([b_i64, 7, entity_dim], (Kind::Float, Device::Cuda(dev_idx)));
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_attn7(
                qkv_ptr,
                valid_ptr,
                cuda_f32_mut_ptr(&out_ctx, out_numel, dev_idx),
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
        let (ed_usize, ed_i32) = validate_entity_dim(entity_dim, "fused_residual_mask");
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
        let bi = check_kernel_batch(b);
        let row_numel = checked_mul_usize(
            checked_mul_usize(b, 7, "fused_residual_mask row"),
            ed_usize,
            "fused_residual_mask row",
        );
        let valid_numel = checked_mul_usize(b, 7, "fused_residual_mask tok_valid");

        let Device::Cuda(dev_idx) = a.device() else {
            panic!("fused_residual_mask requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        let a_ptr = cuda_f32_ptr(a, row_numel, dev_idx);
        let b_ptr = cuda_f32_ptr(b_in, row_numel, dev_idx);
        let valid_ptr = cuda_bool_ptr(tok_valid, valid_numel, dev_idx);

        let out = Tensor::empty([b_i64, 7, entity_dim], (Kind::Float, Device::Cuda(dev_idx)));
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_residual_mask(
                a_ptr,
                b_ptr,
                valid_ptr,
                cuda_f32_mut_ptr(&out, row_numel, dev_idx),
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
        let (ed_usize, ed_i32) = validate_entity_dim(entity_dim, "fused_entity_pool_cat");
        assert_eq!(
            tok_valid.size(),
            [b_i64, 7],
            "fused_entity_pool_cat tok_valid shape mismatch: {:?} vs [{b_i64}, 7]",
            tok_valid.size()
        );

        let cat_dim = 182i64
            .checked_add(entity_dim.checked_mul(5).expect("5 * entity_dim overflow"))
            .expect("cat_dim overflow");
        let b = usize::try_from(b_i64).expect("batch fits usize");
        let bi = check_kernel_batch(b);
        let cat_usize = usize::try_from(cat_dim).expect("cat_dim fits usize");
        let obs_numel = checked_mul_usize(b, 398, "fused_entity_pool_cat obs");
        let tok_numel = checked_mul_usize(
            checked_mul_usize(b, 7, "fused_entity_pool_cat tokens"),
            ed_usize,
            "fused_entity_pool_cat tokens",
        );
        let valid_numel = checked_mul_usize(b, 7, "fused_entity_pool_cat tok_valid");
        let cat_numel = checked_mul_usize(b, cat_usize, "fused_entity_pool_cat out_cat");

        let Device::Cuda(dev_idx) = obs.device() else {
            panic!("fused_entity_pool_cat requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        let obs_ptr = cuda_f32_ptr(obs, obs_numel, dev_idx);
        let tok_ptr = cuda_f32_ptr(tokens, tok_numel, dev_idx);
        let valid_ptr = cuda_bool_ptr(tok_valid, valid_numel, dev_idx);

        let out_cat = Tensor::empty([b_i64, cat_dim], (Kind::Float, Device::Cuda(dev_idx)));
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_entity_pool_cat(
                obs_ptr,
                tok_ptr,
                valid_ptr,
                cuda_f32_mut_ptr(&out_cat, cat_numel, dev_idx),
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
        let (experts_usize, total_usize, hidden_i32, experts_i32, expert_dim_i32, moe_total_dim) =
            validate_moe_dims(hidden_dim, moe_experts, moe_expert_dim);
        assert_eq!(
            fc1_out.size(),
            [b_i64, moe_total_dim],
            "fused_moe_gate_silu fc1_out shape mismatch: {:?} vs [{b_i64}, {moe_total_dim}]",
            fc1_out.size()
        );

        let b = usize::try_from(b_i64).expect("batch fits usize");
        let bi = check_kernel_batch(b);
        let rl_numel = checked_mul_usize(b, experts_usize, "fused_moe_gate_silu router_logits");
        let fc1_numel = checked_mul_usize(b, total_usize, "fused_moe_gate_silu fc1_out");

        let Device::Cuda(dev_idx) = router_logits.device() else {
            panic!("fused_moe_gate_silu requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");
        let rl_ptr = cuda_f32_ptr(router_logits, rl_numel, dev_idx);
        let fc1_ptr = cuda_f32_ptr(fc1_out, fc1_numel, dev_idx);

        let out_comb = Tensor::empty([b_i64, moe_total_dim], (Kind::Float, Device::Cuda(dev_idx)));
        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_moe_gate_silu(
                rl_ptr,
                fc1_ptr,
                cuda_f32_mut_ptr(&out_comb, fc1_numel, dev_idx),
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
        let mask_sz = mask.size();
        assert_eq!(
            mask_sz.len(),
            2,
            "fused_actor_heads_lsm mask must be 2D, got {mask_sz:?}"
        );
        let b_i64 = mask_sz[0];
        assert_eq!(
            mask_sz[1], 48,
            "fused_actor_heads_lsm mask dim 1 must be 48, got {mask_sz:?}"
        );
        assert_eq!(
            out_lp.size(),
            [b_i64, 48],
            "fused_actor_heads_lsm out_lp shape mismatch: {:?} vs [{b_i64}, 48]",
            out_lp.size()
        );
        let b = usize::try_from(b_i64).expect("batch fits usize");
        let bi = check_kernel_batch(b);
        let Device::Cuda(dev_idx) = mask.device() else {
            panic!("fused_actor_heads_lsm requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");

        let n2 = checked_mul_usize(b, 2, "fused_actor_heads_lsm *2");
        let n3 = checked_mul_usize(b, 3, "fused_actor_heads_lsm *3");
        let n12 = checked_mul_usize(b, 12, "fused_actor_heads_lsm *12");
        let n15 = checked_mul_usize(b, 15, "fused_actor_heads_lsm *15");
        let n18 = checked_mul_usize(b, 18, "fused_actor_heads_lsm *18");
        let n48 = checked_mul_usize(b, 48, "fused_actor_heads_lsm *48");

        let raw_b_ptr = cuda_f32_ptr(raw_b, n2, dev_idx);
        let raw_tf_ptr = cuda_f32_ptr(raw_tf, n12, dev_idx);
        let raw_slot_ptr = cuda_f32_ptr(raw_slot, n18, dev_idx);
        let raw_disc_ptr = cuda_f32_ptr(raw_disc, n15, dev_idx);
        let raw_fr_ptr = cuda_f32_ptr(raw_fr, n2, dev_idx);
        let raw_sd_ptr = cuda_f32_ptr(raw_sd, n2, dev_idx);
        let raw_off_ptr = cuda_f32_ptr(raw_off, n3, dev_idx);
        let mask_ptr = cuda_bool_ptr(mask, n48, dev_idx);
        let out_lp_ptr = cuda_f32_mut_ptr(out_lp, n48, dev_idx);

        let f32_bytes = std::mem::size_of::<f32>();
        let out_bytes = checked_mul_usize(n48, f32_bytes, "out_lp bytes");
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_b,
            checked_mul_usize(n2, f32_bytes, "raw_b bytes"),
            "raw_b",
        );
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_tf,
            checked_mul_usize(n12, f32_bytes, "raw_tf bytes"),
            "raw_tf",
        );
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_slot,
            checked_mul_usize(n18, f32_bytes, "raw_slot bytes"),
            "raw_slot",
        );
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_disc,
            checked_mul_usize(n15, f32_bytes, "raw_disc bytes"),
            "raw_disc",
        );
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_fr,
            checked_mul_usize(n2, f32_bytes, "raw_fr bytes"),
            "raw_fr",
        );
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_sd,
            checked_mul_usize(n2, f32_bytes, "raw_sd bytes"),
            "raw_sd",
        );
        assert_no_alias(
            out_lp,
            out_bytes,
            raw_off,
            checked_mul_usize(n3, f32_bytes, "raw_off bytes"),
            "raw_off",
        );
        assert_no_alias(out_lp, out_bytes, mask, n48, "mask");

        #[allow(unsafe_code)]
        let rc = unsafe {
            ffi::pukey_cuda_actor_heads_lsm(
                raw_b_ptr,
                raw_tf_ptr,
                raw_slot_ptr,
                raw_disc_ptr,
                raw_fr_ptr,
                raw_sd_ptr,
                raw_off_ptr,
                mask_ptr,
                out_lp_ptr,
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
        let v_sz = v_logits.size();
        assert_eq!(
            v_sz.len(),
            2,
            "fused_critic_pack v_logits must be 2D, got {v_sz:?}"
        );
        let b_i64 = v_sz[0];
        assert_eq!(
            v_sz[1], 65,
            "fused_critic_pack v_logits dim 1 must be 65, got {v_sz:?}"
        );
        assert_eq!(
            surv_logits.size(),
            [b_i64, 3],
            "fused_critic_pack surv_logits shape mismatch: {:?} vs [{b_i64}, 3]",
            surv_logits.size()
        );
        assert_eq!(
            out_crit.size(),
            [b_i64, 4],
            "fused_critic_pack out_crit shape mismatch: {:?} vs [{b_i64}, 4]",
            out_crit.size()
        );
        let b = usize::try_from(b_i64).expect("batch fits usize");
        let bi = check_kernel_batch(b);
        let Device::Cuda(dev_idx) = v_logits.device() else {
            panic!("fused_critic_pack requires CUDA tensor");
        };
        let di = i32::try_from(dev_idx).expect("dev_idx fits i32");

        let n65 = checked_mul_usize(b, 65, "fused_critic_pack v_logits");
        let n3 = checked_mul_usize(b, 3, "fused_critic_pack surv_logits");
        let n4 = checked_mul_usize(b, 4, "fused_critic_pack out_crit");

        let v_ptr = cuda_f32_ptr(v_logits, n65, dev_idx);
        let bc_ptr = cuda_f32_ptr(bin_centers, 65, dev_idx);
        let surv_ptr = cuda_f32_ptr(surv_logits, n3, dev_idx);
        let out_ptr = cuda_f32_mut_ptr(out_crit, n4, dev_idx);

        let f32_bytes = std::mem::size_of::<f32>();
        let out_bytes = checked_mul_usize(n4, f32_bytes, "out_crit bytes");
        assert_no_alias(
            out_crit,
            out_bytes,
            v_logits,
            checked_mul_usize(n65, f32_bytes, "v_logits bytes"),
            "v_logits",
        );
        assert_no_alias(
            out_crit,
            out_bytes,
            bin_centers,
            checked_mul_usize(65, f32_bytes, "bin_centers bytes"),
            "bin_centers",
        );
        assert_no_alias(
            out_crit,
            out_bytes,
            surv_logits,
            checked_mul_usize(n3, f32_bytes, "surv_logits bytes"),
            "surv_logits",
        );

        #[allow(unsafe_code)]
        let rc = unsafe { ffi::pukey_cuda_critic_pack(v_ptr, bc_ptr, surv_ptr, out_ptr, bi, di) };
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

    #[test]
    fn ranges_overlap_detects_aliasing_and_adjacent_non_overlapping() {
        assert!(!ranges_overlap(0x1000, 0, 0x1000, 64));
        assert!(!ranges_overlap(0x1000, 64, 0x1000, 0));
        assert!(!ranges_overlap(0x1000, 16, 0x1010, 16));
        assert!(!ranges_overlap(0x1010, 16, 0x1000, 16));
        assert!(ranges_overlap(0x1000, 16, 0x1000, 16));
        assert!(ranges_overlap(0x1000, 32, 0x1010, 4));
        assert!(ranges_overlap(0x1010, 4, 0x1000, 32));
        assert!(ranges_overlap(0x1000, 16, 0x100c, 16));
    }

    #[test]
    fn dimension_and_batch_validators_enforce_bounds() {
        assert_eq!(checked_mul_usize(7, 512, "test"), 3584);
        assert!(std::panic::catch_unwind(|| checked_mul_usize(usize::MAX, 2, "test")).is_err());

        assert_eq!(check_kernel_batch(0), 0);
        assert_eq!(
            check_kernel_batch(MAX_KERNEL_BATCH),
            MAX_KERNEL_BATCH as i64
        );
        assert!(std::panic::catch_unwind(|| check_kernel_batch(MAX_KERNEL_BATCH + 1)).is_err());

        assert_eq!(validate_entity_dim(512, "t"), (512, 512));
        assert!(std::panic::catch_unwind(|| validate_entity_dim(0, "t")).is_err());
        assert!(std::panic::catch_unwind(|| validate_entity_dim(513, "t")).is_err());

        assert_eq!(validate_attn_dims(512, 16), (512, 512, 16));
        assert!(std::panic::catch_unwind(|| validate_attn_dims(528, 16)).is_err());
        assert!(std::panic::catch_unwind(|| validate_attn_dims(512, 17)).is_err());
        assert!(std::panic::catch_unwind(|| validate_attn_dims(260, 4)).is_err());

        assert_eq!(
            validate_moe_dims(2048, 16, 128),
            (16, 4096, 2048, 16, 128, 4096)
        );
        assert!(std::panic::catch_unwind(|| validate_moe_dims(2049, 4, 1)).is_err());
        assert!(std::panic::catch_unwind(|| validate_moe_dims(512, 17, 64)).is_err());
        assert!(std::panic::catch_unwind(|| validate_moe_dims(512, 4, 0)).is_err());
        assert!(std::panic::catch_unwind(|| validate_moe_dims(512, 4, 100)).is_err());
    }

    #[allow(clippy::too_many_arguments)]
    fn eager_actor_heads_lsm_ref(
        raw_b: &Tensor,
        raw_tf: &Tensor,
        raw_slot: &Tensor,
        raw_disc: &Tensor,
        raw_fr: &Tensor,
        raw_sd: &Tensor,
        raw_off: &Tensor,
        mask: &Tensor,
    ) -> Tensor {
        const NEG: f64 = -1.0e9;
        let b = mask.size()[0];
        let b_usize = usize::try_from(b).expect("batch fits usize");
        assert_eq!(
            raw_off.numel(),
            checked_mul_usize(b_usize, 3, "eager_actor_heads_lsm_ref raw_off"),
            "eager_actor_heads_lsm_ref raw_off numel mismatch"
        );
        let lsm = |logits: &Tensor, m: &Tensor| -> Tensor {
            logits
                .where_scalarother(m, NEG)
                .log_softmax(-1, Kind::Float)
                .where_scalarother(m, NEG)
        };
        let lp_b = lsm(raw_b, &mask.narrow(1, 0, 2));

        let m_tf_direct = mask.narrow(1, 2, 7);
        let m_tf_fams = mask.narrow(1, 9, 15).view([b, 5, 3]).any_dim(2, false);
        let m_tf = Tensor::cat(&[&m_tf_direct, &m_tf_fams], 1);
        let lp_tf_fam = lsm(raw_tf, &m_tf);
        let lp_tf_direct = lp_tf_fam
            .narrow(1, 0, 7)
            .where_scalarother(&m_tf_direct, NEG);

        let slot_v = raw_slot.view([b, 3, 6]).transpose(1, 2); // [B, 6, 3]
        let lp_slot = lsm(
            &slot_v.narrow(1, 0, 5),
            &mask.narrow(1, 9, 15).view([b, 5, 3]),
        );
        let lp_tf_fams = (lp_tf_fam.narrow(1, 7, 5).unsqueeze(-1) + lp_slot)
            .reshape([b, 15])
            .where_scalarother(&mask.narrow(1, 9, 15), NEG);

        let lp_sg = lsm(&slot_v.select(1, 5), &mask.narrow(1, 24, 3));
        let lp_disc = lsm(raw_disc, &mask.narrow(1, 27, 15));
        let lp_fr = lsm(raw_fr, &mask.narrow(1, 42, 2));

        let m_off = mask.narrow(1, 44, 3);
        let m_shop_buy = m_off.any_dim(1, true);
        let m_shop_done = mask.narrow(1, 47, 1);
        let m_sd = Tensor::cat(&[&m_shop_buy, &m_shop_done], 1);
        let lp_sd = lsm(raw_sd, &m_sd);
        let lp_off = (lp_sd.narrow(1, 0, 1) + lsm(&raw_off.view([b, 3]), &m_off))
            .where_scalarother(&m_off, NEG);
        let lp_done = lp_sd.narrow(1, 1, 1).where_scalarother(&m_shop_done, NEG);

        Tensor::cat(
            &[
                &lp_b,
                &lp_tf_direct,
                &lp_tf_fams,
                &lp_sg,
                &lp_disc,
                &lp_fr,
                &lp_off,
                &lp_done,
            ],
            1,
        )
    }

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
        // Explicitly include all 4 slot/offer emptiness states in rows 0..4 when batch >= 4:
        // row 0: both empty, row 1: slots-only empty, row 2: offers-only empty, row 3: both present.
        let mut obs_vec = Vec::<f32>::try_from(&obs_cpu.flatten(0, -1)).unwrap();
        for b in 0..batch as usize {
            let has_slots = b != 0 && b != 1;
            let has_offers = b != 0 && b != 2;
            for s in 0..3 {
                obs_vec[b * 398 + 182 + s * 24 + 12] =
                    if has_slots && (b == 2 || b == 3 || (b + s) % 2 == 0) {
                        1.0
                    } else {
                        0.0
                    };
            }
            for o in 0..3 {
                obs_vec[b * 398 + 182 + 72 + o * 48] =
                    if has_offers && (b == 1 || b == 3 || (b + o) % 3 != 0) {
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

        let router_logits = Tensor::randn([batch, moe_experts], (Kind::Float, dev));
        let moe_total_dim = hidden_dim + moe_experts * moe_expert_dim;
        let fc1_out = Tensor::randn([batch, moe_total_dim], (Kind::Float, dev));
        let comb = fused_moe_gate_silu(&router_logits, &fc1_out, hidden_dim, moe_expert_dim);
        assert_eq!(comb.size(), [batch, moe_total_dim]);

        if batch == 0 {
            return;
        }

        // Independent reference tok_valid and tokens directly from obs and raw projections.
        let g_valid = Tensor::ones([batch, 1], (Kind::Bool, dev));
        let s_valid_ref = obs
            .narrow(1, 182, 72)
            .view([batch, 3, 24])
            .select(2, 12)
            .gt(0.5);
        let o_valid_ref = obs
            .narrow(1, 182 + 72, 144)
            .view([batch, 3, 48])
            .select(2, 0)
            .gt(0.5);
        let tok_valid_ref = Tensor::cat(&[&g_valid, &s_valid_ref, &o_valid_ref], 1);
        assert!(
            tok_valid.equal(&tok_valid_ref),
            "fused_build_tokens tok_valid mismatch"
        );
        if batch >= 4 {
            let v_cpu = Vec::<bool>::try_from(&tok_valid_ref.to_device(Device::Cpu).flatten(0, -1))
                .unwrap();
            assert_eq!(
                &v_cpu[0..7],
                &[true, false, false, false, false, false, false]
            );
            assert_eq!(
                &v_cpu[7..14],
                &[true, false, false, false, true, true, true]
            );
            assert_eq!(
                &v_cpu[14..21],
                &[true, true, true, true, false, false, false]
            );
            assert_eq!(&v_cpu[21..28], &[true, true, true, true, true, true, true]);
        }

        let tokens_ref = Tensor::cat(
            &[
                &tok_g.unsqueeze(1),
                &(tok_s.view([batch, 3, entity_dim])
                    * s_valid_ref.to_kind(Kind::Float).unsqueeze(-1)),
                &(tok_o.view([batch, 3, entity_dim])
                    * o_valid_ref.to_kind(Kind::Float).unsqueeze(-1)),
            ],
            1,
        );
        let tok_diff = (&tokens - &tokens_ref).abs().max().double_value(&[]);
        assert!(
            tok_diff < 1.0e-6,
            "fused_build_tokens tokens mismatch ({entity_dim}): {tok_diff}"
        );

        let head_dim = entity_dim / attn_heads;
        let qkv_v = qkv.view([batch, 7, 3, attn_heads, head_dim]);
        let q = qkv_v.select(2, 0).transpose(1, 2);
        let k = qkv_v.select(2, 1).transpose(1, 2);
        let v = qkv_v.select(2, 2).transpose(1, 2);
        let scores = q.matmul(&k.transpose(-2, -1)) * (head_dim as f64).sqrt().recip();
        let key_mask = tok_valid_ref.unsqueeze(1).unsqueeze(2);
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

        let res_ref = (&tokens_ref + &ctx_ref) * tok_valid_ref.to_kind(Kind::Float).unsqueeze(-1);
        let res_diff = (&res - &res_ref).abs().max().double_value(&[]);
        assert!(
            res_diff < 1.0e-4,
            "fused_residual_mask mismatch: {res_diff}"
        );
        let g = obs.narrow(1, 0, 182);
        let g_tok = res_ref.select(1, 0);
        let s_tok = res_ref.narrow(1, 1, 3);
        let o_tok = res_ref.narrow(1, 4, 3);
        let s_cnt = s_valid_ref
            .to_kind(Kind::Float)
            .sum_dim_intlist([1].as_slice(), false, Kind::Float)
            .clamp_min(1.0)
            .unsqueeze(-1);
        let o_cnt = o_valid_ref
            .to_kind(Kind::Float)
            .sum_dim_intlist([1].as_slice(), false, Kind::Float)
            .clamp_min(1.0)
            .unsqueeze(-1);
        let s_mean = s_tok.sum_dim_intlist([1].as_slice(), false, Kind::Float) / &s_cnt;
        let o_mean = o_tok.sum_dim_intlist([1].as_slice(), false, Kind::Float) / &o_cnt;
        let s_max = s_tok
            .where_scalarother(&s_valid_ref.unsqueeze(-1), -1.0e9)
            .max_dim(1, false)
            .0
            * s_valid_ref.any_dim(1, true).to_kind(Kind::Float);
        let o_max = o_tok
            .where_scalarother(&o_valid_ref.unsqueeze(-1), -1.0e9)
            .max_dim(1, false)
            .0
            * o_valid_ref.any_dim(1, true).to_kind(Kind::Float);
        let cat_ref = Tensor::cat(&[&g, &g_tok, &s_mean, &s_max, &o_mean, &o_max], 1);
        let cat_diff = (&cat - &cat_ref).abs().max().double_value(&[]);
        assert!(
            cat_diff < 1.0e-4,
            "fused_entity_pool_cat mismatch ({entity_dim}): {cat_diff}"
        );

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
        // Zero-batch no-op (all 5 trunk kernels + actor/critic heads)
        eager_trunk_ops_parity(0, 128, 8, 512, 4, 128);

        let dev = Device::Cuda(0);
        let out_lp0 = Tensor::empty([0, 48], (Kind::Float, dev));
        fused_actor_heads_lsm(
            &Tensor::empty([0, 2], (Kind::Float, dev)),
            &Tensor::empty([0, 12], (Kind::Float, dev)),
            &Tensor::empty([0, 18], (Kind::Float, dev)),
            &Tensor::empty([0, 15], (Kind::Float, dev)),
            &Tensor::empty([0, 2], (Kind::Float, dev)),
            &Tensor::empty([0, 2], (Kind::Float, dev)),
            &Tensor::empty([0, 3], (Kind::Float, dev)),
            &Tensor::empty([0, 48], (Kind::Bool, dev)),
            &out_lp0,
        );
        let out_crit0 = Tensor::empty([0, 4], (Kind::Float, dev));
        fused_critic_pack(
            &Tensor::empty([0, 65], (Kind::Float, dev)),
            &Tensor::zeros([65], (Kind::Float, dev)),
            &Tensor::empty([0, 3], (Kind::Float, dev)),
            &out_crit0,
        );
    }

    #[test]
    fn critic_pack_unaligned_offset_parity() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        let batch = 7i64;
        let v_logits = Tensor::randn([batch, 65], (Kind::Float, dev));
        let bin_centers = Tensor::linspace(0.0, 32.0, 65, (Kind::Float, dev));
        let surv_logits = Tensor::randn([batch, 3], (Kind::Float, dev));
        let backing = Tensor::zeros([batch * 4 + 1], (Kind::Float, dev));
        let out_crit = backing.narrow(0, 1, batch * 4).view([batch, 4]);

        fused_critic_pack(&v_logits, &bin_centers, &surv_logits, &out_crit);

        let exp_v = v_logits
            .softmax(-1, Kind::Float)
            .matmul(&bin_centers)
            .unsqueeze(-1);
        let exp_ref = Tensor::cat(&[&exp_v, &surv_logits.sigmoid()], 1);
        let diff = (&out_crit - &exp_ref).abs().max().double_value(&[]);
        assert!(diff < 1.0e-4, "unaligned critic_pack mismatch: {diff}");
    }

    #[test]
    fn actor_and_critic_alias_rejection() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        let batch = 4i64;

        let v_logits = Tensor::randn([batch, 65], (Kind::Float, dev));
        let bin_centers = Tensor::linspace(0.0, 32.0, 65, (Kind::Float, dev));
        let surv_logits = Tensor::randn([batch, 3], (Kind::Float, dev));
        let alias_crit = v_logits
            .flatten(0, -1)
            .narrow(0, 0, batch * 4)
            .view([batch, 4]);
        let res_crit = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fused_critic_pack(&v_logits, &bin_centers, &surv_logits, &alias_crit);
        }));
        assert!(res_crit.is_err(), "expected critic alias panic");

        let out_lp = Tensor::zeros([batch, 48], (Kind::Float, dev));
        let raw_b = Tensor::randn([batch, 2], (Kind::Float, dev));
        let raw_tf = Tensor::randn([batch, 12], (Kind::Float, dev));
        let raw_slot = Tensor::randn([batch * 3, 6], (Kind::Float, dev));
        let alias_disc = out_lp
            .flatten(0, -1)
            .narrow(0, 0, batch * 15)
            .view([batch, 15]);
        let raw_fr = Tensor::randn([batch, 2], (Kind::Float, dev));
        let raw_sd = Tensor::randn([batch, 2], (Kind::Float, dev));
        let raw_off = Tensor::randn([batch * 3, 1], (Kind::Float, dev));
        let mask = Tensor::ones([batch, 48], (Kind::Bool, dev));
        let res_actor = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            fused_actor_heads_lsm(
                &raw_b,
                &raw_tf,
                &raw_slot,
                &alias_disc,
                &raw_fr,
                &raw_sd,
                &raw_off,
                &mask,
                &out_lp,
            );
        }));
        assert!(res_actor.is_err(), "expected actor alias panic");
    }

    #[test]
    fn actor_heads_lsm_large_offset_normalization() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        let batch = 3i64;
        let shift = 16_777_216.0_f64;
        let raw_b = Tensor::full([batch, 2], shift, (Kind::Float, dev));
        let raw_tf = Tensor::full([batch, 12], shift, (Kind::Float, dev));
        let raw_slot = Tensor::full([batch * 3, 6], shift, (Kind::Float, dev));
        let raw_disc = Tensor::full([batch, 15], shift, (Kind::Float, dev));
        let raw_fr = Tensor::full([batch, 2], shift, (Kind::Float, dev));
        let raw_sd = Tensor::full([batch, 2], shift, (Kind::Float, dev));
        let raw_off = Tensor::full([batch * 3, 1], shift, (Kind::Float, dev));
        let mask = Tensor::ones([batch, 48], (Kind::Bool, dev));
        let out_lp = Tensor::zeros([batch, 48], (Kind::Float, dev));

        fused_actor_heads_lsm(
            &raw_b, &raw_tf, &raw_slot, &raw_disc, &raw_fr, &raw_sd, &raw_off, &mask, &out_lp,
        );

        let ref_lp = eager_actor_heads_lsm_ref(
            &raw_b, &raw_tf, &raw_slot, &raw_disc, &raw_fr, &raw_sd, &raw_off, &mask,
        );
        let diff = (&out_lp - &ref_lp).abs().max().double_value(&[]);
        assert!(
            diff < 1.0e-5,
            "large-offset actor_heads_lsm mismatch vs eager: {diff}"
        );

        // Verify BoardReroll probabilities sum to 1.0 (not 2.0).
        let board_sum =
            out_lp
                .narrow(1, 0, 2)
                .exp()
                .sum_dim_intlist([1].as_slice(), false, Kind::Float);
        let sum_err = (&board_sum - 1.0).abs().max().double_value(&[]);
        assert!(sum_err < 1.0e-5, "board probability sum error: {sum_err}");
    }

    #[test]
    fn actor_heads_lsm_extreme_negative_logits_parity() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        let batch = 2i64;
        let extreme = -1.0e31_f64;

        let raw_b = Tensor::full([batch, 2], extreme, (Kind::Float, dev));
        let raw_tf = Tensor::full([batch, 12], extreme, (Kind::Float, dev));
        let raw_slot = Tensor::full([batch * 3, 6], extreme, (Kind::Float, dev));
        let raw_disc = Tensor::full([batch, 15], extreme, (Kind::Float, dev));
        let raw_fr = Tensor::full([batch, 2], extreme, (Kind::Float, dev));
        let raw_sd = Tensor::full([batch, 2], extreme, (Kind::Float, dev));
        let raw_off = Tensor::full([batch * 3, 1], extreme, (Kind::Float, dev));

        // Row 0: all actions valid; Row 1: partial masks across heads (masked entries get -1e9
        // before and after log_softmax, matching eager masked_log_softmax).
        let mut mask_vec = vec![true; (batch * 48) as usize];
        mask_vec[48 + 1] = false;
        mask_vec[48 + 2] = false;
        mask_vec[48 + 10] = false;
        mask_vec[48 + 11] = false;
        mask_vec[48 + 25] = false;
        for a in 28..42 {
            mask_vec[48 + a] = false;
        }
        mask_vec[48 + 43] = false;
        mask_vec[48 + 45] = false;
        mask_vec[48 + 46] = false;
        let mask = Tensor::from_slice(&mask_vec)
            .view([batch, 48])
            .to_device(dev);
        let out_lp = Tensor::zeros([batch, 48], (Kind::Float, dev));

        fused_actor_heads_lsm(
            &raw_b, &raw_tf, &raw_slot, &raw_disc, &raw_fr, &raw_sd, &raw_off, &mask, &out_lp,
        );

        assert!(
            !bool::try_from(out_lp.isnan().any()).unwrap()
                && !bool::try_from(out_lp.isinf().any()).unwrap(),
            "extreme-negative actor_heads_lsm produced NaN or Inf"
        );

        let ref_lp = eager_actor_heads_lsm_ref(
            &raw_b, &raw_tf, &raw_slot, &raw_disc, &raw_fr, &raw_sd, &raw_off, &mask,
        );
        let expected_board = -(2.0_f64.ln());
        let board_err = (&out_lp.select(0, 0).narrow(0, 0, 2) - expected_board)
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            board_err < 1.0e-5,
            "all-valid -1e31 board log_softmax error vs -ln(2): {board_err}"
        );

        let row0_diff = (&out_lp.select(0, 0) - &ref_lp.select(0, 0))
            .abs()
            .max()
            .double_value(&[]);
        assert!(
            row0_diff < 1.0e-5,
            "all-valid -1e31 actor_heads_lsm mismatch vs eager: {row0_diff}"
        );

        let ref_vec = Vec::<f32>::try_from(&ref_lp.to_device(Device::Cpu).flatten(0, -1)).unwrap();
        let out_vec = Vec::<f32>::try_from(&out_lp.to_device(Device::Cpu).flatten(0, -1)).unwrap();
        for (i, (&got, &exp)) in out_vec.iter().zip(ref_vec.iter()).enumerate() {
            assert!(got.is_finite(), "non-finite output at {i}: {got}");
            let tol = 1.0e-5 * exp.abs().max(1.0);
            assert!(
                (got - exp).abs() <= tol,
                "actor_heads_lsm mismatch at {i}: got={got}, exp={exp}"
            );
            if !mask_vec[i] {
                assert_eq!(got, -1.0e9_f32, "masked action {i} not -1e9: {got}");
            }
        }
    }

    #[test]
    fn attn7_extreme_negative_scores_and_empty_mask_parity() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        for (entity_dim, attn_heads) in [(64usize, 4usize), (320usize, 10usize)] {
            let head_dim = entity_dim / attn_heads;
            let batch = 3usize;
            let qkv_stride = 3 * entity_dim;
            let mut qkv_vec = vec![0.0_f32; batch * 7 * qkv_stride];
            let k_neg = -(head_dim as f32).sqrt() * 1.0e15_f32;

            for b in 0..batch {
                for t in 0..7 {
                    let base = (b * 7 + t) * qkv_stride;
                    for h in 0..attn_heads {
                        qkv_vec[base + h * head_dim] = 1.0e16_f32;
                        qkv_vec[base + entity_dim + h * head_dim] =
                            if b == 2 && t > 0 { 1.0_f32 } else { k_neg };
                    }
                    for d in 0..entity_dim {
                        qkv_vec[base + 2 * entity_dim + d] = (t as f32 + 1.0) + 0.01 * (d as f32);
                    }
                }
            }

            let valid_vec = vec![
                true, true, true, true, true, true, true, // row 0: all valid, scores == -1e31
                false, false, false, false, false, false, false, // row 1: 0 valid keys -> 0.0
                true, false, false, false, false, false,
                false, // row 2: only key 0 valid (-1e31)
            ];
            let qkv = Tensor::from_slice(&qkv_vec)
                .view([batch as i64, 7, qkv_stride as i64])
                .to_device(dev);
            let tok_valid = Tensor::from_slice(&valid_vec)
                .view([batch as i64, 7])
                .to_device(dev);

            let ctx = fused_attn7(&qkv, &tok_valid, attn_heads as i64);
            let ctx_vec = Vec::<f32>::try_from(&ctx.to_device(Device::Cpu).flatten(0, -1)).unwrap();
            for &v in &ctx_vec {
                assert!(
                    v.is_finite(),
                    "non-finite fused_attn7 output ({entity_dim}, {attn_heads}): {v}"
                );
            }

            let qkv_v = qkv.view([batch as i64, 7, 3, attn_heads as i64, head_dim as i64]);
            let q = qkv_v.select(2, 0).transpose(1, 2);
            let k = qkv_v.select(2, 1).transpose(1, 2);
            let v = qkv_v.select(2, 2).transpose(1, 2);
            let scores = q.matmul(&k.transpose(-2, -1)) * (head_dim as f64).sqrt().recip();
            let key_mask = tok_valid.unsqueeze(1).unsqueeze(2);
            let attn_ref = scores
                .where_scalarother(&key_mask, -1.0e9)
                .softmax(-1, Kind::Float);
            let ctx_ref =
                attn_ref
                    .matmul(&v)
                    .transpose(1, 2)
                    .reshape([batch as i64, 7, entity_dim as i64]);
            let ref_vec =
                Vec::<f32>::try_from(&ctx_ref.to_device(Device::Cpu).flatten(0, -1)).unwrap();

            let ctx_at = |row: usize, qi: usize, d: usize| ctx_vec[(row * 7 + qi) * entity_dim + d];
            let ref_at = |row: usize, qi: usize, d: usize| ref_vec[(row * 7 + qi) * entity_dim + d];
            for qi in 0..7 {
                for d in 0..entity_dim {
                    // Row 0: uniform 1/7 weights across V[t] = (t + 1) + 0.01*d => mean = 4.0 + 0.01*d
                    let got0 = ctx_at(0, qi, d);
                    let exp0 = 4.0_f32 + 0.01 * (d as f32);
                    assert!(
                        (got0 - exp0).abs() < 1.0e-4,
                        "row 0 ({entity_dim},{attn_heads}) qi={qi} d={d}: got={got0}, exp={exp0}"
                    );
                    assert!(
                        (got0 - ref_at(0, qi, d)).abs() < 1.0e-4,
                        "row 0 eager parity ({entity_dim},{attn_heads}) qi={qi} d={d}: got={got0}, ref={}",
                        ref_at(0, qi, d)
                    );

                    // Row 1: 0 valid keys => fallback 0.0
                    let got1 = ctx_at(1, qi, d);
                    assert_eq!(
                        got1, 0.0_f32,
                        "row 1 empty keys ({entity_dim},{attn_heads}) expected 0.0, got {got1}"
                    );

                    // Row 2: partial mask (key 0 valid at -1e31, keys 1..6 masked at -1e9) matches eager
                    let got2 = ctx_at(2, qi, d);
                    let exp2 = ref_at(2, qi, d);
                    assert!(
                        (got2 - exp2).abs() < 1.0e-4,
                        "row 2 eager parity ({entity_dim},{attn_heads}) qi={qi} d={d}: got={got2}, exp={exp2}"
                    );
                }
            }
        }
    }

    #[test]
    fn entity_pool_cat_extreme_negative_and_masking_parity() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        for entity_dim in [64usize, 320usize] {
            let batch = 5usize;
            let obs = Tensor::zeros([batch as i64, 398], (Kind::Float, dev));
            let mut tok_vec = vec![0.0_f32; batch * 7 * entity_dim];
            let valid_vec = vec![
                true, true, true, true, true, true, true, // row 0: all valid at -2e9..-3e9
                true, true, false, true, false, true,
                false, // row 1: partial slots <-1e9, partial offers >-1e9
                true, false, false, false, false, false, false, // row 2: empty slots & offers
                true, true, true, true, false, false, false, // row 3: slots-only valid
                true, false, true, false, true, false,
                true, // row 4: partial slots >-1e9, partial offers <-1e9
            ];

            let row_tok_vals: [[f32; 7]; 5] = [
                // Row 0: all valid slots & offers in [-3e9, -2e9]
                [1.5, -2.0e9, -2.5e9, -3.0e9, -2.0e9, -2.5e9, -3.0e9],
                // Row 1: partial slots (max(-2e9, -1e9, -3e9) == -1e9), partial offers (-0.5)
                [-1.0, -2.0e9, 999.0, -3.0e9, 999.0, -0.5, 100.0],
                // Row 2: empty slots & offers; invalid entries hold -5.0 which must yield 0.0
                [2.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
                // Row 3: slots valid at -2e9, offers empty
                [3.0, -2.0e9, -2.0e9, -2.0e9, 42.0, 42.0, 42.0],
                // Row 4: partial slots (-0.25), partial offers (max(-2e9, -1e9, -3e9) == -1e9)
                [4.0, 999.0, -0.25, 100.0, -2.0e9, 100.0, -3.0e9],
            ];
            for (b, vals) in row_tok_vals.iter().enumerate() {
                for (t, &val) in vals.iter().enumerate() {
                    let start = (b * 7 + t) * entity_dim;
                    tok_vec[start..start + entity_dim].fill(val);
                }
            }

            let tokens = Tensor::from_slice(&tok_vec)
                .view([batch as i64, 7, entity_dim as i64])
                .to_device(dev);
            let tok_valid = Tensor::from_slice(&valid_vec)
                .view([batch as i64, 7])
                .to_device(dev);
            let cat = fused_entity_pool_cat(&obs, &tokens, &tok_valid);
            let cat_vec = Vec::<f32>::try_from(&cat.to_device(Device::Cpu).flatten(0, -1)).unwrap();

            let g_obs = obs.narrow(1, 0, 182);
            let g_tok = tokens.select(1, 0);
            let s_valid = tok_valid.narrow(1, 1, 3);
            let o_valid = tok_valid.narrow(1, 4, 3);
            let s_tok = tokens.narrow(1, 1, 3) * s_valid.to_kind(Kind::Float).unsqueeze(-1);
            let o_tok = tokens.narrow(1, 4, 3) * o_valid.to_kind(Kind::Float).unsqueeze(-1);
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
            let cat_ref = Tensor::cat(&[&g_obs, &g_tok, &s_mean, &s_max, &o_mean, &o_max], 1);
            let ref_vec =
                Vec::<f32>::try_from(&cat_ref.to_device(Device::Cpu).flatten(0, -1)).unwrap();

            let cat_dim = 182 + 5 * entity_dim;
            for b in 0..batch {
                let row = &cat_vec[b * cat_dim..(b + 1) * cat_dim];
                let exp_row = &ref_vec[b * cat_dim..(b + 1) * cat_dim];
                assert!(row[..182].iter().all(|&x| x == 0.0));
                for d in 182..cat_dim {
                    let got = row[d];
                    let exp = exp_row[d];
                    let tol = 1.0e-5 * exp.abs().max(1.0);
                    assert!(
                        (got - exp).abs() <= tol,
                        "pool_cat ed={entity_dim} row={b} col={d}: got={got}, exp={exp}"
                    );
                }
            }
        }
    }

    #[test]
    fn autocast_disable_guard_inside_bf16_restores_bf16() {
        if !is_available() {
            return;
        }
        let dev = Device::Cuda(0);
        let x = Tensor::randn([4, 8], (Kind::Float, dev));
        let w = Tensor::randn([8, 4], (Kind::Float, dev));
        {
            let _bf16 = AutocastBf16Guard::enter();
            assert_eq!(x.matmul(&w).kind(), Kind::BFloat16);
            {
                let _disabled = CudaAutocastDisableGuard::enter();
                assert_eq!(x.matmul(&w).kind(), Kind::Float);
            }
            assert_eq!(x.matmul(&w).kind(), Kind::BFloat16);
        }
        assert_eq!(x.matmul(&w).kind(), Kind::Float);
    }

    #[test]
    fn unconfirmed_stream_requires_device_sync_across_stream_unwind() {
        #[cfg(has_cuda_graph)]
        {
            if !is_available() {
                return;
            }
            let _faults = test_faults::arm_guard();
            let dev = Device::Cuda(0);
            let stream_a = CudaStream::new(0);
            let stream_b = CudaStream::new(0);

            stream_b.with_current(|| {
                // Case 1: Async H2D fails event record and stream sync inside stream_a.with_current,
                // then unwinds back to unrelated stream_b.
                let dst = Tensor::zeros([16], (Kind::Float, dev));
                let mut buf = PinnedF32Buf::new(16);
                buf.as_mut_slice().fill(2.5);

                test_faults::set_fail_event_record(true);
                test_faults::set_fail_stream_sync(true);
                let res_async = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stream_a.with_current(|| {
                        buf.copy_to_tensor_async(&dst, 16);
                    });
                }));
                test_faults::set_fail_event_record(false);
                test_faults::set_fail_stream_sync(false);
                assert!(res_async.is_err());
                assert_eq!(buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));
                assert_eq!(test_faults::stream_sync_calls(), 1);
                assert_eq!(test_faults::device_sync_calls(), 0);

                // Synchronizing unrelated stream_b succeeds, yet must not clear UnconfirmedStream.
                #[allow(unsafe_code)]
                let rc_b = unsafe { ffi::pukey_cuda_stream_sync_current(0) };
                assert_eq!(rc_b, 0);
                assert_eq!(buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));

                // If device sync fails, UnconfirmedStream stays set and host access remains blocked.
                test_faults::set_fail_device_sync(true);
                let blocked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = buf.as_slice();
                }));
                test_faults::set_fail_device_sync(false);
                assert!(blocked.is_err());
                assert_eq!(test_faults::device_sync_calls(), 1);
                assert_eq!(test_faults::stream_sync_calls(), 1);
                assert_eq!(buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));

                // Full device sync on original device 0 succeeds, clears state, and allows host access.
                assert!(buf.as_slice().iter().all(|&v| (v - 2.5).abs() < 1.0e-6));
                assert_eq!(test_faults::device_sync_calls(), 2);
                assert_eq!(test_faults::stream_sync_calls(), 1);
                assert_eq!(buf.dma.state.get(), DmaSyncState::Idle);

                // Case 2: Sync D2H failure inside stream_a.with_current enters UnconfirmedStream(0)
                // and unwinds back to stream_b.
                let src = Tensor::full([16], 7.25, (Kind::Float, dev));
                device_synchronize(0);
                let dev_sync_before_case2 = test_faults::device_sync_calls();
                buf.as_mut_slice().fill(0.0);
                test_faults::set_fail_d2h_sync(true);
                let res_sync = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stream_a.with_current(|| {
                        buf.copy_from_tensor_sync(&src, 16);
                    });
                }));
                test_faults::set_fail_d2h_sync(false);
                assert!(res_sync.is_err());
                assert_eq!(buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));

                #[allow(unsafe_code)]
                let rc_b2 = unsafe { ffi::pukey_cuda_stream_sync_current(0) };
                assert_eq!(rc_b2, 0);
                assert_eq!(buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));

                test_faults::set_fail_device_sync(true);
                let blocked2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = buf.as_mut_slice();
                }));
                test_faults::set_fail_device_sync(false);
                assert!(blocked2.is_err());
                assert_eq!(test_faults::device_sync_calls(), dev_sync_before_case2 + 1);
                assert_eq!(buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));

                assert!(buf.as_slice().iter().all(|&v| (v - 7.25).abs() < 1.0e-6));
                assert_eq!(test_faults::device_sync_calls(), dev_sync_before_case2 + 2);
                assert_eq!(buf.dma.state.get(), DmaSyncState::Idle);

                // Case 3: Dropping a buffer in UnconfirmedStream(0) on stream_b syncs device 0.
                let drop_buf = PinnedF32Buf::new(16);
                test_faults::set_fail_event_record(true);
                test_faults::set_fail_stream_sync(true);
                let res_drop_arm = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    stream_a.with_current(|| {
                        drop_buf.copy_to_tensor_async(&dst, 16);
                    });
                }));
                test_faults::set_fail_event_record(false);
                test_faults::set_fail_stream_sync(false);
                assert!(res_drop_arm.is_err());
                assert_eq!(drop_buf.dma.state.get(), DmaSyncState::UnconfirmedStream(0));
                drop(drop_buf);
                assert_eq!(test_faults::device_sync_calls(), dev_sync_before_case2 + 3);
            });
        }
    }

    #[test]
    fn cuda_event_binds_device_index_and_rejects_mismatch() {
        if !is_available() {
            return;
        }
        let ev = CudaEvent::new(0);
        assert_eq!(ev.device_index(), 0);
        let mismatch = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ev.record_current(1);
        }));
        assert!(
            mismatch.is_err(),
            "expected CudaEvent device mismatch panic"
        );
    }

    #[test]
    fn fused_wrappers_reject_oversized_dims() {
        if !has_fused_kernels() {
            return;
        }
        let dev = Device::Cuda(0);
        let obs = Tensor::zeros([1, 398], (Kind::Float, dev));
        let tok_g = Tensor::zeros([1, 513], (Kind::Float, dev));
        let tok_s = Tensor::zeros([3, 513], (Kind::Float, dev));
        let tok_o = Tensor::zeros([3, 513], (Kind::Float, dev));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fused_build_tokens(&obs, &tok_g, &tok_s, &tok_o);
            }))
            .is_err()
        );

        let qkv = Tensor::zeros([1, 7, 3 * 528], (Kind::Float, dev));
        let valid = Tensor::ones([1, 7], (Kind::Bool, dev));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fused_attn7(&qkv, &valid, 16);
            }))
            .is_err()
        );

        let a = Tensor::zeros([1, 7, 513], (Kind::Float, dev));
        let b = Tensor::zeros([1, 7, 513], (Kind::Float, dev));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fused_residual_mask(&a, &b, &valid);
            }))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fused_entity_pool_cat(&obs, &a, &valid);
            }))
            .is_err()
        );

        let rl = Tensor::zeros([1, 4], (Kind::Float, dev));
        let fc1 = Tensor::zeros([1, 2050 + 4 * 2], (Kind::Float, dev));
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fused_moe_gate_silu(&rl, &fc1, 2050, 2);
            }))
            .is_err()
        );
    }
}
