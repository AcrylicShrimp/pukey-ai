//! Isolated FFI bridge to LibTorch `at::cuda::CUDAGraph`, `c10::cuda::CUDAStreamGuard`,
//! CUDA events, BF16 autocast (cache disabled for graph capture), scoped autocast disable for
//! FP32 inference under outer BF16 autocast, TF32 flags, and page-locked (pinned) CUDA host buffers.

#[cfg(has_cuda_graph)]
use std::cell::{Cell, RefCell};
use std::marker::PhantomData;
use tch::{Device, Kind, Tensor};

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
/// Callers entering an FP32 inference path (such as `forward_actor_into` / `forward_critic_into`)
/// from an outer BF16/FP16 autocast scope can hold `CudaAutocastDisableGuard::enter()` so
/// projections and trigonometric encoders execute strictly in FP32, restoring the outer autocast
/// state on drop.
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
