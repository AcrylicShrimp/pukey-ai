use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use pukey_cuda::{CudaEvent, CudaGraph, CudaStream, GraphPool, PinnedBoolBuf, PinnedF32Buf};
use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::SearchBackend;
use pukey_sim::{NUM_ACTIONS, OBS_DIM};
use tch::{Device, Kind, Tensor};

use crate::model::PolicyValueNet;

const BUCKETS: [usize; 7] = [16, 64, 128, 256, 512, 1024, 2048];
pub const MAX_GPU_BATCH: usize = 2048;
pub const CRITIC_OUT_STRIDE: usize = 4;
pub const FULL_OUT_STRIDE: usize = NUM_ACTIONS + CRITIC_OUT_STRIDE;
const REPLY_SPIN_ITERS: usize = 128;
const DISPATCH_TARGET_ROWS: usize = 256;
const GPU_POLL_WAIT: Duration = Duration::from_micros(25);

/// Which CUDA Graph sets `GpuEvalServer::capture` should build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    ActorOnly,
    ActorCritic,
    /// Captures Actor + Critic buckets plus a single fused Actor||Critic graph for `full_batch`
    /// (used by synchronous PPO rollout to halve round-trips from 2 to 1 per step).
    WithFull(usize),
}

/// Unified inference backend supporting both CPU (`CpuNet` on macOS/CPU) and batched CUDA-Graph
/// GPU inference (`GpuEvalClient` on Linux RTX 4090).
#[derive(Clone, Copy)]
pub enum EvalBackend<'a> {
    Cpu(&'a CpuNet),
    Gpu(&'a GpuEvalClient),
}

impl<'a> From<&'a CpuNet> for EvalBackend<'a> {
    #[inline]
    fn from(net: &'a CpuNet) -> Self {
        EvalBackend::Cpu(net)
    }
}

impl<'a> From<&'a GpuEvalClient> for EvalBackend<'a> {
    #[inline]
    fn from(client: &'a GpuEvalClient) -> Self {
        EvalBackend::Gpu(client)
    }
}

/// RAII worker registration guard tracking active search workers so idle-dispatch coalescing
/// fires immediately once `waiting_workers >= active_workers` (zero idle-wait tail stall).
pub struct WorkerGuard<'a> {
    client: Option<&'a GpuEvalClient>,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        if let Some(c) = self.client {
            c.unregister_worker();
        }
    }
}

impl<'a> EvalBackend<'a> {
    #[inline]
    pub fn is_gpu(self) -> bool {
        matches!(self, EvalBackend::Gpu(_))
    }

    #[inline]
    pub fn register_worker(self) -> WorkerGuard<'a> {
        match self {
            EvalBackend::Cpu(_) => WorkerGuard { client: None },
            EvalBackend::Gpu(c) => {
                c.register_worker();
                WorkerGuard { client: Some(c) }
            }
        }
    }

    #[inline]
    pub fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        match self {
            EvalBackend::Cpu(net) => net.infer_actor_one_tls(obs, mask, out_lp),
            EvalBackend::Gpu(c) => c.infer_batch_actor(obs, mask, 1, out_lp),
        }
    }

    #[inline]
    pub fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        match self {
            EvalBackend::Cpu(net) => net.infer_batch_actor_seq(obs_flat, mask_flat, batch, out_lp),
            EvalBackend::Gpu(c) => c.infer_batch_actor(obs_flat, mask_flat, batch, out_lp),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn infer_batch_critic_seq(
        self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        match self {
            EvalBackend::Cpu(net) => {
                net.infer_batch_critic_seq(obs_flat, batch, out_v, out_pr, out_pc, out_pnd)
            }
            EvalBackend::Gpu(c) => {
                c.infer_batch_critic(obs_flat, batch, out_v, out_pr, out_pc, out_pnd)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn infer_batch_full_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        match self {
            EvalBackend::Cpu(net) => net.infer_batch_full_seq(
                obs_flat, mask_flat, batch, out_lp, out_v, out_pr, out_pc, out_pnd,
            ),
            EvalBackend::Gpu(c) => {
                c.infer_batch_actor(obs_flat, mask_flat, batch, out_lp);
                c.infer_batch_critic(obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
            }
        }
    }
}

impl SearchBackend for EvalBackend<'_> {
    #[inline]
    fn infer_actor_one_tls(self, obs: &[f32], mask: &[bool], out_lp: &mut [f32]) {
        EvalBackend::infer_actor_one_tls(self, obs, mask, out_lp);
    }

    #[inline]
    fn infer_batch_actor_seq(
        self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        batch: usize,
        out_lp: &mut [f32],
    ) {
        EvalBackend::infer_batch_actor_seq(self, obs_flat, mask_flat, batch, out_lp);
    }

    #[inline]
    fn infer_batch_critic_seq(
        self,
        obs_flat: &[f32],
        batch: usize,
        out_v: &mut [f32],
        out_pr: &mut [f32],
        out_pc: &mut [f32],
        out_pnd: &mut [f32],
    ) {
        EvalBackend::infer_batch_critic_seq(self, obs_flat, batch, out_v, out_pr, out_pc, out_pnd);
    }
}

struct SlotBuf {
    n: usize,
    obs: Vec<f32>,
    mask: Vec<bool>,
    out: Vec<f32>,
}

/// Per-worker reusable request buffer eliminating per-request `Vec`/`Arc`/`Mutex` allocations.
/// Strict 2-state ownership: worker writes `obs`/`mask` before enqueue, then waits for `gen` to
/// reach `target_gen`; server reads `obs`/`mask` and writes `out` exclusively between pop and
/// incrementing `gen`.
struct WorkerSlot {
    buf: Mutex<SlotBuf>,
    epoch: AtomicU64,
    parked: AtomicBool,
    aborted: AtomicBool,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
}

impl WorkerSlot {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            buf: Mutex::new(SlotBuf {
                n: 0,
                obs: Vec::with_capacity(64 * OBS_DIM),
                mask: Vec::with_capacity(64 * NUM_ACTIONS),
                out: Vec::with_capacity(64 * NUM_ACTIONS),
            }),
            epoch: AtomicU64::new(0),
            parked: AtomicBool::new(false),
            aborted: AtomicBool::new(false),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
        })
    }

    #[inline]
    fn finish(&self, aborted: bool) {
        if aborted {
            self.aborted.store(true, Ordering::Release);
        }
        self.epoch.fetch_add(1, Ordering::SeqCst);
        if self.parked.load(Ordering::SeqCst) {
            let _g = self.wake_mu.lock().unwrap();
            self.wake_cv.notify_one();
        }
    }

    #[inline]
    fn wait_for(&self, target_epoch: u64) {
        for _ in 0..REPLY_SPIN_ITERS {
            if self.epoch.load(Ordering::Acquire) >= target_epoch {
                assert!(
                    !self.aborted.load(Ordering::Acquire),
                    "GpuEvalServer aborted while serving request"
                );
                return;
            }
            std::hint::spin_loop();
        }
        let mut g = self.wake_mu.lock().unwrap();
        self.parked.store(true, Ordering::SeqCst);
        while self.epoch.load(Ordering::SeqCst) < target_epoch {
            g = self.wake_cv.wait(g).unwrap();
        }
        self.parked.store(false, Ordering::Relaxed);
        drop(g);
        assert!(
            !self.aborted.load(Ordering::Acquire),
            "GpuEvalServer aborted while serving request"
        );
    }
}

thread_local! {
    static WORKER_SLOT: RefCell<Option<Arc<WorkerSlot>>> = const { RefCell::new(None) };
}

#[inline]
fn thread_slot() -> Arc<WorkerSlot> {
    WORKER_SLOT.with_borrow_mut(|cell| Arc::clone(cell.get_or_insert_with(WorkerSlot::new)))
}

struct PendingReq {
    slot: Arc<WorkerSlot>,
    n: usize,
    done: bool,
}

impl Drop for PendingReq {
    fn drop(&mut self) {
        if !self.done {
            self.slot.finish(true);
        }
    }
}

#[derive(Default)]
struct QueueInner {
    shutdown: bool,
    aborted: bool,
    waiting_workers: usize,
    critic_q: Vec<PendingReq>,
    critic_rows: usize,
    critic_first_at: Option<Instant>,
    actor_q: Vec<PendingReq>,
    actor_rows: usize,
    actor_first_at: Option<Instant>,
}

struct SharedQueue {
    active_workers: AtomicUsize,
    inner: Mutex<QueueInner>,
    server_cv: Condvar,
}

impl SharedQueue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active_workers: AtomicUsize::new(0),
            inner: Mutex::new(QueueInner::default()),
            server_cv: Condvar::new(),
        })
    }

    fn abort_all(&self) {
        let mut g = self.inner.lock().unwrap();
        g.aborted = true;
        g.shutdown = true;
        let mut drained: Vec<PendingReq> = Vec::new();
        drained.append(&mut g.actor_q);
        drained.append(&mut g.critic_q);
        g.actor_rows = 0;
        g.critic_rows = 0;
        g.waiting_workers = 0;
        drop(g);
        // Dropping `drained` runs `PendingReq::drop`, waking every waiting worker with `aborted = true`.
        drop(drained);
    }
}

/// Thread-safe client handle for submitting zero-alloc Actor/Critic requests to `GpuEvalServer`.
#[derive(Clone)]
pub struct GpuEvalClient {
    shared: Arc<SharedQueue>,
}

impl GpuEvalClient {
    fn register_worker(&self) {
        self.shared.active_workers.fetch_add(1, Ordering::AcqRel);
    }

    fn unregister_worker(&self) {
        let prev = self.shared.active_workers.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0);
        let _g = self.shared.inner.lock().unwrap();
        self.shared.server_cv.notify_one();
    }

    fn shutdown(&self) {
        let mut g = self.shared.inner.lock().unwrap();
        g.shutdown = true;
        self.shared.server_cv.notify_one();
    }

    pub fn infer_batch_actor(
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

        let slot = thread_slot();
        let mut off = 0usize;
        while off < batch {
            let n = MAX_GPU_BATCH.min(batch - off);
            {
                let mut sb = slot.buf.lock().unwrap();
                sb.n = n;
                sb.obs.clear();
                sb.obs
                    .extend_from_slice(&obs_flat[off * OBS_DIM..(off + n) * OBS_DIM]);
                sb.mask.clear();
                sb.mask
                    .extend_from_slice(&mask_flat[off * NUM_ACTIONS..(off + n) * NUM_ACTIONS]);
            }
            slot.aborted.store(false, Ordering::Relaxed);
            let target_epoch = slot.epoch.load(Ordering::Relaxed) + 1;
            {
                let mut g = self.shared.inner.lock().unwrap();
                assert!(!g.aborted, "GpuEvalServer aborted before submit");
                if g.actor_first_at.is_none() {
                    g.actor_first_at = Some(Instant::now());
                }
                let was_empty = g.actor_q.is_empty() && g.critic_q.is_empty();
                g.actor_q.push(PendingReq {
                    slot: Arc::clone(&slot),
                    n,
                    done: false,
                });
                g.actor_rows += n;
                g.waiting_workers += 1;
                let active = self.shared.active_workers.load(Ordering::Acquire).max(1);
                if was_empty || g.actor_rows >= DISPATCH_TARGET_ROWS || g.waiting_workers >= active
                {
                    self.shared.server_cv.notify_one();
                }
            }
            slot.wait_for(target_epoch);
            {
                let sb = slot.buf.lock().unwrap();
                out_lp[off * NUM_ACTIONS..(off + n) * NUM_ACTIONS]
                    .copy_from_slice(&sb.out[..n * NUM_ACTIONS]);
            }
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

        let slot = thread_slot();
        let mut off = 0usize;
        while off < batch {
            let n = MAX_GPU_BATCH.min(batch - off);
            {
                let mut sb = slot.buf.lock().unwrap();
                sb.n = n;
                sb.obs.clear();
                sb.obs
                    .extend_from_slice(&obs_flat[off * OBS_DIM..(off + n) * OBS_DIM]);
            }
            slot.aborted.store(false, Ordering::Relaxed);
            let target_epoch = slot.epoch.load(Ordering::Relaxed) + 1;
            {
                let mut g = self.shared.inner.lock().unwrap();
                assert!(!g.aborted, "GpuEvalServer aborted before submit");
                if g.critic_first_at.is_none() {
                    g.critic_first_at = Some(Instant::now());
                }
                let was_empty = g.actor_q.is_empty() && g.critic_q.is_empty();
                g.critic_q.push(PendingReq {
                    slot: Arc::clone(&slot),
                    n,
                    done: false,
                });
                g.critic_rows += n;
                g.waiting_workers += 1;
                let active = self.shared.active_workers.load(Ordering::Acquire).max(1);
                if was_empty || g.critic_rows >= DISPATCH_TARGET_ROWS || g.waiting_workers >= active
                {
                    self.shared.server_cv.notify_one();
                }
            }
            slot.wait_for(target_epoch);
            {
                let sb = slot.buf.lock().unwrap();
                for i in 0..n {
                    let base = i * CRITIC_OUT_STRIDE;
                    out_v[off + i] = sb.out[base];
                    out_pr[off + i] = sb.out[base + 1];
                    out_pc[off + i] = sb.out[base + 2];
                    out_pnd[off + i] = sb.out[base + 3];
                }
            }
            off += n;
        }
    }
}

#[derive(Clone, Copy)]
enum BatchKind {
    Actor,
    Critic,
}

struct StagedBatch {
    kind: BatchKind,
    reqs: Vec<PendingReq>,
    rows: usize,
    buf_idx: usize,
}

/// Main-thread CUDA-Graph inference engine providing:
/// 1. **Direct zero-queue lockstep inference** (`infer_actor_direct`, `infer_critic_direct`,
///    `infer_full_direct`) for synchronous batch workloads (`eval policy`, `PPO roll`, `PVI pol`),
///    writing directly into pinned staging buffers with zero mutex/condvar/allocation overhead.
/// 2. **Idle-dispatch double-buffered coalescer** (`serve_while`) for irregular multi-threaded
///    search (`PVI srch`, `eval search`), dispatching immediately whenever the GPU is idle and
///    overlapping host gather of batch `k+1` with GPU execution of batch `k`.
///
/// Must be constructed AFTER `FlatAdamW::new` (if training) so captured CUDA Graphs read the
/// in-place updated parameter buffer directly with zero re-capture across training steps.
pub struct GpuEvalServer {
    dev_idx: usize,
    obs_gpu: Tensor,
    mask_gpu: Tensor,
    lp_gpu: Tensor,
    crit_gpu: Tensor,
    full_out_gpu: Option<Tensor>,
    // Double-buffered pinned staging: [0] is used by direct synchronous calls; [0] and [1]
    // alternate in `serve_while` to overlap host gather of batch k+1 with GPU replay of batch k.
    obs_pin: [PinnedF32Buf; 2],
    mask_pin: [PinnedBoolBuf; 2],
    lp_pin: [PinnedF32Buf; 2],
    crit_pin: [PinnedF32Buf; 2],
    full_out_pin: Option<PinnedF32Buf>,
    done_ev: [CudaEvent; 2],
    actor_graphs: Vec<(usize, CudaGraph)>,
    critic_graphs: Vec<(usize, CudaGraph)>,
    full_graph: Option<(usize, CudaGraph)>,
}

impl GpuEvalServer {
    pub fn capture(dev_idx: usize, net: &PolicyValueNet, mode: CaptureMode) -> Self {
        let dev = Device::Cuda(dev_idx);
        let pool = GraphPool::new();
        let obs_gpu = Tensor::zeros([MAX_GPU_BATCH as i64, OBS_DIM as i64], (Kind::Float, dev));
        let mut init_mask = vec![false; MAX_GPU_BATCH * NUM_ACTIONS];
        for r in 0..MAX_GPU_BATCH {
            init_mask[r * NUM_ACTIONS + 47] = true;
        }
        let mask_gpu = Tensor::from_slice(&init_mask)
            .view([MAX_GPU_BATCH as i64, NUM_ACTIONS as i64])
            .to_device(dev);
        let lp_gpu = Tensor::zeros(
            [MAX_GPU_BATCH as i64, NUM_ACTIONS as i64],
            (Kind::Float, dev),
        );
        let crit_gpu = Tensor::zeros(
            [MAX_GPU_BATCH as i64, CRITIC_OUT_STRIDE as i64],
            (Kind::Float, dev),
        );

        let mut actor_graphs = Vec::with_capacity(BUCKETS.len());
        for &b in &BUCKETS {
            let bi = b as i64;
            let g = CudaGraph::capture(
                dev_idx,
                pool,
                2,
                || {
                    tch::no_grad(|| {
                        net.forward_actor_into(
                            &obs_gpu.narrow(0, 0, bi),
                            &mask_gpu.narrow(0, 0, bi),
                            &lp_gpu.narrow(0, 0, bi),
                        );
                    });
                },
                || {
                    tch::no_grad(|| {
                        net.forward_actor_into(
                            &obs_gpu.narrow(0, 0, bi),
                            &mask_gpu.narrow(0, 0, bi),
                            &lp_gpu.narrow(0, 0, bi),
                        );
                    });
                },
            );
            actor_graphs.push((b, g));
        }

        let need_critic = matches!(mode, CaptureMode::ActorCritic | CaptureMode::WithFull(_));
        let mut critic_graphs = Vec::with_capacity(if need_critic { BUCKETS.len() } else { 0 });
        if need_critic {
            for &b in &BUCKETS {
                let bi = b as i64;
                let g = CudaGraph::capture(
                    dev_idx,
                    pool,
                    2,
                    || {
                        tch::no_grad(|| {
                            net.forward_critic_into(
                                &obs_gpu.narrow(0, 0, bi),
                                &crit_gpu.narrow(0, 0, bi),
                            );
                        });
                    },
                    || {
                        tch::no_grad(|| {
                            net.forward_critic_into(
                                &obs_gpu.narrow(0, 0, bi),
                                &crit_gpu.narrow(0, 0, bi),
                            );
                        });
                    },
                );
                critic_graphs.push((b, g));
            }
        }

        let (full_out_gpu, full_out_pin, full_graph) = if let CaptureMode::WithFull(req_b) = mode {
            let full_b = req_b.clamp(1, MAX_GPU_BATCH);
            let bi = full_b as i64;
            let fout_gpu = Tensor::zeros([bi, FULL_OUT_STRIDE as i64], (Kind::Float, dev));
            let critic_stream = CudaStream::new(dev_idx);
            let fork_ev = CudaEvent::new(dev_idx);
            let join_ev = CudaEvent::new(dev_idx);
            let run_fused = || {
                tch::no_grad(|| {
                    let obs_s = obs_gpu.narrow(0, 0, bi);
                    let mask_s = mask_gpu.narrow(0, 0, bi);
                    let lp_s = lp_gpu.narrow(0, 0, bi);
                    let crit_s = crit_gpu.narrow(0, 0, bi);
                    fork_ev.record_current(dev_idx);
                    net.forward_actor_into(&obs_s, &mask_s, &lp_s);
                    critic_stream.with_current(|| {
                        fork_ev.wait_on_current(dev_idx);
                        net.forward_critic_into(&obs_s, &crit_s);
                        join_ev.record_current(dev_idx);
                    });
                    join_ev.wait_on_current(dev_idx);
                    let combined = Tensor::cat(&[&lp_s, &crit_s], 1);
                    fout_gpu.shallow_clone().copy_(&combined);
                });
            };
            let fg = CudaGraph::capture(dev_idx, pool, 3, run_fused, run_fused);
            (
                Some(fout_gpu),
                Some(PinnedF32Buf::new(full_b * FULL_OUT_STRIDE)),
                Some((full_b, fg)),
            )
        } else {
            (None, None, None)
        };

        let make_mask_pin = || {
            let mut m = PinnedBoolBuf::new(MAX_GPU_BATCH * NUM_ACTIONS);
            for r in 0..MAX_GPU_BATCH {
                m.as_mut_slice()[r * NUM_ACTIONS + 47] = true;
            }
            m
        };

        Self {
            dev_idx,
            obs_gpu,
            mask_gpu,
            lp_gpu,
            crit_gpu,
            full_out_gpu,
            obs_pin: [
                PinnedF32Buf::new(MAX_GPU_BATCH * OBS_DIM),
                PinnedF32Buf::new(MAX_GPU_BATCH * OBS_DIM),
            ],
            mask_pin: [make_mask_pin(), make_mask_pin()],
            lp_pin: [
                PinnedF32Buf::new(MAX_GPU_BATCH * NUM_ACTIONS),
                PinnedF32Buf::new(MAX_GPU_BATCH * NUM_ACTIONS),
            ],
            crit_pin: [
                PinnedF32Buf::new(MAX_GPU_BATCH * CRITIC_OUT_STRIDE),
                PinnedF32Buf::new(MAX_GPU_BATCH * CRITIC_OUT_STRIDE),
            ],
            full_out_pin,
            done_ev: [CudaEvent::new(dev_idx), CudaEvent::new(dev_idx)],
            actor_graphs,
            critic_graphs,
            full_graph,
        }
    }

    #[inline]
    fn bucket_index(rows: usize) -> usize {
        for (i, &b) in BUCKETS.iter().enumerate() {
            if rows <= b {
                return i;
            }
        }
        BUCKETS.len() - 1
    }

    /// Returns mutable slices into pinned host staging buffers `[0]` for the first `rows` items
    /// so callers can populate `obs` and `mask` directly in parallel with zero intermediate copies.
    #[inline]
    pub fn stage_inputs_mut(&mut self, rows: usize) -> (&mut [f32], &mut [bool]) {
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        (
            &mut self.obs_pin[0].as_mut_slice()[..rows * OBS_DIM],
            &mut self.mask_pin[0].as_mut_slice()[..rows * NUM_ACTIONS],
        )
    }

    /// Returns mutable slice into pinned `obs` staging buffer `[0]` for Critic-only direct calls.
    #[inline]
    pub fn stage_obs_mut(&mut self, rows: usize) -> &mut [f32] {
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        &mut self.obs_pin[0].as_mut_slice()[..rows * OBS_DIM]
    }

    /// Synchronous main-thread zero-copy Actor replay over staged `obs`/`mask`, returning `&[f32]`
    /// slice of length `rows * NUM_ACTIONS` in pinned host memory.
    pub fn run_actor_staged(&mut self, rows: usize) -> &[f32] {
        if rows == 0 {
            return &[];
        }
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        self.obs_pin[0].copy_to_tensor_async(&self.obs_gpu, rows * OBS_DIM);
        self.mask_pin[0].copy_to_tensor_async(&self.mask_gpu, rows * NUM_ACTIONS);
        let b_idx = Self::bucket_index(rows);
        self.actor_graphs[b_idx].1.replay();
        self.lp_pin[0].copy_from_tensor_sync(&self.lp_gpu, rows * NUM_ACTIONS);
        &self.lp_pin[0].as_slice()[..rows * NUM_ACTIONS]
    }

    /// Synchronous main-thread zero-copy Critic replay over staged `obs`, returning packed
    /// `[v_rounds, v_round, p_clear, p_nd]` quads (`rows * CRITIC_OUT_STRIDE` floats) in pinned host memory.
    pub fn run_critic_staged(&mut self, rows: usize) -> &[f32] {
        if rows == 0 {
            return &[];
        }
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        assert!(
            !self.critic_graphs.is_empty(),
            "run_critic_staged requires CaptureMode::ActorCritic or WithFull"
        );
        self.obs_pin[0].copy_to_tensor_async(&self.obs_gpu, rows * OBS_DIM);
        let b_idx = Self::bucket_index(rows);
        self.critic_graphs[b_idx].1.replay();
        self.crit_pin[0].copy_from_tensor_sync(&self.crit_gpu, rows * CRITIC_OUT_STRIDE);
        &self.crit_pin[0].as_slice()[..rows * CRITIC_OUT_STRIDE]
    }

    /// Synchronous main-thread zero-copy fused Actor||Critic replay over staged `obs`/`mask`
    /// (1 H2D, 1 graph replay, 1 D2H), returning packed `[lp(48), v_rounds, v_round, p_clear, p_nd]`
    /// (`rows * FULL_OUT_STRIDE` floats) in pinned host memory.
    pub fn run_full_staged(&mut self, rows: usize) -> &[f32] {
        if rows == 0 {
            return &[];
        }
        let (full_b, graph) = self
            .full_graph
            .as_ref()
            .expect("run_full_staged requires CaptureMode::WithFull");
        assert!(rows <= *full_b, "rows {rows} > full_b {full_b}");
        let fout_gpu = self.full_out_gpu.as_ref().unwrap();
        let fout_pin = self.full_out_pin.as_mut().unwrap();

        self.obs_pin[0].copy_to_tensor_async(&self.obs_gpu, rows * OBS_DIM);
        self.mask_pin[0].copy_to_tensor_async(&self.mask_gpu, rows * NUM_ACTIONS);
        graph.replay();
        fout_pin.copy_from_tensor_sync(fout_gpu, rows * FULL_OUT_STRIDE);
        &fout_pin.as_slice()[..rows * FULL_OUT_STRIDE]
    }

    fn pop_next_batch(
        shared: &SharedQueue,
        flight_ev: Option<&CudaEvent>,
    ) -> Option<(BatchKind, Vec<PendingReq>, usize)> {
        let mut g = shared.inner.lock().unwrap();
        loop {
            let c_rows = g.critic_rows;
            let a_rows = g.actor_rows;
            if let Some(ev) = flight_ev {
                // Late-bind coalescing while `in_flight` executes on GPU: keep accumulating
                // requests until either GPU finishes `in_flight`, target rows/all workers arrive,
                // or shutdown is signalled.
                let gpu_done = ev.query();
                if c_rows == 0 && a_rows == 0 {
                    if gpu_done || g.shutdown {
                        return None;
                    }
                    let (ng, _) = shared.server_cv.wait_timeout(g, GPU_POLL_WAIT).unwrap();
                    g = ng;
                    continue;
                }
                let active = shared.active_workers.load(Ordering::Acquire).max(1);
                let ready = gpu_done
                    || g.shutdown
                    || c_rows >= DISPATCH_TARGET_ROWS
                    || a_rows >= DISPATCH_TARGET_ROWS
                    || g.waiting_workers >= active;
                if !ready {
                    let (ng, _) = shared.server_cv.wait_timeout(g, GPU_POLL_WAIT).unwrap();
                    g = ng;
                    continue;
                }
            } else if c_rows == 0 && a_rows == 0 {
                if g.shutdown {
                    return None;
                }
                g = shared.server_cv.wait(g).unwrap();
                continue;
            }

            // Pick whichever queue waited longer so actor and critic cannot starve each other.
            let pick_critic = if c_rows > 0 && a_rows > 0 {
                let c_at = g.critic_first_at.unwrap_or_else(Instant::now);
                let a_at = g.actor_first_at.unwrap_or_else(Instant::now);
                c_at <= a_at
            } else {
                c_rows > 0
            };

            if pick_critic {
                let mut rows = 0usize;
                let mut take = 0usize;
                while take < g.critic_q.len() {
                    let rn = g.critic_q[take].n;
                    if rows > 0 && rows + rn > MAX_GPU_BATCH {
                        break;
                    }
                    rows += rn;
                    take += 1;
                }
                let batch: Vec<PendingReq> = g.critic_q.drain(..take).collect();
                g.critic_rows -= rows;
                g.waiting_workers = g.waiting_workers.saturating_sub(batch.len());
                g.critic_first_at = if g.critic_q.is_empty() {
                    None
                } else {
                    Some(Instant::now())
                };
                return Some((BatchKind::Critic, batch, rows));
            } else {
                let mut rows = 0usize;
                let mut take = 0usize;
                while take < g.actor_q.len() {
                    let rn = g.actor_q[take].n;
                    if rows > 0 && rows + rn > MAX_GPU_BATCH {
                        break;
                    }
                    rows += rn;
                    take += 1;
                }
                let batch: Vec<PendingReq> = g.actor_q.drain(..take).collect();
                g.actor_rows -= rows;
                g.waiting_workers = g.waiting_workers.saturating_sub(batch.len());
                g.actor_first_at = if g.actor_q.is_empty() {
                    None
                } else {
                    Some(Instant::now())
                };
                return Some((BatchKind::Actor, batch, rows));
            }
        }
    }

    fn pack_batch(
        &mut self,
        kind: BatchKind,
        reqs: Vec<PendingReq>,
        rows: usize,
        buf_idx: usize,
    ) -> StagedBatch {
        let obs_dst = self.obs_pin[buf_idx].as_mut_slice();
        match kind {
            BatchKind::Actor => {
                let mask_dst = self.mask_pin[buf_idx].as_mut_slice();
                let mut row_off = 0usize;
                for req in &reqs {
                    let sb = req.slot.buf.lock().unwrap();
                    obs_dst[row_off * OBS_DIM..(row_off + req.n) * OBS_DIM]
                        .copy_from_slice(&sb.obs[..req.n * OBS_DIM]);
                    mask_dst[row_off * NUM_ACTIONS..(row_off + req.n) * NUM_ACTIONS]
                        .copy_from_slice(&sb.mask[..req.n * NUM_ACTIONS]);
                    row_off += req.n;
                }
            }
            BatchKind::Critic => {
                let mut row_off = 0usize;
                for req in &reqs {
                    let sb = req.slot.buf.lock().unwrap();
                    obs_dst[row_off * OBS_DIM..(row_off + req.n) * OBS_DIM]
                        .copy_from_slice(&sb.obs[..req.n * OBS_DIM]);
                    row_off += req.n;
                }
            }
        }
        StagedBatch {
            kind,
            reqs,
            rows,
            buf_idx,
        }
    }

    fn launch_staged(&mut self, batch: &StagedBatch) {
        let b = batch.buf_idx;
        let rows = batch.rows;
        let b_idx = Self::bucket_index(rows);
        self.obs_pin[b].copy_to_tensor_async(&self.obs_gpu, rows * OBS_DIM);
        match batch.kind {
            BatchKind::Actor => {
                self.mask_pin[b].copy_to_tensor_async(&self.mask_gpu, rows * NUM_ACTIONS);
                self.actor_graphs[b_idx].1.replay();
                self.lp_pin[b].copy_from_tensor_async(&self.lp_gpu, rows * NUM_ACTIONS);
            }
            BatchKind::Critic => {
                self.critic_graphs[b_idx].1.replay();
                self.crit_pin[b].copy_from_tensor_async(&self.crit_gpu, rows * CRITIC_OUT_STRIDE);
            }
        }
        self.done_ev[b].record_current(self.dev_idx);
    }

    fn complete_staged(&self, mut batch: StagedBatch) {
        self.done_ev[batch.buf_idx].synchronize();
        match batch.kind {
            BatchKind::Actor => {
                let src = self.lp_pin[batch.buf_idx].as_slice();
                let mut row_off = 0usize;
                for mut req in batch.reqs.drain(..) {
                    {
                        let mut sb = req.slot.buf.lock().unwrap();
                        sb.out.clear();
                        sb.out.extend_from_slice(
                            &src[row_off * NUM_ACTIONS..(row_off + req.n) * NUM_ACTIONS],
                        );
                    }
                    row_off += req.n;
                    req.done = true;
                    req.slot.finish(false);
                }
            }
            BatchKind::Critic => {
                let src = self.crit_pin[batch.buf_idx].as_slice();
                let mut row_off = 0usize;
                for mut req in batch.reqs.drain(..) {
                    {
                        let mut sb = req.slot.buf.lock().unwrap();
                        sb.out.clear();
                        sb.out.extend_from_slice(
                            &src[row_off * CRITIC_OUT_STRIDE
                                ..(row_off + req.n) * CRITIC_OUT_STRIDE],
                        );
                    }
                    row_off += req.n;
                    req.done = true;
                    req.slot.finish(false);
                }
            }
        }
    }

    /// Runs `f(&client)` on a scoped background coordinator while the calling thread serves
    /// coalesced Actor/Critic GPU inference requests using a 2-deep pipeline: immediate idle
    /// dispatch, late-bind coalescing while `in_flight` executes on GPU, and next-batch relaunch
    /// before scattering & waking the completed batch. Panic-safe on both sides via `PendingReq::drop`.
    pub fn serve_while<R, F>(&mut self, f: F) -> R
    where
        R: Send,
        F: FnOnce(&GpuEvalClient) -> R + Send,
    {
        struct ShutdownGuard<'a>(&'a GpuEvalClient);
        impl Drop for ShutdownGuard<'_> {
            fn drop(&mut self) {
                self.0.shutdown();
            }
        }

        struct ServerAbortGuard<'a> {
            shared: &'a SharedQueue,
            armed: bool,
        }
        impl Drop for ServerAbortGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.shared.abort_all();
                }
            }
        }

        let shared = SharedQueue::new();
        let client = GpuEvalClient {
            shared: Arc::clone(&shared),
        };
        std::thread::scope(|s| {
            let handle = s.spawn(move || {
                let _shutdown = ShutdownGuard(&client);
                f(&client)
            });

            let mut guard = ServerAbortGuard {
                shared: &shared,
                armed: true,
            };
            let mut in_flight: Option<StagedBatch> = None;
            let mut next_buf = 0usize;

            loop {
                if in_flight.is_none() {
                    let Some((kind, reqs, rows)) = Self::pop_next_batch(&shared, None) else {
                        break;
                    };
                    let staged = self.pack_batch(kind, reqs, rows, next_buf);
                    next_buf ^= 1;
                    self.launch_staged(&staged);
                    in_flight = Some(staged);
                }

                let flight = in_flight.take().unwrap();
                let next_batch = Self::pop_next_batch(&shared, Some(&self.done_ev[flight.buf_idx]));
                let next_flight = if let Some((kind, reqs, rows)) = next_batch {
                    let staged = self.pack_batch(kind, reqs, rows, next_buf);
                    next_buf ^= 1;
                    // Enqueue `next` on the GPU stream BEFORE scattering & waking `flight` so
                    // serial worker wakeups overlap with `next`'s GPU execution.
                    self.launch_staged(&staged);
                    Some(staged)
                } else {
                    None
                };

                self.complete_staged(flight);
                in_flight = next_flight;
            }
            guard.armed = false;
            handle.join().expect("GpuEvalServer worker scope panicked")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::FlatAdamW;
    use pukey_sim::{ChallengeState, GameData, Rng};

    fn run_gpu_eval_server_parity(arch: pukey_engine::ModelArch) {
        if !pukey_cuda::is_available() {
            return;
        }
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, arch);
        let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
        let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);
        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::WithFull(128));

        let n_all = 300usize;
        let mut obs = vec![0.0f32; n_all * OBS_DIM];
        let mut mask = vec![false; n_all * NUM_ACTIONS];
        let mut rng = Rng::new(12345);
        let mut st = ChallengeState::new(&data, 1);
        for i in 0..n_all {
            if st.is_terminal() {
                st = ChallengeState::new(&data, 2 + i as u64);
            }
            st.write_obs(&data, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
            st.legal_action_mask(&data, &mut mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
            let legal: Vec<usize> = mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]
                .iter()
                .enumerate()
                .filter_map(|(a, &ok)| ok.then_some(a))
                .collect();
            st.step(&data, legal[rng.gen_range(legal.len())]);
        }

        for round in 0..2 {
            let cpu = crate::model::cpu_net_from_model(&net);
            let mut ref_lp = vec![0.0f32; n_all * NUM_ACTIONS];
            let mut ref_v = vec![0.0f32; n_all];
            let mut ref_pr = vec![0.0f32; n_all];
            let mut ref_pc = vec![0.0f32; n_all];
            let mut ref_pnd = vec![0.0f32; n_all];
            cpu.infer_batch_full_seq(
                &obs,
                &mask,
                n_all,
                &mut ref_lp,
                &mut ref_v,
                &mut ref_pr,
                &mut ref_pc,
                &mut ref_pnd,
            );

            // 1. Test direct fused Actor||Critic graph on first 128 rows.
            let mut full_lp = vec![0.0f32; 128 * NUM_ACTIONS];
            let mut full_v = vec![0.0f32; 128];
            let mut full_pr = vec![0.0f32; 128];
            let mut full_pc = vec![0.0f32; 128];
            let mut full_pnd = vec![0.0f32; 128];
            {
                let (o, m) = server.stage_inputs_mut(128);
                o.copy_from_slice(&obs[..128 * OBS_DIM]);
                m.copy_from_slice(&mask[..128 * NUM_ACTIONS]);
            }
            let out = server.run_full_staged(128);
            for i in 0..128 {
                let base = i * FULL_OUT_STRIDE;
                full_lp[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]
                    .copy_from_slice(&out[base..base + NUM_ACTIONS]);
                full_v[i] = out[base + NUM_ACTIONS];
                full_pr[i] = out[base + NUM_ACTIONS + 1];
                full_pc[i] = out[base + NUM_ACTIONS + 2];
                full_pnd[i] = out[base + NUM_ACTIONS + 3];
            }
            let full_max_lp = full_lp
                .iter()
                .zip(ref_lp.iter())
                .zip(mask.iter())
                .filter(|&(_, &ok)| ok)
                .map(|((a, b), _)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let full_max_v = full_v
                .iter()
                .zip(ref_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let full_max_pr = full_pr
                .iter()
                .zip(ref_pr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let full_max_pc = full_pc
                .iter()
                .zip(ref_pc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let full_max_pnd = full_pnd
                .iter()
                .zip(ref_pnd.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                full_max_lp < 5.0e-3
                    && full_max_v < 1.0e-2
                    && full_max_pr < 5.0e-3
                    && full_max_pc < 5.0e-3
                    && full_max_pnd < 5.0e-3,
                "round {round} fused full_graph mismatch: lp={full_max_lp}, v={full_max_v}, pr={full_max_pr}, pc={full_max_pc}, pnd={full_max_pnd}"
            );

            // 2. Test multi-threaded idle-dispatch coalescer across variable chunk sizes.
            let (got_lp, got_v, got_pr, got_pc, got_pnd) = server.serve_while(|client| {
                let backend = EvalBackend::Gpu(client);
                let chunks = [1usize, 7, 19, 37, 64, 80, 92];
                let mut offsets = Vec::new();
                let mut cur = 0usize;
                for &len in &chunks {
                    offsets.push((cur, len));
                    cur += len;
                }
                let results: Vec<_> = std::thread::scope(|ts| {
                    let handles: Vec<_> = offsets
                        .into_iter()
                        .map(|(off, len)| {
                            let obs_ref = &obs;
                            let mask_ref = &mask;
                            ts.spawn(move || {
                                let mut lp = vec![0.0f32; len * NUM_ACTIONS];
                                let mut v = vec![0.0f32; len];
                                let mut pr = vec![0.0f32; len];
                                let mut pc = vec![0.0f32; len];
                                let mut pnd = vec![0.0f32; len];
                                backend.infer_batch_full_seq(
                                    &obs_ref[off * OBS_DIM..(off + len) * OBS_DIM],
                                    &mask_ref[off * NUM_ACTIONS..(off + len) * NUM_ACTIONS],
                                    len,
                                    &mut lp,
                                    &mut v,
                                    &mut pr,
                                    &mut pc,
                                    &mut pnd,
                                );
                                (off, len, lp, v, pr, pc, pnd)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut glp = vec![0.0f32; n_all * NUM_ACTIONS];
                let mut gv = vec![0.0f32; n_all];
                let mut gpr = vec![0.0f32; n_all];
                let mut gpc = vec![0.0f32; n_all];
                let mut gpnd = vec![0.0f32; n_all];
                for (off, len, lp, v, pr, pc, pnd) in results {
                    glp[off * NUM_ACTIONS..(off + len) * NUM_ACTIONS].copy_from_slice(&lp);
                    gv[off..off + len].copy_from_slice(&v);
                    gpr[off..off + len].copy_from_slice(&pr);
                    gpc[off..off + len].copy_from_slice(&pc);
                    gpnd[off..off + len].copy_from_slice(&pnd);
                }
                (glp, gv, gpr, gpc, gpnd)
            });

            let max_lp = got_lp
                .iter()
                .zip(ref_lp.iter())
                .zip(mask.iter())
                .filter(|&(_, &ok)| ok)
                .map(|((a, b), _)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_v = got_v
                .iter()
                .zip(ref_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_pr = got_pr
                .iter()
                .zip(ref_pr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_pc = got_pc
                .iter()
                .zip(ref_pc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_pnd = got_pnd
                .iter()
                .zip(ref_pnd.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_lp < 5.0e-3
                    && max_v < 1.0e-2
                    && max_pr < 5.0e-3
                    && max_pc < 5.0e-3
                    && max_pnd < 5.0e-3,
                "round {round} GpuEvalServer mismatch vs CpuNet: lp={max_lp}, v={max_v}, pr={max_pr}, pc={max_pc}, pnd={max_pnd}"
            );

            if round == 0 {
                // Mutate actor & critic weights in-place via FlatAdamW without re-capturing.
                let o_t = Tensor::from_slice(&obs[..64 * OBS_DIM])
                    .view([64, OBS_DIM as i64])
                    .to_device(dev);
                let m_t = Tensor::from_slice(&mask[..64 * NUM_ACTIONS])
                    .view([64, NUM_ACTIONS as i64])
                    .to_device(dev);
                let lp_t = net.forward_actor(&o_t, &m_t);
                let a_loss = lp_t
                    .where_self(&m_t, &Tensor::zeros([1], (Kind::Float, dev)))
                    .square()
                    .mean(Kind::Float);
                actor_opt.backward_step(&a_loss, 5.0e-2, 1.0);
                let (_, v_t, rl_t, cl_t, nl_t) = net.forward_critic(&o_t);
                let c_loss = v_t.square().mean(Kind::Float)
                    + rl_t.mean(Kind::Float)
                    + cl_t.mean(Kind::Float)
                    + nl_t.mean(Kind::Float);
                critic_opt.backward_step(&c_loss, 5.0e-2, 1.0);
            }
        }
    }

    #[test]
    fn gpu_eval_server_matches_cpu_net_and_sees_inplace_updates() {
        run_gpu_eval_server_parity(pukey_engine::ModelArch::V11_DEFAULT);
    }

    #[test]
    fn gpu_eval_server_small_arch_matches_cpu_net_and_sees_inplace_updates() {
        run_gpu_eval_server_parity(pukey_engine::ModelArch {
            d_model: 64,
            num_layers: 2,
            attn_heads: 4,
            ffn_dim: 128,
            pair_head_hidden: 32,
            critic_head_hidden: 64,
            fourier_freqs: 4,
        });
    }

    #[test]
    fn gpu_eval_server_bf16_autocast_capture_and_replay_stays_fp32() {
        if !pukey_cuda::is_available() {
            return;
        }
        tch::manual_seed(303);
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, pukey_engine::ModelArch::V11_DEFAULT);
        crate::model::randomize_ada_proj_for_test(&net, 304);

        const B: usize = 16;
        const N_TOTAL: usize = 2 * B;
        let mut obs = vec![0.0f32; N_TOTAL * OBS_DIM];
        let mut mask = vec![false; N_TOTAL * NUM_ACTIONS];
        let mut rng = Rng::new(54321);
        let mut st = ChallengeState::new(&data, 1);
        for i in 0..N_TOTAL {
            if i == B {
                st = ChallengeState::new(&data, 777);
                for _ in 0..5 {
                    if st.is_terminal() {
                        break;
                    }
                    let mut tmp_mask = [false; NUM_ACTIONS];
                    st.legal_action_mask(&data, &mut tmp_mask);
                    let legal: Vec<usize> = tmp_mask
                        .iter()
                        .enumerate()
                        .filter_map(|(a, &ok)| ok.then_some(a))
                        .collect();
                    st.step(&data, legal[rng.gen_range(legal.len())]);
                }
            }
            if st.is_terminal() {
                st = ChallengeState::new(&data, 100 + i as u64);
            }
            st.write_obs(&data, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
            st.legal_action_mask(&data, &mut mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
            let legal: Vec<usize> = mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]
                .iter()
                .enumerate()
                .filter_map(|(a, &ok)| ok.then_some(a))
                .collect();
            st.step(&data, legal[rng.gen_range(legal.len())]);
        }

        // Compute eager FP32 references outside any BF16 autocast scope.
        let mut ref_lp = Vec::with_capacity(2);
        let mut ref_crit = Vec::with_capacity(2);
        for batch_idx in 0..2 {
            let off = batch_idx * B;
            let obs_t = Tensor::from_slice(&obs[off * OBS_DIM..(off + B) * OBS_DIM])
                .view([B as i64, OBS_DIM as i64])
                .to_device(dev);
            let mask_t = Tensor::from_slice(&mask[off * NUM_ACTIONS..(off + B) * NUM_ACTIONS])
                .view([B as i64, NUM_ACTIONS as i64])
                .to_device(dev);
            let (lp_t, _, vals_t, rnd_t, clr_t, nd_cond_t) =
                tch::no_grad(|| net.forward_all(&obs_t, &mask_t));
            let pc_t = clr_t.sigmoid();
            let pnd_t = &pc_t * nd_cond_t.sigmoid();
            let crit_t = Tensor::stack(&[&vals_t, &rnd_t.sigmoid(), &pc_t, &pnd_t], -1);
            ref_lp.push(Vec::<f32>::try_from(&lp_t.to_device(Device::Cpu).flatten(0, -1)).unwrap());
            ref_crit
                .push(Vec::<f32>::try_from(&crit_t.to_device(Device::Cpu).flatten(0, -1)).unwrap());
        }

        let _bf16 = pukey_cuda::AutocastBf16Guard::enter();
        let probe = Tensor::ones([2, 4], (Kind::Float, dev));
        assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);

        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::WithFull(B));
        assert_eq!(
            probe.matmul(&probe.tr()).kind(),
            Kind::BFloat16,
            "outer BF16 autocast must remain active after GpuEvalServer::capture"
        );

        let mut actor_runs = Vec::with_capacity(2);
        let mut critic_runs = Vec::with_capacity(2);
        let mut full_runs = Vec::with_capacity(2);
        for batch_idx in 0..2 {
            let off = batch_idx * B;
            let obs_batch = &obs[off * OBS_DIM..(off + B) * OBS_DIM];
            let mask_batch = &mask[off * NUM_ACTIONS..(off + B) * NUM_ACTIONS];

            // 1. Actor graph replay under outer BF16 autocast.
            {
                let (o, m) = server.stage_inputs_mut(B);
                o.copy_from_slice(obs_batch);
                m.copy_from_slice(mask_batch);
            }
            let actor_out = server.run_actor_staged(B).to_vec();
            assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);
            assert!(actor_out.iter().all(|v| v.is_finite()));
            let actor_lp_diff = actor_out
                .iter()
                .zip(ref_lp[batch_idx].iter())
                .zip(mask_batch.iter())
                .filter(|&(_, &ok)| ok)
                .map(|((a, b), _)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                actor_lp_diff < 1.0e-4,
                "batch {batch_idx} BF16-captured actor graph mismatch vs eager FP32: {actor_lp_diff}"
            );
            actor_runs.push(actor_out);

            // 2. Critic graph replay under outer BF16 autocast.
            server.stage_obs_mut(B).copy_from_slice(obs_batch);
            let critic_out = server.run_critic_staged(B).to_vec();
            assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);
            assert!(critic_out.iter().all(|v| v.is_finite()));
            let critic_diff = critic_out
                .iter()
                .zip(ref_crit[batch_idx].iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                critic_diff < 1.0e-4,
                "batch {batch_idx} BF16-captured critic graph mismatch vs eager FP32: {critic_diff}"
            );
            critic_runs.push(critic_out);

            // 3. Full Actor||Critic graph replay under outer BF16 autocast.
            {
                let (o, m) = server.stage_inputs_mut(B);
                o.copy_from_slice(obs_batch);
                m.copy_from_slice(mask_batch);
            }
            let full_out = server.run_full_staged(B).to_vec();
            assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);
            assert!(full_out.iter().all(|v| v.is_finite()));
            let mut full_lp_diff = 0.0f32;
            let mut full_crit_diff = 0.0f32;
            for i in 0..B {
                let base = i * FULL_OUT_STRIDE;
                for a in 0..NUM_ACTIONS {
                    if mask_batch[i * NUM_ACTIONS + a] {
                        let d = (full_out[base + a] - ref_lp[batch_idx][i * NUM_ACTIONS + a]).abs();
                        full_lp_diff = full_lp_diff.max(d);
                    }
                }
                for c in 0..CRITIC_OUT_STRIDE {
                    let d = (full_out[base + NUM_ACTIONS + c]
                        - ref_crit[batch_idx][i * CRITIC_OUT_STRIDE + c])
                        .abs();
                    full_crit_diff = full_crit_diff.max(d);
                }
            }
            assert!(
                full_lp_diff < 1.0e-4 && full_crit_diff < 1.0e-4,
                "batch {batch_idx} BF16-captured full graph mismatch vs eager FP32: lp={full_lp_diff}, crit={full_crit_diff}"
            );
            full_runs.push(full_out);
        }

        // Verify replay updates outputs across the two distinct observation batches.
        let actor_delta = actor_runs[0]
            .iter()
            .zip(actor_runs[1].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let critic_delta = critic_runs[0]
            .iter()
            .zip(critic_runs[1].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let full_delta = full_runs[0]
            .iter()
            .zip(full_runs[1].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            actor_delta > 1.0e-3 && critic_delta > 1.0e-3 && full_delta > 1.0e-3,
            "expected distinct replay outputs across batches: actor={actor_delta}, critic={critic_delta}, full={full_delta}"
        );
    }
}
