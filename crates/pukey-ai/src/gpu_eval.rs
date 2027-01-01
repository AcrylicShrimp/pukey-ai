use pukey_cuda::{CudaEvent, CudaGraph, CudaStream, GraphPool, PinnedBoolBuf, PinnedF32Buf};
use pukey_engine::Val5;
use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::WaveBatch;
use pukey_sim::{NUM_ACTIONS, OBS_DIM};
use tch::{Device, Kind, Tensor};

use crate::model::PolicyValueNet;

const BUCKETS: [usize; 14] = [
    16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 4096,
];
pub const MAX_GPU_BATCH: usize = 4096;
pub const CRITIC_OUT_STRIDE: usize = 5;

struct WavePinSlot {
    crit_obs: PinnedF32Buf,
    act_obs: PinnedF32Buf,
    act_mask: PinnedBoolBuf,
    crit_out: PinnedF32Buf,
    act_out: PinnedF32Buf,
    crit_done_ev: CudaEvent,
    act_done_ev: CudaEvent,
    nc: usize,
    na: usize,
    in_flight: bool,
    synced: bool,
}

impl WavePinSlot {
    fn new(dev_idx: usize) -> Self {
        let mut act_mask = PinnedBoolBuf::new(MAX_GPU_BATCH * NUM_ACTIONS);
        for r in 0..MAX_GPU_BATCH {
            // Keep padding rows valid on action 47 so log_softmax never emits NaN.
            act_mask.as_mut_slice()[r * NUM_ACTIONS + 47] = true;
        }
        Self {
            crit_obs: PinnedF32Buf::new(MAX_GPU_BATCH * OBS_DIM),
            act_obs: PinnedF32Buf::new(MAX_GPU_BATCH * OBS_DIM),
            act_mask,
            crit_out: PinnedF32Buf::new(MAX_GPU_BATCH * CRITIC_OUT_STRIDE),
            act_out: PinnedF32Buf::new(MAX_GPU_BATCH * NUM_ACTIONS),
            crit_done_ev: CudaEvent::new(dev_idx),
            act_done_ev: CudaEvent::new(dev_idx),
            nc: 0,
            na: 0,
            in_flight: false,
            synced: true,
        }
    }
}

/// Which CUDA Graph sets `GpuEvalServer::capture` should build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    ActorOnly,
    ActorCritic,
}

/// CUDA-Graph inference engine over bucketed batch sizes with 2 ping-pong async wave slots
/// and concurrent Critic/Actor pool streams (isolated graph pools prevent VRAM aliasing).
///
/// Must be constructed AFTER `FlatAdamW::new` (when training) so captured CUDA Graphs read the
/// in-place updated parameter buffer directly with zero re-capture across training steps.
pub struct GpuEvalServer {
    dev_idx: usize,
    crit_stream: CudaStream,
    act_stream: CudaStream,
    sync_ev: CudaEvent,
    crit_obs_gpu: Tensor,
    act_obs_gpu: Tensor,
    mask_gpu: Tensor,
    lp_gpu: Tensor,
    crit_gpu: Tensor,
    obs_pin: PinnedF32Buf,
    mask_pin: PinnedBoolBuf,
    lp_pin: PinnedF32Buf,
    crit_pin: PinnedF32Buf,
    wave_slots: [WavePinSlot; 2],
    actor_graphs: Vec<(usize, CudaGraph)>,
    critic_graphs: Vec<(usize, CudaGraph)>,
}

impl Drop for GpuEvalServer {
    fn drop(&mut self) {
        self.discard_wave_slots();
    }
}

impl GpuEvalServer {
    pub fn capture(dev_idx: usize, net: &PolicyValueNet, mode: CaptureMode) -> Self {
        let dev = Device::Cuda(dev_idx);
        let crit_pool = GraphPool::new();
        let act_pool = GraphPool::new();
        let crit_stream = CudaStream::new(dev_idx);
        let act_stream = CudaStream::new(dev_idx);
        let sync_ev = CudaEvent::new(dev_idx);
        let crit_obs_gpu =
            Tensor::zeros([MAX_GPU_BATCH as i64, OBS_DIM as i64], (Kind::Float, dev));
        let act_obs_gpu = Tensor::zeros([MAX_GPU_BATCH as i64, OBS_DIM as i64], (Kind::Float, dev));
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
                act_pool,
                2,
                || {
                    tch::no_grad(|| {
                        net.forward_actor_fused_into(
                            &act_obs_gpu.narrow(0, 0, bi),
                            &mask_gpu.narrow(0, 0, bi),
                            &lp_gpu.narrow(0, 0, bi),
                        );
                    });
                },
                || {
                    tch::no_grad(|| {
                        net.forward_actor_fused_into(
                            &act_obs_gpu.narrow(0, 0, bi),
                            &mask_gpu.narrow(0, 0, bi),
                            &lp_gpu.narrow(0, 0, bi),
                        );
                    });
                },
            );
            actor_graphs.push((b, g));
        }

        let need_critic = mode == CaptureMode::ActorCritic;
        let mut critic_graphs = Vec::with_capacity(if need_critic { BUCKETS.len() } else { 0 });
        if need_critic {
            for &b in &BUCKETS {
                let bi = b as i64;
                let g = CudaGraph::capture(
                    dev_idx,
                    crit_pool,
                    2,
                    || {
                        tch::no_grad(|| {
                            net.forward_critic_fused_into(
                                &crit_obs_gpu.narrow(0, 0, bi),
                                &crit_gpu.narrow(0, 0, bi),
                            );
                        });
                    },
                    || {
                        tch::no_grad(|| {
                            net.forward_critic_fused_into(
                                &crit_obs_gpu.narrow(0, 0, bi),
                                &crit_gpu.narrow(0, 0, bi),
                            );
                        });
                    },
                );
                critic_graphs.push((b, g));
            }
        }

        let mut mask_pin = PinnedBoolBuf::new(MAX_GPU_BATCH * NUM_ACTIONS);
        for r in 0..MAX_GPU_BATCH {
            mask_pin.as_mut_slice()[r * NUM_ACTIONS + 47] = true;
        }

        Self {
            dev_idx,
            crit_stream,
            act_stream,
            sync_ev,
            crit_obs_gpu,
            act_obs_gpu,
            mask_gpu,
            lp_gpu,
            crit_gpu,
            obs_pin: PinnedF32Buf::new(MAX_GPU_BATCH * OBS_DIM),
            mask_pin,
            lp_pin: PinnedF32Buf::new(MAX_GPU_BATCH * NUM_ACTIONS),
            crit_pin: PinnedF32Buf::new(MAX_GPU_BATCH * CRITIC_OUT_STRIDE),
            wave_slots: [WavePinSlot::new(dev_idx), WavePinSlot::new(dev_idx)],
            actor_graphs,
            critic_graphs,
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

    /// Returns mutable slices into pinned host staging buffers for the first `rows` items.
    #[inline]
    pub fn stage_inputs_mut(&mut self, rows: usize) -> (&mut [f32], &mut [bool]) {
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        (
            &mut self.obs_pin.as_mut_slice()[..rows * OBS_DIM],
            &mut self.mask_pin.as_mut_slice()[..rows * NUM_ACTIONS],
        )
    }

    /// Returns mutable slice into pinned `obs` staging buffer for Critic-only direct calls.
    #[inline]
    pub fn stage_obs_mut(&mut self, rows: usize) -> &mut [f32] {
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        &mut self.obs_pin.as_mut_slice()[..rows * OBS_DIM]
    }

    /// Waits for any pending async wave slot events without releasing unconsumed slots.
    pub fn sync_wave_slots(&mut self) {
        for slot in &mut self.wave_slots {
            if slot.in_flight && !slot.synced {
                if slot.nc > 0 {
                    slot.crit_done_ev.synchronize();
                }
                if slot.na > 0 {
                    slot.act_done_ev.synchronize();
                }
                slot.synced = true;
            }
        }
    }

    /// Synchronizes and releases all pending async wave slots (for `Drop` and abort paths only).
    pub fn discard_wave_slots(&mut self) {
        self.sync_wave_slots();
        for slot in &mut self.wave_slots {
            slot.in_flight = false;
            slot.synced = true;
        }
    }

    /// Returns mutable slices into pinned host staging buffers for an idle async wave slot.
    pub fn stage_wave_slot_mut(
        &mut self,
        slot: usize,
        nc: usize,
        na: usize,
    ) -> (&mut [f32], &mut [f32], &mut [bool]) {
        assert!(slot < 2, "wave slot {slot} >= 2");
        assert!(
            !self.wave_slots[slot].in_flight,
            "wave slot {slot} is still in flight"
        );
        assert!(
            nc <= MAX_GPU_BATCH,
            "wave slot critic rows {nc} > MAX_GPU_BATCH ({MAX_GPU_BATCH})"
        );
        assert!(
            na <= MAX_GPU_BATCH,
            "wave slot actor rows {na} > MAX_GPU_BATCH ({MAX_GPU_BATCH})"
        );
        let ws = &mut self.wave_slots[slot];
        (
            &mut ws.crit_obs.as_mut_slice()[..nc * OBS_DIM],
            &mut ws.act_obs.as_mut_slice()[..na * OBS_DIM],
            &mut ws.act_mask.as_mut_slice()[..na * NUM_ACTIONS],
        )
    }

    /// Enqueues async H2D, concurrent Critic/Actor CUDA Graph replays, and async D2H for `slot`.
    /// Synchronizes both pool streams with the caller's stream so prior default-stream weight
    /// updates are visible before either graph runs.
    pub fn submit_wave_slot(&mut self, slot: usize, nc: usize, na: usize) {
        assert!(slot < 2, "wave slot {slot} >= 2");
        assert!(
            !self.wave_slots[slot].in_flight,
            "wave slot {slot} is already in flight"
        );
        assert!(nc <= MAX_GPU_BATCH && na <= MAX_GPU_BATCH);
        if nc > 0 {
            assert!(
                !self.critic_graphs.is_empty(),
                "submit_wave_slot critic requires CaptureMode::ActorCritic"
            );
        }
        if nc > 0 || na > 0 {
            self.sync_ev.record_current(self.dev_idx);
        }
        let dev_idx = self.dev_idx;
        let sync_ev = &self.sync_ev;
        let crit_obs_gpu = &self.crit_obs_gpu;
        let act_obs_gpu = &self.act_obs_gpu;
        let mask_gpu = &self.mask_gpu;
        let crit_gpu = &self.crit_gpu;
        let lp_gpu = &self.lp_gpu;
        let ws = &mut self.wave_slots[slot];
        if nc > 0 {
            let b_idx = Self::bucket_index(nc);
            let crit_graph = &self.critic_graphs[b_idx].1;
            self.crit_stream.with_current(|| {
                sync_ev.wait_on_current(dev_idx);
                ws.crit_obs.copy_to_tensor_async(crit_obs_gpu, nc * OBS_DIM);
                crit_graph.replay();
                ws.crit_out
                    .copy_from_tensor_async(crit_gpu, nc * CRITIC_OUT_STRIDE);
                ws.crit_done_ev.record_current(dev_idx);
            });
        }
        if na > 0 {
            let b_idx = Self::bucket_index(na);
            let act_graph = &self.actor_graphs[b_idx].1;
            self.act_stream.with_current(|| {
                sync_ev.wait_on_current(dev_idx);
                ws.act_obs.copy_to_tensor_async(act_obs_gpu, na * OBS_DIM);
                ws.act_mask.copy_to_tensor_async(mask_gpu, na * NUM_ACTIONS);
                act_graph.replay();
                ws.act_out.copy_from_tensor_async(lp_gpu, na * NUM_ACTIONS);
                ws.act_done_ev.record_current(dev_idx);
            });
        }
        ws.nc = nc;
        ws.na = na;
        ws.in_flight = true;
        ws.synced = false;
    }

    /// Synchronizes `slot` and unpacks its critic `Val5` and actor log-prob outputs.
    pub fn wait_wave_slot(
        &mut self,
        slot: usize,
        critic_out: &mut Vec<Val5>,
        actor_out: &mut Vec<f32>,
    ) {
        assert!(slot < 2, "wave slot {slot} >= 2");
        let ws = &mut self.wave_slots[slot];
        assert!(ws.in_flight, "wave slot {slot} is not in flight");
        let nc = ws.nc;
        let na = ws.na;
        if !ws.synced {
            if nc > 0 {
                ws.crit_done_ev.synchronize();
            }
            if na > 0 {
                ws.act_done_ev.synchronize();
            }
            ws.synced = true;
        }
        ws.in_flight = false;
        critic_out.clear();
        critic_out.reserve(nc);
        if nc > 0 {
            let raw = &ws.crit_out.as_slice()[..nc * CRITIC_OUT_STRIDE];
            for q in raw.as_chunks::<CRITIC_OUT_STRIDE>().0 {
                critic_out.push(Val5::from_array(*q));
            }
        }
        actor_out.resize(na * NUM_ACTIONS, 0.0);
        if na > 0 {
            actor_out.copy_from_slice(&ws.act_out.as_slice()[..na * NUM_ACTIONS]);
        }
    }

    /// Synchronous zero-copy Actor replay over staged `obs`/`mask`, returning `rows * NUM_ACTIONS`
    /// log-probabilities in pinned host memory.
    pub fn run_actor_staged(&mut self, rows: usize) -> &[f32] {
        self.sync_wave_slots();
        if rows == 0 {
            return &[];
        }
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        self.obs_pin
            .copy_to_tensor_async(&self.act_obs_gpu, rows * OBS_DIM);
        self.mask_pin
            .copy_to_tensor_async(&self.mask_gpu, rows * NUM_ACTIONS);
        let b_idx = Self::bucket_index(rows);
        self.actor_graphs[b_idx].1.replay();
        self.lp_pin
            .copy_from_tensor_sync(&self.lp_gpu, rows * NUM_ACTIONS);
        &self.lp_pin.as_slice()[..rows * NUM_ACTIONS]
    }

    /// Synchronous zero-copy Critic replay over staged `obs`, returning packed `[C, N, R, W, M]`
    /// quintuples (`rows * CRITIC_OUT_STRIDE` floats) in pinned host memory.
    pub fn run_critic_staged(&mut self, rows: usize) -> &[f32] {
        self.sync_wave_slots();
        if rows == 0 {
            return &[];
        }
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        assert!(
            !self.critic_graphs.is_empty(),
            "run_critic_staged requires CaptureMode::ActorCritic"
        );
        self.obs_pin
            .copy_to_tensor_async(&self.crit_obs_gpu, rows * OBS_DIM);
        let b_idx = Self::bucket_index(rows);
        self.critic_graphs[b_idx].1.replay();
        self.crit_pin
            .copy_from_tensor_sync(&self.crit_gpu, rows * CRITIC_OUT_STRIDE);
        &self.crit_pin.as_slice()[..rows * CRITIC_OUT_STRIDE]
    }

    /// Evaluates arbitrarily many Critic rows in `<= MAX_GPU_BATCH` CUDA Graph chunks.
    pub fn eval_critic_chunked(&mut self, obs_flat: &[f32], rows: usize, out: &mut [Val5]) {
        self.sync_wave_slots();
        if rows == 0 {
            return;
        }
        assert!(obs_flat.len() >= rows * OBS_DIM);
        assert!(out.len() >= rows);
        let mut off = 0usize;
        while off < rows {
            let n = MAX_GPU_BATCH.min(rows - off);
            self.stage_obs_mut(n)
                .copy_from_slice(&obs_flat[off * OBS_DIM..(off + n) * OBS_DIM]);
            let packed = self.run_critic_staged(n);
            for i in 0..n {
                let base = i * CRITIC_OUT_STRIDE;
                out[off + i] = Val5 {
                    c: packed[base],
                    n: packed[base + 1],
                    r: packed[base + 2],
                    w: packed[base + 3],
                    m: packed[base + 4],
                };
            }
            off += n;
        }
    }

    /// Evaluates arbitrarily many Actor rows in `<= MAX_GPU_BATCH` CUDA Graph chunks.
    pub fn eval_actor_chunked(
        &mut self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        rows: usize,
        out_lp: &mut [f32],
    ) {
        self.sync_wave_slots();
        if rows == 0 {
            return;
        }
        assert!(obs_flat.len() >= rows * OBS_DIM);
        assert!(mask_flat.len() >= rows * NUM_ACTIONS);
        assert!(out_lp.len() >= rows * NUM_ACTIONS);
        let mut off = 0usize;
        while off < rows {
            let n = MAX_GPU_BATCH.min(rows - off);
            {
                let (o, m) = self.stage_inputs_mut(n);
                o.copy_from_slice(&obs_flat[off * OBS_DIM..(off + n) * OBS_DIM]);
                m.copy_from_slice(&mask_flat[off * NUM_ACTIONS..(off + n) * NUM_ACTIONS]);
            }
            let lp = self.run_actor_staged(n);
            out_lp[off * NUM_ACTIONS..(off + n) * NUM_ACTIONS].copy_from_slice(lp);
            off += n;
        }
    }

    /// Evaluates one shared deduplicated [`WaveBatch`] across any number of concurrent `TreeSearch`
    /// instances in `<= MAX_GPU_BATCH` chunks.
    pub fn eval_wave_batch(
        &mut self,
        batch: &WaveBatch,
        critic_out: &mut Vec<Val5>,
        actor_out: &mut Vec<f32>,
    ) {
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        critic_out.resize(nc, Val5::ZERO);
        actor_out.resize(na * NUM_ACTIONS, 0.0);
        if nc > 0 {
            self.eval_critic_chunked(batch.critic_obs(), nc, &mut critic_out[..nc]);
        }
        if na > 0 {
            self.eval_actor_chunked(
                batch.actor_obs(),
                batch.actor_masks(),
                na,
                &mut actor_out[..na * NUM_ACTIONS],
            );
        }
    }
}

/// Unified lockstep wave evaluator for CPU (`CpuNet`) and CUDA Graph (`GpuEvalServer`).
pub enum WaveEvaluator<'a> {
    Cpu(&'a CpuNet),
    Gpu(&'a mut GpuEvalServer),
}

impl WaveEvaluator<'_> {
    #[inline]
    pub fn is_gpu(&self) -> bool {
        matches!(self, WaveEvaluator::Gpu(_))
    }

    pub fn eval_actor_batch(
        &mut self,
        obs_flat: &[f32],
        mask_flat: &[bool],
        rows: usize,
        out_lp: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        match self {
            WaveEvaluator::Cpu(net) => {
                if rows >= 32 {
                    net.infer_batch_actor(obs_flat, mask_flat, rows, out_lp);
                } else {
                    net.infer_batch_actor_seq(obs_flat, mask_flat, rows, out_lp);
                }
            }
            WaveEvaluator::Gpu(srv) => srv.eval_actor_chunked(obs_flat, mask_flat, rows, out_lp),
        }
    }

    pub fn eval_wave_batch(
        &mut self,
        batch: &WaveBatch,
        critic_out: &mut Vec<Val5>,
        actor_out: &mut Vec<f32>,
    ) {
        match self {
            WaveEvaluator::Cpu(net) => {
                let nc = batch.critic_rows();
                let na = batch.actor_rows();
                critic_out.resize(nc, Val5::ZERO);
                actor_out.resize(na * NUM_ACTIONS, 0.0);
                if nc >= 32 {
                    net.infer_batch_critic(batch.critic_obs(), nc, &mut critic_out[..nc]);
                } else if nc > 0 {
                    net.infer_batch_critic_seq(batch.critic_obs(), nc, &mut critic_out[..nc]);
                }
                if na >= 32 {
                    net.infer_batch_actor(
                        batch.actor_obs(),
                        batch.actor_masks(),
                        na,
                        &mut actor_out[..na * NUM_ACTIONS],
                    );
                } else if na > 0 {
                    net.infer_batch_actor_seq(
                        batch.actor_obs(),
                        batch.actor_masks(),
                        na,
                        &mut actor_out[..na * NUM_ACTIONS],
                    );
                }
            }
            WaveEvaluator::Gpu(srv) => srv.eval_wave_batch(batch, critic_out, actor_out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optim::FlatAdamW;
    use pukey_engine::search::TreeSearch;
    use pukey_sim::{ChallengeState, GameData, Rng};

    fn sample_obs_masks(data: &GameData, rows: usize) -> (Vec<f32>, Vec<bool>) {
        let mut obs = vec![0.0f32; rows * OBS_DIM];
        let mut mask = vec![false; rows * NUM_ACTIONS];
        let mut rng = Rng::new(12345);
        let mut st = ChallengeState::new(data, 1);
        for i in 0..rows {
            if st.is_terminal() {
                st = ChallengeState::new(data, 2 + i as u64);
            }
            st.write_obs(data, &mut obs[i * OBS_DIM..(i + 1) * OBS_DIM]);
            st.legal_action_mask(data, &mut mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
            let legal: Vec<usize> = mask[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]
                .iter()
                .enumerate()
                .filter_map(|(a, &ok)| ok.then_some(a))
                .collect();
            st.step(data, legal[rng.gen_range(legal.len())]);
        }
        (obs, mask)
    }

    fn max_val5_diff(a: &[Val5], b: &[Val5]) -> f32 {
        assert_eq!(a.len(), b.len(), "val5 slice length mismatch");
        let mut max_d = 0.0f32;
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite Val5 at row {i}: x={x:?}, y={y:?}"
            );
            for d in [
                (x.c - y.c).abs(),
                (x.n - y.n).abs(),
                (x.r - y.r).abs(),
                (x.w - y.w).abs(),
                (x.m - y.m).abs(),
            ] {
                assert!(d.is_finite(), "non-finite Val5 diff at row {i}: {d}");
                if d > max_d {
                    max_d = d;
                }
            }
        }
        max_d
    }

    fn max_masked_lp_diff(a: &[f32], b: &[f32], mask: &[bool]) -> f32 {
        assert_eq!(a.len(), b.len(), "lp slice length mismatch");
        assert_eq!(a.len(), mask.len(), "lp/mask slice length mismatch");
        let mut max_d = 0.0f32;
        for (i, ((&x, &y), &ok)) in a.iter().zip(b.iter()).zip(mask.iter()).enumerate() {
            if !ok {
                continue;
            }
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite legal lp at idx {i}: x={x}, y={y}"
            );
            let d = (x - y).abs();
            assert!(d.is_finite(), "non-finite lp diff at idx {i}: {d}");
            if d > max_d {
                max_d = d;
            }
        }
        max_d
    }

    fn max_f32_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "f32 slice length mismatch");
        let mut max_d = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite f32 at idx {i}: x={x}, y={y}"
            );
            let d = (x - y).abs();
            assert!(d.is_finite(), "non-finite f32 diff at idx {i}: {d}");
            if d > max_d {
                max_d = d;
            }
        }
        max_d
    }

    fn run_gpu_eval_server_parity(arch: pukey_engine::ModelArch) {
        if !pukey_cuda::is_available() {
            return;
        }
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, arch);
        let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
        let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);
        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::ActorCritic);

        let n_all = MAX_GPU_BATCH + 52;
        let (obs, mask) = sample_obs_masks(&data, n_all);

        for round in 0..2 {
            let cpu = crate::model::cpu_net_from_model(&net);
            let mut ref_lp = vec![0.0f32; n_all * NUM_ACTIONS];
            let mut ref_val = vec![Val5::ZERO; n_all];
            cpu.infer_batch_actor_seq(&obs, &mask, n_all, &mut ref_lp);
            cpu.infer_batch_critic_seq(&obs, n_all, &mut ref_val);

            // 1. Staged single-bucket replay on first 128 rows.
            {
                let (o, m) = server.stage_inputs_mut(128);
                o.copy_from_slice(&obs[..128 * OBS_DIM]);
                m.copy_from_slice(&mask[..128 * NUM_ACTIONS]);
            }
            let staged_lp = server.run_actor_staged(128);
            let lp_diff_128 = max_masked_lp_diff(
                staged_lp,
                &ref_lp[..128 * NUM_ACTIONS],
                &mask[..128 * NUM_ACTIONS],
            );
            server
                .stage_obs_mut(128)
                .copy_from_slice(&obs[..128 * OBS_DIM]);
            let staged_c_raw = server.run_critic_staged(128);
            let staged_c: Vec<Val5> = staged_c_raw
                .as_chunks::<5>()
                .0
                .iter()
                .map(|q| Val5::from_array(*q))
                .collect();
            let c_diff_128 = max_val5_diff(&staged_c, &ref_val[..128]);
            assert!(
                lp_diff_128 < 5.0e-3 && c_diff_128 < 5.0e-3,
                "round {round} staged 128 mismatch: lp={lp_diff_128}, val5={c_diff_128}"
            );

            // 2. Multi-chunk (> MAX_GPU_BATCH) chunked evaluation.
            let mut got_lp = vec![0.0f32; n_all * NUM_ACTIONS];
            let mut got_val = vec![Val5::ZERO; n_all];
            server.eval_actor_chunked(&obs, &mask, n_all, &mut got_lp);
            server.eval_critic_chunked(&obs, n_all, &mut got_val);
            let lp_diff = max_masked_lp_diff(&got_lp, &ref_lp, &mask);
            let c_diff = max_val5_diff(&got_val, &ref_val);
            assert!(
                lp_diff < 5.0e-3 && c_diff < 5.0e-3,
                "round {round} chunked mismatch: lp={lp_diff}, val5={c_diff}"
            );

            // 3. WaveBatch round-trip via TreeSearch.
            let st = ChallengeState::new(&data, 7 + round as u64);
            let mut tree =
                TreeSearch::new(&data, &st, pukey_engine::search::DEFAULT_SEARCH_SIMS, None);
            let mut batch = WaveBatch::new();
            tree.prepare_wave(&data, &mut batch);
            let mut w_crit = Vec::new();
            let mut w_act = Vec::new();
            server.eval_wave_batch(&batch, &mut w_crit, &mut w_act);
            assert_eq!(w_crit.len(), batch.critic_rows());
            assert_eq!(w_act.len(), batch.actor_rows() * NUM_ACTIONS);
            assert!(w_crit.iter().all(|v| v.is_finite()));
            assert!(w_act.iter().all(|v| v.is_finite()));

            if round == 0 {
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
                let c_logits = net.forward_critic_logits(&o_t);
                let c_loss = c_logits.square().mean(Kind::Float);
                critic_opt.backward_step(&c_loss, 5.0e-2, 1.0);
            }
        }
    }

    #[test]
    fn gpu_eval_server_matches_cpu_net_and_sees_inplace_updates() {
        run_gpu_eval_server_parity(crate::model::TEST_SMALL_ARCH);
    }

    #[test]
    fn gpu_eval_server_teacher_512_matches_cpu_net_and_sees_inplace_updates() {
        run_gpu_eval_server_parity(pukey_engine::ModelArch::DEFAULT);
    }

    #[test]
    fn gpu_eval_server_bf16_autocast_capture_and_replay_stays_fp32() {
        if !pukey_cuda::is_available() || !pukey_cuda::has_fused_kernels() {
            return;
        }
        tch::manual_seed(303);
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, pukey_engine::ModelArch::DEFAULT);

        const B: usize = 16;
        const N_TOTAL: usize = 2 * B;
        let (obs, mask) = sample_obs_masks(&data, N_TOTAL);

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
            let (lp_t, _, crit_t) = tch::no_grad(|| net.forward_all(&obs_t, &mask_t));
            ref_lp.push(Vec::<f32>::try_from(&lp_t.to_device(Device::Cpu).flatten(0, -1)).unwrap());
            ref_crit
                .push(Vec::<f32>::try_from(&crit_t.to_device(Device::Cpu).flatten(0, -1)).unwrap());
        }

        let _bf16 = pukey_cuda::AutocastBf16Guard::enter();
        let probe = Tensor::ones([2, 4], (Kind::Float, dev));
        assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);

        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::ActorCritic);
        assert_eq!(
            probe.matmul(&probe.tr()).kind(),
            Kind::BFloat16,
            "outer BF16 autocast must remain active after GpuEvalServer::capture"
        );

        let mut actor_runs = Vec::with_capacity(2);
        let mut critic_runs = Vec::with_capacity(2);
        for batch_idx in 0..2 {
            let off = batch_idx * B;
            let obs_batch = &obs[off * OBS_DIM..(off + B) * OBS_DIM];
            let mask_batch = &mask[off * NUM_ACTIONS..(off + B) * NUM_ACTIONS];

            {
                let (o, m) = server.stage_inputs_mut(B);
                o.copy_from_slice(obs_batch);
                m.copy_from_slice(mask_batch);
            }
            let actor_out = server.run_actor_staged(B).to_vec();
            assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);
            assert!(actor_out.iter().all(|v| v.is_finite()));
            let actor_lp_diff = max_masked_lp_diff(&actor_out, &ref_lp[batch_idx], mask_batch);
            assert!(
                actor_lp_diff < 1.0e-4,
                "batch {batch_idx} BF16-captured actor graph mismatch vs eager FP32: {actor_lp_diff}"
            );
            actor_runs.push(actor_out);

            server.stage_obs_mut(B).copy_from_slice(obs_batch);
            let critic_out = server.run_critic_staged(B).to_vec();
            assert_eq!(probe.matmul(&probe.tr()).kind(), Kind::BFloat16);
            assert!(critic_out.iter().all(|v| v.is_finite()));
            let critic_diff = max_f32_diff(&critic_out, &ref_crit[batch_idx]);
            assert!(
                critic_diff < 1.0e-4,
                "batch {batch_idx} BF16-captured critic graph mismatch vs eager FP32: {critic_diff}"
            );
            critic_runs.push(critic_out);
        }

        let actor_delta = max_f32_diff(&actor_runs[0], &actor_runs[1]);
        let critic_delta = max_f32_diff(&critic_runs[0], &critic_runs[1]);
        assert!(
            actor_delta > 1.0e-3 && critic_delta > 1.0e-3,
            "expected distinct replay outputs across batches: actor={actor_delta}, critic={critic_delta}"
        );
    }

    #[test]
    fn gpu_eval_server_ping_pong_matches_sync_wave_batch() {
        if !pukey_cuda::is_available() {
            return;
        }
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, pukey_engine::ModelArch::DEFAULT);
        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::ActorCritic);

        let (obs_a, mask_a) = sample_obs_masks(&data, 300);
        let (obs_b, mask_b) = sample_obs_masks(&data, 700);
        let (nc0, na0) = (257usize, 113usize);
        let (nc1, na1) = (615usize, 329usize);

        let mut ref_c0 = vec![Val5::ZERO; nc0];
        let mut ref_a0 = vec![0.0f32; na0 * NUM_ACTIONS];
        let mut ref_c1 = vec![Val5::ZERO; nc1];
        let mut ref_a1 = vec![0.0f32; na1 * NUM_ACTIONS];
        server.eval_critic_chunked(&obs_a, nc0, &mut ref_c0);
        server.eval_actor_chunked(&obs_a, &mask_a, na0, &mut ref_a0);
        server.eval_critic_chunked(&obs_b, nc1, &mut ref_c1);
        server.eval_actor_chunked(&obs_b, &mask_b, na1, &mut ref_a1);

        {
            let (co, ao, am) = server.stage_wave_slot_mut(0, nc0, na0);
            co.copy_from_slice(&obs_a[..nc0 * OBS_DIM]);
            ao.copy_from_slice(&obs_a[..na0 * OBS_DIM]);
            am.copy_from_slice(&mask_a[..na0 * NUM_ACTIONS]);
        }
        server.submit_wave_slot(0, nc0, na0);

        {
            let (co, ao, am) = server.stage_wave_slot_mut(1, nc1, na1);
            co.copy_from_slice(&obs_b[..nc1 * OBS_DIM]);
            ao.copy_from_slice(&obs_b[..na1 * OBS_DIM]);
            am.copy_from_slice(&mask_b[..na1 * NUM_ACTIONS]);
        }
        server.submit_wave_slot(1, nc1, na1);

        let mut got_c0 = Vec::new();
        let mut got_a0 = Vec::new();
        let mut got_c1 = Vec::new();
        let mut got_a1 = Vec::new();
        server.wait_wave_slot(0, &mut got_c0, &mut got_a0);
        server.wait_wave_slot(1, &mut got_c1, &mut got_a1);

        assert!(max_val5_diff(&got_c0, &ref_c0) < 1.0e-5);
        assert!(max_masked_lp_diff(&got_a0, &ref_a0, &mask_a[..na0 * NUM_ACTIONS]) < 1.0e-5);
        assert!(max_val5_diff(&got_c1, &ref_c1) < 1.0e-5);
        assert!(max_masked_lp_diff(&got_a1, &ref_a1, &mask_b[..na1 * NUM_ACTIONS]) < 1.0e-5);
    }

    #[test]
    fn gpu_eval_server_two_stream_sees_default_stream_weight_update() {
        if !pukey_cuda::is_available() {
            return;
        }
        tch::manual_seed(909);
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, pukey_engine::ModelArch::DEFAULT);
        let mut actor_opt = FlatAdamW::new(&net.actor_vs, 1.0e-4);
        let mut critic_opt = FlatAdamW::new(&net.critic_vs, 1.0e-4);
        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::ActorCritic);

        let (nc, na) = (192usize, 129usize);
        let (obs, mask) = sample_obs_masks(&data, nc);

        // Baseline outputs before the default-stream update.
        let mut pre_c = Vec::new();
        let mut pre_a = Vec::new();
        {
            let (co, ao, am) = server.stage_wave_slot_mut(0, nc, na);
            co.copy_from_slice(&obs[..nc * OBS_DIM]);
            ao.copy_from_slice(&obs[..na * OBS_DIM]);
            am.copy_from_slice(&mask[..na * NUM_ACTIONS]);
        }
        server.submit_wave_slot(0, nc, na);
        server.wait_wave_slot(0, &mut pre_c, &mut pre_a);

        // Unsynchronized default-stream FlatAdamW step on both actor and critic.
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
        let c_loss = net.forward_critic_logits(&o_t).square().mean(Kind::Float);
        critic_opt.backward_step(&c_loss, 5.0e-2, 1.0);

        // Immediately replay on the two pool streams without device_synchronize().
        let mut got_c = Vec::new();
        let mut got_a = Vec::new();
        {
            let (co, ao, am) = server.stage_wave_slot_mut(0, nc, na);
            co.copy_from_slice(&obs[..nc * OBS_DIM]);
            ao.copy_from_slice(&obs[..na * OBS_DIM]);
            am.copy_from_slice(&mask[..na * NUM_ACTIONS]);
        }
        server.submit_wave_slot(0, nc, na);
        server.wait_wave_slot(0, &mut got_c, &mut got_a);

        let cpu = crate::model::cpu_net_from_model(&net);
        let mut ref_c = vec![Val5::ZERO; nc];
        let mut ref_a = vec![0.0f32; na * NUM_ACTIONS];
        cpu.infer_batch_critic_seq(&obs[..nc * OBS_DIM], nc, &mut ref_c);
        cpu.infer_batch_actor_seq(
            &obs[..na * OBS_DIM],
            &mask[..na * NUM_ACTIONS],
            na,
            &mut ref_a,
        );

        let c_diff = max_val5_diff(&got_c, &ref_c);
        let a_diff = max_masked_lp_diff(&got_a, &ref_a, &mask[..na * NUM_ACTIONS]);
        assert!(
            c_diff < 5.0e-3 && a_diff < 5.0e-3,
            "two-stream post-update parity mismatch: val5={c_diff}, lp={a_diff}"
        );
        let c_delta = max_val5_diff(&got_c, &pre_c);
        let a_delta = max_masked_lp_diff(&got_a, &pre_a, &mask[..na * NUM_ACTIONS]);
        assert!(
            c_delta > 1.0e-3 && a_delta > 1.0e-3,
            "expected post-update output change: val5_delta={c_delta}, lp_delta={a_delta}"
        );
    }

    #[test]
    fn parity_helpers_reject_nan_in_tail_chunk_and_length_mismatch() {
        let n_all = MAX_GPU_BATCH + 52;
        let tail_row = MAX_GPU_BATCH;

        let lp_ref = vec![-1.0f32; n_all * NUM_ACTIONS];
        let mut mask = vec![false; n_all * NUM_ACTIONS];
        mask[tail_row * NUM_ACTIONS] = true;
        assert_eq!(max_masked_lp_diff(&lp_ref, &lp_ref, &mask), 0.0);

        let mut lp_nan = lp_ref.clone();
        lp_nan[tail_row * NUM_ACTIONS] = f32::NAN;
        assert!(std::panic::catch_unwind(|| max_masked_lp_diff(&lp_nan, &lp_ref, &mask)).is_err());
        assert!(std::panic::catch_unwind(|| max_masked_lp_diff(&lp_ref, &lp_nan, &mask)).is_err());
        assert!(
            std::panic::catch_unwind(|| max_masked_lp_diff(
                &lp_ref[..lp_ref.len() - 1],
                &lp_ref,
                &mask
            ))
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| max_masked_lp_diff(
                &lp_ref,
                &lp_ref,
                &mask[..mask.len() - 1]
            ))
            .is_err()
        );

        let val_ref = vec![
            Val5 {
                c: 0.5,
                n: 0.25,
                r: 0.3,
                w: 0.6,
                m: 1.5,
            };
            n_all
        ];
        assert_eq!(max_val5_diff(&val_ref, &val_ref), 0.0);
        for ch in 0..5 {
            let mut val_nan = val_ref.clone();
            match ch {
                0 => val_nan[tail_row].c = f32::NAN,
                1 => val_nan[tail_row].n = f32::NAN,
                2 => val_nan[tail_row].r = f32::NAN,
                3 => val_nan[tail_row].w = f32::NAN,
                _ => val_nan[tail_row].m = f32::NAN,
            }
            assert!(std::panic::catch_unwind(|| max_val5_diff(&val_nan, &val_ref)).is_err());
            assert!(std::panic::catch_unwind(|| max_val5_diff(&val_ref, &val_nan)).is_err());
        }
        assert!(
            std::panic::catch_unwind(|| max_val5_diff(&val_ref[..n_all - 1], &val_ref)).is_err()
        );

        let f_ref = vec![1.0f32; n_all];
        assert_eq!(max_f32_diff(&f_ref, &f_ref), 0.0);
        let mut f_nan = f_ref.clone();
        f_nan[tail_row] = f32::NAN;
        assert!(std::panic::catch_unwind(|| max_f32_diff(&f_nan, &f_ref)).is_err());
        assert!(std::panic::catch_unwind(|| max_f32_diff(&f_ref, &f_nan)).is_err());
        assert!(std::panic::catch_unwind(|| max_f32_diff(&f_ref[..n_all - 1], &f_ref)).is_err());
    }

    #[test]
    fn gpu_eval_server_overflow_preserves_other_async_slot() {
        if !pukey_cuda::is_available() {
            return;
        }
        let dev = Device::Cuda(0);
        let data = GameData::load_default().unwrap();
        let net = PolicyValueNet::new_with_arch(dev, pukey_engine::ModelArch::DEFAULT);
        let mut server = GpuEvalServer::capture(0, &net, CaptureMode::ActorCritic);

        let (nc0, na0) = (192usize, 129usize);
        let n_over = MAX_GPU_BATCH + 1;
        let (obs0, mask0) = sample_obs_masks(&data, nc0);
        let (obs_over, mask_over) = sample_obs_masks(&data, n_over);

        let mut ref_c0 = vec![Val5::ZERO; nc0];
        let mut ref_a0 = vec![0.0f32; na0 * NUM_ACTIONS];
        let mut ref_c_over = vec![Val5::ZERO; n_over];
        let mut ref_a_over = vec![0.0f32; n_over * NUM_ACTIONS];
        server.eval_critic_chunked(&obs0, nc0, &mut ref_c0);
        server.eval_actor_chunked(&obs0, &mask0, na0, &mut ref_a0);
        server.eval_critic_chunked(&obs_over, n_over, &mut ref_c_over);
        server.eval_actor_chunked(&obs_over, &mask_over, n_over, &mut ref_a_over);

        {
            let (co, ao, am) = server.stage_wave_slot_mut(0, nc0, na0);
            co.copy_from_slice(&obs0[..nc0 * OBS_DIM]);
            ao.copy_from_slice(&obs0[..na0 * OBS_DIM]);
            am.copy_from_slice(&mask0[..na0 * NUM_ACTIONS]);
        }
        server.submit_wave_slot(0, nc0, na0);

        let mut got_c_over = vec![Val5::ZERO; n_over];
        let mut got_a_over = vec![0.0f32; n_over * NUM_ACTIONS];
        server.eval_critic_chunked(&obs_over, n_over, &mut got_c_over);
        server.eval_actor_chunked(&obs_over, &mask_over, n_over, &mut got_a_over);

        let mut got_c0 = Vec::new();
        let mut got_a0 = Vec::new();
        server.wait_wave_slot(0, &mut got_c0, &mut got_a0);

        assert!(max_val5_diff(&got_c0, &ref_c0) < 1.0e-5);
        assert!(max_masked_lp_diff(&got_a0, &ref_a0, &mask0[..na0 * NUM_ACTIONS]) < 1.0e-5);
        assert!(max_val5_diff(&got_c_over, &ref_c_over) < 1.0e-5);
        assert!(max_masked_lp_diff(&got_a_over, &ref_a_over, &mask_over) < 1.0e-5);
    }
}
