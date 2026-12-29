use pukey_cuda::{CudaGraph, GraphPool, PinnedBoolBuf, PinnedF32Buf};
use pukey_engine::Val4;
use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::WaveBatch;
use pukey_sim::{NUM_ACTIONS, OBS_DIM};
use tch::{Device, Kind, Tensor};

use crate::model::PolicyValueNet;

const BUCKETS: [usize; 7] = [16, 64, 128, 256, 512, 1024, 2048];
pub const MAX_GPU_BATCH: usize = 2048;
pub const CRITIC_OUT_STRIDE: usize = 4;

/// Which CUDA Graph sets `GpuEvalServer::capture` should build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    ActorOnly,
    ActorCritic,
}

/// Zero-queue synchronous CUDA-Graph inference engine over bucketed batch sizes.
///
/// Must be constructed AFTER `FlatAdamW::new` (when training) so captured CUDA Graphs read the
/// in-place updated parameter buffer directly with zero re-capture across training steps.
pub struct GpuEvalServer {
    obs_gpu: Tensor,
    mask_gpu: Tensor,
    lp_gpu: Tensor,
    crit_gpu: Tensor,
    obs_pin: PinnedF32Buf,
    mask_pin: PinnedBoolBuf,
    lp_pin: PinnedF32Buf,
    crit_pin: PinnedF32Buf,
    actor_graphs: Vec<(usize, CudaGraph)>,
    critic_graphs: Vec<(usize, CudaGraph)>,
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
                        net.forward_actor_fused_into(
                            &obs_gpu.narrow(0, 0, bi),
                            &mask_gpu.narrow(0, 0, bi),
                            &lp_gpu.narrow(0, 0, bi),
                        );
                    });
                },
                || {
                    tch::no_grad(|| {
                        net.forward_actor_fused_into(
                            &obs_gpu.narrow(0, 0, bi),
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
                    pool,
                    2,
                    || {
                        tch::no_grad(|| {
                            net.forward_critic_fused_into(
                                &obs_gpu.narrow(0, 0, bi),
                                &crit_gpu.narrow(0, 0, bi),
                            );
                        });
                    },
                    || {
                        tch::no_grad(|| {
                            net.forward_critic_fused_into(
                                &obs_gpu.narrow(0, 0, bi),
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
            obs_gpu,
            mask_gpu,
            lp_gpu,
            crit_gpu,
            obs_pin: PinnedF32Buf::new(MAX_GPU_BATCH * OBS_DIM),
            mask_pin,
            lp_pin: PinnedF32Buf::new(MAX_GPU_BATCH * NUM_ACTIONS),
            crit_pin: PinnedF32Buf::new(MAX_GPU_BATCH * CRITIC_OUT_STRIDE),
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

    /// Synchronous zero-copy Actor replay over staged `obs`/`mask`, returning `rows * NUM_ACTIONS`
    /// log-probabilities in pinned host memory.
    pub fn run_actor_staged(&mut self, rows: usize) -> &[f32] {
        if rows == 0 {
            return &[];
        }
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        self.obs_pin
            .copy_to_tensor_async(&self.obs_gpu, rows * OBS_DIM);
        self.mask_pin
            .copy_to_tensor_async(&self.mask_gpu, rows * NUM_ACTIONS);
        let b_idx = Self::bucket_index(rows);
        self.actor_graphs[b_idx].1.replay();
        self.lp_pin
            .copy_from_tensor_sync(&self.lp_gpu, rows * NUM_ACTIONS);
        &self.lp_pin.as_slice()[..rows * NUM_ACTIONS]
    }

    /// Synchronous zero-copy Critic replay over staged `obs`, returning packed `[C, N, W, M]`
    /// quads (`rows * CRITIC_OUT_STRIDE` floats) in pinned host memory.
    pub fn run_critic_staged(&mut self, rows: usize) -> &[f32] {
        if rows == 0 {
            return &[];
        }
        assert!(rows <= MAX_GPU_BATCH, "rows {rows} > MAX_GPU_BATCH");
        assert!(
            !self.critic_graphs.is_empty(),
            "run_critic_staged requires CaptureMode::ActorCritic"
        );
        self.obs_pin
            .copy_to_tensor_async(&self.obs_gpu, rows * OBS_DIM);
        let b_idx = Self::bucket_index(rows);
        self.critic_graphs[b_idx].1.replay();
        self.crit_pin
            .copy_from_tensor_sync(&self.crit_gpu, rows * CRITIC_OUT_STRIDE);
        &self.crit_pin.as_slice()[..rows * CRITIC_OUT_STRIDE]
    }

    /// Evaluates arbitrarily many Critic rows in `<= MAX_GPU_BATCH` CUDA Graph chunks.
    pub fn eval_critic_chunked(&mut self, obs_flat: &[f32], rows: usize, out: &mut [Val4]) {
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
                out[off + i] = Val4 {
                    c: packed[base],
                    n: packed[base + 1],
                    w: packed[base + 2],
                    m: packed[base + 3],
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
        critic_out: &mut Vec<Val4>,
        actor_out: &mut Vec<f32>,
    ) {
        let nc = batch.critic_rows();
        let na = batch.actor_rows();
        critic_out.resize(nc, Val4::ZERO);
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
        critic_out: &mut Vec<Val4>,
        actor_out: &mut Vec<f32>,
    ) {
        match self {
            WaveEvaluator::Cpu(net) => {
                let nc = batch.critic_rows();
                let na = batch.actor_rows();
                critic_out.resize(nc, Val4::ZERO);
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

    fn max_val4_diff(a: &[Val4], b: &[Val4]) -> f32 {
        assert_eq!(a.len(), b.len(), "val4 slice length mismatch");
        let mut max_d = 0.0f32;
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                x.is_finite() && y.is_finite(),
                "non-finite Val4 at row {i}: x={x:?}, y={y:?}"
            );
            for d in [
                (x.c - y.c).abs(),
                (x.n - y.n).abs(),
                (x.w - y.w).abs(),
                (x.m - y.m).abs(),
            ] {
                assert!(d.is_finite(), "non-finite Val4 diff at row {i}: {d}");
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
            let mut ref_val = vec![Val4::ZERO; n_all];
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
            let staged_c: Vec<Val4> = staged_c_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|q| Val4 {
                    c: q[0],
                    n: q[1],
                    w: q[2],
                    m: q[3],
                })
                .collect();
            let c_diff_128 = max_val4_diff(&staged_c, &ref_val[..128]);
            assert!(
                lp_diff_128 < 5.0e-3 && c_diff_128 < 5.0e-3,
                "round {round} staged 128 mismatch: lp={lp_diff_128}, val4={c_diff_128}"
            );

            // 2. Multi-chunk (> MAX_GPU_BATCH) chunked evaluation.
            let mut got_lp = vec![0.0f32; n_all * NUM_ACTIONS];
            let mut got_val = vec![Val4::ZERO; n_all];
            server.eval_actor_chunked(&obs, &mask, n_all, &mut got_lp);
            server.eval_critic_chunked(&obs, n_all, &mut got_val);
            let lp_diff = max_masked_lp_diff(&got_lp, &ref_lp, &mask);
            let c_diff = max_val4_diff(&got_val, &ref_val);
            assert!(
                lp_diff < 5.0e-3 && c_diff < 5.0e-3,
                "round {round} chunked mismatch: lp={lp_diff}, val4={c_diff}"
            );

            // 3. WaveBatch round-trip via TreeSearch.
            let st = ChallengeState::new(&data, 7 + round as u64);
            let mut tree = TreeSearch::new(&data, &st, 4, None);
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
            Val4 {
                c: 0.5,
                n: 0.25,
                w: 0.6,
                m: 1.5,
            };
            n_all
        ];
        assert_eq!(max_val4_diff(&val_ref, &val_ref), 0.0);
        for ch in 0..4 {
            let mut val_nan = val_ref.clone();
            match ch {
                0 => val_nan[tail_row].c = f32::NAN,
                1 => val_nan[tail_row].n = f32::NAN,
                2 => val_nan[tail_row].w = f32::NAN,
                _ => val_nan[tail_row].m = f32::NAN,
            }
            assert!(std::panic::catch_unwind(|| max_val4_diff(&val_nan, &val_ref)).is_err());
            assert!(std::panic::catch_unwind(|| max_val4_diff(&val_ref, &val_nan)).is_err());
        }
        assert!(
            std::panic::catch_unwind(|| max_val4_diff(&val_ref[..n_all - 1], &val_ref)).is_err()
        );

        let f_ref = vec![1.0f32; n_all];
        assert_eq!(max_f32_diff(&f_ref, &f_ref), 0.0);
        let mut f_nan = f_ref.clone();
        f_nan[tail_row] = f32::NAN;
        assert!(std::panic::catch_unwind(|| max_f32_diff(&f_nan, &f_ref)).is_err());
        assert!(std::panic::catch_unwind(|| max_f32_diff(&f_ref, &f_nan)).is_err());
        assert!(std::panic::catch_unwind(|| max_f32_diff(&f_ref[..n_all - 1], &f_ref)).is_err());
    }
}
