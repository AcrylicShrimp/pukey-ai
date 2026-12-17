mod bridge;

pub use bridge::{
    AutocastBf16Guard, CudaAutocastDisableGuard, CudaEvent, CudaGraph, CudaStream, GraphPool,
    PinnedBoolBuf, PinnedF32Buf, device_synchronize, enable_tf32, fused_actor_heads_lsm,
    fused_attn7, fused_build_tokens, fused_critic_pack, fused_entity_pool_cat, fused_moe_gate_silu,
    fused_residual_mask, has_fused_kernels, is_available,
};

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind, Tensor};

    #[test]
    fn cuda_graph_capture_replay_and_pinned_roundtrip() {
        if !is_available() {
            return;
        }
        enable_tf32();
        let dev = Device::Cuda(0);
        let pool = GraphPool::new();

        let static_in = Tensor::zeros([16, 8], (Kind::Float, dev));
        let w = Tensor::randn([8, 4], (Kind::Float, dev));
        let static_out = Tensor::zeros([16, 4], (Kind::Float, dev));

        let g = CudaGraph::capture(
            0,
            pool,
            3,
            || {
                let y = static_in.matmul(&w);
                static_out.shallow_clone().copy_(&y);
            },
            || {
                let y = static_in.matmul(&w);
                static_out.shallow_clone().copy_(&y);
            },
        );

        let mut host_in = PinnedF32Buf::new(16 * 8);
        for (i, v) in host_in.as_mut_slice().iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin();
        }
        let mut host_out = PinnedF32Buf::new(16 * 4);
        let ev = CudaEvent::new(0);

        host_in.copy_to_tensor_async(&static_in, 16 * 8);
        g.replay();
        host_out.copy_from_tensor_async(&static_out, 16 * 4);
        ev.record_current(0);
        ev.synchronize();

        let expected = Tensor::from_slice(host_in.as_slice())
            .view([16, 8])
            .to_device(dev)
            .matmul(&w)
            .to_device(Device::Cpu);
        let exp_vec = Vec::<f32>::try_from(&expected.flatten(0, -1)).unwrap();
        let max_diff = host_out
            .as_slice()
            .iter()
            .zip(exp_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1.0e-3,
            "CUDA Graph output mismatch: max_diff={max_diff}"
        );
    }
}
