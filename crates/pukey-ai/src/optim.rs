use tch::{Kind, Tensor, nn};

use crate::model::GROUP_DECAY;

pub const DEFAULT_EMA_DECAY: f64 = 0.9995;

#[inline]
fn ema_alpha_for_step(step: i32, max_decay: f64) -> f64 {
    let t = step.max(1) as f64;
    let decay = max_decay.min((1.0 + t) / (10.0 + t));
    1.0 - decay
}

/// Snapshot of contiguous optimizer state buffers preserved across CUDA Graph capture warmup.
pub struct FlatAdamWSnapshot {
    flat: Tensor,
    m: Tensor,
    v: Tensor,
    ema: Tensor,
}

/// RAII guard that swaps online parameters with EMA shadow parameters in-place for evaluation
/// and checkpoint saving, restoring online weights on drop (including unwind).
pub struct EmaSwapGuard<'a> {
    actor: &'a mut FlatAdamW,
    critic: &'a mut FlatAdamW,
}

impl<'a> EmaSwapGuard<'a> {
    pub fn enter(actor: &'a mut FlatAdamW, critic: &'a mut FlatAdamW) -> Self {
        actor.swap_ema_inplace();
        critic.swap_ema_inplace();
        Self { actor, critic }
    }
}

impl Drop for EmaSwapGuard<'_> {
    fn drop(&mut self) {
        self.actor.swap_ema_inplace();
        self.critic.swap_ema_inplace();
    }
}

/// Sync-free decoupled AdamW over a single contiguous flat parameter buffer per `VarStore`.
/// Replaces libtorch's per-parameter `nn::AdamW` (~9 kernels x N params) and `tch`'s host-syncing
/// `clip_grad_norm` (`f64::try_from`) with ~15 device kernels and zero CPU<->GPU syncs per step.
/// Supports CUDA Graph capture via a 4-float device scalar buffer (`[step_scale, eps_scaled,
/// wd_scale, ema_alpha]`) fed by stream-ordered D2D copies from a pre-uploaded per-epoch schedule
/// tensor, keeping `f64`-exact bias correction and EMA updates across graph replays with zero
/// pinned host DMA races.
///
/// Must be constructed AFTER any `PolicyValueNet::load_from_path(...)` / `load(...)` call
/// so the flat parameter buffer mirrors the loaded weights.
/// Note: unused parameters with undefined grads receive zero gradients (and thus still apply
/// decoupled weight decay / moment decay, unlike PyTorch `AdamW`'s `grad=None` skip).
pub struct FlatAdamW {
    params: Vec<Tensor>,
    flat: Tensor,
    m: Tensor,
    v: Tensor,
    ema: Tensor,
    wd_mask: Tensor,
    step_params_gpu: Tensor,
    t: i32,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
    ema_decay: f64,
}

impl FlatAdamW {
    pub fn new(vs: &nn::VarStore, wd: f64) -> Self {
        let dev = vs.device();
        let vars = vs.variables_.lock().unwrap();
        let mut params: Vec<Tensor> = vars
            .trainable_variables
            .iter()
            .map(|v| v.tensor.shallow_clone())
            .collect();
        let flat_parts: Vec<Tensor> = params
            .iter()
            .map(|p| p.detach().flatten(0, -1).contiguous())
            .collect();
        let flat = Tensor::cat(&flat_parts, 0);

        let wd_parts: Vec<Tensor> = vars
            .trainable_variables
            .iter()
            .map(|v| {
                let val = if v.group == GROUP_DECAY { 1.0 } else { 0.0 };
                Tensor::full([v.tensor.numel() as i64], val, (Kind::Float, dev))
            })
            .collect();
        let wd_mask = Tensor::cat(&wd_parts, 0);
        drop(vars);

        tch::no_grad(|| {
            let mut off = 0i64;
            for p in &mut params {
                let n = p.numel() as i64;
                let view = flat.narrow(0, off, n).view(p.size().as_slice());
                p.set_data(&view);
                off += n;
            }
        });

        let m = flat.zeros_like();
        let v = flat.zeros_like();
        let ema = tch::no_grad(|| flat.copy());
        // Initialize `[step_scale=0, eps_scaled=1, wd_scale=0, ema_alpha=0]` so CUDA Graph warmup
        // with zero gradients evaluates `0.0 / 1.0 = 0.0` (never `0.0 / 0.0 = NaN`) and leaves
        // `ema` unchanged.
        let step_params_gpu = Tensor::from_slice(&[0.0f32, 1.0, 0.0, 0.0]).to_device(dev);
        Self {
            params,
            flat,
            m,
            v,
            ema,
            wd_mask,
            step_params_gpu,
            t: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-5,
            wd,
            ema_decay: DEFAULT_EMA_DECAY,
        }
    }

    /// Snapshots `(flat, m, v, ema)` on device before CUDA Graph warmup so capture leaves weights,
    /// optimizer moments, and EMA shadow weights strictly untouched while preserving captured GPU
    /// addresses.
    pub fn snapshot_state(&self) -> FlatAdamWSnapshot {
        tch::no_grad(|| FlatAdamWSnapshot {
            flat: self.flat.copy(),
            m: self.m.copy(),
            v: self.v.copy(),
            ema: self.ema.copy(),
        })
    }

    /// Restores `(flat, m, v, ema)` strictly in-place (preserving captured CUDA Graph buffer pointers).
    pub fn restore_state_inplace(&mut self, snap: &FlatAdamWSnapshot) {
        tch::no_grad(|| {
            self.flat.copy_(&snap.flat);
            self.m.copy_(&snap.m);
            self.v.copy_(&snap.v);
            self.ema.copy_(&snap.ema);
        });
    }

    /// Swaps online parameters and EMA shadow parameters strictly in-place so all `VarStore` views
    /// and captured CUDA Graph pointers remain valid.
    pub fn swap_ema_inplace(&mut self) {
        tch::no_grad(|| {
            let tmp = self.flat.copy();
            self.flat.copy_(&self.ema);
            self.ema.copy_(&tmp);
        });
    }

    /// Advances the host step counter across `lrs` in `f64` and uploads a contiguous `[N, 4]`
    /// device schedule tensor (`[step_scale, eps_scaled, wd_scale, ema_alpha]` per step).
    /// Pair with [`Self::load_scheduled_step`] before each `CudaGraph::replay()` for 100%
    /// stream-ordered, race-free scalar updates with zero host syncs inside the step loop.
    pub fn build_step_schedule(&mut self, lrs: &[f64]) -> Tensor {
        let mut host = Vec::with_capacity(lrs.len() * 4);
        for &lr in lrs {
            self.t += 1;
            let bc1 = 1.0 - self.beta1.powi(self.t);
            let bc2_sqrt = (1.0 - self.beta2.powi(self.t)).sqrt();
            host.push((-lr * bc2_sqrt / bc1) as f32);
            host.push((self.eps * bc2_sqrt) as f32);
            host.push((-lr * self.wd) as f32);
            host.push(ema_alpha_for_step(self.t, self.ema_decay) as f32);
        }
        Tensor::from_slice(&host)
            .view([lrs.len() as i64, 4])
            .to_device(self.flat.device())
    }

    /// Stream-ordered D2D copy of step `step_idx` from a schedule tensor into `step_params_gpu`.
    #[inline]
    pub fn load_scheduled_step(&self, sched: &Tensor, step_idx: usize) {
        tch::no_grad(|| {
            self.step_params_gpu
                .shallow_clone()
                .copy_(&sched.select(0, step_idx as i64));
        });
    }

    /// CUDA-Graph-capturable backward + decoupled AdamW step reading `[step_scale, eps_scaled, wd_scale]`
    /// exclusively from `self.step_params_gpu` (zero host scalars or host state mutations inside graph).
    pub fn backward_step_graphed(&self, loss: &Tensor, max_norm: f64) {
        let grads = Tensor::run_backward(&[loss], &self.params, false, false);
        let dev = self.flat.device();
        tch::no_grad(|| {
            let flat_grads: Vec<Tensor> = grads
                .iter()
                .zip(self.params.iter())
                .map(|(g, p)| {
                    if g.defined() {
                        g.flatten(0, -1)
                    } else {
                        Tensor::zeros([p.numel() as i64], (Kind::Float, dev))
                    }
                })
                .collect();
            let mut g = Tensor::cat(&flat_grads, 0);
            if max_norm > 0.0 {
                let coef = ((g.norm() + 1.0e-6).reciprocal() * max_norm).clamp_max(1.0);
                let _ = g.g_mul_(&coef);
            }
            let step_scale = self.step_params_gpu.narrow(0, 0, 1);
            let eps_scaled = self.step_params_gpu.narrow(0, 1, 1);
            let wd_scale = self.step_params_gpu.narrow(0, 2, 1);
            let ema_alpha = self.step_params_gpu.narrow(0, 3, 1);
            let mut flat = self.flat.shallow_clone();
            let mut m = self.m.shallow_clone();
            let mut v = self.v.shallow_clone();
            let mut ema = self.ema.shallow_clone();
            if self.wd > 0.0 {
                let decay_factor = &self.wd_mask * &wd_scale + 1.0;
                let _ = flat.g_mul_(&decay_factor);
            }
            let _ = m.lerp_(&g, 1.0 - self.beta1);
            let _ = v.lerp_(&g.square(), 1.0 - self.beta2);
            let denom = v.sqrt() + &eps_scaled;
            let step_num = &m * &step_scale;
            let _ = flat.addcdiv_(&step_num, &denom);
            let ema_delta = (&flat - &ema) * &ema_alpha;
            let _ = ema.g_add_(&ema_delta);
        });
    }

    /// Runs autograd backward directly into flat gradients, applies device-scalar L2 gradient
    /// clipping (zero host syncs), and executes one decoupled AdamW step in-place.
    pub fn backward_step(&mut self, loss: &Tensor, lr: f64, max_norm: f64) {
        let grads = Tensor::run_backward(&[loss], &self.params, false, false);
        let dev = self.flat.device();
        tch::no_grad(|| {
            let flat_grads: Vec<Tensor> = grads
                .iter()
                .zip(self.params.iter())
                .map(|(g, p)| {
                    if g.defined() {
                        g.flatten(0, -1)
                    } else {
                        Tensor::zeros([p.numel() as i64], (Kind::Float, dev))
                    }
                })
                .collect();
            let mut g = Tensor::cat(&flat_grads, 0);
            if max_norm > 0.0 {
                let coef = ((g.norm() + 1.0e-6).reciprocal() * max_norm).clamp_max(1.0);
                let _ = g.g_mul_(&coef);
            }
            self.t += 1;
            let bc1 = 1.0 - self.beta1.powi(self.t);
            let bc2_sqrt = (1.0 - self.beta2.powi(self.t)).sqrt();
            if self.wd > 0.0 {
                let decay_factor = &self.wd_mask * (-lr * self.wd) + 1.0;
                let _ = self.flat.g_mul_(&decay_factor);
            }
            let _ = self.m.lerp_(&g, 1.0 - self.beta1);
            let _ = self.v.lerp_(&g.square(), 1.0 - self.beta2);
            let denom = self.v.sqrt() + (self.eps * bc2_sqrt);
            let step_num = &self.m * (-lr * bc2_sqrt / bc1);
            let _ = self.flat.addcdiv_(&step_num, &denom);
            let ema_alpha = ema_alpha_for_step(self.t, self.ema_decay) as f32;
            let ema_delta = (&self.flat - &self.ema) * f64::from(ema_alpha);
            let _ = self.ema.g_add_(&ema_delta);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{GROUP_DECAY, GROUP_NO_DECAY};
    use tch::{Device, nn::OptimizerConfig};

    #[test]
    fn flat_adamw_matches_tch_adamw_and_clip_grad_norm() {
        for dev in [Device::Cpu, Device::Cuda(0), Device::Mps] {
            if matches!(dev, Device::Cuda(_)) && !tch::Cuda::is_available() {
                continue;
            }
            if dev == Device::Mps && !tch::utils::has_mps() {
                continue;
            }
            tch::manual_seed(42);
            let vs_ref = nn::VarStore::new(dev);
            let w_init = Tensor::randn([16, 8], (Kind::Float, Device::Cpu));
            let b_init = Tensor::randn([16], (Kind::Float, Device::Cpu));
            let w_ref =
                (vs_ref.root().set_group(GROUP_DECAY)).var_copy("w", &w_init.to_device(dev));
            let b_ref =
                (vs_ref.root().set_group(GROUP_NO_DECAY)).var_copy("b", &b_init.to_device(dev));
            let mut opt_ref = nn::AdamW {
                eps: 1.0e-5,
                wd: 1.0e-4,
                ..Default::default()
            }
            .build(&vs_ref, 3.0e-3)
            .unwrap();
            opt_ref.set_weight_decay_group(GROUP_DECAY, 1.0e-4);
            opt_ref.set_weight_decay_group(GROUP_NO_DECAY, 0.0);

            let vs_flat = nn::VarStore::new(dev);
            let w_flat =
                (vs_flat.root().set_group(GROUP_DECAY)).var_copy("w", &w_init.to_device(dev));
            let b_flat =
                (vs_flat.root().set_group(GROUP_NO_DECAY)).var_copy("b", &b_init.to_device(dev));
            let mut opt_flat = FlatAdamW::new(&vs_flat, 1.0e-4);

            for step in 0..5 {
                let x = Tensor::randn([32, 8], (Kind::Float, Device::Cpu)).to_device(dev);
                let y = Tensor::randn([32, 16], (Kind::Float, Device::Cpu)).to_device(dev);
                let lr = 3.0e-3 * (1.0 - 0.1 * (step as f64));
                opt_ref.set_lr_group(GROUP_DECAY, lr);
                opt_ref.set_lr_group(GROUP_NO_DECAY, lr);

                let loss_ref = (x.matmul(&w_ref.tr()) + &b_ref - &y)
                    .square()
                    .mean(Kind::Float)
                    * 10.0;
                opt_ref.zero_grad();
                loss_ref.backward();
                opt_ref.clip_grad_norm(0.5);
                opt_ref.step();

                let loss_flat = (x.matmul(&w_flat.tr()) + &b_flat - &y)
                    .square()
                    .mean(Kind::Float)
                    * 10.0;
                opt_flat.backward_step(&loss_flat, lr, 0.5);
            }

            let w_diff = (&w_ref - &w_flat)
                .abs()
                .max()
                .to_device(Device::Cpu)
                .double_value(&[]);
            let b_diff = (&b_ref - &b_flat)
                .abs()
                .max()
                .to_device(Device::Cpu)
                .double_value(&[]);
            assert!(
                w_diff < 1.0e-5 && b_diff < 1.0e-5,
                "FlatAdamW mismatch on {dev:?}: w_diff={w_diff}, b_diff={b_diff}"
            );
        }
    }

    #[test]
    fn flat_adamw_cuda_graph_matches_eager() {
        if !pukey_cuda::is_available() {
            return;
        }
        let dev = Device::Cuda(0);
        tch::manual_seed(77);
        let w_init = Tensor::randn([32, 16], (Kind::Float, Device::Cpu));
        let b_init = Tensor::randn([32], (Kind::Float, Device::Cpu));

        let vs_eager = nn::VarStore::new(dev);
        let w_eager =
            (vs_eager.root().set_group(GROUP_DECAY)).var_copy("w", &w_init.to_device(dev));
        let b_eager =
            (vs_eager.root().set_group(GROUP_NO_DECAY)).var_copy("b", &b_init.to_device(dev));
        let mut opt_eager = FlatAdamW::new(&vs_eager, 1.0e-4);

        let vs_graph = nn::VarStore::new(dev);
        let w_graph =
            (vs_graph.root().set_group(GROUP_DECAY)).var_copy("w", &w_init.to_device(dev));
        let b_graph =
            (vs_graph.root().set_group(GROUP_NO_DECAY)).var_copy("b", &b_init.to_device(dev));
        let mut opt_graph = FlatAdamW::new(&vs_graph, 1.0e-4);

        let static_x = Tensor::zeros([64, 16], (Kind::Float, dev));
        let static_y = Tensor::zeros([64, 32], (Kind::Float, dev));
        let snap = opt_graph.snapshot_state();
        let pool = pukey_cuda::GraphPool::new();
        let graph = pukey_cuda::CudaGraph::capture(
            0,
            pool,
            3,
            || {
                let loss = (static_x.matmul(&w_graph.tr()) + &b_graph - &static_y)
                    .square()
                    .mean(Kind::Float)
                    * 10.0;
                opt_graph.backward_step_graphed(&loss, 0.5);
            },
            || {
                let loss = (static_x.matmul(&w_graph.tr()) + &b_graph - &static_y)
                    .square()
                    .mean(Kind::Float)
                    * 10.0;
                opt_graph.backward_step_graphed(&loss, 0.5);
            },
        );
        // Verify warmup produced zero NaNs even before restore_state_inplace.
        assert!(
            !bool::try_from(opt_graph.flat.isnan().any()).unwrap(),
            "warmup poisoned flat params with NaN"
        );
        opt_graph.restore_state_inplace(&snap);

        // Pre-upload 40 steps onto GPU so the graph replay loop does ONLY D2D copies with zero
        // implicit host syncs (regression test for the pinned step-scalar DMA race).
        let n_steps = 40usize;
        let xs_gpu =
            Tensor::randn([n_steps as i64, 64, 16], (Kind::Float, Device::Cpu)).to_device(dev);
        let ys_gpu =
            Tensor::randn([n_steps as i64, 64, 32], (Kind::Float, Device::Cpu)).to_device(dev);
        let lrs: Vec<f64> = (0..n_steps)
            .map(|s| 3.0e-3 * (1.0 - 0.02 * (s as f64)))
            .collect();

        for (step, &lr) in lrs.iter().enumerate() {
            let x = xs_gpu.select(0, step as i64);
            let y = ys_gpu.select(0, step as i64);
            let loss_eager = (x.matmul(&w_eager.tr()) + &b_eager - &y)
                .square()
                .mean(Kind::Float)
                * 10.0;
            opt_eager.backward_step(&loss_eager, lr, 0.5);
        }

        let sched = opt_graph.build_step_schedule(&lrs);
        for step in 0..n_steps {
            tch::no_grad(|| {
                static_x
                    .shallow_clone()
                    .copy_(&xs_gpu.select(0, step as i64));
                static_y
                    .shallow_clone()
                    .copy_(&ys_gpu.select(0, step as i64));
            });
            opt_graph.load_scheduled_step(&sched, step);
            graph.replay();
        }
        let done_ev = pukey_cuda::CudaEvent::new(0);
        done_ev.record_current(0);
        done_ev.synchronize();

        let w_diff = (&w_eager - &w_graph)
            .abs()
            .max()
            .to_device(Device::Cpu)
            .double_value(&[]);
        let b_diff = (&b_eager - &b_graph)
            .abs()
            .max()
            .to_device(Device::Cpu)
            .double_value(&[]);
        let ema_diff = (&opt_eager.ema - &opt_graph.ema)
            .abs()
            .max()
            .to_device(Device::Cpu)
            .double_value(&[]);
        assert!(
            w_diff < 1.0e-4 && b_diff < 1.0e-4 && ema_diff < 1.0e-5,
            "FlatAdamW CUDA graph mismatch vs eager: w_diff={w_diff}, b_diff={b_diff}, ema_diff={ema_diff}"
        );
    }

    #[test]
    fn flat_adamw_ema_recurrence_snapshot_and_swap_guard() {
        tch::manual_seed(55);
        let vs_a = nn::VarStore::new(Device::Cpu);
        let w_a_init = Tensor::randn([8, 4], (Kind::Float, Device::Cpu));
        let w_a = (vs_a.root().set_group(GROUP_DECAY)).var_copy("w", &w_a_init);
        let mut opt_a = FlatAdamW::new(&vs_a, 1.0e-4);

        let vs_c = nn::VarStore::new(Device::Cpu);
        let w_c_init = Tensor::randn([4, 4], (Kind::Float, Device::Cpu));
        let w_c = (vs_c.root().set_group(GROUP_DECAY)).var_copy("w", &w_c_init);
        let mut opt_c = FlatAdamW::new(&vs_c, 1.0e-2);

        let mut ref_ema_a = opt_a.flat.copy();
        let mut ref_ema_c = opt_c.flat.copy();
        let x = Tensor::randn([16, 4], (Kind::Float, Device::Cpu));
        let ya = Tensor::randn([16, 8], (Kind::Float, Device::Cpu));
        let yc = Tensor::randn([16, 4], (Kind::Float, Device::Cpu));

        let mut snap_after_2 = None;
        let mut ema_after_2 = None;
        for step in 1..=5 {
            let loss_a = (x.matmul(&w_a.tr()) - &ya).square().mean(Kind::Float) * 5.0;
            opt_a.backward_step(&loss_a, 2.0e-2, 0.5);
            let alpha_a = ema_alpha_for_step(step, DEFAULT_EMA_DECAY) as f32;
            ref_ema_a = &ref_ema_a + (&opt_a.flat - &ref_ema_a) * f64::from(alpha_a);

            let loss_c = (x.matmul(&w_c.tr()) - &yc).square().mean(Kind::Float) * 5.0;
            opt_c.backward_step(&loss_c, 2.0e-2, 0.5);
            let alpha_c = ema_alpha_for_step(step, DEFAULT_EMA_DECAY) as f32;
            ref_ema_c = &ref_ema_c + (&opt_c.flat - &ref_ema_c) * f64::from(alpha_c);

            if step == 2 {
                snap_after_2 = Some(opt_a.snapshot_state());
                ema_after_2 = Some(opt_a.ema.copy());
            }
        }

        let err_a = (&opt_a.ema - &ref_ema_a).abs().max().double_value(&[]);
        let err_c = (&opt_c.ema - &ref_ema_c).abs().max().double_value(&[]);
        assert!(
            err_a < 1.0e-6 && err_c < 1.0e-6,
            "EMA err: {err_a}, {err_c}"
        );

        let ptr_a = opt_a.flat.data_ptr();
        let ptr_c = opt_c.flat.data_ptr();
        let online_a = opt_a.flat.copy();
        let online_c = opt_c.flat.copy();
        let ema_a = opt_a.ema.copy();
        let ema_c = opt_c.ema.copy();
        assert!((&online_a - &ema_a).abs().max().double_value(&[]) > 1.0e-4);

        {
            let _guard = EmaSwapGuard::enter(&mut opt_a, &mut opt_c);
            assert_eq!(_guard.actor.flat.data_ptr(), ptr_a);
            assert_eq!(_guard.critic.flat.data_ptr(), ptr_c);
            let view_diff_a = (&w_a.view([-1]) - &ema_a).abs().max().double_value(&[]);
            let view_diff_c = (&w_c.view([-1]) - &ema_c).abs().max().double_value(&[]);
            assert!(view_diff_a == 0.0 && view_diff_c == 0.0);
        }
        assert_eq!(opt_a.flat.data_ptr(), ptr_a);
        assert_eq!(opt_c.flat.data_ptr(), ptr_c);
        assert!((&opt_a.flat - &online_a).abs().max().double_value(&[]) == 0.0);
        assert!((&opt_c.flat - &online_c).abs().max().double_value(&[]) == 0.0);
        assert!((&w_a.view([-1]) - &online_a).abs().max().double_value(&[]) == 0.0);

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = EmaSwapGuard::enter(&mut opt_a, &mut opt_c);
            assert!((&w_a.view([-1]) - &ema_a).abs().max().double_value(&[]) == 0.0);
            panic!("unwind check");
        }));
        assert!(panicked.is_err());
        assert!((&opt_a.flat - &online_a).abs().max().double_value(&[]) == 0.0);
        assert!((&opt_c.flat - &online_c).abs().max().double_value(&[]) == 0.0);
        assert!((&opt_a.ema - &ema_a).abs().max().double_value(&[]) == 0.0);

        opt_a.restore_state_inplace(snap_after_2.as_ref().unwrap());
        assert_eq!(opt_a.flat.data_ptr(), ptr_a);
        assert!(
            (&opt_a.ema - ema_after_2.as_ref().unwrap())
                .abs()
                .max()
                .double_value(&[])
                == 0.0
        );
    }
}
