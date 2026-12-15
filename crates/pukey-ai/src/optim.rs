use tch::{Kind, Tensor, nn};

use crate::model::GROUP_DECAY;

/// Sync-free decoupled AdamW over a single contiguous flat parameter buffer per `VarStore`.
/// Replaces libtorch's per-parameter `nn::AdamW` (~9 kernels x N params) and `tch`'s host-syncing
/// `clip_grad_norm` (`f64::try_from`) with ~15 device kernels and zero CPU<->MPS syncs per step.
///
/// Must be constructed AFTER any `PolicyValueNet::load(...)` call, since `load` may replace
/// parameter tensor storage via `set_data` on dtype mismatch (same-dtype loads copy in-place).
/// Note: unused parameters with undefined grads receive zero gradients (and thus still apply
/// decoupled weight decay / moment decay, unlike PyTorch `AdamW`'s `grad=None` skip).
pub struct FlatAdamW {
    params: Vec<Tensor>,
    flat: Tensor,
    m: Tensor,
    v: Tensor,
    wd_mask: Tensor,
    t: i32,
    beta1: f64,
    beta2: f64,
    eps: f64,
    wd: f64,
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
        Self {
            params,
            flat,
            m,
            v,
            wd_mask,
            t: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1.0e-5,
            wd,
        }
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
}
