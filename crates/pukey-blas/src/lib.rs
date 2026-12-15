mod accelerate;

/// Computes row-major `C[m, n] = A[m, k] @ B[n, k]^T`.
#[inline]
pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    accelerate::sgemm_nt_beta(m, n, k, a, b, 0.0, c);
}

/// Computes row-major `C[m, n] += A[m, k] @ B[n, k]^T`.
#[inline]
pub fn sgemm_nt_add(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    accelerate::sgemm_nt_beta(m, n, k, a, b, 1.0, c);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_nt_and_add_match_reference() {
        for (m, n, k) in [(1, 1, 1), (7, 13, 19), (64, 256, 512), (128, 512, 256)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let b: Vec<f32> = (0..n * k)
                .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let init: Vec<f32> = (0..m * n)
                .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.05)
                .collect();

            let mut c_zero = vec![99.0f32; m * n];
            sgemm_nt(m, n, k, &a, &b, &mut c_zero);

            let mut c_add = init.clone();
            sgemm_nt_add(m, n, k, &a, &b, &mut c_add);

            for i in 0..m {
                for j in 0..n {
                    let mut ref_val = 0.0f64;
                    for p in 0..k {
                        ref_val += (a[i * k + p] as f64) * (b[j * k + p] as f64);
                    }
                    let idx = i * n + j;
                    assert!(
                        (c_zero[idx] as f64 - ref_val).abs() < 1e-4,
                        "sgemm_nt mismatch at ({i},{j}) for ({m},{n},{k}): got {} vs {ref_val}",
                        c_zero[idx]
                    );
                    assert!(
                        (c_add[idx] as f64 - (init[idx] as f64 + ref_val)).abs() < 1e-4,
                        "sgemm_nt_add mismatch at ({i},{j}) for ({m},{n},{k})"
                    );
                }
            }
        }
    }
}
