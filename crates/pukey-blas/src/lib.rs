#[cfg(any(target_os = "macos", target_os = "linux"))]
mod cblas;
#[cfg(any(test, not(any(target_os = "macos", target_os = "linux"))))]
mod fallback;

#[inline]
fn dispatch_sgemm_nt_beta(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    cblas::sgemm_nt_beta(m, n, k, a, b, beta, c);
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fallback::sgemm_nt_beta(m, n, k, a, b, beta, c);
}

/// Computes row-major `C[m, n] = A[m, k] @ B[n, k]^T`.
#[inline]
pub fn sgemm_nt(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    dispatch_sgemm_nt_beta(m, n, k, a, b, 0.0, c);
}

/// Computes row-major `C[m, n] += A[m, k] @ B[n, k]^T`.
#[inline]
pub fn sgemm_nt_add(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    dispatch_sgemm_nt_beta(m, n, k, a, b, 1.0, c);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_sgemm_pair(
        run: impl Fn(usize, usize, usize, &[f32], &[f32], f32, &mut [f32]),
        label: &str,
    ) {
        for (m, n, k) in [
            (1, 1, 1),
            (3, 5, 7),
            (7, 13, 19),
            (64, 256, 512),
            (128, 512, 256),
        ] {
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
            run(m, n, k, &a, &b, 0.0, &mut c_zero);

            let mut c_add = init.clone();
            run(m, n, k, &a, &b, 1.0, &mut c_add);

            for i in 0..m {
                for j in 0..n {
                    let mut ref_val = 0.0f64;
                    for p in 0..k {
                        ref_val += (a[i * k + p] as f64) * (b[j * k + p] as f64);
                    }
                    let idx = i * n + j;
                    assert!(
                        (c_zero[idx] as f64 - ref_val).abs() < 1e-4,
                        "{label} beta=0 mismatch at ({i},{j}) for ({m},{n},{k}): got {} vs {ref_val}",
                        c_zero[idx]
                    );
                    assert!(
                        (c_add[idx] as f64 - (init[idx] as f64 + ref_val)).abs() < 1e-4,
                        "{label} beta=1 mismatch at ({i},{j}) for ({m},{n},{k})"
                    );
                }
            }
        }
    }

    #[test]
    fn sgemm_nt_and_add_match_reference() {
        verify_sgemm_pair(
            |m, n, k, a, b, beta, c| {
                if beta == 0.0 {
                    sgemm_nt(m, n, k, a, b, c);
                } else {
                    sgemm_nt_add(m, n, k, a, b, c);
                }
            },
            "dispatch",
        );
    }

    #[test]
    fn fallback_sgemm_nt_and_add_match_reference() {
        verify_sgemm_pair(fallback::sgemm_nt_beta, "fallback");
    }
}
