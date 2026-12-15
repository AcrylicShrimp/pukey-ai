//! Isolated CBLAS FFI bridge for row-major FP32 `A @ B^T` GEMM.
//! Dispatches to `Accelerate.framework` (SME/AMX) on macOS and `libopenblas` (AVX2/AVX-512)
//! on Linux while keeping `pukey-ai` and `pukey-sim` under `unsafe_code = "forbid"`.

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod ffi {
    pub const CBLAS_ROW_MAJOR: i32 = 101;
    pub const CBLAS_NO_TRANS: i32 = 111;
    pub const CBLAS_TRANS: i32 = 112;

    #[allow(unsafe_code)]
    unsafe extern "C" {
        pub fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }
}

/// Computes row-major `C[m, n] = beta * C[m, n] + A[m, k] @ B[n, k]^T`.
#[inline]
pub fn sgemm_nt_beta(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], beta: f32, c: &mut [f32]) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        a.len() >= m.checked_mul(k).expect("a size overflow"),
        "sgemm_nt: a.len()={} < m*k={}",
        a.len(),
        m * k
    );
    assert!(
        b.len() >= n.checked_mul(k).expect("b size overflow"),
        "sgemm_nt: b.len()={} < n*k={}",
        b.len(),
        n * k
    );
    assert!(
        c.len() >= m.checked_mul(n).expect("c size overflow"),
        "sgemm_nt: c.len()={} < m*n={}",
        c.len(),
        m * n
    );
    if k == 0 {
        if beta == 0.0 {
            c[..m * n].fill(0.0);
        } else if beta != 1.0 {
            for v in &mut c[..m * n] {
                *v *= beta;
            }
        }
        return;
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        let mi = i32::try_from(m).expect("m fits i32");
        let ni = i32::try_from(n).expect("n fits i32");
        let ki = i32::try_from(k).expect("k fits i32");
        #[allow(unsafe_code)]
        // SAFETY: Slice lengths for `a` (`m*k`), `b` (`n*k`), and `c` (`m*n`) were verified above,
        // `c` is uniquely borrowed (`&mut [f32]`), and `m/n/k > 0` fit in `i32`.
        unsafe {
            ffi::cblas_sgemm(
                ffi::CBLAS_ROW_MAJOR,
                ffi::CBLAS_NO_TRANS,
                ffi::CBLAS_TRANS,
                mi,
                ni,
                ki,
                1.0,
                a.as_ptr(),
                ki,
                b.as_ptr(),
                ki,
                beta,
                c.as_mut_ptr(),
                ni,
            );
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                let b_row = &b[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc = a_row[p].mul_add(b_row[p], acc);
                }
                c_row[j] = if beta == 0.0 {
                    acc
                } else {
                    beta.mul_add(c_row[j], acc)
                };
            }
        }
    }
}
