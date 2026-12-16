//! Pure-Rust tiled FMA `A @ B^T` GEMM fallback for targets without an external CBLAS library
//! (such as Windows builds distributing a standalone zero-dependency DLL).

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

    let i_full = m / 4 * 4;
    let j_full = n / 4 * 4;

    for i in (0..i_full).step_by(4) {
        let a0 = &a[i * k..(i + 1) * k];
        let a1 = &a[(i + 1) * k..(i + 2) * k];
        let a2 = &a[(i + 2) * k..(i + 3) * k];
        let a3 = &a[(i + 3) * k..(i + 4) * k];

        for j in (0..j_full).step_by(4) {
            let b0 = &b[j * k..(j + 1) * k];
            let b1 = &b[(j + 1) * k..(j + 2) * k];
            let b2 = &b[(j + 2) * k..(j + 3) * k];
            let b3 = &b[(j + 3) * k..(j + 4) * k];

            let mut acc = [[0.0f32; 4]; 4];
            let k_full = k / 8 * 8;
            for p in (0..k_full).step_by(8) {
                for u in 0..8 {
                    let av = [a0[p + u], a1[p + u], a2[p + u], a3[p + u]];
                    let bv = [b0[p + u], b1[p + u], b2[p + u], b3[p + u]];
                    for r in 0..4 {
                        for col in 0..4 {
                            acc[r][col] = av[r].mul_add(bv[col], acc[r][col]);
                        }
                    }
                }
            }
            for p in k_full..k {
                let av = [a0[p], a1[p], a2[p], a3[p]];
                let bv = [b0[p], b1[p], b2[p], b3[p]];
                for r in 0..4 {
                    for col in 0..4 {
                        acc[r][col] = av[r].mul_add(bv[col], acc[r][col]);
                    }
                }
            }
            for r in 0..4 {
                let c_row = &mut c[(i + r) * n + j..(i + r) * n + j + 4];
                for col in 0..4 {
                    c_row[col] = if beta == 0.0 {
                        acc[r][col]
                    } else {
                        beta.mul_add(c_row[col], acc[r][col])
                    };
                }
            }
        }

        for j in j_full..n {
            let bj = &b[j * k..(j + 1) * k];
            let acc = dot4_vec(a0, a1, a2, a3, bj, k);
            for (r, &v) in acc.iter().enumerate() {
                let idx = (i + r) * n + j;
                c[idx] = if beta == 0.0 {
                    v
                } else {
                    beta.mul_add(c[idx], v)
                };
            }
        }
    }

    for i in i_full..m {
        let ai = &a[i * k..(i + 1) * k];
        for j in (0..j_full).step_by(4) {
            let b0 = &b[j * k..(j + 1) * k];
            let b1 = &b[(j + 1) * k..(j + 2) * k];
            let b2 = &b[(j + 2) * k..(j + 3) * k];
            let b3 = &b[(j + 3) * k..(j + 4) * k];
            let acc = dot4_vec(b0, b1, b2, b3, ai, k);
            let c_row = &mut c[i * n + j..i * n + j + 4];
            for col in 0..4 {
                c_row[col] = if beta == 0.0 {
                    acc[col]
                } else {
                    beta.mul_add(c_row[col], acc[col])
                };
            }
        }
        for j in j_full..n {
            let bj = &b[j * k..(j + 1) * k];
            let acc = dot1_vec(ai, bj, k);
            let idx = i * n + j;
            c[idx] = if beta == 0.0 {
                acc
            } else {
                beta.mul_add(c[idx], acc)
            };
        }
    }
}

#[inline]
fn dot4_vec(r0: &[f32], r1: &[f32], r2: &[f32], r3: &[f32], v: &[f32], k: usize) -> [f32; 4] {
    let mut s = [0.0f32; 4];
    for p in 0..k {
        let vp = v[p];
        s[0] = r0[p].mul_add(vp, s[0]);
        s[1] = r1[p].mul_add(vp, s[1]);
        s[2] = r2[p].mul_add(vp, s[2]);
        s[3] = r3[p].mul_add(vp, s[3]);
    }
    s
}

#[inline]
fn dot1_vec(a: &[f32], b: &[f32], k: usize) -> f32 {
    let k8 = k / 8 * 8;
    let mut acc = [0.0f32; 8];
    for p in (0..k8).step_by(8) {
        for u in 0..8 {
            acc[u] = a[p + u].mul_add(b[p + u], acc[u]);
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for p in k8..k {
        sum = a[p].mul_add(b[p], sum);
    }
    sum
}
