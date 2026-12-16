//! Softmax attention for one head, f32, blocks of query rows (memory O(t), no t x t matrix).
//! q (t, dk) pre-scaled, kt (dk, tp) transposed keys with row stride tp (>= t, multiple of 32, zero padded), v (t, dk).
//! Output row r goes to out[r * ostride .. + dk], optionally scaled by gate[r * gstride]. sc: scratch >= 6 * tp.
use crate::kernels::{isa, Isa};
use crate::ops::{exp_sub_sum, max_f32};

pub fn pad_t(t: usize) -> usize {
    t.div_ceil(32) * 32
}

pub fn attend_head(
    q: &[f32],
    kt: &[f32],
    tp: usize,
    v: &[f32],
    t: usize,
    dk: usize,
    sc: &mut [f32],
    out: &mut [f32],
    ostride: usize,
    gate: Option<(&[f32], usize)>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if dk % 32 == 0 {
            match isa() {
                Isa::Avx512Vnni if dk % 64 == 0 => unsafe { return x86::head512(q, kt, tp, v, t, dk, sc, out, ostride, gate) },
                Isa::Avx512Vnni | Isa::Avx2 | Isa::AvxVnni => unsafe { return x86::head256(q, kt, tp, v, t, dk, sc, out, ostride, gate) },
                _ => {}
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if dk % 16 == 0 && isa() != Isa::Scalar {
            unsafe { return arm::head(q, kt, tp, v, t, dk, sc, out, ostride, gate) }
        }
    }
    generic(q, kt, tp, v, t, dk, sc, out, ostride, gate)
}

#[inline(always)]
fn softmax_rows(sc: &mut [f32], tp: usize, t: usize, nr: usize) {
    for r in 0..nr {
        let sr = &mut sc[r * tp..r * tp + t];
        let m = max_f32(sr);
        let inv = 1.0 / exp_sub_sum(sr, m);
        for x in sr.iter_mut() {
            *x *= inv;
        }
    }
}

fn generic(
    q: &[f32],
    kt: &[f32],
    tp: usize,
    v: &[f32],
    t: usize,
    dk: usize,
    sc: &mut [f32],
    out: &mut [f32],
    ostride: usize,
    gate: Option<(&[f32], usize)>,
) {
    use crate::linear::fma;
    let mut r0 = 0;
    while r0 < t {
        let nr = (t - r0).min(4);
        for x in sc[..4 * tp].iter_mut() {
            *x = 0.0;
        }
        for j in 0..dk {
            let kr = &kt[j * tp..j * tp + t];
            for r in 0..nr {
                let qv = q[(r0 + r) * dk + j];
                let sr = &mut sc[r * tp..r * tp + t];
                for u in 0..t {
                    sr[u] = fma(qv, kr[u], sr[u]);
                }
            }
        }
        softmax_rows(sc, tp, t, nr);
        for r in 0..nr {
            let o = &mut out[(r0 + r) * ostride..(r0 + r) * ostride + dk];
            for x in o.iter_mut() {
                *x = 0.0;
            }
            for u in 0..t {
                let p = sc[r * tp + u];
                let vr = &v[u * dk..(u + 1) * dk];
                for jj in 0..dk {
                    o[jj] = fma(p, vr[jj], o[jj]);
                }
            }
            if let Some((g, gs)) = gate {
                let gv = g[(r0 + r) * gs];
                for x in o.iter_mut() {
                    *x *= gv;
                }
            }
        }
        r0 += nr;
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::softmax_rows;
    use std::arch::aarch64::*;

    /// The AVX2 head on NEON registers: 4 query rows x 16 keys, then 4 rows x 16 value columns, every sum in the order of the
    /// scalar loops.
    #[target_feature(enable = "neon")]
    pub unsafe fn head(
        q: &[f32],
        kt: &[f32],
        tp: usize,
        v: &[f32],
        t: usize,
        dk: usize,
        sc: &mut [f32],
        out: &mut [f32],
        ostride: usize,
        gate: Option<(&[f32], usize)>,
    ) {
        assert!(dk % 16 == 0 && tp % 16 == 0 && t <= tp && q.len() >= t * dk && v.len() >= t * dk);
        assert!(kt.len() >= dk * tp && sc.len() >= 4 * tp && (t == 0 || out.len() >= (t - 1) * ostride + dk));
        let zero = [[vdupq_n_f32(0.0); 4]; 4];
        let mut r0 = 0;
        while r0 < t {
            let nr = (t - r0).min(4);
            let qr: [*const f32; 4] = core::array::from_fn(|r| q.as_ptr().add((r0 + r.min(nr - 1)) * dk));
            let mut u0 = 0;
            while u0 < t {
                let mut acc = zero;
                for j in 0..dk {
                    let kp = kt.as_ptr().add(j * tp + u0);
                    let k = [vld1q_f32(kp), vld1q_f32(kp.add(4)), vld1q_f32(kp.add(8)), vld1q_f32(kp.add(12))];
                    for r in 0..4 {
                        let qv = *qr[r].add(j);
                        for c in 0..4 {
                            acc[r][c] = vfmaq_n_f32(acc[r][c], k[c], qv);
                        }
                    }
                }
                for r in 0..nr {
                    for c in 0..4 {
                        vst1q_f32(sc.as_mut_ptr().add(r * tp + u0 + 4 * c), acc[r][c]);
                    }
                }
                u0 += 16;
            }
            softmax_rows(sc, tp, t, nr);
            let pr: [*const f32; 4] = core::array::from_fn(|r| sc.as_ptr().add(r.min(nr - 1) * tp));
            for c0 in (0..dk).step_by(16) {
                let mut acc = zero;
                for u in 0..t {
                    let vp = v.as_ptr().add(u * dk + c0);
                    let vv = [vld1q_f32(vp), vld1q_f32(vp.add(4)), vld1q_f32(vp.add(8)), vld1q_f32(vp.add(12))];
                    for r in 0..4 {
                        let p = *pr[r].add(u);
                        for c in 0..4 {
                            acc[r][c] = vfmaq_n_f32(acc[r][c], vv[c], p);
                        }
                    }
                }
                for r in 0..nr {
                    let op = out.as_mut_ptr().add((r0 + r) * ostride + c0);
                    let gv = gate.map(|(g, gs)| g[(r0 + r) * gs]);
                    for c in 0..4 {
                        vst1q_f32(op.add(4 * c), gv.map_or(acc[r][c], |gv| vmulq_n_f32(acc[r][c], gv)));
                    }
                }
            }
            r0 += nr;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::softmax_rows;
    use crate::ops::x86::exp_fast_512;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn head256(
        q: &[f32],
        kt: &[f32],
        tp: usize,
        v: &[f32],
        t: usize,
        dk: usize,
        sc: &mut [f32],
        out: &mut [f32],
        ostride: usize,
        gate: Option<(&[f32], usize)>,
    ) {
        let mut r0 = 0;
        while r0 < t {
            let nr = (t - r0).min(4);
            let qr: [*const f32; 4] = core::array::from_fn(|r| q.as_ptr().add((r0 + r.min(nr - 1)) * dk));
            let mut u0 = 0;
            while u0 < t {
                let mut acc = [[_mm256_setzero_ps(); 2]; 4];
                for j in 0..dk {
                    let kp = kt.as_ptr().add(j * tp + u0);
                    let k0 = _mm256_loadu_ps(kp);
                    let k1 = _mm256_loadu_ps(kp.add(8));
                    for r in 0..4 {
                        let qb = _mm256_broadcast_ss(&*qr[r].add(j));
                        acc[r][0] = _mm256_fmadd_ps(qb, k0, acc[r][0]);
                        acc[r][1] = _mm256_fmadd_ps(qb, k1, acc[r][1]);
                    }
                }
                for r in 0..4 {
                    let sp = sc.as_mut_ptr().add(r * tp + u0);
                    _mm256_storeu_ps(sp, acc[r][0]);
                    _mm256_storeu_ps(sp.add(8), acc[r][1]);
                }
                u0 += 16;
            }
            softmax_rows(sc, tp, t, nr);
            let mut rr = 0;
            while rr < nr {
                let pr: [*const f32; 2] = core::array::from_fn(|r| sc.as_ptr().add((rr + r.min(nr - rr - 1)) * tp));
                let mut c0 = 0;
                while c0 < dk {
                    let mut acc = [[_mm256_setzero_ps(); 4]; 2];
                    for u in 0..t {
                        let vp = v.as_ptr().add(u * dk + c0);
                        let vv = [_mm256_loadu_ps(vp), _mm256_loadu_ps(vp.add(8)), _mm256_loadu_ps(vp.add(16)), _mm256_loadu_ps(vp.add(24))];
                        for r in 0..2 {
                            let pb = _mm256_broadcast_ss(&*pr[r].add(u));
                            for c in 0..4 {
                                acc[r][c] = _mm256_fmadd_ps(pb, vv[c], acc[r][c]);
                            }
                        }
                    }
                    for r in 0..2.min(nr - rr) {
                        let op = out.as_mut_ptr().add((r0 + rr + r) * ostride + c0);
                        if let Some((g, gs)) = gate {
                            let gv = _mm256_set1_ps(*g.get_unchecked((r0 + rr + r) * gs));
                            for c in 0..4 {
                                _mm256_storeu_ps(op.add(8 * c), _mm256_mul_ps(acc[r][c], gv));
                            }
                        } else {
                            for c in 0..4 {
                                _mm256_storeu_ps(op.add(8 * c), acc[r][c]);
                            }
                        }
                    }
                    c0 += 32;
                }
                rr += 2;
            }
            r0 += nr;
        }
    }

    #[inline(always)]
    unsafe fn softmax_row_512(sr: *mut f32, t: usize) {
        let mut m0 = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut m1 = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 32 <= t {
            m0 = _mm512_max_ps(m0, _mm512_loadu_ps(sr.add(i)));
            m1 = _mm512_max_ps(m1, _mm512_loadu_ps(sr.add(i + 16)));
            i += 32;
        }
        m0 = _mm512_max_ps(m0, m1);
        if i + 16 <= t {
            m0 = _mm512_max_ps(m0, _mm512_loadu_ps(sr.add(i)));
            i += 16;
        }
        let mut m = _mm512_reduce_max_ps(m0);
        while i < t {
            m = m.max(*sr.add(i));
            i += 1;
        }
        let mv = _mm512_set1_ps(m);
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= t {
            let e0 = exp_fast_512(_mm512_sub_ps(_mm512_loadu_ps(sr.add(i)), mv));
            let e1 = exp_fast_512(_mm512_sub_ps(_mm512_loadu_ps(sr.add(i + 16)), mv));
            _mm512_storeu_ps(sr.add(i), e0);
            _mm512_storeu_ps(sr.add(i + 16), e1);
            acc = _mm512_add_ps(_mm512_add_ps(acc, e0), e1);
            i += 32;
        }
        if i + 16 <= t {
            let e0 = exp_fast_512(_mm512_sub_ps(_mm512_loadu_ps(sr.add(i)), mv));
            _mm512_storeu_ps(sr.add(i), e0);
            acc = _mm512_add_ps(acc, e0);
            i += 16;
        }
        let mut buf = [0f32; 16];
        _mm512_storeu_ps(buf.as_mut_ptr(), acc);
        let mut s = 0f32;
        for a in buf {
            s += a;
        }
        while i < t {
            let e = crate::ops::exp_fast(*sr.add(i) - m);
            *sr.add(i) = e;
            s += e;
            i += 1;
        }
        let inv = 1.0 / s;
        let iv = _mm512_set1_ps(inv);
        let mut i = 0;
        while i + 32 <= t {
            _mm512_storeu_ps(sr.add(i), _mm512_mul_ps(_mm512_loadu_ps(sr.add(i)), iv));
            _mm512_storeu_ps(sr.add(i + 16), _mm512_mul_ps(_mm512_loadu_ps(sr.add(i + 16)), iv));
            i += 32;
        }
        if i + 16 <= t {
            _mm512_storeu_ps(sr.add(i), _mm512_mul_ps(_mm512_loadu_ps(sr.add(i)), iv));
            i += 16;
        }
        while i < t {
            *sr.add(i) *= inv;
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn head512(
        q: &[f32],
        kt: &[f32],
        tp: usize,
        v: &[f32],
        t: usize,
        dk: usize,
        sc: &mut [f32],
        out: &mut [f32],
        ostride: usize,
        gate: Option<(&[f32], usize)>,
    ) {
        // 6 query rows at a time: Q K^T uses 6x32 (12 ZMM acc), P V uses 6x64 (24 ZMM acc + 4 V = 28 ZMM, zero spills).
        let mut r0 = 0;
        while r0 < t {
            let nr = (t - r0).min(6);
            let qr: [*const f32; 6] = core::array::from_fn(|r| q.as_ptr().add((r0 + r.min(nr - 1)) * dk));
            let mut u0 = 0;
            while u0 < t {
                let mut acc = [[_mm512_setzero_ps(); 2]; 6];
                for j in 0..dk {
                    let kp = kt.as_ptr().add(j * tp + u0);
                    let k0 = _mm512_loadu_ps(kp);
                    let k1 = _mm512_loadu_ps(kp.add(16));
                    for r in 0..6 {
                        let qb = _mm512_set1_ps(*qr[r].add(j));
                        acc[r][0] = _mm512_fmadd_ps(qb, k0, acc[r][0]);
                        acc[r][1] = _mm512_fmadd_ps(qb, k1, acc[r][1]);
                    }
                }
                for r in 0..nr {
                    let sp = sc.as_mut_ptr().add(r * tp + u0);
                    _mm512_storeu_ps(sp, acc[r][0]);
                    _mm512_storeu_ps(sp.add(16), acc[r][1]);
                }
                u0 += 32;
            }
            for r in 0..nr {
                softmax_row_512(sc.as_mut_ptr().add(r * tp), t);
            }
            let pr: [*const f32; 6] = core::array::from_fn(|r| sc.as_ptr().add(r.min(nr - 1) * tp));
            let mut c0 = 0;
            while c0 < dk {
                let mut acc = [[_mm512_setzero_ps(); 4]; 6];
                for u in 0..t {
                    let vp = v.as_ptr().add(u * dk + c0);
                    let vv = [_mm512_loadu_ps(vp), _mm512_loadu_ps(vp.add(16)), _mm512_loadu_ps(vp.add(32)), _mm512_loadu_ps(vp.add(48))];
                    for r in 0..6 {
                        let pb = _mm512_set1_ps(*pr[r].add(u));
                        for c in 0..4 {
                            acc[r][c] = _mm512_fmadd_ps(pb, vv[c], acc[r][c]);
                        }
                    }
                }
                for r in 0..nr {
                    let op = out.as_mut_ptr().add((r0 + r) * ostride + c0);
                    if let Some((g, gs)) = gate {
                        let gv = _mm512_set1_ps(*g.get_unchecked((r0 + r) * gs));
                        for c in 0..4 {
                            _mm512_storeu_ps(op.add(16 * c), _mm512_mul_ps(acc[r][c], gv));
                        }
                    } else {
                        for c in 0..4 {
                            _mm512_storeu_ps(op.add(16 * c), acc[r][c]);
                        }
                    }
                }
                c0 += 64;
            }
            r0 += nr;
        }
    }
}
