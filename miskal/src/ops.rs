//! Elementwise / row ops (f32). Reference versions; hot ones get SIMD variants in kernels.rs.

pub const EPS: f32 = 1e-6;

use crate::linear::fma;

/// exp(x), Cephes-style: x = k ln2 + r, |r| <= ln2/2, degree-6 polynomial; ~1e-7 relative error, branch-free so loops vectorize.
#[inline(always)]
pub fn exp_fast(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let kf = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = fma(kf, 2.121_944_4e-4, fma(kf, -0.693_359_4, x));
    let mut p = 1.987_569_1e-4f32;
    p = fma(p, r, 1.398_199_9e-3);
    p = fma(p, r, 8.333_452e-3);
    p = fma(p, r, 4.166_579_6e-2);
    p = fma(p, r, 1.666_666_5e-1);
    p = fma(p, r, 5.000_000_1e-1);
    let y = fma(p, r * r, r + 1.0);
    y * f32::from_bits(((kf as i32 + 127) << 23) as u32)
}

/// tanh(x), Eigen's float rational approximation (clamped to +-7.9, identity below 4e-4); a few ulp, branch-free.
#[inline(always)]
pub fn tanh_fast(x: f32) -> f32 {
    let xc = x.clamp(-7.905_311, 7.905_311);
    let x2 = xc * xc;
    let mut p = fma(x2, -2.760_768_5e-16, 2.000_187_9e-13);
    p = fma(x2, p, -8.604_671_5e-11);
    p = fma(x2, p, 5.122_297e-8);
    p = fma(x2, p, 1.485_722_4e-5);
    p = fma(x2, p, 6.372_619_3e-4);
    p = fma(x2, p, 4.893_524_6e-3);
    p *= xc;
    let mut q = fma(x2, 1.198_258_4e-6, 1.185_347_1e-4);
    q = fma(x2, q, 2.268_434_6e-3);
    q = fma(x2, q, 4.893_525_2e-3);
    let r = p / q;
    if x.abs() < 4e-4 {
        x
    } else {
        r
    }
}

/// out = tanh(a + b)
pub fn add_tanh(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = tanh_fast(x + y);
    }
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp_fast(-x))
}

/// max over a slice with lane accumulators (vectorizes)
#[inline(always)]
pub fn max_f32(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() >= 16 {
        return unsafe { x86::max_f32_512(x) };
    }
    let mut m = [f32::NEG_INFINITY; 16];
    let mut i = 0;
    while i + 16 <= x.len() {
        for j in 0..16 {
            m[j] = if x[i + j] > m[j] { x[i + j] } else { m[j] };
        }
        i += 16;
    }
    let mut r = f32::NEG_INFINITY;
    for v in m {
        r = r.max(v);
    }
    for &v in &x[i..] {
        r = r.max(v);
    }
    r
}

/// x <- exp(x - m), returns the sum (lane accumulators)
#[inline(always)]
pub fn exp_sub_sum(x: &mut [f32], m: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() >= 16 {
        return unsafe { x86::exp_sub_sum_512(x, m) };
    }
    let mut acc = [0f32; 16];
    let mut i = 0;
    while i + 16 <= x.len() {
        for j in 0..16 {
            let e = exp_fast(x[i + j] - m);
            x[i + j] = e;
            acc[j] += e;
        }
        i += 16;
    }
    let mut s = 0f32;
    for a in acc {
        s += a;
    }
    while i < x.len() {
        let e = exp_fast(x[i] - m);
        x[i] = e;
        s += e;
        i += 1;
    }
    s
}

/// RMSNorm over one row: y = x / sqrt(mean(x^2) + eps) * w
#[inline]
pub fn rmsnorm(x: &[f32], w: Option<&[f32]>, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() >= 16 {
        unsafe { x86::rmsnorm_512(x, w, y) };
        return;
    }
    let mut ss = 0f32;
    let mut acc = [0f32; 8];
    let n = x.len();
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            acc[j] += x[i + j] * x[i + j];
        }
        i += 8;
    }
    for a in acc {
        ss += a;
    }
    while i < n {
        ss += x[i] * x[i];
        i += 1;
    }
    let r = 1.0 / (ss / n as f32 + EPS).sqrt();
    match w {
        Some(w) => {
            for j in 0..n {
                y[j] = x[j] * r * w[j];
            }
        }
        None => {
            for j in 0..n {
                y[j] = x[j] * r;
            }
        }
    }
}

/// Row-wise RMSNorm with optional FiLM (y = norm(x) * s + b).
pub fn norm_rows(x: &[f32], t: usize, d: usize, w: Option<&[f32]>, film: Option<(&[f32], &[f32])>, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && d % 16 == 0 {
        unsafe { x86::norm_rows_512(x, t, d, w, film, y) };
        return;
    }
    for ti in 0..t {
        let yr = &mut y[ti * d..(ti + 1) * d];
        rmsnorm(&x[ti * d..(ti + 1) * d], w, yr);
        if let Some((s, b)) = film {
            for j in 0..d {
                yr[j] = yr[j] * s[j] + b[j];
            }
        }
    }
}

#[inline]
pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && y.len() >= 16 {
        unsafe { x86::axpy_512(a, x, y) };
        return;
    }
    if a == 1.0 {
        for (yv, xv) in y.iter_mut().zip(x) {
            *yv += *xv;
        }
    } else {
        for (yv, xv) in y.iter_mut().zip(x) {
            *yv += a * *xv;
        }
    }
}

#[inline]
pub fn swiglu(a: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && out.len() >= 16 {
        unsafe { x86::swiglu_512(a, b, out) };
        return;
    }
    for j in 0..out.len() {
        out[j] = silu(a[j]) * b[j];
    }
}

/// SwiGLU returning absmax of out (for fused activation + quantize).
#[inline]
pub fn swiglu_amax(a: &[f32], b: &[f32], out: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && out.len() >= 16 {
        return unsafe { x86::swiglu_amax_512(a, b, out) };
    }
    let mut amax = 0f32;
    for j in 0..out.len() {
        let v = silu(a[j]) * b[j];
        out[j] = v;
        amax = amax.max(v.abs());
    }
    amax
}

/// Fused RMSNorm + SiLU returning absmax of y.
#[inline]
pub fn rmsnorm_silu_amax(x: &[f32], w: &[f32], y: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() % 16 == 0 {
        return unsafe { x86::rmsnorm_silu_amax_512(x, w, y) };
    }
    rmsnorm_silu(x, w, y);
    y.iter().fold(0f32, |m, &v| m.max(v.abs()))
}

/// Fused single-row RMSNorm (+ optional FiLM) returning absmax of y.
#[inline]
pub fn norm_row_amax(x: &[f32], w: Option<&[f32]>, film: Option<(&[f32], &[f32])>, y: &mut [f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() % 16 == 0 {
        return unsafe { x86::norm_row_amax_512(x, w, film, y) };
    }
    rmsnorm(x, w, y);
    if let Some((s, b)) = film {
        for j in 0..y.len() {
            y[j] = y[j] * s[j] + b[j];
        }
    }
    y.iter().fold(0f32, |m, &v| m.max(v.abs()))
}

/// GLU: out[j] = a[j] * sigmoid(b[j])
#[inline]
pub fn glu(a: &[f32], b: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && out.len() >= 16 {
        unsafe { x86::glu_512(a, b, out) };
        return;
    }
    for j in 0..out.len() {
        out[j] = a[j] * sigmoid(b[j]);
    }
}

/// Fused RMSNorm + SiLU over one row: y = silu(rmsnorm(x, w))
#[inline]
pub fn rmsnorm_silu(x: &[f32], w: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() % 16 == 0 {
        unsafe { x86::rmsnorm_silu_512(x, w, y) };
        return;
    }
    rmsnorm(x, Some(w), y);
    for v in y.iter_mut() {
        *v = silu(*v);
    }
}

/// Depthwise 1D conv over time range [t_lo..t_hi) with transposed weights dw_t[j * d + c], bit-identical accumulation order.
pub fn dw_conv1d_range(g: &[f32], dw_t: &[f32], dwb: &[f32], t_total: usize, t_lo: usize, t_hi: usize, d: usize, k: usize, padl: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && d % 64 == 0 {
        unsafe { x86::dw_conv1d_512(g, dw_t, dwb, t_total, t_lo, t_hi, d, k, padl, out) };
        return;
    }
    for ti in t_lo..t_hi {
        let o = &mut out[(ti - t_lo) * d..(ti - t_lo + 1) * d];
        o.copy_from_slice(dwb);
        let j0 = padl.saturating_sub(ti);
        let j1 = k.min(t_total + padl - ti);
        for j in j0..j1 {
            let src = ti + j - padl;
            let gr = &g[src * d..(src + 1) * d];
            let wr = &dw_t[j * d..(j + 1) * d];
            for c in 0..d {
                o[c] += wr[c] * gr[c];
            }
        }
    }
}

/// Depthwise 1D conv over time with transposed weights dw_t[j * d + c], bit-identical accumulation order over j = 0..k.
pub fn dw_conv1d(g: &[f32], dw_t: &[f32], dwb: &[f32], t: usize, d: usize, k: usize, padl: usize, out: &mut [f32]) {
    dw_conv1d_range(g, dw_t, dwb, t, 0, t, d, k, padl, out);
}

pub fn softmax(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() >= 16 {
        unsafe { x86::softmax_512(x) };
        return;
    }
    let m = max_f32(x);
    let s = exp_sub_sum(x, m);
    let inv = 1.0 / s;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn log_normalizer(x: &[f32]) -> f32 {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f64;
    for v in x.iter() {
        s += ((*v - m) as f64).exp();
    }
    m + s.ln() as f32
}

pub fn log_softmax(x: &mut [f32]) {
    let l = log_normalizer(x);
    for v in x.iter_mut() {
        *v -= l;
    }
}

/// first index of the maximum (torch.argmax tie rule)
pub fn argmax(x: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] > x[b] {
            b = i;
        }
    }
    b
}

/// RoPE tables (half-split rotation), same f32 maths as diffctc_v1.layers.rope_tables / apply_rope.
pub struct Rope {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rope {
    pub fn new(t: usize, head_dim: usize, theta: f32) -> Rope {
        let half = head_dim / 2;
        let inv: Vec<f32> = (0..half).map(|i| 1.0f32 / theta.powf((2 * i) as f32 / head_dim as f32)).collect();
        let mut cos = vec![0f32; t * half];
        let mut sin = vec![0f32; t * half];
        for p in 0..t {
            for i in 0..half {
                let a = p as f32 * inv[i];
                cos[p * half + i] = a.cos();
                sin[p * half + i] = a.sin();
            }
        }
        Rope { half, cos, sin }
    }

    #[inline]
    pub fn apply(&self, x: &mut [f32], pos: usize) {
        let h = self.half;
        let (c, s) = (&self.cos[pos * h..(pos + 1) * h], &self.sin[pos * h..(pos + 1) * h]);
        for i in 0..h {
            let (x1, x2) = (x[i], x[i + h]);
            x[i] = x1 * c[i] - x2 * s[i];
            x[i + h] = x1 * s[i] + x2 * c[i];
        }
    }

    #[inline]
    pub fn cos_sin(&self, pos: usize) -> (&[f32], &[f32]) {
        let h = self.half;
        (&self.cos[pos * h..(pos + 1) * h], &self.sin[pos * h..(pos + 1) * h])
    }
}

pub fn sigmoid_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() >= 16 {
        unsafe { x86::sigmoid_inplace_512(x) };
        return;
    }
    for v in x.iter_mut() {
        *v = sigmoid(*v);
    }
}

pub fn relu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && x.len() >= 16 {
        unsafe { x86::relu_inplace_512(x) };
        return;
    }
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

/// Stem layer 1: 3x3 s2 conv (1 -> 128) + ReLU, c == 128 kept in 8 ZMM registers across all 9 taps.
#[cfg(target_arch = "x86_64")]
pub fn stem_conv1_c128(mel: &[f32], t_mel: usize, nm: usize, lo1: usize, hi1: usize, f1: usize, w: &[f32], b: &[f32], out: &mut [f32]) -> bool {
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni {
        unsafe { x86::stem_conv1_c128_512(mel, t_mel, nm, lo1, hi1, f1, w, b, out) };
        return true;
    }
    false
}

/// Stem depthwise 3x3 s2 conv (c == 128), kept in 8 ZMM registers across all 9 taps.
#[cfg(target_arch = "x86_64")]
pub fn stem_dw_c128(cur: &[f32], cur_lo: usize, fin: usize, lo: usize, hi: usize, fo_n: usize, w: &[f32], b: &[f32], out: &mut [f32]) -> bool {
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni {
        unsafe { x86::stem_dw_c128_512(cur, cur_lo, fin, lo, hi, fo_n, w, b, out) };
        return true;
    }
    false
}

/// Fused Q/K RMSNorm + RoPE + scale + transposed K (head-major, 8x8 SIMD transpose) + V copy for dk == 64.
/// Tokens [ta, tb) of t: qkv holds their rows (row 0 = token ta); q / v / k^T are written at the tokens' global positions.
/// The k^T padding [t, tp) is zeroed by the call that ends at t.
pub fn prep_qkv_dk64(
    qkv: &[f32],
    ta: usize,
    tb: usize,
    t: usize,
    nh: usize,
    qn: &[f32],
    kn: &[f32],
    rope: &Rope,
    scale: f32,
    tp: usize,
    q_out: &mut [f32],
    kt_out: &mut [f32],
    v_out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni {
        unsafe { x86::prep_qkv_dk64_512(qkv, ta, tb, t, nh, qn, kn, rope, scale, tp, q_out, kt_out, v_out) };
        return;
    }
    let d = nh * 64;
    let mut kr = [0f32; 64];
    if tb == t {
        for hh in 0..nh {
            for j in 0..64 {
                let base = (hh * 64 + j) * tp;
                for u in t..tp {
                    kt_out[base + u] = 0.0;
                }
            }
        }
    }
    for ti in ta..tb {
        let row = &qkv[(ti - ta) * 3 * d..(ti - ta + 1) * 3 * d];
        for hh in 0..nh {
            let dst = (hh * t + ti) * 64;
            let qd = &mut q_out[dst..dst + 64];
            rmsnorm(&row[hh * 64..(hh + 1) * 64], Some(qn), qd);
            rope.apply(qd, ti);
            for x in qd.iter_mut() {
                *x *= scale;
            }
            rmsnorm(&row[d + hh * 64..d + (hh + 1) * 64], Some(kn), &mut kr);
            rope.apply(&mut kr, ti);
            for j in 0..64 {
                kt_out[(hh * 64 + j) * tp + ti] = kr[j];
            }
            v_out[dst..dst + 64].copy_from_slice(&row[2 * d + hh * 64..2 * d + (hh + 1) * 64]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::{exp_fast, EPS};
    use std::arch::x86_64::*;

    /// Bit-identical AVX-512 version of ops::exp_fast (uses vscalefps for 2^kf).
    #[inline(always)]
    pub unsafe fn exp_fast_512(x: __m512) -> __m512 {
        let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
        let kf = _mm512_roundscale_ps(
            _mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)), _mm512_set1_ps(0.5)),
            _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC,
        );
        let r = _mm512_fmadd_ps(
            kf,
            _mm512_set1_ps(2.121_944_4e-4),
            _mm512_fmadd_ps(kf, _mm512_set1_ps(-0.693_359_4), x),
        );
        let mut p = _mm512_set1_ps(1.987_569_1e-4);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.398_199_9e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_452e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166_579_6e-2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666_666_5e-1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.000_000_1e-1));
        let y = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0)));
        _mm512_scalef_ps(y, kf)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn max_f32_512(x: &[f32]) -> f32 {
        let n = x.len();
        let mut m0 = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut m1 = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i + 32 <= n {
            m0 = _mm512_max_ps(m0, _mm512_loadu_ps(x.as_ptr().add(i)));
            m1 = _mm512_max_ps(m1, _mm512_loadu_ps(x.as_ptr().add(i + 16)));
            i += 32;
        }
        m0 = _mm512_max_ps(m0, m1);
        if i + 16 <= n {
            m0 = _mm512_max_ps(m0, _mm512_loadu_ps(x.as_ptr().add(i)));
            i += 16;
        }
        let mut r = _mm512_reduce_max_ps(m0);
        while i < n {
            r = r.max(*x.get_unchecked(i));
            i += 1;
        }
        r
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn exp_sub_sum_512(x: &mut [f32], m: f32) -> f32 {
        let n = x.len();
        let mv = _mm512_set1_ps(m);
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let e0 = exp_fast_512(_mm512_sub_ps(_mm512_loadu_ps(x.as_ptr().add(i)), mv));
            let e1 = exp_fast_512(_mm512_sub_ps(_mm512_loadu_ps(x.as_ptr().add(i + 16)), mv));
            _mm512_storeu_ps(x.as_mut_ptr().add(i), e0);
            _mm512_storeu_ps(x.as_mut_ptr().add(i + 16), e1);
            acc = _mm512_add_ps(_mm512_add_ps(acc, e0), e1);
            i += 32;
        }
        if i + 16 <= n {
            let e0 = exp_fast_512(_mm512_sub_ps(_mm512_loadu_ps(x.as_ptr().add(i)), mv));
            _mm512_storeu_ps(x.as_mut_ptr().add(i), e0);
            acc = _mm512_add_ps(acc, e0);
            i += 16;
        }
        let mut buf = [0f32; 16];
        _mm512_storeu_ps(buf.as_mut_ptr(), acc);
        let mut s = 0f32;
        for a in buf {
            s += a;
        }
        while i < n {
            let e = exp_fast(*x.get_unchecked(i) - m);
            *x.get_unchecked_mut(i) = e;
            s += e;
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn softmax_512(x: &mut [f32]) {
        let m = max_f32_512(x);
        let inv = 1.0 / exp_sub_sum_512(x, m);
        let iv = _mm512_set1_ps(inv);
        let n = x.len();
        let mut i = 0;
        while i + 32 <= n {
            _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), iv));
            _mm512_storeu_ps(x.as_mut_ptr().add(i + 16), _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i + 16)), iv));
            i += 32;
        }
        if i + 16 <= n {
            _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), iv));
            i += 16;
        }
        while i < n {
            *x.get_unchecked_mut(i) *= inv;
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn swiglu_512(a: &[f32], b: &[f32], out: &mut [f32]) {
        let n = out.len();
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_set1_epi32(i32::MIN);
        let mut i = 0;
        while i + 32 <= n {
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let a1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
            let na0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a0), neg));
            let na1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a1), neg));
            let d0 = _mm512_add_ps(one, exp_fast_512(na0));
            let d1 = _mm512_add_ps(one, exp_fast_512(na1));
            let s0 = _mm512_div_ps(a0, d0);
            let s1 = _mm512_div_ps(a1, d1);
            let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
            let b1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(s0, b0));
            _mm512_storeu_ps(out.as_mut_ptr().add(i + 16), _mm512_mul_ps(s1, b1));
            i += 32;
        }
        if i + 16 <= n {
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let na0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a0), neg));
            let s0 = _mm512_div_ps(a0, _mm512_add_ps(one, exp_fast_512(na0)));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(s0, _mm512_loadu_ps(b.as_ptr().add(i))));
            i += 16;
        }
        while i < n {
            *out.get_unchecked_mut(i) = super::silu(*a.get_unchecked(i)) * *b.get_unchecked(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn swiglu_amax_512(a: &[f32], b: &[f32], out: &mut [f32]) -> f32 {
        let n = out.len();
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_set1_epi32(i32::MIN);
        let absm = _mm512_set1_epi32(0x7fff_ffff);
        let mut m0 = _mm512_setzero_ps();
        let mut m1 = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let a1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
            let na0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a0), neg));
            let na1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a1), neg));
            let o0 = _mm512_mul_ps(_mm512_div_ps(a0, _mm512_add_ps(one, exp_fast_512(na0))), _mm512_loadu_ps(b.as_ptr().add(i)));
            let o1 = _mm512_mul_ps(_mm512_div_ps(a1, _mm512_add_ps(one, exp_fast_512(na1))), _mm512_loadu_ps(b.as_ptr().add(i + 16)));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), o0);
            _mm512_storeu_ps(out.as_mut_ptr().add(i + 16), o1);
            m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o0), absm)));
            m1 = _mm512_max_ps(m1, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o1), absm)));
            i += 32;
        }
        m0 = _mm512_max_ps(m0, m1);
        if i + 16 <= n {
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let na0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a0), neg));
            let o0 = _mm512_mul_ps(_mm512_div_ps(a0, _mm512_add_ps(one, exp_fast_512(na0))), _mm512_loadu_ps(b.as_ptr().add(i)));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), o0);
            m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o0), absm)));
            i += 16;
        }
        let mut amax = _mm512_reduce_max_ps(m0);
        while i < n {
            let v = super::silu(*a.get_unchecked(i)) * *b.get_unchecked(i);
            *out.get_unchecked_mut(i) = v;
            amax = amax.max(v.abs());
            i += 1;
        }
        amax
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn rmsnorm_silu_amax_512(x: &[f32], w: &[f32], y: &mut [f32]) -> f32 {
        let n = x.len();
        let r = 1.0 / (sum_sq_512(x) / n as f32 + EPS).sqrt();
        let rv = _mm512_set1_ps(r);
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_set1_epi32(i32::MIN);
        let absm = _mm512_set1_epi32(0x7fff_ffff);
        let mut m0 = _mm512_setzero_ps();
        let mut m1 = _mm512_setzero_ps();
        let mut i = 0;
        while i + 32 <= n {
            let v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
            let v1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i + 16)), rv), _mm512_loadu_ps(w.as_ptr().add(i + 16)));
            let nv0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v0), neg));
            let nv1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v1), neg));
            let o0 = _mm512_div_ps(v0, _mm512_add_ps(one, exp_fast_512(nv0)));
            let o1 = _mm512_div_ps(v1, _mm512_add_ps(one, exp_fast_512(nv1)));
            _mm512_storeu_ps(y.as_mut_ptr().add(i), o0);
            _mm512_storeu_ps(y.as_mut_ptr().add(i + 16), o1);
            m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o0), absm)));
            m1 = _mm512_max_ps(m1, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o1), absm)));
            i += 32;
        }
        m0 = _mm512_max_ps(m0, m1);
        if i + 16 <= n {
            let v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
            let nv0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v0), neg));
            let o0 = _mm512_div_ps(v0, _mm512_add_ps(one, exp_fast_512(nv0)));
            _mm512_storeu_ps(y.as_mut_ptr().add(i), o0);
            m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o0), absm)));
        }
        _mm512_reduce_max_ps(m0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn norm_row_amax_512(x: &[f32], w: Option<&[f32]>, film: Option<(&[f32], &[f32])>, y: &mut [f32]) -> f32 {
        let d = x.len();
        let r = 1.0 / (sum_sq_512(x) / d as f32 + EPS).sqrt();
        let rv = _mm512_set1_ps(r);
        let absm = _mm512_set1_epi32(0x7fff_ffff);
        let mut m0 = _mm512_setzero_ps();
        let mut i = 0;
        match (w, film) {
            (Some(w), Some((s, b))) => {
                while i < d {
                    let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
                    let o = _mm512_add_ps(_mm512_mul_ps(v, _mm512_loadu_ps(s.as_ptr().add(i))), _mm512_loadu_ps(b.as_ptr().add(i)));
                    _mm512_storeu_ps(y.as_mut_ptr().add(i), o);
                    m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o), absm)));
                    i += 16;
                }
            }
            (Some(w), None) => {
                while i < d {
                    let o = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
                    _mm512_storeu_ps(y.as_mut_ptr().add(i), o);
                    m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o), absm)));
                    i += 16;
                }
            }
            (None, Some((s, b))) => {
                while i < d {
                    let v = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv);
                    let o = _mm512_add_ps(_mm512_mul_ps(v, _mm512_loadu_ps(s.as_ptr().add(i))), _mm512_loadu_ps(b.as_ptr().add(i)));
                    _mm512_storeu_ps(y.as_mut_ptr().add(i), o);
                    m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o), absm)));
                    i += 16;
                }
            }
            (None, None) => {
                while i < d {
                    let o = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv);
                    _mm512_storeu_ps(y.as_mut_ptr().add(i), o);
                    m0 = _mm512_max_ps(m0, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(o), absm)));
                    i += 16;
                }
            }
        }
        _mm512_reduce_max_ps(m0)
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn glu_512(a: &[f32], b: &[f32], out: &mut [f32]) {
        let n = out.len();
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_set1_epi32(i32::MIN);
        let mut i = 0;
        while i + 32 <= n {
            let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
            let b1 = _mm512_loadu_ps(b.as_ptr().add(i + 16));
            let nb0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(b0), neg));
            let nb1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(b1), neg));
            let g0 = _mm512_div_ps(one, _mm512_add_ps(one, exp_fast_512(nb0)));
            let g1 = _mm512_div_ps(one, _mm512_add_ps(one, exp_fast_512(nb1)));
            let a0 = _mm512_loadu_ps(a.as_ptr().add(i));
            let a1 = _mm512_loadu_ps(a.as_ptr().add(i + 16));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(a0, g0));
            _mm512_storeu_ps(out.as_mut_ptr().add(i + 16), _mm512_mul_ps(a1, g1));
            i += 32;
        }
        if i + 16 <= n {
            let b0 = _mm512_loadu_ps(b.as_ptr().add(i));
            let nb0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(b0), neg));
            let g0 = _mm512_div_ps(one, _mm512_add_ps(one, exp_fast_512(nb0)));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_loadu_ps(a.as_ptr().add(i)), g0));
            i += 16;
        }
        while i < n {
            *out.get_unchecked_mut(i) = *a.get_unchecked(i) * super::sigmoid(*b.get_unchecked(i));
            i += 1;
        }
    }

    /// Exact 8-lane sum of squares matching ops::rmsnorm bit-for-bit.
    #[inline(always)]
    unsafe fn sum_sq_512(x: &[f32]) -> f32 {
        let n = x.len();
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
            i += 8;
        }
        let mut buf = [0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut ss = 0f32;
        for a in buf {
            ss += a;
        }
        while i < n {
            let v = *x.get_unchecked(i);
            ss += v * v;
            i += 1;
        }
        ss
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn rmsnorm_512(x: &[f32], w: Option<&[f32]>, y: &mut [f32]) {
        let n = x.len();
        let ss = sum_sq_512(x);
        let r = 1.0 / (ss / n as f32 + EPS).sqrt();
        let rv = _mm512_set1_ps(r);
        let mut i = 0;
        match w {
            Some(w) => {
                while i + 16 <= n {
                    let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
                    _mm512_storeu_ps(y.as_mut_ptr().add(i), v);
                    i += 16;
                }
                while i < n {
                    *y.get_unchecked_mut(i) = *x.get_unchecked(i) * r * *w.get_unchecked(i);
                    i += 1;
                }
            }
            None => {
                while i + 16 <= n {
                    _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv));
                    i += 16;
                }
                while i < n {
                    *y.get_unchecked_mut(i) = *x.get_unchecked(i) * r;
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn norm_rows_512(x: &[f32], t: usize, d: usize, w: Option<&[f32]>, film: Option<(&[f32], &[f32])>, y: &mut [f32]) {
        for ti in 0..t {
            let xr = &x[ti * d..(ti + 1) * d];
            let yr = &mut y[ti * d..(ti + 1) * d];
            let r = 1.0 / (sum_sq_512(xr) / d as f32 + EPS).sqrt();
            let rv = _mm512_set1_ps(r);
            match (w, film) {
                (Some(w), Some((s, b))) => {
                    let mut i = 0;
                    while i < d {
                        let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
                        let o = _mm512_add_ps(_mm512_mul_ps(v, _mm512_loadu_ps(s.as_ptr().add(i))), _mm512_loadu_ps(b.as_ptr().add(i)));
                        _mm512_storeu_ps(yr.as_mut_ptr().add(i), o);
                        i += 16;
                    }
                }
                (Some(w), None) => {
                    let mut i = 0;
                    while i < d {
                        let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
                        _mm512_storeu_ps(yr.as_mut_ptr().add(i), v);
                        i += 16;
                    }
                }
                (None, Some((s, b))) => {
                    let mut i = 0;
                    while i < d {
                        let v = _mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(i)), rv);
                        let o = _mm512_add_ps(_mm512_mul_ps(v, _mm512_loadu_ps(s.as_ptr().add(i))), _mm512_loadu_ps(b.as_ptr().add(i)));
                        _mm512_storeu_ps(yr.as_mut_ptr().add(i), o);
                        i += 16;
                    }
                }
                (None, None) => {
                    let mut i = 0;
                    while i < d {
                        _mm512_storeu_ps(yr.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(i)), rv));
                        i += 16;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn rmsnorm_silu_512(x: &[f32], w: &[f32], y: &mut [f32]) {
        let n = x.len();
        let r = 1.0 / (sum_sq_512(x) / n as f32 + EPS).sqrt();
        let rv = _mm512_set1_ps(r);
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_set1_epi32(i32::MIN);
        let mut i = 0;
        while i + 32 <= n {
            let v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
            let v1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i + 16)), rv), _mm512_loadu_ps(w.as_ptr().add(i + 16)));
            let nv0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v0), neg));
            let nv1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v1), neg));
            _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_div_ps(v0, _mm512_add_ps(one, exp_fast_512(nv0))));
            _mm512_storeu_ps(y.as_mut_ptr().add(i + 16), _mm512_div_ps(v1, _mm512_add_ps(one, exp_fast_512(nv1))));
            i += 32;
        }
        if i + 16 <= n {
            let v0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(i)), rv), _mm512_loadu_ps(w.as_ptr().add(i)));
            let nv0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v0), neg));
            _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_div_ps(v0, _mm512_add_ps(one, exp_fast_512(nv0))));
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn axpy_512(a: f32, x: &[f32], y: &mut [f32]) {
        let n = y.len();
        let mut i = 0;
        if a == 1.0 {
            while i + 32 <= n {
                _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_add_ps(_mm512_loadu_ps(y.as_ptr().add(i)), _mm512_loadu_ps(x.as_ptr().add(i))));
                _mm512_storeu_ps(y.as_mut_ptr().add(i + 16), _mm512_add_ps(_mm512_loadu_ps(y.as_ptr().add(i + 16)), _mm512_loadu_ps(x.as_ptr().add(i + 16))));
                i += 32;
            }
            if i + 16 <= n {
                _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_add_ps(_mm512_loadu_ps(y.as_ptr().add(i)), _mm512_loadu_ps(x.as_ptr().add(i))));
                i += 16;
            }
            while i < n {
                *y.get_unchecked_mut(i) += *x.get_unchecked(i);
                i += 1;
            }
        } else {
            let av = _mm512_set1_ps(a);
            while i + 32 <= n {
                let y0 = _mm512_add_ps(_mm512_loadu_ps(y.as_ptr().add(i)), _mm512_mul_ps(av, _mm512_loadu_ps(x.as_ptr().add(i))));
                let y1 = _mm512_add_ps(_mm512_loadu_ps(y.as_ptr().add(i + 16)), _mm512_mul_ps(av, _mm512_loadu_ps(x.as_ptr().add(i + 16))));
                _mm512_storeu_ps(y.as_mut_ptr().add(i), y0);
                _mm512_storeu_ps(y.as_mut_ptr().add(i + 16), y1);
                i += 32;
            }
            if i + 16 <= n {
                let y0 = _mm512_add_ps(_mm512_loadu_ps(y.as_ptr().add(i)), _mm512_mul_ps(av, _mm512_loadu_ps(x.as_ptr().add(i))));
                _mm512_storeu_ps(y.as_mut_ptr().add(i), y0);
                i += 16;
            }
            while i < n {
                *y.get_unchecked_mut(i) += a * *x.get_unchecked(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn dw_conv1d_512(g: &[f32], dw_t: &[f32], dwb: &[f32], t_total: usize, t_lo: usize, t_hi: usize, d: usize, k: usize, padl: usize, out: &mut [f32]) {
        // Keep 64 channels (4 ZMM) in registers across all k taps: zero intermediate writes to out.
        let mut ti = t_lo;
        while ti < t_hi {
            let j0 = padl.saturating_sub(ti);
            let j1 = k.min(t_total + padl - ti);
            let op = out.as_mut_ptr().add((ti - t_lo) * d);
            let mut c = 0;
            while c < d {
                let mut o0 = _mm512_loadu_ps(dwb.as_ptr().add(c));
                let mut o1 = _mm512_loadu_ps(dwb.as_ptr().add(c + 16));
                let mut o2 = _mm512_loadu_ps(dwb.as_ptr().add(c + 32));
                let mut o3 = _mm512_loadu_ps(dwb.as_ptr().add(c + 48));
                for j in j0..j1 {
                    let gp = g.as_ptr().add((ti + j - padl) * d + c);
                    let wp = dw_t.as_ptr().add(j * d + c);
                    o0 = _mm512_add_ps(o0, _mm512_mul_ps(_mm512_loadu_ps(wp), _mm512_loadu_ps(gp)));
                    o1 = _mm512_add_ps(o1, _mm512_mul_ps(_mm512_loadu_ps(wp.add(16)), _mm512_loadu_ps(gp.add(16))));
                    o2 = _mm512_add_ps(o2, _mm512_mul_ps(_mm512_loadu_ps(wp.add(32)), _mm512_loadu_ps(gp.add(32))));
                    o3 = _mm512_add_ps(o3, _mm512_mul_ps(_mm512_loadu_ps(wp.add(48)), _mm512_loadu_ps(gp.add(48))));
                }
                _mm512_storeu_ps(op.add(c), o0);
                _mm512_storeu_ps(op.add(c + 16), o1);
                _mm512_storeu_ps(op.add(c + 32), o2);
                _mm512_storeu_ps(op.add(c + 48), o3);
                c += 64;
            }
            ti += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn sigmoid_inplace_512(x: &mut [f32]) {
        let n = x.len();
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_set1_epi32(i32::MIN);
        let mut i = 0;
        while i + 32 <= n {
            let v0 = _mm512_loadu_ps(x.as_ptr().add(i));
            let v1 = _mm512_loadu_ps(x.as_ptr().add(i + 16));
            let nv0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v0), neg));
            let nv1 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v1), neg));
            _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_div_ps(one, _mm512_add_ps(one, exp_fast_512(nv0))));
            _mm512_storeu_ps(x.as_mut_ptr().add(i + 16), _mm512_div_ps(one, _mm512_add_ps(one, exp_fast_512(nv1))));
            i += 32;
        }
        if i + 16 <= n {
            let v0 = _mm512_loadu_ps(x.as_ptr().add(i));
            let nv0 = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(v0), neg));
            _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_div_ps(one, _mm512_add_ps(one, exp_fast_512(nv0))));
            i += 16;
        }
        while i < n {
            *x.get_unchecked_mut(i) = super::sigmoid(*x.get_unchecked(i));
            i += 1;
        }
    }

    #[inline(always)]
    unsafe fn transpose8x8(src: *const f32, sstride: usize, dst: *mut f32, dstride: usize) {
        let r0 = _mm256_loadu_ps(src);
        let r1 = _mm256_loadu_ps(src.add(sstride));
        let r2 = _mm256_loadu_ps(src.add(2 * sstride));
        let r3 = _mm256_loadu_ps(src.add(3 * sstride));
        let r4 = _mm256_loadu_ps(src.add(4 * sstride));
        let r5 = _mm256_loadu_ps(src.add(5 * sstride));
        let r6 = _mm256_loadu_ps(src.add(6 * sstride));
        let r7 = _mm256_loadu_ps(src.add(7 * sstride));
        let t0 = _mm256_unpacklo_ps(r0, r1);
        let t1 = _mm256_unpackhi_ps(r0, r1);
        let t2 = _mm256_unpacklo_ps(r2, r3);
        let t3 = _mm256_unpackhi_ps(r2, r3);
        let t4 = _mm256_unpacklo_ps(r4, r5);
        let t5 = _mm256_unpackhi_ps(r4, r5);
        let t6 = _mm256_unpacklo_ps(r6, r7);
        let t7 = _mm256_unpackhi_ps(r6, r7);
        let s0 = _mm256_shuffle_ps(t0, t2, 0x44);
        let s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        let s2 = _mm256_shuffle_ps(t1, t3, 0x44);
        let s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        let s4 = _mm256_shuffle_ps(t4, t6, 0x44);
        let s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        let s6 = _mm256_shuffle_ps(t5, t7, 0x44);
        let s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
        _mm256_storeu_ps(dst, _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_storeu_ps(dst.add(dstride), _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_storeu_ps(dst.add(2 * dstride), _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_storeu_ps(dst.add(3 * dstride), _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_storeu_ps(dst.add(4 * dstride), _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_storeu_ps(dst.add(5 * dstride), _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_storeu_ps(dst.add(6 * dstride), _mm256_permute2f128_ps(s2, s6, 0x31));
        _mm256_storeu_ps(dst.add(7 * dstride), _mm256_permute2f128_ps(s3, s7, 0x31));
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn prep_qkv_dk64_512(
        qkv: &[f32],
        ta: usize,
        tb: usize,
        t: usize,
        nh: usize,
        qn: &[f32],
        kn: &[f32],
        rope: &super::Rope,
        scale: f32,
        tp: usize,
        q_out: &mut [f32],
        kt_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        let d = nh * 64;
        let qn0 = _mm512_loadu_ps(qn.as_ptr());
        let qn1 = _mm512_loadu_ps(qn.as_ptr().add(16));
        let qn2 = _mm512_loadu_ps(qn.as_ptr().add(32));
        let qn3 = _mm512_loadu_ps(qn.as_ptr().add(48));
        let kn0 = _mm512_loadu_ps(kn.as_ptr());
        let kn1 = _mm512_loadu_ps(kn.as_ptr().add(16));
        let kn2 = _mm512_loadu_ps(kn.as_ptr().add(32));
        let kn3 = _mm512_loadu_ps(kn.as_ptr().add(48));
        let scv = _mm512_set1_ps(scale);
        let mut kblk = [[0f32; 64]; 8];
        for hh in 0..nh {
            let mut t0 = ta;
            while t0 + 8 <= tb {
                for r in 0..8 {
                    let ti = t0 + r;
                    let (cs, sn) = rope.cos_sin(ti);
                    let c0 = _mm512_loadu_ps(cs.as_ptr());
                    let c1 = _mm512_loadu_ps(cs.as_ptr().add(16));
                    let s0 = _mm512_loadu_ps(sn.as_ptr());
                    let s1 = _mm512_loadu_ps(sn.as_ptr().add(16));
                    let row = qkv.as_ptr().add((ti - ta) * 3 * d);
                    let dst = (hh * t + ti) * 64;
                    // Q: norm + rope + scale in registers
                    let qp = row.add(hh * 64);
                    let rq = _mm512_set1_ps(1.0 / (sum_sq_512(std::slice::from_raw_parts(qp, 64)) / 64.0 + EPS).sqrt());
                    let q0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp), rq), qn0);
                    let q1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp.add(16)), rq), qn1);
                    let q2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp.add(32)), rq), qn2);
                    let q3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp.add(48)), rq), qn3);
                    let qd = q_out.as_mut_ptr().add(dst);
                    _mm512_storeu_ps(qd, _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(q0, c0), _mm512_mul_ps(q2, s0)), scv));
                    _mm512_storeu_ps(qd.add(16), _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(q1, c1), _mm512_mul_ps(q3, s1)), scv));
                    _mm512_storeu_ps(qd.add(32), _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(q0, s0), _mm512_mul_ps(q2, c0)), scv));
                    _mm512_storeu_ps(qd.add(48), _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(q1, s1), _mm512_mul_ps(q3, c1)), scv));
                    // K: norm + rope -> L1 block
                    let kp = row.add(d + hh * 64);
                    let rk = _mm512_set1_ps(1.0 / (sum_sq_512(std::slice::from_raw_parts(kp, 64)) / 64.0 + EPS).sqrt());
                    let k0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp), rk), kn0);
                    let k1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp.add(16)), rk), kn1);
                    let k2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp.add(32)), rk), kn2);
                    let k3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp.add(48)), rk), kn3);
                    let kb = kblk[r].as_mut_ptr();
                    _mm512_storeu_ps(kb, _mm512_sub_ps(_mm512_mul_ps(k0, c0), _mm512_mul_ps(k2, s0)));
                    _mm512_storeu_ps(kb.add(16), _mm512_sub_ps(_mm512_mul_ps(k1, c1), _mm512_mul_ps(k3, s1)));
                    _mm512_storeu_ps(kb.add(32), _mm512_add_ps(_mm512_mul_ps(k0, s0), _mm512_mul_ps(k2, c0)));
                    _mm512_storeu_ps(kb.add(48), _mm512_add_ps(_mm512_mul_ps(k1, s1), _mm512_mul_ps(k3, c1)));
                    // V: 4 ZMM copy
                    let vp = row.add(2 * d + hh * 64);
                    let vd = v_out.as_mut_ptr().add(dst);
                    _mm512_storeu_ps(vd, _mm512_loadu_ps(vp));
                    _mm512_storeu_ps(vd.add(16), _mm512_loadu_ps(vp.add(16)));
                    _mm512_storeu_ps(vd.add(32), _mm512_loadu_ps(vp.add(32)));
                    _mm512_storeu_ps(vd.add(48), _mm512_loadu_ps(vp.add(48)));
                }
                // 8x64 -> 64x8 transpose via eight 8x8 SIMD transposes
                for j0 in (0..64).step_by(8) {
                    transpose8x8(kblk[0].as_ptr().add(j0), 64, kt_out.as_mut_ptr().add((hh * 64 + j0) * tp + t0), tp);
                }
                t0 += 8;
            }
            while t0 < tb {
                let ti = t0;
                let (cs, sn) = rope.cos_sin(ti);
                let c0 = _mm512_loadu_ps(cs.as_ptr());
                let c1 = _mm512_loadu_ps(cs.as_ptr().add(16));
                let s0 = _mm512_loadu_ps(sn.as_ptr());
                let s1 = _mm512_loadu_ps(sn.as_ptr().add(16));
                let row = qkv.as_ptr().add((ti - ta) * 3 * d);
                let dst = (hh * t + ti) * 64;
                let qp = row.add(hh * 64);
                let rq = _mm512_set1_ps(1.0 / (sum_sq_512(std::slice::from_raw_parts(qp, 64)) / 64.0 + EPS).sqrt());
                let q0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp), rq), qn0);
                let q1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp.add(16)), rq), qn1);
                let q2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp.add(32)), rq), qn2);
                let q3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(qp.add(48)), rq), qn3);
                let qd = q_out.as_mut_ptr().add(dst);
                _mm512_storeu_ps(qd, _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(q0, c0), _mm512_mul_ps(q2, s0)), scv));
                _mm512_storeu_ps(qd.add(16), _mm512_mul_ps(_mm512_sub_ps(_mm512_mul_ps(q1, c1), _mm512_mul_ps(q3, s1)), scv));
                _mm512_storeu_ps(qd.add(32), _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(q0, s0), _mm512_mul_ps(q2, c0)), scv));
                _mm512_storeu_ps(qd.add(48), _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(q1, s1), _mm512_mul_ps(q3, c1)), scv));
                let kp = row.add(d + hh * 64);
                let rk = _mm512_set1_ps(1.0 / (sum_sq_512(std::slice::from_raw_parts(kp, 64)) / 64.0 + EPS).sqrt());
                let k0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp), rk), kn0);
                let k1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp.add(16)), rk), kn1);
                let k2 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp.add(32)), rk), kn2);
                let k3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(kp.add(48)), rk), kn3);
                let kb = kblk[0].as_mut_ptr();
                _mm512_storeu_ps(kb, _mm512_sub_ps(_mm512_mul_ps(k0, c0), _mm512_mul_ps(k2, s0)));
                _mm512_storeu_ps(kb.add(16), _mm512_sub_ps(_mm512_mul_ps(k1, c1), _mm512_mul_ps(k3, s1)));
                _mm512_storeu_ps(kb.add(32), _mm512_add_ps(_mm512_mul_ps(k0, s0), _mm512_mul_ps(k2, c0)));
                _mm512_storeu_ps(kb.add(48), _mm512_add_ps(_mm512_mul_ps(k1, s1), _mm512_mul_ps(k3, c1)));
                for j in 0..64 {
                    *kt_out.get_unchecked_mut((hh * 64 + j) * tp + ti) = kblk[0][j];
                }
                let vp = row.add(2 * d + hh * 64);
                let vd = v_out.as_mut_ptr().add(dst);
                _mm512_storeu_ps(vd, _mm512_loadu_ps(vp));
                _mm512_storeu_ps(vd.add(16), _mm512_loadu_ps(vp.add(16)));
                _mm512_storeu_ps(vd.add(32), _mm512_loadu_ps(vp.add(32)));
                _mm512_storeu_ps(vd.add(48), _mm512_loadu_ps(vp.add(48)));
                t0 += 1;
            }
            // Zero only the padding tail [t..tp], once, by the call that ends at t
            if tb == t && tp > t {
                for j in 0..64 {
                    let p = kt_out.as_mut_ptr().add((hh * 64 + j) * tp + t);
                    std::ptr::write_bytes(p, 0, tp - t);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn relu_inplace_512(x: &mut [f32]) {
        let n = x.len();
        let z = _mm512_setzero_ps();
        let mut i = 0;
        while i + 64 <= n {
            _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_max_ps(_mm512_loadu_ps(x.as_ptr().add(i)), z));
            _mm512_storeu_ps(x.as_mut_ptr().add(i + 16), _mm512_max_ps(_mm512_loadu_ps(x.as_ptr().add(i + 16)), z));
            _mm512_storeu_ps(x.as_mut_ptr().add(i + 32), _mm512_max_ps(_mm512_loadu_ps(x.as_ptr().add(i + 32)), z));
            _mm512_storeu_ps(x.as_mut_ptr().add(i + 48), _mm512_max_ps(_mm512_loadu_ps(x.as_ptr().add(i + 48)), z));
            i += 64;
        }
        while i + 16 <= n {
            _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_max_ps(_mm512_loadu_ps(x.as_ptr().add(i)), z));
            i += 16;
        }
        while i < n {
            *x.get_unchecked_mut(i) = (*x.get_unchecked(i)).max(0.0);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn stem_conv1_c128_512(mel: &[f32], t_mel: usize, nm: usize, lo1: usize, hi1: usize, f1: usize, w: &[f32], b: &[f32], out: &mut [f32]) {
        let zero = _mm512_setzero_ps();
        let bp = b.as_ptr();
        let b0 = _mm512_loadu_ps(bp);
        let b1 = _mm512_loadu_ps(bp.add(16));
        let b2 = _mm512_loadu_ps(bp.add(32));
        let b3 = _mm512_loadu_ps(bp.add(48));
        let b4 = _mm512_loadu_ps(bp.add(64));
        let b5 = _mm512_loadu_ps(bp.add(80));
        let b6 = _mm512_loadu_ps(bp.add(96));
        let b7 = _mm512_loadu_ps(bp.add(112));
        for t1 in lo1..hi1 {
            for fo in 0..f1 {
                let (mut o0, mut o1, mut o2, mut o3, mut o4, mut o5, mut o6, mut o7) = (b0, b1, b2, b3, b4, b5, b6, b7);
                for i in 0..3 {
                    let ti = (2 * t1 + i) as isize - 2;
                    if ti < 0 || ti as usize >= t_mel {
                        continue;
                    }
                    let mrow = mel.as_ptr().add(ti as usize * nm);
                    for j in 0..3 {
                        let fi = (2 * fo + j) as isize - 1;
                        if fi < 0 || fi as usize >= nm {
                            continue;
                        }
                        let v = _mm512_set1_ps(*mrow.add(fi as usize));
                        let wp = w.as_ptr().add((i * 3 + j) * 128);
                        o0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp), v, o0);
                        o1 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(16)), v, o1);
                        o2 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(32)), v, o2);
                        o3 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(48)), v, o3);
                        o4 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(64)), v, o4);
                        o5 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(80)), v, o5);
                        o6 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(96)), v, o6);
                        o7 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(112)), v, o7);
                    }
                }
                let op = out.as_mut_ptr().add(((t1 - lo1) * f1 + fo) * 128);
                _mm512_storeu_ps(op, _mm512_max_ps(o0, zero));
                _mm512_storeu_ps(op.add(16), _mm512_max_ps(o1, zero));
                _mm512_storeu_ps(op.add(32), _mm512_max_ps(o2, zero));
                _mm512_storeu_ps(op.add(48), _mm512_max_ps(o3, zero));
                _mm512_storeu_ps(op.add(64), _mm512_max_ps(o4, zero));
                _mm512_storeu_ps(op.add(80), _mm512_max_ps(o5, zero));
                _mm512_storeu_ps(op.add(96), _mm512_max_ps(o6, zero));
                _mm512_storeu_ps(op.add(112), _mm512_max_ps(o7, zero));
            }
        }
    }

    #[target_feature(enable = "avx512f,avx2,fma")]
    pub unsafe fn stem_dw_c128_512(cur: &[f32], cur_lo: usize, fin: usize, lo: usize, hi: usize, fo_n: usize, w: &[f32], b: &[f32], out: &mut [f32]) {
        let bp = b.as_ptr();
        let b0 = _mm512_loadu_ps(bp);
        let b1 = _mm512_loadu_ps(bp.add(16));
        let b2 = _mm512_loadu_ps(bp.add(32));
        let b3 = _mm512_loadu_ps(bp.add(48));
        let b4 = _mm512_loadu_ps(bp.add(64));
        let b5 = _mm512_loadu_ps(bp.add(80));
        let b6 = _mm512_loadu_ps(bp.add(96));
        let b7 = _mm512_loadu_ps(bp.add(112));
        for t in lo..hi {
            for fo in 0..fo_n {
                let (mut o0, mut o1, mut o2, mut o3, mut o4, mut o5, mut o6, mut o7) = (b0, b1, b2, b3, b4, b5, b6, b7);
                for i in 0..3 {
                    let ti = (2 * t + i) as isize - 2;
                    if ti < 0 {
                        continue;
                    }
                    let row_base = (ti as usize - cur_lo) * fin;
                    for j in 0..3 {
                        let fi = (2 * fo + j) as isize - 1;
                        if fi < 0 || fi as usize >= fin {
                            continue;
                        }
                        let sp = cur.as_ptr().add((row_base + fi as usize) * 128);
                        let wp = w.as_ptr().add((i * 3 + j) * 128);
                        o0 = _mm512_fmadd_ps(_mm512_loadu_ps(wp), _mm512_loadu_ps(sp), o0);
                        o1 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(16)), _mm512_loadu_ps(sp.add(16)), o1);
                        o2 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(32)), _mm512_loadu_ps(sp.add(32)), o2);
                        o3 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(48)), _mm512_loadu_ps(sp.add(48)), o3);
                        o4 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(64)), _mm512_loadu_ps(sp.add(64)), o4);
                        o5 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(80)), _mm512_loadu_ps(sp.add(80)), o5);
                        o6 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(96)), _mm512_loadu_ps(sp.add(96)), o6);
                        o7 = _mm512_fmadd_ps(_mm512_loadu_ps(wp.add(112)), _mm512_loadu_ps(sp.add(112)), o7);
                    }
                }
                let op = out.as_mut_ptr().add(((t - lo) * fo_n + fo) * 128);
                _mm512_storeu_ps(op, o0);
                _mm512_storeu_ps(op.add(16), o1);
                _mm512_storeu_ps(op.add(32), o2);
                _mm512_storeu_ps(op.add(48), o3);
                _mm512_storeu_ps(op.add(64), o4);
                _mm512_storeu_ps(op.add(80), o5);
                _mm512_storeu_ps(op.add(96), o6);
                _mm512_storeu_ps(op.add(112), o7);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_fast_512_bit_exact() {
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni {
            let mut vals = Vec::new();
            for i in -1000..=1000 {
                vals.push(i as f32 * 0.1);
            }
            for chunk in vals.chunks_exact(16) {
                let mut got = [0f32; 16];
                unsafe {
                    use std::arch::x86_64::*;
                    #[target_feature(enable = "avx512f,avx2,fma")]
                    unsafe fn run(src: *const f32, dst: *mut f32) {
                        _mm512_storeu_ps(dst, x86::exp_fast_512(_mm512_loadu_ps(src)));
                    }
                    run(chunk.as_ptr(), got.as_mut_ptr());
                }
                for (i, &v) in chunk.iter().enumerate() {
                    let want = exp_fast(v);
                    assert_eq!(got[i].to_bits(), want.to_bits(), "v={v} got={} want={}", got[i], want);
                }
            }
        }
    }
}

#[cfg(test)]
mod tanh_test {
    #[test]
    fn tanh_fast_close() {
        let mut worst = 0f64;
        let mut x = -12.0f32;
        while x < 12.0 {
            let e = (super::tanh_fast(x) as f64 - (x as f64).tanh()).abs() / (x as f64).tanh().abs().max(1e-30);
            worst = worst.max(e);
            x += 1.37e-4;
        }
        assert!(worst < 1e-6, "worst rel err {worst}");
    }
}
