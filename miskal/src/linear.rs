//! Linear layers over quantized weights.
//! Reference (exact) path: f32 activations x int8 codes, per-group scale applied to the group's partial dot (mathematically
//! the reference's x @ (q * s)^T; only the summation order differs). Fast path: kernels::Packed (int8 activations).
use crate::kernels::Packed;
use crate::lct2::Fmt;

pub enum WData {
    /// codes (n x k, row-major) in [-qmax, qmax]; scales n x (k / gs)
    Codes { fmt: Fmt, codes: Vec<i8>, scales: Vec<f32>, gs: usize },
    /// fp16-stored weights widened to f32 (n x k)
    Dense(Vec<f32>),
    /// weights live only in `packed`
    Packed,
}

pub struct Linear {
    pub n: usize,
    pub k: usize,
    pub w: WData,
    pub b: Option<Vec<f32>>,
    pub packed: Option<Packed>,
    #[cfg(target_os = "linux")]
    pub(crate) gpu: Option<crate::cuda::Layer>,
}

#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    // "fma" is an x86 feature name; every aarch64 core has the fused multiply-add
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        a * b + c
    }
}

#[inline(always)]
pub fn dot_f32(x: &[f32], w: &[f32]) -> f32 {
    let n = x.len();
    let mut acc = [0f32; 16];
    let mut i = 0;
    while i + 16 <= n {
        for j in 0..16 {
            acc[j] = fma(x[i + j], w[i + j], acc[j]);
        }
        i += 16;
    }
    let mut s = 0f32;
    for a in acc {
        s += a;
    }
    while i < n {
        s += x[i] * w[i];
        i += 1;
    }
    s
}

#[inline(always)]
fn dot_i8(x: &[f32], q: &[i8]) -> f32 {
    let n = x.len();
    let mut acc = [0f32; 16];
    let mut i = 0;
    while i + 16 <= n {
        for j in 0..16 {
            acc[j] = fma(x[i + j], q[i + j] as f32, acc[j]);
        }
        i += 16;
    }
    let mut s = 0f32;
    for a in acc {
        s += a;
    }
    while i < n {
        s += x[i] * q[i] as f32;
        i += 1;
    }
    s
}

impl Linear {
    pub fn on_gpu(&self) -> bool {
        #[cfg(target_os = "linux")]
        return self.gpu.is_some();
        #[cfg(not(target_os = "linux"))]
        false
    }

    pub fn params(&self) -> usize {
        self.n * self.k + self.b.as_ref().map_or(0, |b| b.len())
    }

    /// Bytes the weights occupy in RAM in the form the active kernel reads.
    pub fn ram_bytes(&self) -> usize {
        let b = self.b.as_ref().map_or(0, |b| b.len() * 4);
        let w = match &self.w {
            WData::Codes { codes, scales, .. } => codes.len() + scales.len() * 4,
            WData::Dense(w) => w.len() * 4,
            WData::Packed => 0,
        };
        w + b + self.packed.as_ref().map_or(0, |p| p.ram_bytes())
    }

    /// Replace the int8 codes by the packed layout of the active ISA (no-op for dense weights or unsupported shapes).
    pub fn pack(&mut self) {
        if let WData::Codes { fmt, codes, scales, gs } = &self.w {
            if let Some(p) = Packed::new(codes, scales, *gs, *fmt, self.n, self.k) {
                self.packed = Some(p);
                self.w = WData::Packed;
            }
        }
    }

    /// Dequantized row o (f32, length k).
    pub fn row(&self, o: usize, out: &mut [f32]) {
        let k = self.k;
        match &self.w {
            WData::Codes { codes, scales, gs, .. } => {
                let ng = k / gs;
                for g in 0..ng {
                    let s = scales[o * ng + g];
                    for j in 0..*gs {
                        out[g * gs + j] = codes[o * k + g * gs + j] as f32 * s;
                    }
                }
            }
            WData::Dense(w) => out.copy_from_slice(&w[o * k..(o + 1) * k]),
            WData::Packed => {
                let mut scratch = Vec::new();
                self.packed.as_ref().unwrap().row_f32_scratch(o, &mut scratch, out);
            }
        }
    }

    /// y (t x n) = x (t x k) @ W^T + b, exact path (needs codes or dense weights).
    pub fn forward_ref(&self, x: &[f32], t: usize, y: &mut [f32]) {
        let (n, k) = (self.n, self.k);
        debug_assert!(x.len() >= t * k && y.len() >= t * n);
        match &self.w {
            WData::Codes { codes, scales, gs, .. } => {
                let ng = k / gs;
                for o in 0..n {
                    let q = &codes[o * k..(o + 1) * k];
                    let s = &scales[o * ng..(o + 1) * ng];
                    let bias = self.b.as_ref().map_or(0.0, |b| b[o]);
                    for ti in 0..t {
                        let xr = &x[ti * k..(ti + 1) * k];
                        let mut acc = 0f32;
                        for g in 0..ng {
                            acc += s[g] * dot_i8(&xr[g * gs..(g + 1) * gs], &q[g * gs..(g + 1) * gs]);
                        }
                        y[ti * n + o] = acc + bias;
                    }
                }
            }
            WData::Dense(w) => {
                #[cfg(target_arch = "x86_64")]
                if n == 8 && k % 16 == 0 && crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni {
                    unsafe { dense_8xk_512(x, w, self.b.as_deref(), t, k, y) };
                    return;
                }
                for ti in 0..t {
                    let xr = &x[ti * k..(ti + 1) * k];
                    for o in 0..n {
                        let bias = self.b.as_ref().map_or(0.0, |b| b[o]);
                        y[ti * n + o] = dot_f32(xr, &w[o * k..(o + 1) * k]) + bias;
                    }
                }
            }
            WData::Packed => unreachable!("forward_ref on a packed-only layer"),
        }
    }

    /// y (t x n) = x (t x k) @ W^T + b with the active kernel (packed fast path if prepared, else reference).
    pub fn forward(&self, x: &[f32], t: usize, y: &mut [f32]) {
        #[cfg(target_os = "linux")]
        if let Some(gpu) = &self.gpu {
            if t > 0 {
                if let Err(err) = gpu.forward(x, y, self.n, self.k, t) {
                    gpu.fail(err);
                    y[..t * self.n].fill(0.);
                } else if let Some(b) = &self.b {
                    for row in y[..t * self.n].chunks_exact_mut(self.n) {
                        for (v, bias) in row.iter_mut().zip(b) { *v += bias; }
                    }
                }
            }
            return;
        }
        if let Some(p) = &self.packed {
            p.forward(x, t, self.b.as_deref(), y);
        } else {
            self.forward_ref(x, t, y);
        }
    }

    /// y (t x k) += p (t x n) @ W  (transposed product, used by the CTC feedback embedding).
    /// Row-major over W so each row is dequantized once; entries with |p| <= skip are skipped (skip = 0: exact).
    pub fn forward_t(&self, p: &[f32], t: usize, y: &mut [f32], skip: f32) {
        let (n, k) = (self.n, self.k);
        let mut wrow = vec![0f32; k];
        let mut scratch = Vec::new();
        if skip > 0.0 {
            // Single contiguous scan of p (row-major over ti) -> per-row linked list in exact increasing (o, ti) order.
            let mut head = vec![u32::MAX; n];
            let mut tail = vec![u32::MAX; n];
            let mut items: Vec<(u32, f32, u32)> = Vec::with_capacity(t * 8);
            let mut active: Vec<u32> = Vec::with_capacity(256);
            #[cfg(target_arch = "x86_64")]
            let use512 = crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni;
            #[cfg(not(target_arch = "x86_64"))]
            let use512 = false;
            for ti in 0..t {
                let pr = &p[ti * n..(ti + 1) * n];
                let mut push_nz = |o: usize, pv: f32| {
                    let idx = items.len() as u32;
                    items.push((ti as u32, pv, u32::MAX));
                    let tl = tail[o];
                    if tl == u32::MAX {
                        head[o] = idx;
                        active.push(o as u32);
                    } else {
                        items[tl as usize].2 = idx;
                    }
                    tail[o] = idx;
                };
                #[cfg(target_arch = "x86_64")]
                if use512 {
                    unsafe { scan_gt_512(pr, skip, &mut push_nz) };
                    continue;
                }
                for (o, &pv) in pr.iter().enumerate() {
                    if pv.abs() > skip {
                        push_nz(o, pv);
                    }
                }
            }
            active.sort_unstable();
            for o_u32 in active {
                let o = o_u32 as usize;
                match &self.w {
                    WData::Packed => self.packed.as_ref().unwrap().row_f32_scratch(o, &mut scratch, &mut wrow),
                    _ => self.row(o, &mut wrow),
                }
                let mut cur = head[o];
                while cur != u32::MAX {
                    let (ti, pv, nxt) = items[cur as usize];
                    let yr = &mut y[ti as usize * k..(ti as usize + 1) * k];
                    #[cfg(target_arch = "x86_64")]
                    if use512 && k % 16 == 0 {
                        unsafe { fma_axpy_512(pv, &wrow, yr) };
                        cur = nxt;
                        continue;
                    }
                    for j in 0..k {
                        yr[j] = fma(pv, wrow[j], yr[j]);
                    }
                    cur = nxt;
                }
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        let use512 = crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && k % 16 == 0;
        for o in 0..n {
            if !(0..t).any(|ti| p[ti * n + o].abs() > skip) {
                continue;
            }
            match &self.w {
                WData::Packed => self.packed.as_ref().unwrap().row_f32_scratch(o, &mut scratch, &mut wrow),
                _ => self.row(o, &mut wrow),
            }
            for ti in 0..t {
                let pv = p[ti * n + o];
                if pv.abs() <= skip {
                    continue;
                }
                let yr = &mut y[ti * k..(ti + 1) * k];
                #[cfg(target_arch = "x86_64")]
                if use512 {
                    unsafe { fma_axpy_512(pv, &wrow, yr) };
                    continue;
                }
                for j in 0..k {
                    yr[j] = fma(pv, wrow[j], yr[j]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn scan_gt_512(pr: &[f32], skip: f32, f: &mut impl FnMut(usize, f32)) {
    use std::arch::x86_64::*;
    let n = pr.len();
    let absm = _mm512_set1_epi32(0x7fff_ffff);
    let sv = _mm512_set1_ps(skip);
    let mut o = 0;
    while o + 16 <= n {
        let v = _mm512_loadu_ps(pr.as_ptr().add(o));
        let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), absm));
        let mut m = _mm512_cmp_ps_mask(av, sv, _CMP_GT_OQ);
        while m != 0 {
            let b = m.trailing_zeros() as usize;
            f(o + b, *pr.get_unchecked(o + b));
            m &= m - 1;
        }
        o += 16;
    }
    while o < n {
        let pv = *pr.get_unchecked(o);
        if pv.abs() > skip {
            f(o, pv);
        }
        o += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn fma_axpy_512(a: f32, x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let av = _mm512_set1_ps(a);
    let mut j = 0;
    while j + 64 <= n {
        let y0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(x.as_ptr().add(j)), _mm512_loadu_ps(y.as_ptr().add(j)));
        let y1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(x.as_ptr().add(j + 16)), _mm512_loadu_ps(y.as_ptr().add(j + 16)));
        let y2 = _mm512_fmadd_ps(av, _mm512_loadu_ps(x.as_ptr().add(j + 32)), _mm512_loadu_ps(y.as_ptr().add(j + 32)));
        let y3 = _mm512_fmadd_ps(av, _mm512_loadu_ps(x.as_ptr().add(j + 48)), _mm512_loadu_ps(y.as_ptr().add(j + 48)));
        _mm512_storeu_ps(y.as_mut_ptr().add(j), y0);
        _mm512_storeu_ps(y.as_mut_ptr().add(j + 16), y1);
        _mm512_storeu_ps(y.as_mut_ptr().add(j + 32), y2);
        _mm512_storeu_ps(y.as_mut_ptr().add(j + 48), y3);
        j += 64;
    }
    while j + 16 <= n {
        let y0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(x.as_ptr().add(j)), _mm512_loadu_ps(y.as_ptr().add(j)));
        _mm512_storeu_ps(y.as_mut_ptr().add(j), y0);
        j += 16;
    }
}

/// Exact bit-identical AVX-512 matmul for 8-row Dense layers (e.g. attn.gate): reads x once per token across all 8 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn dense_8xk_512(x: &[f32], w: &[f32], bias: Option<&[f32]>, t: usize, k: usize, y: &mut [f32]) {
    use std::arch::x86_64::*;
    let wp: [*const f32; 8] = core::array::from_fn(|o| w.as_ptr().add(o * k));
    let bv: [f32; 8] = core::array::from_fn(|o| bias.map_or(0.0, |b| b[o]));
    for ti in 0..t {
        let xp = x.as_ptr().add(ti * k);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut a4 = _mm512_setzero_ps();
        let mut a5 = _mm512_setzero_ps();
        let mut a6 = _mm512_setzero_ps();
        let mut a7 = _mm512_setzero_ps();
        let mut j = 0;
        while j < k {
            let xv = _mm512_loadu_ps(xp.add(j));
            a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[0].add(j)), a0);
            a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[1].add(j)), a1);
            a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[2].add(j)), a2);
            a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[3].add(j)), a3);
            a4 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[4].add(j)), a4);
            a5 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[5].add(j)), a5);
            a6 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[6].add(j)), a6);
            a7 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(wp[7].add(j)), a7);
            j += 16;
        }
        let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
        let mut buf = [0f32; 16];
        for o in 0..8 {
            _mm512_storeu_ps(buf.as_mut_ptr(), accs[o]);
            let mut s = 0f32;
            for v in buf {
                s += v;
            }
            *y.get_unchecked_mut(ti * 8 + o) = s + bv[o];
        }
    }
}
