//! Fast kernels: packed low-bit weights x int8 activations.
//!
//! Weights stay in RAM bit-packed (ternary 2 bits/weight, int3/int4 4 bits/weight) as unsigned codes u = q + off (off = qmax);
//! activations are quantized per token to int8 (absmax / 127, round half to even). Integer dot products use the
//! unsigned x signed byte instructions (AVX2 vpmaddubsw, AVX-VNNI / AVX-512 VNNI vpdpbusd); the offset is removed exactly with
//! the per-group activation sums: sum (q + off) x = sum q x + off * sum x.
//! On aarch64 (kernels_neon.rs) the codes are unpacked back to signed int8 and multiplied with SDOT (or SMULL), so there is no
//! offset to remove.
//!
//! Layout ("output rows in lanes"): rows in blocks of NB (16 for AVX-512, 8 for AVX2), K in quads of 4. One unpacked vector
//! = NB rows x 4 consecutive k (byte 4 l + i = row l, k = 4 kq + i), so vpdpbusd against a broadcast 4-byte activation quad
//! accumulates NB outputs at once with no horizontal sums. PQ = 8 / bits consecutive quads share one packed vector
//! (quad p in bits [bits p, bits (p + 1)) of every byte).
use crate::lct2::Fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    Scalar,
    Avx2,
    AvxVnni,
    Avx512Vnni,
    /// aarch64 without dot product (ARMv8.0: Cortex-A53 / A72)
    Neon,
    /// aarch64 with SDOT (ARMv8.2: Apple M1 and newer, Neoverse, Cortex-A55 / A75 and newer)
    NeonDot,
    /// aarch64 with SMMLA (Apple M2 and newer, Neoverse V1 / N2: Graviton 3 and newer)
    NeonI8mm,
}

#[cfg(target_arch = "aarch64")]
#[path = "kernels_neon.rs"]
mod arm;

static ISA: OnceLock<Isa> = OnceLock::new();
static THREADS: AtomicUsize = AtomicUsize::new(1);
static TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ACT_F16: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ACT_GROUP: AtomicUsize = AtomicUsize::new(0);

/// int8 activation scale granularity: 0 = one absmax scale per token, G (multiple of 64) = one scale per G channels.
pub fn set_act_group(g: usize) {
    assert!(g % 64 == 0, "activation group must be a multiple of 64");
    ACT_GROUP.store(g, Ordering::Relaxed);
}

/// Accuracy simulation of fp16 activations on the f32 kernel: round every GEMM input and output to fp16 (round to nearest even).
pub fn set_act_f16(on: bool) {
    ACT_F16.store(on, Ordering::Relaxed);
}

/// f32 -> nearest fp16 (round half to even, overflow to inf, subnormals kept) -> f32
pub fn f16_round(x: f32) -> f32 {
    crate::lct2::f16_to_f32(f32_to_f16_bits(x))
}

pub fn f32_to_f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut h = m >> shift;
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// Store ternary weights at 1.6 bits (5 trits per byte) and int3 at 3 bits (8 codes in 3 bytes) instead of 2 / 4 bits.
/// Each row block is unpacked into scratch once per GEMM call (bit-exact, a little slower). Set before loading.
pub fn set_tight(on: bool) {
    TIGHT.store(on, Ordering::Relaxed);
}

/// ternary: tight byte (5 trits, base 3) -> 5 two-bit codes (10 bits)
fn lut_t() -> &'static [u16; 256] {
    static L: OnceLock<[u16; 256]> = OnceLock::new();
    L.get_or_init(|| {
        let mut l = [0u16; 256];
        for (b, e) in l.iter_mut().enumerate().take(243) {
            let mut v = b;
            for r in 0..5 {
                *e |= ((v % 3) as u16) << (2 * r);
                v /= 3;
            }
        }
        l
    })
}

/// int3: 12 bits (4 three-bit codes) -> 16 bits (4 nibbles)
fn lut_3() -> &'static [u16] {
    static L: OnceLock<Vec<u16>> = OnceLock::new();
    L.get_or_init(|| (0..4096u32).map(|x| (0..4).map(|i| (((x >> (3 * i)) & 7) << (4 * i)) as u16).fold(0, |a, b| a | b)).collect())
}

/// Tightly packed copy of the per-row-block layout bytes.
struct Tight {
    bytes: Vec<u8>,
    /// tight bytes per row block
    stride: usize,
    ternary: bool,
}

impl Tight {
    /// lb: layout bytes of all row blocks, l: layout bytes per row block
    fn encode(lb: &[u8], l: usize, ternary: bool) -> Tight {
        let nrb = lb.len() / l;
        if ternary {
            let groups = (4 * l).div_ceil(20);
            let stride = groups * 4;
            let mut bytes = vec![0u8; nrb * stride];
            for rb in 0..nrb {
                let src = &lb[rb * l..(rb + 1) * l];
                let code = |j: usize| -> u32 { if j < 4 * l { ((src[j / 4] >> (2 * (j % 4))) & 3) as u32 } else { 0 } };
                for i in 0..groups * 4 {
                    let mut v = 0u32;
                    for r in (0..5).rev() {
                        v = v * 3 + code(5 * i + r);
                    }
                    bytes[rb * stride + i] = v as u8;
                }
            }
            Tight { bytes, stride, ternary }
        } else {
            let stride = l / 4 * 3;
            let mut bytes = vec![0u8; nrb * stride];
            for rb in 0..nrb {
                for g in 0..l / 4 {
                    let w = u32::from_le_bytes(lb[rb * l + 4 * g..rb * l + 4 * g + 4].try_into().unwrap());
                    let mut v = 0u32;
                    for i in 0..8 {
                        v |= ((w >> (4 * i)) & 7) << (3 * i);
                    }
                    bytes[rb * stride + 3 * g..rb * stride + 3 * g + 3].copy_from_slice(&v.to_le_bytes()[..3]);
                }
            }
            Tight { bytes, stride, ternary }
        }
    }

    /// scratch bytes needed per row block (layout bytes + write slack)
    fn scratch_len(&self, l: usize) -> usize {
        if self.ternary {
            self.stride / 4 * 5 + 8
        } else {
            l + 8
        }
    }

    /// unpack row block rb into out (>= scratch_len)
    #[inline]
    fn decode(&self, rb: usize, out: &mut [u8]) {
        let src = &self.bytes[rb * self.stride..(rb + 1) * self.stride];
        if self.ternary {
            let lut = lut_t();
            for (g, c) in src.chunks_exact(4).enumerate() {
                let v = lut[c[0] as usize] as u64
                    | (lut[c[1] as usize] as u64) << 10
                    | (lut[c[2] as usize] as u64) << 20
                    | (lut[c[3] as usize] as u64) << 30;
                out[5 * g..5 * g + 8].copy_from_slice(&v.to_le_bytes());
            }
        } else {
            let lut = lut_3();
            for (g, c) in src.chunks_exact(3).enumerate() {
                let v = c[0] as u32 | (c[1] as u32) << 8 | (c[2] as u32) << 16;
                let w = lut[(v & 0xFFF) as usize] as u32 | (lut[(v >> 12) as usize] as u32) << 16;
                out[4 * g..4 * g + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
    }
}

pub fn isa() -> Isa {
    *ISA.get_or_init(|| {
        let want = std::env::var("LCT_ISA").unwrap_or_default();
        #[cfg(target_arch = "x86_64")]
        {
            let a512 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni");
            let avnni = is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("avx2");
            let a2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            return match want.as_str() {
                "scalar" => Isa::Scalar,
                "avx2" if a2 => Isa::Avx2,
                "avxvnni" if avnni => Isa::AvxVnni,
                _ if a512 && (want.is_empty() || want == "avx512") => Isa::Avx512Vnni,
                _ if avnni && (want.is_empty() || want == "avxvnni") => Isa::AvxVnni,
                _ if a2 => Isa::Avx2,
                _ => Isa::Scalar,
            };
        }
        #[cfg(target_arch = "aarch64")]
        {
            let dot = std::arch::is_aarch64_feature_detected!("dotprod");
            return match want.as_str() {
                "scalar" => Isa::Scalar,
                "neon" => Isa::Neon,
                "dotprod" if dot => Isa::NeonDot,
                _ if dot && std::arch::is_aarch64_feature_detected!("i8mm") => Isa::NeonI8mm,
                _ if dot => Isa::NeonDot,
                _ => Isa::Neon,
            };
        }
        #[allow(unreachable_code)]
        {
            let _ = want;
            Isa::Scalar
        }
    })
}

pub fn threads() -> usize {
    THREADS.load(Ordering::Relaxed)
}

pub fn describe() -> String {
    format!("{:?}/threads{}", isa(), threads())
}

/// (rows per block NB, bytes per vector)
fn geometry(i: Isa) -> (usize, usize) {
    if i == Isa::Avx512Vnni {
        (16, 64)
    } else {
        (8, 32)
    }
}

pub struct Packed {
    pub n: usize,
    pub k: usize,
    pub kp: usize,
    nb: usize,
    vb: usize,
    nrb: usize,
    bits: u32,
    pq: usize,
    nqg: usize,
    off: i32,
    per_row: bool,
    ng: usize,
    data: Vec<u8>,
    /// per_row: [rb][l]; grouped: [rb][g][l] (padding rows / groups: 0)
    scales: Vec<f32>,
    isa: Isa,
    /// f32 activations (no activation quantization) instead of int8
    pub f32_act: bool,
    tight: Option<Tight>,
}

impl Packed {
    /// codes (n x k) in [-qmax, qmax]; scales n x (k / gs). None if the scale grouping has no packed kernel.
    pub fn new(codes: &[i8], scales: &[f32], gs: usize, fmt: Fmt, n: usize, k: usize) -> Option<Packed> {
        let isa = isa();
        let (nb, vb) = geometry(isa);
        let per_row = gs == k;
        if !per_row && gs != 64 {
            return None;
        }
        let bits: u32 = if fmt == Fmt::Ternary { 2 } else { 4 };
        let pq = (8 / bits) as usize;
        let kp = k.div_ceil(64) * 64;
        let nrb = n.div_ceil(nb);
        let nqg = kp / (4 * pq);
        let off = fmt.qmax();
        let mut data = vec![0u8; nrb * nqg * vb];
        for rb in 0..nrb {
            for qg in 0..nqg {
                for b in 0..vb {
                    let (l, i) = (b / 4, b % 4);
                    let row = rb * nb + l;
                    let mut byte = 0u8;
                    for p in 0..pq {
                        let kk = (qg * pq + p) * 4 + i;
                        let u = if row < n && kk < k { (codes[row * k + kk] as i32 + off) as u8 } else { off as u8 };
                        byte |= u << (bits as usize * p);
                    }
                    data[(rb * nqg + qg) * vb + b] = byte;
                }
            }
        }
        let ng = if per_row { 1 } else { kp / 64 };
        let mut sc = vec![0f32; nrb * ng * nb];
        for rb in 0..nrb {
            for l in 0..nb {
                let row = rb * nb + l;
                if row >= n {
                    continue;
                }
                if per_row {
                    sc[rb * nb + l] = scales[row];
                } else {
                    for g in 0..k / 64 {
                        sc[(rb * ng + g) * nb + l] = scales[row * (k / 64) + g];
                    }
                }
            }
        }
        let mut p = Packed { n, k, kp, nb, vb, nrb, bits, pq, nqg, off, per_row, ng, data, scales: sc, isa, f32_act: false, tight: None };
        if TIGHT.load(Ordering::Relaxed) && (fmt == Fmt::Ternary || fmt == Fmt::Int3) {
            p.tight = Some(Tight::encode(&p.data, p.rb_len(), fmt == Fmt::Ternary));
            p.data = Vec::new();
        }
        Some(p)
    }

    pub fn ram_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4 + self.tight.as_ref().map_or(0, |t| t.bytes.len())
    }

    /// layout bytes per row block
    fn rb_len(&self) -> usize {
        self.nqg * self.vb
    }

    /// scratch a kernel needs for `nrb_at_once` unpacked row blocks (0 if not tight)
    fn scratch_len(&self, nrb_at_once: usize) -> usize {
        self.tight.as_ref().map_or(0, |t| t.scratch_len(self.rb_len()) * nrb_at_once)
    }

    /// pointer to the layout bytes of row block rb; tight weights are unpacked into slot `slot` of scratch
    #[inline]
    fn rb_ptr(&self, rb: usize, scratch: &mut [u8], slot: usize) -> *const u8 {
        match &self.tight {
            None => unsafe { self.data.as_ptr().add(rb * self.rb_len()) },
            Some(t) => {
                let sl = t.scratch_len(self.rb_len());
                let out = &mut scratch[slot * sl..(slot + 1) * sl];
                t.decode(rb, out);
                out.as_ptr()
            }
        }
    }

    /// signed codes of row o (length k)
    pub fn row_codes(&self, o: usize, out: &mut [i8]) {
        let (rb, l) = (o / self.nb, o % self.nb);
        let mask = (1u8 << self.bits) - 1;
        let mut scratch = vec![0u8; self.scratch_len(1)];
        let base = self.rb_ptr(rb, &mut scratch, 0);
        for kk in 0..self.k {
            let (qg, p, i) = (kk / (4 * self.pq), (kk / 4) % self.pq, kk % 4);
            let byte = unsafe { *base.add(qg * self.vb + l * 4 + i) };
            out[kk] = (((byte >> (self.bits as usize * p)) & mask) as i32 - self.off) as i8;
        }
    }

    fn scale(&self, o: usize, kk: usize) -> f32 {
        let (rb, l) = (o / self.nb, o % self.nb);
        if self.per_row {
            self.scales[rb * self.nb + l]
        } else {
            self.scales[(rb * self.ng + kk / 64) * self.nb + l]
        }
    }

    /// dequantized row o (f32, length k), reusing caller's tight-unpack scratch buffer (no heap alloc).
    pub fn row_f32_scratch(&self, o: usize, scratch: &mut Vec<u8>, out: &mut [f32]) {
        let (rb, l) = (o / self.nb, o % self.nb);
        let sl = self.scratch_len(1);
        if scratch.len() < sl {
            scratch.resize(sl, 0);
        }
        let base = self.rb_ptr(rb, scratch, 0);
        let vb = self.vb;
        let off = self.off;
        if self.bits == 4 && self.k % 64 == 0 {
            // Fast path for 4-bit (int3 / int4, PQ = 2): each qg has 4 bytes at base + qg*vb + l*4 holding 8 codes (lo/hi nibbles).
            let mut kk = 0usize;
            let mut qg = 0usize;
            while kk < self.k {
                let s = self.scale(o, kk);
                let end = (kk + 64).min(self.k);
                while kk < end {
                    let w32 = unsafe { (base.add(qg * vb + l * 4) as *const u32).read_unaligned() };
                    let b0 = (w32 & 0xFF) as i32;
                    let b1 = ((w32 >> 8) & 0xFF) as i32;
                    let b2 = ((w32 >> 16) & 0xFF) as i32;
                    let b3 = (w32 >> 24) as i32;
                    unsafe {
                        *out.get_unchecked_mut(kk) = ((b0 & 15) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 1) = ((b1 & 15) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 2) = ((b2 & 15) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 3) = ((b3 & 15) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 4) = ((b0 >> 4) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 5) = ((b1 >> 4) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 6) = ((b2 >> 4) - off) as f32 * s;
                        *out.get_unchecked_mut(kk + 7) = ((b3 >> 4) - off) as f32 * s;
                    }
                    kk += 8;
                    qg += 1;
                }
            }
            return;
        }
        let mask = (1u8 << self.bits) - 1;
        for kk in 0..self.k {
            let (qg, p, i) = (kk / (4 * self.pq), (kk / 4) % self.pq, kk % 4);
            let byte = unsafe { *base.add(qg * vb + l * 4 + i) };
            let q = (((byte >> (self.bits as usize * p)) & mask) as i32 - off) as i8;
            out[kk] = q as f32 * self.scale(o, kk);
        }
    }

    /// dequantized row o (f32, length k)
    pub fn row_f32(&self, o: usize, _codes: &mut [i8], out: &mut [f32]) {
        let mut scratch = Vec::new();
        self.row_f32_scratch(o, &mut scratch, out);
    }

    pub fn forward(&self, x: &[f32], t: usize, bias: Option<&[f32]>, y: &mut [f32]) {
        if self.f32_act {
            let _p = crate::prof::scope(".gemm_f32");
            if ACT_F16.load(Ordering::Relaxed) {
                let xh: Vec<f32> = x[..t * self.k].iter().map(|&v| f16_round(v)).collect();
                self.gemm_f32(&xh, t, bias, y);
                for v in y[..t * self.n].iter_mut() {
                    *v = f16_round(*v);
                }
                return;
            }
            return self.gemm_f32(x, t, bias, y);
        }
        with_qact(|a| {
            {
                let _p = crate::prof::scope(".quant");
                a.quantize(x, t, self.k, self.kp);
            }
            let _p = crate::prof::scope(".gemm");
            self.gemm(a, t, bias, y);
        })
    }

    /// True when the int8 per-token fast path (ag == 0, k == kp, AVX-512/SIMD) is active so callers can fuse activation + quantize.
    #[inline]
    pub fn can_fuse_qact(&self) -> bool {
        !self.f32_act && self.k == self.kp && ACT_GROUP.load(Ordering::Relaxed) == 0
    }

    /// Fused forward: caller populates `t` rows of `QAct` via `fill(a)` (with `a.prepare(t, k, kp)`), then runs `gemm`.
    pub fn forward_fused(&self, t: usize, bias: Option<&[f32]>, y: &mut [f32], fill: impl FnOnce(&mut QAct)) {
        with_qact(|a| {
            a.prepare(t, self.k, self.kp);
            fill(a);
            let _p = crate::prof::scope(".gemm");
            self.gemm(a, t, bias, y);
        })
    }

    pub fn gemm(&self, a: &QAct, t: usize, bias: Option<&[f32]>, y: &mut [f32]) {
        if t == 0 {
            return;
        }
        let nth = crate::pool::active_threads(threads()).min(self.nrb / 2).max(1);
        if nth <= 1 || t * self.n * self.k < 262_144 {
            self.gemm_rbs(a, t, 0, self.nrb, bias, y.as_mut_ptr());
            return;
        }
        let y_addr = y.as_mut_ptr() as usize;
        let per = self.nrb.div_ceil(nth);
        crate::pool::parallel_for(nth, |th, _| {
            let (r0, r1) = (th * per, ((th + 1) * per).min(self.nrb));
            if r0 < r1 {
                self.gemm_rbs(a, t, r0, r1, bias, y_addr as *mut f32);
            }
        });
    }

    fn gemm_rbs(&self, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            match self.isa {
                Isa::Avx512Vnni => return x86::gemm_avx512(self, a, t, rb0, rb1, bias, y),
                Isa::AvxVnni => return x86::gemm_avxvnni(self, a, t, rb0, rb1, bias, y),
                Isa::Avx2 => return x86::gemm_avx2(self, a, t, rb0, rb1, bias, y),
                _ => {}
            }
        }
        // one activation scale per token only; the per-group kernel of --act-group stays scalar here
        #[cfg(target_arch = "aarch64")]
        unsafe {
            match self.isa {
                Isa::NeonI8mm if a.ag == 0 => return arm::gemm_i8mm(self, a, t, rb0, rb1, bias, y),
                Isa::NeonDot if a.ag == 0 => return arm::gemm_dotprod(self, a, t, rb0, rb1, bias, y),
                Isa::Neon if a.ag == 0 => return arm::gemm_neon(self, a, t, rb0, rb1, bias, y),
                _ => {}
            }
        }
        self.gemm_scalar(a, t, rb0, rb1, bias, y)
    }

    /// f32 activations x packed weights: x padded to kp per token, then row blocks (threads split row blocks).
    pub fn gemm_f32(&self, x: &[f32], t: usize, bias: Option<&[f32]>, y: &mut [f32]) {
        if t == 0 {
            return;
        }
        let kp = self.kp;
        let xp: std::borrow::Cow<[f32]> = if kp == self.k {
            std::borrow::Cow::Borrowed(&x[..t * kp])
        } else {
            let mut v = vec![0f32; t * kp];
            for ti in 0..t {
                v[ti * kp..ti * kp + self.k].copy_from_slice(&x[ti * self.k..(ti + 1) * self.k]);
            }
            std::borrow::Cow::Owned(v)
        };
        let nth = crate::pool::active_threads(threads()).min(self.nrb / 2).max(1);
        let yp = SendPtr(y.as_mut_ptr());
        let run = |r0: usize, r1: usize, yp: SendPtr| {
            #[cfg(target_arch = "x86_64")]
            unsafe {
                match self.isa {
                    Isa::Avx512Vnni => return x86::gemmf_avx512(self, &xp, t, r0, r1, bias, yp.0),
                    Isa::AvxVnni | Isa::Avx2 => return x86::gemmf_avx2(self, &xp, t, r0, r1, bias, yp.0),
                    _ => {}
                }
            }
            self.gemmf_scalar(&xp, t, r0, r1, bias, yp.0)
        };
        if nth <= 1 {
            run(0, self.nrb, yp);
            return;
        }
        let per = self.nrb.div_ceil(nth);
        crate::pool::parallel_for(nth, |th, _| {
            let (r0, r1) = (th * per, ((th + 1) * per).min(self.nrb));
            if r0 < r1 {
                run(r0, r1, yp);
            }
        });
    }

    fn gemmf_scalar(&self, x: &[f32], t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        let kp = self.kp;
        let mut q = vec![0i8; self.k];
        for o in rb0 * self.nb..(rb1 * self.nb).min(self.n) {
            self.row_codes(o, &mut q);
            for ti in 0..t {
                let xr = &x[ti * kp..ti * kp + self.k];
                let gl = if self.per_row { self.k } else { 64 };
                let mut s = 0f32;
                for g0 in (0..self.k).step_by(gl) {
                    let mut acc = 0f32;
                    for j in g0..(g0 + gl).min(self.k) {
                        acc = crate::linear::fma(xr[j], q[j] as f32, acc);
                    }
                    s += acc * self.scale(o, g0);
                }
                unsafe { *y.add(ti * self.n + o) = s + bias.map_or(0.0, |b| b[o]) };
            }
        }
    }

    fn gemm_scalar(&self, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        let kp = self.kp;
        let mut q = vec![0i8; self.k];
        for o in rb0 * self.nb..(rb1 * self.nb).min(self.n) {
            self.row_codes(o, &mut q);
            for ti in 0..t {
                let xq = &a.xq[ti * kp..ti * kp + self.k];
                let mut s = 0f32;
                let gl = if !self.per_row { 64 } else if a.ag > 0 { a.ag } else { self.k };
                for g0 in (0..self.k).step_by(gl) {
                    let mut acc = 0i32;
                    for j in g0..(g0 + gl).min(self.k) {
                        acc += q[j] as i32 * xq[j] as i32;
                    }
                    // same operation order as the SIMD kernels (fma per group), so every ISA gives identical floats
                    s = if a.ag == 0 {
                        s + acc as f32 * self.scale(o, g0)
                    } else if self.per_row {
                        (acc as f32).mul_add(a.sxg[ti * a.nag + g0 / a.ag], s)
                    } else {
                        (acc as f32).mul_add(self.scale(o, g0) * a.sxg[ti * a.nag + g0 / a.ag], s)
                    };
                }
                let v = if a.ag == 0 {
                    s * a.sx[ti]
                } else if self.per_row {
                    s * self.scale(o, 0)
                } else {
                    s
                };
                unsafe { *y.add(ti * self.n + o) = v + bias.map_or(0.0, |b| b[o]) };
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

fn with_qact<R>(f: impl FnOnce(&mut QAct) -> R) -> R {
    thread_local! {
        static QA: std::cell::RefCell<QAct> = std::cell::RefCell::new(QAct::default());
    }
    QA.with(|qa| f(&mut qa.borrow_mut()))
}

/// int8 activations, padded to kp per token, with per-64 group sums.
#[derive(Default)]
pub struct QAct {
    pub kp: usize,
    pub xq: Vec<i8>,
    pub sx: Vec<f32>,
    pub gsum: Vec<i32>,
    pub tsum: Vec<i32>,
    /// activation group (0 = per token); with groups: sxg / asum per (token, group), sx unused
    pub ag: usize,
    pub nag: usize,
    pub sxg: Vec<f32>,
    pub asum: Vec<i32>,
}

impl QAct {
    pub fn prepare(&mut self, t: usize, _k: usize, kp: usize) {
        self.kp = kp;
        self.ag = 0;
        self.nag = 0;
        let xq_len = t * kp;
        if self.xq.len() < xq_len {
            self.xq.resize(xq_len, 0);
        }
        if self.sx.len() < t {
            self.sx.resize(t, 0.0);
        }
        let ng = kp / 64;
        let gs_len = t * ng;
        if self.gsum.len() < gs_len {
            self.gsum.resize(gs_len, 0);
        }
        if self.tsum.len() < t {
            self.tsum.resize(t, 0);
        }
    }

    /// Quantize row `ti` from `xr` (length == kp, multiple of 64) when `amax` is already computed.
    #[inline]
    pub fn quantize_row_with_amax(&mut self, ti: usize, xr: &[f32], amax: f32) {
        let kp = self.kp;
        let ng = kp / 64;
        let q = &mut self.xq[ti * kp..(ti + 1) * kp];
        let gs = &mut self.gsum[ti * ng..(ti + 1) * ng];
        #[cfg(target_arch = "x86_64")]
        if kp % 64 == 0 && isa() == Isa::Avx512Vnni {
            let (sc, sum) = unsafe { x86::quantize_row_512_amax(xr, amax, q, gs) };
            self.sx[ti] = sc;
            self.tsum[ti] = sum;
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if isa() != Isa::Scalar {
            let (sc, sum) = unsafe { arm::quantize(xr, Some(amax), q, gs) };
            self.sx[ti] = sc;
            self.tsum[ti] = sum;
            return;
        }
        let (sc, sum) = quantize_chunk(xr, q, gs);
        self.sx[ti] = sc;
        self.tsum[ti] = sum;
    }

    pub fn quantize(&mut self, x: &[f32], t: usize, k: usize, kp: usize) {
        let g = ACT_GROUP.load(Ordering::Relaxed);
        let ag = if g > 0 && g < k && k % g == 0 { g } else { 0 };
        self.kp = kp;
        self.ag = ag;
        let xq_len = t * kp;
        if self.xq.len() < xq_len {
            self.xq.resize(xq_len, 0);
        }
        if self.sx.len() < t {
            self.sx.resize(t, 0.0);
        }
        let ng = kp / 64;
        let gs_len = t * ng;
        if self.gsum.len() < gs_len {
            self.gsum.resize(gs_len, 0);
        }
        if self.tsum.len() < t {
            self.tsum.resize(t, 0);
        }
        let (cl, nc) = if ag > 0 { (ag, k / ag) } else { (k, 1) };
        self.nag = if ag > 0 { nc } else { 0 };
        let sxg_len = t * nc;
        if self.sxg.len() < sxg_len {
            self.sxg.resize(sxg_len, 0.0);
        }
        if self.asum.len() < sxg_len {
            self.asum.resize(sxg_len, 0);
        }
        for ti in 0..t {
            if kp > k {
                for v in &mut self.xq[ti * kp + k..(ti + 1) * kp] {
                    *v = 0;
                }
                let g_used = k.div_ceil(64);
                for v in &mut self.gsum[ti * ng + g_used..(ti + 1) * ng] {
                    *v = 0;
                }
            }
            let mut tot = 0i32;
            for c in 0..nc {
                let xr = &x[ti * k + c * cl..ti * k + (c + 1) * cl];
                let q = &mut self.xq[ti * kp + c * cl..ti * kp + (c + 1) * cl];
                let gs = &mut self.gsum[ti * ng + c * cl / 64..ti * ng + (c * cl + cl).div_ceil(64)];
                let (sc, sum) = quantize_chunk(xr, q, gs);
                self.sxg[ti * nc + c] = sc;
                self.asum[ti * nc + c] = sum;
                tot += sum;
            }
            self.sx[ti] = self.sxg[ti * nc];
            self.tsum[ti] = tot;
        }
    }
}

/// int8 codes of one chunk (absmax / 127, round half to even) + its per-64 sums; chunk starts on a 64 boundary. -> (scale, sum)
fn quantize_chunk(xr: &[f32], q: &mut [i8], gsum: &mut [i32]) -> (f32, i32) {
    #[cfg(target_arch = "x86_64")]
    {
        let i = isa();
        if xr.len() % 64 == 0 && i == Isa::Avx512Vnni {
            return unsafe { x86::quantize_row_512(xr, q, gsum) };
        }
        if xr.len() % 32 == 0 && i != Isa::Scalar {
            return unsafe { x86::quantize_row(xr, q, gsum) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if isa() != Isa::Scalar {
        return unsafe { arm::quantize(xr, None, q, gsum) };
    }
    let mut amax = 0f32;
    for &v in xr {
        amax = amax.max(v.abs());
    }
    for g in gsum.iter_mut() {
        *g = 0;
    }
    if amax == 0.0 || !amax.is_finite() {
        for v in q.iter_mut() {
            *v = 0;
        }
        return (0.0, 0);
    }
    let inv = 127.0 / amax;
    let mut tot = 0i32;
    for j in 0..xr.len() {
        let v = (xr[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        q[j] = v;
        gsum[j / 64] += v as i32;
        tot += v as i32;
    }
    (amax / 127.0, tot)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Packed, QAct};
    use std::arch::x86_64::*;

    /// One token: int8 codes (absmax / 127, round half to even), per-64 group sums (k multiple of 32; groups past k untouched = 0).
    /// Same arithmetic as the scalar path, so the codes are bit-identical. Returns (scale, total sum).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_row(xr: &[f32], q: &mut [i8], gsum: &mut [i32]) -> (f32, i32) {
        let k = xr.len();
        let absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        let mut m = _mm256_setzero_ps();
        for j in (0..k).step_by(8) {
            m = _mm256_max_ps(m, _mm256_and_ps(_mm256_loadu_ps(xr.as_ptr().add(j)), absm));
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), m);
        let amax = lanes.iter().fold(0f32, |a, &b| a.max(b));
        if amax == 0.0 || !amax.is_finite() {
            for v in q.iter_mut() {
                *v = 0;
            }
            for g in gsum.iter_mut() {
                *g = 0;
            }
            return (0.0, 0);
        }
        let inv = _mm256_set1_ps(127.0 / amax);
        let (lo, hi) = (_mm256_set1_ps(-127.0), _mm256_set1_ps(127.0));
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut tot = 0i32;
        let mut gacc = _mm256_setzero_si256();
        for j in (0..k).step_by(32) {
            let mut v = [_mm256_setzero_si256(); 4];
            for (u, vu) in v.iter_mut().enumerate() {
                let f = _mm256_mul_ps(_mm256_loadu_ps(xr.as_ptr().add(j + 8 * u)), inv);
                let r = _mm256_round_ps(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                *vu = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(r, lo), hi));
                gacc = _mm256_add_epi32(gacc, *vu);
            }
            let p16a = _mm256_packs_epi32(v[0], v[1]);
            let p16b = _mm256_packs_epi32(v[2], v[3]);
            let p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
            _mm256_storeu_si256(q.as_mut_ptr().add(j) as *mut __m256i, p8);
            if (j + 32) % 64 == 0 || j + 32 == k {
                let mut g = [0i32; 8];
                _mm256_storeu_si256(g.as_mut_ptr() as *mut __m256i, gacc);
                let gs: i32 = g.iter().sum();
                gsum[j / 64] = gs;
                tot += gs;
                gacc = _mm256_setzero_si256();
            }
        }
        (amax / 127.0, tot)
    }

    /// AVX-512 quantize when amax is already known (1 pass over L1-hot xr).
    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub unsafe fn quantize_row_512_amax(xr: &[f32], amax: f32, q: &mut [i8], gsum: &mut [i32]) -> (f32, i32) {
        let k = xr.len();
        if amax == 0.0 || !amax.is_finite() {
            q.fill(0);
            gsum.fill(0);
            return (0.0, 0);
        }
        let inv = _mm512_set1_ps(127.0 / amax);
        let (lo, hi) = (_mm512_set1_ps(-127.0), _mm512_set1_ps(127.0));
        let mut tot = 0i32;
        let mut j = 0;
        while j < k {
            let f0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(j)), inv), lo), hi);
            let f1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(j + 16)), inv), lo), hi);
            let f2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(j + 32)), inv), lo), hi);
            let f3 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(xr.as_ptr().add(j + 48)), inv), lo), hi);
            let i0 = _mm512_cvt_roundps_epi32(f0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let i1 = _mm512_cvt_roundps_epi32(f1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let i2 = _mm512_cvt_roundps_epi32(f2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            let i3 = _mm512_cvt_roundps_epi32(f3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(q.as_mut_ptr().add(j) as *mut __m128i, _mm512_cvtepi32_epi8(i0));
            _mm_storeu_si128(q.as_mut_ptr().add(j + 16) as *mut __m128i, _mm512_cvtepi32_epi8(i1));
            _mm_storeu_si128(q.as_mut_ptr().add(j + 32) as *mut __m128i, _mm512_cvtepi32_epi8(i2));
            _mm_storeu_si128(q.as_mut_ptr().add(j + 48) as *mut __m128i, _mm512_cvtepi32_epi8(i3));
            let s01 = _mm512_add_epi32(i0, i1);
            let s23 = _mm512_add_epi32(i2, i3);
            let gs = _mm512_reduce_add_epi32(_mm512_add_epi32(s01, s23));
            *gsum.get_unchecked_mut(j / 64) = gs;
            tot += gs;
            j += 64;
        }
        (amax / 127.0, tot)
    }

    /// AVX-512 version of quantize_row (k multiple of 64): bit-identical codes and per-64 sums.
    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub unsafe fn quantize_row_512(xr: &[f32], q: &mut [i8], gsum: &mut [i32]) -> (f32, i32) {
        let k = xr.len();
        let absm = _mm512_set1_epi32(0x7fff_ffff);
        let mut m0 = _mm512_setzero_ps();
        let mut m1 = _mm512_setzero_ps();
        let mut j = 0;
        while j + 32 <= k {
            let v0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(xr.as_ptr().add(j))), absm));
            let v1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(xr.as_ptr().add(j + 16))), absm));
            m0 = _mm512_max_ps(m0, v0);
            m1 = _mm512_max_ps(m1, v1);
            j += 32;
        }
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
        quantize_row_512_amax(xr, amax, q, gsum)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma")]
    pub unsafe fn gemm_avx512(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        if a.ag == 0 {
            match (p.bits, p.per_row) {
                (2, true) => k512::<2, 4, false>(p, a, t, rb0, rb1, bias, y),
                (2, false) => k512::<2, 4, true>(p, a, t, rb0, rb1, bias, y),
                (4, true) => k512::<4, 2, false>(p, a, t, rb0, rb1, bias, y),
                _ => k512::<4, 2, true>(p, a, t, rb0, rb1, bias, y),
            }
        } else {
            match (p.bits, p.per_row) {
                (2, true) => k512_ag::<2, 4, false>(p, a, t, rb0, rb1, bias, y),
                (2, false) => k512_ag::<2, 4, true>(p, a, t, rb0, rb1, bias, y),
                (4, true) => k512_ag::<4, 2, false>(p, a, t, rb0, rb1, bias, y),
                _ => k512_ag::<4, 2, true>(p, a, t, rb0, rb1, bias, y),
            }
        }
    }

    #[inline(always)]
    unsafe fn unpack512<const BITS: u32>(v: __m512i, pp: usize, mask: __m512i) -> __m512i {
        let sh = if BITS == 2 {
            match pp {
                0 => v,
                1 => _mm512_srli_epi16(v, 2),
                2 => _mm512_srli_epi16(v, 4),
                _ => _mm512_srli_epi16(v, 6),
            }
        } else {
            match pp {
                0 => v,
                _ => _mm512_srli_epi16(v, 4),
            }
        };
        _mm512_and_si512(sh, mask)
    }

    #[inline(always)]
    unsafe fn k512<const BITS: u32, const PQ: usize, const GROUPED: bool>(
        p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32,
    ) {
        // Fast GEMV path for t == 1 (e.g. RNN-T out / pred_proj): 4 row blocks at once to saturate both VNNI pipes
        if t == 1 {
            let mut scratch = vec![0u8; p.scratch_len(4)];
            let mut rb = rb0;
            while rb + 4 <= rb1 {
                let w0 = p.rb_ptr(rb, &mut scratch, 0);
                let w1 = p.rb_ptr(rb + 1, &mut scratch, 1);
                let w2 = p.rb_ptr(rb + 2, &mut scratch, 2);
                let w3 = p.rb_ptr(rb + 3, &mut scratch, 3);
                if GROUPED {
                    tile512_grp::<BITS, PQ, 1, 4, 2>(p, a, 0, rb, [w0, w1, w2, w3], bias, y);
                } else {
                    tile512_row::<BITS, PQ, 1, 4, 2>(p, a, 0, rb, [w0, w1, w2, w3], bias, y);
                }
                rb += 4;
            }
            while rb < rb1 {
                let w0 = p.rb_ptr(rb, &mut scratch, 0);
                if GROUPED {
                    tile512_grp::<BITS, PQ, 1, 1, 2>(p, a, 0, rb, [w0], bias, y);
                } else {
                    tile512_row::<BITS, PQ, 1, 1, 2>(p, a, 0, rb, [w0], bias, y);
                }
                rb += 1;
            }
            return;
        }
        let mut scratch = vec![0u8; p.scratch_len(2)];
        // L1 activation blocking when weights are already unpacked (not tight): keep active a.xq slice <= 32 KiB in L1d
        let t_blk = if p.tight.is_some() {
            t
        } else {
            let max_t = (32768 / p.kp.max(1)).max(8);
            (max_t / 8 * 8).max(8)
        };
        let mut tb0 = 0;
        while tb0 < t {
            let tb1 = (tb0 + t_blk).min(t);
            let mut rb = rb0;
            while rb + 2 <= rb1 {
                let w0 = p.rb_ptr(rb, &mut scratch, 0);
                let w1 = p.rb_ptr(rb + 1, &mut scratch, 1);
                let mut t0 = tb0;
                if GROUPED {
                    while t0 + 6 <= tb1 {
                        tile512_grp::<BITS, PQ, 6, 2, 1>(p, a, t0, rb, [w0, w1], bias, y);
                        t0 += 6;
                    }
                    while t0 + 4 <= tb1 {
                        tile512_grp::<BITS, PQ, 4, 2, 1>(p, a, t0, rb, [w0, w1], bias, y);
                        t0 += 4;
                    }
                    if t0 + 2 <= tb1 {
                        tile512_grp::<BITS, PQ, 2, 2, 2>(p, a, t0, rb, [w0, w1], bias, y);
                        t0 += 2;
                    }
                    if t0 < tb1 {
                        tile512_grp::<BITS, PQ, 1, 2, 2>(p, a, t0, rb, [w0, w1], bias, y);
                    }
                } else {
                    while t0 + 8 <= tb1 {
                        tile512_row::<BITS, PQ, 8, 2, 1>(p, a, t0, rb, [w0, w1], bias, y);
                        t0 += 8;
                    }
                    if t0 + 4 <= tb1 {
                        tile512_row::<BITS, PQ, 4, 2, 2>(p, a, t0, rb, [w0, w1], bias, y);
                        t0 += 4;
                    }
                    if t0 + 2 <= tb1 {
                        tile512_row::<BITS, PQ, 2, 2, 2>(p, a, t0, rb, [w0, w1], bias, y);
                        t0 += 2;
                    }
                    if t0 < tb1 {
                        tile512_row::<BITS, PQ, 1, 2, 2>(p, a, t0, rb, [w0, w1], bias, y);
                    }
                }
                rb += 2;
            }
            if rb < rb1 {
                let w0 = p.rb_ptr(rb, &mut scratch, 0);
                let mut t0 = tb0;
                if GROUPED {
                    while t0 + 4 <= tb1 {
                        tile512_grp::<BITS, PQ, 4, 1, 2>(p, a, t0, rb, [w0], bias, y);
                        t0 += 4;
                    }
                    while t0 < tb1 {
                        tile512_grp::<BITS, PQ, 1, 1, 2>(p, a, t0, rb, [w0], bias, y);
                        t0 += 1;
                    }
                } else {
                    while t0 + 8 <= tb1 {
                        tile512_row::<BITS, PQ, 8, 1, 1>(p, a, t0, rb, [w0], bias, y);
                        t0 += 8;
                    }
                    while t0 < tb1 {
                        tile512_row::<BITS, PQ, 1, 1, 2>(p, a, t0, rb, [w0], bias, y);
                        t0 += 1;
                    }
                }
            }
            tb0 = tb1;
        }
    }

    /// Per-row scales, ag == 0: zero float accumulators in inner loop, zero branches, zero divs.
    #[inline(always)]
    unsafe fn tile512_row<const BITS: u32, const PQ: usize, const TB: usize, const RB: usize, const NACC: usize>(
        p: &Packed, a: &QAct, t0: usize, rb: usize, wbase: [*const u8; RB], bias: Option<&[f32]>, y: *mut f32,
    ) {
        let mask = _mm512_set1_epi8(((1u32 << BITS) - 1) as i8);
        let kp = p.kp;
        let mut acc = [[[_mm512_setzero_si512(); RB]; TB]; NACC];
        let xb: [*const u8; TB] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + j) * kp) as *const u8);
        let mut qg = 0;
        let nqg = p.nqg;
        while qg < nqg {
            let v: [__m512i; RB] = core::array::from_fn(|r| _mm512_loadu_si512(wbase[r].add(qg * 64) as *const _));
            for pp in 0..PQ {
                let w: [__m512i; RB] = core::array::from_fn(|r| unpack512::<BITS>(v[r], pp, mask));
                let kq = qg * PQ + pp;
                let ai = if NACC == 2 { pp & 1 } else { 0 };
                for j in 0..TB {
                    let xv = _mm512_set1_epi32((xb[j].add(kq * 4) as *const i32).read_unaligned());
                    for r in 0..RB {
                        acc[ai][j][r] = _mm512_dpbusd_epi32(acc[ai][j][r], w[r], xv);
                    }
                }
            }
            qg += 1;
        }
        let sv: [__m512; RB] = core::array::from_fn(|r| _mm512_loadu_ps(p.scales.as_ptr().add((rb + r) * 16)));
        let masks: [__mmask16; RB] = core::array::from_fn(|r| {
            let row0 = (rb + r) * 16;
            if row0 + 16 <= p.n { 0xFFFF } else { ((1u32 << (p.n - row0)) - 1) as __mmask16 }
        });
        let bv: [__m512; RB] = core::array::from_fn(|r| match bias {
            Some(b) => _mm512_maskz_loadu_ps(masks[r], b.as_ptr().add((rb + r) * 16)),
            None => _mm512_setzero_ps(),
        });
        for j in 0..TB {
            let ti = t0 + j;
            let sx = _mm512_set1_ps(*a.sx.get_unchecked(ti));
            let corr = _mm512_set1_epi32(p.off * *a.tsum.get_unchecked(ti));
            for r in 0..RB {
                let row0 = (rb + r) * 16;
                let s = if NACC == 2 { _mm512_add_epi32(acc[0][j][r], acc[1][j][r]) } else { acc[0][j][r] };
                let mut out = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, corr)), sv[r]), sx);
                if bias.is_some() {
                    out = _mm512_add_ps(out, bv[r]);
                }
                _mm512_mask_storeu_ps(y.add(ti * p.n + row0), masks[r], out);
            }
        }
    }

    /// Grouped scales (gs = 64), ag == 0: explicit outer loop over groups g, zero divs/modulos.
    #[inline(always)]
    unsafe fn tile512_grp<const BITS: u32, const PQ: usize, const TB: usize, const RB: usize, const NACC: usize>(
        p: &Packed, a: &QAct, t0: usize, rb: usize, wbase: [*const u8; RB], bias: Option<&[f32]>, y: *mut f32,
    ) {
        let mask = _mm512_set1_epi8(((1u32 << BITS) - 1) as i8);
        let kp = p.kp;
        let ngx = kp / 64;
        let qpg = 16 / PQ;
        let mut accf = [[_mm512_setzero_ps(); RB]; TB];
        let xb: [*const u8; TB] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + j) * kp) as *const u8);
        for g in 0..p.ng {
            let mut acc = [[[_mm512_setzero_si512(); RB]; TB]; NACC];
            let qg0 = g * qpg;
            for q in 0..qpg {
                let qg = qg0 + q;
                let v: [__m512i; RB] = core::array::from_fn(|r| _mm512_loadu_si512(wbase[r].add(qg * 64) as *const _));
                for pp in 0..PQ {
                    let w: [__m512i; RB] = core::array::from_fn(|r| unpack512::<BITS>(v[r], pp, mask));
                    let kq = qg * PQ + pp;
                    let ai = if NACC == 2 { pp & 1 } else { 0 };
                    for j in 0..TB {
                        let xv = _mm512_set1_epi32((xb[j].add(kq * 4) as *const i32).read_unaligned());
                        for r in 0..RB {
                            acc[ai][j][r] = _mm512_dpbusd_epi32(acc[ai][j][r], w[r], xv);
                        }
                    }
                }
            }
            let sv: [__m512; RB] = core::array::from_fn(|r| _mm512_loadu_ps(p.scales.as_ptr().add(((rb + r) * p.ng + g) * 16)));
            for j in 0..TB {
                let corr = _mm512_set1_epi32(p.off * *a.gsum.get_unchecked((t0 + j) * ngx + g));
                for r in 0..RB {
                    let s = if NACC == 2 { _mm512_add_epi32(acc[0][j][r], acc[1][j][r]) } else { acc[0][j][r] };
                    accf[j][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, corr)), sv[r], accf[j][r]);
                }
            }
        }
        let masks: [__mmask16; RB] = core::array::from_fn(|r| {
            let row0 = (rb + r) * 16;
            if row0 + 16 <= p.n { 0xFFFF } else { ((1u32 << (p.n - row0)) - 1) as __mmask16 }
        });
        let bv: [__m512; RB] = core::array::from_fn(|r| match bias {
            Some(b) => _mm512_maskz_loadu_ps(masks[r], b.as_ptr().add((rb + r) * 16)),
            None => _mm512_setzero_ps(),
        });
        for j in 0..TB {
            let ti = t0 + j;
            let sx = _mm512_set1_ps(*a.sx.get_unchecked(ti));
            for r in 0..RB {
                let row0 = (rb + r) * 16;
                let mut out = _mm512_mul_ps(accf[j][r], sx);
                if bias.is_some() {
                    out = _mm512_add_ps(out, bv[r]);
                }
                _mm512_mask_storeu_ps(y.add(ti * p.n + row0), masks[r], out);
            }
        }
    }

    #[inline(always)]
    unsafe fn k512_ag<const BITS: u32, const PQ: usize, const GROUPED: bool>(
        p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32,
    ) {
        let mut scratch = vec![0u8; p.scratch_len(2)];
        let mut rb = rb0;
        while rb < rb1 {
            let rbn = (rb1 - rb).min(2);
            let w0 = p.rb_ptr(rb, &mut scratch, 0);
            let w1 = if rbn == 2 { p.rb_ptr(rb + 1, &mut scratch, 1) } else { w0 };
            let mut t0 = 0;
            while t0 < t {
                let nt = (t - t0).min(4);
                if nt == 4 && rbn == 2 {
                    tile512_ag::<BITS, PQ, GROUPED, 4, 2>(p, a, t0, rb, [w0, w1], bias, y);
                } else if nt == 4 {
                    tile512_ag::<BITS, PQ, GROUPED, 4, 1>(p, a, t0, rb, [w0], bias, y);
                } else {
                    for j in 0..nt {
                        for r in 0..rbn {
                            tile512_ag::<BITS, PQ, GROUPED, 1, 1>(p, a, t0 + j, rb + r, [[w0, w1][r]], bias, y);
                        }
                    }
                }
                t0 += nt;
            }
            rb += rbn;
        }
    }

    /// Activation-grouped path (--act-group G > 0): step outer loop by group, zero divs inside inner loop.
    #[inline(always)]
    unsafe fn tile512_ag<const BITS: u32, const PQ: usize, const GROUPED: bool, const TB: usize, const RB: usize>(
        p: &Packed, a: &QAct, t0: usize, rb: usize, wbase: [*const u8; RB], bias: Option<&[f32]>, y: *mut f32,
    ) {
        let mask = _mm512_set1_epi8(((1u32 << BITS) - 1) as i8);
        let kp = p.kp;
        let ngx = kp / 64;
        let qpg = 16 / PQ;
        let (ag, nag) = (a.ag, a.nag);
        let agq = ag / (4 * PQ);
        let g_per_ag = ag / 64;
        let mut accf = [[_mm512_setzero_ps(); RB]; TB];
        let xb: [*const u8; TB] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + j) * kp) as *const u8);
        if GROUPED {
            for g in 0..p.ng {
                let mut acc = [[[_mm512_setzero_si512(); RB]; TB]; 2];
                let qg0 = g * qpg;
                for q in 0..qpg {
                    let qg = qg0 + q;
                    let v: [__m512i; RB] = core::array::from_fn(|r| _mm512_loadu_si512(wbase[r].add(qg * 64) as *const _));
                    for pp in 0..PQ {
                        let w: [__m512i; RB] = core::array::from_fn(|r| unpack512::<BITS>(v[r], pp, mask));
                        let kq = qg * PQ + pp;
                        for j in 0..TB {
                            let xv = _mm512_set1_epi32((xb[j].add(kq * 4) as *const i32).read_unaligned());
                            for r in 0..RB {
                                acc[pp & 1][j][r] = _mm512_dpbusd_epi32(acc[pp & 1][j][r], w[r], xv);
                            }
                        }
                    }
                }
                let ga = g / g_per_ag;
                for j in 0..TB {
                    let corr = _mm512_set1_epi32(p.off * a.gsum[(t0 + j) * ngx + g]);
                    let xs = _mm512_set1_ps(a.sxg[(t0 + j) * nag + ga]);
                    for r in 0..RB {
                        let sv = _mm512_mul_ps(_mm512_loadu_ps(p.scales.as_ptr().add(((rb + r) * p.ng + g) * 16)), xs);
                        let s = _mm512_add_epi32(acc[0][j][r], acc[1][j][r]);
                        accf[j][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, corr)), sv, accf[j][r]);
                    }
                }
            }
        } else {
            for ga in 0..nag {
                let mut acc = [[[_mm512_setzero_si512(); RB]; TB]; 2];
                let qg0 = ga * agq;
                for q in 0..agq {
                    let qg = qg0 + q;
                    let v: [__m512i; RB] = core::array::from_fn(|r| _mm512_loadu_si512(wbase[r].add(qg * 64) as *const _));
                    for pp in 0..PQ {
                        let w: [__m512i; RB] = core::array::from_fn(|r| unpack512::<BITS>(v[r], pp, mask));
                        let kq = qg * PQ + pp;
                        for j in 0..TB {
                            let xv = _mm512_set1_epi32((xb[j].add(kq * 4) as *const i32).read_unaligned());
                            for r in 0..RB {
                                acc[pp & 1][j][r] = _mm512_dpbusd_epi32(acc[pp & 1][j][r], w[r], xv);
                            }
                        }
                    }
                }
                for j in 0..TB {
                    let corr = _mm512_set1_epi32(p.off * a.asum[(t0 + j) * nag + ga]);
                    let xs = _mm512_set1_ps(a.sxg[(t0 + j) * nag + ga]);
                    for r in 0..RB {
                        let s = _mm512_add_epi32(acc[0][j][r], acc[1][j][r]);
                        accf[j][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s, corr)), xs, accf[j][r]);
                    }
                }
            }
        }
        for j in 0..TB {
            let ti = t0 + j;
            for r in 0..RB {
                let row0 = (rb + r) * 16;
                let m: __mmask16 = if row0 + 16 <= p.n { 0xFFFF } else { ((1u32 << (p.n - row0)) - 1) as __mmask16 };
                let mut out = if GROUPED {
                    accf[j][r]
                } else {
                    _mm512_mul_ps(accf[j][r], _mm512_loadu_ps(p.scales.as_ptr().add(row0)))
                };
                if let Some(b) = bias {
                    out = _mm512_add_ps(out, _mm512_maskz_loadu_ps(m, b.as_ptr().add(row0)));
                }
                _mm512_mask_storeu_ps(y.add(ti * p.n + row0), m, out);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn gemm_avxvnni(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        k256_dispatch::<true>(p, a, t, rb0, rb1, bias, y)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_avx2(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        k256_dispatch::<false>(p, a, t, rb0, rb1, bias, y)
    }

    #[inline(always)]
    unsafe fn k256_dispatch<const VNNI: bool>(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        if a.ag == 0 {
            match (p.bits, p.per_row) {
                (2, true) => k256::<2, 4, false, VNNI, false>(p, a, t, rb0, rb1, bias, y),
                (2, false) => k256::<2, 4, true, VNNI, false>(p, a, t, rb0, rb1, bias, y),
                (4, true) => k256::<4, 2, false, VNNI, false>(p, a, t, rb0, rb1, bias, y),
                _ => k256::<4, 2, true, VNNI, false>(p, a, t, rb0, rb1, bias, y),
            }
        } else {
            match (p.bits, p.per_row) {
                (2, true) => k256::<2, 4, false, VNNI, true>(p, a, t, rb0, rb1, bias, y),
                (2, false) => k256::<2, 4, true, VNNI, true>(p, a, t, rb0, rb1, bias, y),
                (4, true) => k256::<4, 2, false, VNNI, true>(p, a, t, rb0, rb1, bias, y),
                _ => k256::<4, 2, true, VNNI, true>(p, a, t, rb0, rb1, bias, y),
            }
        }
    }

    #[inline(always)]
    unsafe fn unpack256<const BITS: u32>(v: __m256i, pp: usize, mask: __m256i) -> __m256i {
        let sh = if BITS == 2 {
            match pp {
                0 => v,
                1 => _mm256_srli_epi16(v, 2),
                2 => _mm256_srli_epi16(v, 4),
                _ => _mm256_srli_epi16(v, 6),
            }
        } else {
            match pp {
                0 => v,
                _ => _mm256_srli_epi16(v, 4),
            }
        };
        _mm256_and_si256(sh, mask)
    }

    #[inline(always)]
    unsafe fn k256<const BITS: u32, const PQ: usize, const GROUPED: bool, const VNNI: bool, const ACT_GROUPED: bool>(
        p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32,
    ) {
        if !VNNI || (!GROUPED && !ACT_GROUPED) {
            // two row blocks per tile (each activation broadcast feeds 2 vpmaddubsw or 2 vpdpbusd)
            let mut scratch = vec![0u8; p.scratch_len(2)];
            let mut rb = rb0;
            while rb + 1 < rb1 {
                let w0 = p.rb_ptr(rb, &mut scratch, 0);
                let w1 = p.rb_ptr(rb + 1, &mut scratch, 1);
                let mut t0 = 0;
                while t0 < t {
                    let nt = (t - t0).min(4);
                    if nt == 4 {
                        tile256x2::<BITS, PQ, GROUPED, VNNI, ACT_GROUPED, 4>(p, a, t0, rb, [w0, w1], bias, y);
                    } else {
                        for j in 0..nt {
                            tile256x2::<BITS, PQ, GROUPED, VNNI, ACT_GROUPED, 1>(p, a, t0 + j, rb, [w0, w1], bias, y);
                        }
                    }
                    t0 += nt;
                }
                rb += 2;
            }
            if rb < rb1 {
                let w = p.rb_ptr(rb, &mut scratch, 0);
                let mut t0 = 0;
                while t0 < t {
                    let nt = (t - t0).min(4);
                    if nt == 4 {
                        tile256::<BITS, PQ, GROUPED, VNNI, ACT_GROUPED, 4>(p, a, t0, rb, w, bias, y);
                    } else {
                        for j in 0..nt {
                            tile256::<BITS, PQ, GROUPED, VNNI, ACT_GROUPED, 1>(p, a, t0 + j, rb, w, bias, y);
                        }
                    }
                    t0 += nt;
                }
            }
            return;
        }
        let mut scratch = vec![0u8; p.scratch_len(1)];
        for rb in rb0..rb1 {
            let w = p.rb_ptr(rb, &mut scratch, 0);
            let mut t0 = 0;
            while t0 < t {
                let nt = (t - t0).min(4);
                if nt == 4 {
                    tile256::<BITS, PQ, GROUPED, VNNI, ACT_GROUPED, 4>(p, a, t0, rb, w, bias, y);
                } else {
                    for j in 0..nt {
                        tile256::<BITS, PQ, GROUPED, VNNI, ACT_GROUPED, 1>(p, a, t0 + j, rb, w, bias, y);
                    }
                }
                t0 += nt;
            }
        }
    }

    /// AVX2 / AVX-VNNI: 2 row blocks x TB tokens; specialized on ACT_GROUPED so zero divs in default path.
    #[inline(always)]
    unsafe fn tile256x2<const BITS: u32, const PQ: usize, const GROUPED: bool, const VNNI: bool, const ACT_GROUPED: bool, const TB: usize>(
        p: &Packed, a: &QAct, t0: usize, rb: usize, wbase: [*const u8; 2], bias: Option<&[f32]>, y: *mut f32,
    ) {
        let mask = _mm256_set1_epi8(((1u32 << BITS) - 1) as i8);
        let ones = _mm256_set1_epi16(1);
        let kp = p.kp;
        let ngx = kp / 64;
        let qpg = 16 / PQ;
        let flush = if VNNI { 1 } else { (32767 / (4 * p.off as usize * 127) / PQ).max(1) };
        let (ag, nag) = (a.ag, a.nag);
        let agq = if ACT_GROUPED { ag / (4 * PQ) } else { usize::MAX };
        let mut acc = [[_mm256_setzero_si256(); 2]; TB];
        let mut accf = [[_mm256_setzero_ps(); 2]; TB];
        let mut acc16 = [[_mm256_setzero_si256(); 2]; TB];
        let xb: [*const u8; TB] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + j) * kp) as *const u8);
        let mut pending = 0usize;
        for qg in 0..p.nqg {
            let v0 = _mm256_loadu_si256(wbase[0].add(qg * 32) as *const __m256i);
            let v1 = _mm256_loadu_si256(wbase[1].add(qg * 32) as *const __m256i);
            for pp in 0..PQ {
                let w0 = unpack256::<BITS>(v0, pp, mask);
                let w1 = unpack256::<BITS>(v1, pp, mask);
                let kq = qg * PQ + pp;
                for j in 0..TB {
                    let xv = _mm256_set1_epi32((xb[j].add(kq * 4) as *const i32).read_unaligned());
                    if VNNI {
                        acc[j][0] = _mm256_dpbusd_avx_epi32(acc[j][0], w0, xv);
                        acc[j][1] = _mm256_dpbusd_avx_epi32(acc[j][1], w1, xv);
                    } else {
                        acc16[j][0] = _mm256_add_epi16(acc16[j][0], _mm256_maddubs_epi16(w0, xv));
                        acc16[j][1] = _mm256_add_epi16(acc16[j][1], _mm256_maddubs_epi16(w1, xv));
                    }
                }
            }
            let boundary = GROUPED && (qg + 1) % qpg == 0;
            let aboundary = ACT_GROUPED && !GROUPED && (qg + 1) % agq == 0;
            if !VNNI {
                pending += 1;
                if pending == flush || boundary || aboundary || qg + 1 == p.nqg {
                    for j in 0..TB {
                        for r in 0..2 {
                            acc[j][r] = _mm256_add_epi32(acc[j][r], _mm256_madd_epi16(acc16[j][r], ones));
                            acc16[j][r] = _mm256_setzero_si256();
                        }
                    }
                    pending = 0;
                }
            }
            if boundary {
                let g = (qg + 1) / qpg - 1;
                for r in 0..2 {
                    let sv0 = _mm256_loadu_ps(p.scales.as_ptr().add(((rb + r) * p.ng + g) * 8));
                    for j in 0..TB {
                        let corr = _mm256_set1_epi32(p.off * a.gsum[(t0 + j) * ngx + g]);
                        let sv = if ACT_GROUPED { _mm256_mul_ps(sv0, _mm256_set1_ps(a.sxg[(t0 + j) * nag + g * 64 / ag])) } else { sv0 };
                        accf[j][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][r], corr)), sv, accf[j][r]);
                        acc[j][r] = _mm256_setzero_si256();
                    }
                }
            } else if aboundary {
                let ga = (qg + 1) / agq - 1;
                for j in 0..TB {
                    let corr = _mm256_set1_epi32(p.off * a.asum[(t0 + j) * nag + ga]);
                    let xs = _mm256_set1_ps(a.sxg[(t0 + j) * nag + ga]);
                    for r in 0..2 {
                        accf[j][r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][r], corr)), xs, accf[j][r]);
                        acc[j][r] = _mm256_setzero_si256();
                    }
                }
            }
        }
        for r in 0..2 {
            let row0 = (rb + r) * 8;
            let nvalid = (p.n - row0).min(8);
            for j in 0..TB {
                let ti = t0 + j;
                let sx = _mm256_set1_ps(a.sx[ti]);
                let out = if GROUPED {
                    if ACT_GROUPED {
                        accf[j][r]
                    } else {
                        _mm256_mul_ps(accf[j][r], sx)
                    }
                } else if ACT_GROUPED {
                    _mm256_mul_ps(accf[j][r], _mm256_loadu_ps(p.scales.as_ptr().add(row0)))
                } else {
                    let corr = _mm256_set1_epi32(p.off * a.tsum[ti]);
                    let sv = _mm256_loadu_ps(p.scales.as_ptr().add(row0));
                    _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][r], corr)), sv), sx)
                };
                let mut buf = [0f32; 8];
                _mm256_storeu_ps(buf.as_mut_ptr(), out);
                let yr = y.add(ti * p.n + row0);
                for l in 0..nvalid {
                    *yr.add(l) = buf[l] + bias.map_or(0.0, |b| b[row0 + l]);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn tile256<const BITS: u32, const PQ: usize, const GROUPED: bool, const VNNI: bool, const ACT_GROUPED: bool, const TB: usize>(
        p: &Packed, a: &QAct, t0: usize, rb: usize, wbase: *const u8, bias: Option<&[f32]>, y: *mut f32,
    ) {
        let mask = _mm256_set1_epi8(((1u32 << BITS) - 1) as i8);
        let ones = _mm256_set1_epi16(1);
        let kp = p.kp;
        let ngx = kp / 64;
        let qpg = 16 / PQ;
        let (ag, nag) = (a.ag, a.nag);
        let agq = if ACT_GROUPED { ag / (4 * PQ) } else { usize::MAX };
        let mut acc = [_mm256_setzero_si256(); TB];
        let mut acc_odd = [_mm256_setzero_si256(); TB];
        let mut accf = [_mm256_setzero_ps(); TB];
        let xb: [*const u8; TB] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + j) * kp) as *const u8);
        let flush = if VNNI { 1 } else { (32767 / (4 * p.off as usize * 127) / PQ).max(1) };
        let mut acc16 = [_mm256_setzero_si256(); TB];
        let mut pending = 0usize;
        for qg in 0..p.nqg {
            let v = _mm256_loadu_si256(wbase.add(qg * 32) as *const __m256i);
            for pp in 0..PQ {
                let w = unpack256::<BITS>(v, pp, mask);
                let kq = qg * PQ + pp;
                for j in 0..TB {
                    let xv = _mm256_set1_epi32((xb[j].add(kq * 4) as *const i32).read_unaligned());
                    if VNNI {
                        if pp & 1 == 0 {
                            acc[j] = _mm256_dpbusd_avx_epi32(acc[j], w, xv);
                        } else {
                            acc_odd[j] = _mm256_dpbusd_avx_epi32(acc_odd[j], w, xv);
                        }
                    } else {
                        acc16[j] = _mm256_add_epi16(acc16[j], _mm256_maddubs_epi16(w, xv));
                    }
                }
            }
            let aboundary = ACT_GROUPED && !GROUPED && (qg + 1) % agq == 0;
            let boundary = GROUPED && (qg + 1) % qpg == 0;
            if !VNNI {
                pending += 1;
                if pending == flush || boundary || aboundary || qg + 1 == p.nqg {
                    for j in 0..TB {
                        acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(acc16[j], ones));
                        acc16[j] = _mm256_setzero_si256();
                    }
                    pending = 0;
                }
            }
            if VNNI && (qg + 1 == p.nqg || aboundary || boundary) {
                for j in 0..TB {
                    acc[j] = _mm256_add_epi32(acc[j], acc_odd[j]);
                    acc_odd[j] = _mm256_setzero_si256();
                }
            }
            if boundary {
                let g = (qg + 1) / qpg - 1;
                let sv0 = _mm256_loadu_ps(p.scales.as_ptr().add((rb * p.ng + g) * 8));
                for j in 0..TB {
                    let corr = _mm256_set1_epi32(p.off * a.gsum[(t0 + j) * ngx + g]);
                    let sv = if ACT_GROUPED { _mm256_mul_ps(sv0, _mm256_set1_ps(a.sxg[(t0 + j) * nag + g * 64 / ag])) } else { sv0 };
                    accf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j], corr)), sv, accf[j]);
                    acc[j] = _mm256_setzero_si256();
                }
            } else if aboundary {
                let ga = (qg + 1) / agq - 1;
                for j in 0..TB {
                    let corr = _mm256_set1_epi32(p.off * a.asum[(t0 + j) * nag + ga]);
                    let xs = _mm256_set1_ps(a.sxg[(t0 + j) * nag + ga]);
                    accf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j], corr)), xs, accf[j]);
                    acc[j] = _mm256_setzero_si256();
                }
            }
        }
        let row0 = rb * 8;
        let nvalid = (p.n - row0).min(8);
        for j in 0..TB {
            let ti = t0 + j;
            let sx = _mm256_set1_ps(a.sx[ti]);
            let out = if GROUPED {
                if ACT_GROUPED {
                    accf[j]
                } else {
                    _mm256_mul_ps(accf[j], sx)
                }
            } else if ACT_GROUPED {
                _mm256_mul_ps(accf[j], _mm256_loadu_ps(p.scales.as_ptr().add(row0)))
            } else {
                let corr = _mm256_set1_epi32(p.off * a.tsum[ti]);
                let sv = _mm256_loadu_ps(p.scales.as_ptr().add(row0));
                _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j], corr)), sv), sx)
            };
            let mut buf = [0f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), out);
            let yr = y.add(ti * p.n + row0);
            for l in 0..nvalid {
                *yr.add(l) = buf[l] + bias.map_or(0.0, |b| b[row0 + l]);
            }
        }
    }

    // ---------------- f32 activations x packed weights ----------------

    #[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
    pub unsafe fn gemmf_avx512(p: &Packed, x: &[f32], t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        match (p.bits, p.per_row) {
            (2, true) => f512::<2, 4, false>(p, x, t, rb0, rb1, bias, y),
            (2, false) => f512::<2, 4, true>(p, x, t, rb0, rb1, bias, y),
            (4, true) => f512::<4, 2, false>(p, x, t, rb0, rb1, bias, y),
            _ => f512::<4, 2, true>(p, x, t, rb0, rb1, bias, y),
        }
    }

    #[inline(always)]
    unsafe fn f512<const BITS: u32, const PQ: usize, const GROUPED: bool>(p: &Packed, x: &[f32], t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        let mut scratch = vec![0u8; p.scratch_len(1)];
        for rb in rb0..rb1 {
            let w = p.rb_ptr(rb, &mut scratch, 0);
            let mut t0 = 0;
            while t0 < t {
                let nt = (t - t0).min(4);
                if nt == 4 {
                    ftile512::<BITS, PQ, GROUPED, 4>(p, x, t0, rb, w, bias, y);
                } else {
                    for j in 0..nt {
                        ftile512::<BITS, PQ, GROUPED, 1>(p, x, t0 + j, rb, w, bias, y);
                    }
                }
                t0 += nt;
            }
        }
    }

    #[inline(always)]
    unsafe fn ftile512<const BITS: u32, const PQ: usize, const GROUPED: bool, const TB: usize>(p: &Packed, x: &[f32], t0: usize, rb: usize, wbase: *const u8, bias: Option<&[f32]>, y: *mut f32) {
        let mask = _mm512_set1_epi8(((1u32 << BITS) - 1) as i8);
        let ff = _mm512_set1_epi32(0xFF);
        let offv = _mm512_set1_epi32(p.off);
        let kp = p.kp;
        let qpg = 16 / PQ;
        let mut acc = [_mm512_setzero_ps(); TB];
        let mut tot = [_mm512_setzero_ps(); TB];
        let xb: [*const f32; TB] = core::array::from_fn(|j| x.as_ptr().add((t0 + j) * kp));
        for qg in 0..p.nqg {
            let v = _mm512_loadu_si512(wbase.add(qg * 64) as *const _);
            for pp in 0..PQ {
                let w = _mm512_and_si512(_mm512_srl_epi16(v, _mm_cvtsi32_si128((BITS as usize * pp) as i32)), mask);
                let kq = qg * PQ + pp;
                for i in 0..4 {
                    let wi = _mm512_sub_epi32(_mm512_and_si512(_mm512_srl_epi32(w, _mm_cvtsi32_si128(8 * i as i32)), ff), offv);
                    let wf = _mm512_cvtepi32_ps(wi);
                    for j in 0..TB {
                        acc[j] = _mm512_fmadd_ps(wf, _mm512_set1_ps(*xb[j].add(kq * 4 + i)), acc[j]);
                    }
                }
            }
            if GROUPED && (qg + 1) % qpg == 0 {
                let g = (qg + 1) / qpg - 1;
                let sv = _mm512_loadu_ps(p.scales.as_ptr().add((rb * p.ng + g) * 16));
                for j in 0..TB {
                    tot[j] = _mm512_fmadd_ps(acc[j], sv, tot[j]);
                    acc[j] = _mm512_setzero_ps();
                }
            }
        }
        let row0 = rb * 16;
        let m: __mmask16 = if row0 + 16 <= p.n { 0xFFFF } else { ((1u32 << (p.n - row0)) - 1) as __mmask16 };
        for j in 0..TB {
            let mut out = if GROUPED { tot[j] } else { _mm512_mul_ps(acc[j], _mm512_loadu_ps(p.scales.as_ptr().add(row0))) };
            if let Some(b) = bias {
                out = _mm512_add_ps(out, _mm512_maskz_loadu_ps(m, b.as_ptr().add(row0)));
            }
            _mm512_mask_storeu_ps(y.add((t0 + j) * p.n + row0), m, out);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemmf_avx2(p: &Packed, x: &[f32], t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        match (p.bits, p.per_row) {
            (2, true) => f256::<2, 4, false>(p, x, t, rb0, rb1, bias, y),
            (2, false) => f256::<2, 4, true>(p, x, t, rb0, rb1, bias, y),
            (4, true) => f256::<4, 2, false>(p, x, t, rb0, rb1, bias, y),
            _ => f256::<4, 2, true>(p, x, t, rb0, rb1, bias, y),
        }
    }

    #[inline(always)]
    unsafe fn f256<const BITS: u32, const PQ: usize, const GROUPED: bool>(p: &Packed, x: &[f32], t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
        let mut scratch = vec![0u8; p.scratch_len(1)];
        for rb in rb0..rb1 {
            let w = p.rb_ptr(rb, &mut scratch, 0);
            let mut t0 = 0;
            while t0 < t {
                let nt = (t - t0).min(4);
                if nt == 4 {
                    ftile256::<BITS, PQ, GROUPED, 4>(p, x, t0, rb, w, bias, y);
                } else {
                    for j in 0..nt {
                        ftile256::<BITS, PQ, GROUPED, 1>(p, x, t0 + j, rb, w, bias, y);
                    }
                }
                t0 += nt;
            }
        }
    }

    #[inline(always)]
    unsafe fn ftile256<const BITS: u32, const PQ: usize, const GROUPED: bool, const TB: usize>(p: &Packed, x: &[f32], t0: usize, rb: usize, wbase: *const u8, bias: Option<&[f32]>, y: *mut f32) {
        let mask = _mm256_set1_epi8(((1u32 << BITS) - 1) as i8);
        let ff = _mm256_set1_epi32(0xFF);
        let offv = _mm256_set1_epi32(p.off);
        let kp = p.kp;
        let qpg = 16 / PQ;
        let mut acc = [_mm256_setzero_ps(); TB];
        let mut tot = [_mm256_setzero_ps(); TB];
        let xb: [*const f32; TB] = core::array::from_fn(|j| x.as_ptr().add((t0 + j) * kp));
        for qg in 0..p.nqg {
            let v = _mm256_loadu_si256(wbase.add(qg * 32) as *const __m256i);
            for pp in 0..PQ {
                let w = _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128((BITS as usize * pp) as i32)), mask);
                let kq = qg * PQ + pp;
                for i in 0..4 {
                    let wi = _mm256_sub_epi32(_mm256_and_si256(_mm256_srl_epi32(w, _mm_cvtsi32_si128(8 * i as i32)), ff), offv);
                    let wf = _mm256_cvtepi32_ps(wi);
                    for j in 0..TB {
                        acc[j] = _mm256_fmadd_ps(wf, _mm256_broadcast_ss(&*xb[j].add(kq * 4 + i)), acc[j]);
                    }
                }
            }
            if GROUPED && (qg + 1) % qpg == 0 {
                let g = (qg + 1) / qpg - 1;
                let sv = _mm256_loadu_ps(p.scales.as_ptr().add((rb * p.ng + g) * 8));
                for j in 0..TB {
                    tot[j] = _mm256_fmadd_ps(acc[j], sv, tot[j]);
                    acc[j] = _mm256_setzero_ps();
                }
            }
        }
        let row0 = rb * 8;
        let nvalid = (p.n - row0).min(8);
        for j in 0..TB {
            let out = if GROUPED { tot[j] } else { _mm256_mul_ps(acc[j], _mm256_loadu_ps(p.scales.as_ptr().add(row0))) };
            let mut buf = [0f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), out);
            let yr = y.add((t0 + j) * p.n + row0);
            for l in 0..nvalid {
                *yr.add(l) = buf[l] + bias.map_or(0.0, |b| b[row0 + l]);
            }
        }
    }
}

/// Kernel choice is applied at load time (Model::load_with); this only sets the worker thread count.
pub fn set_threads(threads: usize) {
    THREADS.store(threads.max(1), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trip() {
        for &(x, want) in &[(1.0f32, 0x3c00u16), (65504.0, 0x7bff), (65520.0, 0x7c00), (-2.0, 0xc000), (5.960464477539063e-08, 0x0001), (2.9e-08, 0x0000), (1.0009765625, 0x3c01), (1.00048828125, 0x3c00), (1.00146484375, 0x3c02)] {
            assert_eq!(f32_to_f16_bits(x), want, "{x}");
        }
        for h in 0..0x7c00u16 {
            let x = crate::lct2::f16_to_f32(h);
            assert_eq!(f32_to_f16_bits(x), h);
        }
    }

    /// packed int8 GEMM (per token and per activation group) == exact f64 reference on the same int8 activations.
    /// Run under each ISA: LCT_ISA=avx512|avxvnni|avx2|dotprod|neon|scalar cargo test --release
    #[test]
    fn gemm_matches_reference() {
        let mut seed = 11u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) as f32
        };
        use crate::lct2::Fmt;
        for &(fmt, grouped) in &[(Fmt::Ternary, false), (Fmt::Int3, false), (Fmt::Int4, true), (Fmt::Int4, false)] {
            // n = 29: the last row block is partly padding; t = 1, 7, 8, 23: every token tile size
            for &(n, k, t) in &[(40usize, 512usize, 7usize), (24, 1280, 8), (29, 320, 1), (29, 320, 23)] {
                let qm = fmt.qmax();
                let codes: Vec<i8> = (0..n * k).map(|_| ((rnd() * (2 * qm + 1) as f32) as i32 - qm).clamp(-qm, qm) as i8).collect();
                let gs = if grouped { 64 } else { k };
                let scales: Vec<f32> = (0..n * (k / gs)).map(|_| 0.01 + rnd() * 0.05).collect();
                let p = Packed::new(&codes, &scales, gs, fmt, n, k).unwrap();
                // activations with a few large channels (the case per-group scales are for)
                let x: Vec<f32> = (0..t * k).map(|i| (rnd() - 0.5) * if i % 97 == 5 { 40.0 } else { 1.0 }).collect();
                let bias: Vec<f32> = (0..n).map(|_| rnd() - 0.5).collect();
                for ag in [0usize, 64, 128, 256] {
                    if ag > 0 && k % ag != 0 {
                        continue;
                    }
                    ACT_GROUP.store(ag, Ordering::Relaxed);
                    let mut y = vec![0f32; t * n];
                    p.forward(&x, t, Some(&bias), &mut y);
                    let mut a = QAct::default();
                    a.quantize(&x, t, k, p.kp);
                    let cl = if ag > 0 { ag } else { k };
                    for ti in 0..t {
                        let mut err = 0f64;
                        let mut nrm = 0f64;
                        for o in 0..n {
                            let mut r = bias[o] as f64;
                            for j in 0..k {
                                let xs = a.sxg[ti * (k / cl) + j / cl] as f64;
                                r += a.xq[ti * p.kp + j] as f64 * xs * codes[o * k + j] as f64 * scales[o * (k / gs) + j / gs] as f64;
                            }
                            err += (y[ti * n + o] as f64 - r).powi(2);
                            nrm += r * r;
                        }
                        assert!(err.sqrt() <= 1e-5 * nrm.sqrt().max(1e-3), "{fmt:?} grouped={grouped} n={n} k={k} ag={ag} t={ti}: err {} nrm {}", err.sqrt(), nrm.sqrt());
                    }
                }
                ACT_GROUP.store(0, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn tight_codec_round_trip() {
        let mut seed = 7u64;
        let mut rnd = |m: u32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as u32) % m
        };
        for (ternary, l) in [(true, 2048usize), (true, 1024), (false, 4096), (false, 2048)] {
            let nrb = 3;
            let lb: Vec<u8> = (0..nrb * l)
                .map(|_| if ternary { (0..4).fold(0u8, |a, p| a | ((rnd(3) as u8) << (2 * p))) } else { (rnd(7) as u8) | ((rnd(7) as u8) << 4) })
                .collect();
            let t = Tight::encode(&lb, l, ternary);
            assert_eq!(t.bytes.len(), nrb * if ternary { (4 * l).div_ceil(20) * 4 } else { l / 4 * 3 });
            let mut out = vec![0u8; t.scratch_len(l)];
            for rb in 0..nrb {
                t.decode(rb, &mut out);
                assert_eq!(&out[..l], &lb[rb * l..(rb + 1) * l]);
            }
        }
    }
}
