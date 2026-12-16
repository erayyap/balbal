//! NEON kernels for 64-bit ARM (Apple Silicon, Graviton and other servers, phones, Raspberry Pi): int8 GEMM on the packed
//! weights and activation quantization.
//!
//! Same packed layout as the AVX2 kernels (8 rows per block, 4 consecutive k per row). A row block is unpacked once per GEMM
//! call into signed int8 codes (8 kp bytes, stays in L1), then tiles of up to 8 tokens read it:
//!   SMMLA (i8mm: Apple M2 and newer, Graviton 3 and newer): 2 rows x 2 tokens x 8 k per instruction;
//!   SDOT (dot product: Apple M1, Neoverse N1, Cortex-A55 / A75 and newer): one lane = one activation quad;
//!   SMULL + SADALP (the rest: Cortex-A53 / A72).
//! The integer sums are exact and the float steps are in the order of the x86 kernels, so the output is bit-identical to theirs.
use super::{Packed, QAct};
use std::arch::aarch64::*;

#[target_feature(enable = "neon,dotprod,i8mm")]
pub unsafe fn gemm_i8mm(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
    match (p.bits, p.per_row) {
        (2, true) => pair_blocks::<2, false>(p, a, t, rb0, rb1, bias, y),
        (2, false) => pair_blocks::<2, true>(p, a, t, rb0, rb1, bias, y),
        (4, true) => pair_blocks::<4, false>(p, a, t, rb0, rb1, bias, y),
        _ => pair_blocks::<4, true>(p, a, t, rb0, rb1, bias, y),
    }
}

#[target_feature(enable = "neon,dotprod")]
pub unsafe fn gemm_dotprod(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
    dispatch::<true>(p, a, t, rb0, rb1, bias, y)
}

#[target_feature(enable = "neon")]
pub unsafe fn gemm_neon(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
    dispatch::<false>(p, a, t, rb0, rb1, bias, y)
}

#[inline(always)]
unsafe fn dispatch<const DOT: bool>(p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32) {
    match (p.bits, p.per_row) {
        (2, true) => blocks::<DOT, 2, false>(p, a, t, rb0, rb1, bias, y),
        (2, false) => blocks::<DOT, 2, true>(p, a, t, rb0, rb1, bias, y),
        (4, true) => blocks::<DOT, 4, false>(p, a, t, rb0, rb1, bias, y),
        _ => blocks::<DOT, 4, true>(p, a, t, rb0, rb1, bias, y),
    }
}

#[inline(always)]
unsafe fn blocks<const DOT: bool, const BITS: u32, const GROUPED: bool>(
    p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32,
) {
    let mut scratch = vec![0u8; p.scratch_len(1)];
    let mut w = vec![0i8; 8 * p.kp];
    for rb in rb0..rb1 {
        unpack::<BITS>(p.rb_ptr(rb, &mut scratch, 0), p.nqg, p.off, w.as_mut_ptr());
        let w = w.as_ptr();
        let mut t0 = 0;
        while t0 + 8 <= t {
            tile::<DOT, GROUPED, 8>(p, a, t0, rb, w, bias, y);
            t0 += 8;
        }
        if t0 + 4 <= t {
            tile::<DOT, GROUPED, 4>(p, a, t0, rb, w, bias, y);
            t0 += 4;
        }
        if t0 + 2 <= t {
            tile::<DOT, GROUPED, 2>(p, a, t0, rb, w, bias, y);
            t0 += 2;
        }
        if t0 < t {
            tile_one::<DOT, GROUPED>(p, a, t0, rb, w, bias, y);
        }
    }
}

/// Signed codes of one row block: out[32 kq + 4 l + i] = weight of row l at k = 4 kq + i.
#[inline(always)]
unsafe fn unpack<const BITS: u32>(src: *const u8, nqg: usize, off: i32, out: *mut i8) {
    let off = vdupq_n_s8(off as i8);
    let mask = vdupq_n_u8(((1u32 << BITS) - 1) as u8);
    let pq = (8 / BITS) as usize;
    for qg in 0..nqg {
        for half in 0..2 {
            let v = vld1q_u8(src.add(qg * 32 + 16 * half));
            let dst = out.add(qg * pq * 32 + 16 * half);
            vst1q_s8(dst, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, mask)), off));
            if BITS == 2 {
                vst1q_s8(dst.add(32), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(v), mask)), off));
                vst1q_s8(dst.add(64), vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(v), mask)), off));
                vst1q_s8(dst.add(96), vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(v)), off));
            } else {
                vst1q_s8(dst.add(32), vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(v)), off));
            }
        }
    }
}

/// acc[l] += sum over i of w[4 l + i] * x[4 LANE + i]
#[inline(always)]
unsafe fn dot<const DOT: bool, const LANE: i32>(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    if DOT {
        vdotq_laneq_s32::<LANE>(acc, w, x)
    } else {
        let q = vreinterpretq_s8_s32(vdupq_laneq_s32::<LANE>(vreinterpretq_s32_s8(x)));
        let lo = vmull_s8(vget_low_s8(w), vget_low_s8(q));
        let hi = vmull_high_s8(w, q);
        vpadalq_s16(acc, vpaddq_s16(lo, hi))
    }
}

/// TB tokens x 8 rows, two activation quads per step.
#[inline(always)]
unsafe fn tile<const DOT: bool, const GROUPED: bool, const TB: usize>(
    p: &Packed, a: &QAct, t0: usize, rb: usize, w: *const i8, bias: Option<&[f32]>, y: *mut f32,
) {
    let (kp, nkq) = (p.kp, p.kp / 4);
    let xb: [*const i8; TB] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + j) * kp));
    let step = if GROUPED { 16 } else { nkq };
    let mut accf = [[vdupq_n_f32(0.0); 2]; TB];
    let mut acc = [[vdupq_n_s32(0); 2]; TB];
    for g in 0..nkq / step {
        let mut kq = g * step;
        while kq < (g + 1) * step {
            let wp = w.add(kq * 32);
            let (w00, w01, w10, w11) = (vld1q_s8(wp), vld1q_s8(wp.add(16)), vld1q_s8(wp.add(32)), vld1q_s8(wp.add(48)));
            for j in 0..TB {
                let x = vcombine_s8(vld1_s8(xb[j].add(kq * 4)), vdup_n_s8(0));
                acc[j][0] = dot::<DOT, 0>(acc[j][0], w00, x);
                acc[j][1] = dot::<DOT, 0>(acc[j][1], w01, x);
                acc[j][0] = dot::<DOT, 1>(acc[j][0], w10, x);
                acc[j][1] = dot::<DOT, 1>(acc[j][1], w11, x);
            }
            kq += 2;
        }
        if GROUPED {
            let s = p.scales.as_ptr().add((rb * p.ng + g) * 8);
            let sv = [vld1q_f32(s), vld1q_f32(s.add(4))];
            for j in 0..TB {
                for h in 0..2 {
                    accf[j][h] = vfmaq_f32(accf[j][h], vcvtq_f32_s32(acc[j][h]), sv[h]);
                    acc[j][h] = vdupq_n_s32(0);
                }
            }
        }
    }
    for j in 0..TB {
        store::<GROUPED>(p, a, t0 + j, rb, acc[j], accf[j], bias, y);
    }
}

/// One token x 8 rows, four activation quads per step: eight independent accumulator chains, so a single token is not limited
/// by the latency of the dot product.
#[inline(always)]
unsafe fn tile_one<const DOT: bool, const GROUPED: bool>(
    p: &Packed, a: &QAct, t0: usize, rb: usize, w: *const i8, bias: Option<&[f32]>, y: *mut f32,
) {
    let nkq = p.kp / 4;
    let xb = a.xq.as_ptr().add(t0 * p.kp);
    let step = if GROUPED { 16 } else { nkq };
    let mut accf = [vdupq_n_f32(0.0); 2];
    let mut sum = [vdupq_n_s32(0); 2];
    for g in 0..nkq / step {
        let mut acc = [[vdupq_n_s32(0); 2]; 4];
        let mut kq = g * step;
        while kq < (g + 1) * step {
            let x = vld1q_s8(xb.add(kq * 4));
            for h in 0..2 {
                let wp = w.add(kq * 32 + 16 * h);
                acc[0][h] = dot::<DOT, 0>(acc[0][h], vld1q_s8(wp), x);
                acc[1][h] = dot::<DOT, 1>(acc[1][h], vld1q_s8(wp.add(32)), x);
                acc[2][h] = dot::<DOT, 2>(acc[2][h], vld1q_s8(wp.add(64)), x);
                acc[3][h] = dot::<DOT, 3>(acc[3][h], vld1q_s8(wp.add(96)), x);
            }
            kq += 4;
        }
        for h in 0..2 {
            sum[h] = vaddq_s32(vaddq_s32(acc[0][h], acc[1][h]), vaddq_s32(acc[2][h], acc[3][h]));
        }
        if GROUPED {
            let s = p.scales.as_ptr().add((rb * p.ng + g) * 8);
            for h in 0..2 {
                accf[h] = vfmaq_f32(accf[h], vcvtq_f32_s32(sum[h]), vld1q_f32(s.add(4 * h)));
            }
        }
    }
    store::<GROUPED>(p, a, t0, rb, sum, accf, bias, y);
}

/// Vd += Vn x Vm^T for two 2 x 8 int8 matrices (the intrinsic is not stable yet).
#[target_feature(enable = "neon,i8mm")]
#[inline]
unsafe fn smmla(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    std::arch::asm!("smmla {a:v}.4s, {w:v}.16b, {x:v}.16b", a = inout(vreg) acc, w = in(vreg) w, x = in(vreg) x,
        options(pure, nomem, nostack, preserves_flags));
    acc
}

/// Signed codes of one row block in the SMMLA layout: out[64 m + 16 p + 8 h + j] = weight of row 2 p + h at k = 8 m + j.
#[inline(always)]
unsafe fn unpack_pairs<const BITS: u32>(src: *const u8, nqg: usize, off: i32, out: *mut i8) {
    let off = vdupq_n_s8(off as i8);
    let mask = vdupq_n_u8(((1u32 << BITS) - 1) as u8);
    let per_qg = (8 / BITS) as usize / 2;
    for qg in 0..nqg {
        for half in 0..2 {
            let v = vld1q_u8(src.add(qg * 32 + 16 * half));
            // two quads of the same four rows (one 32-bit lane per row) -> 8 consecutive k per row, two rows per vector
            let put = |m: usize, lo: uint8x16_t, hi: uint8x16_t| {
                let lo = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(lo), off));
                let hi = vreinterpretq_s32_s8(vsubq_s8(vreinterpretq_s8_u8(hi), off));
                let dst = out.add((qg * per_qg + m) * 64 + 32 * half);
                vst1q_s8(dst, vreinterpretq_s8_s32(vzip1q_s32(lo, hi)));
                vst1q_s8(dst.add(16), vreinterpretq_s8_s32(vzip2q_s32(lo, hi)));
            };
            if BITS == 2 {
                put(0, vandq_u8(v, mask), vandq_u8(vshrq_n_u8::<2>(v), mask));
                put(1, vandq_u8(vshrq_n_u8::<4>(v), mask), vshrq_n_u8::<6>(v));
            } else {
                put(0, vandq_u8(v, mask), vshrq_n_u8::<4>(v));
            }
        }
    }
}

#[inline(always)]
unsafe fn pair_blocks<const BITS: u32, const GROUPED: bool>(
    p: &Packed, a: &QAct, t: usize, rb0: usize, rb1: usize, bias: Option<&[f32]>, y: *mut f32,
) {
    let mut scratch = vec![0u8; p.scratch_len(1)];
    let mut w = vec![0i8; 8 * p.kp];
    for rb in rb0..rb1 {
        unpack_pairs::<BITS>(p.rb_ptr(rb, &mut scratch, 0), p.nqg, p.off, w.as_mut_ptr());
        let w = w.as_ptr();
        let mut t0 = 0;
        while t0 + 8 <= t {
            tile_pairs::<GROUPED, 4, false>(p, a, t0, rb, w, bias, y);
            t0 += 8;
        }
        if t0 + 4 <= t {
            tile_pairs::<GROUPED, 2, false>(p, a, t0, rb, w, bias, y);
            t0 += 4;
        }
        if t0 + 2 <= t {
            tile_pairs::<GROUPED, 1, false>(p, a, t0, rb, w, bias, y);
            t0 += 2;
        }
        if t0 < t {
            tile_pairs::<GROUPED, 1, true>(p, a, t0, rb, w, bias, y);
        }
    }
}

/// [row pair][row, token] sums of one token pair -> the 8 row sums of each token.
#[inline(always)]
unsafe fn per_token(acc: [int32x4_t; 4]) -> [[int32x4_t; 2]; 2] {
    [[vuzp1q_s32(acc[0], acc[1]), vuzp1q_s32(acc[2], acc[3])], [vuzp2q_s32(acc[0], acc[1]), vuzp2q_s32(acc[2], acc[3])]]
}

/// TP token pairs x 8 rows. ONE: a single last token (it fills both halves of the pair, one result is kept).
#[inline(always)]
unsafe fn tile_pairs<const GROUPED: bool, const TP: usize, const ONE: bool>(
    p: &Packed, a: &QAct, t0: usize, rb: usize, w: *const i8, bias: Option<&[f32]>, y: *mut f32,
) {
    let (kp, noct) = (p.kp, p.kp / 8);
    let xa: [*const i8; TP] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + 2 * j) * kp));
    let xb: [*const i8; TP] = core::array::from_fn(|j| a.xq.as_ptr().add((t0 + 2 * j + if ONE { 0 } else { 1 }) * kp));
    let step = if GROUPED { 8 } else { noct };
    let mut acc = [[vdupq_n_s32(0); 4]; TP];
    let mut accf = [[[vdupq_n_f32(0.0); 2]; 2]; TP];
    for g in 0..noct / step {
        for m in g * step..(g + 1) * step {
            let wp = w.add(m * 64);
            let wv = [vld1q_s8(wp), vld1q_s8(wp.add(16)), vld1q_s8(wp.add(32)), vld1q_s8(wp.add(48))];
            for j in 0..TP {
                let x = vcombine_s8(vld1_s8(xa[j].add(m * 8)), vld1_s8(xb[j].add(m * 8)));
                for r in 0..4 {
                    acc[j][r] = smmla(acc[j][r], wv[r], x);
                }
            }
        }
        if GROUPED {
            let s = p.scales.as_ptr().add((rb * p.ng + g) * 8);
            let sv = [vld1q_f32(s), vld1q_f32(s.add(4))];
            for j in 0..TP {
                let sums = per_token(acc[j]);
                for c in 0..2 {
                    for h in 0..2 {
                        accf[j][c][h] = vfmaq_f32(accf[j][c][h], vcvtq_f32_s32(sums[c][h]), sv[h]);
                    }
                }
                acc[j] = [vdupq_n_s32(0); 4];
            }
        }
    }
    for j in 0..TP {
        let sums = per_token(acc[j]);
        store::<GROUPED>(p, a, t0 + 2 * j, rb, sums[0], accf[j][0], bias, y);
        if !ONE {
            store::<GROUPED>(p, a, t0 + 2 * j + 1, rb, sums[1], accf[j][1], bias, y);
        }
    }
}

/// Scale one token's 8 sums into the output (rows past n are dropped).
#[inline(always)]
unsafe fn store<const GROUPED: bool>(
    p: &Packed, a: &QAct, ti: usize, rb: usize, acc: [int32x4_t; 2], accf: [float32x4_t; 2], bias: Option<&[f32]>, y: *mut f32,
) {
    let row0 = rb * 8;
    let sx = a.sx[ti];
    let mut buf = [0f32; 8];
    for h in 0..2 {
        let v = if GROUPED { accf[h] } else { vmulq_f32(vcvtq_f32_s32(acc[h]), vld1q_f32(p.scales.as_ptr().add(row0 + 4 * h))) };
        vst1q_f32(buf.as_mut_ptr().add(4 * h), vmulq_n_f32(v, sx));
    }
    let yr = y.add(ti * p.n + row0);
    for l in 0..(p.n - row0).min(8) {
        *yr.add(l) = buf[l] + bias.map_or(0.0, |b| b[row0 + l]);
    }
}

/// int8 codes (absmax / 127, round half to even) of one chunk and its per-64 sums, the arithmetic of the scalar path. `amax` is
/// computed here unless the caller already has it. -> (scale, sum)
#[target_feature(enable = "neon")]
pub unsafe fn quantize(xr: &[f32], amax: Option<f32>, q: &mut [i8], gsum: &mut [i32]) -> (f32, i32) {
    let n = xr.len();
    assert!(q.len() >= n && gsum.len() * 64 >= n);
    let body = n & !15;
    let amax = amax.unwrap_or_else(|| {
        let mut m = [vdupq_n_f32(0.0); 4];
        for j in (0..body).step_by(16) {
            for (u, mu) in m.iter_mut().enumerate() {
                *mu = vmaxnmq_f32(*mu, vabsq_f32(vld1q_f32(xr.as_ptr().add(j + 4 * u))));
            }
        }
        let head = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3])));
        xr[body..].iter().fold(head, |a, v| a.max(v.abs()))
    });
    gsum.fill(0);
    if amax == 0.0 || !amax.is_finite() {
        q.fill(0);
        return (0.0, 0);
    }
    let inv = 127.0 / amax;
    let (lo, hi) = (vdupq_n_f32(-127.0), vdupq_n_f32(127.0));
    let conv = |j: usize| vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_n_f32(vld1q_f32(xr.as_ptr().add(j)), inv)), lo), hi));
    let mut tot = 0i32;
    for j in (0..body).step_by(16) {
        let a = vcombine_s16(vqmovn_s32(conv(j)), vqmovn_s32(conv(j + 4)));
        let b = vcombine_s16(vqmovn_s32(conv(j + 8)), vqmovn_s32(conv(j + 12)));
        let v = vcombine_s8(vqmovn_s16(a), vqmovn_s16(b));
        vst1q_s8(q.as_mut_ptr().add(j), v);
        let s = vaddlvq_s8(v) as i32;
        gsum[j / 64] += s;
        tot += s;
    }
    for j in body..n {
        let v = (xr[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        q[j] = v;
        gsum[j / 64] += v as i32;
        tot += v as i32;
    }
    (amax / 127.0, tot)
}
