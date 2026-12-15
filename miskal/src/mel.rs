//! Log-mel front end, same maths as stt/diffctc_v1/layers.py LogMel (balbal/manas features, no normalisation):
//! pre-emphasis -> STFT (Hann(win, periodic=False) zero-padded to n_fft, centred frames with zero padding, or causal frames)
//! -> power -> slaney mel filterbank -> log(mel + guard). The FFT runs in f64 (negligible cost), so features carry only
//! the reference's own f32 rounding as a difference.
use crate::config::Config;

pub struct Mel {
    n_fft: usize,
    hop: usize,
    n_mels: usize,
    preemph: f32,
    guard: f64,
    causal: bool,
    win: Vec<f32>,
    /// sparse filterbank: per mel bin (first fft bin, weights)
    fb: Vec<(usize, Vec<f64>)>,
    /// half-size complex FFT (m = n_fft / 2) bit-reversal table
    rev_m: Vec<usize>,
    /// contiguous per-stage twiddles for m-pt complex FFT: stage len -> (wr, wi) of length len/2
    stage_tw: Vec<(Vec<f64>, Vec<f64>)>,
    /// real-FFT unpack twiddles W_N^k for k = 0..n_fft/2
    rfft_wr: Vec<f64>,
    rfft_wi: Vec<f64>,
}

fn hz_to_mel(f: f64) -> f64 {
    let (f_sp, min_log_hz, min_log_mel, logstep) = (200.0 / 3.0, 1000.0, 15.0, (6.4f64).ln() / 27.0);
    if f >= min_log_hz {
        min_log_mel + (f.max(1e-10) / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_log_hz, min_log_mel, logstep) = (200.0 / 3.0, 1000.0, 15.0, (6.4f64).ln() / 27.0);
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// torch.linspace in float64 (first half from start, second half from end).
fn linspace(start: f64, end: f64, steps: usize) -> Vec<f64> {
    let step = (end - start) / (steps as f64 - 1.0);
    let half = steps / 2;
    (0..steps)
        .map(|i| if i < half { start + step * i as f64 } else { end - step * (steps - 1 - i) as f64 })
        .collect()
}

/// librosa-style slaney mel filterbank (htk=False, norm='slaney'), (n_mels, n_fft/2+1), computed in f64 and rounded to f32 like the reference.
pub fn mel_filterbank(sr: usize, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let mels = linspace(hz_to_mel(0.0), hz_to_mel(sr as f64 / 2.0), n_mels + 2);
    let hz: Vec<f64> = mels.iter().map(|&m| mel_to_hz(m)).collect();
    let nb = n_fft / 2 + 1;
    let fft_freqs = linspace(0.0, sr as f64 / 2.0, nb);
    let fdiff: Vec<f64> = (0..n_mels + 1).map(|i| hz[i + 1] - hz[i]).collect();
    (0..n_mels)
        .map(|m| {
            let enorm = 2.0 / (hz[m + 2] - hz[m]);
            (0..nb)
                .map(|k| {
                    let lower = -(hz[m] - fft_freqs[k]) / fdiff[m];
                    let upper = (hz[m + 2] - fft_freqs[k]) / fdiff[m + 1];
                    ((lower.min(upper)).max(0.0) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

impl Mel {
    pub fn new(c: &Config) -> Mel {
        let n = c.n_fft;
        assert!(n.is_power_of_two() && c.win_length <= n);
        // torch.hann_window(win, periodic=False) in float32: 0.5 - 0.5 cos(2 pi i / (win - 1)), centred in n_fft.
        let wl = c.win_length;
        let mut win = vec![0f32; n];
        let left = (n - wl) / 2;
        let step = (std::f64::consts::PI * 2.0 / (wl as f64 - 1.0)) as f32;
        for i in 0..wl {
            win[left + i] = ((i as f32) * step).cos() * -0.5 + 0.5;
        }
        let fbd = mel_filterbank(c.sample_rate, n, c.n_mels);
        let fb = fbd
            .iter()
            .map(|row| {
                let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&w| w != 0.0).map(|x| x + 1).unwrap_or(first);
                (first, row[first..last].iter().map(|&w| w as f64).collect())
            })
            .collect();
        let m = n / 2;
        let bits = m.trailing_zeros();
        let rev_m: Vec<usize> = (0..m).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let mut stage_tw = Vec::new();
        let mut len = 2;
        while len <= m {
            let half = len / 2;
            let mut wr = Vec::with_capacity(half);
            let mut wi = Vec::with_capacity(half);
            for k in 0..half {
                let a = -2.0 * std::f64::consts::PI * k as f64 / len as f64;
                wr.push(a.cos());
                wi.push(a.sin());
            }
            stage_tw.push((wr, wi));
            len <<= 1;
        }
        let mut rfft_wr = Vec::with_capacity(m);
        let mut rfft_wi = Vec::with_capacity(m);
        for k in 0..m {
            let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            rfft_wr.push(a.cos());
            rfft_wi.push(a.sin());
        }
        Mel {
            n_fft: n,
            hop: c.hop_length,
            n_mels: c.n_mels,
            preemph: c.preemph,
            guard: c.log_zero_guard as f64,
            causal: c.stft_causal,
            win,
            fb,
            rev_m,
            stage_tw,
            rfft_wr,
            rfft_wi,
        }
    }

    pub fn n_frames(&self, n_samples: usize) -> usize {
        if self.causal {
            n_samples.saturating_sub(self.hop) / self.hop + 1
        } else {
            n_samples / self.hop + 1
        }
    }

    fn fft_half(&self, re: &mut [f64], im: &mut [f64]) {
        let m = self.n_fft / 2;
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && m >= 16 {
            unsafe { fft_c_512(m, re, im, &self.stage_tw) };
            return;
        }
        // Stage 0 (len = 2, W = 1)
        let mut s = 0;
        while s < m {
            let (ar, ai) = (re[s], im[s]);
            let (br, bi) = (re[s + 1], im[s + 1]);
            re[s] = ar + br;
            im[s] = ai + bi;
            re[s + 1] = ar - br;
            im[s + 1] = ai - bi;
            s += 2;
        }
        // Stage 1 (len = 4, W = {1, -i})
        if m >= 4 {
            let mut s = 0;
            while s < m {
                let (a0r, a0i) = (re[s], im[s]);
                let (b0r, b0i) = (re[s + 2], im[s + 2]);
                re[s] = a0r + b0r;
                im[s] = a0i + b0i;
                re[s + 2] = a0r - b0r;
                im[s + 2] = a0i - b0i;
                let (a1r, a1i) = (re[s + 1], im[s + 1]);
                let (b1r, b1i) = (re[s + 3], im[s + 3]);
                // (b1r + i b1i) * (-i) = b1i - i b1r
                re[s + 1] = a1r + b1i;
                im[s + 1] = a1i - b1r;
                re[s + 3] = a1r - b1i;
                im[s + 3] = a1i + b1r;
                s += 4;
            }
        }
        for (st, (twr, twi)) in self.stage_tw.iter().enumerate().skip(2) {
            let half = 1usize << st;
            let len = half << 1;
            let mut s = 0;
            while s < m {
                for k in 0..half {
                    let (wr, wi) = (twr[k], twi[k]);
                    let (a, b) = (s + k, s + k + half);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
                s += len;
            }
        }
    }

    /// One frame from a contiguous slice of length n_fft -> n_mels log-mels.
    /// Uses real-to-complex FFT via half-size complex FFT (m = n_fft / 2).
    #[inline]
    fn frame_slice(&self, samp: &[f32], re: &mut [f64], im: &mut [f64], pw: &mut [f64], row: &mut [f32]) {
        let m = self.n_fft / 2;
        // Pack even/odd windowed samples directly in bit-reversed order of length m
        for k in 0..m {
            let j = unsafe { *self.rev_m.get_unchecked(k) };
            let i2 = k * 2;
            unsafe {
                *re.get_unchecked_mut(j) = (*samp.get_unchecked(i2) * *self.win.get_unchecked(i2)) as f64;
                *im.get_unchecked_mut(j) = (*samp.get_unchecked(i2 + 1) * *self.win.get_unchecked(i2 + 1)) as f64;
            }
        }
        self.fft_half(re, im);
        // Unpack real FFT power spectrum pw[0..=m]
        let (z0r, z0i) = (re[0], im[0]);
        let x0 = z0r + z0i;
        let xm = z0r - z0i;
        pw[0] = x0 * x0;
        pw[m] = xm * xm;
        let mh = m / 2;
        pw[mh] = re[mh] * re[mh] + im[mh] * im[mh];
        #[cfg(target_arch = "x86_64")]
        if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && mh >= 16 {
            unsafe { rfft_unpack_pw_512(m, re, im, &self.rfft_wr, &self.rfft_wi, pw) };
        } else {
            rfft_unpack_pw_scalar(m, re, im, &self.rfft_wr, &self.rfft_wi, pw);
        }
        #[cfg(not(target_arch = "x86_64"))]
        rfft_unpack_pw_scalar(m, re, im, &self.rfft_wr, &self.rfft_wi, pw);
        for (mi, (first, w)) in self.fb.iter().enumerate() {
            let mut s = 0f64;
            let pws = &pw[*first..*first + w.len()];
            for (j, &wj) in w.iter().enumerate() {
                s += wj * pws[j];
            }
            row[mi] = (s + self.guard).ln() as f32;
        }
    }

    fn offset(&self) -> isize {
        if self.causal {
            -((self.n_fft - self.hop) as isize)
        } else {
            -((self.n_fft / 2) as isize)
        }
    }

    /// waveform (16 kHz mono f32) -> (log-mel features time-major (T, n_mels), T). Whole-signal path (reference for MelStream).
    pub fn compute(&self, wave: &[f32]) -> (Vec<f32>, usize) {
        let n = self.n_fft;
        let mut x = vec![0f32; wave.len()];
        if !wave.is_empty() {
            x[0] = wave[0];
            let pe = self.preemph;
            for i in 1..wave.len() {
                x[i] = wave[i] - pe * wave[i - 1];
            }
        }
        let t_n = self.n_frames(wave.len());
        let offset = self.offset();
        let mut out = vec![0f32; t_n * self.n_mels];
        let m = n / 2;
        let nth = crate::pool::active_threads(crate::kernels::threads()).min(t_n / 32).max(1);
        if nth <= 1 {
            let (mut re, mut im) = (vec![0f64; m], vec![0f64; m]);
            let mut pw = vec![0f64; m + 1];
            let mut tmp = vec![0f32; n];
            for t in 0..t_n {
                let s0 = (t * self.hop) as isize + offset;
                let row = &mut out[t * self.n_mels..(t + 1) * self.n_mels];
                if s0 >= 0 && (s0 as usize) + n <= x.len() {
                    let u0 = s0 as usize;
                    self.frame_slice(&x[u0..u0 + n], &mut re, &mut im, &mut pw, row);
                } else {
                    for i in 0..n {
                        let si = s0 + i as isize;
                        tmp[i] = if si >= 0 && (si as usize) < x.len() { x[si as usize] } else { 0.0 };
                    }
                    self.frame_slice(&tmp, &mut re, &mut im, &mut pw, row);
                }
            }
        } else {
            let out_ptr = out.as_mut_ptr() as usize;
            let nm = self.n_mels;
            let per = t_n.div_ceil(nth);
            crate::pool::parallel_for(nth, |tid, _| {
                let (t0, t1) = (tid * per, ((tid + 1) * per).min(t_n));
                if t0 >= t1 {
                    return;
                }
                let (mut re, mut im) = (vec![0f64; m], vec![0f64; m]);
                let mut pw = vec![0f64; m + 1];
                let mut tmp = vec![0f32; n];
                for t in t0..t1 {
                    let s0 = (t * self.hop) as isize + offset;
                    let row = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(t * nm), nm) };
                    if s0 >= 0 && (s0 as usize) + n <= x.len() {
                        let u0 = s0 as usize;
                        self.frame_slice(&x[u0..u0 + n], &mut re, &mut im, &mut pw, row);
                    } else {
                        for i in 0..n {
                            let si = s0 + i as isize;
                            tmp[i] = if si >= 0 && (si as usize) < x.len() { x[si as usize] } else { 0.0 };
                        }
                        self.frame_slice(&tmp, &mut re, &mut im, &mut pw, row);
                    }
                }
            });
        }
        (out, t_n)
    }

    pub fn stream(&self) -> MelStream<'_> {
        let m = self.n_fft / 2;
        MelStream { mel: self, x: Vec::new(), base: 0, total: 0, last: None, next_t: 0, re: vec![0.0; m], im: vec![0.0; m], pw: vec![0.0; m + 1], tmp: vec![0.0; self.n_fft] }
    }
}

#[inline]
fn rfft_unpack_pw_scalar(m: usize, re: &[f64], im: &[f64], rwr: &[f64], rwi: &[f64], pw: &mut [f64]) {
    let mh = m / 2;
    for k in 1..mh {
        let mk = m - k;
        unsafe {
            let (ar, ai) = (*re.get_unchecked(k), *im.get_unchecked(k));
            let (br, bi) = (*re.get_unchecked(mk), *im.get_unchecked(mk));
            let er = 0.5 * (ar + br);
            let ei = 0.5 * (ai - bi);
            let or = 0.5 * (ai + bi);
            let oi = 0.5 * (br - ar);
            let wr = *rwr.get_unchecked(k);
            let wi = *rwi.get_unchecked(k);
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            let xkr = er + tr;
            let xki = ei + ti;
            let xmr = er - tr;
            let xmi = ti - ei;
            *pw.get_unchecked_mut(k) = xkr * xkr + xki * xki;
            *pw.get_unchecked_mut(mk) = xmr * xmr + xmi * xmi;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn rfft_unpack_pw_512(m: usize, re: &[f64], im: &[f64], rwr: &[f64], rwi: &[f64], pw: &mut [f64]) {
    use std::arch::x86_64::*;
    let mh = m / 2;
    let half = _mm512_set1_pd(0.5);
    let rev = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    let mut k = 1usize;
    while k + 8 <= mh {
        let mk0 = m - (k + 7);
        let ar = _mm512_loadu_pd(re.as_ptr().add(k));
        let ai = _mm512_loadu_pd(im.as_ptr().add(k));
        let br = _mm512_permutexvar_pd(rev, _mm512_loadu_pd(re.as_ptr().add(mk0)));
        let bi = _mm512_permutexvar_pd(rev, _mm512_loadu_pd(im.as_ptr().add(mk0)));
        let er = _mm512_mul_pd(half, _mm512_add_pd(ar, br));
        let ei = _mm512_mul_pd(half, _mm512_sub_pd(ai, bi));
        let or = _mm512_mul_pd(half, _mm512_add_pd(ai, bi));
        let oi = _mm512_mul_pd(half, _mm512_sub_pd(br, ar));
        let wr = _mm512_loadu_pd(rwr.as_ptr().add(k));
        let wi = _mm512_loadu_pd(rwi.as_ptr().add(k));
        let tr = _mm512_fmsub_pd(or, wr, _mm512_mul_pd(oi, wi));
        let ti = _mm512_fmadd_pd(or, wi, _mm512_mul_pd(oi, wr));
        let xkr = _mm512_add_pd(er, tr);
        let xki = _mm512_add_pd(ei, ti);
        let xmr = _mm512_sub_pd(er, tr);
        let xmi = _mm512_sub_pd(ti, ei);
        let pwk = _mm512_fmadd_pd(xkr, xkr, _mm512_mul_pd(xki, xki));
        let pwm = _mm512_fmadd_pd(xmr, xmr, _mm512_mul_pd(xmi, xmi));
        _mm512_storeu_pd(pw.as_mut_ptr().add(k), pwk);
        _mm512_storeu_pd(pw.as_mut_ptr().add(mk0), _mm512_permutexvar_pd(rev, pwm));
        k += 8;
    }
    while k < mh {
        let mk = m - k;
        let (ar, ai) = (*re.get_unchecked(k), *im.get_unchecked(k));
        let (br, bi) = (*re.get_unchecked(mk), *im.get_unchecked(mk));
        let er = 0.5 * (ar + br);
        let ei = 0.5 * (ai - bi);
        let or = 0.5 * (ai + bi);
        let oi = 0.5 * (br - ar);
        let wr = *rwr.get_unchecked(k);
        let wi = *rwi.get_unchecked(k);
        let tr = or * wr - oi * wi;
        let ti = or * wi + oi * wr;
        let xkr = er + tr;
        let xki = ei + ti;
        let xmr = er - tr;
        let xmi = ti - ei;
        *pw.get_unchecked_mut(k) = xkr * xkr + xki * xki;
        *pw.get_unchecked_mut(mk) = xmr * xmr + xmi * xmi;
        k += 1;
    }
}

/// AVX-512 f64 complex FFT of power-of-two length m >= 16 (8 f64s per ZMM for stages half >= 8).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn fft_c_512(m: usize, re: &mut [f64], im: &mut [f64], stage_tw: &[(Vec<f64>, Vec<f64>)]) {
    use std::arch::x86_64::*;
    let rp = re.as_mut_ptr();
    let ip = im.as_mut_ptr();
    // Stage 0 (len = 2, W = 1)
    let mut s = 0;
    while s < m {
        let (ar, ai) = (*rp.add(s), *ip.add(s));
        let (br, bi) = (*rp.add(s + 1), *ip.add(s + 1));
        *rp.add(s) = ar + br;
        *ip.add(s) = ai + bi;
        *rp.add(s + 1) = ar - br;
        *ip.add(s + 1) = ai - bi;
        s += 2;
    }
    // Stage 1 (len = 4, W = {1, -i})
    let mut s = 0;
    while s < m {
        let (a0r, a0i) = (*rp.add(s), *ip.add(s));
        let (b0r, b0i) = (*rp.add(s + 2), *ip.add(s + 2));
        *rp.add(s) = a0r + b0r;
        *ip.add(s) = a0i + b0i;
        *rp.add(s + 2) = a0r - b0r;
        *ip.add(s + 2) = a0i - b0i;
        let (a1r, a1i) = (*rp.add(s + 1), *ip.add(s + 1));
        let (b1r, b1i) = (*rp.add(s + 3), *ip.add(s + 3));
        *rp.add(s + 1) = a1r + b1i;
        *ip.add(s + 1) = a1i - b1r;
        *rp.add(s + 3) = a1r - b1i;
        *ip.add(s + 3) = a1i + b1r;
        s += 4;
    }
    // Stage 2 (len = 8, half = 4 -> 4-wide __m256d)
    {
        let (twr, twi) = &stage_tw[2];
        let wr = _mm256_loadu_pd(twr.as_ptr());
        let wi = _mm256_loadu_pd(twi.as_ptr());
        let mut s = 0;
        while s < m {
            let ar = _mm256_loadu_pd(rp.add(s));
            let ai = _mm256_loadu_pd(ip.add(s));
            let br = _mm256_loadu_pd(rp.add(s + 4));
            let bi = _mm256_loadu_pd(ip.add(s + 4));
            let tr = _mm256_fmsub_pd(br, wr, _mm256_mul_pd(bi, wi));
            let ti = _mm256_fmadd_pd(br, wi, _mm256_mul_pd(bi, wr));
            _mm256_storeu_pd(rp.add(s), _mm256_add_pd(ar, tr));
            _mm256_storeu_pd(ip.add(s), _mm256_add_pd(ai, ti));
            _mm256_storeu_pd(rp.add(s + 4), _mm256_sub_pd(ar, tr));
            _mm256_storeu_pd(ip.add(s + 4), _mm256_sub_pd(ai, ti));
            s += 8;
        }
    }
    // Stages 3.. (len >= 16, half >= 8 -> 8-wide __m512d)
    for (st, (twr, twi)) in stage_tw.iter().enumerate().skip(3) {
        let half = 1usize << st;
        let len = half << 1;
        let wrp = twr.as_ptr();
        let wip = twi.as_ptr();
        let mut s = 0;
        while s < m {
            let mut k = 0;
            while k < half {
                let wr = _mm512_loadu_pd(wrp.add(k));
                let wi = _mm512_loadu_pd(wip.add(k));
                let ar = _mm512_loadu_pd(rp.add(s + k));
                let ai = _mm512_loadu_pd(ip.add(s + k));
                let br = _mm512_loadu_pd(rp.add(s + k + half));
                let bi = _mm512_loadu_pd(ip.add(s + k + half));
                let tr = _mm512_fmsub_pd(br, wr, _mm512_mul_pd(bi, wi));
                let ti = _mm512_fmadd_pd(br, wi, _mm512_mul_pd(bi, wr));
                _mm512_storeu_pd(rp.add(s + k), _mm512_add_pd(ar, tr));
                _mm512_storeu_pd(ip.add(s + k), _mm512_add_pd(ai, ti));
                _mm512_storeu_pd(rp.add(s + k + half), _mm512_sub_pd(ar, tr));
                _mm512_storeu_pd(ip.add(s + k + half), _mm512_sub_pd(ai, ti));
                k += 8;
            }
            s += len;
        }
    }
}

/// Streaming log-mel: push audio in any piece sizes, get frames as soon as their window is complete; finish() emits the tail
/// (zero padded). Output is bit-identical to Mel::compute on the concatenated signal. Keeps only about one window of samples.
pub struct MelStream<'a> {
    mel: &'a Mel,
    /// pre-emphasised samples from global index `base`
    x: Vec<f32>,
    base: usize,
    total: usize,
    last: Option<f32>,
    next_t: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    pw: Vec<f64>,
    tmp: Vec<f32>,
}

impl MelStream<'_> {
    pub fn frames_done(&self) -> usize {
        self.next_t
    }

    /// Append samples; frames that became complete are appended to out (n_mels each). Returns the number of new frames.
    pub fn push(&mut self, wave: &[f32], out: &mut Vec<f32>) -> usize {
        let pe = self.mel.preemph;
        for &v in wave {
            self.x.push(match self.last {
                None => v,
                Some(p) => v - pe * p,
            });
            self.last = Some(v);
        }
        self.total += wave.len();
        let t0 = self.next_t;
        loop {
            let s0 = (self.next_t * self.mel.hop) as isize + self.mel.offset();
            if s0 + self.mel.n_fft as isize > self.total as isize {
                break;
            }
            self.emit(s0, out);
        }
        self.trim();
        self.next_t - t0
    }

    /// End of signal: emit the remaining frames (zero padded past the end).
    pub fn finish(&mut self, out: &mut Vec<f32>) -> usize {
        let t0 = self.next_t;
        let t_n = self.mel.n_frames(self.total);
        while self.next_t < t_n {
            let s0 = (self.next_t * self.mel.hop) as isize + self.mel.offset();
            self.emit(s0, out);
        }
        self.next_t - t0
    }

    fn emit(&mut self, s0: isize, out: &mut Vec<f32>) {
        let nm = self.mel.n_mels;
        let n = self.mel.n_fft;
        let at = out.len();
        out.resize(at + nm, 0.0);
        let (base, total) = (self.base as isize, self.total as isize);
        if s0 >= base && s0 + n as isize <= total {
            let u0 = (s0 - base) as usize;
            self.mel.frame_slice(&self.x[u0..u0 + n], &mut self.re, &mut self.im, &mut self.pw, &mut out[at..]);
        } else {
            for i in 0..n {
                let si = s0 + i as isize;
                self.tmp[i] = if si >= 0 && si < total { self.x[(si - base) as usize] } else { 0.0 };
            }
            self.mel.frame_slice(&self.tmp, &mut self.re, &mut self.im, &mut self.pw, &mut out[at..]);
        }
        self.next_t += 1;
    }

    /// drop samples no future frame can read
    fn trim(&mut self) {
        let s0 = (self.next_t * self.mel.hop) as isize + self.mel.offset();
        let keep_from = s0.max(0) as usize;
        if keep_from > self.base + 4096 {
            let d = keep_from - self.base;
            self.x.drain(..d);
            self.base = keep_from;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mel_for(causal: bool) -> Option<Mel> {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/models/pilotA.lct2");
        let lct = crate::lct2::read(p).ok()?;
        let mut c = crate::config::Config::from_json(&lct.config).ok()?;
        c.stft_causal = causal;
        Some(Mel::new(&c))
    }

    #[test]
    fn stream_matches_whole_signal() {
        for causal in [false, true] {
            let Some(mel) = mel_for(causal) else {
                eprintln!("models/pilotA.lct2 missing: skipped");
                return;
            };
            let mut seed = 12345u64;
            let mut rnd = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            };
            for len in [0usize, 1, 159, 160, 161, 399, 512, 1000, 16000, 37_123] {
                let wave: Vec<f32> = (0..len).map(|_| rnd() * 0.3).collect();
                let (want, t_n) = mel.compute(&wave);
                for piece in [1usize, 7, 160, 1600, 5000] {
                    let mut st = mel.stream();
                    let mut got = Vec::new();
                    for c in wave.chunks(piece) {
                        st.push(c, &mut got);
                    }
                    st.finish(&mut got);
                    assert_eq!(got.len(), t_n * 80, "len {len} piece {piece}");
                    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "len {len} piece {piece} causal {causal}");
                }
            }
        }
    }
}
