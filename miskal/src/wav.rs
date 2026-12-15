//! WAV reader (PCM 8/16/24/32-bit, IEEE float 32/64, WAVE_FORMAT_EXTENSIBLE), channel mean, and a resampler that follows
//! torchaudio.functional.resample defaults (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99).

pub fn read_wav(path: &str) -> Result<(Vec<f32>, usize), String> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    parse_wav(&b).map_err(|e| format!("{path}: {e}"))
}

pub fn parse_wav(b: &[u8]) -> Result<(Vec<f32>, usize), String> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let u16le = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32le = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let mut i = 12;
    let mut fmt: Option<(u16, usize, usize, usize)> = None;
    let mut data: Option<&[u8]> = None;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let len = u32le(i + 4) as usize;
        let body = &b[i + 8..(i + 8 + len).min(b.len())];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err("short fmt chunk".into());
            }
            let mut tag = u16le(i + 8);
            let ch = u16le(i + 10) as usize;
            let sr = u32le(i + 12) as usize;
            let bits = u16le(i + 22) as usize;
            if tag == 0xFFFE && body.len() >= 26 {
                tag = u16le(i + 8 + 24);
            }
            fmt = Some((tag, ch, sr, bits));
        } else if id == b"data" {
            data = Some(body);
        }
        i += 8 + len + (len & 1);
    }
    let (tag, ch, sr, bits) = fmt.ok_or("no fmt chunk")?;
    let data = data.ok_or("no data chunk")?;
    check_fmt(tag, ch, bits, data.len())?;
    let mut out = Vec::with_capacity(data.len() / (bits / 8 * ch));
    decode_frames(tag, ch, bits, data, &mut out);
    Ok((out, sr))
}

fn check_fmt(tag: u16, ch: usize, bits: usize, data_len: usize) -> Result<(), String> {
    if ch == 0 {
        return Err("zero channels".into());
    }
    if bits < 8 {
        return Err(format!("unsupported wav encoding (format {tag}, {bits} bits)"));
    }
    let ok = matches!((tag, bits), (1, 8) | (1, 16) | (1, 24) | (1, 32) | (3, 32) | (3, 64));
    if !ok && data_len >= (bits / 8).max(1) * ch {
        return Err(format!("unsupported wav encoding (format {tag}, {bits} bits)"));
    }
    Ok(())
}

/// whole frames in `data` -> mono f32 (channel mean), appended to out
fn decode_frames(tag: u16, ch: usize, bits: usize, data: &[u8], out: &mut Vec<f32>) {
    let bps = bits / 8;
    let nfr = data.len() / (bps * ch);
    let sample = |k: usize| -> f32 {
        let o = k * bps;
        match (tag, bits) {
            (1, 8) => (data[o] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes([data[o], data[o + 1]]) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, data[o], data[o + 1], data[o + 2]]) >> 8) as f32 / 8388608.0,
            (1, 32) => i32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as f32 / 2147483648.0,
            (3, 32) => f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]),
            (3, 64) => f64::from_le_bytes(data[o..o + 8].try_into().unwrap()) as f32,
            _ => f32::NAN,
        }
    };
    for f in 0..nfr {
        if ch == 1 {
            out.push(sample(f));
        } else {
            let mut s = 0f32;
            for c in 0..ch {
                s += sample(f * ch + c);
            }
            out.push(s / ch as f32);
        }
    }
}

/// WAV file read in pieces (never the whole file in memory); same samples as read_wav.
pub struct WavReader {
    f: std::fs::File,
    tag: u16,
    ch: usize,
    bits: usize,
    pub sample_rate: usize,
    /// frames in the data chunk
    pub frames: usize,
    left: usize,
    buf: Vec<u8>,
}

impl WavReader {
    pub fn open(path: &str) -> Result<WavReader, String> {
        use std::io::{Read, Seek, SeekFrom};
        let err = |e: std::io::Error| format!("{path}: {e}");
        let mut f = std::fs::File::open(path).map_err(err)?;
        let flen = f.metadata().map_err(err)?.len() as usize;
        let mut h = [0u8; 12];
        if flen < 12 || f.read_exact(&mut h).is_err() || &h[0..4] != b"RIFF" || &h[8..12] != b"WAVE" {
            return Err(format!("{path}: not a RIFF/WAVE file"));
        }
        // walk the chunks like parse_wav: the last fmt / data chunk wins, a chunk running past the end is cut at the end
        let mut i = 12usize;
        let mut fmt: Option<(u16, usize, usize, usize)> = None;
        let mut data: Option<(usize, usize)> = None;
        while i + 8 <= flen {
            let mut ch = [0u8; 8];
            f.seek(SeekFrom::Start(i as u64)).map_err(err)?;
            f.read_exact(&mut ch).map_err(err)?;
            let len = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]) as usize;
            let body_len = len.min(flen - (i + 8));
            if &ch[0..4] == b"fmt " {
                if body_len < 16 {
                    return Err(format!("{path}: short fmt chunk"));
                }
                let mut b = vec![0u8; body_len.min(64)];
                f.read_exact(&mut b).map_err(err)?;
                let u16le = |k: usize| u16::from_le_bytes([b[k], b[k + 1]]);
                let mut tag = u16le(0);
                let nch = u16le(2) as usize;
                let sr = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
                let bits = u16le(14) as usize;
                if tag == 0xFFFE && b.len() >= 26 {
                    tag = u16le(24);
                }
                fmt = Some((tag, nch, sr, bits));
            } else if &ch[0..4] == b"data" {
                data = Some((i + 8, body_len));
            }
            i += 8 + len + (len & 1);
        }
        let (tag, nch, sr, bits) = fmt.ok_or_else(|| format!("{path}: no fmt chunk"))?;
        let (off, dlen) = data.ok_or_else(|| format!("{path}: no data chunk"))?;
        check_fmt(tag, nch, bits, dlen).map_err(|e| format!("{path}: {e}"))?;
        f.seek(SeekFrom::Start(off as u64)).map_err(err)?;
        let frames = dlen / ((bits / 8).max(1) * nch);
        Ok(WavReader { f, tag, ch: nch, bits, sample_rate: sr, frames, left: frames, buf: Vec::new() })
    }

    /// next up to `max` frames (mono f32) into out (cleared first); 0 at the end
    pub fn read(&mut self, max: usize, out: &mut Vec<f32>) -> Result<usize, String> {
        use std::io::Read;
        out.clear();
        let n = self.left.min(max);
        if n == 0 {
            return Ok(0);
        }
        let fb = (self.bits / 8) * self.ch;
        self.buf.resize(n * fb, 0);
        self.f.read_exact(&mut self.buf).map_err(|e| e.to_string())?;
        decode_frames(self.tag, self.ch, self.bits, &self.buf, out);
        self.left -= n;
        Ok(n)
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// torchaudio.functional.resample(x, orig, new) with default arguments.
pub fn resample(x: &[f32], orig: usize, new: usize) -> Vec<f32> {
    if orig == new {
        return x.to_vec();
    }
    let g = gcd(orig, new);
    let (o, n) = (orig / g, new / g);
    let lpw = 6.0f64;
    let base = (o.min(n) as f64) * 0.99;
    let width = (lpw * o as f64 / base).ceil() as isize;
    let klen = (2 * width + o as isize) as usize;
    let mut kernels = vec![0f32; n * klen];
    let scale = base / o as f64;
    for p in 0..n {
        for j in 0..klen {
            let idx = (j as isize - width) as f64 / o as f64;
            let mut t = (-(p as f64) / n as f64 + idx) * base;
            t = t.clamp(-lpw, lpw);
            let w = (t * std::f64::consts::PI / lpw / 2.0).cos().powi(2);
            let tp = t * std::f64::consts::PI;
            let s = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            kernels[p * klen + j] = (s * w * scale) as f32;
        }
    }
    let len = x.len();
    let target = ((n as u128 * len as u128).div_ceil(o as u128)) as usize;
    // padded = [width zeros] x [width + o zeros]; conv1d stride o
    let get = |i: isize| -> f32 {
        let k = i - width;
        if k >= 0 && (k as usize) < len { x[k as usize] } else { 0.0 }
    };
    let padded_len = len + 2 * width as usize + o;
    let frames = (padded_len - klen) / o + 1;
    let mut out = Vec::with_capacity(frames * n);
    for f in 0..frames {
        for p in 0..n {
            let mut s = 0f32;
            for j in 0..klen {
                s += kernels[p * klen + j] * get((f * o + j) as isize);
            }
            out.push(s);
        }
    }
    out.truncate(target);
    out
}
