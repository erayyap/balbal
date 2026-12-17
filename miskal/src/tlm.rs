//! Ternary Transformer LM (`TLM1`, stt/loopctc_v2/lm.py TernaryTransformerLM): BitNet-b1.58 blocks (pre-norm, GQA, interleaved
//! RoPE, SubLN before o_proj / down_proj, gated ReLU^2 FFN), tied int4 g64 embedding / output head, no biases.
//! Used two ways: inside a factorized transducer (`.lct2` with `vocab_lm`) and as an external shallow-fusion LM (`.tlm`).
//! Decoding keeps one KV entry per prefix-trie node; a step attends over the node's ancestors (same maths as `_eval_step_batch`).
use crate::lct2::{f16_to_f32, Fmt};
use crate::linear::{Linear, WData};
use crate::model::Kernel;

#[derive(Clone, Debug)]
pub struct TlmConfig {
    /// SPM pieces 0..V-1; BOS/EOS = V; the LM's softmax has V + 1 classes
    pub vocab: usize,
    pub d: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub rope_base: f32,
}

impl TlmConfig {
    pub fn dh(&self) -> usize {
        self.d / self.n_heads
    }
    /// floats of one KV entry (all layers, k and v)
    pub fn kv_stride(&self) -> usize {
        self.n_layers * 2 * self.n_kv * self.dh()
    }
}

struct TBlock {
    norm1: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    sub_attn_norm: Vec<f32>,
    o: Linear,
    norm2: Vec<f32>,
    gate: Linear,
    up: Linear,
    sub_ffn_norm: Vec<f32>,
    down: Linear,
}

pub struct Tlm {
    pub cfg: TlmConfig,
    emb: Linear,
    blocks: Vec<TBlock>,
    final_norm: Vec<f32>,
    /// rope tables (max_seq_len x dh/2)
    cos: Vec<f32>,
    sin: Vec<f32>,
    pub file_bytes: usize,
    pub n_params: usize,
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

fn ju(v: &serde_json::Value, k: &str) -> Result<usize, String> {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| format!("tlm header: missing {k}"))
}

/// RMSNorm (lm.RMSNorm, eps 1e-6): y = x * rsqrt(mean(x^2) + eps) * w
/// out[j] = dot(q, K[j]) * scale for the nj keys stored transposed (kt[z * nj + j]); the same arithmetic as
/// linear::dot_f32 per key (16 lane accumulators over z mod 16, fma chain over z / 16, lanes summed in order), 16 keys at
/// a time.
fn scores_t(q: &[f32], kt: &[f32], nj: usize, scale: f32, out: &mut [f32]) {
    let dh = q.len();
    if dh % 16 != 0 {
        let mut col = vec![0f32; dh];
        for j in 0..nj {
            for z in 0..dh {
                col[z] = kt[z * nj + j];
            }
            out[j] = crate::linear::dot_f32(q, &col) * scale;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni {
        unsafe { x86::scores_t_512(q, kt, nj, scale, out) };
        return;
    }
    let mut j0 = 0;
    while j0 < nj {
        let w = 16.min(nj - j0);
        let mut s = [0f32; 16];
        for a in 0..16 {
            let mut t = [0f32; 16];
            let mut z = a;
            while z < dh {
                let (qz, kr) = (q[z], &kt[z * nj + j0..z * nj + j0 + w]);
                for l in 0..w {
                    t[l] = crate::linear::fma(qz, kr[l], t[l]);
                }
                z += 16;
            }
            for l in 0..w {
                s[l] += t[l];
            }
        }
        for l in 0..w {
            out[j0 + l] = s[l] * scale;
        }
        j0 += w;
    }
}

/// y = sum_j (p[j] / den) * V[j][off..off + y.len()], accumulated in j order with a multiply then an add per term
/// (ops::axpy arithmetic) starting from zero.
fn weighted_sum(p: &[f32], den: f32, vv: &[f32], kvd: usize, off: usize, y: &mut [f32]) {
    let dh = y.len();
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::isa() == crate::kernels::Isa::Avx512Vnni && dh == 64 {
        unsafe { x86::weighted_sum_64(p, den, vv, kvd, off, y) };
        return;
    }
    y.fill(0.0);
    for (j, &pj) in p.iter().enumerate() {
        let a = pj / den;
        let vr = &vv[j * kvd + off..j * kvd + off + dh];
        for z in 0..dh {
            y[z] += a * vr[z];
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn madd(a: __m512, b: __m512, c: __m512) -> __m512 {
        if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
            _mm512_fmadd_ps(a, b, c)
        } else {
            _mm512_add_ps(_mm512_mul_ps(a, b), c)
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn scores_t_512(q: &[f32], kt: &[f32], nj: usize, scale: f32, out: &mut [f32]) {
        let dh = q.len();
        let nb = dh / 16;
        let sv = _mm512_set1_ps(scale);
        let mut j0 = 0;
        while j0 < nj {
            let w = 16.min(nj - j0);
            let mask: __mmask16 = if w == 16 { 0xffff } else { (1u16 << w) - 1 };
            let mut s = _mm512_setzero_ps();
            for a in 0..16 {
                let mut t = _mm512_setzero_ps();
                for b in 0..nb {
                    let z = a + 16 * b;
                    let k = _mm512_maskz_loadu_ps(mask, kt.as_ptr().add(z * nj + j0));
                    t = madd(_mm512_set1_ps(*q.get_unchecked(z)), k, t);
                }
                s = _mm512_add_ps(s, t);
            }
            _mm512_mask_storeu_ps(out.as_mut_ptr().add(j0), mask, _mm512_mul_ps(s, sv));
            j0 += w;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn weighted_sum_64(p: &[f32], den: f32, vv: &[f32], kvd: usize, off: usize, y: &mut [f32]) {
        let (mut y0, mut y1, mut y2, mut y3) = (_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps());
        for (j, &pj) in p.iter().enumerate() {
            let a = _mm512_set1_ps(pj / den);
            let v = vv.as_ptr().add(j * kvd + off);
            y0 = _mm512_add_ps(y0, _mm512_mul_ps(a, _mm512_loadu_ps(v)));
            y1 = _mm512_add_ps(y1, _mm512_mul_ps(a, _mm512_loadu_ps(v.add(16))));
            y2 = _mm512_add_ps(y2, _mm512_mul_ps(a, _mm512_loadu_ps(v.add(32))));
            y3 = _mm512_add_ps(y3, _mm512_mul_ps(a, _mm512_loadu_ps(v.add(48))));
        }
        _mm512_storeu_ps(y.as_mut_ptr(), y0);
        _mm512_storeu_ps(y.as_mut_ptr().add(16), y1);
        _mm512_storeu_ps(y.as_mut_ptr().add(32), y2);
        _mm512_storeu_ps(y.as_mut_ptr().add(48), y3);
    }
}

fn rmsnorm6(x: &[f32], w: &[f32], y: &mut [f32]) {
    let mut s = 0f32;
    for &v in x {
        s += v * v;
    }
    let r = 1.0 / (s / x.len() as f32 + 1e-6).sqrt();
    for i in 0..x.len() {
        y[i] = x[i] * r * w[i];
    }
}

impl Tlm {
    pub fn read(path: &str, kernel: Kernel) -> Result<Tlm, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::parse(&b, kernel)
    }

    /// Parse a TLM1 or TLM2 blob (a `.tlm` file or the `vocab_lm` payload of a `.lct2`).
    pub fn parse(blob: &[u8], kernel: Kernel) -> Result<Tlm, String> {
        if blob.len() >= 4 && &blob[..4] == b"TLM2" {
            return Self::parse(&crate::lct2::tlm2_to_tlm1(blob)?, kernel);
        }
        if blob.len() < 8 || &blob[..4] != b"TLM1" {
            return Err("not a TLM1 blob".into());
        }
        let hlen = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
        let hb = blob.get(8..8 + hlen).ok_or("tlm: truncated header")?;
        let hd: serde_json::Value = serde_json::from_slice(hb).map_err(|e| format!("tlm header json: {e}"))?;
        let base = 8 + hlen;
        let c = hd.get("config").ok_or("tlm: no config")?;
        let cfg = TlmConfig {
            vocab: ju(c, "vocab_size")?,
            d: ju(c, "d_model")?,
            n_layers: ju(c, "n_layers")?,
            n_heads: ju(c, "n_heads")?,
            n_kv: ju(c, "n_kv_heads")?,
            d_ff: ju(c, "d_ff")?,
            max_seq_len: ju(c, "max_seq_len")?,
            rope_base: c.get("rope_base").and_then(|x| x.as_f64()).unwrap_or(10000.0) as f32,
        };
        if cfg.d % cfg.n_heads != 0 || cfg.n_heads % cfg.n_kv != 0 || cfg.dh() % 2 != 0 {
            return Err("tlm: bad head geometry".into());
        }
        let payload = &blob[base..];
        let get = |off: usize, len: usize| payload.get(off..off + len).ok_or_else(|| "tlm: payload out of range".to_string());
        let mut lin: std::collections::HashMap<String, Linear> = std::collections::HashMap::new();
        let mut n_params = 0usize;
        for t in hd.get("tensors").and_then(|x| x.as_array()).ok_or("tlm: no tensors")? {
            let name = t.get("name").and_then(|x| x.as_str()).ok_or("tlm: tensor name")?.to_string();
            let shape: Vec<usize> = t.get("shape").and_then(|x| x.as_array()).ok_or("tlm: shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
            let (n_out, k) = (shape[0], shape[1..].iter().product::<usize>());
            let n = ju(t, "n")?;
            if n != n_out * k {
                return Err(format!("{name}: n mismatch"));
            }
            let cb = get(ju(t, "off")?, ju(t, "len")?)?;
            let scales = f16s(get(ju(t, "soff")?, ju(t, "slen")?)?);
            let (fmt, codes, gs) = match t.get("fmt").and_then(|x| x.as_str()) {
                Some("ternary") => {
                    let mut q = Vec::with_capacity(n.div_ceil(5) * 5);
                    for &byte in cb {
                        let mut p = byte as i32;
                        for _ in 0..5 {
                            q.push((p % 3 - 1) as i8);
                            p /= 3;
                        }
                    }
                    if q.len() < n || scales.len() != n_out {
                        return Err(format!("{name}: truncated ternary tensor"));
                    }
                    q.truncate(n);
                    (Fmt::Ternary, q, k)
                }
                Some("int4") => {
                    let g = ju(t, "group")?;
                    let mut q = Vec::with_capacity(cb.len() * 2);
                    for &byte in cb {
                        q.push(((byte & 15) as i32 - 7) as i8);
                        q.push(((byte >> 4) as i32 - 7) as i8);
                    }
                    if q.len() < n || k % g != 0 || scales.len() != n / g {
                        return Err(format!("{name}: int4 groups must tile rows"));
                    }
                    q.truncate(n);
                    (Fmt::Int4, q, g)
                }
                f => return Err(format!("{name}: unknown format {f:?}")),
            };
            n_params += n;
            let mut l = Linear { n: n_out, k, w: WData::Codes { fmt, codes, scales, gs }, b: None, packed: None, #[cfg(target_os = "linux")] gpu: None };
            if kernel != Kernel::Ref {
                l.pack();
                if let Some(p) = l.packed.as_mut() {
                    p.f32_act = kernel == Kernel::F32;
                }
            }
            lin.insert(name, l);
        }
        let nm = hd.get("norms").ok_or("tlm: no norms")?;
        let raw = f16s(get(ju(nm, "off")?, ju(nm, "len")?)?);
        let mut norms: std::collections::HashMap<String, Vec<f32>> = std::collections::HashMap::new();
        let mut pos = 0;
        let names = nm.get("names").and_then(|x| x.as_array()).ok_or("tlm: norm names")?;
        let shapes = nm.get("shapes").and_then(|x| x.as_array()).ok_or("tlm: norm shapes")?;
        for (n, s) in names.iter().zip(shapes) {
            let k: usize = s.as_array().ok_or("tlm: norm shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).product();
            norms.insert(n.as_str().unwrap_or("").to_string(), raw.get(pos..pos + k).ok_or("tlm: norms truncated")?.to_vec());
            pos += k;
            n_params += k;
        }
        let mut take_l = |n: &str| lin.remove(n).ok_or_else(|| format!("tlm: missing {n}"));
        let emb = take_l("tok_emb.weight")?;
        if emb.n != cfg.vocab + 1 || emb.k != cfg.d {
            return Err("tlm: embedding shape".into());
        }
        let mut blocks = Vec::new();
        for i in 0..cfg.n_layers {
            let p = format!("blocks.{i}");
            let mut nrm = |n: &str| norms.remove(&format!("{p}.{n}.weight")).ok_or_else(|| format!("tlm: missing {p}.{n}"));
            let (norm1, sub_attn_norm, norm2, sub_ffn_norm) = (nrm("norm1")?, nrm("sub_attn_norm")?, nrm("norm2")?, nrm("sub_ffn_norm")?);
            blocks.push(TBlock {
                norm1,
                q: take_l(&format!("{p}.q_proj.weight"))?,
                k: take_l(&format!("{p}.k_proj.weight"))?,
                v: take_l(&format!("{p}.v_proj.weight"))?,
                sub_attn_norm,
                o: take_l(&format!("{p}.o_proj.weight"))?,
                norm2,
                gate: take_l(&format!("{p}.gate_proj.weight"))?,
                up: take_l(&format!("{p}.up_proj.weight"))?,
                sub_ffn_norm,
                down: take_l(&format!("{p}.down_proj.weight"))?,
            });
        }
        let final_norm = norms.remove("final_norm.weight").ok_or("tlm: missing final_norm")?;
        if !lin.is_empty() || !norms.is_empty() {
            return Err(format!("tlm: unused tensors {:?} {:?}", lin.keys().collect::<Vec<_>>(), norms.keys().collect::<Vec<_>>()));
        }
        // lm._precompute_rope: inv_freq = 1 / base^(arange(0, dh, 2) / dh), freqs = outer(pos, inv_freq) in f32
        let (dh, ms) = (cfg.dh(), cfg.max_seq_len);
        let half = dh / 2;
        let (mut cos, mut sin) = (vec![0f32; ms * half], vec![0f32; ms * half]);
        for i in 0..half {
            let inv = 1.0f32 / cfg.rope_base.powf((2 * i) as f32 / dh as f32);
            for p in 0..ms {
                let f = p as f32 * inv;
                cos[p * half + i] = (f as f64).cos() as f32;
                sin[p * half + i] = (f as f64).sin() as f32;
            }
        }
        Ok(Tlm { cfg, emb, blocks, final_norm, cos, sin, file_bytes: blob.len(), n_params })
    }

    pub fn weight_ram_bytes(&self) -> usize {
        let mut b = self.emb.ram_bytes() + (self.cos.len() + self.sin.len() + self.final_norm.len()) * 4;
        for bl in &self.blocks {
            b += bl.q.ram_bytes() + bl.k.ram_bytes() + bl.v.ram_bytes() + bl.o.ram_bytes() + bl.gate.ram_bytes() + bl.up.ram_bytes() + bl.down.ram_bytes();
            b += (bl.norm1.len() + bl.norm2.len() + bl.sub_attn_norm.len() + bl.sub_ffn_norm.len()) * 4;
        }
        b
    }

    /// LM tokens evaluated so far (all steps, process-wide; for LCT_PROF)
    pub fn step_tokens() -> usize {
        LM_TOK.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Log-probs over V + 1 from final-normed hidden states (n x d): tied output head + log_softmax. Row-independent, so
    /// recomputing a row later gives the same values as `step` did.
    pub fn head(&self, h: &[f32], n: usize, lp_out: &mut [f32]) {
        let v1 = self.cfg.vocab + 1;
        let _ph = crate::prof::scope("lm.head");
        self.emb.forward(h, n, &mut lp_out[..n * v1]);
        for i in 0..n {
            crate::ops::log_softmax(&mut lp_out[i * v1..(i + 1) * v1]);
        }
    }

    /// Advance N prefix states by one token each (`_eval_step_batch`).
    /// past[i]: KV entries of item i's prefix state, oldest first (at most max_seq_len - 1; each kv_stride floats, layout
    /// [layer][k | v][n_kv * dh]); its position is past[i].len(). Writes the new token's KV entry (N x kv_stride), the
    /// final-normed hidden state (N x d) and log_softmax over the V + 1 classes (N x (V + 1)).
    pub fn step(&self, past: &[Vec<&[f32]>], toks: &[usize], kv_out: &mut [f32], h_out: &mut [f32], lp_out: &mut [f32]) {
        let c = &self.cfg;
        let n = toks.len();
        if n == 0 {
            return;
        }
        let (d, dh, nh, nkv, dff) = (c.d, c.dh(), c.n_heads, c.n_kv, c.d_ff);
        let kvd = nkv * dh;
        let half = dh / 2;
        let rep = nh / nkv;
        let stride = c.kv_stride();
        let scale = 1.0 / (dh as f32).sqrt();
        let mut x = vec![0f32; n * d];
        for (i, &t) in toks.iter().enumerate() {
            self.emb.row(t, &mut x[i * d..(i + 1) * d]);
        }
        let mut h = vec![0f32; n * d];
        let mut q = vec![0f32; n * d];
        let mut kn = vec![0f32; n * kvd];
        let mut vn = vec![0f32; n * kvd];
        let mut y = vec![0f32; n * d];
        let mut o = vec![0f32; n * d];
        let mut g = vec![0f32; n * dff];
        let mut u = vec![0f32; n * dff];
        let mut sc = vec![0f32; c.max_seq_len + 1];
        let (mut kt, mut vv) = (Vec::new(), Vec::new());
        let rope = |v: &mut [f32], p: usize| {
            let (cs, sn) = (&self.cos[p * half..(p + 1) * half], &self.sin[p * half..(p + 1) * half]);
            for j in 0..half {
                let (x1, x2) = (v[2 * j], v[2 * j + 1]);
                v[2 * j] = x1 * cs[j] - x2 * sn[j];
                v[2 * j + 1] = x1 * sn[j] + x2 * cs[j];
            }
        };
        for (li, b) in self.blocks.iter().enumerate() {
            for i in 0..n {
                rmsnorm6(&x[i * d..(i + 1) * d], &b.norm1, &mut h[i * d..(i + 1) * d]);
            }
            b.q.forward(&h, n, &mut q);
            b.k.forward(&h, n, &mut kn);
            b.v.forward(&h, n, &mut vn);
            for i in 0..n {
                let p = past[i].len().min(c.max_seq_len - 1);
                for hh in 0..nh {
                    rope(&mut q[i * d + hh * dh..i * d + (hh + 1) * dh], p);
                }
                for hh in 0..nkv {
                    rope(&mut kn[i * kvd + hh * dh..i * kvd + (hh + 1) * dh], p);
                }
                let e = &mut kv_out[i * stride + li * 2 * kvd..i * stride + (li + 1) * 2 * kvd];
                e[..kvd].copy_from_slice(&kn[i * kvd..(i + 1) * kvd]);
                e[kvd..].copy_from_slice(&vn[i * kvd..(i + 1) * kvd]);
                // attention over past entries + the new one: gather this layer's keys (transposed, per kv head) and values
                let pe = &past[i];
                let np = pe.len();
                let nj = np + 1;
                kt.resize(nkv * dh * nj, 0.0);
                vv.resize(nj * kvd, 0.0);
                for j in 0..nj {
                    let (kr, vr) = if j < np {
                        let e = &pe[j][li * 2 * kvd..(li + 1) * 2 * kvd];
                        (&e[..kvd], &e[kvd..])
                    } else {
                        (&kn[i * kvd..(i + 1) * kvd], &vn[i * kvd..(i + 1) * kvd])
                    };
                    for (z, &kz) in kr.iter().enumerate() {
                        kt[z * nj + j] = kz;
                    }
                    vv[j * kvd..(j + 1) * kvd].copy_from_slice(vr);
                }
                for hh in 0..nh {
                    let kh = hh / rep;
                    let qh = &q[i * d + hh * dh..i * d + (hh + 1) * dh];
                    scores_t(qh, &kt[kh * dh * nj..(kh + 1) * dh * nj], nj, scale, &mut sc[..nj]);
                    let mut m = f32::NEG_INFINITY;
                    for &x in &sc[..nj] {
                        m = m.max(x);
                    }
                    let den = crate::ops::exp_sub_sum(&mut sc[..nj], m);
                    weighted_sum(&sc[..nj], den, &vv, kvd, kh * dh, &mut y[i * d + hh * dh..i * d + (hh + 1) * dh]);
                }
                rmsnorm6(&y[i * d..(i + 1) * d], &b.sub_attn_norm, &mut h[i * d..(i + 1) * d]);
            }
            b.o.forward(&h, n, &mut o);
            for j in 0..n * d {
                x[j] += o[j];
            }
            for i in 0..n {
                rmsnorm6(&x[i * d..(i + 1) * d], &b.norm2, &mut h[i * d..(i + 1) * d]);
            }
            b.gate.forward(&h, n, &mut g);
            b.up.forward(&h, n, &mut u);
            for j in 0..n * dff {
                let r = g[j].max(0.0);
                g[j] = r * r * u[j];
            }
            for i in 0..n {
                let (gi, ui) = (&g[i * dff..(i + 1) * dff], &mut u[i * dff..(i + 1) * dff]);
                rmsnorm6(gi, &b.sub_ffn_norm, ui);
            }
            b.down.forward(&u, n, &mut o);
            for j in 0..n * d {
                x[j] += o[j];
            }
        }
        for i in 0..n {
            rmsnorm6(&x[i * d..(i + 1) * d], &self.final_norm, &mut h_out[i * d..(i + 1) * d]);
        }
        LM_TOK.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        self.head(&h_out[..n * d], n, lp_out);
    }
}

static LM_TOK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
mod attn_test {
    /// scores_t / weighted_sum == dot_f32 per key and ops::axpy per value, bit for bit, for every key count.
    #[test]
    fn transposed_attention_matches_dot_axpy() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let (dh, kvd, off) = (64usize, 128usize, 64usize);
        for nj in [1usize, 5, 16, 17, 40, 255] {
            let q: Vec<f32> = (0..dh).map(|_| rnd()).collect();
            let k: Vec<Vec<f32>> = (0..nj).map(|_| (0..dh).map(|_| rnd()).collect()).collect();
            let mut kt = vec![0f32; dh * nj];
            for j in 0..nj {
                for z in 0..dh {
                    kt[z * nj + j] = k[j][z];
                }
            }
            let mut got = vec![0f32; nj];
            super::scores_t(&q, &kt, nj, 0.125, &mut got);
            for j in 0..nj {
                assert_eq!(got[j].to_bits(), (crate::linear::dot_f32(&q, &k[j]) * 0.125).to_bits(), "score nj {nj} j {j}");
            }
            let p: Vec<f32> = (0..nj).map(|_| rnd().abs()).collect();
            let vv: Vec<f32> = (0..nj * kvd).map(|_| rnd()).collect();
            let den = 1.7f32;
            let mut y = vec![0f32; dh];
            super::weighted_sum(&p, den, &vv, kvd, off, &mut y);
            let mut want = vec![0f32; dh];
            for j in 0..nj {
                crate::ops::axpy(p[j] / den, &vv[j * kvd + off..j * kvd + off + dh], &mut want);
            }
            for z in 0..dh {
                assert_eq!(y[z].to_bits(), want[z].to_bits(), "pv nj {nj} z {z}");
            }
        }
    }
}
