//! loopctc v2 network, batch size 1 (so every padding mask of the reference is a no-op).
//! Mirrors stt/loopctc_v2/model.py LoopCTC.forward + stt/diffctc_v1 (Stem8x, SelfAttention, SwiGLU, RoPE).
use crate::config::Config;
use crate::lct2::Lct2;
use crate::linear::{Linear, WData};
use crate::mel::Mel;
use crate::ops::*;

pub type DumpFn<'a> = dyn FnMut(&str, &[f32], &[usize]) + 'a;

/// How the loader stores the big matmul weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// int8 codes, exact f32 reference loops
    Ref,
    /// packed 2/4-bit weights x int8 activations
    Int8,
    /// packed 2/4-bit weights x f32 activations (lossless)
    F32,
}

pub struct Loader {
    lct: Lct2,
    kernel: Kernel,
    rnnt_exact: bool,
}

impl Loader {
    pub fn new(lct: Lct2, kernel: Kernel, rnnt_exact: bool) -> Loader {
        Loader { lct, kernel, rnnt_exact }
    }

    pub fn has(&self, name: &str) -> bool {
        self.lct.has_q(name) || self.lct.small.contains_key(name)
    }

    pub fn small(&mut self, name: &str) -> Result<Vec<f32>, String> {
        if let Some(t) = self.lct.small.remove(name) {
            return Ok(t.data);
        }
        if let Some(q) = self.lct.take_q(name) {
            let q = q?;
            // a quantized tensor read as a plain array (never happens for the v2 precision map, kept for robustness)
            let n = q.codes.len();
            let mut out = vec![0f32; n];
            for i in 0..n {
                let s = if q.group == 0 { q.scales[i / (n / q.shape[0])] } else { q.scales[i / q.group] };
                out[i] = q.codes[i] as f32 * s;
            }
            return Ok(out);
        }
        Err(format!("missing tensor {name}"))
    }

    pub fn linear(&mut self, prefix: &str, bias: bool) -> Result<Linear, String> {
        let wn = format!("{prefix}.weight");
        let b = if bias { Some(self.small(&format!("{prefix}.bias"))?) } else { None };
        if let Some(q) = self.lct.take_q(&wn) {
            let q = q?;
            let n = q.shape[0];
            let k = q.codes.len() / n;
            let gs = if q.group == 0 { k } else { q.group };
            if k % gs == 0 {
                let mut l = Linear { n, k, w: WData::Codes { fmt: q.fmt, codes: q.codes, scales: q.scales, gs }, b, packed: None, #[cfg(target_os = "linux")] gpu: None };
                let pack = match self.kernel {
                    Kernel::Ref => false,
                    Kernel::F32 => true,
                    Kernel::Int8 => !(self.rnnt_exact && prefix.starts_with("rnnt.")),
                };
                if pack {
                    l.pack();
                    if let Some(p) = l.packed.as_mut() {
                        p.f32_act = self.kernel == Kernel::F32;
                    }
                }
                return Ok(l);
            }
            // groups straddle rows: widen to f32 (correct, more RAM; not hit by the v2 shapes)
            let mut w = vec![0f32; n * k];
            for i in 0..n * k {
                w[i] = q.codes[i] as f32 * q.scales[i / gs];
            }
            return Ok(Linear { n, k, w: WData::Dense(w), b, packed: None, #[cfg(target_os = "linux")] gpu: None });
        }
        let t = self.lct.small.remove(&wn).ok_or_else(|| format!("missing tensor {wn}"))?;
        let n = t.shape[0];
        let k = t.data.len() / n;
        Ok(Linear { n, k, w: WData::Dense(t.data), b, packed: None, #[cfg(target_os = "linux")] gpu: None })
    }

    pub fn leftover(&self) -> Vec<String> {
        let mut v: Vec<String> = self.lct.q.keys().chain(self.lct.small.keys()).cloned().collect();
        v.sort();
        v
    }
}

pub struct FF {
    w12: Linear,
    w3: Linear,
    h: usize,
}

pub struct Attn {
    qkv: Linear,
    out: Linear,
    qn: Vec<f32>,
    kn: Vec<f32>,
    gate: Option<Linear>,
}

pub struct ConvM {
    pw1: Linear,
    dw: Vec<f32>,
    dwb: Vec<f32>,
    norm: Vec<f32>,
    pw2: Linear,
}

pub struct Block {
    n1: Option<Vec<f32>>,
    ff1: Option<FF>,
    n2: Vec<f32>,
    attn: Attn,
    n3: Vec<f32>,
    conv: ConvM,
    n4: Vec<f32>,
    ff2: FF,
    n5: Option<Vec<f32>>,
}

pub struct Stem {
    c: usize,
    conv1_w: Vec<f32>,
    conv1_b: Vec<f32>,
    dws: Vec<(Vec<f32>, Vec<f32>, Linear)>,
    out: Linear,
    f_out: usize,
}

pub struct Rnnt {
    pub v: usize,
    e: usize,
    emb: Linear,
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    ipg: usize,
    pred_proj: Linear,
    enc_proj: Linear,
    out: Linear,
}

pub struct Model {
    pub cfg: Config,
    pub mel: Mel,
    stem: Stem,
    prelude: Vec<Block>,
    core: Vec<Block>,
    coda: Vec<Block>,
    loop_emb: Vec<f32>,
    film_s: Option<Vec<f32>>,
    film_b: Option<Vec<f32>>,
    fb_scale: Option<Vec<f32>>,
    state_norm: Option<Vec<f32>>,
    head_norm: Vec<f32>,
    pub head: Linear,
    pub rnnt: Option<Rnnt>,
    /// built-in LM of a factorized transducer and its learned weight (lm_beta)
    pub ilm: Option<(crate::tlm::Tlm, f32)>,
    /// external LM for shallow fusion (attached after loading)
    pub xlm: Option<crate::tlm::Tlm>,
    pub n_params: usize,
    pub file_bytes: usize,
    /// |p| at or below this is skipped in the CTC feedback embedding (0 = exact)
    pub fb_skip: f32,
}

fn load_block(l: &mut Loader, p: &str, c: &Config) -> Result<Block, String> {
    let ff = |l: &mut Loader, n: &str| -> Result<FF, String> {
        let w12 = l.linear(&format!("{p}.{n}.w12"), false)?;
        let w3 = l.linear(&format!("{p}.{n}.w3"), false)?;
        let h = w3.k;
        if w12.n != 2 * h {
            return Err(format!("{p}.{n}: w12/w3 shape mismatch"));
        }
        Ok(FF { w12, w3, h })
    };
    let (n1, ff1) = if c.macaron { (Some(l.small(&format!("{p}.n1.weight"))?), Some(ff(l, "ff1")?)) } else { (None, None) };
    let attn = Attn {
        qkv: l.linear(&format!("{p}.attn.qkv"), false)?,
        out: l.linear(&format!("{p}.attn.out"), false)?,
        qn: l.small(&format!("{p}.attn.q_norm.weight"))?,
        kn: l.small(&format!("{p}.attn.k_norm.weight"))?,
        gate: if c.gated_attn { Some(l.linear(&format!("{p}.attn.gate"), true)?) } else { None },
    };
    let dw_raw = l.small(&format!("{p}.conv.dw.weight"))?;
    let d = c.d_model;
    let ck = c.conv_kernel;
    let mut dw = vec![0f32; dw_raw.len()];
    for ch in 0..d {
        for j in 0..ck {
            dw[j * d + ch] = dw_raw[ch * ck + j];
        }
    }
    let conv = ConvM {
        pw1: l.linear(&format!("{p}.conv.pw1"), false)?,
        dw,
        dwb: l.small(&format!("{p}.conv.dw.bias"))?,
        norm: l.small(&format!("{p}.conv.norm.weight"))?,
        pw2: l.linear(&format!("{p}.conv.pw2"), false)?,
    };
    Ok(Block {
        n1,
        ff1,
        n2: l.small(&format!("{p}.n2.weight"))?,
        attn,
        n3: l.small(&format!("{p}.n3.weight"))?,
        conv,
        n4: l.small(&format!("{p}.n4.weight"))?,
        ff2: ff(l, "ff2")?,
        n5: if c.post_norm { Some(l.small(&format!("{p}.n5.weight"))?) } else { None },
    })
}

impl Model {
    pub fn load(path: &str) -> Result<Model, String> {
        Self::load_with(path, Kernel::Int8, false)
    }

    pub fn load_with(path: &str, kernel: Kernel, rnnt_exact: bool) -> Result<Model, String> {
        let m = Self::load_inner(path, kernel, rnnt_exact);
        crate::lct2::trim_heap();
        m
    }

    fn load_inner(path: &str, kernel: Kernel, rnnt_exact: bool) -> Result<Model, String> {
        let lct = crate::lct2::read(path)?;
        let file_bytes = lct.file_bytes;
        let cfg = Config::from_json(&lct.config)?;
        let mut n_params: usize = lct.q.values().map(|t| t.numel()).sum::<usize>() + lct.small.values().map(|t| t.data.len()).sum::<usize>();
        let mut l = Loader::new(lct, kernel, rnnt_exact);
        let c = &cfg;
        let ch = c.stem_channels;
        let mut dws = Vec::new();
        let names: &[&str] = if c.stem_downsample == 3 { &["2", "3"] } else { &["2"] };
        for nm in names {
            dws.push((
                l.small(&format!("stem.dw{nm}.weight"))?,
                l.small(&format!("stem.dw{nm}.bias"))?,
                l.linear(&format!("stem.pw{nm}"), true)?,
            ));
        }
        let tr9 = |w: Vec<f32>| -> Vec<f32> {
            let c = w.len() / 9;
            let mut o = vec![0f32; w.len()];
            for ch in 0..c {
                for k in 0..9 {
                    o[k * c + ch] = w[ch * 9 + k];
                }
            }
            o
        };
        for dw in dws.iter_mut() {
            dw.0 = tr9(std::mem::take(&mut dw.0));
        }
        let stem = Stem {
            c: ch,
            conv1_w: tr9(l.small("stem.conv1.weight")?),
            conv1_b: l.small("stem.conv1.bias")?,
            dws,
            out: l.linear("stem.out", true)?,
            f_out: c.stem_freq(),
        };
        let mut prelude = Vec::new();
        for i in 0..c.n_prelude {
            prelude.push(load_block(&mut l, &format!("prelude.{i}"), c)?);
        }
        let mut core = Vec::new();
        for i in 0..c.n_core {
            core.push(load_block(&mut l, &format!("core.{i}"), c)?);
        }
        let mut coda = Vec::new();
        for i in 0..c.n_coda {
            coda.push(load_block(&mut l, &format!("coda.{i}"), c)?);
        }
        let loop_emb = l.small("loop_emb")?;
        let (film_s, film_b) = if c.loop_film {
            let f = l.small("core_film")?;
            let d = c.d_model;
            let n = f.len() / (2 * d);
            let (mut s, mut b) = (vec![0f32; n * d], vec![0f32; n * d]);
            for i in 0..n {
                for j in 0..d {
                    s[i * d + j] = 1.0 + f[(2 * i) * d + j];
                    b[i * d + j] = f[(2 * i + 1) * d + j];
                }
            }
            (Some(s), Some(b))
        } else {
            (None, None)
        };
        let fb_scale = if c.ctc_feedback { Some(l.small("fb_scale")?) } else { None };
        let state_norm = if c.state_norm { Some(l.small("state_norm.weight")?) } else { None };
        let head_norm = l.small("head_norm.weight")?;
        let head = l.linear("head", true)?;
        let rnnt = if c.rnnt {
            let emb = l.linear("rnnt.emb", false)?;
            let conv_w = l.small("rnnt.conv.weight")?;
            let e = emb.k;
            let ipg = conv_w.len() / (e * 2);
            Some(Rnnt {
                v: c.vocab_size,
                e,
                emb,
                conv_w,
                conv_b: l.small("rnnt.conv.bias")?,
                ipg,
                pred_proj: l.linear("rnnt.pred_proj", true)?,
                enc_proj: l.linear("rnnt.enc_proj", true)?,
                out: l.linear("rnnt.out", true)?,
            })
        } else {
            None
        };
        let ilm = if c.factorized_lm {
            let blob = l.lct.vocab_lm_blob()?.ok_or("factorized_lm model without vocab_lm")?;
            let lm = crate::tlm::Tlm::parse(&blob, kernel)?;
            if lm.cfg.vocab != c.vocab_size {
                return Err("built-in LM vocabulary differs from the model's".into());
            }
            let beta = l.small("lm_beta")?;
            n_params += lm.n_params;
            Some((lm, beta[0]))
        } else {
            None
        };
        let left = l.leftover();
        if !left.is_empty() {
            return Err(format!("unused tensors in file (unsupported model variant?): {left:?}"));
        }
        let mel = Mel::new(c);
        Ok(Model {
            cfg,
            mel,
            stem,
            prelude,
            core,
            coda,
            loop_emb,
            film_s,
            film_b,
            fb_scale,
            state_norm,
            head_norm,
            head,
            rnnt,
            ilm,
            xlm: None,
            n_params,
            file_bytes,
            fb_skip: 0.0,
        })
    }

    pub fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut v: Vec<&mut Linear> = Vec::new();
        for (_, _, pw) in self.stem.dws.iter_mut() {
            v.push(pw);
        }
        v.push(&mut self.stem.out);
        for b in self.prelude.iter_mut().chain(self.core.iter_mut()).chain(self.coda.iter_mut()) {
            if let Some(f) = b.ff1.as_mut() {
                v.push(&mut f.w12);
                v.push(&mut f.w3);
            }
            v.push(&mut b.attn.qkv);
            v.push(&mut b.attn.out);
            v.push(&mut b.conv.pw1);
            v.push(&mut b.conv.pw2);
            v.push(&mut b.ff2.w12);
            v.push(&mut b.ff2.w3);
        }
        v.push(&mut self.head);
        v
    }

    pub fn rnnt_linears_mut(&mut self) -> Vec<&mut Linear> {
        match self.rnnt.as_mut() {
            Some(r) => vec![&mut r.pred_proj, &mut r.enc_proj, &mut r.out],
            None => vec![],
        }
    }

    /// Approximate weight RAM in the representation the kernels read.
    pub fn weight_ram_bytes(&mut self) -> usize {
        let mut tot: usize = self.linears_mut().iter().map(|l| l.ram_bytes()).sum();
        if let Some(r) = &self.rnnt {
            tot += r.emb.ram_bytes() + r.pred_proj.ram_bytes() + r.enc_proj.ram_bytes() + r.out.ram_bytes() + (r.conv_w.len() + r.conv_b.len()) * 4;
        }
        if let Some((l, _)) = &self.ilm {
            tot += l.weight_ram_bytes();
        }
        if let Some(l) = &self.xlm {
            tot += l.weight_ram_bytes();
        }
        tot
    }

    // ---------------- stem ----------------

    fn stem_forward(&self, mel: &[f32], t_mel: usize, dump: &mut Option<&mut DumpFn>) -> (Vec<f32>, usize) {
        let _p = crate::prof::scope("stem");
        let s = &self.stem;
        let c = s.c;
        let nm = self.cfg.n_mels;
        let tout = |tin: usize| if tin == 0 { 0 } else { (tin - 1) / 2 + 1 };
        let fout = |fin: usize| (fin + 2 - 3) / 2 + 1;
        let nl = 1 + s.dws.len();
        let mut tl = vec![t_mel];
        let mut fl = vec![nm];
        for _ in 0..nl {
            tl.push(tout(*tl.last().unwrap()));
            fl.push(fout(*fl.last().unwrap()));
        }
        let t_final = tl[nl];
        let d = self.cfg.d_model;
        let mut x = vec![0f32; t_final * d];
        let run_range = |t_start: usize, t_end: usize, x_ptr: usize| {
            // 8 output frames per chunk: the layer-1 buffer stays ~0.7 MB (any chunk gives the same output)
            let chunk = stem_chunk();
            let mut feat = Vec::new();
            let mut cur = Vec::new();
            let mut dwo = Vec::new();
            let mut pwo = Vec::new();
            let mut a = t_start;
            while a < t_end {
                let b = (a + chunk).min(t_end);
                // time ranges per layer, top-down: layer l output frames [lo, hi)
                let mut rng = [(0usize, 0usize); 5];
                rng[nl] = (a, b);
                for l in (1..nl).rev() {
                    let (lo, hi) = rng[l + 1];
                    rng[l] = ((2 * lo).saturating_sub(2), (2 * (hi - 1) + 1).min(tl[l]));
                }
                // layer 1: full 3x3 conv on mel (1 -> c), relu. buffer [t][f][c]
                let (lo1, hi1) = rng[1];
                let f1 = fl[1];
                let len1 = (hi1 - lo1) * f1 * c;
                if cur.len() < len1 {
                    cur.resize(len1, 0.0);
                }
                let mut handled1 = false;
                #[cfg(target_arch = "x86_64")]
                if c == 128 {
                    handled1 = stem_conv1_c128(mel, t_mel, nm, lo1, hi1, f1, &s.conv1_w, &s.conv1_b, &mut cur[..len1]);
                }
                if !handled1 {
                    for t1 in lo1..hi1 {
                        for fo in 0..f1 {
                            let o = &mut cur[((t1 - lo1) * f1 + fo) * c..((t1 - lo1) * f1 + fo + 1) * c];
                            o.copy_from_slice(&s.conv1_b);
                            for i in 0..3 {
                                let ti = (2 * t1 + i) as isize - 2;
                                if ti < 0 || ti as usize >= t_mel {
                                    continue;
                                }
                                for j in 0..3 {
                                    let fi = (2 * fo + j) as isize - 1;
                                    if fi < 0 || fi as usize >= nm {
                                        continue;
                                    }
                                    let v = mel[ti as usize * nm + fi as usize];
                                    let wk = &s.conv1_w[(i * 3 + j) * c..(i * 3 + j + 1) * c];
                                    for ch in 0..c {
                                        o[ch] = crate::linear::fma(wk[ch], v, o[ch]);
                                    }
                                }
                            }
                            for v in o.iter_mut() {
                                *v = v.max(0.0);
                            }
                        }
                    }
                }
                let mut cur_lo = lo1;
                // layers 2..: depthwise 3x3 s2 + pointwise + relu
                for (li, (dw_w, dw_b, pw)) in s.dws.iter().enumerate() {
                    let l = li + 2;
                    let (lo, hi) = rng[l];
                    let (fin, fo_n) = (fl[l - 1], fl[l]);
                    let npos = (hi - lo) * fo_n;
                    let dlen = npos * c;
                    if dwo.len() < dlen {
                        dwo.resize(dlen, 0.0);
                    }
                    let mut handled_dw = false;
                    #[cfg(target_arch = "x86_64")]
                    if c == 128 {
                        handled_dw = stem_dw_c128(&cur, cur_lo, fin, lo, hi, fo_n, dw_w, dw_b, &mut dwo[..dlen]);
                    }
                    if !handled_dw {
                        for t in lo..hi {
                            for fo in 0..fo_n {
                                let o = &mut dwo[((t - lo) * fo_n + fo) * c..((t - lo) * fo_n + fo + 1) * c];
                                o.copy_from_slice(dw_b);
                                for i in 0..3 {
                                    let ti = (2 * t + i) as isize - 2;
                                    if ti < 0 {
                                        continue;
                                    }
                                    let ti = ti as usize;
                                    debug_assert!(ti >= cur_lo);
                                    for j in 0..3 {
                                        let fi = (2 * fo + j) as isize - 1;
                                        if fi < 0 || fi as usize >= fin {
                                            continue;
                                        }
                                        let src = &cur[((ti - cur_lo) * fin + fi as usize) * c..((ti - cur_lo) * fin + fi as usize + 1) * c];
                                        let wk = &dw_w[(i * 3 + j) * c..(i * 3 + j + 1) * c];
                                        for ch in 0..c {
                                            o[ch] = crate::linear::fma(wk[ch], src[ch], o[ch]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if pwo.len() < dlen {
                        pwo.resize(dlen, 0.0);
                    }
                    pw.forward(&dwo[..dlen], npos, &mut pwo[..dlen]);
                    relu_inplace(&mut pwo[..dlen]);
                    std::mem::swap(&mut cur, &mut pwo);
                    cur_lo = lo;
                }
                // flatten (t, f, c) -> feature index c * F + f, then Linear(c * F -> d)
                let ff = s.f_out;
                let rows = b - a;
                feat.resize(rows * c * ff, 0.0);
                for t in 0..rows {
                    for f in 0..ff {
                        let src = &cur[(t * ff + f) * c..(t * ff + f + 1) * c];
                        let base = t * c * ff + f;
                        for ch in 0..c {
                            feat[base + ch * ff] = src[ch];
                        }
                    }
                }
                let x_sl = unsafe { std::slice::from_raw_parts_mut((x_ptr as *mut f32).add(a * d), rows * d) };
                s.out.forward(&feat[..rows * c * ff], rows, x_sl);
                a = b;
            }
        };
        let x_ptr = x.as_mut_ptr() as usize;
        let nth = crate::pool::active_threads(crate::kernels::threads()).min(t_final / 32).max(1);
        if nth <= 1 {
            run_range(0, t_final, x_ptr);
        } else {
            let per = t_final.div_ceil(nth);
            crate::pool::parallel_for(nth, |tid, _| {
                let (t0, t1) = (tid * per, ((tid + 1) * per).min(t_final));
                if t0 < t1 {
                    run_range(t0, t1, x_ptr);
                }
            });
        }
        if let Some(f) = dump.as_mut() {
            f("stem", &x, &[t_final, d]);
        }
        (x, t_final)
    }

    // ---------------- blocks ----------------

    fn block_forward(&self, blk: &Block, x: &mut [f32], t: usize, rope: &Rope, film: Option<(usize, usize)>, ws: &mut Work) {
        let d = self.cfg.d_model;
        let n_sub = if self.cfg.macaron { 4 } else { 3 };
        let film_at = |sub: usize| -> Option<(&[f32], &[f32])> {
            film.map(|(li, bi)| {
                let base = ((li * self.cfg.n_core + bi) * n_sub + sub) * d;
                (&self.film_s.as_ref().unwrap()[base..base + d], &self.film_b.as_ref().unwrap()[base..base + d])
            })
        };
        let mut sub = 0;
        ws.y.resize(t * d, 0.0);
        if let (Some(n1), Some(ff1)) = (&blk.n1, &blk.ff1) {
            self.ff_forward_norm(x, Some(n1), film_at(sub), ff1, t, ws);
            sub += 1;
            axpy(0.5, &ws.z[..t * d], x);
        }
        norm_rows(x, t, d, Some(&blk.n2), film_at(sub), &mut ws.y);
        sub += 1;
        self.attn_forward(&blk.attn, t, rope, ws);
        axpy(1.0, &ws.z[..t * d], x);
        self.conv_forward_norm(x, Some(&blk.n3), film_at(sub), &blk.conv, t, ws);
        sub += 1;
        axpy(1.0, &ws.z[..t * d], x);
        self.ff_forward_norm(x, Some(&blk.n4), film_at(sub), &blk.ff2, t, ws);
        axpy(if self.cfg.macaron { 0.5 } else { 1.0 }, &ws.z[..t * d], x);
        if let Some(n5) = &blk.n5 {
            let xc = x.to_vec();
            norm_rows(&xc, t, d, Some(n5), None, x);
        }
    }

    /// Fused norm(+FiLM)+quant -> w12 -> fused swiglu+quant -> w3, token-tiled (and token-parallel when --threads > 1).
    fn ff_forward_norm(&self, x: &[f32], nw: Option<&[f32]>, film: Option<(&[f32], &[f32])>, ff: &FF, t: usize, ws: &mut Work) {
        let _p = crate::prof::scope("ff");
        let d = self.cfg.d_model;
        let h = ff.h;
        ws.z.resize(t * d, 0.0);
        let fuse_w12 = !ff.w12.on_gpu() && ff.w12.packed.as_ref().is_some_and(|p| p.can_fuse_qact());
        let fuse_w3 = !ff.w3.on_gpu() && ff.w3.packed.as_ref().is_some_and(|p| p.can_fuse_qact());
        let nth = crate::pool::active_threads(crate::kernels::threads()).min(t / 16).max(1);
        if nth > 1 && fuse_w12 && fuse_w3 {
            let z_ptr = ws.z.as_mut_ptr() as usize;
            let per = t.div_ceil(nth);
            let tile = tok_tile().min(per.max(1));
            crate::pool::parallel_for(nth, |tid, _| {
                let (t_lo, t_hi) = (tid * per, ((tid + 1) * per).min(t));
                if t_lo >= t_hi {
                    return;
                }
                let mut a_buf = vec![0f32; tile.min(t_hi - t_lo) * 2 * h];
                let mut row_tmp = vec![0f32; d.max(h)];
                let p12 = ff.w12.packed.as_ref().unwrap();
                let p3 = ff.w3.packed.as_ref().unwrap();
                let mut t0 = t_lo;
                while t0 < t_hi {
                    let n = (t_hi - t0).min(tile);
                    p12.forward_fused(n, ff.w12.b.as_deref(), &mut a_buf[..n * 2 * h], |qa| {
                        let buf = &mut row_tmp[..d];
                        for r in 0..n {
                            let amax = norm_row_amax(&x[(t0 + r) * d..(t0 + r + 1) * d], nw, film, buf);
                            qa.quantize_row_with_amax(r, buf, amax);
                        }
                    });
                    let z_sl = unsafe { std::slice::from_raw_parts_mut((z_ptr as *mut f32).add(t0 * d), n * d) };
                    p3.forward_fused(n, ff.w3.b.as_deref(), z_sl, |qa| {
                        let buf = &mut row_tmp[..h];
                        for r in 0..n {
                            let ar = &a_buf[r * 2 * h..(r + 1) * 2 * h];
                            let amax = swiglu_amax(&ar[..h], &ar[h..], buf);
                            qa.quantize_row_with_amax(r, buf, amax);
                        }
                    });
                    t0 += n;
                }
            });
            return;
        }
        let tile = if ff.w12.on_gpu() { t.max(1) } else { tok_tile().min(t.max(1)) };
        ws.a.resize(tile * 2 * h, 0.0);
        if !fuse_w12 {
            norm_rows(x, t, d, nw, film, &mut ws.y);
        }
        if !fuse_w3 {
            ws.g.resize(tile * h, 0.0);
        }
        let mut row_tmp = vec![0f32; d.max(h)];
        let mut t0 = 0;
        while t0 < t {
            let n = (t - t0).min(tile);
            if fuse_w12 {
                let p = ff.w12.packed.as_ref().unwrap();
                p.forward_fused(n, ff.w12.b.as_deref(), &mut ws.a[..n * 2 * h], |qa| {
                    let _pq = crate::prof::scope(".quant");
                    let buf = &mut row_tmp[..d];
                    for r in 0..n {
                        let amax = norm_row_amax(&x[(t0 + r) * d..(t0 + r + 1) * d], nw, film, buf);
                        qa.quantize_row_with_amax(r, buf, amax);
                    }
                });
            } else {
                ff.w12.forward(&ws.y[t0 * d..(t0 + n) * d], n, &mut ws.a[..n * 2 * h]);
            }
            if fuse_w3 {
                let p = ff.w3.packed.as_ref().unwrap();
                p.forward_fused(n, ff.w3.b.as_deref(), &mut ws.z[t0 * d..(t0 + n) * d], |qa| {
                    let _ps = crate::prof::scope(".swiglu");
                    let buf = &mut row_tmp[..h];
                    for r in 0..n {
                        let ar = &ws.a[r * 2 * h..(r + 1) * 2 * h];
                        let amax = swiglu_amax(&ar[..h], &ar[h..], buf);
                        qa.quantize_row_with_amax(r, buf, amax);
                    }
                });
            } else {
                let _ps = crate::prof::scope(".swiglu");
                for r in 0..n {
                    let ar = &ws.a[r * 2 * h..(r + 1) * 2 * h];
                    let gr = &mut ws.g[r * h..(r + 1) * h];
                    swiglu(&ar[..h], &ar[h..], gr);
                }
                drop(_ps);
                ff.w3.forward(&ws.g[..n * h], n, &mut ws.z[t0 * d..(t0 + n) * d]);
            }
            t0 += n;
        }
    }

    fn attn_forward(&self, at: &Attn, t: usize, rope: &Rope, ws: &mut Work) {
        let _p = crate::prof::scope("attn");
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let dk = d / nh;
        // head-major q (pre-scaled), transposed k (nh, dk, tp), v (nh, t, dk); qkv projected per token tile (small buffer)
        let scale = 1.0 / (dk as f32).sqrt();
        let tp = crate::attn::pad_t(t);
        ws.q.resize(nh * t * dk, 0.0);
        ws.k.resize(nh * dk * tp, 0.0);
        ws.v.resize(nh * t * dk, 0.0);
        if dk != 64 {
            ws.k[..nh * dk * tp].fill(0.0);
        }
        let tile = if at.qkv.on_gpu() { t.max(1) } else { tok_tile().min(t.max(1)) };
        ws.a.resize(tile * 3 * d, 0.0);
        let mut ta = 0;
        while ta < t {
            let tb = (ta + tile).min(t);
            let n = tb - ta;
            {
                let _p = crate::prof::scope(".attn_qkv");
                at.qkv.forward(&ws.y[ta * d..tb * d], n, &mut ws.a[..n * 3 * d]);
            }
            if dk == 64 {
                prep_qkv_dk64(&ws.a[..n * 3 * d], ta, tb, t, nh, &at.qn, &at.kn, rope, scale, tp, &mut ws.q, &mut ws.k, &mut ws.v);
                ta = tb;
                continue;
            }
            let mut kr = vec![0f32; dk];
            for ti in ta..tb {
                let row = &ws.a[(ti - ta) * 3 * d..(ti - ta + 1) * 3 * d];
                for hh in 0..nh {
                    let dst = (hh * t + ti) * dk;
                    let qd = &mut ws.q[dst..dst + dk];
                    rmsnorm(&row[hh * dk..(hh + 1) * dk], Some(&at.qn), qd);
                    rope.apply(qd, ti);
                    for x in qd.iter_mut() {
                        *x *= scale;
                    }
                    rmsnorm(&row[d + hh * dk..d + (hh + 1) * dk], Some(&at.kn), &mut kr);
                    rope.apply(&mut kr, ti);
                    for j in 0..dk {
                        ws.k[(hh * dk + j) * tp + ti] = kr[j];
                    }
                    ws.v[dst..dst + dk].copy_from_slice(&row[2 * d + hh * dk..2 * d + (hh + 1) * dk]);
                }
            }
            ta = tb;
        }
        let has_gate = at.gate.is_some();
        if let Some(g) = &at.gate {
            ws.gate.resize(t * nh, 0.0);
            g.forward(&ws.y, t, &mut ws.gate[..t * nh]);
            sigmoid_inplace(&mut ws.gate[..t * nh]);
        }
        ws.o.resize(t * d, 0.0);
        ws.sc.resize(6 * tp, 0.0);
        {
            let _pc = crate::prof::scope(".attn_core");
            let nth = crate::pool::active_threads(crate::kernels::threads()).min(nh).max(1);
            if nth <= 1 {
                for hh in 0..nh {
                    let gopt = if has_gate { Some((&ws.gate[hh..t * nh], nh)) } else { None };
                    crate::attn::attend_head(
                        &ws.q[hh * t * dk..(hh + 1) * t * dk],
                        &ws.k[hh * dk * tp..(hh + 1) * dk * tp],
                        tp,
                        &ws.v[hh * t * dk..(hh + 1) * t * dk],
                        t,
                        dk,
                        &mut ws.sc,
                        &mut ws.o[hh * dk..],
                        d,
                        gopt,
                    );
                }
            } else {
                let o_ptr = ws.o.as_mut_ptr() as usize;
                let o_len = t * d;
                let q_ref = &ws.q;
                let k_ref = &ws.k;
                let v_ref = &ws.v;
                let gate_ref = &ws.gate;
                let per = nh.div_ceil(nth);
                crate::pool::parallel_for(nth, |tid, _| {
                    let (h0, h1) = (tid * per, ((tid + 1) * per).min(nh));
                    if h0 >= h1 {
                        return;
                    }
                    let mut sc = vec![0f32; 6 * tp];
                    for hh in h0..h1 {
                        let gopt = if has_gate { Some((&gate_ref[hh..t * nh], nh)) } else { None };
                        let out_sl = unsafe { std::slice::from_raw_parts_mut((o_ptr as *mut f32).add(hh * dk), o_len - hh * dk) };
                        crate::attn::attend_head(
                            &q_ref[hh * t * dk..(hh + 1) * t * dk],
                            &k_ref[hh * dk * tp..(hh + 1) * dk * tp],
                            tp,
                            &v_ref[hh * t * dk..(hh + 1) * t * dk],
                            t,
                            dk,
                            &mut sc,
                            out_sl,
                            d,
                            gopt,
                        );
                    }
                });
            }
        }
        ws.z.resize(t * d, 0.0);
        at.out.forward(&ws.o, t, &mut ws.z[..t * d]);
    }

    fn conv_forward_norm(&self, x: &[f32], nw: Option<&[f32]>, film: Option<(&[f32], &[f32])>, cv: &ConvM, t: usize, ws: &mut Work) {
        let _p = crate::prof::scope("conv");
        let d = self.cfg.d_model;
        let k = self.cfg.conv_kernel;
        let padl = if self.cfg.conv_causal { k - 1 } else { (k - 1) / 2 };
        let fuse_pw1 = !cv.pw1.on_gpu() && cv.pw1.packed.as_ref().is_some_and(|p| p.can_fuse_qact());
        let fuse_pw2 = !cv.pw2.on_gpu() && cv.pw2.packed.as_ref().is_some_and(|p| p.can_fuse_qact());
        let nth = crate::pool::active_threads(crate::kernels::threads()).min(t / 16).max(1);
        // GLU output goes to ws.q (already t x d from attention), so ws.g stays FF-tile sized
        if nth > 1 && fuse_pw1 && fuse_pw2 {
            ws.q.resize(t * d, 0.0);
            ws.z.resize(t * d, 0.0);
            let g_ptr = ws.q.as_mut_ptr() as usize;
            let z_ptr = ws.z.as_mut_ptr() as usize;
            let per = t.div_ceil(nth);
            let tile = tok_tile().min(per.max(1));
            // Stage 1: norm+quant -> pw1 -> glu (token-parallel, 1 barrier)
            crate::pool::parallel_for(nth, |tid, _| {
                let (t_lo, t_hi) = (tid * per, ((tid + 1) * per).min(t));
                if t_lo >= t_hi {
                    return;
                }
                let mut a_buf = vec![0f32; tile.min(t_hi - t_lo) * 2 * d];
                let mut row_tmp = vec![0f32; d];
                let p1 = cv.pw1.packed.as_ref().unwrap();
                let mut t0 = t_lo;
                while t0 < t_hi {
                    let n = (t_hi - t0).min(tile);
                    p1.forward_fused(n, cv.pw1.b.as_deref(), &mut a_buf[..n * 2 * d], |qa| {
                        for r in 0..n {
                            let amax = norm_row_amax(&x[(t0 + r) * d..(t0 + r + 1) * d], nw, film, &mut row_tmp);
                            qa.quantize_row_with_amax(r, &row_tmp, amax);
                        }
                    });
                    for r in 0..n {
                        let ar = &a_buf[r * 2 * d..(r + 1) * 2 * d];
                        let gr = unsafe { std::slice::from_raw_parts_mut((g_ptr as *mut f32).add((t0 + r) * d), d) };
                        glu(&ar[..d], &ar[d..], gr);
                    }
                    t0 += n;
                }
            });
            // Stage 2: dw_conv1d -> rmsnorm_silu+quant -> pw2 (token-parallel, 1 barrier)
            let g_ref = &ws.q[..t * d];
            crate::pool::parallel_for(nth, |tid, _| {
                let (t_lo, t_hi) = (tid * per, ((tid + 1) * per).min(t));
                if t_lo >= t_hi {
                    return;
                }
                let n = t_hi - t_lo;
                let mut o_buf = vec![0f32; n * d];
                let mut row_tmp = vec![0f32; d];
                dw_conv1d_range(g_ref, &cv.dw, &cv.dwb, t, t_lo, t_hi, d, k, padl, &mut o_buf);
                let z_sl = unsafe { std::slice::from_raw_parts_mut((z_ptr as *mut f32).add(t_lo * d), n * d) };
                let p2 = cv.pw2.packed.as_ref().unwrap();
                p2.forward_fused(n, cv.pw2.b.as_deref(), z_sl, |qa| {
                    for r in 0..n {
                        let amax = rmsnorm_silu_amax(&o_buf[r * d..(r + 1) * d], &cv.norm, &mut row_tmp);
                        qa.quantize_row_with_amax(r, &row_tmp, amax);
                    }
                });
            });
            return;
        }
        let mut row_tmp = vec![0f32; d];
        // Token-tile pw1 + GLU to keep ws.a small in L2 and lower peak RSS on long clips
        ws.q.resize(t * d, 0.0);
        let tile = if cv.pw1.on_gpu() { t.max(1) } else { tok_tile().min(t.max(1)) };
        ws.a.resize(tile * 2 * d, 0.0);
        if !fuse_pw1 {
            norm_rows(x, t, d, nw, film, &mut ws.y);
        }
        let mut t0 = 0;
        while t0 < t {
            let n = (t - t0).min(tile);
            {
                let _p = crate::prof::scope(".conv_pw1");
                if fuse_pw1 {
                    let p = cv.pw1.packed.as_ref().unwrap();
                    p.forward_fused(n, cv.pw1.b.as_deref(), &mut ws.a[..n * 2 * d], |qa| {
                        let _pq = crate::prof::scope(".quant");
                        for r in 0..n {
                            let amax = norm_row_amax(&x[(t0 + r) * d..(t0 + r + 1) * d], nw, film, &mut row_tmp);
                            qa.quantize_row_with_amax(r, &row_tmp, amax);
                        }
                    });
                } else {
                    cv.pw1.forward(&ws.y[t0 * d..(t0 + n) * d], n, &mut ws.a[..n * 2 * d]);
                }
            }
            for r in 0..n {
                let ar = &ws.a[r * 2 * d..(r + 1) * 2 * d];
                glu(&ar[..d], &ar[d..], &mut ws.q[(t0 + r) * d..(t0 + r + 1) * d]);
            }
            t0 += n;
        }
        // depthwise conv over time -> ws.o, then fused RMSNorm + SiLU + quantize -> pw2
        ws.o.resize(t * d, 0.0);
        dw_conv1d(&ws.q[..t * d], &cv.dw, &cv.dwb, t, d, k, padl, &mut ws.o[..t * d]);
        ws.z.resize(t * d, 0.0);
        if fuse_pw2 {
            let p = cv.pw2.packed.as_ref().unwrap();
            p.forward_fused(t, cv.pw2.b.as_deref(), &mut ws.z[..t * d], |qa| {
                let _pq = crate::prof::scope(".quant");
                for ti in 0..t {
                    let amax = rmsnorm_silu_amax(&ws.o[ti * d..(ti + 1) * d], &cv.norm, &mut row_tmp);
                    qa.quantize_row_with_amax(ti, &row_tmp, amax);
                }
            });
        } else {
            ws.q.resize(t * d, 0.0);
            for ti in 0..t {
                rmsnorm_silu(&ws.o[ti * d..(ti + 1) * d], &cv.norm, &mut ws.q[ti * d..(ti + 1) * d]);
            }
            cv.pw2.forward(&ws.q[..t * d], t, &mut ws.z[..t * d]);
        }
    }

    // ---------------- full encoder ----------------

    /// waveform -> encoder output (T80 x d) after the coda + head_norm (input of the RNN-T / CTC heads).
    pub fn encode(&self, wave: &[f32], loops: usize, dump: Option<&mut DumpFn>) -> (Vec<f32>, usize) {
        let (mel, t_mel) = {
            let _p = crate::prof::scope("mel");
            // streaming front end (bit-identical to Mel::compute): no pre-emphasised copy of the whole signal
            let mut st = self.mel.stream();
            let mut out = Vec::with_capacity(self.mel.n_frames(wave.len()) * self.cfg.n_mels);
            for piece in wave.chunks(16000) {
                st.push(piece, &mut out);
            }
            st.finish(&mut out);
            let t = out.len() / self.cfg.n_mels;
            (out, t)
        };
        self.encode_mel(mel, t_mel, loops, dump)
    }

    /// log-mel (T_mel x n_mels, consumed) -> encoder output (T80 x d).
    pub fn encode_mel(&self, mel: Vec<f32>, t_mel: usize, loops: usize, mut dump: Option<&mut DumpFn>) -> (Vec<f32>, usize) {
        let c = &self.cfg;
        let d = c.d_model;
        if let Some(f) = dump.as_mut() {
            f("mel", &mel, &[t_mel, c.n_mels]);
        }
        let (mut x, t) = self.stem_forward(&mel, t_mel, &mut dump);
        drop(mel);
        let rope = Rope::new(t, c.head_dim(), c.rope_theta);
        let mut ws = Work::default();
        for blk in &self.prelude {
            self.block_forward(blk, &mut x, t, &rope, None, &mut ws);
        }
        if let Some(f) = dump.as_mut() {
            f("prelude", &x, &[t, d]);
        }
        let e = x;
        let mut h = e.clone();
        let mut fb_logits: Vec<f32> = Vec::new();
        for i in 0..loops {
            let li = i.min(c.loops_max - 1);
            let emb = &self.loop_emb[li * d..(li + 1) * d];
            if c.clean_loop0 && i == 0 {
                for ti in 0..t {
                    for j in 0..d {
                        h[ti * d + j] = e[ti * d + j] + emb[j];
                    }
                }
            } else {
                let mut has_fb = false;
                if i > 0 && c.ctc_feedback {
                    let _p = crate::prof::scope("feedback");
                    // Reuse ws.y (normed h), ws.o (fe), ws.z (fb_out) to cut peak RSS
                    ws.y.resize(t * d, 0.0);
                    ws.o.resize(t * d, 0.0);
                    ws.z.resize(t * d, 0.0);
                    let v1 = self.head.n;
                    let sc = self.fb_scale.as_ref().unwrap();
                    let nth = crate::pool::active_threads(crate::kernels::threads()).min(t / 16).max(1);
                    if nth > 1 {
                        let out_ptr = ws.z.as_mut_ptr() as usize;
                        let h_ref = &h;
                        let per = t.div_ceil(nth);
                        crate::pool::parallel_for(nth, |tid, _| {
                            let (t_lo, t_hi) = (tid * per, ((tid + 1) * per).min(t));
                            if t_lo >= t_hi {
                                return;
                            }
                            let n = t_hi - t_lo;
                            let mut hn = vec![0f32; n * d];
                            norm_rows(&h_ref[t_lo * d..t_hi * d], n, d, Some(&self.head_norm), None, &mut hn);
                            const FB_TILE: usize = 64;
                            let mut lg = vec![0f32; n.min(FB_TILE) * v1];
                            let mut fe = vec![0f32; n * d];
                            let mut off = 0;
                            while off < n {
                                let m = (n - off).min(FB_TILE);
                                self.head.forward(&hn[off * d..(off + m) * d], m, &mut lg[..m * v1]);
                                for ti in 0..m {
                                    softmax(&mut lg[ti * v1..(ti + 1) * v1]);
                                }
                                self.head.forward_t(&lg[..m * v1], m, &mut fe[off * d..(off + m) * d], self.fb_skip);
                                off += m;
                            }
                            let out_sl = unsafe { std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(t_lo * d), n * d) };
                            norm_rows(&fe, n, d, Some(sc), None, out_sl);
                        });
                    } else {
                        norm_rows(&h, t, d, Some(&self.head_norm), None, &mut ws.y[..t * d]);
                        const FB_TILE: usize = 64;
                        fb_logits.resize(t.min(FB_TILE) * v1, 0.0);
                        ws.o[..t * d].fill(0.0);
                        let mut t0 = 0;
                        while t0 < t {
                            let n = (t - t0).min(FB_TILE);
                            let lg = &mut fb_logits[..n * v1];
                            {
                                let _p = crate::prof::scope(".fb_head");
                                self.head.forward(&ws.y[t0 * d..(t0 + n) * d], n, lg);
                            }
                            for ti in 0..n {
                                softmax(&mut lg[ti * v1..(ti + 1) * v1]);
                            }
                            let _p = crate::prof::scope(".fb_headT");
                            self.head.forward_t(lg, n, &mut ws.o[t0 * d..(t0 + n) * d], self.fb_skip);
                            t0 += n;
                        }
                        norm_rows(&ws.o[..t * d], t, d, Some(sc), None, &mut ws.z[..t * d]);
                    }
                    has_fb = true;
                }
                if let Some(sn) = &self.state_norm {
                    ws.y.resize(t * d, 0.0);
                    ws.y[..t * d].copy_from_slice(&h);
                    norm_rows(&ws.y[..t * d], t, d, Some(sn), None, &mut h);
                }
                for ti in 0..t {
                    for j in 0..d {
                        let k = ti * d + j;
                        let mut v = h[k] + e[k] + emb[j];
                        if has_fb {
                            v += ws.z[k];
                        }
                        h[k] = v;
                    }
                }
            }
            for (bi, blk) in self.core.iter().enumerate() {
                let film = if c.loop_film { Some((li, bi)) } else { None };
                self.block_forward(blk, &mut h, t, &rope, film, &mut ws);
            }
            if let Some(f) = dump.as_mut() {
                f(&format!("loop{}", i + 1), &h, &[t, d]);
            }
        }
        drop(e);
        drop(fb_logits);
        let mut z = h;
        for blk in &self.coda {
            self.block_forward(blk, &mut z, t, &rope, None, &mut ws);
        }
        ws.y.resize(t * d, 0.0);
        norm_rows(&z, t, d, Some(&self.head_norm), None, &mut ws.y[..t * d]);
        drop(z);
        let enc = std::mem::take(&mut ws.y);
        drop(ws);
        if let Some(f) = dump.as_mut() {
            f("enc", &enc, &[t, d]);
        }
        (enc, t)
    }

    /// CTC greedy on the encoder output (argmax, collapse repeats, drop blank).
    pub fn ctc_greedy(&self, enc: &[f32], t: usize) -> Vec<usize> {
        let v1 = self.head.n;
        let blank = self.cfg.vocab_size;
        let mut logits = vec![0f32; v1];
        let mut out = Vec::new();
        let mut prev = usize::MAX;
        let d = self.cfg.d_model;
        for ti in 0..t {
            self.head.forward(&enc[ti * d..(ti + 1) * d], 1, &mut logits);
            let k = argmax(&logits);
            if k != prev && k != blank {
                out.push(k);
            }
            prev = k;
        }
        out
    }
}

impl Rnnt {
    /// stateless predictor: context (y_{u-2}, y_{u-1}) -> pred_proj(relu(grouped conv(emb))) (J)
    pub fn pred(&self, c2: usize, c1: usize, out: &mut [f32]) {
        let e = self.e;
        let mut x0_stack = [0f32; 512];
        let mut x1_stack = [0f32; 512];
        let mut g_stack = [0f32; 512];
        let (mut x0_heap, mut x1_heap, mut g_heap) = (Vec::new(), Vec::new(), Vec::new());
        let (x0, x1, g) = if e <= 512 {
            (&mut x0_stack[..e], &mut x1_stack[..e], &mut g_stack[..e])
        } else {
            x0_heap.resize(e, 0.0);
            x1_heap.resize(e, 0.0);
            g_heap.resize(e, 0.0);
            (x0_heap.as_mut_slice(), x1_heap.as_mut_slice(), g_heap.as_mut_slice())
        };
        self.emb.row(c2, x0);
        self.emb.row(c1, x1);
        let ipg = self.ipg;
        for o in 0..e {
            let grp = o / ipg;
            let mut s = self.conv_b[o];
            for i in 0..ipg {
                let ch = grp * ipg + i;
                s += self.conv_w[(o * ipg + i) * 2] * x0[ch] + self.conv_w[(o * ipg + i) * 2 + 1] * x1[ch];
            }
            g[o] = s.max(0.0);
        }
        self.pred_proj.forward(g, 1, out);
    }

    pub fn joint_dim(&self) -> usize {
        self.enc_proj.n
    }

    /// joint output layer on n rows of tanh activations (n x J) -> logits (n x (V + 1))
    pub fn out_rows(&self, h: &[f32], n: usize, out: &mut [f32]) {
        self.out.forward(h, n, out);
    }

    pub fn enc_proj(&self, enc: &[f32], t: usize) -> Vec<f32> {
        let mut ep = vec![0f32; t * self.enc_proj.n];
        self.enc_proj.forward(enc, t, &mut ep);
        ep
    }

    /// joint logits (V + 1) for one (frame, context)
    pub fn joint(&self, ep: &[f32], pp: &[f32], hbuf: &mut [f32], out: &mut [f32]) {
        for j in 0..ep.len() {
            hbuf[j] = (ep[j] + pp[j]).tanh();
        }
        self.out.forward(hbuf, 1, out);
    }

    /// Greedy RNN-T, at most max_sym symbols per frame (model.rnnt_greedy, B = 1).
    pub fn greedy(&self, enc: &[f32], t: usize, max_sym: usize, blank_bias: f32) -> Vec<usize> {
        let jd = self.enc_proj.n;
        let ep = self.enc_proj(enc, t);
        let v = self.v;
        let (mut c1, mut c2) = (v, v);
        let mut pp = vec![0f32; jd];
        self.pred(c2, c1, &mut pp);
        let mut hbuf = vec![0f32; jd];
        let mut logits = vec![0f32; v + 1];
        let mut hyp = Vec::new();
        for ti in 0..t {
            for _ in 0..max_sym {
                self.joint(&ep[ti * jd..(ti + 1) * jd], &pp, &mut hbuf, &mut logits);
                logits[v] += blank_bias;
                let k = argmax(&logits);
                if k == v {
                    break;
                }
                hyp.push(k);
                c2 = c1;
                c1 = k;
                self.pred(c2, c1, &mut pp);
            }
        }
        hyp
    }

    /// Modified beam search (model.rnnt_beam: at most one symbol per frame, no prefix merging).
    pub fn beam(&self, enc: &[f32], t: usize, beam: usize, blank_bias: f32) -> Vec<usize> {
        let jd = self.enc_proj.n;
        let ep = self.enc_proj(enc, t);
        let v = self.v;
        struct Hyp {
            toks: Vec<usize>,
            score: f32,
            pp: Vec<f32>,
        }
        let mut pp0 = vec![0f32; jd];
        self.pred(v, v, &mut pp0);
        let mut hyps = vec![Hyp { toks: vec![], score: 0.0, pp: pp0 }];
        let mut hbuf = vec![0f32; jd];
        let mut logits = vec![0f32; v + 1];
        for ti in 0..t {
            // candidates (score, parent, token)
            let mut cand: Vec<(f32, usize, usize)> = Vec::with_capacity(hyps.len() * (v + 1));
            for (hi, h) in hyps.iter().enumerate() {
                self.joint(&ep[ti * jd..(ti + 1) * jd], &h.pp, &mut hbuf, &mut logits);
                logits[v] += blank_bias;
                log_softmax(&mut logits);
                for (k, &lp) in logits.iter().enumerate() {
                    cand.push((h.score + lp, hi, k));
                }
            }
            // torch.topk order: descending score, ties -> lower flat index first
            let kk = beam.min(cand.len());
            cand.select_nth_unstable_by(kk - 1, |a, b| b.0.partial_cmp(&a.0).unwrap().then((a.1 * (v + 1) + a.2).cmp(&(b.1 * (v + 1) + b.2))));
            cand.truncate(kk);
            cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then((a.1 * (v + 1) + a.2).cmp(&(b.1 * (v + 1) + b.2))));
            let mut next = Vec::with_capacity(kk);
            for &(s, par, k) in &cand {
                let p = &hyps[par];
                if k == v {
                    next.push(Hyp { toks: p.toks.clone(), score: s, pp: p.pp.clone() });
                } else {
                    let mut toks = p.toks.clone();
                    toks.push(k);
                    let n = toks.len();
                    let c1 = toks[n - 1];
                    let c2 = if n >= 2 { toks[n - 2] } else { v };
                    let mut pp = vec![0f32; jd];
                    self.pred(c2, c1, &mut pp);
                    next.push(Hyp { toks, score: s, pp });
                }
            }
            hyps = next;
        }
        let best = hyps.iter().enumerate().fold(0, |b, (i, h)| if h.score > hyps[b].score { i } else { b });
        hyps.swap_remove(best).toks
    }
}

pub const TOK_TILE: usize = 128;

/// FF token tile (env LCT_TOK_TILE overrides TOK_TILE; 0 = whole utterance)
pub fn tok_tile() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| match std::env::var("LCT_TOK_TILE").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => TOK_TILE,
    })
}

/// stem output frames per chunk (LCT_STEM_CHUNK); any value gives the same output
pub fn stem_chunk() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("LCT_STEM_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(8))
}

#[derive(Default)]
pub struct Work {
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    pub a: Vec<f32>,
    pub g: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub o: Vec<f32>,
    pub sc: Vec<f32>,
    pub gate: Vec<f32>,
}
