//! `.fry` reader: entropy-coded quantized codes (rANS via constriction, or zstd) + fp16 scales + fp16 small tensors.
//! Layout (see stt/loopctc_v2/export_v2.py): b'LCT2' | u8 header codec (0 raw json, 1 zstd) | u32 header length | header | payload.
//! Also reads LCT3, the lossless repack of stt/loopctc_v2/pack3.py: same tensors, the fp16 scales of all quantized tensors
//! in one byte-plane zstd stream (tensor soff/slen index the decoded stream), small tensors likewise, built-in LM as TLM2.
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt {
    Ternary,
    Int3,
    Int4,
}

impl Fmt {
    pub fn qmax(self) -> i32 {
        match self {
            Fmt::Ternary => 1,
            Fmt::Int3 => 3,
            Fmt::Int4 => 7,
        }
    }
    fn parse(s: &str) -> Result<Fmt, String> {
        match s {
            "ternary" => Ok(Fmt::Ternary),
            "int3" => Ok(Fmt::Int3),
            "int4" => Ok(Fmt::Int4),
            _ => Err(format!("unknown quant format {s}")),
        }
    }
}

/// Quantized tensor: codes q in [-qmax, qmax] (row-major, original shape), one fp16 scale per group.
/// group == 0 means one scale per output row (shape[0]); otherwise groups of `group` consecutive elements of the flattened tensor.
pub struct QTensor {
    pub fmt: Fmt,
    pub shape: Vec<usize>,
    pub group: usize,
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
}

pub struct SmallTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Header entry of a quantized tensor; its codes are decoded on demand (take_q) so the loader can pack tensors one at a time.
pub struct QEntry {
    fmt: Fmt,
    shape: Vec<usize>,
    group: usize,
    n: usize,
    rans: bool,
    counts: Vec<u64>,
    off: usize,
    len: usize,
    soff: usize,
    slen: usize,
}

/// Where the payload bytes come from: the open file (read one tensor at a time, so the whole file is never in RAM) or memory.
enum Src {
    File(Mutex<std::fs::File>),
    Mem(Vec<u8>),
}

pub struct Lct2 {
    pub config: serde_json::Value,
    pub q: HashMap<String, QEntry>,
    pub small: HashMap<String, SmallTensor>,
    pub file_bytes: usize,
    /// payload range of the built-in LM (TLM1 or TLM2 blob) of a factorized transducer
    pub vocab_lm: Option<(usize, usize)>,
    /// LCT3: the decoded scales stream
    scales3: Option<Vec<u8>>,
    src: Src,
    base: usize,
    payload_len: usize,
}

impl QEntry {
    pub fn numel(&self) -> usize {
        self.n
    }
}

impl Lct2 {
    pub fn has_q(&self, name: &str) -> bool {
        self.q.contains_key(name)
    }

    pub fn q_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.q.keys().cloned().collect();
        v.sort();
        v
    }

    /// Decode one quantized tensor without removing it (cost measurement).
    pub fn decode_q(&self, name: &str) -> Result<QTensor, String> {
        let e = self.q.get(name).ok_or_else(|| format!("{name}: no such tensor"))?;
        let e2 = QEntry { fmt: e.fmt, shape: e.shape.clone(), group: e.group, n: e.n, rans: e.rans, counts: e.counts.clone(), off: e.off, len: e.len, soff: e.soff, slen: e.slen };
        self.decode(name, e2)
    }

    /// Remove and decode one quantized tensor.
    pub fn take_q(&mut self, name: &str) -> Option<Result<QTensor, String>> {
        let e = self.q.remove(name)?;
        Some(self.decode(name, e))
    }

    /// The built-in LM blob, if any.
    pub fn vocab_lm_blob(&self) -> Result<Option<Vec<u8>>, String> {
        match self.vocab_lm {
            Some((off, len)) => Ok(Some(self.bytes(off, len)?.into_owned())),
            None => Ok(None),
        }
    }

    /// payload bytes [off, off + len)
    fn bytes(&self, off: usize, len: usize) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        if off + len > self.payload_len {
            return Err("truncated payload".into());
        }
        match &self.src {
            Src::Mem(b) => Ok(std::borrow::Cow::Borrowed(&b[self.base + off..self.base + off + len])),
            Src::File(f) => {
                let mut f = f.lock().map_err(|_| "file lock poisoned".to_string())?;
                let mut v = vec![0u8; len];
                f.seek(SeekFrom::Start((self.base + off) as u64)).map_err(|e| e.to_string())?;
                f.read_exact(&mut v).map_err(|e| e.to_string())?;
                Ok(std::borrow::Cow::Owned(v))
            }
        }
    }

    fn decode(&self, name: &str, e: QEntry) -> Result<QTensor, String> {
        let sym = {
            let cb = self.bytes(e.off, e.len)?;
            if e.rans { rans_decode(&cb, e.n, &e.counts)? } else { unzstd(&cb)? }
        };
        if sym.len() != e.n || e.shape.iter().product::<usize>() != e.n {
            return Err(format!("{name}: symbol count mismatch"));
        }
        let qmax = e.fmt.qmax();
        // same-size map: the symbol buffer is reused for the codes
        let codes: Vec<i8> = sym.into_iter().map(|s| (s as i32 - qmax) as i8).collect();
        if codes.iter().any(|&c| (c as i32).abs() > qmax) {
            return Err(format!("{name}: code out of range"));
        }
        let scales = match &self.scales3 {
            Some(s) => f16_slice(s.get(e.soff..e.soff + e.slen).ok_or_else(|| format!("{name}: scales out of range"))?),
            None => f16_slice(&self.bytes(e.soff, e.slen)?),
        };
        let want = if e.group == 0 { e.shape[0] } else { e.n.div_ceil(e.group) };
        if scales.len() != want {
            return Err(format!("{name}: {} scales, expected {want}", scales.len()));
        }
        Ok(QTensor { fmt: e.fmt, shape: e.shape, group: e.group, codes, scales })
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e: i32 = -14;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f16_slice(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()
}

pub fn unzstd(b: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = ruzstd::decoding::StreamingDecoder::new(b).map_err(|e| format!("zstd: {e:?}"))?;
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(|e| format!("zstd: {e}"))?;
    Ok(out)
}

/// fp16 stream codecs of pack3.py: raw, zstd, planes-zstd (low bytes then high bytes, zstd).
pub fn dec_stream(codec: &str, b: &[u8]) -> Result<Vec<u8>, String> {
    match codec {
        "raw" => Ok(b.to_vec()),
        "zstd" => unzstd(b),
        "planes-zstd" => {
            let p = unzstd(b)?;
            if p.len() % 2 != 0 {
                return Err("planes: odd length".into());
            }
            let h = p.len() / 2;
            let mut out = vec![0u8; p.len()];
            for i in 0..h {
                out[2 * i] = p[i];
                out[2 * i + 1] = p[h + i];
            }
            Ok(out)
        }
        c => Err(format!("unknown stream codec {c}")),
    }
}

/// TLM2 (pack3.py) -> the exact TLM1 bytes it was made from.
pub fn tlm2_to_tlm1(blob: &[u8]) -> Result<Vec<u8>, String> {
    if blob.len() < 8 || &blob[..4] != b"TLM2" {
        return Err("not a TLM2 blob".into());
    }
    let hlen = u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]) as usize;
    let h: serde_json::Value = serde_json::from_slice(&unzstd(blob.get(8..8 + hlen).ok_or("tlm2: truncated header")?)?)
        .map_err(|e| format!("tlm2 header json: {e}"))?;
    let enc = &blob[8 + hlen..];
    let eget = |off: usize, len: usize| enc.get(off..off + len).ok_or_else(|| "tlm2: payload out of range".to_string());
    let plen = jusize(&h, "plen")?;
    let mut pay = vec![0u8; plen];
    for c in h.get("codes").and_then(|x| x.as_array()).ok_or("tlm2: no codes")? {
        let (off, len) = (jusize(c, "off")?, jusize(c, "len")?);
        let kind = jstr(c, "kind")?;
        let per = match kind {
            "trit5" => 5,
            "nib4" => 2,
            k => return Err(format!("tlm2: unknown code kind {k}")),
        };
        let cb = eget(jusize(c, "eoff")?, jusize(c, "elen")?)?;
        let sym = match jstr(c, "codec")? {
            "rans" => {
                let counts: Vec<u64> = c.get("counts").and_then(|x| x.as_array()).ok_or("tlm2: rans without counts")?.iter().map(|x| x.as_u64().unwrap_or(0)).collect();
                rans_decode(cb, len * per, &counts)?
            }
            "zstd" => unzstd(cb)?,
            k => return Err(format!("tlm2: unknown codec {k}")),
        };
        if sym.len() != len * per || off + len > plen {
            return Err("tlm2: code stream size mismatch".into());
        }
        let dst = &mut pay[off..off + len];
        for (i, d) in dst.iter_mut().enumerate() {
            let s = &sym[i * per..i * per + per];
            *d = if per == 5 { s[0] + 3 * s[1] + 9 * s[2] + 27 * s[3] + 81 * s[4] } else { s[0] | (s[1] << 4) };
        }
    }
    for key in ["f16", "raw"] {
        let m = h.get(key).ok_or("tlm2: missing stream")?;
        let ranges = m.get("ranges").and_then(|x| x.as_array()).ok_or("tlm2: ranges")?;
        if ranges.is_empty() {
            continue;
        }
        let data = dec_stream(jstr(m, "codec")?, eget(jusize(m, "eoff")?, jusize(m, "elen")?)?)?;
        let mut p = 0usize;
        for r in ranges {
            let r = r.as_array().ok_or("tlm2: bad range")?;
            let (o, n) = (r.first().and_then(|x| x.as_u64()).ok_or("tlm2: bad range")? as usize, r.get(1).and_then(|x| x.as_u64()).ok_or("tlm2: bad range")? as usize);
            if o + n > plen || p + n > data.len() {
                return Err("tlm2: stream range out of bounds".into());
            }
            pay[o..o + n].copy_from_slice(&data[p..p + n]);
            p += n;
        }
    }
    let hb = jstr(&h, "tlm1_header")?.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + plen);
    out.extend_from_slice(b"TLM1");
    out.extend_from_slice(&(hb.len() as u32).to_le_bytes());
    out.extend_from_slice(hb);
    out.extend_from_slice(&pay);
    Ok(out)
}

/// Bit-exact inverse of export_v2.rans_encode: constriction Categorical(perfect=False) over (counts + 1) / sum as float32,
/// DefaultAnsCoder (u32 words, u64 state, 24-bit precision), symbols decoded in forward order.
fn rans_decode(buf: &[u8], n: usize, counts: &[u64]) -> Result<Vec<u8>, String> {
    use constriction::stream::{model::DefaultContiguousCategoricalEntropyModel, stack::DefaultAnsCoder, Decode};
    let tot: f64 = counts.iter().map(|&c| c as f64 + 1.0).sum();
    let probs: Vec<f32> = counts.iter().map(|&c| ((c as f64 + 1.0) / tot) as f32).collect();
    let model = DefaultContiguousCategoricalEntropyModel::from_floating_point_probabilities_fast(&probs, None)
        .map_err(|_| "rans: probabilities not normalizable".to_string())?;
    if buf.len() % 4 != 0 {
        return Err("rans: payload not a whole number of u32 words".into());
    }
    let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut coder = DefaultAnsCoder::from_compressed(words).map_err(|_| "rans: invalid compressed stream".to_string())?;
    let mut out = Vec::with_capacity(n);
    for s in coder.decode_iid_symbols(n, &model) {
        out.push(s.map_err(|e| format!("rans: {e:?}"))? as u8);
    }
    Ok(out)
}

fn jusize(v: &serde_json::Value, k: &str) -> Result<usize, String> {
    v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).ok_or_else(|| format!("header: missing/invalid {k}"))
}

fn jstr<'a>(v: &'a serde_json::Value, k: &str) -> Result<&'a str, String> {
    v.get(k).and_then(|x| x.as_str()).ok_or_else(|| format!("header: missing/invalid {k}"))
}

fn jshape(v: &serde_json::Value) -> Result<Vec<usize>, String> {
    v.as_array()
        .ok_or("header: bad shape")?
        .iter()
        .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| "header: bad shape".to_string()))
        .collect()
}

/// Open a `.fry` file: reads the header and the small tensors; quantized tensors are read from the file when taken.
pub fn read(path: &str) -> Result<Lct2, String> {
    let err = |e: std::io::Error| format!("{path}: {e}");
    let mut f = std::fs::File::open(path).map_err(err)?;
    let file_len = f.metadata().map_err(err)?.len() as usize;
    let mut head = [0u8; 9];
    f.read_exact(&mut head).map_err(|_| format!("{path}: expected a Freya model with an LCT2 or LCT3 header"))?;
    if &head[..4] != b"LCT2" && &head[..4] != b"LCT3" {
        return Err(format!("{path}: expected a Freya model with an LCT2 or LCT3 header"));
    }
    let hlen = u32::from_le_bytes([head[5], head[6], head[7], head[8]]) as usize;
    if 9 + hlen > file_len {
        return Err(format!("{path}: truncated header"));
    }
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb).map_err(err)?;
    let base = 9 + hlen;
    let src = Src::File(Mutex::new(f));
    let mut l = build(&head[..4] == b"LCT3", head[4], &hb, src, base, file_len - base)?;
    l.file_bytes = file_len;
    Ok(l)
}

/// Return freed heap pages to the OS (glibc); no-op elsewhere.
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        unsafe {
            malloc_trim(0);
        }
    }
}

/// Parse a `.fry` held in memory.
pub fn parse(blob: &[u8]) -> Result<Lct2, String> {
    if blob.len() < 9 || (&blob[..4] != b"LCT2" && &blob[..4] != b"LCT3") {
        return Err("expected a Freya model with an LCT2 or LCT3 header".into());
    }
    let hlen = u32::from_le_bytes([blob[5], blob[6], blob[7], blob[8]]) as usize;
    let hb = blob.get(9..9 + hlen).ok_or("truncated header")?;
    let base = 9 + hlen;
    let mut l = build(&blob[..4] == b"LCT3", blob[4], hb, Src::Mem(blob.to_vec()), base, blob.len() - base)?;
    l.file_bytes = blob.len();
    Ok(l)
}

fn build(v3: bool, hcodec: u8, hb: &[u8], src: Src, base: usize, payload_len: usize) -> Result<Lct2, String> {
    let hjson = if hcodec == 1 { unzstd(hb)? } else { hb.to_vec() };
    let header: serde_json::Value = serde_json::from_slice(&hjson).map_err(|e| format!("header json: {e}"))?;
    let mut l = Lct2 { config: serde_json::Value::Null, q: HashMap::new(), small: HashMap::new(), file_bytes: 0, vocab_lm: None, scales3: None, src, base, payload_len };
    if v3 {
        let sc = header.get("scales").ok_or("header: no scales stream")?;
        let raw = l.bytes(jusize(sc, "off")?, jusize(sc, "len")?)?;
        let s = dec_stream(jstr(sc, "codec")?, &raw)?;
        drop(raw);
        if s.len() != jusize(sc, "raw_len")? {
            return Err("scales stream: size mismatch".into());
        }
        l.scales3 = Some(s);
    }
    let s_len = l.scales3.as_ref().map(|s| s.len());

    let mut q = HashMap::new();
    for t in header.get("tensors").and_then(|x| x.as_array()).ok_or("header: no tensors")? {
        let name = jstr(t, "name")?.to_string();
        let rans = match jstr(t, "codec")? {
            "rans" => true,
            "zstd" => false,
            c => return Err(format!("unknown codec {c}")),
        };
        let counts: Vec<u64> = if rans {
            t.get("counts")
                .and_then(|x| x.as_array())
                .ok_or("header: rans tensor without counts")?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0))
                .collect()
        } else {
            vec![]
        };
        let e = QEntry {
            fmt: Fmt::parse(jstr(t, "fmt")?)?,
            shape: jshape(t.get("shape").ok_or("header: no shape")?)?,
            group: jusize(t, "group")?,
            n: jusize(t, "n")?,
            rans,
            counts,
            off: jusize(t, "off")?,
            len: jusize(t, "len")?,
            soff: jusize(t, "soff")?,
            slen: jusize(t, "slen")?,
        };
        if e.off + e.len > payload_len || e.soff + e.slen > s_len.unwrap_or(payload_len) {
            return Err(format!("{name}: payload out of range"));
        }
        q.insert(name, e);
    }
    l.q = q;

    let sm = header.get("small").ok_or("header: no small")?;
    let raw = l.bytes(jusize(sm, "off")?, jusize(sm, "len")?)?;
    let sbuf = dec_stream(jstr(sm, "codec")?, &raw)?;
    drop(raw);
    let arr = f16_slice(&sbuf);
    let names = sm.get("names").and_then(|x| x.as_array()).ok_or("header: small names")?;
    let shapes = sm.get("shapes").and_then(|x| x.as_array()).ok_or("header: small shapes")?;
    let mut small = HashMap::new();
    let mut o = 0usize;
    for (nm, sh) in names.iter().zip(shapes) {
        let shape = jshape(sh)?;
        let n: usize = shape.iter().product::<usize>().max(1);
        let data = arr.get(o..o + n).ok_or("small tensors truncated")?.to_vec();
        o += n;
        small.insert(nm.as_str().ok_or("bad small name")?.to_string(), SmallTensor { shape, data });
    }
    if let Some(vm) = header.get("vocab_lm").filter(|x| !x.is_null()) {
        let (off, len) = (jusize(vm, "off")?, jusize(vm, "len")?);
        if off + len > payload_len {
            return Err("vocab_lm: payload out of range".into());
        }
        l.vocab_lm = Some((off, len));
    }
    l.config = header.get("config").cloned().ok_or("header: no config")?;
    l.small = small;
    Ok(l)
}
