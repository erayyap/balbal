//! `.lct2` reader: entropy-coded quantized codes (rANS via constriction, or zstd) + fp16 scales + fp16 small tensors.
//! Layout (see stt/loopctc_v2/export_v2.py): b'LCT2' | u8 header codec (0 raw json, 1 zstd) | u32 header length | header | payload.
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
        let scales = f16_slice(&self.bytes(e.soff, e.slen)?);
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

/// Open a `.lct2` file: reads the header and the small tensors; quantized tensors are read from the file when taken.
pub fn read(path: &str) -> Result<Lct2, String> {
    let err = |e: std::io::Error| format!("{path}: {e}");
    let mut f = std::fs::File::open(path).map_err(err)?;
    let file_len = f.metadata().map_err(err)?.len() as usize;
    let mut head = [0u8; 9];
    f.read_exact(&mut head).map_err(|_| format!("{path}: not an LCT2 file"))?;
    if &head[..4] != b"LCT2" {
        return Err(format!("{path}: not an LCT2 file"));
    }
    let hlen = u32::from_le_bytes([head[5], head[6], head[7], head[8]]) as usize;
    if 9 + hlen > file_len {
        return Err(format!("{path}: truncated header"));
    }
    let mut hb = vec![0u8; hlen];
    f.read_exact(&mut hb).map_err(err)?;
    let base = 9 + hlen;
    let src = Src::File(Mutex::new(f));
    let mut l = build(head[4], &hb, src, base, file_len - base)?;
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

/// Parse a `.lct2` held in memory.
pub fn parse(blob: &[u8]) -> Result<Lct2, String> {
    if blob.len() < 9 || &blob[..4] != b"LCT2" {
        return Err("not an LCT2 file".into());
    }
    let hlen = u32::from_le_bytes([blob[5], blob[6], blob[7], blob[8]]) as usize;
    let hb = blob.get(9..9 + hlen).ok_or("truncated header")?;
    let base = 9 + hlen;
    let mut l = build(blob[4], hb, Src::Mem(blob.to_vec()), base, blob.len() - base)?;
    l.file_bytes = blob.len();
    Ok(l)
}

fn build(hcodec: u8, hb: &[u8], src: Src, base: usize, payload_len: usize) -> Result<Lct2, String> {
    let hjson = if hcodec == 1 { unzstd(hb)? } else { hb.to_vec() };
    let header: serde_json::Value = serde_json::from_slice(&hjson).map_err(|e| format!("header json: {e}"))?;
    let mut l = Lct2 { config: serde_json::Value::Null, q: HashMap::new(), small: HashMap::new(), file_bytes: 0, src, base, payload_len };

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
        if e.off + e.len > payload_len || e.soff + e.slen > payload_len {
            return Err(format!("{name}: payload out of range"));
        }
        q.insert(name, e);
    }
    l.q = q;

    let sm = header.get("small").ok_or("header: no small")?;
    let raw = l.bytes(jusize(sm, "off")?, jusize(sm, "len")?)?;
    let sbuf = if jstr(sm, "codec")? == "zstd" { unzstd(&raw)? } else { raw.to_vec() };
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
    l.config = header.get("config").cloned().ok_or("header: no config")?;
    l.small = small;
    Ok(l)
}
