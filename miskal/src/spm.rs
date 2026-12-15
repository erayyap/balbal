//! SentencePiece detokenizer: reads the .model protobuf directly (pieces + types + normalizer flags), no libsentencepiece.

pub struct Spm {
    pieces: Vec<(String, u32)>,
    strip_first: bool,
}

const NORMAL: u32 = 1;
const UNKNOWN: u32 = 2;
const CONTROL: u32 = 3;
const BYTE: u32 = 6;

fn varint(b: &[u8], i: &mut usize) -> Result<u64, String> {
    let mut v = 0u64;
    let mut sh = 0;
    loop {
        let x = *b.get(*i).ok_or("spm: truncated varint")?;
        *i += 1;
        v |= ((x & 0x7f) as u64) << sh;
        if x & 0x80 == 0 {
            return Ok(v);
        }
        sh += 7;
        if sh > 63 {
            return Err("spm: bad varint".into());
        }
    }
}

/// iterate (field, wire type, payload slice or varint value)
fn fields(b: &[u8]) -> Result<Vec<(u64, u64, &[u8], u64)>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let key = varint(b, &mut i)?;
        let (f, wt) = (key >> 3, key & 7);
        match wt {
            0 => {
                let v = varint(b, &mut i)?;
                out.push((f, wt, &b[0..0], v));
            }
            1 => {
                out.push((f, wt, b.get(i..i + 8).ok_or("spm: truncated")?, 0));
                i += 8;
            }
            2 => {
                let n = varint(b, &mut i)? as usize;
                out.push((f, wt, b.get(i..i + n).ok_or("spm: truncated")?, 0));
                i += n;
            }
            5 => {
                out.push((f, wt, b.get(i..i + 4).ok_or("spm: truncated")?, 0));
                i += 4;
            }
            _ => return Err(format!("spm: unsupported wire type {wt}")),
        }
    }
    Ok(out)
}

impl Spm {
    pub fn load(path: &str) -> Result<Spm, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let mut pieces = Vec::new();
        let (mut add_dummy_prefix, mut remove_extra_ws) = (true, true);
        for (f, wt, p, _) in fields(&b)? {
            if f == 1 && wt == 2 {
                let mut piece = String::new();
                let mut ty = NORMAL;
                for (g, gwt, q, v) in fields(p)? {
                    if g == 1 && gwt == 2 {
                        piece = String::from_utf8_lossy(q).into_owned();
                    } else if g == 3 && gwt == 0 {
                        ty = v as u32;
                    }
                }
                pieces.push((piece, ty));
            } else if f == 3 && wt == 2 {
                for (g, gwt, _, v) in fields(p)? {
                    if g == 3 && gwt == 0 {
                        add_dummy_prefix = v != 0;
                    } else if g == 4 && gwt == 0 {
                        remove_extra_ws = v != 0;
                    }
                }
            }
        }
        if pieces.is_empty() {
            return Err(format!("{path}: no sentencepiece pieces"));
        }
        Ok(Spm { pieces, strip_first: add_dummy_prefix || remove_extra_ws })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut text = String::new();
        let mut bytes: Vec<u8> = Vec::new();
        let mut bos = true;
        let flush = |bytes: &mut Vec<u8>, text: &mut String, bos: &mut bool| {
            if !bytes.is_empty() {
                let s = String::from_utf8_lossy(bytes).into_owned();
                let s = if *bos && self.strip_first { s.strip_prefix(' ').unwrap_or(&s).to_string() } else { s };
                if !s.is_empty() {
                    *bos = false;
                }
                text.push_str(&s.replace('\u{2581}', " "));
                bytes.clear();
            }
        };
        for &id in ids {
            let Some((piece, ty)) = self.pieces.get(id) else { continue };
            match *ty {
                CONTROL => continue,
                BYTE => {
                    if let Some(h) = piece.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                        if let Ok(v) = u8::from_str_radix(h, 16) {
                            bytes.push(v);
                        }
                    }
                    continue;
                }
                _ => {}
            }
            flush(&mut bytes, &mut text, &mut bos);
            let s: &str = if *ty == UNKNOWN { " \u{2047} " } else { piece };
            let s = if bos && self.strip_first { s.strip_prefix('\u{2581}').unwrap_or(s) } else { s };
            if !s.is_empty() {
                bos = false;
            }
            text.push_str(&s.replace('\u{2581}', " "));
        }
        flush(&mut bytes, &mut text, &mut bos);
        text
    }
}
