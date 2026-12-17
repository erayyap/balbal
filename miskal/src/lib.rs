//! lct-engine: standalone CPU inference for loopctc v2 `.lct2` models (log-mel -> looped Conformer -> RNN-T / CTC -> text).
pub mod attn;
pub mod capi;
pub mod config;
#[cfg(target_os = "linux")]
mod cuda;
pub mod kernels;
pub mod lct2;
pub mod linear;
pub mod lmdec;
pub mod mel;
pub mod model;
pub mod ops;
pub mod pool;
pub mod prof;
pub mod spm;
pub mod tlm;
pub mod wav;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Decoder {
    RnntGreedy,
    RnntBeam(usize),
    Ctc,
}

#[derive(Clone, Debug)]
pub struct Opts {
    pub loops: usize,
    pub decoder: Decoder,
    pub blank_bias: f32,
    pub max_sym: usize,
    /// Some: full LM decode (multi-offset beam + LM fusion + exact rescoring); the external LM, if any, is Model::xlm
    pub lm: Option<lmdec::LmOpts>,
}

pub fn decode_ids(m: &model::Model, wave: &[f32], o: &Opts, dump: Option<&mut model::DumpFn>) -> Vec<usize> {
    if let Some(lo) = &o.lm {
        return lmdec::decode(m, m.xlm.as_ref(), wave, lo);
    }
    let (enc, t) = m.encode(wave, o.loops, dump);
    decode_enc(m, &enc, t, o)
}

/// Decode a WAV file. At the model's sample rate the file is read in pieces straight into the streaming front end, so the
/// waveform is never held whole (same output as read_wav + decode_ids); other rates are read whole and resampled.
/// Returns (token ids, samples at the model rate).
pub fn decode_file(m: &model::Model, path: &str, o: &Opts) -> Result<(Vec<usize>, usize), String> {
    let mut r = wav::WavReader::open(path)?;
    let sr = m.cfg.sample_rate;
    if r.sample_rate != sr || o.lm.is_some() {
        let (w, s0) = wav::read_wav(path)?;
        let w = wav::resample(&w, s0, sr);
        return Ok((decode_ids(m, &w, o, None), w.len()));
    }
    let (mel, t_mel) = {
        let _p = prof::scope("mel");
        let nm = m.cfg.n_mels;
        let mut st = m.mel.stream();
        let mut mel = Vec::with_capacity(m.mel.n_frames(r.frames) * nm);
        let mut piece = Vec::with_capacity(16000);
        while r.read(16000, &mut piece)? > 0 {
            st.push(&piece, &mut mel);
        }
        st.finish(&mut mel);
        let t = mel.len() / nm;
        (mel, t)
    };
    let (enc, t) = m.encode_mel(mel, t_mel, o.loops, None);
    Ok((decode_enc(m, &enc, t, o), r.frames))
}

fn decode_enc(m: &model::Model, enc: &[f32], t: usize, o: &Opts) -> Vec<usize> {
    let _p = prof::scope("decode");
    match (o.decoder, &m.rnnt) {
        (Decoder::RnntGreedy, Some(_)) if m.ilm.is_some() => lmdec::greedy_ilm(m, enc, t, o.max_sym, o.blank_bias),
        (Decoder::RnntGreedy, Some(r)) => r.greedy(enc, t, o.max_sym, o.blank_bias),
        (Decoder::RnntBeam(b), Some(r)) => r.beam(enc, t, b, o.blank_bias),
        _ => m.ctc_greedy(enc, t),
    }
}

/// (current RSS, peak RSS) in bytes from /proc/self/status (Linux); (0, 0) elsewhere.
pub fn rss() -> (usize, usize) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let get = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<usize>().ok())
            .map(|kb| kb * 1024)
            .unwrap_or(0)
    };
    (get("VmRSS:"), get("VmHWM:"))
}
