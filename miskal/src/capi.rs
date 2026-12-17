//! C API (cdylib / staticlib): load once, transcribe many. All functions are thread-safe for distinct calls on one handle
//! (the model is read-only; every call has its own buffers). Strings returned by lct_transcribe_* are freed with lct_free_string.
use crate::model::{Kernel, Model};
use crate::spm::Spm;
use crate::{decode_ids, Decoder, Opts};
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: &str) {
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(msg.replace('\0', "")).unwrap_or_default());
}

/// The message of the last failed call on this thread ("" if none). Owned by the library; valid until the next call on this thread.
#[no_mangle]
pub extern "C" fn lct_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// The engine version (the crate version, e.g. "0.2.1"), a static string.
#[no_mangle]
pub extern "C" fn lct_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

pub struct LctHandle {
    model: Model,
    spm: Spm,
    opts: Opts,
}

unsafe fn cstr<'a>(p: *const c_char) -> Option<&'a str> {
    if p.is_null() {
        None
    } else {
        CStr::from_ptr(p).to_str().ok()
    }
}

fn to_c(s: String) -> *mut c_char {
    CString::new(s.replace('\0', "")).map(|c| c.into_raw()).unwrap_or(std::ptr::null_mut())
}

/// Load a model. kernel: 0 = int8 (default, fastest), 1 = f32 (token-identical to PyTorch), 2 = ref. tight != 0: smaller weights in RAM.
/// beam: 0 = RNN-T greedy, k > 0 = beam search with k hypotheses. Returns NULL on error (message on stderr).
#[no_mangle]
pub unsafe extern "C" fn lct_load(model_path: *const c_char, spm_path: *const c_char, kernel: i32, tight: i32, beam: i32) -> *mut LctHandle {
    let (Some(mp), Some(sp)) = (cstr(model_path), cstr(spm_path)) else {
        eprintln!("lct_load: bad path");
        set_error("lct_load: bad path");
        return std::ptr::null_mut();
    };
    let k = match kernel {
        1 => Kernel::F32,
        2 => Kernel::Ref,
        _ => Kernel::Int8,
    };
    crate::kernels::set_tight(tight != 0);
    let model = match Model::load_with(mp, k, false) {
        Ok(mut m) => {
            m.fb_skip = if k == Kernel::Int8 { 1e-4 } else { 0.0 };
            m
        }
        Err(e) => {
            eprintln!("lct_load: {e}");
            set_error(&format!("lct_load: {e}"));
            return std::ptr::null_mut();
        }
    };
    let spm = match Spm::load(sp) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("lct_load: {e}");
            set_error(&format!("lct_load: {e}"));
            return std::ptr::null_mut();
        }
    };
    let decoder = if model.rnnt.is_none() {
        Decoder::Ctc
    } else if beam > 0 {
        Decoder::RnntBeam(beam as usize)
    } else {
        Decoder::RnntGreedy
    };
    let opts = Opts { loops: model.cfg.loops_eval, decoder, blank_bias: 0.0, max_sym: 3, lm: None };
    Box::into_raw(Box::new(LctHandle { model, spm, opts }))
}

fn load_json(mp: &str, sp: &str, options: &str) -> Result<LctHandle, String> {
    use crate::lmdec::LmOpts;
    let o: serde_json::Value = if options.trim().is_empty() { serde_json::json!({}) } else { serde_json::from_str(options).map_err(|e| format!("options: {e}"))? };
    let obj = o.as_object().ok_or("options: not a JSON object")?;
    const KEYS: [&str; 14] = ["device", "lm", "preset", "beam", "blank_bias", "ctc_weight", "lm_weight", "ins_bonus", "loops", "offsets", "rms_db", "threads", "kernel", "tight"];
    if let Some(k) = obj.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(format!("options: unknown key {k:?}"));
    }
    let num = |k: &str| -> Result<Option<f64>, String> {
        match obj.get(k) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(v) => v.as_f64().map(Some).ok_or_else(|| format!("options: {k} must be a number")),
        }
    };
    let text = |k: &str| -> Result<Option<String>, String> {
        match obj.get(k) {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(v) => v.as_str().map(|s| Some(s.to_string())).ok_or_else(|| format!("options: {k} must be a string")),
        }
    };
    let kernel = match text("kernel")?.as_deref() {
        None | Some("int8") => Kernel::Int8,
        Some("f32") => Kernel::F32,
        Some("ref") => Kernel::Ref,
        Some(k) => return Err(format!("options: unknown kernel {k} (int8 | f32 | ref)")),
    };
    if let Some(t) = num("threads")? {
        crate::kernels::set_threads(t.max(1.0) as usize);
    }
    crate::kernels::set_tight(obj.get("tight").and_then(|v| v.as_bool()).unwrap_or(false));
    let mut model = Model::load_with(mp, kernel, false)?;
    model.fb_skip = if kernel == Kernel::Int8 { 1e-4 } else { 0.0 };
    if let Some(device) = text("device")?.filter(|d| d != "cpu") {
        let index = match device.as_str() {
            "cuda" => 0,
            s => s.strip_prefix("cuda:").and_then(|i| i.parse::<i32>().ok()).filter(|&i| i >= 0)
                .ok_or("expected cpu, cuda or cuda:N")?,
        };
        #[cfg(target_os = "linux")]
        crate::cuda::enable(&mut model, index)?;
        #[cfg(not(target_os = "linux"))]
        return Err(format!("CUDA device {index} requires Linux"));
    }
    if let Some(p) = text("lm")? {
        let lm = crate::tlm::Tlm::read(&p, kernel)?;
        if lm.cfg.vocab != model.cfg.vocab_size {
            return Err(format!("{p}: LM vocabulary {} != model vocabulary {}", lm.cfg.vocab, model.cfg.vocab_size));
        }
        model.xlm = Some(lm);
    }
    let spm = Spm::load(sp)?;
    let beam = num("beam")?.map(|b| b as usize);
    let blank_bias = num("blank_bias")?;
    let loops = num("loops")?.map(|l| l as usize).filter(|&l| l > 0);
    let mut opts = Opts { loops: loops.unwrap_or(model.cfg.loops_eval), decoder: Decoder::RnntGreedy, blank_bias: blank_bias.unwrap_or(0.0) as f32, max_sym: 3, lm: None };
    match text("preset")?.as_deref() {
        Some(p) => {
            let mut lo = match p {
                "tr" => LmOpts::tr(),
                "en" => LmOpts::en(),
                p => return Err(format!("options: unknown preset {p} (tr | en)")),
            };
            if let Some(l) = loops {
                lo.loops = l;
            }
            if let Some(b) = beam {
                lo.beam = b;
            }
            if let Some(b) = blank_bias {
                lo.blank_bias = b as f32;
            }
            if let Some(x) = num("ctc_weight")? {
                lo.ctc_weight = x;
            }
            if let Some(x) = num("lm_weight")? {
                lo.lm_weight = x;
            }
            if let Some(x) = num("ins_bonus")? {
                lo.ins_bonus = x;
            }
            if let Some(x) = num("rms_db")? {
                lo.rms_db = x;
            }
            if let Some(v) = obj.get("offsets").filter(|v| !v.is_null()) {
                lo.offsets = v.as_array().ok_or("options: offsets must be a list")?.iter()
                    .map(|x| x.as_u64().map(|x| x as usize).ok_or("options: offsets must be sample counts")).collect::<Result<_, _>>()?;
            }
            if lo.offsets.is_empty() || lo.beam == 0 {
                return Err("options: offsets and beam must be non-empty / positive".into());
            }
            if model.rnnt.is_none() {
                return Err("a preset (LM decode) needs an RNN-T model".into());
            }
            if lo.lm_weight != 0.0 && model.xlm.is_none() {
                return Err("this preset needs an external LM (options: lm)".into());
            }
            opts.loops = lo.loops;
            opts.lm = Some(lo);
        }
        None => {
            opts.decoder = if model.rnnt.is_none() {
                Decoder::Ctc
            } else if beam.unwrap_or(0) > 0 {
                if model.ilm.is_some() {
                    return Err("beam without a preset does not use the built-in LM; use preset tr (or greedy)".into());
                }
                Decoder::RnntBeam(beam.unwrap())
            } else {
                Decoder::RnntGreedy
            };
        }
    }
    Ok(LctHandle { model, spm, opts })
}

/// Load a model with options, a JSON object (every key optional; NULL or "" = {}):
///   "lm": external LM (.tlm) path;  "preset": "tr" | "en" (the LM decode behind the reported scores, as the CLI's --preset);
///   "beam", "blank_bias", "ctc_weight", "lm_weight", "ins_bonus", "loops", "offsets" (list of sample counts), "rms_db": override it;
///   "threads": worker threads (process-wide); "kernel": "int8" (default) | "f32" | "ref"; "tight": true | false.
/// Without a preset: RNN-T greedy, or beam search with "beam" > 0 (as lct_load). NULL on error; lct_last_error() says why.
#[no_mangle]
pub unsafe extern "C" fn lct_load_json(model_path: *const c_char, spm_path: *const c_char, options_json: *const c_char) -> *mut LctHandle {
    let (Some(mp), Some(sp)) = (cstr(model_path), cstr(spm_path)) else {
        set_error("lct_load_json: bad path (NULL or not UTF-8)");
        return std::ptr::null_mut();
    };
    let options = if options_json.is_null() { Some("") } else { cstr(options_json) };
    let Some(options) = options else {
        set_error("lct_load_json: options are not UTF-8");
        return std::ptr::null_mut();
    };
    match load_json(mp, sp, options) {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_error(&format!("lct_load_json: {e}"));
            std::ptr::null_mut()
        }
    }
}

fn finish(h: &LctHandle, ids: &[usize]) -> *mut c_char {
    #[cfg(target_os = "linux")]
    if let Some(err) = h.model.head.gpu.as_ref().and_then(|g| g.error()) {
        set_error(&err);
        return std::ptr::null_mut();
    }
    to_c(h.spm.decode(ids))
}

/// Transcribe mono float samples in [-1, 1] at sample_rate (resampled to the model rate if needed). NULL on error.
#[no_mangle]
pub unsafe extern "C" fn lct_transcribe_pcm(h: *const LctHandle, samples: *const f32, n: usize, sample_rate: u32) -> *mut c_char {
    if h.is_null() || (samples.is_null() && n > 0) {
        return std::ptr::null_mut();
    }
    let h = &*h;
    let x = if n == 0 { &[][..] } else { std::slice::from_raw_parts(samples, n) };
    let sr = h.model.cfg.sample_rate;
    let ids = if sample_rate as usize == sr {
        decode_ids(&h.model, x, &h.opts, None)
    } else {
        decode_ids(&h.model, &crate::wav::resample(x, sample_rate as usize, sr), &h.opts, None)
    };
    finish(h, &ids)
}

/// Transcribe a WAV file (PCM 8/16/24/32-bit or float, any channel count, any rate). NULL on error.
#[no_mangle]
pub unsafe extern "C" fn lct_transcribe_file(h: *const LctHandle, wav_path: *const c_char) -> *mut c_char {
    if h.is_null() {
        return std::ptr::null_mut();
    }
    let Some(p) = cstr(wav_path) else { return std::ptr::null_mut() };
    let h = &*h;
    match crate::decode_file(&h.model, p, &h.opts) {
        Ok((ids, _)) => finish(h, &ids),
        Err(e) => {
            eprintln!("lct_transcribe_file: {e}");
            set_error(&format!("lct_transcribe_file: {e}"));
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn lct_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[no_mangle]
pub unsafe extern "C" fn lct_free(h: *mut LctHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}
