//! C API (cdylib / staticlib): load once, transcribe many. All functions are thread-safe for distinct calls on one handle
//! (the model is read-only; every call has its own buffers). Strings returned by lct_transcribe_* are freed with lct_free_string.
use crate::model::{Kernel, Model};
use crate::spm::Spm;
use crate::{decode_ids, Decoder, Opts};
use std::ffi::{c_char, CStr, CString};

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
            return std::ptr::null_mut();
        }
    };
    let spm = match Spm::load(sp) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("lct_load: {e}");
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
    to_c(h.spm.decode(&ids))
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
        Ok((ids, _)) => to_c(h.spm.decode(&ids)),
        Err(e) => {
            eprintln!("lct_transcribe_file: {e}");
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
