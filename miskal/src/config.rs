//! Model config (subset of stt/loopctc_v2/model.py LoopCTCConfig that inference needs).
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Config {
    pub sample_rate: usize,
    pub n_mels: usize,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub preemph: f32,
    pub log_zero_guard: f32,
    pub stft_causal: bool,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_hidden: usize,
    pub macaron: bool,
    pub conv_kernel: usize,
    pub conv_causal: bool,
    pub stem_channels: usize,
    pub stem_downsample: usize,
    pub n_prelude: usize,
    pub n_core: usize,
    pub n_coda: usize,
    pub loops_max: usize,
    pub loops_eval: usize,
    pub state_norm: bool,
    pub post_norm: bool,
    pub clean_loop0: bool,
    pub loop_film: bool,
    pub ctc_feedback: bool,
    pub rope_theta: f32,
    pub gated_attn: bool,
    pub rnnt: bool,
    pub pred_dim: usize,
    pub joint_dim: usize,
    /// factorized transducer with a built-in ternary LM on the vocabulary branch
    pub factorized_lm: bool,
}

/// Python's round(): round half to even.
fn py_round(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

impl Config {
    pub fn from_json(v: &Value) -> Result<Config, String> {
        let u = |k: &str, d: usize| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d);
        let f = |k: &str, d: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        let b = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        let d_model = u("d_model", 320);
        let ff_mult = f("ff_mult", 8.0 / 3.0);
        let ff_hidden = (py_round(d_model as f64 * ff_mult / 64.0) as usize * 64).max(64);
        let c = Config {
            sample_rate: u("sample_rate", 16000),
            n_mels: u("n_mels", 80),
            n_fft: u("n_fft", 512),
            win_length: u("win_length", 400),
            hop_length: u("hop_length", 160),
            preemph: f("preemph", 0.97) as f32,
            log_zero_guard: f("log_zero_guard", 2f64.powi(-24)) as f32,
            stft_causal: b("stft_causal", false),
            vocab_size: u("vocab_size", 2048),
            d_model,
            n_heads: u("n_heads", 5),
            ff_hidden,
            macaron: b("macaron", true),
            conv_kernel: u("conv_kernel", 15),
            conv_causal: b("conv_causal", false),
            stem_channels: u("stem_channels", 128),
            stem_downsample: u("stem_downsample", 3),
            n_prelude: u("n_prelude", 2),
            n_core: u("n_core", 2),
            n_coda: u("n_coda", 1),
            loops_max: u("loops_max", 8),
            loops_eval: u("loops_eval", 6),
            state_norm: b("state_norm", false),
            post_norm: b("post_norm", true),
            clean_loop0: b("clean_loop0", false),
            loop_film: b("loop_film", false),
            ctc_feedback: b("ctc_feedback", false),
            rope_theta: f("rope_theta", 10000.0) as f32,
            gated_attn: b("gated_attn", true),
            rnnt: b("rnnt", false),
            pred_dim: u("pred_dim", 256),
            joint_dim: u("joint_dim", 256),
            factorized_lm: b("factorized_lm", false),
        };
        // Unsupported variants (none of them is used by the v2 arm-A models): fail loudly instead of decoding garbage.
        if u("prelude_down_after", 0) != 0 {
            return Err("prelude_down_after > 0 is not supported".into());
        }
        if u("core_rate", 1) != 1 {
            return Err("core_rate != 1 is not supported".into());
        }
        if u("head_rank", 0) != 0 {
            return Err("head_rank > 0 is not supported".into());
        }
        if c.d_model % c.n_heads != 0 || (c.d_model / c.n_heads) % 2 != 0 {
            return Err("d_model / n_heads must be an even integer".into());
        }
        if c.stem_downsample != 2 && c.stem_downsample != 3 {
            return Err("stem_downsample must be 2 or 3".into());
        }
        Ok(c)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    /// mel bins after the stem's stride-2 convs (80 -> 40 -> 20 -> 10).
    pub fn stem_freq(&self) -> usize {
        let mut f = self.n_mels;
        for _ in 0..self.stem_downsample {
            f = (f + 2 - 3) / 2 + 1;
        }
        f
    }
}
