#[global_allocator]
static GA: lct_engine::prof::CountingAlloc = lct_engine::prof::CountingAlloc;

use lct_engine::{decode_ids, model::Model, rss, spm::Spm, wav, Decoder, Opts};
use std::io::{BufRead, Write};
use std::time::Instant;

const USAGE: &str = "lct — loopctc v2 (.lct2) CPU inference engine

usage:
  lct info       MODEL.lct2
  lct transcribe MODEL.lct2 SPM.model WAV...            [opts]
  lct manifest   MODEL.lct2 SPM.model IN.jsonl OUT.jsonl [opts] [--limit N] [--jobs N]
                 (rows need audio_path; writes {id, hyp, ids}; --jobs N decodes N utterances at once with one model in RAM)
  lct dump       MODEL.lct2 WAV OUTDIR                  [opts]                (intermediate tensors, for parity tests)
  lct bench      MODEL.lct2 WAV                         [opts] [--repeat N]   (wall time + RSS)
  lct melcheck   MODEL.lct2 IN.jsonl                                          (streaming mel == whole-signal mel, bit for bit)
  lct entropy    MODEL.lct2                             [--loops N]           (cost of decoding entropy-coded weights on every use)

opts:
  --loops N          loop count (default: model's loops_eval)
  --decoder D        rnnt (greedy, default) | beam | ctc
  --beam N           beam width for --decoder beam (default 4)
  --blank-bias F     added to the blank logit (default 0)
  --threads N        worker threads (default 1)
  --kernel K         int8 (default: packed weights x int8 activations) | f32 (packed weights x f32 activations, lossless)
                     | ref (unpacked int8 codes, plain f32 reference loops)
  --fb-skip F        skip feedback probabilities <= F (default: 1e-4 int8, 0 ref)
  --rnnt-exact       keep the RNN-T predictor/joint on exact f32 maths in int8 mode
  --act-f16          with --kernel f32: round every GEMM input/output to fp16 (accuracy simulation of fp16 activations)
  --act-group G      int8 kernel: one activation scale per G channels (multiple of 64; default 0 = one per token)
  --tight            store ternary at 1.6 bits and int3 at 3 bits (bit-exact, less RAM, a little slower)

LM decode (multi-offset RNN-T beam + LM fusion + exact rescoring of the union of the N-best lists):
  --preset P         tr: built-in LM at its learned weight, beam 8, CTC 0.2, 8 loops, offsets 0/427/853, RMS -20 dB
                     en: needs --lm; beam 8, blank bias -0.5, CTC 0.5, LM 0.3, insertion bonus 1.0, same loops/offsets/RMS
  --lm FILE.tlm      external ternary LM (shallow fusion)
  --offsets A,B,..   front padding in samples, one encoder pass each   --ctc-weight F   --lm-weight F   --ins-bonus F
  --rms-db F         per-clip RMS normalisation target (0 = off)       (--beam, --blank-bias, --loops override the preset)
  --threads N        the offsets are encoded and rescored in parallel (one thread each, so up to 3 help)
  Greedy decoding of a model with a built-in LM also uses that LM (at its learned weight).
";

struct Args {
    pos: Vec<String>,
    opts: Opts,
    threads: usize,
    kernel: String,
    limit: usize,
    repeat: usize,
    fb_skip: Option<f32>,
    rnnt_exact: bool,
    tight: bool,
    act_f16: bool,
    act_group: usize,
    jobs: usize,
    lm_path: Option<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut pos = Vec::new();
    let mut opts = Opts { loops: 0, decoder: Decoder::RnntGreedy, blank_bias: 0.0, max_sym: 3, lm: None };
    let (mut threads, mut kernel, mut limit, mut repeat, mut fb_skip) = (1usize, "int8".to_string(), 0usize, 3usize, None);
    let mut rnnt_exact = false;
    let mut tight = false;
    let mut act_f16 = false;
    let mut act_group = 0usize;
    let mut jobs = 1usize;
    let mut beam = 4usize;
    let mut beam_set = false;
    let mut bb_set = false;
    let mut dec = "rnnt".to_string();
    let mut preset: Option<String> = None;
    let mut lm_path: Option<String> = None;
    let (mut offsets, mut ctc_w, mut lm_w, mut ins, mut rms_db): (Option<Vec<usize>>, Option<f64>, Option<f64>, Option<f64>, Option<f64>) = (None, None, None, None, None);
    while let Some(a) = it.next() {
        let mut val = |n: &str| it.next().ok_or_else(|| format!("{n} needs a value"));
        match a.as_str() {
            "--loops" => opts.loops = val("--loops")?.parse().map_err(|_| "bad --loops")?,
            "--decoder" => dec = val("--decoder")?,
            "--beam" => {
                beam = val("--beam")?.parse().map_err(|_| "bad --beam")?;
                beam_set = true;
            }
            "--blank-bias" => {
                opts.blank_bias = val("--blank-bias")?.parse().map_err(|_| "bad --blank-bias")?;
                bb_set = true;
            }
            "--preset" => preset = Some(val("--preset")?),
            "--lm" => lm_path = Some(val("--lm")?),
            "--offsets" => offsets = Some(val("--offsets")?.split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<_, _>>().map_err(|_| "bad --offsets")?),
            "--ctc-weight" => ctc_w = Some(val("--ctc-weight")?.parse().map_err(|_| "bad --ctc-weight")?),
            "--lm-weight" => lm_w = Some(val("--lm-weight")?.parse().map_err(|_| "bad --lm-weight")?),
            "--ins-bonus" => ins = Some(val("--ins-bonus")?.parse().map_err(|_| "bad --ins-bonus")?),
            "--rms-db" => rms_db = Some(val("--rms-db")?.parse().map_err(|_| "bad --rms-db")?),
            "--threads" => threads = val("--threads")?.parse().map_err(|_| "bad --threads")?,
            "--kernel" => kernel = val("--kernel")?,
            "--limit" => limit = val("--limit")?.parse().map_err(|_| "bad --limit")?,
            "--repeat" => repeat = val("--repeat")?.parse().map_err(|_| "bad --repeat")?,
            "--fb-skip" => fb_skip = Some(val("--fb-skip")?.parse().map_err(|_| "bad --fb-skip")?),
            "--rnnt-exact" => rnnt_exact = true,
            "--tight" => tight = true,
            "--act-f16" => act_f16 = true,
            "--act-group" => {
                act_group = it.next().ok_or("--act-group needs a value")?.parse().map_err(|_| "bad --act-group")?;
                if act_group % 64 != 0 {
                    return Err("--act-group must be a multiple of 64".into());
                }
            }
            "--jobs" => jobs = val("--jobs")?.parse().map_err(|_| "bad --jobs")?,
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => pos.push(a),
        }
    }
    opts.decoder = match dec.as_str() {
        "rnnt" | "greedy" => Decoder::RnntGreedy,
        "beam" => Decoder::RnntBeam(beam),
        "ctc" => Decoder::Ctc,
        d => return Err(format!("unknown decoder {d}")),
    };
    if let Some(p) = preset {
        let mut lo = match p.as_str() {
            "tr" => lct_engine::lmdec::LmOpts::tr(),
            "en" => lct_engine::lmdec::LmOpts::en(),
            p => return Err(format!("unknown preset {p} (tr | en)")),
        };
        if opts.loops > 0 {
            lo.loops = opts.loops;
        }
        if beam_set {
            lo.beam = beam;
        }
        if bb_set {
            lo.blank_bias = opts.blank_bias;
        }
        if let Some(x) = offsets {
            lo.offsets = x;
        }
        if let Some(x) = ctc_w {
            lo.ctc_weight = x;
        }
        if let Some(x) = lm_w {
            lo.lm_weight = x;
        }
        if let Some(x) = ins {
            lo.ins_bonus = x;
        }
        if let Some(x) = rms_db {
            lo.rms_db = x;
        }
        if lo.offsets.is_empty() || lo.beam == 0 {
            return Err("--offsets and --beam must be non-empty / positive".into());
        }
        opts.loops = lo.loops;
        opts.lm = Some(lo);
    }
    Ok(Args { pos, opts, threads, kernel, limit, repeat, fb_skip, rnnt_exact, tight, act_f16, act_group, jobs, lm_path })
}

fn load_wave(path: &str, sr_want: usize) -> Result<Vec<f32>, String> {
    let (w, sr) = wav::read_wav(path)?;
    Ok(if sr == sr_want { w } else { wav::resample(&w, sr, sr_want) })
}

fn load_model(path: &str, a: &Args) -> Result<Model, String> {
    use lct_engine::model::Kernel;
    let k = match a.kernel.as_str() {
        "int8" | "auto" => Kernel::Int8,
        "f32" => Kernel::F32,
        "ref" => Kernel::Ref,
        k => return Err(format!("unknown kernel {k}")),
    };
    lct_engine::kernels::set_threads(a.threads);
    lct_engine::kernels::set_tight(a.tight);
    lct_engine::kernels::set_act_f16(a.act_f16);
    lct_engine::kernels::set_act_group(a.act_group);
    let mut m = Model::load_with(path, k, a.rnnt_exact)?;
    if let Some(p) = &a.lm_path {
        let lm = lct_engine::tlm::Tlm::read(p, k)?;
        if lm.cfg.vocab != m.cfg.vocab_size {
            return Err(format!("{p}: LM vocabulary {} != model vocabulary {}", lm.cfg.vocab, m.cfg.vocab_size));
        }
        m.xlm = Some(lm);
    }
    if let Some(lo) = &a.opts.lm {
        if m.rnnt.is_none() {
            return Err("LM decode needs an RNN-T model".into());
        }
        if lo.lm_weight != 0.0 && m.xlm.is_none() {
            return Err("this preset needs an external LM (--lm FILE.tlm)".into());
        }
    } else if m.ilm.is_some() && matches!(a.opts.decoder, Decoder::RnntBeam(_)) {
        return Err("--decoder beam does not use the built-in LM; use --preset tr (or greedy)".into());
    }
    m.fb_skip = a.fb_skip.unwrap_or(if a.kernel == "ref" || a.kernel == "f32" { 0.0 } else { 1e-4 });
    Ok(m)
}

fn run() -> Result<(), String> {
    let mut a = parse_args()?;
    let cmd = a.pos.first().cloned().ok_or_else(String::new)?;
    let need = |n: usize| -> Result<(), String> {
        if a.pos.len() < n + 1 {
            Err(format!("{cmd}: missing arguments"))
        } else {
            Ok(())
        }
    };
    match cmd.as_str() {
        "melcheck" => {
            need(2)?;
            let lct = lct_engine::lct2::read(&a.pos[1])?;
            let cfg = lct_engine::config::Config::from_json(&lct.config)?;
            let mel = lct_engine::mel::Mel::new(&cfg);
            let f = std::fs::File::open(&a.pos[2]).map_err(|e| format!("{}: {e}", a.pos[2]))?;
            let (mut clips, mut frames, mut bad) = (0usize, 0usize, 0usize);
            let pieces = [1600usize, 160, 1, 4000, 357];
            for line in std::io::BufReader::new(f).lines() {
                let line = line.map_err(|e| e.to_string())?;
                if line.trim().is_empty() {
                    continue;
                }
                if a.limit > 0 && clips >= a.limit {
                    break;
                }
                let row: serde_json::Value = serde_json::from_str(&line).map_err(|e| format!("manifest: {e}"))?;
                let path = row.get("audio_path").and_then(|x| x.as_str()).ok_or("manifest row without audio_path")?;
                let w = load_wave(path, cfg.sample_rate)?;
                let (want, t_n) = mel.compute(&w);
                let piece = pieces[clips % pieces.len()];
                let mut st = mel.stream();
                let mut got = Vec::new();
                for c in w.chunks(piece) {
                    st.push(c, &mut got);
                }
                st.finish(&mut got);
                if got.len() != want.len() || got.iter().zip(&want).any(|(x, y)| x.to_bits() != y.to_bits()) {
                    bad += 1;
                    eprintln!("MISMATCH {path} piece {piece}");
                }
                clips += 1;
                frames += t_n;
            }
            println!("{}", serde_json::json!({"clips": clips, "frames": frames, "mismatched_clips": bad, "piece_sizes": pieces}));
        }
        "entropy" => {
            // cost of keeping weights entropy-coded in RAM and decoding them on every use
            need(1)?;
            let lct = lct_engine::lct2::read(&a.pos[1])?;
            let cfg = lct_engine::config::Config::from_json(&lct.config)?;
            let loops = if a.opts.loops > 0 { a.opts.loops } else { cfg.loops_eval };
            let (mut once, mut per_utt, mut coded) = (0f64, 0f64, 0usize);
            for name in lct.q_names() {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let q = lct.decode_q(&name)?;
                    best = best.min(t0.elapsed().as_secs_f64());
                    std::hint::black_box(&q);
                }
                // uses per utterance when weights are decoded on the fly (once per layer call)
                let uses = if name.starts_with("core.") {
                    loops
                } else if name.starts_with("head.") {
                    loops.saturating_sub(1)
                } else {
                    1
                };
                once += best;
                per_utt += best * uses as f64;
                coded += 1;
            }
            println!(
                "{}",
                serde_json::json!({"tensors": coded, "decode_all_once_s": once, "decode_per_utterance_s": per_utt, "loops": loops,
                    "note": "per utterance = sum over quantized tensors of best-of-3 rANS/zstd decode time x layer calls per utterance (core x loops, head x (loops-1) for feedback, others x1); RNN-T decode reuses the decoded joint for the whole utterance"})
            );
        }
        "info" => {
            need(1)?;
            let t0 = Instant::now();
            let mut m = load_model(&a.pos[1], &a)?;
            let (cur, _) = rss();
            println!(
                "{}",
                serde_json::json!({
                    "file_bytes": m.file_bytes, "params": m.n_params, "load_s": t0.elapsed().as_secs_f64(),
                    "weight_ram_bytes": m.weight_ram_bytes(), "rss_after_load": cur,
                    "kernel": format!("{}{}/{}", a.kernel, if a.tight { "-tight" } else { "" }, lct_engine::kernels::describe()),
                    "config": format!("{:?}", m.cfg),
                    "builtin_lm": m.ilm.as_ref().map(|(l, beta)| serde_json::json!({"params": l.n_params, "beta": beta, "config": format!("{:?}", l.cfg)})),
                    "external_lm": m.xlm.as_ref().map(|l| serde_json::json!({"params": l.n_params, "file_bytes": l.file_bytes, "config": format!("{:?}", l.cfg)})),
                })
            );
        }
        "transcribe" => {
            need(3)?;
            let m = load_model(&a.pos[1], &a)?;
            if a.opts.loops == 0 {
                a.opts.loops = m.cfg.loops_eval;
            }
            let sp = Spm::load(&a.pos[2])?;
            for p in &a.pos[3..] {
                let (ids, _) = lct_engine::decode_file(&m, p, &a.opts)?;
                println!("{p}\t{}", sp.decode(&ids));
            }
        }
        "manifest" => {
            need(4)?;
            let (rss0, _) = rss();
            let m = load_model(&a.pos[1], &a)?;
            if a.opts.loops == 0 {
                a.opts.loops = m.cfg.loops_eval;
            }
            let sp = Spm::load(&a.pos[2])?;
            let (rss1, _) = rss();
            let f = std::fs::File::open(&a.pos[3]).map_err(|e| format!("{}: {e}", a.pos[3]))?;
            let mut rows = Vec::new();
            for line in std::io::BufReader::new(f).lines() {
                let line = line.map_err(|e| e.to_string())?;
                if line.trim().is_empty() {
                    continue;
                }
                if a.limit > 0 && rows.len() >= a.limit {
                    break;
                }
                let row: serde_json::Value = serde_json::from_str(&line).map_err(|e| format!("manifest: {e}"))?;
                rows.push(row);
            }
            // --jobs N: N utterances in parallel, one model in memory; decode_s = summed per-utterance time, wall_s = elapsed
            let jobs = a.jobs.max(1).min(rows.len().max(1));
            let next = std::sync::atomic::AtomicUsize::new(0);
            let results: Vec<std::sync::Mutex<Option<Result<(serde_json::Value, f64, f64), String>>>> = (0..rows.len()).map(|_| std::sync::Mutex::new(None)).collect();
            let wall0 = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..jobs {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= rows.len() {
                            break;
                        }
                        let row = &rows[i];
                        let r = (|| -> Result<(serde_json::Value, f64, f64), String> {
                            let path = row.get("audio_path").and_then(|x| x.as_str()).ok_or("manifest row without audio_path")?;
                            // the wav is read in pieces into the streaming front end, so decode_s includes reading the file
                            let t0 = Instant::now();
                            let (ids, n) = lct_engine::decode_file(&m, path, &a.opts)?;
                            let hyp = sp.decode(&ids);
                            let secs = t0.elapsed().as_secs_f64();
                            let id = row.get("id").cloned().unwrap_or(serde_json::Value::Null);
                            Ok((serde_json::json!({"id": id, "hyp": hyp, "ids": ids}), secs, n as f64 / m.cfg.sample_rate as f64))
                        })();
                        *results[i].lock().unwrap() = Some(r);
                    });
                }
            });
            let wall = wall0.elapsed().as_secs_f64();
            let mut out = std::io::BufWriter::new(std::fs::File::create(&a.pos[4]).map_err(|e| format!("{}: {e}", a.pos[4]))?);
            let (mut audio, mut secs, mut n) = (0f64, 0f64, 0usize);
            for r in results {
                let (j, s, au) = r.into_inner().unwrap().ok_or("worker did not finish a row")??;
                writeln!(out, "{}", j).map_err(|e| e.to_string())?;
                secs += s;
                audio += au;
                n += 1;
            }
            let (_, peak) = rss();
            eprintln!(
                "{}",
                serde_json::json!({"clips": n, "audio_s": audio, "decode_s": secs, "rtfx": audio / secs.max(1e-9), "jobs": jobs, "wall_s": wall,
                    "throughput_x": audio / wall.max(1e-9),
                    "rss_start": rss0, "rss_after_load": rss1, "peak_rss": peak, "threads": a.threads,
                    "kernel": format!("{}{}/{}", a.kernel, if a.tight { "-tight" } else { "" }, lct_engine::kernels::describe())})
            );
        }
        "dump" => {
            need(3)?;
            let m = load_model(&a.pos[1], &a)?;
            if a.opts.loops == 0 {
                a.opts.loops = m.cfg.loops_eval;
            }
            let w = load_wave(&a.pos[2], m.cfg.sample_rate)?;
            let dir = std::path::PathBuf::from(&a.pos[3]);
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let mut meta = serde_json::Map::new();
            let mut f = |name: &str, data: &[f32], shape: &[usize]| {
                let mut b = Vec::with_capacity(data.len() * 4);
                for v in data {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                std::fs::write(dir.join(format!("{name}.f32")), b).unwrap();
                meta.insert(name.to_string(), serde_json::json!(shape));
            };
            let ids = decode_ids(&m, &w, &a.opts, Some(&mut f));
            meta.insert("ids".into(), serde_json::json!(ids));
            std::fs::write(dir.join("meta.json"), serde_json::Value::Object(meta).to_string()).map_err(|e| e.to_string())?;
        }
        "bench" => {
            need(2)?;
            let (rss0, _) = rss();
            let t0 = Instant::now();
            let m = load_model(&a.pos[1], &a)?;
            let load_s = t0.elapsed().as_secs_f64();
            if a.opts.loops == 0 {
                a.opts.loops = m.cfg.loops_eval;
            }
            let (rss_load, _) = rss();
            let (heap_load, heap_load_peak) = lct_engine::prof::heap();
            lct_engine::prof::heap_mark();
            let w = load_wave(&a.pos[2], m.cfg.sample_rate)?;
            let (heap_wave, heap_wave_peak) = lct_engine::prof::heap();
            lct_engine::prof::heap_mark();
            let audio = w.len() as f64 / m.cfg.sample_rate as f64;
            let mut best = f64::MAX;
            let mut ids = Vec::new();
            for _ in 0..a.repeat.max(1) {
                let t = Instant::now();
                ids = decode_ids(&m, &w, &a.opts, None);
                best = best.min(t.elapsed().as_secs_f64());
            }
            let (_, peak) = rss();
            let (_, heap_decode_peak) = lct_engine::prof::heap();
            println!(
                "{}",
                serde_json::json!({"audio_s": audio, "best_decode_s": best, "rtfx": audio / best, "load_s": load_s,
                    "rss_start": rss0, "rss_after_load": rss_load, "peak_rss": peak, "n_tokens": ids.len(),
                    "heap_load_peak": heap_load_peak, "heap_after_load": heap_load, "heap_wave_peak": heap_wave_peak,
                    "heap_with_wave": heap_wave, "heap_decode_peak": heap_decode_peak,
                    "threads": a.threads, "kernel": format!("{}{}/{}", a.kernel, if a.tight { "-tight" } else { "" }, lct_engine::kernels::describe())})
            );
        }
        c => return Err(format!("unknown command {c}")),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        if e.is_empty() {
            print!("{USAGE}");
            std::process::exit(2);
        }
        eprintln!("error: {e}");
        std::process::exit(1);
    }
    lct_engine::prof::report();
    if std::env::var("LCT_PROF").map(|v| v == "1").unwrap_or(false) {
        use std::sync::atomic::Ordering::Relaxed;
        eprintln!("lattice rows {} of {} (full-lattice candidates {}); LM tokens {}", lct_engine::lmdec::ROWS.load(Relaxed), lct_engine::lmdec::ALLROWS.load(Relaxed), lct_engine::lmdec::FULL.load(Relaxed), lct_engine::tlm::Tlm::step_tokens());
    }
    let _ = std::io::stdout().flush();
}
