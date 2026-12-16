//! LM decode (stt/loopctc_v2/evaluate.py decode_2offset_set, B = 1): for each frame offset the wave is front-padded with
//! zeros and encoded; RNN-T modified beam search with prefix merging ("sum") and LM fusion (the model's built-in LM of a
//! factorized transducer, or an external `.tlm` by shallow fusion) gives an N-best list per offset; the union of the lists
//! is rescored exactly (full RNN-T lattice + CTC, averaged over offsets, + external LM + insertion bonus) and the best wins.
//! One prefix trie is shared by all offsets, so the LM runs once per distinct prefix.
use crate::model::Model;
use crate::tlm::Tlm;
use std::collections::HashMap;

const NONE: u32 = u32::MAX;
const NEW_KEY: u64 = 1 << 63;

#[derive(Clone, Debug)]
pub struct LmOpts {
    pub loops: usize,
    pub beam: usize,
    pub blank_bias: f32,
    pub ctc_weight: f64,
    pub lm_weight: f64,
    pub ins_bonus: f64,
    pub offsets: Vec<usize>,
    /// per-clip RMS normalisation target in dBFS (>= 0: off)
    pub rms_db: f64,
}

impl LmOpts {
    /// Settings behind the reported miskal-tr-lm scores (built-in LM at its learned weight).
    pub fn tr() -> LmOpts {
        LmOpts { loops: 8, beam: 8, blank_bias: 0.0, ctc_weight: 0.2, lm_weight: 0.0, ins_bonus: 0.0, offsets: vec![0, 427, 853], rms_db: -20.0 }
    }
    /// Settings behind the reported miskal-en-lm scores (external LM).
    pub fn en() -> LmOpts {
        LmOpts { loops: 8, beam: 8, blank_bias: -0.5, ctc_weight: 0.5, lm_weight: 0.3, ins_bonus: 1.0, offsets: vec![0, 427, 853], rms_db: -20.0 }
    }
}

/// evaluate.normalize_wave_rms (min_db -65, max_peak 0.95)
pub fn normalize_rms(w: &[f32], target_db: f64) -> Vec<f32> {
    if target_db >= 0.0 || w.is_empty() {
        return w.to_vec();
    }
    let ss: f64 = w.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms = (ss / w.len() as f64).sqrt();
    if rms <= 0.0 || 20.0 * rms.log10() < -65.0 {
        return w.to_vec();
    }
    let mut gain = 10f64.powf(target_db / 20.0) / rms;
    let peak = w.iter().fold(0f32, |a, &x| a.max(x.abs())) as f64;
    if peak > 0.0 && peak * gain > 0.95 {
        gain = 0.95 / peak;
    }
    let g = gain as f32;
    w.iter().map(|&x| x * g).collect()
}

/// numpy logaddexp
#[inline]
fn np_logaddexp(x: f64, y: f64) -> f64 {
    if x == y {
        x + std::f64::consts::LN_2
    } else {
        let t = x - y;
        if t > 0.0 {
            x + (-t).exp().ln_1p()
        } else if t <= 0.0 {
            y + t.exp().ln_1p()
        } else {
            t
        }
    }
}

/// top-k of x, descending, ties -> lower index first (torch.topk order)
fn topk(x: &[f32], k: usize, out: &mut Vec<(f32, u32)>) {
    out.clear();
    for (i, &v) in x.iter().enumerate() {
        if out.len() == k && v <= out[k - 1].0 {
            continue;
        }
        let mut p = out.len();
        while p > 0 && out[p - 1].0 < v {
            p -= 1;
        }
        out.insert(p, (v, i as u32));
        if out.len() > k {
            out.pop();
        }
    }
}

/// Prefix trie of token sequences; node 0 = empty prefix.
struct Trie {
    parent: Vec<u32>,
    tok: Vec<u32>,
    depth: Vec<u32>,
    children: HashMap<u64, u32>,
    /// per LM: state row (KV entry + final hidden state) after this node's token (root: after BOS)
    lm_slot: [Vec<u32>; 2],
    /// predictor output slot
    pp_slot: Vec<u32>,
    /// log-prob row per LM (kept for live nodes only; recomputed from the state row's hidden state when needed)
    lp_slot: [Vec<u32>; 2],
    /// gc stamps (Ctx::gen of the last frame the node was a live beam node / a live node's ancestor) and whether the
    /// node is in Ctx::held / Ctx::held_out
    mark: Vec<u32>,
    live: Vec<u32>,
    held: Vec<bool>,
    held_out: Vec<bool>,
}

impl Trie {
    fn new() -> Trie {
        Trie { parent: vec![NONE], tok: vec![NONE], depth: vec![0], children: HashMap::new(), lm_slot: [vec![NONE], vec![NONE]], pp_slot: vec![NONE], lp_slot: [vec![NONE], vec![NONE]], mark: vec![0], live: vec![0], held: vec![false], held_out: vec![false] }
    }
    fn child(&mut self, p: u32, t: u32) -> u32 {
        let key = ((p as u64) << 32) | t as u64;
        if let Some(&c) = self.children.get(&key) {
            return c;
        }
        let c = self.parent.len() as u32;
        self.parent.push(p);
        self.tok.push(t);
        self.depth.push(self.depth[p as usize] + 1);
        self.lm_slot[0].push(NONE);
        self.lm_slot[1].push(NONE);
        self.pp_slot.push(NONE);
        self.lp_slot[0].push(NONE);
        self.lp_slot[1].push(NONE);
        self.mark.push(0);
        self.live.push(0);
        self.held.push(false);
        self.held_out.push(false);
        self.children.insert(key, c);
        c
    }
    fn find(&self, p: u32, t: u32) -> Option<u32> {
        self.children.get(&(((p as u64) << 32) | t as u64)).copied()
    }
    fn seq(&self, mut n: u32) -> Vec<usize> {
        let mut s = Vec::with_capacity(self.depth[n as usize] as usize);
        while n != 0 {
            s.push(self.tok[n as usize] as usize);
            n = self.parent[n as usize];
        }
        s.reverse();
        s
    }
    /// predictor context (y_{u-2}, y_{u-1}); blank index v pads
    fn ctx(&self, n: u32, v: usize) -> (usize, usize) {
        if n == 0 {
            return (v, v);
        }
        let p = self.parent[n as usize];
        let c2 = if p == 0 { v } else { self.tok[p as usize] as usize };
        (c2, self.tok[n as usize] as usize)
    }
}

/// Fixed-width rows in pages of PAGE rows with a free list: growing never moves or copies rows.
struct Pool {
    width: usize,
    pages: Vec<Box<[f32]>>,
    n: usize,
    free: Vec<u32>,
}

const PAGE: usize = 32;

impl Pool {
    fn new(width: usize) -> Pool {
        Pool { width, pages: Vec::new(), n: 0, free: Vec::new() }
    }
    fn alloc(&mut self) -> u32 {
        if let Some(s) = self.free.pop() {
            return s;
        }
        if self.n % PAGE == 0 {
            self.pages.push(vec![0f32; PAGE * self.width].into_boxed_slice());
        }
        self.n += 1;
        (self.n - 1) as u32
    }
    fn release(&mut self, s: u32) {
        self.free.push(s);
    }
    #[inline]
    fn row(&self, s: u32) -> &[f32] {
        let (p, o) = (s as usize / PAGE, s as usize % PAGE);
        &self.pages[p][o * self.width..(o + 1) * self.width]
    }
    #[inline]
    fn row_mut(&mut self, s: u32) -> &mut [f32] {
        let (p, o) = (s as usize / PAGE, s as usize % PAGE);
        &mut self.pages[p][o * self.width..(o + 1) * self.width]
    }
    fn bytes(&self) -> usize {
        self.pages.len() * PAGE * self.width * 4
    }
}

/// Per-LM caches: state rows (the node's KV entry, then its final hidden state) and log-prob rows.
struct Slots {
    st: Pool,
    lp: Pool,
    stride: usize,
    d: usize,
    v1: usize,
}

struct Ctx<'a> {
    m: &'a Model,
    lms: [Option<&'a Tlm>; 2],
    trie: Trie,
    slots: [Slots; 2],
    pp: Pool,
    /// nodes holding an LM state row / a log-prob or predictor row, for gc
    held: Vec<u32>,
    held_out: Vec<u32>,
    gen: u32,
    o: &'a LmOpts,
}

const ILM: usize = 0;
const XLM: usize = 1;

impl<'a> Ctx<'a> {
    fn new(m: &'a Model, xlm: Option<&'a Tlm>, o: &'a LmOpts) -> Ctx<'a> {
        let mk = |l: Option<&Tlm>| {
            let (stride, d, v1) = l.map_or((0, 0, 0), |l| (l.cfg.kv_stride(), l.cfg.d, l.cfg.vocab + 1));
            Slots { st: Pool::new(stride + d), lp: Pool::new(v1), stride, d, v1 }
        };
        let jd = m.rnnt.as_ref().map_or(0, |r| r.joint_dim());
        let ilm = m.ilm.as_ref().map(|x| &x.0);
        Ctx { m, lms: [ilm, xlm], trie: Trie::new(), slots: [mk(ilm), mk(xlm)], pp: Pool::new(jd), held: Vec::new(), held_out: Vec::new(), gen: 0, o }
    }

    /// Evaluate LM `w` for these nodes (and any unevaluated ancestors), level by level in batches.
    fn ensure_lm(&mut self, w: usize, nodes: &[u32]) {
        let lm = match self.lms[w] {
            Some(l) => l,
            None => return,
        };
        let mut need: Vec<u32> = Vec::new();
        for &n0 in nodes {
            let mut n = n0;
            loop {
                if self.trie.lm_slot[w][n as usize] != NONE || need.contains(&n) {
                    break;
                }
                need.push(n);
                if n == 0 {
                    break;
                }
                n = self.trie.parent[n as usize];
            }
        }
        if need.is_empty() {
            return;
        }
        need.sort_by_key(|&n| (self.trie.depth[n as usize], n));
        let maxp = lm.cfg.max_seq_len - 1;
        let v = lm.cfg.vocab;
        let mut i = 0;
        while i < need.len() {
            let dep = self.trie.depth[need[i] as usize];
            let mut j = i;
            while j < need.len() && self.trie.depth[need[j] as usize] == dep {
                j += 1;
            }
            let lvl = &need[i..j];
            let s = &self.slots[w];
            let stride = s.stride;
            let mut past: Vec<Vec<&[f32]>> = Vec::with_capacity(lvl.len());
            let mut toks = Vec::with_capacity(lvl.len());
            for &n in lvl {
                let mut chain = Vec::new();
                if n != 0 {
                    let mut a = self.trie.parent[n as usize];
                    loop {
                        chain.push(&s.st.row(self.trie.lm_slot[w][a as usize])[..stride]);
                        if a == 0 || chain.len() == maxp {
                            break;
                        }
                        a = self.trie.parent[a as usize];
                    }
                    chain.reverse();
                }
                past.push(chain);
                toks.push(if n == 0 { v } else { self.trie.tok[n as usize] as usize });
            }
            let d = s.d;
            let mut kv = vec![0f32; lvl.len() * stride];
            let mut hs = vec![0f32; lvl.len() * d];
            let mut lp = vec![0f32; lvl.len() * s.v1];
            {
                let _p = crate::prof::scope("lm.step");
                lm.step(&past, &toks, &mut kv, &mut hs, &mut lp);
            }
            drop(past);
            let s = &mut self.slots[w];
            let v1 = s.v1;
            for (k, &n) in lvl.iter().enumerate() {
                let sl = s.st.alloc();
                let row = s.st.row_mut(sl);
                row[..stride].copy_from_slice(&kv[k * stride..(k + 1) * stride]);
                row[stride..].copy_from_slice(&hs[k * d..(k + 1) * d]);
                self.trie.lm_slot[w][n as usize] = sl;
                if !self.trie.held[n as usize] {
                    self.trie.held[n as usize] = true;
                    self.held.push(n);
                }
                if self.trie.lp_slot[w][n as usize] == NONE {
                    let ls = s.lp.alloc();
                    s.lp.row_mut(ls).copy_from_slice(&lp[k * v1..(k + 1) * v1]);
                    self.trie.lp_slot[w][n as usize] = ls;
                    if !self.trie.held_out[n as usize] {
                        self.trie.held_out[n as usize] = true;
                        self.held_out.push(n);
                    }
                }
            }
            i = j;
        }
    }

    fn ensure_pp(&mut self, nodes: &[u32]) {
        let r = self.m.rnnt.as_ref().unwrap();
        let v = self.m.cfg.vocab_size;
        for &n in nodes {
            if self.trie.pp_slot[n as usize] == NONE {
                let (c2, c1) = self.trie.ctx(n, v);
                let sl = self.pp.alloc();
                r.pred(c2, c1, self.pp.row_mut(sl));
                self.trie.pp_slot[n as usize] = sl;
                if !self.trie.held_out[n as usize] {
                    self.trie.held_out[n as usize] = true;
                    self.held_out.push(n);
                }
            }
        }
    }

    /// Cache gc after a beam step. LM state rows (KV + hidden) are kept for the live beam nodes and their ancestors
    /// (the KV history of every live prefix); log-prob and predictor rows only for the live nodes themselves. Beam search
    /// only extends live nodes, so a dropped row is needed again only if a live ancestor re-emits the same suffix or the
    /// rescoring reads it; it is then recomputed (same values: the LM and predictor are row-independent).
    fn gc(&mut self, live: &[u32]) {
        self.gen += 1;
        let g = self.gen;
        for &n0 in live {
            self.trie.live[n0 as usize] = g;
            let mut n = n0;
            while self.trie.mark[n as usize] != g {
                self.trie.mark[n as usize] = g;
                if n == 0 {
                    break;
                }
                n = self.trie.parent[n as usize];
            }
        }
        let mut i = 0;
        while i < self.held.len() {
            let n = self.held[i] as usize;
            if self.trie.mark[n] == g {
                i += 1;
                continue;
            }
            for w in 0..2 {
                let sl = self.trie.lm_slot[w][n];
                if sl != NONE {
                    self.slots[w].st.release(sl);
                    self.trie.lm_slot[w][n] = NONE;
                }
            }
            self.trie.held[n] = false;
            self.held.swap_remove(i);
        }
        let mut i = 0;
        while i < self.held_out.len() {
            let n = self.held_out[i] as usize;
            if self.trie.live[n] == g {
                i += 1;
                continue;
            }
            for w in 0..2 {
                let sl = self.trie.lp_slot[w][n];
                if sl != NONE {
                    self.slots[w].lp.release(sl);
                    self.trie.lp_slot[w][n] = NONE;
                }
            }
            if self.trie.pp_slot[n] != NONE {
                self.pp.release(self.trie.pp_slot[n]);
                self.trie.pp_slot[n] = NONE;
            }
            self.trie.held_out[n] = false;
            self.held_out.swap_remove(i);
        }
    }

    /// Make the log-prob rows of LM `w` available for these nodes: evaluate missing states, recompute dropped rows from
    /// the stored hidden states in one batch.
    fn ensure_lp(&mut self, w: usize, nodes: &[u32]) {
        let lm = match self.lms[w] {
            Some(l) => l,
            None => return,
        };
        self.ensure_lm(w, nodes);
        let mut miss: Vec<u32> = Vec::new();
        for &n in nodes {
            if self.trie.lp_slot[w][n as usize] == NONE && !miss.contains(&n) {
                miss.push(n);
            }
        }
        if miss.is_empty() {
            return;
        }
        let (stride, d, v1) = (self.slots[w].stride, self.slots[w].d, self.slots[w].v1);
        let mut h = vec![0f32; PAGE.min(miss.len()) * d];
        let mut lp = vec![0f32; PAGE.min(miss.len()) * v1];
        for ch in miss.chunks(PAGE) {
            let s = &mut self.slots[w];
            for (i, &n) in ch.iter().enumerate() {
                h[i * d..(i + 1) * d].copy_from_slice(&s.st.row(self.trie.lm_slot[w][n as usize])[stride..]);
            }
            lm.head(&h[..ch.len() * d], ch.len(), &mut lp);
            for (i, &n) in ch.iter().enumerate() {
                let ls = s.lp.alloc();
                s.lp.row_mut(ls).copy_from_slice(&lp[i * v1..(i + 1) * v1]);
                self.trie.lp_slot[w][n as usize] = ls;
                if !self.trie.held_out[n as usize] {
                    self.trie.held_out[n as usize] = true;
                    self.held_out.push(n);
                }
            }
        }
    }

    fn lm_lp(&self, w: usize, n: u32) -> &[f32] {
        self.slots[w].lp.row(self.trie.lp_slot[w][n as usize])
    }

    /// Joint logits for rows of (frame, node): tanh(ep[t] + pp[node]) @ out; + beta * ILM; + blank bias (pre-softmax).
    fn joint_rows(&self, cells: &[(&[f32], u32)], h: &mut Vec<f32>, lg: &mut Vec<f32>) {
        let r = self.m.rnnt.as_ref().unwrap();
        let jd = r.joint_dim();
        let v = self.m.cfg.vocab_size;
        let v1 = v + 1;
        let n = cells.len();
        h.resize(n * jd, 0.0);
        lg.resize(n * v1, 0.0);
        {
            let _p = crate::prof::scope("joint.tanh");
            for (i, &(e, node)) in cells.iter().enumerate() {
                let p = self.pp.row(self.trie.pp_slot[node as usize]);
                crate::ops::add_tanh(e, p, &mut h[i * jd..(i + 1) * jd]);
            }
        }
        {
            let _p = crate::prof::scope("joint");
            r.out_rows(h, n, lg);
        }
        let bb = self.o.blank_bias;
        let _pi = crate::prof::scope("joint.ilm");
        if let Some((_, beta)) = self.m.ilm.as_ref() {
            for (i, &(_, node)) in cells.iter().enumerate() {
                let l = self.lm_lp(ILM, node);
                let row = &mut lg[i * v1..(i + 1) * v1];
                for k in 0..v {
                    row[k] += beta * l[k];
                }
            }
        }
        if bb != 0.0 {
            for i in 0..n {
                lg[i * v1 + v] += bb;
            }
        }
    }

    /// Modified beam search (at most one symbol per frame) with "sum" prefix merging -> N-best (node, score), best first.
    /// All offsets run in lockstep over frames: their beams share the prefix trie, so each frame needs one LM batch and
    /// one joint GEMM for every offset together (results are identical to running the offsets one after another).
    fn beams(&mut self, eps: &[&[f32]], t_lens: &[usize]) -> Vec<Vec<(u32, f64)>> {
        let v = self.m.cfg.vocab_size;
        let v1 = v + 1;
        let jd = self.m.rnnt.as_ref().unwrap().joint_dim();
        let beam = self.o.beam;
        let k_exp = (beam * 2).max(8).min(v1);
        let xw = self.o.lm_weight as f32;
        let ins = self.o.ins_bonus as f32;
        let use_x = self.lms[XLM].is_some() && self.o.lm_weight != 0.0;
        let n_off = eps.len();
        let mut beams: Vec<Vec<(u32, f64)>> = vec![vec![(0, 0.0)]; n_off];
        let (mut h, mut lg) = (Vec::new(), Vec::new());
        let mut tk = Vec::with_capacity(k_exp + 1);
        let mut merged: Vec<(u64, f64)> = Vec::with_capacity(beam * k_exp);
        let mut scr = Vec::new();
        let mut nodes: Vec<u32> = Vec::new();
        let mut cells = Vec::new();
        let t_max = t_lens.iter().copied().max().unwrap_or(0);
        for t in 0..t_max {
            nodes.clear();
            for (o, b) in beams.iter().enumerate() {
                if t < t_lens[o] {
                    for &(n, _) in b {
                        if !nodes.contains(&n) {
                            nodes.push(n);
                        }
                    }
                }
            }
            self.ensure_lp(ILM, &nodes);
            if use_x {
                self.ensure_lp(XLM, &nodes);
            }
            self.ensure_pp(&nodes);
            cells.clear();
            for (o, b) in beams.iter().enumerate() {
                if t < t_lens[o] {
                    for &(n, _) in b {
                        cells.push((&eps[o][t * jd..(t + 1) * jd], n));
                    }
                }
            }
            self.joint_rows(&cells, &mut h, &mut lg);

            let mut ri = 0;
            for o in 0..n_off {
                if t >= t_lens[o] {
                    continue;
                }
                merged.clear();
                for &(node, base) in beams[o].iter() {
                    let row = &mut lg[ri * v1..(ri + 1) * v1];
                    ri += 1;
                    let l = lse_fast(row, &mut scr);
                    for x in row.iter_mut() {
                        *x -= l;
                    }
                    if use_x {
                        let xl = self.slots[XLM].lp.row(self.trie.lp_slot[XLM][node as usize]);
                        for k in 0..v {
                            row[k] = row[k] + xw * xl[k] + ins;
                        }
                    } else if ins != 0.0 {
                        for k in 0..v {
                            row[k] += ins;
                        }
                    }
                    topk(row, k_exp, &mut tk);
                    for &(val, tok) in tk.iter() {
                        let ns = base + val as f64;
                        // existing node -> its id; a prefix not in the trie yet -> NEW | parent << 32 | token (created
                        // only if it survives the cut below; such keys never collide with each other or with ids)
                        let nn = if tok as usize == v {
                            node as u64
                        } else {
                            match self.trie.find(node, tok) {
                                Some(c) => c as u64,
                                None => NEW_KEY | ((node as u64) << 32) | tok as u64,
                            }
                        };
                        // A beam contains distinct parents and topk emits each token once.
                        // Only an existing child can also be reached via a blank.
                        if nn & NEW_KEY != 0 {
                            merged.push((nn, ns));
                            continue;
                        }
                        match merged.iter_mut().find(|e| e.0 == nn) {
                            None => merged.push((nn, ns)),
                            Some(e) => {
                                let prev = e.1;
                                e.1 = if prev >= ns { prev + (ns - prev).exp().ln_1p() } else { ns + (prev - ns).exp().ln_1p() };
                            }
                        }
                    }
                }
                merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                merged.truncate(beam);
                beams[o].clear();
                for &(k, sc) in merged.iter() {
                    let n = if k & NEW_KEY != 0 { self.trie.child(((k & !NEW_KEY) >> 32) as u32, k as u32) } else { k as u32 };
                    beams[o].push((n, sc));
                }
            }
            if gc_on() {
                nodes.clear();
                for b in &beams {
                    nodes.extend(b.iter().map(|e| e.0));
                }
                self.gc(&nodes);
            }
        }
        beams
    }

    /// Rescoring setup shared by all offsets (score_candidates_exact): one lattice row per distinct prefix or predictor context.
    fn prep_rescore(&mut self, cands: &[u32]) -> Prep {
        let v = self.m.cfg.vocab_size;
        let ilm = self.m.ilm.is_some();
        // lattice rows: one per distinct prefix (built-in LM) or per distinct predictor context (plain transducer)
        let mut row_of: HashMap<u64, usize> = HashMap::new();
        let mut rows: Vec<u32> = Vec::new(); // representative node per row
        let mut need: Vec<Vec<u32>> = Vec::new(); // tokens whose emit prob is needed per row
        let mut seq_rows: Vec<(Vec<usize>, Vec<usize>)> = Vec::new(); // (tokens, row per u = 0..=U)
        for &c in cands {
            let seq = self.trie.seq(c);
            let mut chain = vec![0u32];
            let mut n = 0u32;
            for &tk in &seq {
                n = self.trie.child(n, tk as u32);
                chain.push(n);
            }
            let mut rs = Vec::with_capacity(chain.len());
            for (u, &node) in chain.iter().enumerate() {
                let key = if ilm {
                    node as u64
                } else {
                    let (c2, c1) = self.trie.ctx(node, v);
                    ((c2 as u64) << 32) | c1 as u64
                };
                let r = *row_of.entry(key).or_insert_with(|| {
                    rows.push(node);
                    need.push(Vec::new());
                    rows.len() - 1
                });
                if u < seq.len() && !need[r].contains(&(seq[u] as u32)) {
                    need[r].push(seq[u] as u32);
                }
                rs.push(r);
            }
            seq_rows.push((seq, rs));
        }
        let all: Vec<u32> = rows.clone();
        let _pl = crate::prof::scope("rescore.lm");
        self.ensure_lp(ILM, &all);
        drop(_pl);
        self.ensure_pp(&all);
        let nr = rows.len();
        let mut ny_off = vec![0usize; nr + 1];
        for r in 0..nr {
            ny_off[r + 1] = ny_off[r] + need[r].len();
        }
        let ycols: Vec<Vec<usize>> = seq_rows
            .iter()
            .map(|(seq, rs)| (0..seq.len()).map(|u| ny_off[rs[u]] + need[rs[u]].iter().position(|&x| x as usize == seq[u]).unwrap()).collect())
            .collect();
        Prep { rows, need, ny_off, seq_rows, ycols }
    }

    /// score_candidates_exact for one offset: exact multi-emission RNN-T log P(y|x) (+ ctc_weight * CTC log P(y|x)).
    fn score_offset(&self, p: &Prep, ep: &[f32], t_len: usize, ctc_lp: Option<&CtcCols>, cands: &[u32]) -> Vec<f64> {
        let v = self.m.cfg.vocab_size;
        let Prep { rows, need, ny_off, seq_rows, ycols } = p;
        let nr = rows.len();
        let mut srs = vec![0f64; seq_rows.len()];
        let all_idx: Vec<usize> = (0..seq_rows.len()).collect();
        let lat = Lattice { rows, need, ny_off, seq_rows, ycols };
        let bad = {
            let _p = crate::prof::scope("rescore.lattice");
            self.rnnt_lattice(ep, t_len, &lat, &all_idx, prune_margin(), &mut srs)
        };
        if std::env::var("LCT_PRUNE_CHECK").is_ok() {
            let mut full = vec![0f64; seq_rows.len()];
            let b = self.rnnt_lattice(ep, t_len, &lat, &all_idx, f64::INFINITY, &mut full);
            assert!(b.is_empty());
            let worst = (0..full.len()).filter(|i| !bad.contains(i)).map(|i| (srs[i] - full[i]).abs()).fold(0f64, f64::max);
            eprintln!("prune_check margin {} worst_abs_diff {:e} fallbacks {}", prune_margin(), worst, bad.len());
        }
        ALLROWS.fetch_add(t_len * nr, std::sync::atomic::Ordering::Relaxed);
        if !bad.is_empty() {
            FULL.fetch_add(bad.len(), std::sync::atomic::Ordering::Relaxed);
            let _p = crate::prof::scope("rescore.full");
            let bad2 = self.rnnt_lattice(ep, t_len, &lat, &bad, f64::INFINITY, &mut srs);
            debug_assert!(bad2.is_empty());
        }
        let ctc_ll = match (ctc_lp, self.o.ctc_weight != 0.0) {
            (Some(cl), true) => {
                let _p = crate::prof::scope("rescore.ctc");
                Some(self.ctc_trie(cl, t_len, cands))
            }
            _ => None,
        };
        let mut out = Vec::with_capacity(cands.len());
        for (si, (seq, _)) in seq_rows.iter().enumerate() {
            let u_len = seq.len();
            let sr = srs[si];
            let tot = if let (Some(cl), Some(ll)) = (ctc_lp, ctc_ll.as_ref()) {
                let sc = if u_len == 0 {
                    let mut s = 0f32;
                    for t in 0..t_len {
                        s += cl.at(t, v);
                    }
                    s as f64
                } else if u_len > t_len {
                    -1e30
                } else {
                    let x = ll[si] as f64;
                    if x.is_finite() {
                        x
                    } else {
                        -1e30
                    }
                };
                sr + self.o.ctc_weight * sc
            } else {
                sr
            };
            out.push(tot);
        }
        out
    }
}

impl<'a> Ctx<'a> {
    /// CTC log-likelihood of each candidate (torch CPU ctc_loss forward, f32), computed along the prefix trie: the two
    /// extended-label states of a node (its token, the blank after it) depend only on the prefix, so shared prefixes are
    /// computed once with the same per-cell maths as ctc_loss (bit-identical to running it per candidate).
    fn ctc_trie(&self, lp: &CtcCols, t_len: usize, cands: &[u32]) -> Vec<f32> {
        let blank = self.m.cfg.vocab_size;
        let ninf = f32::NEG_INFINITY;
        let mut nodes: Vec<u32> = Vec::new();
        let mut idx: HashMap<u32, usize> = HashMap::new();
        for &c in cands {
            let mut n = c;
            let mut chain = Vec::new();
            while !idx.contains_key(&n) {
                chain.push(n);
                if n == 0 {
                    break;
                }
                n = self.trie.parent[n as usize];
            }
            for &x in chain.iter().rev() {
                idx.insert(x, nodes.len());
                nodes.push(x);
            }
        }
        // columns over t: tok state (s = 2k - 1) and blank state (s = 2k); root has only its blank state (s = 0)
        let nn = nodes.len();
        let mut tok = vec![ninf; nn * t_len];
        let mut blk = vec![ninf; nn * t_len];
        let lse3 = |la1: f32, la2: f32, la3: f32| -> f32 {
            let mut lamax = la1;
            if la2 > lamax {
                lamax = la2;
            }
            if la3 > lamax {
                lamax = la3;
            }
            if lamax == ninf {
                lamax = 0.0;
            }
            ((la1 - lamax).exp() + (la2 - lamax).exp() + (la3 - lamax).exp()).ln() + lamax
        };
        for (i, &n) in nodes.iter().enumerate() {
            if n == 0 {
                blk[i * t_len] = lp.at(0, blank);
                for t in 1..t_len {
                    blk[i * t_len + t] = lse3(blk[i * t_len + t - 1], ninf, ninf) + lp.at(t, blank);
                }
                continue;
            }
            let p = self.trie.parent[n as usize];
            let pi = idx[&p];
            let y = self.trie.tok[n as usize] as usize;
            // s - 2 = parent's token state; skipped when the parent is the root or carries the same token
            let skip_ok = p != 0 && self.trie.tok[p as usize] as usize != y;
            if p == 0 {
                tok[i * t_len] = lp.at(0, y);
            }
            for t in 1..t_len {
                let la3 = if skip_ok { tok[pi * t_len + t - 1] } else { ninf };
                tok[i * t_len + t] = lse3(tok[i * t_len + t - 1], blk[pi * t_len + t - 1], la3) + lp.at(t, y);
                blk[i * t_len + t] = lse3(blk[i * t_len + t - 1], tok[i * t_len + t - 1], ninf) + lp.at(t, blank);
            }
        }
        cands
            .iter()
            .map(|&c| {
                let i = idx[&c];
                if c == 0 {
                    return blk[i * t_len + t_len - 1];
                }
                let (l1, l2) = (blk[i * t_len + t_len - 1], tok[i * t_len + t_len - 1]);
                let mut m = l1.max(l2);
                if m == ninf {
                    m = 0.0;
                }
                ((l1 - m).exp() + (l2 - m).exp()).ln() + m
            })
            .collect()
    }
}

/// Lattice rows of the candidates (see Lattice), owned.
struct Prep {
    rows: Vec<u32>,
    need: Vec<Vec<u32>>,
    ny_off: Vec<usize>,
    seq_rows: Vec<(Vec<usize>, Vec<usize>)>,
    ycols: Vec<Vec<usize>>,
}

/// CTC log-probs of one offset restricted to the columns the candidates read (their tokens + blank): lp is T x n_cols,
/// col[k] = column of class k (NONE if unused).
struct CtcCols<'b> {
    lp: &'b [f32],
    col: &'b [u32],
    nc: usize,
}

impl CtcCols<'_> {
    #[inline]
    fn at(&self, t: usize, k: usize) -> f32 {
        self.lp[t * self.nc + self.col[k] as usize]
    }
}

/// Rescoring lattice rows: per row its representative trie node and the tokens whose emit prob is read there;
/// per candidate its tokens, row per u = 0..=U and the emit column per u.
struct Lattice<'b> {
    rows: &'b [u32],
    need: &'b [Vec<u32>],
    ny_off: &'b [usize],
    seq_rows: &'b [(Vec<usize>, Vec<usize>)],
    ycols: &'b [Vec<usize>],
}

/// lattice rows computed (diagnostics, LCT_PROF)
pub static ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// candidates that needed the full lattice
pub static FULL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// lattice rows a full pass would compute
pub static ALLROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Pruning margin (nats below the frame's best vertical arrival) for lattice cells at or ahead of the best; LCT_PRUNE overrides.
fn prune_margin() -> f64 {
    static M: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("LCT_PRUNE").ok().and_then(|v| v.parse().ok()).unwrap_or(40.0))
}

/// Cache gc in beam search (LCT_GC=0 turns it off, for A/B).
fn gc_on() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("LCT_GC").map(|v| v != "0").unwrap_or(true))
}

/// Margin for lattice cells behind the frame's best cell (fewer tokens emitted); LCT_PRUNE_B overrides.
fn margin_behind() -> f64 {
    static M: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("LCT_PRUNE_B").ok().and_then(|v| v.parse().ok()).unwrap_or(8.0))
}

/// log-sum-exp with the vectorised exp (f32 sum, as torch's log_softmax)
fn lse_fast(x: &[f32], scratch: &mut Vec<f32>) -> f32 {
    let m = crate::ops::max_f32(x);
    scratch.clear();
    scratch.extend_from_slice(x);
    let s = crate::ops::exp_sub_sum(scratch, m);
    m + s.ln()
}

impl<'a> Ctx<'a> {
    /// Multi-emission RNN-T forward (rnnt_forward_exact_np) for the candidates `which`, computing joint rows only for cells
    /// whose forward score is within `margin` (cells at or ahead of the frame's best vertical arrival) or `margin_behind()`
    /// (cells behind it) of that best. Cells behind the best carry no measurable mass; with the defaults (40 / 8 nats) the
    /// largest score change against the full lattice measured on FLEURS clips is ~5e-12 (LCT_PRUNE_CHECK=1 reports it,
    /// LCT_PRUNE=inf gives the full lattice). Returns candidates whose final cell was not reached (rescored in full).
    fn rnnt_lattice(&self, ep: &[f32], t_len: usize, l: &Lattice, which: &[usize], margin: f64, out: &mut [f64]) -> Vec<usize> {
        self.lattice_impl(ep, t_len, l, which, margin, out)
    }

    /// joint + log-softmax at frame t for the requested lattice rows; keeps the blank and needed emit log-probs
    #[allow(clippy::too_many_arguments)]
    fn lattice_rows(&self, ep: &[f32], t: usize, l: &Lattice, req: &[u32], stamp: &mut [usize], cbr: &mut [f32], cy: &mut [f32], in_req: &mut [bool],
                    h: &mut Vec<f32>, lg: &mut Vec<f32>, scratch: &mut Vec<f32>) {
        let _pj = crate::prof::scope("rescore.rows");
        let v = self.m.cfg.vocab_size;
        let v1 = v + 1;
        ROWS.fetch_add(req.len(), std::sync::atomic::Ordering::Relaxed);
        for chunk in req.chunks(64) {
            let jd = self.m.rnnt.as_ref().unwrap().joint_dim();
            let cells: Vec<(&[f32], u32)> = chunk.iter().map(|&r| (&ep[t * jd..(t + 1) * jd], l.rows[r as usize])).collect();
            self.joint_rows(&cells, h, lg);
            for (i, &r) in chunk.iter().enumerate() {
                let r = r as usize;
                let row = &lg[i * v1..(i + 1) * v1];
                let lz = lse_fast(row, scratch);
                cbr[r] = row[v] - lz;
                for (j, &tk) in l.need[r].iter().enumerate() {
                    cy[l.ny_off[r] + j] = row[tk as usize] - lz;
                }
                stamp[r] = t;
                in_req[r] = false;
            }
        }
    }

    fn lattice_impl(&self, ep: &[f32], t_len: usize, l: &Lattice, which: &[usize], margin: f64, out: &mut [f64]) -> Vec<usize> {
        let nr = l.rows.len();
        let mut stamp = vec![usize::MAX; nr];
        let mut cbr = vec![0f32; nr];
        let mut cy = vec![0f32; l.ny_off[nr]];
        let mut in_req = vec![false; nr];
        struct St {
            pa: Vec<f64>,
            pb: Vec<f32>,
            ca: Vec<f64>,
            cb: Vec<f32>,
            vv: Vec<f64>,
            thr: f64,
            thr_b: f64,
            ub: usize,
            cur: usize,
        }
        let mut st: Vec<St> = which
            .iter()
            .map(|&i| {
                let n = l.seq_rows[i].0.len() + 1;
                St { pa: vec![-1e30; n], pb: vec![f32::NAN; n], ca: vec![-1e30; n], cb: vec![f32::NAN; n], vv: vec![-1e30; n], thr: 0.0, thr_b: 0.0, ub: 0, cur: 0 }
            })
            .collect();
        let (mut h, mut lg, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
        let mut req: Vec<u32> = Vec::new();
        for t in 0..t_len {
            for s in st.iter_mut() {
                let mut best = f64::NEG_INFINITY;
                for u in 0..s.vv.len() {
                    s.vv[u] = if t == 0 {
                        if u == 0 {
                            0.0
                        } else {
                            -1e30
                        }
                    } else if s.pb[u].is_nan() {
                        -1e30
                    } else {
                        s.pa[u] + s.pb[u] as f64
                    };
                    if s.vv[u] > best {
                        best = s.vv[u];
                        s.ub = u;
                    }
                }
                s.thr = best - margin;
                s.thr_b = best - margin.min(margin_behind());
                s.cur = 0;
                s.ca.fill(-1e30);
                s.cb.fill(f32::NAN);
            }
            // first batch: every cell whose vertical arrival alone clears the threshold (most of the band)
            req.clear();
            for (k, s) in st.iter().enumerate() {
                let rs = &l.seq_rows[which[k]].1;
                for u in 0..rs.len() {
                    let th = if u < s.ub { s.thr_b } else { s.thr };
                    let seed = if t == 0 { u == 0 } else { s.vv[u] >= th && s.vv[u] > -1e29 };
                    let r = rs[u];
                    if (seed || (t + 1 == t_len && u + 1 == rs.len())) && stamp[r] != t && !in_req[r] {
                        in_req[r] = true;
                        req.push(r as u32);
                    }
                }
            }
            let mut first = !req.is_empty();
            loop {
                if first {
                    self.lattice_rows(ep, t, l, &req, &mut stamp, &mut cbr, &mut cy, &mut in_req, &mut h, &mut lg, &mut scratch);
                    first = false;
                }
                req.clear();
                for (k, s) in st.iter_mut().enumerate() {
                    let rs = &l.seq_rows[which[k]].1;
                    let yc = &l.ycols[which[k]];
                    let n = rs.len();
                    while s.cur < n {
                        let u = s.cur;
                        let a = if t == 0 && u == 0 {
                            0.0
                        } else {
                            let hh = if u > 0 && !s.cb[u - 1].is_nan() { s.ca[u - 1] + cy[yc[u - 1]] as f64 } else { -1e30 };
                            np_logaddexp(s.vv[u], hh)
                        };
                        let th = if u < s.ub { s.thr_b } else { s.thr };
                        if (a >= th && a > -1e29) || (t + 1 == t_len && u + 1 == n) {
                            let r = rs[u];
                            if stamp[r] != t {
                                if !in_req[r] {
                                    in_req[r] = true;
                                    req.push(r as u32);
                                }
                                break;
                            }
                            s.ca[u] = a;
                            s.cb[u] = cbr[r];
                        } else {
                            s.ca[u] = a;
                        }
                        s.cur += 1;
                    }
                }
                if req.is_empty() {
                    break;
                }
                self.lattice_rows(ep, t, l, &req, &mut stamp, &mut cbr, &mut cy, &mut in_req, &mut h, &mut lg, &mut scratch);
            }
            for s in st.iter_mut() {
                std::mem::swap(&mut s.pa, &mut s.ca);
                std::mem::swap(&mut s.pb, &mut s.cb);
            }
        }
        let mut bad = Vec::new();
        for (k, s) in st.iter().enumerate() {
            let un = s.pa.len() - 1;
            if s.pb[un].is_nan() {
                bad.push(which[k]);
                continue;
            }
            let z = s.pa[un] + s.pb[un] as f64;
            out[which[k]] = z;
        }
        bad
    }
}

/// CTC head log-probs (log_softmax over V + 1, as ops::log_softmax) of one offset, keeping only the columns in `col`;
/// computed in 64-frame chunks so the full T x (V + 1) matrix never exists (rows are independent: same values).
fn ctc_columns(m: &Model, enc: &[f32], t: usize, col: &[u32], nc: usize) -> Vec<f32> {
    let _p = crate::prof::scope("ctc_head");
    let d = m.cfg.d_model;
    let v1 = m.cfg.vocab_size + 1;
    let used: Vec<(usize, usize)> = col.iter().enumerate().filter(|e| *e.1 != NONE).map(|(k, &c)| (k, c as usize)).collect();
    let mut out = vec![0f32; t * nc];
    let ch = 64.min(t);
    let mut lg = vec![0f32; ch * v1];
    let mut t0 = 0;
    while t0 < t {
        let n = ch.min(t - t0);
        m.head.forward(&enc[t0 * d..(t0 + n) * d], n, &mut lg[..n * v1]);
        for i in 0..n {
            let row = &mut lg[i * v1..(i + 1) * v1];
            let norm = crate::ops::log_normalizer(row);
            let o = &mut out[(t0 + i) * nc..(t0 + i + 1) * nc];
            for &(k, c) in &used {
                o[c] = row[k] - norm;
            }
        }
        t0 += n;
    }
    out
}

/// Threads for offset-level parallelism: kernels::threads() (capped at the offset count) when >= 2; LCT_OFFPAR=0 turns
/// it off (GEMM-level threads only).
fn off_threads(n_off: usize) -> usize {
    let nth = crate::kernels::threads();
    if nth < 2 || n_off < 2 || std::env::var("LCT_OFFPAR").map(|v| v == "0").unwrap_or(false) {
        1
    } else {
        nth.min(n_off)
    }
}

/// Decode one clip (16 kHz mono) -> token ids.
pub fn decode(m: &Model, xlm: Option<&Tlm>, wave: &[f32], o: &LmOpts) -> Vec<usize> {
    let r = m.rnnt.as_ref().expect("LM decode needs an RNN-T model");
    let v = m.cfg.vocab_size;
    let v1 = v + 1;
    let w = normalize_rms(wave, o.rms_db);
    let use_x = xlm.is_some() && o.lm_weight != 0.0;
    let mut cx = Ctx::new(m, if use_x { xlm } else { None }, o);
    struct Off {
        ep: Vec<f32>,
        t: usize,
        /// encoder output, kept for the CTC head when ctc_weight != 0
        enc: Option<Vec<f32>>,
        nb: Vec<(u32, f64)>,
    }
    // the offsets are independent until the beam search: with --threads >= 2 they are encoded concurrently, one thread
    // each (single-threaded GEMMs); otherwise one after another with the GEMMs on the thread pool
    let nth = off_threads(o.offsets.len());
    let mut offs: Vec<Off> = crate::pool::par_map(&o.offsets, nth, |&pad| {
        let (enc, t) = if pad == 0 {
            m.encode(&w, o.loops, None)
        } else {
            let mut wp = Vec::with_capacity(pad + w.len());
            wp.resize(pad, 0.0);
            wp.extend_from_slice(&w);
            m.encode(&wp, o.loops, None)
        };
        let ep = r.enc_proj(&enc, t);
        Off { ep, t, enc: if o.ctc_weight != 0.0 { Some(enc) } else { None }, nb: Vec::new() }
    });
    if std::env::var("LCT_MEMDBG").is_ok() {
        eprintln!("memdbg before beam: heap {:.2} MB", crate::prof::heap().0 as f64 / 1048576.0);
    }
    {
        let _p = crate::prof::scope("beam");
        let eps: Vec<&[f32]> = offs.iter().map(|of| of.ep.as_slice()).collect();
        let tl: Vec<usize> = offs.iter().map(|of| of.t).collect();
        let nbs = cx.beams(&eps, &tl);
        for (of, nb) in offs.iter_mut().zip(nbs) {
            of.nb = nb;
        }
    }
    let mut uniq: Vec<u32> = Vec::new();
    for of in &offs {
        for &(n, _) in &of.nb {
            if !uniq.contains(&n) {
                uniq.push(n);
            }
        }
    }
    if uniq.len() == 1 {
        return cx.trie.seq(uniq[0]);
    }
    if std::env::var("LCT_MEMDBG").is_ok() {
        let mb = |b: usize| b as f64 / 1048576.0;
        let sl = |w: usize| cx.slots[w].st.bytes() + cx.slots[w].lp.bytes();
        let ofs: usize = offs.iter().map(|of| (of.ep.capacity() + of.enc.as_ref().map_or(0, |c| c.capacity())) * 4).sum();
        eprintln!("memdbg ilm {:.2} MB xlm {:.2} MB pp {:.2} MB trie nodes {} offs(ep+ctc) {:.2} MB uniq {}", mb(sl(ILM)), mb(sl(XLM)), mb(cx.pp.bytes()), cx.trie.parent.len(), mb(ofs), uniq.len());
    }
    let _p = crate::prof::scope("rescore");
    // CTC columns: the candidates' tokens + blank
    let mut col = vec![NONE; v1];
    let mut nc = 0usize;
    col[v] = 0;
    nc += 1;
    for &c in &uniq {
        let mut n = c;
        while n != 0 {
            let k = cx.trie.tok[n as usize] as usize;
            if col[k] == NONE {
                col[k] = nc as u32;
                nc += 1;
            }
            n = cx.trie.parent[n as usize];
        }
    }
    let prep = cx.prep_rescore(&uniq);
    let scs: Vec<Vec<f64>> = {
        let cx = &cx;
        crate::pool::par_map(&offs, nth, |of: &Off| {
            let lp = of.enc.as_ref().map(|e| ctc_columns(m, e, of.t, &col, nc));
            let cc = lp.as_ref().map(|lp| CtcCols { lp, col: &col, nc });
            cx.score_offset(&prep, &of.ep, of.t, cc.as_ref(), &uniq)
        })
    };
    drop(prep);
    let mut tot = vec![0f64; uniq.len()];
    let n_off = o.offsets.len() as f64;
    for sc in &scs {
        for i in 0..uniq.len() {
            tot[i] += sc[i] / n_off;
        }
    }
    if use_x {
        let mut pre: Vec<u32> = Vec::new();
        for &c in &uniq {
            let mut n = c;
            loop {
                let p = if n == 0 { NONE } else { cx.trie.parent[n as usize] };
                if p == NONE {
                    break;
                }
                if !pre.contains(&p) {
                    pre.push(p);
                }
                n = p;
            }
        }
        cx.ensure_lp(XLM, &pre);
        for (i, &c) in uniq.iter().enumerate() {
            let seq = cx.trie.seq(c);
            let mut s = 0f32;
            let mut n = 0u32;
            for &tk in &seq {
                s += cx.lm_lp(XLM, n)[tk];
                n = cx.trie.child(n, tk as u32);
            }
            tot[i] += o.lm_weight * s as f64;
        }
    }
    if o.ins_bonus != 0.0 {
        for (i, &c) in uniq.iter().enumerate() {
            tot[i] += o.ins_bonus * cx.trie.depth[c as usize] as f64;
        }
    }
    let mut best = 0;
    for i in 1..uniq.len() {
        if tot[i] > tot[best] {
            best = i;
        }
    }
    cx.trie.seq(uniq[best])
}

/// Greedy RNN-T with the built-in LM of a factorized transducer (model.rnnt_greedy, B = 1).
pub fn greedy_ilm(m: &Model, enc: &[f32], t: usize, max_sym: usize, blank_bias: f32) -> Vec<usize> {
    let r = m.rnnt.as_ref().expect("RNN-T model");
    let ep = r.enc_proj(enc, t);
    let o = LmOpts { blank_bias, ..LmOpts::tr() };
    let mut cx = Ctx::new(m, None, &o);
    let v = m.cfg.vocab_size;
    let (mut h, mut lg) = (Vec::new(), Vec::new());
    let mut node = 0u32;
    for ti in 0..t {
        for _ in 0..max_sym {
            cx.ensure_lp(ILM, &[node]);
            cx.ensure_pp(&[node]);
            let jd = r.joint_dim();
            cx.joint_rows(&[(&ep[ti * jd..(ti + 1) * jd], node)], &mut h, &mut lg);
            let k = crate::ops::argmax(&lg[..v + 1]);
            if k == v {
                break;
            }
            node = cx.trie.child(node, k as u32);
        }
    }
    cx.trie.seq(node)
}
