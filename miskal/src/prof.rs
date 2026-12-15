//! Tiny per-stage wall-clock profiler (enabled with LCT_PROF=1; prints to stderr at exit of `report`).
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Heap counter (the `lct` binary installs it as its global allocator): live bytes and the high-water mark since the last mark.
pub struct CountingAlloc;
static CUR: AtomicUsize = AtomicUsize::new(0);
static HWM: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            let c = CUR.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            HWM.fetch_max(c, Ordering::Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            let c = CUR.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            HWM.fetch_max(c, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        CUR.fetch_sub(l.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p, l, n);
        if !q.is_null() {
            if n >= l.size() {
                let c = CUR.fetch_add(n - l.size(), Ordering::Relaxed) + n - l.size();
                HWM.fetch_max(c, Ordering::Relaxed);
            } else {
                CUR.fetch_sub(l.size() - n, Ordering::Relaxed);
            }
        }
        q
    }
}
/// (live heap bytes, heap high-water mark since process start or the last `heap_mark`)
pub fn heap() -> (usize, usize) {
    (CUR.load(Ordering::Relaxed), HWM.load(Ordering::Relaxed))
}
/// restart the high-water mark at the current live size; returns the previous mark
pub fn heap_mark() -> usize {
    HWM.swap(CUR.load(Ordering::Relaxed), Ordering::Relaxed)
}

static ON: OnceLock<bool> = OnceLock::new();
thread_local! {
    static T: RefCell<Vec<(&'static str, f64, u64, usize)>> = const { RefCell::new(Vec::new()) };
}

pub fn on() -> bool {
    *ON.get_or_init(|| std::env::var("LCT_PROF").map(|v| v == "1").unwrap_or(false))
}

pub struct Scope(&'static str, Option<Instant>, usize);

pub fn scope(name: &'static str) -> Scope {
    if on() {
        // nested marks: remember the outer high-water mark, track this scope's own, merge back on drop
        Scope(name, Some(Instant::now()), heap_mark())
    } else {
        Scope(name, None, 0)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(t0) = self.1 {
            let dt = t0.elapsed().as_secs_f64();
            let inner = HWM.load(Ordering::Relaxed);
            HWM.fetch_max(self.2, Ordering::Relaxed);
            T.with(|t| {
                let mut t = t.borrow_mut();
                if let Some(e) = t.iter_mut().find(|e| e.0 == self.0) {
                    e.1 += dt;
                    e.2 += 1;
                    e.3 = e.3.max(inner);
                } else {
                    t.push((self.0, dt, 1, inner));
                }
            });
        }
    }
}

pub fn report() {
    if !on() {
        return;
    }
    T.with(|t| {
        let t = t.borrow();
        let tot: f64 = t.iter().filter(|e| !e.0.starts_with('.')).map(|e| e.1).sum();
        let mut v: Vec<_> = t.iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for (n, s, c, h) in v {
            eprintln!("prof {n:18} {:8.3} s {:6.1}% {c:8} calls   heap peak {:6.2} MB", s, 100.0 * s / tot.max(1e-12), *h as f64 / 1e6);
        }
    });
}
