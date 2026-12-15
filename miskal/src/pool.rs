//! Lightweight persistent spin-then-park thread pool for low-latency intra-utterance parallelism (--threads N > 1).
//! When threads == 1 (default), no worker threads are ever spawned and `parallel_for` runs inline with zero overhead.
use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

struct Job {
    func: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    nth: usize,
}

struct Shared {
    n_workers: usize,
    gen: AtomicUsize,
    done: AtomicUsize,
    parked: AtomicUsize,
    job: AtomicPtr<Job>,
    mu: Mutex<()>,
    cv: Condvar,
}

struct Pool {
    shared: std::sync::Arc<Shared>,
}

static POOL: OnceLock<Mutex<Option<Pool>>> = OnceLock::new();

impl Pool {
    fn new(nth: usize) -> Pool {
        let n_workers = nth.saturating_sub(1);
        let shared = std::sync::Arc::new(Shared {
            n_workers,
            gen: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });
        for tid in 1..nth {
            let sh = shared.clone();
            std::thread::spawn(move || {
                IN_POOL.with(|c| c.set(true));
                let mut seen = 0usize;
                loop {
                    let mut g = sh.gen.load(Ordering::Acquire);
                    if g == seen {
                        for _ in 0..16_000 {
                            std::hint::spin_loop();
                            g = sh.gen.load(Ordering::Acquire);
                            if g != seen {
                                break;
                            }
                        }
                    }
                    if g == seen {
                        sh.parked.fetch_add(1, Ordering::SeqCst);
                        g = sh.gen.load(Ordering::SeqCst);
                        if g == seen {
                            let mut guard = sh.mu.lock().unwrap();
                            loop {
                                g = sh.gen.load(Ordering::SeqCst);
                                if g != seen {
                                    break;
                                }
                                guard = sh.cv.wait(guard).unwrap();
                            }
                        }
                        sh.parked.fetch_sub(1, Ordering::SeqCst);
                    }
                    seen = g;
                    let jp = sh.job.load(Ordering::Acquire);
                    if !jp.is_null() {
                        unsafe {
                            let j = &*jp;
                            if tid < j.nth {
                                (j.func)(j.ctx, tid, j.nth);
                            }
                        }
                    }
                    sh.done.fetch_add(1, Ordering::Release);
                }
            });
        }
        Pool { shared }
    }
}

/// Run `f` with this thread's parallel_for calls inlined (single-threaded GEMMs), for callers that parallelise at a
/// coarser level with their own threads.
pub fn inline<R>(f: impl FnOnce() -> R) -> R {
    let prev = IN_POOL.with(|c| c.replace(true));
    let r = f();
    IN_POOL.with(|c| c.set(prev));
    r
}

/// Map `f` over `items` on up to `nth` scoped threads (work-sharing; each call runs with inlined GEMMs); results in order.
/// nth <= 1 runs everything on the calling thread.
pub fn par_map<T: Sync, R: Send>(items: &[T], nth: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    if nth <= 1 || n <= 1 {
        return items.iter().map(&f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nth.min(n))
            .map(|_| {
                sc.spawn(|| {
                    inline(|| {
                        let mut v = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            v.push((i, f(&items[i])));
                        }
                        v
                    })
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    out.sort_by_key(|e| e.0);
    out.into_iter().map(|e| e.1).collect()
}

#[inline]
pub fn active_threads(wanted: usize) -> usize {
    if wanted <= 1 || IN_POOL.with(|c| c.get()) {
        1
    } else {
        wanted
    }
}

/// Run `f(tid, nth)` across `nth` threads (`0..nth`). If `nth <= 1` or already inside a pool worker, runs inline.
pub fn parallel_for<F: Fn(usize, usize) + Sync>(nth: usize, f: F) {
    if nth <= 1 || IN_POOL.with(|c| c.get()) {
        f(0, 1);
        return;
    }
    let cell = POOL.get_or_init(|| Mutex::new(None));
    let mut slot = cell.lock().unwrap();
    let need_workers = nth - 1;
    let pool = match slot.as_ref() {
        Some(p) if p.shared.n_workers >= need_workers => p,
        _ => {
            *slot = Some(Pool::new(nth));
            slot.as_ref().unwrap()
        }
    };
    let sh = &pool.shared;
    let total_workers = sh.n_workers;
    unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, nth: usize) {
        let f = &*(ctx as *const F);
        f(tid, nth);
    }
    let mut job = Job {
        func: trampoline::<F>,
        ctx: &f as *const F as *const (),
        nth,
    };
    sh.done.store(0, Ordering::Relaxed);
    sh.job.store(&mut job as *mut Job, Ordering::Release);
    let next_gen = sh.gen.load(Ordering::Relaxed) + 1;
    sh.gen.store(next_gen, Ordering::SeqCst);
    if sh.parked.load(Ordering::SeqCst) > 0 {
        let _g = sh.mu.lock().unwrap();
        sh.cv.notify_all();
    }
    IN_POOL.with(|c| c.set(true));
    f(0, nth);
    IN_POOL.with(|c| c.set(false));
    while sh.done.load(Ordering::Acquire) < total_workers {
        std::hint::spin_loop();
    }
    sh.job.store(std::ptr::null_mut(), Ordering::Release);
}
