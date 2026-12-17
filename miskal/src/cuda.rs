//! Optional Linux CUDA backend. All CUDA resources belong to one model. Offset
//! workers serialize access to its cuBLAS handle and reusable staging buffers.
use libloading::Library;
use std::sync::{Arc, Mutex};
type Status = i32;
type Ptr = *mut std::ffi::c_void;
type Gemm = unsafe extern "C" fn(
    Ptr,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const f32,
    Ptr,
    i32,
    Ptr,
    i32,
    *const f32,
    Ptr,
    i32,
) -> Status;
struct Context {
    error: Option<String>,
    device: i32,
    handle: Ptr,
    weights: Vec<Ptr>,
    x: Ptr,
    y: Ptr,
    nx: usize,
    ny: usize,
    get: unsafe extern "C" fn(*mut i32) -> Status,
    set: unsafe extern "C" fn(i32) -> Status,
    malloc: unsafe extern "C" fn(*mut Ptr, usize) -> Status,
    free: unsafe extern "C" fn(Ptr) -> Status,
    copy: unsafe extern "C" fn(Ptr, Ptr, usize, i32) -> Status,
    destroy: unsafe extern "C" fn(Ptr) -> Status,
    gemm: Gemm,
    _blas: Library,
    _rt: Library,
}
// Pointers are device allocations and a handle, used exclusively under the
// mutex. Select the owning device on each worker before touching either.
unsafe impl Send for Context {}
fn check(s: Status) -> Result<(), String> {
    if s == 0 {
        Ok(())
    } else {
        Err(format!("CUDA/cuBLAS error {s}"))
    }
}
// Do not change the caller's active device, including on error paths.
struct DeviceGuard {
    previous: i32,
    set: unsafe extern "C" fn(i32) -> Status,
}
impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if self.previous >= 0 {
            unsafe {
                (self.set)(self.previous);
            }
        }
    }
}
impl Context {
    fn select(&self) -> Result<DeviceGuard, String> {
        let mut previous = -1;
        unsafe {
            check((self.get)(&mut previous))?;
            if previous != self.device {
                check((self.set)(self.device))?;
            } else {
                previous = -1;
            }
        }
        Ok(DeviceGuard {
            previous,
            set: self.set,
        })
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let Ok(_guard) = self.select() else { return };
            for p in self.weights.iter().copied().chain([self.x, self.y]) {
                if !p.is_null() {
                    (self.free)(p);
                }
            }
            if !self.handle.is_null() {
                (self.destroy)(self.handle);
            }
        }
    }
}
impl Context {
    unsafe fn new(device: i32) -> Result<Self, String> {
        let (rt, blas) = [13, 12]
            .into_iter()
            .find_map(|v| {
                Some((
                    Library::new(format!("libcudart.so.{v}")).ok()?,
                    Library::new(format!("libcublas.so.{v}")).ok()?,
                ))
            })
            .ok_or("Miskal needs libcudart and libcublas from CUDA 12 or 13 on the library path")?;
        macro_rules! sym {
            ($lib:expr,$name:literal) => {
                *$lib.get($name).map_err(|e| e.to_string())?
            };
        }
        let create: unsafe extern "C" fn(*mut Ptr) -> Status = sym!(blas, b"cublasCreate_v2");
        let mut c = Self {
            error: None,
            device,
            handle: std::ptr::null_mut(),
            weights: vec![],
            x: std::ptr::null_mut(),
            y: std::ptr::null_mut(),
            nx: 0,
            ny: 0,
            get: sym!(rt, b"cudaGetDevice"),
            set: sym!(rt, b"cudaSetDevice"),
            malloc: sym!(rt, b"cudaMalloc"),
            free: sym!(rt, b"cudaFree"),
            copy: sym!(rt, b"cudaMemcpy"),
            destroy: sym!(blas, b"cublasDestroy_v2"),
            gemm: sym!(blas, b"cublasSgemm_v2"),
            _blas: blas,
            _rt: rt,
        };
        let _guard = c.select()?;
        check(create(&mut c.handle))?;
        Ok(c)
    }
    unsafe fn run(
        &mut self,
        id: usize,
        x: &[f32],
        y: &mut [f32],
        n: i32,
        k: i32,
        t: i32,
    ) -> Result<(), String> {
        let _guard = self.select()?;
        let xb = std::mem::size_of_val(x);
        let yb = std::mem::size_of_val(y);
        for (ptr, cap, size) in [
            (&mut self.x, &mut self.nx, xb),
            (&mut self.y, &mut self.ny, yb),
        ] {
            if size > *cap {
                if !ptr.is_null() {
                    check((self.free)(*ptr))?;
                }
                *cap = 0;
                *ptr = std::ptr::null_mut();
                check((self.malloc)(ptr, size))?;
                *cap = size;
            }
        }
        check((self.copy)(self.x, x.as_ptr() as Ptr, xb, 1))?;
        // Row-major X W^T as a column-major W^T X.
        check((self.gemm)(
            self.handle,
            1,
            0,
            n,
            t,
            k,
            &1.,
            self.weights[id],
            k,
            self.x,
            k,
            &0.,
            self.y,
            n,
        ))?;
        check((self.copy)(y.as_mut_ptr() as Ptr, self.y, yb, 2))
    }
}
pub struct Layer {
    ctx: Arc<Mutex<Context>>,
    id: usize,
}
impl Layer {
    pub fn fail(&self, err: String) {
        self.ctx.lock().unwrap().error = Some(err);
    }
    pub fn error(&self) -> Option<String> {
        self.ctx.lock().unwrap().error.clone()
    }
    pub fn forward(
        &self,
        x: &[f32],
        y: &mut [f32],
        n: usize,
        k: usize,
        t: usize,
    ) -> Result<(), String> {
        let mut c = self.ctx.lock().unwrap();
        unsafe {
            c.run(
                self.id,
                &x[..t * k],
                &mut y[..t * n],
                n as i32,
                k as i32,
                t as i32,
            )
        }
    }
}
pub fn enable(model: &mut crate::model::Model, device: i32) -> Result<(), String> {
    let ctx = Arc::new(Mutex::new(unsafe { Context::new(device)? }));
    let mut c = ctx.lock().unwrap();
    let _guard = c.select()?;
    for l in model.linears_mut() {
        if l.n.min(l.k) < 32 {
            continue;
        }
        let mut w = vec![0.; l.n * l.k];
        for (i, row) in w.chunks_exact_mut(l.k).enumerate() {
            l.row(i, row);
        }
        let mut ptr = std::ptr::null_mut();
        let id = c.weights.len();
        unsafe {
            check((c.malloc)(&mut ptr, w.len() * 4))?;
            c.weights.push(ptr);
            check((c.copy)(ptr, w.as_ptr() as Ptr, w.len() * 4, 1))?;
        }
        l.gpu = Some(Layer {
            ctx: ctx.clone(),
            id,
        });
    }
    Ok(())
}
