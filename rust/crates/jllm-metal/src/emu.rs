//! `EmuDevice`: the CPU emulator of the Metal kernels, loaded with `libloading`.
//!
//! The library is `libjllm_metal_emu.so` (`.dylib` on macOS), built by `scripts/build-metal-emu.sh` from
//! `scripts/metal-emu/runtime.cpp` + the transpiled `.metal` sources; it exports the same `jm_*` functions as the
//! Objective-C shim ([docs/18](../../../docs/18-metal-emulator.md)). Buffers are plain host memory and every dispatch
//! runs to completion inside the call, so `commit` / `wait` are no-ops there.
//!
//! The emulator keeps process-global state (its fiber scheduler), so **two threads must not dispatch at once**, not even
//! through different `EmuDevice`s; the tests serialise on [`emu_lock`].

use crate::device::{BufHandle, GpuDevice, JMCmd, MetalError, Result};
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

type CreateFn = unsafe extern "C" fn(*const c_char, *mut c_char, c_int) -> *mut c_void;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type NameFn = unsafe extern "C" fn(*mut c_void, *mut c_char, c_int) -> c_int;
type U64CtxFn = unsafe extern "C" fn(*mut c_void) -> u64;
type IntCtxFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type PipelineFn = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_char, c_int) -> c_int;
type PipelineThreadsFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type BufferNewFn = unsafe extern "C" fn(*mut c_void, u64, c_int) -> *mut c_void;
type BufferWrapFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u64) -> *mut c_void;
type BufferContentsFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type BufferReleaseFn = unsafe extern "C" fn(*mut c_void);
type VoidCtxFn = unsafe extern "C" fn(*mut c_void);
type DispatchFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *mut *mut c_void,
    *const u64,
    c_int,
    *const c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
);
type WaitPendingFn = unsafe extern "C" fn(*mut c_void, c_int, *mut c_char, c_int) -> c_int;
type CommitWaitFn = unsafe extern "C" fn(*mut c_void, *mut c_char, c_int) -> c_int;
type RunFn = unsafe extern "C" fn(*mut c_void, *const JMCmd, c_int);
type SetConcurrentFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type SetGroupFn = unsafe extern "C" fn(*mut c_void, c_int);
type BarriersFn = unsafe extern "C" fn(*mut c_void) -> i64;

const ERR_LEN: usize = 4096;

static EMU_LOCK: Mutex<()> = Mutex::new(());

/// Serialises use of the emulator across threads (see the module docs). Hold the guard while a test drives a device.
pub fn emu_lock() -> MutexGuard<'static, ()> {
    EMU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where the emulator library is looked for: `JLLM_METAL_EMU_LIB`, then `rust/fixtures/cache/metal-emu/`
/// (relative to this crate, to the working directory and to the repository root), then `target/native/` of the Java
/// project's own build script. `None` when it is not built (`scripts/build-metal-emu.sh`).
pub fn find_emulator_library() -> Option<PathBuf> {
    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let file = format!("libjllm_metal_emu.{ext}");
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("JLLM_METAL_EMU_LIB")
        && !p.trim().is_empty() {
            candidates.push(PathBuf::from(p));
        }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest.join("../../fixtures/cache/metal-emu").join(&file));
    candidates.push(PathBuf::from("fixtures/cache/metal-emu").join(&file));
    candidates.push(PathBuf::from("rust/fixtures/cache/metal-emu").join(&file));
    candidates.push(manifest.join("../../../target/native").join(&file));
    candidates.into_iter().find(|c| c.is_file()).map(|c| c.canonicalize().unwrap_or(c))
}

/// The emulator behind the `jm_*` C API. Optional symbols (`jm_run`, the concurrent encoder, `jm_wait_pending`,
/// `jm_thermal_state`) are `None` with a library built before they existed, as in `Metal.java`.
pub struct EmuDevice {
    // the fn pointers below are only valid while `_lib` is loaded
    _lib: Library,
    ctx: *mut c_void,
    destroy: DestroyFn,
    device_name: NameFn,
    working_set: U64CtxFn,
    max_tg_mem: U64CtxFn,
    pipeline: PipelineFn,
    pipeline_max_threads: PipelineThreadsFn,
    buffer_new: BufferNewFn,
    buffer_wrap: BufferWrapFn,
    buffer_contents: BufferContentsFn,
    buffer_release: BufferReleaseFn,
    begin: VoidCtxFn,
    dispatch: DispatchFn,
    abort: VoidCtxFn,
    commit: VoidCtxFn,
    commit_wait: CommitWaitFn,
    thermal: Option<IntCtxFn>,
    run: Option<RunFn>,
    set_concurrent: Option<SetConcurrentFn>,
    set_group: Option<SetGroupFn>,
    barriers: Option<BarriersFn>,
    wait_pending: Option<WaitPendingFn>,
}

// SAFETY: the context pointer and function pointers are used from one thread at a time (the owner of the `Metal`);
// the emulator's global state is protected by `emu_lock` in the tests and by single-threaded use in the engine.
unsafe impl Send for EmuDevice {}

macro_rules! sym {
    ($lib:expr, $name:literal, $ty:ty) => {
        // SAFETY: the symbol has the C signature of the `$ty` alias (jllm_metal.m / runtime.cpp).
        *unsafe { $lib.get::<$ty>(concat!($name, "\0").as_bytes()) }
            .map_err(|e| MetalError::Unavailable(format!("{}: missing {}: {e}", $name, $name)))?
    };
}

macro_rules! opt_sym {
    ($lib:expr, $name:literal, $ty:ty) => {
        // SAFETY: as above; an absent symbol is `None`.
        unsafe { $lib.get::<$ty>(concat!($name, "\0").as_bytes()) }.ok().map(|s| *s)
    };
}

impl EmuDevice {
    /// Loads the library at `path` and creates a context. `source` is accepted for symmetry with the real shim, which
    /// compiles it; the emulator's kernels were transpiled from the `.metal` files at build time and it ignores it.
    pub fn load(path: &Path, source: &str) -> Result<EmuDevice> {
        // SAFETY: loading the emulator runs its static constructors (kernel registration); it has no other effects.
        let lib = unsafe { Library::new(path) }
            .map_err(|e| MetalError::Unavailable(format!("cannot load {}: {e}", path.display())))?;
        let create: CreateFn = sym!(lib, "jm_create", CreateFn);
        let destroy: DestroyFn = sym!(lib, "jm_destroy", DestroyFn);
        let device_name: NameFn = sym!(lib, "jm_device_name", NameFn);
        let working_set: U64CtxFn = sym!(lib, "jm_recommended_working_set", U64CtxFn);
        let max_tg_mem: U64CtxFn = sym!(lib, "jm_device_max_tg_mem", U64CtxFn);
        let pipeline: PipelineFn = sym!(lib, "jm_pipeline", PipelineFn);
        let pipeline_max_threads: PipelineThreadsFn = sym!(lib, "jm_pipeline_max_threads", PipelineThreadsFn);
        let buffer_new: BufferNewFn = sym!(lib, "jm_buffer_new", BufferNewFn);
        let buffer_wrap: BufferWrapFn = sym!(lib, "jm_buffer_wrap", BufferWrapFn);
        let buffer_contents: BufferContentsFn = sym!(lib, "jm_buffer_contents", BufferContentsFn);
        let buffer_release: BufferReleaseFn = sym!(lib, "jm_buffer_release", BufferReleaseFn);
        let begin: VoidCtxFn = sym!(lib, "jm_begin", VoidCtxFn);
        let dispatch: DispatchFn = sym!(lib, "jm_dispatch", DispatchFn);
        let abort: VoidCtxFn = sym!(lib, "jm_abort", VoidCtxFn);
        let commit: VoidCtxFn = sym!(lib, "jm_commit", VoidCtxFn);
        let commit_wait: CommitWaitFn = sym!(lib, "jm_commit_wait", CommitWaitFn);
        let thermal = opt_sym!(lib, "jm_thermal_state", IntCtxFn);
        let run = opt_sym!(lib, "jm_run", RunFn);
        let set_concurrent = opt_sym!(lib, "jm_set_concurrent", SetConcurrentFn);
        let set_group = opt_sym!(lib, "jm_set_group", SetGroupFn);
        let barriers = opt_sym!(lib, "jm_barriers", BarriersFn);
        let wait_pending = opt_sym!(lib, "jm_wait_pending", WaitPendingFn);

        let src = CString::new(source).map_err(|_| MetalError::Usage("shader source contains a NUL byte".into()))?;
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: `src` and `err` outlive the call; `err` has ERR_LEN bytes.
        let ctx = unsafe { create(src.as_ptr(), err.as_mut_ptr(), ERR_LEN as c_int) };
        if ctx.is_null() {
            return Err(MetalError::Init(c_str(&err)));
        }
        Ok(EmuDevice {
            _lib: lib,
            ctx,
            destroy,
            device_name,
            working_set,
            max_tg_mem,
            pipeline,
            pipeline_max_threads,
            buffer_new,
            buffer_wrap,
            buffer_contents,
            buffer_release,
            begin,
            dispatch,
            abort,
            commit,
            commit_wait,
            thermal,
            run,
            set_concurrent,
            set_group,
            barriers,
            wait_pending,
        })
    }

    /// `load` from [`find_emulator_library`]; an error that names how to build it when it is not found.
    pub fn open(source: &str) -> Result<EmuDevice> {
        let path = find_emulator_library().ok_or_else(|| {
            MetalError::Unavailable(
                "libjllm_metal_emu not found: run scripts/build-metal-emu.sh and copy target/native/libjllm_metal_emu.so \
                 to rust/fixtures/cache/metal-emu/, or set JLLM_METAL_EMU_LIB"
                    .into(),
            )
        })?;
        EmuDevice::load(&path, source)
    }
}

fn c_str(buf: &[c_char]) -> String {
    // SAFETY: the shim NUL-terminates what it writes (set_err); the buffer was zero-initialised.
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

impl Drop for EmuDevice {
    fn drop(&mut self) {
        // SAFETY: ctx came from jm_create and is destroyed once.
        unsafe { (self.destroy)(self.ctx) }
    }
}

impl GpuDevice for EmuDevice {
    fn kind(&self) -> &'static str {
        "emulator"
    }

    fn device_name(&self) -> String {
        let mut out = vec![0 as c_char; ERR_LEN];
        // SAFETY: out has ERR_LEN bytes.
        unsafe { (self.device_name)(self.ctx, out.as_mut_ptr(), ERR_LEN as c_int) };
        c_str(&out)
    }

    fn recommended_working_set(&self) -> u64 {
        // SAFETY: ctx is live.
        unsafe { (self.working_set)(self.ctx) }
    }

    fn thermal_state(&self) -> Option<i32> {
        // SAFETY: ctx is live.
        self.thermal.map(|f| unsafe { f(self.ctx) })
    }

    fn max_threadgroup_memory(&self) -> u64 {
        // SAFETY: ctx is live.
        unsafe { (self.max_tg_mem)(self.ctx) }
    }

    fn pipeline(&self, name: &str) -> Result<u32> {
        let cname = CString::new(name).map_err(|_| MetalError::Usage(format!("kernel name {name:?} has a NUL")))?;
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let idx = unsafe { (self.pipeline)(self.ctx, cname.as_ptr(), err.as_mut_ptr(), ERR_LEN as c_int) };
        if idx < 0 {
            return Err(MetalError::Pipeline { name: name.to_string(), message: c_str(&err) });
        }
        Ok(idx as u32)
    }

    fn pipeline_max_threads(&self, pipeline: u32) -> u32 {
        // SAFETY: ctx is live.
        unsafe { (self.pipeline_max_threads)(self.ctx, pipeline as c_int) as u32 }
    }

    fn buffer_new(&self, len: u64, zero: bool) -> Option<BufHandle> {
        // SAFETY: ctx is live.
        let h = unsafe { (self.buffer_new)(self.ctx, len, zero as c_int) };
        (!h.is_null()).then_some(BufHandle(h))
    }

    unsafe fn buffer_wrap(&self, ptr: *mut u8, len: u64) -> Option<BufHandle> {
        // SAFETY: caller contract (see the trait).
        let h = unsafe { (self.buffer_wrap)(self.ctx, ptr.cast(), len) };
        (!h.is_null()).then_some(BufHandle(h))
    }

    fn buffer_contents(&self, buf: BufHandle) -> *mut u8 {
        // SAFETY: buf is a live handle of this device (Metal never hands out others).
        unsafe { (self.buffer_contents)(buf.0).cast() }
    }

    fn buffer_release(&self, buf: BufHandle) {
        // SAFETY: released once (Metal removes it from its set first).
        unsafe { (self.buffer_release)(buf.0) }
    }

    fn begin(&self) {
        // SAFETY: ctx is live.
        unsafe { (self.begin)(self.ctx) }
    }

    unsafe fn dispatch(
        &self,
        pipeline: u32,
        bufs: &[BufHandle],
        offsets: &[u64],
        params: &[u8],
        tgmem: u32,
        grid: [u32; 3],
        threads: [u32; 3],
    ) {
        debug_assert_eq!(bufs.len(), offsets.len());
        let mut handles: [*mut c_void; JMCmd::MAX_BUFS] = [std::ptr::null_mut(); JMCmd::MAX_BUFS];
        for (i, b) in bufs.iter().enumerate() {
            handles[i] = b.0;
        }
        let p = if params.is_empty() { std::ptr::null() } else { params.as_ptr().cast() };
        // SAFETY: caller contract; the arrays outlive the call.
        unsafe {
            (self.dispatch)(
                self.ctx,
                pipeline as c_int,
                handles.as_mut_ptr(),
                offsets.as_ptr(),
                bufs.len() as c_int,
                p,
                params.len() as c_int,
                tgmem as c_int,
                grid[0] as c_int,
                grid[1] as c_int,
                grid[2] as c_int,
                threads[0] as c_int,
                threads[1] as c_int,
                threads[2] as c_int,
            )
        }
    }

    fn abort(&self) {
        // SAFETY: ctx is live.
        unsafe { (self.abort)(self.ctx) }
    }

    fn commit(&self) {
        // SAFETY: ctx is live.
        unsafe { (self.commit)(self.ctx) }
    }

    fn can_wait_pending(&self) -> bool {
        self.wait_pending.is_some()
    }

    fn wait_pending(&self, keep: i32) -> Result<()> {
        let f = self.wait_pending.ok_or(MetalError::Missing("jm_wait_pending"))?;
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let rc = unsafe { f(self.ctx, keep, err.as_mut_ptr(), ERR_LEN as c_int) };
        if rc != 0 { Err(MetalError::CommandBuffer(c_str(&err))) } else { Ok(()) }
    }

    fn commit_and_wait(&self) -> Result<()> {
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let rc = unsafe { (self.commit_wait)(self.ctx, err.as_mut_ptr(), ERR_LEN as c_int) };
        if rc != 0 { Err(MetalError::CommandBuffer(c_str(&err))) } else { Ok(()) }
    }

    fn can_run(&self) -> bool {
        self.run.is_some()
    }

    unsafe fn run(&self, cmds: &[JMCmd]) {
        if let Some(f) = self.run {
            // SAFETY: caller contract; JMCmd matches the library's struct (size asserted at compile time).
            unsafe { f(self.ctx, cmds.as_ptr(), cmds.len() as c_int) }
        }
    }

    fn can_run_concurrent(&self) -> bool {
        self.set_concurrent.is_some() && self.set_group.is_some()
    }

    fn set_concurrent(&self, mode: i32) -> Result<i32> {
        let f = self.set_concurrent.ok_or(MetalError::Missing("concurrent encoder"))?;
        // SAFETY: ctx is live.
        Ok(unsafe { f(self.ctx, mode) })
    }

    fn set_group(&self, id: i32) {
        if let Some(f) = self.set_group {
            // SAFETY: ctx is live.
            unsafe { f(self.ctx, id) }
        }
    }

    fn barriers(&self) -> i64 {
        // SAFETY: ctx is live.
        self.barriers.map_or(0, |f| unsafe { f(self.ctx) })
    }
}
