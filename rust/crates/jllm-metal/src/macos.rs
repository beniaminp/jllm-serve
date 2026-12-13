//! `MetalDevice`: the Objective-C shim `src/main/native/jllm_metal.m` compiled into the crate by `build.rs`.
//!
//! **UNVERIFIED.** This file is `#[cfg(target_os = "macos")]` and was written on a Linux machine without the Apple
//! toolchain: it has never been compiled or run (`cargo check --target aarch64-apple-darwin` needs that target, and
//! `build.rs` needs clang with the Metal and Foundation frameworks to link). It mirrors `EmuDevice` call for call, and
//! the extern declarations below are the prototypes of the `.m` file, so the first macOS build is where it gets checked
//! (`scripts/mac-validate.sh` has the Java-side equivalent).

use crate::device::{BufHandle, GpuDevice, JMCmd, MetalError, Result};
use std::ffi::{CStr, CString, c_char, c_int, c_void};

unsafe extern "C" {
    fn jm_create(source: *const c_char, err: *mut c_char, errlen: c_int) -> *mut c_void;
    fn jm_destroy(ctx: *mut c_void);
    fn jm_device_name(ctx: *mut c_void, out: *mut c_char, len: c_int) -> c_int;
    fn jm_recommended_working_set(ctx: *mut c_void) -> u64;
    fn jm_thermal_state(ctx: *mut c_void) -> c_int;
    fn jm_device_max_tg_mem(ctx: *mut c_void) -> u64;
    fn jm_pipeline(ctx: *mut c_void, name: *const c_char, err: *mut c_char, errlen: c_int) -> c_int;
    fn jm_pipeline_max_threads(ctx: *mut c_void, pipeline: c_int) -> c_int;
    fn jm_buffer_new(ctx: *mut c_void, len: u64, zero: c_int) -> *mut c_void;
    fn jm_buffer_wrap(ctx: *mut c_void, ptr: *mut c_void, len: u64) -> *mut c_void;
    fn jm_buffer_contents(buf: *mut c_void) -> *mut c_void;
    fn jm_buffer_release(buf: *mut c_void);
    fn jm_set_concurrent(ctx: *mut c_void, mode: c_int) -> c_int;
    fn jm_set_group(ctx: *mut c_void, id: c_int);
    fn jm_barriers(ctx: *mut c_void) -> i64;
    fn jm_begin(ctx: *mut c_void);
    #[allow(clippy::too_many_arguments)]
    fn jm_dispatch(
        ctx: *mut c_void,
        pipeline: c_int,
        bufs: *mut *mut c_void,
        offsets: *const u64,
        nbuf: c_int,
        params: *const c_void,
        plen: c_int,
        tgmem: c_int,
        gx: c_int,
        gy: c_int,
        gz: c_int,
        tx: c_int,
        ty: c_int,
        tz: c_int,
    );
    fn jm_run(ctx: *mut c_void, cmds: *const JMCmd, n: c_int);
    fn jm_commit(ctx: *mut c_void);
    fn jm_abort(ctx: *mut c_void);
    fn jm_wait_pending(ctx: *mut c_void, keep: c_int, err: *mut c_char, errlen: c_int) -> c_int;
    fn jm_commit_wait(ctx: *mut c_void, err: *mut c_char, errlen: c_int) -> c_int;
}

const ERR_LEN: usize = 4096;

/// The real GPU. One context = one device, one command queue and the compiled kernel library.
pub struct MetalDevice {
    ctx: *mut c_void,
}

// SAFETY: used from one thread at a time, like the Java `Metal` (one per backend, not shared).
unsafe impl Send for MetalDevice {}

fn c_str(buf: &[c_char]) -> String {
    // SAFETY: set_err NUL-terminates; the buffer was zero-initialised.
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

impl MetalDevice {
    /// Compiles `source` (the `.metal` text with its `#define` prefix) for the system's default GPU.
    pub fn new(source: &str) -> Result<MetalDevice> {
        let src = CString::new(source).map_err(|_| MetalError::Usage("shader source contains a NUL byte".into()))?;
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let ctx = unsafe { jm_create(src.as_ptr(), err.as_mut_ptr(), ERR_LEN as c_int) };
        if ctx.is_null() {
            return Err(MetalError::Init(c_str(&err)));
        }
        Ok(MetalDevice { ctx })
    }
}

impl Drop for MetalDevice {
    fn drop(&mut self) {
        // SAFETY: ctx came from jm_create, destroyed once.
        unsafe { jm_destroy(self.ctx) }
    }
}

impl GpuDevice for MetalDevice {
    fn kind(&self) -> &'static str {
        "metal"
    }

    fn device_name(&self) -> String {
        let mut out = vec![0 as c_char; ERR_LEN];
        // SAFETY: out has ERR_LEN bytes.
        unsafe { jm_device_name(self.ctx, out.as_mut_ptr(), ERR_LEN as c_int) };
        c_str(&out)
    }

    fn recommended_working_set(&self) -> u64 {
        // SAFETY: ctx is live.
        unsafe { jm_recommended_working_set(self.ctx) }
    }

    fn thermal_state(&self) -> Option<i32> {
        // SAFETY: ctx is live.
        Some(unsafe { jm_thermal_state(self.ctx) })
    }

    fn max_threadgroup_memory(&self) -> u64 {
        // SAFETY: ctx is live.
        unsafe { jm_device_max_tg_mem(self.ctx) }
    }

    fn pipeline(&self, name: &str) -> Result<u32> {
        let cname = CString::new(name).map_err(|_| MetalError::Usage(format!("kernel name {name:?} has a NUL")))?;
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let idx = unsafe { jm_pipeline(self.ctx, cname.as_ptr(), err.as_mut_ptr(), ERR_LEN as c_int) };
        if idx < 0 {
            return Err(MetalError::Pipeline { name: name.to_string(), message: c_str(&err) });
        }
        Ok(idx as u32)
    }

    fn pipeline_max_threads(&self, pipeline: u32) -> u32 {
        // SAFETY: ctx is live.
        unsafe { jm_pipeline_max_threads(self.ctx, pipeline as c_int) as u32 }
    }

    fn buffer_new(&self, len: u64, zero: bool) -> Option<BufHandle> {
        // SAFETY: ctx is live.
        let h = unsafe { jm_buffer_new(self.ctx, len, zero as c_int) };
        (!h.is_null()).then_some(BufHandle(h))
    }

    unsafe fn buffer_wrap(&self, ptr: *mut u8, len: u64) -> Option<BufHandle> {
        // SAFETY: caller contract (page aligned memory outliving the buffer).
        let h = unsafe { jm_buffer_wrap(self.ctx, ptr.cast(), len) };
        (!h.is_null()).then_some(BufHandle(h))
    }

    fn buffer_contents(&self, buf: BufHandle) -> *mut u8 {
        // SAFETY: buf is a live handle of this device.
        unsafe { jm_buffer_contents(buf.0).cast() }
    }

    fn buffer_release(&self, buf: BufHandle) {
        // SAFETY: released once.
        unsafe { jm_buffer_release(buf.0) }
    }

    fn begin(&self) {
        // SAFETY: ctx is live.
        unsafe { jm_begin(self.ctx) }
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
        let mut handles: [*mut c_void; JMCmd::MAX_BUFS] = [std::ptr::null_mut(); JMCmd::MAX_BUFS];
        for (i, b) in bufs.iter().enumerate() {
            handles[i] = b.0;
        }
        let p = if params.is_empty() { std::ptr::null() } else { params.as_ptr().cast() };
        // SAFETY: caller contract; the arrays outlive the call.
        unsafe {
            jm_dispatch(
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
        unsafe { jm_abort(self.ctx) }
    }

    fn commit(&self) {
        // SAFETY: ctx is live.
        unsafe { jm_commit(self.ctx) }
    }

    fn can_wait_pending(&self) -> bool {
        true
    }

    fn wait_pending(&self, keep: i32) -> Result<()> {
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let rc = unsafe { jm_wait_pending(self.ctx, keep, err.as_mut_ptr(), ERR_LEN as c_int) };
        if rc != 0 { Err(MetalError::CommandBuffer(c_str(&err))) } else { Ok(()) }
    }

    fn commit_and_wait(&self) -> Result<()> {
        let mut err = vec![0 as c_char; ERR_LEN];
        // SAFETY: arguments outlive the call.
        let rc = unsafe { jm_commit_wait(self.ctx, err.as_mut_ptr(), ERR_LEN as c_int) };
        if rc != 0 { Err(MetalError::CommandBuffer(c_str(&err))) } else { Ok(()) }
    }

    fn can_run(&self) -> bool {
        true
    }

    unsafe fn run(&self, cmds: &[JMCmd]) {
        // SAFETY: caller contract.
        unsafe { jm_run(self.ctx, cmds.as_ptr(), cmds.len() as c_int) }
    }

    fn can_run_concurrent(&self) -> bool {
        true
    }

    fn set_concurrent(&self, mode: i32) -> Result<i32> {
        // SAFETY: ctx is live.
        Ok(unsafe { jm_set_concurrent(self.ctx, mode) })
    }

    fn set_group(&self, id: i32) {
        // SAFETY: ctx is live.
        unsafe { jm_set_group(self.ctx, id) }
    }

    fn barriers(&self) -> i64 {
        // SAFETY: ctx is live.
        unsafe { jm_barriers(self.ctx) }
    }
}
