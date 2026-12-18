//! `Metal`: buffers, pipelines, dispatch / run / commit / wait over a [`GpuDevice`].
//!
//! Port of `metal/Metal.java`. Thin and generic, like the Java class: compile shader source, create / wrap buffers,
//! record dispatches, commit and wait. The 22 C calls are the [`GpuDevice`] trait; this struct adds what Java's
//! `Metal` adds on top of the FFM bindings: the pipeline cache, buffer tracking and release, the page-offset carry of
//! [`Metal::wrap_range`], the call counters, and the optional-symbol checks (`canRun`, `canRunConcurrent`, ...).

use crate::device::{BufHandle, GpuDevice, JMCmd, MetalError, Result};
use crate::emu::{EmuDevice, find_emulator_library};
use crate::shader::{self, Shader};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Metal wraps whole pages; Apple Silicon's are 16 KiB (the quant cache's `QTensor.PAGE` is the same number).
pub const PAGE: usize = 16384;

/// A Metal buffer handle plus a CPU view of its (shared) contents.
///
/// `offset` is where the data of interest starts inside the buffer: 0, except for a weight tensor that is a slice of a
/// larger memory-mapped file ([`Metal::wrap_range`]); `MetalKernels` adds it to every binding offset.
///
/// A `Buffer` is a plain copyable token. It is valid until [`Metal::release`] or until its `Metal` is dropped; the CPU
/// accessors below must not be used after that (the Java class has the same rule, enforced there by the segment's
/// arena).
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    handle: BufHandle,
    contents: *mut u8,
    size: u64,
    offset: u64,
}

// SAFETY: a Buffer is an address plus a length; the memory is shared host memory. Using it from another thread is the
// caller's synchronisation problem, exactly as with a Java MemorySegment.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl PartialEq for Buffer {
    fn eq(&self, o: &Buffer) -> bool {
        self.handle == o.handle && self.offset == o.offset
    }
}
impl Eq for Buffer {}

impl Buffer {
    pub fn handle(&self) -> BufHandle {
        self.handle
    }
    /// Bytes of the buffer's CPU view.
    pub fn size(&self) -> u64 {
        self.size
    }
    /// Where the data of interest starts inside the buffer.
    pub fn offset(&self) -> u64 {
        self.offset
    }
    /// The CPU address of the buffer's first byte.
    pub fn contents(&self) -> *mut u8 {
        self.contents
    }

    fn check(&self, byte_off: usize, len: usize) {
        assert!(
            byte_off.checked_add(len).is_some_and(|e| e as u64 <= self.size),
            "buffer access of {len} bytes at {byte_off} outside {} bytes",
            self.size
        );
    }

    /// Copies `data` to the buffer starting at byte `byte_off`.
    pub fn write_bytes(&self, byte_off: usize, data: &[u8]) {
        self.check(byte_off, data.len());
        // SAFETY: bounds checked; the view is live host memory (see the type docs).
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.contents.add(byte_off), data.len()) }
    }

    /// Reads `out.len()` bytes starting at byte `byte_off`.
    pub fn read_bytes(&self, byte_off: usize, out: &mut [u8]) {
        self.check(byte_off, out.len());
        // SAFETY: as above.
        unsafe { std::ptr::copy_nonoverlapping(self.contents.add(byte_off), out.as_mut_ptr(), out.len()) }
    }

    /// Writes f32 values starting at element `index` (4-byte units).
    pub fn write_f32(&self, index: usize, data: &[f32]) {
        self.check(index * 4, data.len() * 4);
        // SAFETY: bounds checked; unaligned-safe copy of plain floats.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.contents.add(index * 4), data.len() * 4) }
    }

    /// Reads `n` f32 values starting at element `index`.
    pub fn read_f32(&self, index: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        self.check(index * 4, n * 4);
        // SAFETY: bounds checked.
        unsafe { std::ptr::copy_nonoverlapping(self.contents.add(index * 4), out.as_mut_ptr().cast::<u8>(), n * 4) }
        out
    }

    /// Writes i32 values starting at element `index`.
    pub fn write_i32(&self, index: usize, data: &[i32]) {
        self.check(index * 4, data.len() * 4);
        // SAFETY: bounds checked.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.contents.add(index * 4), data.len() * 4) }
    }

    /// Reads `n` i32 values starting at element `index`.
    pub fn read_i32(&self, index: usize, n: usize) -> Vec<i32> {
        let mut out = vec![0i32; n];
        self.check(index * 4, n * 4);
        // SAFETY: bounds checked.
        unsafe { std::ptr::copy_nonoverlapping(self.contents.add(index * 4), out.as_mut_ptr().cast::<u8>(), n * 4) }
        out
    }
}

/// How to find the device (Java: `-Djllm.metal.emulator`, `-Djllm.metal.lib` / `JLLM_METAL_LIB`).
#[derive(Clone, Debug, Default)]
pub struct OpenOptions {
    /// `Some(true)` = the CPU emulator, `Some(false)` = the real GPU, `None` = the emulator iff the environment variable
    /// `JLLM_METAL_EMULATOR` is `1` / `true`.
    pub emulator: Option<bool>,
    /// The emulator library; default: `JLLM_METAL_EMU_LIB`, then `rust/fixtures/cache/metal-emu/`. (The real shim is
    /// linked in on macOS, so there is no library path for it, unlike Java's `libjllm_metal.dylib`.)
    pub lib: Option<PathBuf>,
}

impl OpenOptions {
    pub fn emulator() -> OpenOptions {
        OpenOptions { emulator: Some(true), lib: None }
    }

    fn use_emulator(&self) -> bool {
        self.emulator.unwrap_or_else(|| {
            std::env::var("JLLM_METAL_EMULATOR").map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "True")).unwrap_or(false)
        })
    }

    fn emulator_path(&self) -> Option<PathBuf> {
        match &self.lib {
            Some(p) if p.is_file() => Some(p.clone()),
            Some(_) => None,
            None => find_emulator_library(),
        }
    }
}

/// True if this looks like a machine where the Metal backend can work (Java `Metal.available`): macOS, or the emulator
/// selected with its library present.
pub fn available(opts: &OpenOptions) -> bool {
    if opts.use_emulator() {
        opts.emulator_path().is_some()
    } else {
        cfg!(target_os = "macos")
    }
}

fn open_device(opts: &OpenOptions, source: &str) -> Result<Box<dyn GpuDevice>> {
    if opts.use_emulator() {
        let path = opts.emulator_path().ok_or_else(|| {
            MetalError::Unavailable(
                "libjllm_metal_emu not found. Build it with scripts/build-metal-emu.sh and copy it to \
                 rust/fixtures/cache/metal-emu/, or point JLLM_METAL_EMU_LIB at it"
                    .into(),
            )
        })?;
        return Ok(Box::new(EmuDevice::load(&path, source)?));
    }
    #[cfg(target_os = "macos")]
    {
        Ok(Box::new(crate::macos::MetalDevice::new(source)?))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = source;
        Err(MetalError::Unavailable(
            "the Metal GPU needs macOS; set JLLM_METAL_EMULATOR=1 to run the kernels on the CPU emulator".into(),
        ))
    }
}

/// One Metal context: a device, its compiled kernel library, the buffers made through it.
pub struct Metal {
    dev: Box<dyn GpuDevice>,
    buffers: HashSet<BufHandle>,
    pipelines: HashMap<String, u32>,
    /// Bytes of buffers created through this context, shared with [`DeviceLedger`] residents so the live value can be
    /// read without borrowing the context.
    allocated: Arc<AtomicU64>,
    downcalls: u64,
    dispatches: u64,
    /// Identifies the compiled kernel source (MetalTuner caches its decisions per device and source): Java's
    /// `Integer.toHexString(source.hashCode())`, plus `-emu` for the emulator.
    pub source_hash: String,
}

impl Metal {
    /// Compiles `defines + "#line 1\n" + shader` on the device `opts` selects (Java `Metal.create(lib, defines, resource)`).
    pub fn create(opts: &OpenOptions, defines: &str, shader: Shader) -> Result<Metal> {
        Metal::create_from_source(opts, &shader::with_defines(defines, shader.source()))
    }

    /// As `create` with the bundled `kernels.metal` and no defines.
    pub fn create_kernels(opts: &OpenOptions) -> Result<Metal> {
        Metal::create(opts, "", Shader::Kernels)
    }

    /// Compiles `source`, a complete Metal source text (Java `createFromSource`: the audio models' own library).
    pub fn create_from_source(opts: &OpenOptions, source: &str) -> Result<Metal> {
        let dev = open_device(opts, source)?;
        Ok(Metal::with_device(dev, source))
    }

    /// Wraps an already opened device (tests, or a caller that chose the device itself).
    pub fn with_device(dev: Box<dyn GpuDevice>, source: &str) -> Metal {
        let source_hash =
            format!("{:x}{}", shader::java_string_hash(source) as u32, if dev.is_emulator() { "-emu" } else { "" });
        Metal {
            dev,
            buffers: HashSet::new(),
            pipelines: HashMap::new(),
            allocated: Arc::new(AtomicU64::new(0)),
            downcalls: 0,
            dispatches: 0,
            source_hash,
        }
    }

    pub fn is_emulator(&self) -> bool {
        self.dev.is_emulator()
    }

    // ------------------------------------------------------------------ API

    pub fn device_name(&self) -> String {
        self.dev.device_name()
    }

    pub fn recommended_working_set(&self) -> u64 {
        self.dev.recommended_working_set()
    }

    /// The system's thermal state: 0 nominal, 1 fair, 2 serious, 3 critical; -1 when the library cannot tell.
    pub fn thermal_state(&self) -> i32 {
        self.dev.thermal_state().unwrap_or(-1)
    }

    /// Threadgroup memory limit in bytes (static arrays and the dynamic `[[threadgroup(0)]]` argument combined).
    pub fn max_threadgroup_memory(&self) -> u64 {
        self.dev.max_threadgroup_memory()
    }

    /// The pipeline index of kernel `name`, created (compiled for the GPU) on first use and memoized, so callers look
    /// kernels up by name at dispatch time and only the kernels a model actually runs get built.
    pub fn pipeline(&mut self, name: &str) -> Result<u32> {
        if let Some(&p) = self.pipelines.get(name) {
            return Ok(p);
        }
        let idx = self.dev.pipeline(name)?;
        self.pipelines.insert(name.to_string(), idx);
        Ok(idx)
    }

    pub fn max_threads(&self, pipeline: u32) -> u32 {
        self.dev.pipeline_max_threads(pipeline)
    }

    /// New zero-filled shared buffer.
    pub fn new_buffer(&mut self, bytes: u64) -> Result<Buffer> {
        self.new_buffer_zeroed(bytes, true)
    }

    /// Bytes of the buffers [`new_buffer`](Self::new_buffer) has created: KV caches, activations, uploaded norms and
    /// tables (not the wrapped weights).
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated.load(Ordering::Relaxed)
    }

    /// The counter behind [`allocated_bytes`](Self::allocated_bytes), for a `DeviceLedger` resident.
    pub fn allocated_counter(&self) -> Arc<AtomicU64> {
        self.allocated.clone()
    }

    /// New shared buffer. With `zero == false` the contents are left uninitialised, which skips a memset (and the page
    /// commit it implies) for scratch buffers that are always written before they are read.
    pub fn new_buffer_zeroed(&mut self, bytes: u64, zero: bool) -> Result<Buffer> {
        let len = bytes.max(16);
        let h = self.dev.buffer_new(len, zero).ok_or(MetalError::OutOfMemory(bytes))?;
        self.allocated.fetch_add(len, Ordering::Relaxed);
        Ok(self.track(h, bytes))
    }

    /// Wraps caller-owned memory zero-copy. The range must be page aligned (address and size) and must outlive the
    /// buffer; the shim prints the reason to stderr and this errors if Metal refuses.
    ///
    /// # Safety
    /// `ptr .. ptr + len` is valid memory, stays mapped until the buffer is released or `self` dropped, and is not
    /// written through another path while kernels read it.
    pub unsafe fn wrap(&mut self, ptr: *const u8, len: usize) -> Result<Buffer> {
        // SAFETY: caller contract.
        let h = unsafe { self.dev.buffer_wrap(ptr as *mut u8, len as u64) }
            .ok_or(MetalError::Wrap { len: len as u64, addr: ptr as usize })?;
        Ok(self.track(h, len as u64))
    }

    /// Zero-copy view of a slice of larger native memory (a tensor inside a memory-mapped GGUF file) that is not page
    /// aligned: wraps the pages the slice touches and returns a buffer whose [`Buffer::offset`] is the slice's position
    /// in the first of them. The extra bytes before and after the slice belong to the same mapping, so they are valid
    /// memory; the buffer is never written. Page-aligned slices are wrapped as they are.
    ///
    /// # Safety
    /// As [`wrap`](Self::wrap), and the whole pages around the slice must be mapped (they are inside one mmap or one
    /// page-aligned allocation).
    pub unsafe fn wrap_range(&mut self, ptr: *const u8, len: usize) -> Result<Buffer> {
        let addr = ptr as usize;
        let base = addr & !(PAGE - 1);
        let end = (addr + len + PAGE - 1) & !(PAGE - 1);
        if base == addr && end == addr + len {
            // SAFETY: caller contract.
            return unsafe { self.wrap(ptr, len) };
        }
        // SAFETY: caller contract: the pages around the slice are mapped.
        let b = unsafe { self.wrap(base as *const u8, end - base) }?;
        Ok(Buffer { offset: (addr - base) as u64, ..b })
    }

    /// Releases one buffer before drop (a no-copy wrap no longer refers to its memory afterwards).
    pub fn release(&mut self, b: Buffer) {
        if self.buffers.remove(&b.handle) {
            self.dev.buffer_release(b.handle);
        }
    }

    fn track(&mut self, h: BufHandle, size: u64) -> Buffer {
        let contents = self.dev.buffer_contents(h);
        self.buffers.insert(h);
        Buffer { handle: h, contents, size, offset: 0 }
    }

    // ------------------------------------------------------------------ hot path (counted)

    /// Native calls made on the forward-pass path so far (begin, dispatch, run, commit, waits, abort): what a recorded
    /// decode step saves. Calls made at start-up (buffers, pipelines) are not counted.
    pub fn downcalls(&self) -> u64 {
        self.downcalls
    }

    /// Kernel dispatches encoded so far, one by one ([`dispatch`](Self::dispatch)) or inside recorded steps
    /// ([`run`](Self::run)).
    pub fn dispatches(&self) -> u64 {
        self.dispatches
    }

    /// Whether [`run`](Self::run) is available (the native library is recent enough).
    pub fn can_run(&self) -> bool {
        self.dev.can_run()
    }

    /// Encodes the recorded commands (a `DecodeProgram`: the arguments of one `dispatch` each) into the command buffer
    /// being recorded, in one call. The native side copies everything it needs, so the caller may change `cmds` as soon
    /// as this returns.
    ///
    /// # Safety
    /// Every handle and pipeline in `cmds` belongs to this context and is live, offsets and grids are valid.
    pub unsafe fn run(&mut self, cmds: &[JMCmd]) {
        self.downcalls += 1;
        self.dispatches += cmds.len() as u64;
        // SAFETY: caller contract.
        unsafe { self.dev.run(cmds) }
    }

    /// Whether the concurrent compute encoder is available.
    pub fn can_run_concurrent(&self) -> bool {
        self.dev.can_run_concurrent()
    }

    /// Selects the compute encoder of the command buffers opened from now on (between forward passes): 0 = serial (each
    /// dispatch waits for the one before), 1 = concurrent, the native side inserting a memory barrier before a dispatch
    /// that reads or overwrites what an earlier one in the same stretch writes, 2 = concurrent with a barrier before
    /// every dispatch (a measuring aid); add 4 for barriers that name the buffers instead of covering all of them.
    pub fn concurrent(&mut self, mode: i32) -> Result<()> {
        if !self.dev.can_run_concurrent() {
            if mode != 0 {
                return Err(MetalError::Missing("concurrent encoder"));
            }
            return Ok(());
        }
        self.dev.set_concurrent(mode).map(|_| ())
    }

    /// Declares the dispatches that follow, until `group(0)`, mutually independent (none reads what another writes,
    /// their writes do not overlap): in the concurrent modes they may overlap. Ids of two adjacent groups differ.
    pub fn group(&mut self, id: i32) {
        self.downcalls += 1;
        self.dev.set_group(id);
    }

    /// Memory barriers the concurrent encoder inserted so far (0 when serial or unavailable).
    pub fn barriers(&self) -> i64 {
        self.dev.barriers()
    }

    pub fn begin(&mut self) {
        self.downcalls += 1;
        self.dev.begin();
    }

    /// Records a dispatch: `bufs[i]` is bound at index i at byte offset `offsets[i]`, `params` right after the buffers,
    /// `tgmem` bytes of dynamic threadgroup memory for the kernel's `[[threadgroup(0)]]` (0 = none).
    ///
    /// # Safety
    /// The handles are live buffers of this context, `pipeline` came from it, and offsets / grid / threads are valid for
    /// the kernel (a kernel reading outside its buffer is out-of-bounds host memory access on the emulator).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch(
        &mut self,
        pipeline: u32,
        bufs: &[BufHandle],
        offsets: &[u64],
        params: &[u8],
        tgmem: u32,
        grid: [u32; 3],
        threads: [u32; 3],
    ) {
        self.downcalls += 1;
        self.dispatches += 1;
        // SAFETY: caller contract.
        unsafe { self.dev.dispatch(pipeline, bufs, offsets, params, tgmem, grid, threads) }
    }

    /// Drops the command buffer being recorded without executing it (ends the encoder first, which Metal insists on).
    /// Safe to call when nothing is being recorded.
    pub fn abort(&mut self) {
        self.downcalls += 1;
        self.dev.abort();
    }

    /// Submits the dispatches recorded so far without waiting and keeps recording into a fresh command buffer, so the
    /// GPU starts on them while the rest of the pass is being encoded. Execution order is preserved (one in-order
    /// queue); [`commit_and_wait`](Self::commit_and_wait) waits for everything and reports a failure of any part.
    pub fn commit(&mut self) {
        self.downcalls += 1;
        self.dev.commit();
    }

    /// Whether [`wait_pending`](Self::wait_pending) is available.
    pub fn can_wait_pending(&self) -> bool {
        self.dev.can_wait_pending()
    }

    /// Waits until at most `keep` buffers submitted with [`commit`](Self::commit) are unfinished (oldest first).
    pub fn wait_pending(&mut self, keep: i32) -> Result<()> {
        self.downcalls += 1;
        self.dev.wait_pending(keep)
    }

    pub fn commit_and_wait(&mut self) -> Result<()> {
        self.downcalls += 1;
        self.dev.commit_and_wait()
    }
}

impl Drop for Metal {
    /// Releases every buffer and the context (Java `close()`; the device's own `Drop` destroys the context).
    fn drop(&mut self) {
        for h in self.buffers.drain() {
            self.dev.buffer_release(h);
        }
    }
}
