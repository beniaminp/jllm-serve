//! The device seam: the 22 `jm_*` C functions of `src/main/native/jllm_metal.m` as a Rust trait.
//!
//! Port of the C ABI that `metal/Metal.java` binds through the FFM API. Two implementations exist, `MetalDevice`
//! (macOS only, the Objective-C shim compiled by `build.rs`) and `EmuDevice` (the CPU emulator of
//! `scripts/metal-emu/runtime.cpp`, loaded with `libloading`). Everything above this trait (`Metal`, `MetalKernels`)
//! is the same code for both, which is the point of the emulator ([docs/18](../../../docs/18-metal-emulator.md)).

use std::ffi::c_void;
use std::fmt;

/// Errors of the Metal layer. Java throws `IllegalStateException` / `OutOfMemoryError` with these messages.
#[derive(Debug)]
pub enum MetalError {
    /// No library / no GPU: the message says what to build or set.
    Unavailable(String),
    /// `jm_create` failed (shader compilation error text).
    Init(String),
    /// `jm_pipeline` failed: kernel name and the shim's message.
    Pipeline { name: String, message: String },
    /// `jm_buffer_new` returned NULL.
    OutOfMemory(u64),
    /// `jm_buffer_wrap` refused (the shim prints the reason to stderr).
    Wrap { len: u64, addr: usize },
    /// A command buffer failed (`jm_commit_wait` / `jm_wait_pending` returned non-zero).
    CommandBuffer(String),
    /// A library symbol or capability is missing.
    Missing(&'static str),
    /// A caller violated a documented precondition (Java: `IllegalArgumentException` / `IllegalStateException`).
    Usage(String),
    /// Raised while recording a decode step that cannot be replayed (as it is, or at this position: `retry`). Java's
    /// `MetalKernels.NotReplayable`; `MetalKernels::step` catches it and encodes the step dispatch by dispatch.
    NotReplayable { why: String, retry: bool },
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MetalError::Unavailable(m) => write!(f, "Metal is not available: {m}"),
            MetalError::Init(m) => write!(f, "Metal initialisation failed: {m}"),
            MetalError::Pipeline { name, message } => write!(f, "pipeline {name}: {message}"),
            MetalError::OutOfMemory(n) => write!(f, "Metal buffer of {n} bytes"),
            MetalError::Wrap { len, addr } => write!(
                f,
                "cannot wrap {len} bytes at 0x{addr:x} as a zero-copy Metal buffer (see stderr)"
            ),
            MetalError::CommandBuffer(m) => write!(f, "Metal command buffer failed: {m}"),
            MetalError::Missing(what) => write!(f, "the native library has no {what} (rebuild it)"),
            MetalError::Usage(m) => f.write_str(m),
            MetalError::NotReplayable { why, .. } => write!(f, "not replayable: {why}"),
        }
    }
}

impl std::error::Error for MetalError {}

pub type Result<T> = std::result::Result<T, MetalError>;

/// An opaque `jm_buffer_*` handle (an `MTLBuffer` retained by the shim, or the emulator's `Buffer*`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BufHandle(pub *mut c_void);

// SAFETY: a handle is an opaque token; the device functions that dereference it run on the thread that owns the
// `Metal` (the context is not shared across threads, as in Java).
unsafe impl Send for BufHandle {}
unsafe impl Sync for BufHandle {}

/// One command of a recorded decode step: what `jm_dispatch` takes, packed (`JMCmd` in jllm_metal.m, shared with
/// `DecodeProgram.java`). 384 bytes, natural alignment, no implicit padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JMCmd {

    pub pipe: i32,
    pub nbuf: i32,
    pub plen: i32,
    pub tgmem: i32,
    pub grid: [i32; 3],
    pub threads: [i32; 3],
    /// `pad[0]`: the concurrent encoder's group id of the command (0 = none).
    pub group: i32,
    pub pad1: i32,
    pub bufs: [*mut c_void; 16],
    pub offs: [u64; 16],
    pub params: [u8; 64],
    pub pad2: [u8; 16],
}

// SAFETY: a `JMCmd` is a plain data record of handles, offsets, grid sizes and parameter bytes. The handles are only
// dereferenced by the `GpuDevice` that created them (which is `Send` and owned by the same `Metal`), so moving a
// recorded `DecodeProgram` or a `MetalKernels` to another thread (the `WhisperNet: Send + Sync` bound) does not
// invalidate anything; the `MetalKernels` mutex serialises dispatch.
unsafe impl Send for JMCmd {}

const _: () = assert!(std::mem::size_of::<JMCmd>() == 384, "JMCmd layout is shared with the shim and DecodeProgram");
const _: () = assert!(std::mem::offset_of!(JMCmd, grid) == 16);
const _: () = assert!(std::mem::offset_of!(JMCmd, threads) == 28);
const _: () = assert!(std::mem::offset_of!(JMCmd, group) == 40);
const _: () = assert!(std::mem::offset_of!(JMCmd, bufs) == 48);
const _: () = assert!(std::mem::offset_of!(JMCmd, offs) == 176);
const _: () = assert!(std::mem::offset_of!(JMCmd, params) == 304);

impl JMCmd {
    pub const BYTES: usize = 384;
    pub const MAX_BUFS: usize = 16;
    pub const MAX_PARAMS: usize = 64;

    pub fn zeroed() -> JMCmd {
        // SAFETY: JMCmd is plain data (integers, raw pointers, byte arrays); all-zero is a valid value.
        unsafe { std::mem::zeroed() }
    }

    /// The raw bytes (for `DecodeProgram::first_difference`; there is no implicit padding, so they are all defined).
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: repr(C), 384 bytes, every byte belongs to a field.
        unsafe { std::slice::from_raw_parts(self as *const JMCmd as *const u8, Self::BYTES) }
    }
}

/// The device: `jm_*` of the Metal shim. `&self` everywhere because the state lives behind the C context pointer.
///
/// Methods that hand raw pointers to C are `unsafe`; `Metal` upholds their contracts.
pub trait GpuDevice: Send {
    /// "metal" or "emulator".
    fn kind(&self) -> &'static str;
    fn is_emulator(&self) -> bool {
        self.kind() == "emulator"
    }
    /// `jm_device_name`.
    fn device_name(&self) -> String;
    /// `jm_recommended_working_set`.
    fn recommended_working_set(&self) -> u64;
    /// `jm_thermal_state`: 0 nominal .. 3 critical; `None` when the library has no such function (Java: -1).
    fn thermal_state(&self) -> Option<i32>;
    /// `jm_device_max_tg_mem`.
    fn max_threadgroup_memory(&self) -> u64;
    /// `jm_pipeline`: the pipeline index of kernel `name` (compiled on first use by the real shim).
    fn pipeline(&self, name: &str) -> Result<u32>;
    /// `jm_pipeline_max_threads`.
    fn pipeline_max_threads(&self, pipeline: u32) -> u32;
    /// `jm_buffer_new`; `None` when the allocation failed.
    fn buffer_new(&self, len: u64, zero: bool) -> Option<BufHandle>;
    /// `jm_buffer_wrap`: no-copy buffer over caller memory.
    ///
    /// # Safety
    /// `ptr .. ptr + len` must be valid, page aligned memory that outlives the buffer.
    unsafe fn buffer_wrap(&self, ptr: *mut u8, len: u64) -> Option<BufHandle>;
    /// `jm_buffer_contents`: the CPU address of the buffer.
    fn buffer_contents(&self, buf: BufHandle) -> *mut u8;
    /// `jm_buffer_release`.
    fn buffer_release(&self, buf: BufHandle);
    /// `jm_begin`.
    fn begin(&self);
    /// `jm_dispatch`: `bufs[i]` is bound at index i with byte offset `offsets[i]`, `params` at index `bufs.len()`.
    ///
    /// # Safety
    /// Every handle must be a live buffer of this device; `pipeline` a value this device returned; `offsets` inside the
    /// buffers; the grid and threads valid for the kernel.
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch(
        &self,
        pipeline: u32,
        bufs: &[BufHandle],
        offsets: &[u64],
        params: &[u8],
        tgmem: u32,
        grid: [u32; 3],
        threads: [u32; 3],
    );
    /// `jm_abort`.
    fn abort(&self);
    /// `jm_commit`.
    fn commit(&self);
    /// Whether `jm_wait_pending` exists in the library.
    fn can_wait_pending(&self) -> bool;
    /// `jm_wait_pending`.
    fn wait_pending(&self, keep: i32) -> Result<()>;
    /// `jm_commit_wait`.
    fn commit_and_wait(&self) -> Result<()>;
    /// Whether `jm_run` exists in the library.
    fn can_run(&self) -> bool;
    /// `jm_run`: n recorded commands as n dispatches.
    ///
    /// # Safety
    /// As `dispatch`, for every command.
    unsafe fn run(&self, cmds: &[JMCmd]);
    /// Whether the concurrent encoder calls exist.
    fn can_run_concurrent(&self) -> bool;
    /// `jm_set_concurrent`; returns the previous mode.
    fn set_concurrent(&self, mode: i32) -> Result<i32>;
    /// `jm_set_group`.
    fn set_group(&self, id: i32);
    /// `jm_barriers`; 0 when unavailable.
    fn barriers(&self) -> i64;
}
