//! Port of `diffusion/MetalOps.java` and the diffusion kernels it dispatches (`diffusion.metal` +
//! `metal/MetalKernels.java` for the diffusion operations): [`Ops`] on the Metal device layer (hardware Metal or
//! the CPU emulator), in float16 or float32 storage.
//!
//! Layouts, parameter structs, dispatch grids, thread counts and floating-point order are the Java ones. The
//! kernels themselves are the Java repository's `diffusion.metal`, included by [`jllm_metal::shader`]; this file
//! holds the parameter-struct writer and one writer per dispatch. Buffers are pooled by their logical byte size
//! (`SLICE = 192` dispatches per submitted slice); a weight/vector/table buffer is freed when the last [`Tensor`]
//! handle drops.
//!
//! What differs from Java: `Ops` is `&self` and Rust owns tensors, so the pooled scratch buffers return to the
//! pool in `MetalStorage`'s `Drop` instead of an explicit `Ops.free`, and weight buffers are released when their
//! tensor drops (or with the shared device context). `-Djllm.diffusion.*` properties become [`MetalOpsConfig`]
//! fields (the settings layer can fill them later).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use jllm_base::{Error, Result};
use jllm_formats::safetensors::DType;
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_metal::{
    Buffer, KernelConfig, Metal, MetalError, MetalKernels, OpenOptions,
};
use jllm_metal::shader::Shader;

use super::devices::Devices;
use super::ops::{Act, Kind, Ops, Tensor};

/// Java `MetalOps.SLICE`: dispatches recorded before a command buffer is submitted.
const SLICE: usize = 192;

/// The tunables of `MetalOps` (Java's `-Djllm.diffusion.*` classes' system properties).
#[derive(Clone, Debug)]
pub struct MetalOpsConfig {
    /// `-Djllm.diffusion.flash=false`: use scores + softmax + PV instead of the flash attention kernels.
    pub flash: bool,
    /// `-Djllm.diffusion.profile=true`: wait after every dispatch and collect per-kernel timings.
    pub profile: bool,
    /// `-Djllm.diffusion.simpleNorm=true`: group norm always one threadgroup per group (the first, slower form).
    pub simple_norm: bool,
    /// `-Djllm.diffusion.defines`: preprocessor lines prepended to `diffusion.metal` (`\n` escapes become newlines).
    pub defines: String,
}

impl MetalOpsConfig {
    pub fn from_env() -> MetalOpsConfig {
        let truthy = |name: &str| match std::env::var(name) {
            Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"),
            Err(_) => false,
        };
        MetalOpsConfig {
            flash: !matches!(std::env::var("JLLM_DIFFUSION_FLASH").as_deref(), Ok("false")),
            profile: truthy("JLLM_DIFFUSION_PROFILE"),
            simple_norm: truthy("JLLM_DIFFUSION_SIMPLE_NORM"),
            defines: std::env::var("JLLM_DIFFUSION_DEFINES").unwrap_or_default(),
        }
    }
}

impl Default for MetalOpsConfig {
    fn default() -> Self {
        MetalOpsConfig { flash: true, profile: false, simple_norm: false, defines: String::new() }
    }
}

/// `DiffusionParams.java`: the parameter structs of `diffusion.metal`, one constant per `struct ... Params`, as
/// the sequence of its fields (`i` = 4-byte int, `f` = 4-byte float, `l` = 8-byte long, always first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiffusionParams {
    Gemm,
    Conv,
    Norm,
    Gn,
    Flash,
    Softmax,
    Ew,
    Mod,
}

impl DiffusionParams {
    fn struct_name(self) -> &'static str {
        match self {
            DiffusionParams::Gemm => "DfGemmParams",
            DiffusionParams::Conv => "DfConvParams",
            DiffusionParams::Norm => "DfNormParams",
            DiffusionParams::Gn => "DfGnParams",
            DiffusionParams::Flash => "DfFlashParams",
            DiffusionParams::Softmax => "DfSoftmaxParams",
            DiffusionParams::Ew => "DfEwParams",
            DiffusionParams::Mod => "DfModParams",
        }
    }

    fn kinds(self) -> &'static str {
        match self {
            DiffusionParams::Gemm => "iiiiiiiiiiiiifiiii",
            DiffusionParams::Conv => "iiiiiiiiiiiiiiii",
            DiffusionParams::Norm => "iiifii",
            DiffusionParams::Gn => "iiifiiii",
            DiffusionParams::Flash => "iiiiiiifi",
            DiffusionParams::Softmax => "iiii",
            DiffusionParams::Ew => "liiii",
            DiffusionParams::Mod => "liiiiiii",
        }
    }

    fn bytes(self) -> usize {
        self.kinds().bytes().map(|c| if c == b'l' { 8 } else { 4 }).sum()
    }
}

const ALL_DIFFUSION_PARAMS: [DiffusionParams; 8] = [
    DiffusionParams::Gemm,
    DiffusionParams::Conv,
    DiffusionParams::Norm,
    DiffusionParams::Gn,
    DiffusionParams::Flash,
    DiffusionParams::Softmax,
    DiffusionParams::Ew,
    DiffusionParams::Mod,
];

/// One `struct ... Params` of `diffusion.metal` and its `DiffusionParams` field kinds string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffusionParamLayout {
    pub struct_name: &'static str,
    pub kinds: &'static str,
}

/// The layouts the writer checks (`DiffusionParams.java`, checked against `diffusion.metal` by tests).
pub fn diffusion_param_layouts() -> Vec<DiffusionParamLayout> {
    ALL_DIFFUSION_PARAMS
        .iter()
        .map(|p| DiffusionParamLayout { struct_name: p.struct_name(), kinds: p.kinds() })
        .collect()
}

/// Java `MetalOps.Pw`: writes fields one by one against a [`DiffusionParams`] layout, checking kinds and count.
struct Pw {
    layout: DiffusionParams,
    field: usize,
    bytes: Vec<u8>,
}

impl Pw {
    fn new(layout: DiffusionParams) -> Pw {
        Pw { layout, field: 0, bytes: Vec::with_capacity(layout.bytes()) }
    }

    fn check(&mut self, kind: char) {
        let kinds = self.layout.kinds();
        match kinds.as_bytes().get(self.field).copied().map(char::from) {
            Some(got) if got == kind => {}
            _ => panic!(
                "{}: field {} written as {kind}, layout {kinds}",
                self.layout.struct_name(),
                self.field
            ),
        }
        self.field += 1;
    }

    fn i(mut self, v: i32) -> Pw {
        self.check('i');
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn f(mut self, v: f32) -> Pw {
        self.check('f');
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn l(mut self, v: i64) -> Pw {
        self.check('l');
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    fn done(self) -> Vec<u8> {
        let n = self.layout.kinds().len();
        if self.field != n {
            panic!("{}: {} of {n} fields written", self.layout.struct_name(), self.field);
        }
        debug_assert_eq!(self.bytes.len(), self.layout.bytes());
        self.bytes
    }
}

fn p(layout: DiffusionParams) -> Pw {
    Pw::new(layout)
}

fn flag(b: bool) -> i32 {
    b as i32
}

fn fi(v: usize) -> i32 {
    v as i32
}

fn act_ordinal(a: Act) -> i32 {
    match a {
        Act::None => 0,
        Act::Silu => 1,
        Act::Gelu => 2,
        Act::QuickGelu => 3,
        Act::GeluTanh => 4,
    }
}

fn cdiv(a: u64, b: u64) -> i32 {
    a.div_ceil(b) as i32
}

fn shape_numel(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::invalid(format!("tensor shape overflows: {shape:?}")))
}

/// Java `MetalOps.write`: converts `data` to the device storage type (half or float) and writes it to `buf`.
fn write_values(buf: &Buffer, data: &[f32], half: bool) {
    let mut bytes = Vec::with_capacity(data.len() * if half { 2 } else { 4 });
    if half {
        for &v in data {
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    } else {
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf.write_bytes(0, &bytes);
}

fn write_values_at(buf: &Buffer, byte_off: u64, data: &[f32], half: bool) {
    let mut bytes = Vec::with_capacity(data.len() * if half { 2 } else { 4 });
    if half {
        for &v in data {
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    } else {
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    buf.write_bytes(byte_off as usize, &bytes);
}

/// A pooled buffer allocation owned by one [`Tensor`] (or a weight until its last handle drops).
pub(crate) struct MetalStorage {
    gpu: Arc<Gpu>,
    pub(crate) buf: Buffer,
    pub(crate) half: bool,
    pub(crate) weight: bool,
    pub(crate) bytes: u64,
}

impl MetalStorage {
    fn new(gpu: Arc<Gpu>, buf: Buffer, half: bool, weight: bool, bytes: u64) -> MetalStorage {
        MetalStorage { gpu, buf, half, weight, bytes }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for MetalStorage {
    fn drop(&mut self) {
        let mut pool = self.gpu.pool.lock().unwrap_or_else(|e| e.into_inner());
        if self.weight {
            // Released under the device lock on the next operation (or with the context).
            pool.deferred.push(self.buf);
        } else {
            pool.by_size.entry(self.bytes).or_default().push(self.buf);
            pool.pool_bytes += self.bytes as i64;
        }
    }
}

struct GpuInner {
    kernels: MetalKernels,
    recording: bool,
    pending: usize,
    profile: BTreeMap<String, [u64; 2]>,
}

impl Drop for GpuInner {
    fn drop(&mut self) {
        if self.recording {
            let _ = self.kernels.metal.commit_and_wait();
            self.recording = false;
            self.pending = 0;
        }
    }
}

#[derive(Default)]
struct Pool {
    by_size: HashMap<u64, Vec<Buffer>>,
    pool_bytes: i64,
    deferred: Vec<Buffer>,
}

/// The shared device state (Java `MetalOps.Gpu`): one [`MetalKernels`] context compiling `diffusion.metal`, one
/// buffer pool, the command-buffer slice state, the shared memory counters and optional profiling times.
pub(crate) struct Gpu {
    inner: Mutex<GpuInner>,
    pool: Mutex<Pool>,
    live: AtomicI64,
    peak: AtomicI64,
    flash: bool,
    simple_norm: bool,
    profile: bool,
}

impl Gpu {
    fn new(opts: &OpenOptions, cfg: &MetalOpsConfig) -> Result<Arc<Gpu>> {
        let defines = cfg.defines.replace("\\n", "\n");
        let metal = Metal::create(opts, &defines, Shader::Diffusion).map_err(Error::other)?;
        let kernels = MetalKernels::new(metal, 0.0, KernelConfig::default()).map_err(Error::other)?;
        Ok(Arc::new(Gpu {
            inner: Mutex::new(GpuInner { kernels, recording: false, pending: 0, profile: BTreeMap::new() }),
            pool: Mutex::new(Pool::default()),
            live: AtomicI64::new(0),
            peak: AtomicI64::new(0),
            flash: cfg.flash,
            simple_norm: cfg.simple_norm,
            profile: cfg.profile,
        }))
    }

    fn lock_inner(&self) -> MutexGuard<'_, GpuInner> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let deferred: Vec<Buffer> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut pool.deferred)
        };
        for b in deferred {
            let sz = b.size();
            inner.kernels.release(b);
            self.live.fetch_sub(sz as i64, Ordering::SeqCst);
        }
        inner
    }

    fn add_live(&self, bytes: u64) {
        let now = self.live.fetch_add(bytes as i64, Ordering::SeqCst) + bytes as i64;
        self.peak.fetch_max(now, Ordering::SeqCst);
    }

    /// Java `MetalOps.take`: a pooled buffer of `size = max(16, bytes)` bytes, or a new one; on allocation failure
    /// trims the pool and retries once.
    fn take_locked(&self, inner: &mut GpuInner, bytes: u64) -> Result<(Buffer, u64)> {
        let size = bytes.max(16);
        {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(q) = pool.by_size.get_mut(&size)
                && let Some(b) = q.pop()
            {
                pool.pool_bytes -= size as i64;
                return Ok((b, size));
            }
        }
        let buf = match inner.kernels.metal.new_buffer_zeroed(size, false) {
            Ok(b) => b,
            Err(MetalError::OutOfMemory(_)) => {
                self.trim_locked(inner, 0)?;
                inner.kernels.metal.new_buffer_zeroed(size, false).map_err(Error::other)?
            }
            Err(e) => return Err(Error::other(e)),
        };
        self.add_live(size);
        Ok((buf, size))
    }

    /// A persistent (weight / vector / table) buffer, byte size already `max(16, bytes)`.
    fn new_persistent(&self, inner: &mut GpuInner, bytes: u64) -> Result<(Buffer, u64)> {
        let size = bytes.max(16);
        let buf = inner.kernels.metal.new_buffer_zeroed(size, false).map_err(Error::other)?;
        self.add_live(size);
        Ok((buf, size))
    }

    fn sync_inner(&self, inner: &mut GpuInner) -> Result<()> {
        if inner.recording {
            inner.kernels.metal.commit_and_wait().map_err(Error::other)?;
            inner.recording = false;
            inner.pending = 0;
        }
        Ok(())
    }

    fn trim_locked(&self, inner: &mut GpuInner, keep_bytes: u64) -> Result<()> {
        {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool.pool_bytes <= 0 || pool.pool_bytes as u64 <= keep_bytes {
                return Ok(());
            }
        }
        self.sync_inner(inner)?;
        let drained: Vec<Buffer> = {
            let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            let mut v = Vec::new();
            for (_, mut q) in pool.by_size.drain() {
                v.append(&mut q);
            }
            pool.pool_bytes = 0;
            v
        };
        for b in drained {
            let sz = b.size();
            inner.kernels.release(b);
            self.live.fetch_sub(sz as i64, Ordering::SeqCst);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        inner: &mut GpuInner,
        kernel: &str,
        bufs: &[Buffer],
        offsets: &[u64],
        params: &[u8],
        grid: [i32; 3],
        threads: i32,
    ) -> Result<()> {
        if !inner.recording {
            inner.kernels.metal.begin();
            inner.recording = true;
        }
        if self.profile {
            let t0 = Instant::now();
            inner.kernels.dispatch_raw(kernel, bufs, offsets, params, grid, [threads, 1, 1]).map_err(Error::other)?;
            inner.kernels.metal.commit_and_wait().map_err(Error::other)?;
            inner.recording = false;
            inner.pending = 0;
            let ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            let acc = inner.profile.entry(kernel.to_string()).or_insert([0, 0]);
            acc[0] += ns;
            acc[1] += 1;
            return Ok(());
        }
        inner.kernels.dispatch_raw(kernel, bufs, offsets, params, grid, [threads, 1, 1]).map_err(Error::other)?;
        inner.pending += 1;
        if inner.pending >= SLICE {
            inner.kernels.metal.commit();
            inner.pending = 0;
        }
        Ok(())
    }

    fn device_name(&self) -> String {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.kernels.metal.device_name()
    }

    fn live_bytes(&self) -> u64 {
        self.live.load(Ordering::SeqCst).max(0) as u64
    }

    fn peak_bytes(&self) -> u64 {
        self.peak.load(Ordering::SeqCst).max(0) as u64
    }

    fn reset_profile(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.profile.clear();
    }

    fn profile_report(&self) -> String {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut v: Vec<(&String, &[u64; 2])> = inner.profile.iter().collect();
        v.sort_by(|a, b| b.1[0].cmp(&a.1[0]));
        let mut out = String::new();
        for (name, acc) in v {
            let total_ms = acc[0] as f64 / 1e6;
            let calls = acc[1];
            let each_ms = if calls > 0 { total_ms / calls as f64 } else { 0.0 };
            out.push_str(&format!(
                "  {:<22} {:>8.1} ms  {:>5} calls  {:>7.3} ms each\n",
                name, total_ms, calls, each_ms
            ));
        }
        out
    }
}

/// [`Ops`] on the Metal device layer (Java `MetalOps`): float16 or float32 storage, arithmetic in float32.
pub struct MetalOps {
    gpu: Arc<Gpu>,
    half: bool,
    es: usize,
    tn: usize,
    sfx: &'static str,
}

impl MetalOps {
    /// `Metal.available()`: macOS with the real shim, or the emulator selected and present.
    pub fn available() -> bool {
        jllm_metal::metal::available(&OpenOptions::default())
    }

    /// Opens the GPU for a pipeline: `precision` auto / f16 / f32 for the UNet and text encoders (Java
    /// `MetalOps.open(precision, xl)`).
    pub fn open(precision: Option<&str>, xl: bool) -> Result<Devices> {
        MetalOps::open_with(&OpenOptions::default(), &MetalOpsConfig::default(), precision, xl)
    }

    /// As [`open`](Self::open) with explicit device selection and tunables (tests and the settings layer).
    pub fn open_with(
        opts: &OpenOptions,
        cfg: &MetalOpsConfig,
        precision: Option<&str>,
        xl: bool,
    ) -> Result<Devices> {
        let p = precision.unwrap_or("auto").to_ascii_lowercase();
        let half = p != "f32";
        let gpu = Gpu::new(opts, cfg)?;
        let main = Arc::new(MetalOps::with_gpu(gpu.clone(), half));
        let separate_vae = xl || !half;
        let vae: Arc<dyn Ops> = if separate_vae {
            Arc::new(MetalOps::with_gpu(gpu.clone(), false))
        } else {
            main.clone()
        };
        let desc = format!(
            "Metal {} {}{}",
            gpu.device_name(),
            if half { "float16" } else { "float32" },
            if separate_vae { ", VAE float32" } else { "" }
        );
        Ok(Devices::metal(main, vae, desc, gpu))
    }

    fn with_gpu(gpu: Arc<Gpu>, half: bool) -> MetalOps {
        MetalOps {
            gpu,
            half,
            es: if half { 2 } else { 4 },
            tn: if half { 64 } else { 32 },
            sfx: if half { "_h" } else { "_f" },
        }
    }

    /// Bytes in buffers created through this device (activations, pooled scratch and weights).
    pub fn live_bytes(&self) -> u64 {
        // flush weight releases queued by dropped tensors first, as Java's free releases them immediately
        drop(self.gpu.lock_inner());
        self.gpu.live_bytes()
    }

    pub fn peak_bytes(&self) -> u64 {
        self.gpu.peak_bytes()
    }

    /// Per-kernel times collected with `profile = true`, as text (empty without it); Java `profileReport`.
    pub fn profile_report(&self) -> String {
        self.gpu.profile_report()
    }

    pub fn reset_profile(&self) {
        self.gpu.reset_profile()
    }

    pub fn profile_enabled(&self) -> bool {
        self.gpu.profile
    }

    fn kernel(&self, base: &str) -> String {
        format!("{base}{}", self.sfx)
    }

    fn alloc_locked(
        &self,
        inner: &mut GpuInner,
        shape: &[usize],
        half: bool,
        weight: bool,
    ) -> Result<Tensor> {
        let n = shape_numel(shape)?;
        let es = if half { 2 } else { 4 };
        let bytes = (n as u64)
            .checked_mul(es)
            .ok_or_else(|| Error::invalid(format!("tensor shape overflows: {shape:?}")))?;
        let (buf, size) = if weight {
            self.gpu.new_persistent(inner, bytes)?
        } else {
            self.gpu.take_locked(inner, bytes)?
        };
        Tensor::metal(shape.to_vec(), MetalStorage::new(self.gpu.clone(), buf, half, weight, size))
    }

    fn alloc_floats_locked(&self, inner: &mut GpuInner, n: u64) -> Result<Tensor> {
        if n > usize::MAX as u64 {
            return Err(Error::invalid(format!("scratch tensor of {n} floats is too large")));
        }
        self.alloc_locked(inner, &[n as usize], false, false)
    }

    fn buffer(t: &Tensor, what: &str) -> Result<Buffer> {
        t.metal_storage()
            .map(|m| m.buf)
            .ok_or_else(|| Error::invalid(format!("{what}: tensor {} is not on this Metal device", t.shape().len())))
    }

    fn check_min(name: &str, t: &Tensor, min: usize) -> Result<()> {
        let n = t.numel();
        if n < min {
            return Err(Error::invalid(format!("{name}: tensor has {n} values, expected at least {min}")));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        inner: &mut GpuInner,
        x: &Tensor,
        w: &Tensor,
        out: &Tensor,
        bias: Option<&Tensor>,
        residual: Option<&Tensor>,
        act: Act,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if let Some(b) = bias {
            Self::check_min("linear bias", b, n)?;
        }
        if let Some(r) = residual {
            Self::check_min("linear residual", r, m * n)?;
        }
        let o = Self::buffer(out, "gemm")?;
        let bb = match bias {
            Some(b) => Self::buffer(b, "gemm bias")?,
            None => o,
        };
        let rb = match residual {
            Some(r) => Self::buffer(r, "gemm residual")?,
            None => o,
        };
        let xb = Self::buffer(x, "gemm input")?;
        let wb = Self::buffer(w, "gemm weight")?;
        let params = p(DiffusionParams::Gemm)
            .i(fi(m))
            .i(fi(n))
            .i(fi(k))
            .i(fi(k))
            .i(fi(k))
            .i(fi(n))
            .i(1)
            .i(0)
            .i(0)
            .i(0)
            .i(0)
            .i(0)
            .i(0)
            .f(1f32)
            .i(flag(bias.is_some()))
            .i(flag(residual.is_some()))
            .i(act_ordinal(act))
            .i(if k.is_multiple_of(8) && n.is_multiple_of(8) { 1 } else { 0 })
            .done();
        let grid = [cdiv(n as u64, self.tn as u64), cdiv(m as u64, 64), 1];
        self.gpu.run(
            inner,
            &self.kernel("df_gemm_nt"),
            &[xb, wb, o, bb, rb],
            &[0; 5],
            &params,
            grid,
            128,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_kernel(
        &self,
        inner: &mut GpuInner,
        x: &Tensor,
        w: &Tensor,
        out: &Tensor,
        bias: Option<&Tensor>,
        chan_bias: Option<&Tensor>,
        residual: Option<&Tensor>,
        b: usize,
        h: usize,
        wd: usize,
        ci: usize,
        ho: usize,
        wo: usize,
        co: usize,
        kh: usize,
        kw: usize,
        stride: usize,
        pad_t: usize,
        pad_l: usize,
        ups: usize,
    ) -> Result<()> {
        let pixel_rows = b * ho * wo;
        if let Some(bb) = bias {
            Self::check_min("conv bias", bb, co)?;
        }
        if let Some(cb) = chan_bias {
            Self::check_min("conv channel bias", cb, b * co)?;
        }
        if let Some(rb) = residual {
            Self::check_min("conv residual", rb, pixel_rows * co)?;
        }
        let o = Self::buffer(out, "conv")?;
        let bb = match bias {
            Some(t) => Self::buffer(t, "conv bias")?,
            None => o,
        };
        let cb = match chan_bias {
            Some(t) => Self::buffer(t, "conv channel bias")?,
            None => o,
        };
        let rb = match residual {
            Some(t) => Self::buffer(t, "conv residual")?,
            None => o,
        };
        let xb = Self::buffer(x, "conv input")?;
        let wb = Self::buffer(w, "conv weight")?;
        let params = p(DiffusionParams::Conv)
            .i(fi(b))
            .i(fi(h))
            .i(fi(wd))
            .i(fi(ci))
            .i(fi(ho))
            .i(fi(wo))
            .i(fi(co))
            .i(fi(kh))
            .i(fi(kw))
            .i(fi(stride))
            .i(fi(pad_t))
            .i(fi(pad_l))
            .i(flag(bias.is_some()))
            .i(flag(chan_bias.is_some()))
            .i(flag(residual.is_some()))
            .i(fi(ups))
            .done();
        let bufs = [xb, wb, o, bb, cb, rb];
        if ci.is_multiple_of(8) && co >= 16 {
            let grid = [cdiv(co as u64, self.tn as u64), cdiv(pixel_rows as u64, 64), 1];
            self.gpu.run(inner, &self.kernel("df_conv"), &bufs, &[0; 6], &params, grid, 128)
        } else {
            let total = (pixel_rows as u64) * (co as u64);
            let grid = [cdiv(total, 256), 1, 1];
            self.gpu.run(inner, &self.kernel("df_conv_direct"), &bufs, &[0; 6], &params, grid, 256)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn naive_attention(
        &self,
        inner: &mut GpuInner,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        out: &Tensor,
        batch: usize,
        heads: usize,
        lq: usize,
        lk: usize,
        hd: usize,
        scale: f32,
        causal: bool,
    ) -> Result<()> {
        let dm = heads * hd;
        let ld = lk.div_ceil(8) * 8;
        let max_scores: u64 = 64 << 20; // floats per chunk: 256 MB
        let denom = (lq as u64).saturating_mul(ld as u64);
        let quotient = max_scores.checked_div(denom).unwrap_or(0);
        let per_head = quotient.min(heads as u64).max(1) as usize;
        let vec = dm.is_multiple_of(8) && hd.is_multiple_of(8) && ld.is_multiple_of(8);
        let vec_flag = if vec { 1 } else { 0 };
        let scores = self.alloc_floats_locked(inner, (per_head as u64) * (lq as u64) * (ld as u64))?;
        let sb = Self::buffer(&scores, "attention scores")?;
        let qb = Self::buffer(q, "attention q")?;
        let kb = Self::buffer(k, "attention k")?;
        let vb = Self::buffer(v, "attention v")?;
        let ob = Self::buffer(out, "attention out")?;
        for bi in 0..batch {
            for h0 in (0..heads).step_by(per_head) {
                let nh = per_head.min(heads - h0);
                let q_off = (((bi as u64) * (lq as u64) * (dm as u64)) + (h0 as u64) * (hd as u64))
                    * (self.es as u64);
                let k_off = (((bi as u64) * (lk as u64) * (dm as u64)) + (h0 as u64) * (hd as u64))
                    * (self.es as u64);
                let gemm = p(DiffusionParams::Gemm)
                    .i(fi(lq))
                    .i(fi(lk))
                    .i(fi(hd))
                    .i(fi(dm))
                    .i(fi(dm))
                    .i(fi(ld))
                    .i(fi(nh))
                    .i(0)
                    .i(fi(hd))
                    .i(0)
                    .i(fi(hd))
                    .i(0)
                    .i(fi(lq * ld))
                    .f(scale)
                    .i(0)
                    .i(0)
                    .i(0)
                    .i(vec_flag)
                    .done();
                let scores_kernel = if self.half { "df_scores_h".to_string() } else { "df_gemm_nt_f".to_string() };
                self.gpu.run(
                    inner,
                    &scores_kernel,
                    &[qb, kb, sb, sb, sb],
                    &[q_off, k_off, 0, 0, 0],
                    &gemm,
                    [cdiv(lk as u64, self.tn as u64), cdiv(lq as u64, 64), fi(nh)],
                    128,
                )?;
                let softmax = p(DiffusionParams::Softmax)
                    .i(fi(lk))
                    .i(fi(ld))
                    .i(fi(lq))
                    .i(flag(causal))
                    .done();
                self.gpu.run(
                    inner,
                    "df_softmax",
                    &[sb],
                    &[0],
                    &softmax,
                    [fi(nh * lq), 1, 1],
                    256,
                )?;
                let pv = p(DiffusionParams::Gemm)
                    .i(fi(lq))
                    .i(fi(hd))
                    .i(fi(lk))
                    .i(fi(ld))
                    .i(fi(dm))
                    .i(fi(dm))
                    .i(fi(nh))
                    .i(0)
                    .i(fi(lq * ld))
                    .i(0)
                    .i(fi(hd))
                    .i(0)
                    .i(fi(hd))
                    .f(1f32)
                    .i(0)
                    .i(0)
                    .i(0)
                    .i(vec_flag)
                    .done();
                self.gpu.run(
                    inner,
                    &self.kernel("df_pv"),
                    &[sb, vb, ob, ob, ob],
                    &[0, k_off, q_off, 0, 0],
                    &pv,
                    [cdiv(hd as u64, self.tn as u64), cdiv(lq as u64, 64), fi(nh)],
                    128,
                )?;
            }
        }
        Ok(())
    }
}

fn flash_width(d: usize) -> bool {
    matches!(d, 8 | 16 | 24 | 32 | 40 | 48 | 64 | 80 | 96 | 128 | 160)
}

impl Ops for MetalOps {
    fn name(&self) -> &str {
        "metal"
    }

    fn half(&self) -> bool {
        self.half
    }

    fn create(&self, shape: &[usize]) -> Result<Tensor> {
        let mut inner = self.gpu.lock_inner();
        self.alloc_locked(&mut inner, shape, self.half, false)
    }

    fn upload(&self, data: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
        let n = shape_numel(shape)?;
        if n != data.len() {
            return Err(Error::invalid(format!(
                "upload: tensor shape {shape:?} has {n} elements, got {}",
                data.len()
            )));
        }
        let mut inner = self.gpu.lock_inner();
        self.gpu.sync_inner(&mut inner)?;
        let t = self.alloc_locked(&mut inner, shape, self.half, false)?;
        let buf = Self::buffer(&t, "upload")?;
        write_values(&buf, &data, self.half);
        Ok(t)
    }

    fn download(&self, t: &Tensor) -> Vec<f32> {
        let st = t
            .metal_storage()
            .unwrap_or_else(|| panic!("download: tensor is not a Metal tensor"));
        let n = t.numel();
        let es = if st.half { 2 } else { 4 };
        let mut inner = self.gpu.lock_inner();
        if let Err(e) = self.gpu.sync_inner(&mut inner) {
            panic!("MetalOps.download: {e}");
        }
        let mut bytes = vec![0u8; n * es];
        st.buf.read_bytes(0, &mut bytes);
        if st.half {
            bytes
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        } else {
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
    }

    fn vector(&self, data: Vec<f32>, shape: &[usize]) -> Result<Tensor> {
        let n = shape_numel(shape)?;
        if n != data.len() {
            return Err(Error::invalid(format!(
                "vector: tensor shape {shape:?} has {n} elements, got {}",
                data.len()
            )));
        }
        let bytes = (data.len() as u64).saturating_mul(4).max(16);
        let mut inner = self.gpu.lock_inner();
        let (buf, size) = self.gpu.new_persistent(&mut inner, bytes)?;
        write_values(&buf, &data, false);
        let storage = MetalStorage::new(self.gpu.clone(), buf, false, true, size);
        Tensor::metal(shape.to_vec(), storage)
    }

    fn weight(&self, t: &jllm_formats::safetensors::Tensor, kind: Kind) -> Result<Tensor> {
        let mut shape = Vec::with_capacity(t.shape.len());
        for &d in &t.shape {
            let d = usize::try_from(d)
                .map_err(|_| Error::invalid(format!("weight {} has negative dimension {d}", t.name)))?;
            shape.push(d);
        }
        let h = self.half && kind != Kind::Vector;
        let wes: u64 = if h { 2 } else { 4 };
        let n = t.numel() as u64;
        let bytes = n.saturating_mul(wes).max(16);
        let (buf, size) = {
            let mut inner = self.gpu.lock_inner();
            self.gpu.new_persistent(&mut inner, bytes)?
        };
        let result_shape;
        match kind {
            Kind::Conv => {
                if shape.len() != 4 {
                    return Err(Error::invalid(format!(
                        "conv weight {} has shape {:?}, expected [Cout, Cin, kh, kw]",
                        t.name, shape
                    )));
                }
                let (co, ci, kh, kw) = (shape[0], shape[1], shape[2], shape[3]);
                let src = t.to_float_vec()?;
                let k = ci * kh * kw;
                if src.len() < co * k {
                    return Err(Error::invalid(format!(
                        "conv weight {} has {} values, expected {}",
                        t.name,
                        src.len(),
                        co * k
                    )));
                }
                for o in 0..co {
                    let mut row = vec![0f32; k];
                    for cc in 0..ci {
                        for y in 0..kh {
                            for x in 0..kw {
                                row[(y * kw + x) * ci + cc] = src[((o * ci + cc) * kh + y) * kw + x];
                            }
                        }
                    }
                    write_values_at(&buf, (o as u64) * (k as u64) * wes, &row, h);
                }
                result_shape = vec![co, kh, kw, ci];
            }
            Kind::Linear => {
                let rows = *shape.first().ok_or_else(|| Error::invalid("linear weight has no dimensions"))?;
                if rows == 0 || !t.numel().is_multiple_of(rows) {
                    return Err(Error::invalid(format!(
                        "linear weight {} of shape {:?} does not divide into rows",
                        t.name, shape
                    )));
                }
                let k = t.numel() / rows;
                let total = t.numel();
                if h && t.dtype == DType::F16 && t.data.len() == total * 2 {
                    // Java's fast path: an F16 tensor with no computed reader is copied as raw half bytes.
                    buf.write_bytes(0, &t.data.as_slice()[..total * 2]);
                } else {
                    const CHUNK: usize = 1 << 22;
                    let mut tmp = vec![0f32; total.min(CHUNK)];
                    let mut off = 0usize;
                    while off < total {
                        let len = (total - off).min(CHUNK);
                        t.to_float(off, &mut tmp[..len])?;
                        write_values_at(&buf, (off as u64) * wes, &tmp[..len], h);
                        off += len;
                    }
                }
                result_shape = vec![rows, k];
            }
            Kind::Vector => {
                let src = t.to_float_vec()?;
                write_values(&buf, &src, false);
                result_shape = shape;
            }
        }
        let storage = MetalStorage::new(self.gpu.clone(), buf, h, true, size);
        Tensor::metal(result_shape, storage)
    }

    fn linear(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        residual: Option<&Tensor>,
        act: Act,
    ) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("linear: input tensor has no shape"));
        }
        if w.rank() != 2 || w.dim(1) != x.last() {
            return Err(Error::invalid(format!(
                "linear: input {:?} does not fit weight {:?}",
                x.shape(),
                w.shape()
            )));
        }
        let rows = x.rows();
        let k = x.last();
        let n = w.dim(0);
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = n;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &shape, self.half, false)?;
        self.gemm(&mut inner, x, w, &out, bias, residual, act, rows, n, k)?;
        Ok(out)
    }

    fn conv2d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_t: usize,
        pad_l: usize,
        pad_b: usize,
        pad_r: usize,
        chan_bias: Option<&Tensor>,
        residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        if x.rank() != 4 || w.rank() != 4 {
            return Err(Error::invalid("conv2d expects [B,H,W,C] input and [Co,kh,kw,Ci] weight"));
        }
        let (b, h, wd, ci) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let (co, kh, kw, wci) = (w.dim(0), w.dim(1), w.dim(2), w.dim(3));
        if wci != ci {
            return Err(Error::invalid(format!(
                "conv2d: input {:?} does not fit weight {:?}",
                x.shape(),
                w.shape()
            )));
        }
        if stride == 0 {
            return Err(Error::invalid("conv2d: stride must be at least 1"));
        }
        if h + pad_t + pad_b < kh || wd + pad_l + pad_r < kw {
            return Err(Error::invalid(format!(
                "conv2d: padded input {}x{} is smaller than kernel {kh}x{kw}",
                h + pad_t + pad_b,
                wd + pad_l + pad_r
            )));
        }
        let ho = (h + pad_t + pad_b - kh) / stride + 1;
        let wo = (wd + pad_l + pad_r - kw) / stride + 1;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &[b, ho, wo, co], self.half, false)?;
        if kh == 1
            && kw == 1
            && stride == 1
            && pad_t == 0
            && pad_l == 0
            && pad_b == 0
            && pad_r == 0
            && chan_bias.is_none()
            && ci % 8 == 0
        {
            self.gemm(&mut inner, x, w, &out, bias, residual, Act::None, b * h * wd, co, ci)?;
            return Ok(out);
        }
        self.conv_kernel(
            &mut inner, x, w, &out, bias, chan_bias, residual, b, h, wd, ci, ho, wo, co, kh, kw, stride,
            pad_t, pad_l, 0,
        )?;
        Ok(out)
    }

    fn upsample_conv(&self, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        if x.rank() != 4 || w.rank() != 4 {
            return Err(Error::invalid("upsampleConv expects [B,H,W,C] input and [Co,kh,kw,Ci] weight"));
        }
        let b = x.dim(0);
        let h = x.dim(1) * 2;
        let wd = x.dim(2) * 2;
        let ci = x.dim(3);
        let co = w.dim(0);
        if w.dim(1) != 3 || w.dim(2) != 3 || w.dim(3) != ci {
            return Err(Error::invalid(format!(
                "upsampleConv: input {:?} does not fit weight {:?}",
                x.shape(),
                w.shape()
            )));
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &[b, h, wd, co], self.half, false)?;
        self.conv_kernel(
            &mut inner, x, w, &out, bias, None, None, b, h, wd, ci, h, wd, co, 3, 3, 1, 1, 1, 1,
        )?;
        Ok(out)
    }

    fn group_norm_samples(
        &self,
        x: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        groups: usize,
        eps: f32,
        with_silu: bool,
        samples: usize,
    ) -> Result<Tensor> {
        let b = samples;
        if x.shape().is_empty() {
            return Err(Error::invalid("groupNorm: empty tensor shape"));
        }
        let c = x.last();
        let rows = x.rows();
        if b == 0 || !rows.is_multiple_of(b) {
            return Err(Error::invalid(format!(
                "groupNormalization: {rows} rows are not divisible into {b} samples"
            )));
        }
        let hw = rows / b;
        if groups == 0 || !c.is_multiple_of(groups) {
            return Err(Error::invalid(format!(
                "groupNormalization: {c} channels are not divisible into {groups} groups"
            )));
        }
        let gs = c / groups;
        Self::check_min("gamma", gamma, c)?;
        Self::check_min("beta", beta, c)?;
        let xb = Self::buffer(x, "groupNorm x")?;
        let gb = Self::buffer(gamma, "groupNorm gamma")?;
        let bb = Self::buffer(beta, "groupNorm beta")?;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let ob = Self::buffer(&out, "groupNorm out")?;
        if (hw as u64) * (c as u64) <= 65536 || !c.is_multiple_of(4) || self.gpu.simple_norm {
            let params = p(DiffusionParams::Norm)
                .i(fi(c))
                .i(fi(hw))
                .i(fi(groups))
                .f(eps)
                .i(flag(with_silu))
                .i(0)
                .done();
            self.gpu.run(
                &mut inner,
                &self.kernel("df_groupnorm"),
                &[xb, gb, bb, ob],
                &[0; 4],
                &params,
                [fi(groups), fi(b), 1],
                256,
            )?;
            return Ok(out);
        }
        let chunk_pix = (16384 / gs).max(1).max(hw.div_ceil(128));
        let chunks = hw.div_ceil(chunk_pix);
        let part_n = (b as u64) * (groups as u64) * (chunks as u64) * 2;
        let stats_n = (b as u64) * (groups as u64) * 2;
        let part = self.alloc_floats_locked(&mut inner, part_n)?;
        let stats = self.alloc_floats_locked(&mut inner, stats_n)?;
        let pb = Self::buffer(&part, "groupNorm part")?;
        let sb = Self::buffer(&stats, "groupNorm stats")?;
        let params = p(DiffusionParams::Gn)
            .i(fi(c))
            .i(fi(hw))
            .i(fi(groups))
            .f(eps)
            .i(flag(with_silu))
            .i(fi(chunk_pix))
            .i(fi(chunks))
            .i(fi(b))
            .done();
        self.gpu.run(
            &mut inner,
            &self.kernel("df_gn_stats"),
            &[xb, pb],
            &[0; 2],
            &params,
            [fi(chunks), fi(groups), fi(b)],
            256,
        )?;
        self.gpu.run(
            &mut inner,
            "df_gn_combine",
            &[pb, sb],
            &[0; 2],
            &params,
            [fi(groups), fi(b), 1],
            1,
        )?;
        let total = (b as u64) * (hw as u64) * (c as u64) / 4;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_gn_apply"),
            &[xb, sb, gb, bb, ob],
            &[0; 5],
            &params,
            [cdiv(total, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        gamma: Option<&Tensor>,
        beta: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("layerNorm: empty tensor shape"));
        }
        if gamma.is_some() != beta.is_some() {
            return Err(Error::invalid("layerNorm: gamma and beta must be given together (or neither)"));
        }
        let c = x.last();
        let rows = x.rows();
        if let Some(g) = gamma {
            Self::check_min("gamma", g, c)?;
        }
        if let Some(b) = beta {
            Self::check_min("beta", b, c)?;
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let xb = Self::buffer(x, "layerNorm x")?;
        let ob = Self::buffer(&out, "layerNorm out")?;
        let gb = match gamma {
            Some(g) => Self::buffer(g, "layerNorm gamma")?,
            None => ob,
        };
        let bb = match beta {
            Some(b) => Self::buffer(b, "layerNorm beta")?,
            None => ob,
        };
        let params = p(DiffusionParams::Norm)
            .i(fi(c))
            .i(fi(rows))
            .i(1)
            .f(eps)
            .i(0)
            .i(flag(gamma.is_some()))
            .done();
        self.gpu.run(
            &mut inner,
            &self.kernel("df_layernorm"),
            &[xb, gb, bb, ob],
            &[0; 4],
            &params,
            [cdiv(rows as u64, 8), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, causal: bool) -> Result<Tensor> {
        if q.shape().is_empty() || k.shape().is_empty() || v.shape().is_empty() {
            return Err(Error::invalid("attention: empty tensor shape"));
        }
        let batch = q.dim(0);
        if batch == 0 {
            return Err(Error::invalid("attention: batch is zero"));
        }
        if k.dim(0) != batch || v.dim(0) != batch {
            return Err(Error::invalid(format!(
                "attention: q {:?}, k {:?}, v {:?} disagree",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let lq = q.rows() / batch;
        let lk = k.rows() / batch;
        if v.rows() / batch != lk {
            return Err(Error::invalid(format!(
                "attention: q {:?}, k {:?}, v {:?} disagree",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        let dm = q.last();
        if k.last() != dm || v.last() != dm {
            return Err(Error::invalid("attention: feature widths differ"));
        }
        if heads == 0 || !dm.is_multiple_of(heads) {
            return Err(Error::invalid(format!(
                "attention: {dm} features are not divisible into {heads} heads"
            )));
        }
        let hd = dm / heads;
        let scale = (1.0 / (hd as f64).sqrt()) as f32;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, q.shape(), self.half, false)?;
        if self.gpu.flash && flash_width(hd) && dm.is_multiple_of(4) {
            let params = p(DiffusionParams::Flash)
                .i(fi(heads))
                .i(fi(lq))
                .i(fi(lk))
                .i(fi(dm))
                .i(fi(dm))
                .i(fi(dm))
                .i(fi(dm))
                .f(scale)
                .i(flag(causal))
                .done();
            let qb = Self::buffer(q, "attention q")?;
            let kb = Self::buffer(k, "attention k")?;
            let vb = Self::buffer(v, "attention v")?;
            let ob = Self::buffer(&out, "attention out")?;
            let grid = [fi(heads), cdiv(lq as u64, 32), fi(batch)];
            self.gpu.run(
                &mut inner,
                &format!("df_flash_d{}{}", hd, self.sfx),
                &[qb, kb, vb, ob],
                &[0; 4],
                &params,
                grid,
                128,
            )?;
            return Ok(out);
        }
        self.naive_attention(&mut inner, q, k, v, &out, batch, heads, lq, lk, hd, scale, causal)?;
        Ok(out)
    }

    fn geglu(&self, x: &Tensor) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("geglu: empty tensor shape"));
        }
        let c2 = x.last();
        if !c2.is_multiple_of(2) {
            return Err(Error::invalid(format!("geglu: last dimension {c2} is odd")));
        }
        let n = c2 / 2;
        let mut shape = x.shape().to_vec();
        *shape.last_mut().unwrap() = n;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &shape, self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(n))
            .i(0)
            .i(0)
            .i(0)
            .done();
        let xb = Self::buffer(x, "geglu x")?;
        let ob = Self::buffer(&out, "geglu out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_geglu"),
            &[xb, ob],
            &[0; 2],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.shape() != b.shape() {
            return Err(Error::invalid(format!(
                "add: shapes {:?} and {:?} differ",
                a.shape(),
                b.shape()
            )));
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, a.shape(), self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew).l(total as i64).i(0).i(0).i(0).i(0).done();
        let ab = Self::buffer(a, "add a")?;
        let bb = Self::buffer(b, "add b")?;
        let ob = Self::buffer(&out, "add out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_add"),
            &[ab, bb, ob],
            &[0; 3],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn silu(&self, x: &Tensor) -> Result<Tensor> {
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew).l(total as i64).i(0).i(0).i(0).i(0).done();
        let xb = Self::buffer(x, "silu x")?;
        let ob = Self::buffer(&out, "silu out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_silu"),
            &[xb, ob],
            &[0; 2],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn upsample2x(&self, x: &Tensor) -> Result<Tensor> {
        if x.rank() != 4 {
            return Err(Error::invalid("upsample2x expects [B,H,W,C]"));
        }
        let (b, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &[b, h * 2, w * 2, c], self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(h))
            .i(fi(w))
            .i(fi(c))
            .i(0)
            .done();
        let xb = Self::buffer(x, "upsample2x x")?;
        let ob = Self::buffer(&out, "upsample2x out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_upsample2x"),
            &[xb, ob],
            &[0; 2],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn concat(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.shape().is_empty() || b.shape().is_empty() {
            return Err(Error::invalid("concat: empty tensor shape"));
        }
        let ca = a.last();
        let cb = b.last();
        if a.rows() != b.rows() {
            return Err(Error::invalid(format!(
                "concat: {} rows vs {} rows",
                a.rows(),
                b.rows()
            )));
        }
        let mut shape = a.shape().to_vec();
        *shape.last_mut().unwrap() = ca + cb;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &shape, self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(ca))
            .i(fi(cb))
            .i(0)
            .i(0)
            .done();
        let ab = Self::buffer(a, "concat a")?;
        let bb = Self::buffer(b, "concat b")?;
        let ob = Self::buffer(&out, "concat out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_concat"),
            &[ab, bb, ob],
            &[0; 3],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn swap_axes(&self, x: &Tensor, outer: usize, d1: usize, d2: usize, shape: &[usize]) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("swapAxes: empty tensor shape"));
        }
        let c = x.last();
        let total_in = outer
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .and_then(|v| v.checked_mul(c));
        if total_in != Some(x.numel()) {
            return Err(Error::invalid(format!(
                "swapAxes: {outer}x{d1}x{d2}x{c} does not fit {:?}",
                x.shape()
            )));
        }
        if shape_numel(shape)? != x.numel() {
            return Err(Error::invalid(format!(
                "swapAxes: shape {shape:?} does not have {} elements",
                x.numel()
            )));
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, shape, self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(d1))
            .i(fi(d2))
            .i(fi(c))
            .i(0)
            .done();
        let xb = Self::buffer(x, "swapAxes x")?;
        let ob = Self::buffer(&out, "swapAxes out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_swap_axes"),
            &[xb, ob],
            &[0; 2],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn rms_norm(&self, x: &Tensor, gamma: Option<&Tensor>, eps: f32) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("rmsNorm: empty tensor shape"));
        }
        let c = x.last();
        let rows = x.rows();
        if let Some(g) = gamma {
            Self::check_min("gamma", g, c)?;
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let xb = Self::buffer(x, "rmsNorm x")?;
        let ob = Self::buffer(&out, "rmsNorm out")?;
        let gb = match gamma {
            Some(g) => Self::buffer(g, "rmsNorm gamma")?,
            None => ob,
        };
        let params = p(DiffusionParams::Norm)
            .i(fi(c))
            .i(fi(rows))
            .i(1)
            .f(eps)
            .i(0)
            .i(flag(gamma.is_some()))
            .done();
        self.gpu.run(
            &mut inner,
            &self.kernel("df_rmsnorm"),
            &[xb, gb, ob],
            &[0; 3],
            &params,
            [cdiv(rows as u64, 8), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, heads: usize, period: usize) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("rope: empty tensor shape"));
        }
        let dm = x.last();
        if heads == 0 || !dm.is_multiple_of(heads) {
            return Err(Error::invalid(format!(
                "rope: {dm} features are not divisible into {heads} heads"
            )));
        }
        let hd = dm / heads;
        if !hd.is_multiple_of(2) {
            return Err(Error::invalid(format!("rope: head width {hd} is odd")));
        }
        let half = hd / 2;
        Self::check_min("cos", cos, period * half)?;
        Self::check_min("sin", sin, period * half)?;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let pairs = out.numel() / 2;
        let params = p(DiffusionParams::Ew)
            .l(pairs as i64)
            .i(fi(heads))
            .i(fi(half))
            .i(fi(period))
            .i(0)
            .done();
        let xb = Self::buffer(x, "rope x")?;
        let cb = Self::buffer(cos, "rope cos")?;
        let sb = Self::buffer(sin, "rope sin")?;
        let ob = Self::buffer(&out, "rope out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_rope"),
            &[xb, cb, sb, ob],
            &[0; 4],
            &params,
            [cdiv(pairs as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn modulate(
        &self,
        x: &Tensor,
        tproj: &Tensor,
        table: &Tensor,
        spec: &[i32],
        batch: usize,
    ) -> Result<Tensor> {
        if spec.len() < 5 || batch == 0 || x.shape().is_empty() {
            return Err(Error::invalid("modulate: spec needs 5 entries and batch > 0"));
        }
        let c = x.last();
        let rows = x.rows();
        if !rows.is_multiple_of(batch) {
            return Err(Error::invalid(format!(
                "modulate: {rows} rows are not divisible into {batch} batch items"
            )));
        }
        let per = rows / batch;
        let (stride, t_scale, t_shift, tab_scale, tab_shift) =
            (spec[0], spec[1], spec[2], spec[3], spec[4]);
        if c > 0 {
            let max_tab = i64::from(tab_scale.max(tab_shift)) + c as i64 - 1;
            if tab_scale < 0
                || tab_shift < 0
                || max_tab >= table.numel() as i64
            {
                return Err(Error::invalid("modulate: modulation index out of range"));
            }
            let max_tp = (batch as i64 - 1) * i64::from(stride)
                + i64::from(t_scale.max(t_shift))
                + c as i64
                - 1;
            if t_scale < 0
                || t_shift < 0
                || stride < 0
                || max_tp >= tproj.numel() as i64
            {
                return Err(Error::invalid("modulate: modulation index out of range"));
            }
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Mod)
            .l(total as i64)
            .i(fi(c))
            .i(fi(per))
            .i(stride)
            .i(t_scale)
            .i(t_shift)
            .i(tab_scale)
            .i(tab_shift)
            .done();
        let xb = Self::buffer(x, "modulate x")?;
        let tb = Self::buffer(tproj, "modulate tproj")?;
        let tab = Self::buffer(table, "modulate table")?;
        let ob = Self::buffer(&out, "modulate out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_modulate"),
            &[xb, tb, tab, ob],
            &[0; 4],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn gated_add(
        &self,
        res: &Tensor,
        y: &Tensor,
        tproj: &Tensor,
        table: &Tensor,
        tproj_stride: usize,
        tproj_offset: usize,
        table_offset: usize,
        batch: usize,
    ) -> Result<Tensor> {
        if batch == 0 || res.shape() != y.shape() || res.shape().is_empty() {
            return Err(Error::invalid("gatedAdd: shapes differ or batch is zero"));
        }
        let c = res.last();
        let rows = res.rows();
        if !rows.is_multiple_of(batch) {
            return Err(Error::invalid(format!(
                "gatedAdd: {rows} rows are not divisible into {batch} batch items"
            )));
        }
        let per = rows / batch;
        if c > 0 {
            let max_ti = (batch as u64 - 1) * (tproj_stride as u64) + tproj_offset as u64 + c as u64 - 1;
            if max_ti >= tproj.numel() as u64 || table_offset as u64 + c as u64 > table.numel() as u64 {
                return Err(Error::invalid("gatedAdd: modulation index out of range"));
            }
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, res.shape(), self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Mod)
            .l(total as i64)
            .i(fi(c))
            .i(fi(per))
            .i(fi(tproj_stride))
            .i(fi(tproj_offset))
            .i(fi(table_offset))
            .i(0)
            .i(0)
            .done();
        let rb = Self::buffer(res, "gatedAdd res")?;
        let yb = Self::buffer(y, "gatedAdd y")?;
        let tb = Self::buffer(tproj, "gatedAdd tproj")?;
        let tab = Self::buffer(table, "gatedAdd table")?;
        let ob = Self::buffer(&out, "gatedAdd out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_gated_add"),
            &[rb, yb, tb, tab, ob],
            &[0; 5],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn matrix(&self, data: Vec<f32>, kind: Kind, shape: &[usize]) -> Result<Tensor> {
        let n = shape_numel(shape)?;
        if n != data.len() {
            return Err(Error::invalid(format!(
                "matrix: shape {shape:?} has {n} elements, got {}",
                data.len()
            )));
        }
        let h = self.half && kind != Kind::Vector;
        let wes: u64 = if h { 2 } else { 4 };
        let bytes = (n as u64).saturating_mul(wes).max(16);
        let mut inner = self.gpu.lock_inner();
        let (buf, size) = self.gpu.new_persistent(&mut inner, bytes)?;
        write_values(&buf, &data, h);
        let storage = MetalStorage::new(self.gpu.clone(), buf, h, true, size);
        Tensor::metal(shape.to_vec(), storage)
    }

    fn frame_shift(&self, x: &Tensor, shift: usize) -> Result<Tensor> {
        if x.shape().is_empty() || x.dim(0) == 0 {
            return Err(Error::invalid("frameShift: tensor has no frames"));
        }
        let t = x.dim(0);
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let total = out.numel();
        let per = total / t;
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(per))
            .i(fi(shift))
            .i(0)
            .i(0)
            .done();
        let xb = Self::buffer(x, "frameShift x")?;
        let ob = Self::buffer(&out, "frameShift out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_frame_shift"),
            &[xb, ob],
            &[0; 2],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn rows(&self, x: &Tensor, start: usize, count: usize) -> Result<Tensor> {
        if x.shape().is_empty() || x.dim(0) == 0 {
            return Err(Error::invalid("rows: tensor has no first dimension"));
        }
        if start.checked_add(count).is_none_or(|end| end > x.dim(0)) {
            return Err(Error::invalid(format!(
                "rows: {count} rows from {start} exceed {}",
                x.dim(0)
            )));
        }
        let per = x.numel() / x.dim(0);
        let mut shape = x.shape().to_vec();
        shape[0] = count;
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &shape, self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(per))
            .i(fi(start))
            .i(0)
            .i(0)
            .done();
        let xb = Self::buffer(x, "rows x")?;
        let ob = Self::buffer(&out, "rows out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_rows"),
            &[xb, ob],
            &[0; 2],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn stack(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if a.shape().len() < 2 || b.shape().len() < 2 || a.shape()[1..] != b.shape()[1..] {
            return Err(Error::invalid("stack: trailing dimensions differ"));
        }
        let mut shape = a.shape().to_vec();
        shape[0] = a.dim(0) + b.dim(0);
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, &shape, self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(a.numel()))
            .i(0)
            .i(0)
            .i(0)
            .done();
        let ab = Self::buffer(a, "stack a")?;
        let bb = Self::buffer(b, "stack b")?;
        let ob = Self::buffer(&out, "stack out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_stack"),
            &[ab, bb, ob],
            &[0; 3],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn add_rows(&self, x: &Tensor, table: &Tensor, period: usize) -> Result<Tensor> {
        if x.shape().is_empty() {
            return Err(Error::invalid("addRows: empty tensor shape"));
        }
        let c = x.last();
        if period == 0 || table.numel() < period.saturating_mul(c) {
            return Err(Error::invalid("addRows: table is smaller than period x C"));
        }
        let mut inner = self.gpu.lock_inner();
        let out = self.alloc_locked(&mut inner, x.shape(), self.half, false)?;
        let total = out.numel();
        let params = p(DiffusionParams::Ew)
            .l(total as i64)
            .i(fi(c))
            .i(fi(period))
            .i(0)
            .i(0)
            .done();
        let xb = Self::buffer(x, "addRows x")?;
        let tb = Self::buffer(table, "addRows table")?;
        let ob = Self::buffer(&out, "addRows out")?;
        self.gpu.run(
            &mut inner,
            &self.kernel("df_add_rows"),
            &[xb, tb, ob],
            &[0; 3],
            &params,
            [cdiv(total as u64, 256), 1, 1],
            256,
        )?;
        Ok(out)
    }

    fn sync(&self) {
        let mut inner = self.gpu.lock_inner();
        if let Err(e) = self.gpu.sync_inner(&mut inner) {
            eprintln!("MetalOps.sync: {e}");
        }
    }

    fn trim(&self, keep_bytes: u64) {
        let mut inner = self.gpu.lock_inner();
        if let Err(e) = self.gpu.trim_locked(&mut inner, keep_bytes) {
            eprintln!("MetalOps.trim: {e}");
        }
    }
}
