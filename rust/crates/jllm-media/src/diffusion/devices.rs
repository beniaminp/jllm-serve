//! Port of `diffusion/Devices.java`: the compute devices of a pipeline — where the text encoders and the UNet run
//! (`main`) and where the VAE runs (`vae`, float32 for SDXL-type models because their VAE overflows in half).
//!
//! Java's `Devices` owns an `AutoCloseable` owner and exposes `main()` / `vae()` / `description()` /
//! `memoryBytes()`. Here the devices are `Arc<dyn Ops>` (the networks borrow `&dyn Ops`), and closing is
//! [`Devices::close`] (sync and trim) or simply dropping the struct.

#![forbid(unsafe_code)]

use std::sync::Arc;

use jllm_base::{Error, Result};
use jllm_metal::OpenOptions;

use super::cpu_ops::CpuOps;
use super::metal_ops::{Gpu, MetalOps, MetalOpsConfig};
use super::ops::Ops;

/// The compute devices of a pipeline (Java `Devices`).
#[derive(Clone)]
pub struct Devices {
    main: Arc<dyn Ops>,
    vae: Arc<dyn Ops>,
    description: String,
    main_metal: Option<Arc<MetalOps>>,
}

impl Devices {
    /// A devices pair with an arbitrary owner (the Java constructor used by D4's pipeline).
    pub fn new(main: Arc<dyn Ops>, vae: Arc<dyn Ops>, description: impl Into<String>) -> Devices {
        Devices { main, vae, description: description.into(), main_metal: None }
    }

    pub(crate) fn metal(
        main: Arc<MetalOps>,
        vae: Arc<dyn Ops>,
        description: String,
        _gpu: Arc<Gpu>,
    ) -> Devices {
        let main_dyn: Arc<dyn Ops> = main.clone();
        Devices { main: main_dyn, vae, description, main_metal: Some(main) }
    }

    /// Bytes held on the device: GPU buffer bytes (weights, pooled scratch, live activations), or 0 on the CPU
    /// (the CPU stores no packed off-heap weight bytes here).
    pub fn memory_bytes(&self) -> u64 {
        self.main_metal.as_ref().map_or(0, |m| m.live_bytes())
    }

    pub fn live_bytes(&self) -> u64 {
        self.main_metal.as_ref().map_or(0, |m| m.live_bytes())
    }

    pub fn peak_bytes(&self) -> u64 {
        self.main_metal.as_ref().map_or(0, |m| m.peak_bytes())
    }

    pub fn profile_report(&self) -> String {
        self.main_metal.as_ref().map_or_else(String::new, |m| m.profile_report())
    }

    pub fn reset_profile(&self) {
        if let Some(m) = &self.main_metal {
            m.reset_profile();
        }
    }

    pub fn profile_enabled(&self) -> bool {
        self.main_metal.as_ref().is_some_and(|m| m.profile_enabled())
    }

    /// CPU in float32 (Java `Devices.cpu`).
    pub fn cpu() -> Devices {
        let ops: Arc<dyn Ops> = Arc::new(CpuOps::new());
        Devices::new(Arc::clone(&ops), ops, "cpu float32")
    }

    /// CPU in float32 with a given thread-pool size.
    pub fn cpu_with_threads(threads: usize) -> Devices {
        let ops: Arc<dyn Ops> = Arc::new(CpuOps::with_threads(threads));
        Devices::new(ops.clone(), ops, "cpu float32")
    }

    /// Opens the selected backend (Java `Devices.open(backend, precision, xl)`): `auto`, `metal` or `cpu`;
    /// `precision` is `auto`, `f16` or `f32`; `xl` keeps the VAE float32 on the GPU. Accepts both `&str` and
    /// `Option<&str>` for the Java null defaults.
    pub fn open<'a, B: Into<Option<&'a str>>, P: Into<Option<&'a str>>>(
        backend: B,
        precision: P,
        xl: bool,
    ) -> Result<Devices> {
        let backend = backend.into();
        let precision = precision.into();
        Devices::open_with(&OpenOptions::default(), &MetalOpsConfig::from_env(), backend, precision, xl)
    }

    /// [`open`](Self::open) with explicit device selection and tunables.
    pub fn open_with(
        opts: &OpenOptions,
        cfg: &MetalOpsConfig,
        backend: Option<&str>,
        precision: Option<&str>,
        xl: bool,
    ) -> Result<Devices> {
        let b = backend.unwrap_or("auto").to_lowercase();
        let want_metal = b == "metal" || (b == "auto" && jllm_metal::metal::available(opts));
        if !want_metal {
            if b == "metal" {
                return Err(Error::invalid("the Metal backend is not available on this machine"));
            }
            return Ok(Devices::cpu());
        }
        MetalOps::open_with(opts, cfg, precision, xl)
    }

    pub fn main(&self) -> &dyn Ops {
        self.main.as_ref()
    }

    pub fn main_arc(&self) -> Arc<dyn Ops> {
        self.main.clone()
    }

    pub fn vae(&self) -> &dyn Ops {
        self.vae.as_ref()
    }

    pub fn vae_arc(&self) -> Arc<dyn Ops> {
        self.vae.clone()
    }

    pub fn description(&self) -> &str {
        &self.description
    }

    /// Waits for queued work and releases pooled scratch buffers (Java `Devices.close`; the owners are `Arc`s and
    /// drop with the last handle).
    pub fn close(&mut self) {
        self.main.sync();
        self.vae.sync();
        self.main.trim(0);
        self.vae.trim(0);
    }
}
