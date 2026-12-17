//! Port of `diffusion/Devices.java`: the compute devices of a diffusion pipeline. The diffusion networks are written
//! against [`Ops`]; this holds one device for the transformer / UNet and one for the VAE (SDXL's VAE runs in float32 on
//! the GPU), plus a human-readable description.
//!
//! Only the CPU float32 device exists in this build. The Metal backend (`MetalOps`) is work package D7; an explicit
//! `metal` request returns [`Error::Unsupported`] naming that package instead of silently pretending to use the GPU.
//! `auto` falls back to the CPU, as Java does when Metal is not available.
//!
//! Rust owns the device through an `Arc<dyn Ops>` and the networks hold that handle (instead of Java's
//! `AutoCloseable` owner), so a pipeline owns its devices and drops them with its fields.

#![forbid(unsafe_code)]

use std::sync::Arc;

use jllm_base::{Error, Result};

use super::cpu_ops::CpuOps;
use super::ops::Ops;

/// The devices of one pipeline (Java `Devices`). Rust owns the `Arc`s; dropping the last handle replaces `close`.
#[derive(Clone)]
pub struct Devices {
    main: Arc<dyn Ops>,
    vae: Arc<dyn Ops>,
    description: String,
}

impl Devices {
    /// The Java public constructor: explicit devices and a description.
    pub fn new(main: Arc<dyn Ops>, vae: Arc<dyn Ops>, description: impl Into<String>) -> Devices {
        Devices { main, vae, description: description.into() }
    }

    /// CPU in float32 (`Devices.cpu`).
    pub fn cpu() -> Devices {
        let ops: Arc<dyn Ops> = Arc::new(CpuOps::new());
        Devices::new(Arc::clone(&ops), ops, "cpu float32")
    }

    /// CPU in float32 with a given thread-pool size.
    pub fn cpu_with_threads(threads: usize) -> Devices {
        let ops: Arc<dyn Ops> = Arc::new(CpuOps::with_threads(threads));
        Devices::new(ops.clone(), ops, "cpu float32")
    }

    /// `Devices.open(backend, precision, xl)`:
    ///
    /// * `backend = "auto"` or `"cpu"` -> CPU float32 (the Metal path of `auto` is WP D7 and not ported, so auto falls
    ///   back to the CPU like Java without a GPU library);
    /// * `backend = "metal"` -> `Error::Unsupported` naming WP D7, never a fake success.
    ///
    /// `precision` and `xl` are accepted for the call-site compatibility of the Java signature; on the CPU they have
    /// no effect, exactly as in Java.
    pub fn open(backend: &str, _precision: &str, _xl: bool) -> Result<Devices> {
        let b = backend.to_ascii_lowercase();
        if b == "metal" {
            return Err(Error::Unsupported(
                "the Metal backend for diffusion (MetalOps) is WP D7, which is not ported yet".into(),
            ));
        }
        Ok(Devices::cpu())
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

    /// Bytes held on the device: the Rust CPU device keeps weights in their ordinary `[N, K]` layout, so (like
    /// [`CpuOps::weight_bytes`]) this is zero; the GPU budget is D7's.
    pub fn memory_bytes(&self) -> u64 {
        0
    }
}
