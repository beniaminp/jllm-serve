//! Port of `diffusion/Ops.java` and `diffusion/Tn.java`: the operations the diffusion networks are built from, on one
//! device, and the tensor that carries shape and storage.
//!
//! Layout is the Java one: activations are channels-last (`[B, H, W, C]`, `[B, L, C]` or `[rows, C]`); a convolution
//! weight is `[Cout, kh, kw, Cin]` (the checkpoint stores `[Cout, Cin, kh, kw]` and `weight` transposes it while
//! loading) and a linear weight is `[out, in]`. Rust tensors own their storage (`Vec<f32>`), so there is no `free`:
//! the value drops when the network is done with it. The trait keeps the Java method set; `CpuOps` is the float32
//! reference implementation.

use std::fmt;
use std::sync::Arc;

use jllm_base::{Error, Result};

use super::metal_ops::MetalStorage;

/// Where a tensor's values live: host memory (the CPU ops) or a Metal buffer (the GPU ops).
#[derive(Clone)]
enum TensorStorage {
    Host(Arc<Vec<f32>>),
    Metal(Arc<MetalStorage>),
}

/// A tensor of the diffusion stack (Java `Tn`): shape and row-major float32 data, or a Metal buffer when it was
/// made by [`crate::diffusion::MetalOps`]. Clones share the storage (the Java code shares the tensor object too;
/// `free` becomes dropping the last handle).
#[derive(Clone)]
pub struct Tensor {
    shape: Vec<usize>,
    storage: TensorStorage,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.storage {
            TensorStorage::Host(d) => write!(f, "Tensor{:?}(host {} values)", self.shape, d.len()),
            TensorStorage::Metal(m) => write!(f, "Tensor{:?}(metal {} bytes)", self.shape, m.bytes()),
        }
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        if self.shape != other.shape {
            return false;
        }
        match (&self.storage, &other.storage) {
            (TensorStorage::Host(a), TensorStorage::Host(b)) => a == b,
            (TensorStorage::Metal(a), TensorStorage::Metal(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

fn shape_numel(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| Error::invalid(format!("tensor shape overflows: {shape:?}")))
}

impl Tensor {
    /// A tensor from shape and data, checking that the element counts agree.
    pub fn new(shape: impl Into<Vec<usize>>, data: Vec<f32>) -> Result<Tensor> {
        let shape = shape.into();
        let n = shape_numel(&shape)?;
        if n != data.len() {
            return Err(Error::invalid(format!(
                "tensor shape {shape:?} has {n} elements, got {}",
                data.len()
            )));
        }
        Ok(Tensor { shape, storage: TensorStorage::Host(Arc::new(data)) })
    }

    /// A zero-filled tensor of the given shape (`CpuOps.create`).
    pub fn zeros(shape: impl Into<Vec<usize>>) -> Result<Tensor> {
        let shape = shape.into();
        let n = shape_numel(&shape)?;
        if n > i32::MAX as usize - 16 {
            return Err(Error::invalid(format!("tensor too large: {shape:?}")));
        }
        Ok(Tensor { shape, storage: TensorStorage::Host(Arc::new(vec![0.0; n])) })
    }

    /// A tensor backed by a Metal buffer (used by `MetalOps`).
    pub(crate) fn metal(shape: impl Into<Vec<usize>>, storage: MetalStorage) -> Result<Tensor> {
        let shape = shape.into();
        shape_numel(&shape)?;
        Ok(Tensor { shape, storage: TensorStorage::Metal(Arc::new(storage)) })
    }

    /// The Metal storage, or `None` for a host tensor.
    pub(crate) fn metal_storage(&self) -> Option<&Arc<MetalStorage>> {
        match &self.storage {
            TensorStorage::Metal(m) => Some(m),
            TensorStorage::Host(_) => None,
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        match &self.storage {
            TensorStorage::Host(d) => d,
            TensorStorage::Metal(_) => panic!(
                "tensor {:?} lives on the Metal device; read it through Ops::download",
                self.shape
            ),
        }
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        match &mut self.storage {
            TensorStorage::Host(d) => Arc::make_mut(d).as_mut_slice(),
            TensorStorage::Metal(_) => panic!(
                "tensor {:?} lives on the Metal device; read it through Ops::download",
                self.shape
            ),
        }
    }

    pub fn into_data(self) -> Vec<f32> {
        match self.storage {
            TensorStorage::Host(d) => Arc::try_unwrap(d).unwrap_or_else(|a| (*a).clone()),
            TensorStorage::Metal(_) => panic!(
                "tensor {:?} lives on the Metal device; read it through Ops::download",
                self.shape
            ),
        }
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }

    /// Size of the last dimension (channels, or the feature width of a token sequence).
    pub fn last(&self) -> usize {
        *self.shape.last().expect("a tensor has at least one dimension")
    }

    /// Product of all dimensions but the last: the number of pixels of an image batch, or of tokens.
    pub fn rows(&self) -> usize {
        self.numel() / self.last()
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// What a weight is (Java `Ops.Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `[out, in]`, used as `x · Wᵀ`.
    Linear,
    /// diffusers `[Cout, Cin, kh, kw]` stored as `[Cout, kh, kw, Cin]`.
    Conv,
    /// a float32 vector (bias, norm scale); also used for tables.
    Vector,
}

/// An activation fused into `linear` (Java `Ops.Act`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    Silu,
    Gelu,
    QuickGelu,
    GeluTanh,
}

/// Either a borrowed device (`ClipText::new(&ops, …)`) or one owned through an `Arc` for a self-contained pipeline.
/// Dereferences to `dyn Ops`, so the network code is unchanged.
pub(crate) enum OpsRef<'a> {
    Borrowed(&'a dyn Ops),
    Owned(Arc<dyn Ops + 'a>),
}

impl<'a> OpsRef<'a> {
    pub(crate) fn as_ops(&self) -> &(dyn Ops + 'a) {
        match self {
            OpsRef::Borrowed(o) => *o,
            OpsRef::Owned(a) => &**a,
        }
    }
}

impl<'a> std::ops::Deref for OpsRef<'a> {
    type Target = dyn Ops + 'a;
    fn deref(&self) -> &Self::Target {
        self.as_ops()
    }
}

/// The operations the diffusion networks are built from (Java `Ops`).
///
/// Rust errors replace the Java exceptions; `InputStream`-free signatures keep the same order of arguments. Ops never
/// modify their inputs.
#[allow(clippy::too_many_arguments)]
pub trait Ops: Sync + Send {
    fn name(&self) -> &str;

    /// True when activations and weights are float16 in memory (arithmetic is float32 inside the kernels).
    fn half(&self) -> bool;

    /// A new tensor with unspecified contents.
    fn create(&self, shape: &[usize]) -> Result<Tensor>;

    /// A new activation holding `data` (float32 on the host).
    fn upload(&self, data: Vec<f32>, shape: &[usize]) -> Result<Tensor>;

    /// The contents as float32 (waits for the device).
    fn download(&self, t: &Tensor) -> Vec<f32>;

    /// A persistent float32 vector or table made from host data.
    fn vector(&self, data: Vec<f32>, shape: &[usize]) -> Result<Tensor>;

    /// Loads a checkpoint tensor as a weight of the given kind (converted to this device's format).
    fn weight(&self, t: &jllm_formats::safetensors::Tensor, kind: Kind) -> Result<Tensor>;

    /// `act(x · Wᵀ + bias) + residual` for `x [rows, K]`, `w [N, K]`.
    fn linear(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        residual: Option<&Tensor>,
        act: Act,
    ) -> Result<Tensor>;

    /// Convolution on `x [B, H, W, Cin]` with `w [Cout, kh, kw, Cin]`.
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
    ) -> Result<Tensor>;

    /// Group normalisation over `[B, H, W, C]` (or `[B, L, C]`), optionally followed by SiLU.
    fn group_norm(
        &self,
        x: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        groups: usize,
        eps: f32,
        silu: bool,
    ) -> Result<Tensor> {
        self.group_norm_samples(x, gamma, beta, groups, eps, silu, x.dim(0))
    }

    /// Group normalisation reading the tensor as `samples` independent items of `rows / samples` positions each.
    fn group_norm_samples(
        &self,
        x: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        groups: usize,
        eps: f32,
        silu: bool,
        samples: usize,
    ) -> Result<Tensor>;

    /// Layer normalisation over the last dimension.
    fn layer_norm(
        &self,
        x: &Tensor,
        gamma: Option<&Tensor>,
        beta: Option<&Tensor>,
        eps: f32,
    ) -> Result<Tensor>;

    /// Scaled dot-product attention per batch and head.
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, heads: usize, causal: bool) -> Result<Tensor>;

    /// `x[:, :n] · gelu(x[:, n:])` for `x [rows, 2n]`.
    fn geglu(&self, x: &Tensor) -> Result<Tensor>;

    /// `a + b` (same shape).
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    fn silu(&self, x: &Tensor) -> Result<Tensor>;

    /// Nearest-neighbour upsampling of `[B, H, W, C]` by 2.
    fn upsample2x(&self, x: &Tensor) -> Result<Tensor>;

    /// Nearest-neighbour 2x upsampling followed by a 3x3 convolution with padding 1.
    fn upsample_conv(&self, x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let big = self.upsample2x(x)?;
        self.conv2d(&big, w, bias, 1, 1, 1, 1, 1, None, None)
    }

    /// Concatenation along the channel dimension of two `[B, H, W, *]` tensors.
    fn concat(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// Swap two axes of `[outer, d1, d2, C]`, returning the given shape.
    fn swap_axes(&self, x: &Tensor, outer: usize, d1: usize, d2: usize, shape: &[usize]) -> Result<Tensor>;

    /// RMS normalisation over the last dimension.
    fn rms_norm(&self, x: &Tensor, gamma: Option<&Tensor>, eps: f32) -> Result<Tensor>;

    /// Rotary position embedding on `x [rows, heads·hd]`.
    fn rope(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, heads: usize, period: usize) -> Result<Tensor>;

    /// Adaptive layer-norm modulation of `x [B, L, C]`.
    fn modulate(&self, x: &Tensor, tproj: &Tensor, table: &Tensor, spec: &[i32], batch: usize) -> Result<Tensor>;

    /// `res + y · gate` with `gate[c] = table[tableOffset + c] + tproj[b·tprojStride + tprojOffset + c]`.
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
    ) -> Result<Tensor>;

    /// A weight of the given kind from host data already in its final layout.
    fn matrix(&self, data: Vec<f32>, kind: Kind, shape: &[usize]) -> Result<Tensor>;

    /// `[T, ...]`: `out[t] = x[t - shift]`, zero for `t < shift`.
    fn frame_shift(&self, x: &Tensor, shift: usize) -> Result<Tensor>;

    /// `count` entries of the first dimension of `x` from `start`.
    fn rows(&self, x: &Tensor, start: usize, count: usize) -> Result<Tensor>;

    /// Concatenation along the first dimension of two tensors with equal trailing dimensions.
    fn stack(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;

    /// `out[r, :] = x[r, :] + table[r mod period, :]`.
    fn add_rows(&self, x: &Tensor, table: &Tensor, period: usize) -> Result<Tensor>;

    /// Waits until everything submitted has finished (a no-op on the CPU).
    fn sync(&self) {}

    /// Releases pooled scratch memory beyond `keep_bytes` (a no-op on the CPU).
    fn trim(&self, _keep_bytes: u64) {}
}
