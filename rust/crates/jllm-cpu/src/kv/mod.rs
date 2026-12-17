//! Port of `cpu/KvCache.java`, `cpu/KvQ4Sim.java` and `cpu/CpuKvStorage.java`: the CPU KV caches and the attention over
//! them (package C4, chapter `rust/docs/10-cpu-kv-cache.md`).
//!
//! * [`KvCache`] is the flat cache of one sequence (f32, f16, q8 with or without rotated keys, q4 with a recent window),
//!   with the tiled prefill / decode attention and the saved-state IO;
//! * [`attention`] holds the kernels, generic over [`KvRows`] (the Java abstract methods `expandKeys`, `expandValues`,
//!   `expand`, `exactFrom`, `exactRow`), so the paged cache of package C5 plugs in by implementing that trait;
//! * [`q4sim`] is the accuracy-study simulation of q4 variants, [`storage`] the slabs of the paged cache
//!   ([`CpuKvStorage`], an implementation of `jllm_kv::KvStorage`), [`slab`] their memory.

pub mod attention;
mod cache;
mod flat_f16;
mod flat_f32;
mod flat_q4;
mod flat_q8;
pub mod kernels;
pub mod paged;
pub mod paged_kernels;
pub mod q4sim;
pub mod slab;
pub mod sparse;
pub mod storage;

pub use attention::{AttnOpts, KvRows, attend, attention_decode, attention_tiled};
pub use cache::KvCache;
pub use paged::PagedKv;
pub use storage::CpuKvStorage;

/// Keys per chunk of the transposed K layout: one chunk holds `[head_dim][CHUNK]` values.
pub const CHUNK: usize = 32;

/// Keys per block of the blocked kernel (a multiple of [`CHUNK`]): their K or V rows (f32) take 64 KB at head size 128.
pub const KEY_BLOCK: usize = 128;

/// Most tokens per prefill tile: each K / V row is read (and, f16, expanded) once per tile.
pub const MAX_TILE: usize = 64;

/// Score floats per thread a prefill tile may use (`tile * group * (pos + n)`): 8 MB.
pub const SCORE_BUDGET: usize = 1 << 21;

/// The head shape of grouped-query attention (the part of `Attention.Gqa` the cache needs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl HeadShape {
    pub const fn new(heads: usize, kv_heads: usize, head_dim: usize) -> Self {
        HeadShape { heads, kv_heads, head_dim }
    }
    /// Width of one position's K (or V) row.
    pub const fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    /// Width of one token's query.
    pub const fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }
}

/// What every layout of a cache shares: layer count, context, and the derived sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geom {
    pub layers: usize,
    pub ctx: usize,
    pub kv_dim: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    /// Query heads per kv head.
    pub group: usize,
}

impl Geom {
    pub fn new(layers: usize, a: HeadShape, ctx: usize) -> Geom {
        assert!(a.kv_heads > 0 && a.heads.is_multiple_of(a.kv_heads), "heads {} must be a multiple of kv heads {}", a.heads, a.kv_heads);
        Geom { layers, ctx, kv_dim: a.kv_dim(), kv_heads: a.kv_heads, head_dim: a.head_dim, q_dim: a.q_dim(), group: a.heads / a.kv_heads }
    }

    /// Chunks per kv head: the context rounded up to whole chunks.
    pub const fn chunks(&self) -> usize {
        self.ctx.div_ceil(CHUNK)
    }

    /// Offset of chunk `c` of kv head `g` in an f32 transposed K array: `[kv_heads][chunks][hd][CHUNK]`.
    #[inline(always)]
    pub const fn key_chunk(&self, g: usize, c: usize) -> usize {
        (g * self.chunks() + c) * self.head_dim * CHUNK
    }

    /// Whether the vector kernels apply: whole 8-lane vectors per head and per chunk (Java: `headDim % FL == 0`; the lane
    /// count is fixed at 8 here, see `vector.rs`).
    pub const fn vectorized(&self) -> bool {
        self.head_dim.is_multiple_of(crate::vector::LANES) && CHUNK.is_multiple_of(2 * crate::vector::LANES)
    }
}

pub(crate) const fn round_up(x: usize, m: usize) -> usize {
    x.div_ceil(m) * m
}
