//! `KvCache.java`'s public face: creation, `store`, `attention`, `copy_from`, the saved-state `write` / `read`.
//!
//! The Java class is abstract with one subclass per element type; here [`Flat`] is the crate-private trait the four layouts
//! implement (`flat_f32.rs` ... `flat_q4.rs`, plus [`Q4Sim`](super::q4sim::Q4Sim)) and [`KvCache`] the owner of one of them.
//! The kernels see a layout only through [`KvRows`](super::KvRows).

use std::any::Any;
use std::io::{Read, Seek, SeekFrom, Write};

use super::attention::AttnOpts;
use super::flat_f16::F16;
use super::flat_f32::F32;
use super::flat_q4::Q4;
use super::flat_q8::Q8;
use super::q4sim::Q4Sim;
use super::{CHUNK, Geom, HeadShape};
use crate::pool::ThreadPool;
use jllm_base::{Error, Result};
use jllm_kv::{KvDtype, dtype, q4};

/// One layout of the flat cache.
pub(crate) trait Flat: Send + Sync {
    /// Stores the `n` rows of `k` and `v` (each `[n][kv_dim]`, f32, already normalized / rotated) at `[pos, pos + n)`.
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize);

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts);

    /// The element type a saved cache stores (see [`KvCache::format`]).
    fn stored_type(&self) -> KvDtype;

    /// A q8 cache of Hadamard-rotated keys; part of the saved-cache format.
    fn rotated_keys(&self) -> bool {
        false
    }

    /// q4's recent window (positions kept exact), 0 = none.
    fn window_size(&self) -> usize {
        0
    }

    /// Positions `[0, n)` of `layer` copied from `src`, a cache of the same format.
    fn copy_layer(&mut self, _src: &dyn Flat, _layer: usize, _n: usize, _chunks_used: usize) -> Result<()> {
        Err(Error::Unsupported("this cache cannot be copied".into()))
    }

    fn as_any(&self) -> &dyn Any;

    /// A detached copy of this layout (the flat cache's `StateReader` reads it from another thread while the slot
    /// continues to write later positions).
    fn clone_box(&self) -> Box<dyn Flat>;

    /// Appends row `s` (K or V) in the saved-cache layout of the stored type: f32 / f16 values in natural element order,
    /// q8 the `kv_dim` int8 values then the `kv_heads` f32 scales, q4 the nibbles then the half scales.
    fn write_row(&self, layer: usize, values: bool, s: usize, out: &mut Vec<u8>);

    /// Reads what [`Flat::write_row`] wrote, advancing `inp`.
    fn read_row(&mut self, layer: usize, values: bool, s: usize, inp: &mut &[u8]);

    /// q4 with a recent window: the exact rows of the latest positions of `layer`, after the rows of each layer.
    fn write_recent(&self, _layer: usize, _n: usize, _out: &mut dyn Write) -> Result<()> {
        Ok(())
    }

    fn read_recent(&mut self, _layer: usize, _n: usize, _stored: usize, _inp: &mut dyn Read) -> Result<()> {
        Ok(())
    }
}

/// Rows per buffer of the saved-state `write` / `read`.
const IO_ROWS: usize = 256;

fn truncated(e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the saved cache file is truncated"))
    } else {
        Error::Io(e)
    }
}

/// The CPU backend's KV cache of one sequence and the causal grouped-query attention over it. See the module comments of
/// [`attention`](super::attention) and the layouts for the data layout, `rust/docs/10-cpu-kv-cache.md` for the whole.
pub struct KvCache {
    g: Geom,
    inner: Box<dyn Flat>,
}

impl KvCache {
    /// Bytes of the keys and values of `layers` layers for `ctx` positions (Java `KvCache.bytes`).
    pub fn bytes(dtype: KvDtype, layers: usize, a: &HeadShape, ctx: usize) -> u64 {
        2 * layers as u64 * ctx as u64 * dtype.row_bytes(a.kv_dim(), a.kv_heads) as u64
    }

    /// `create` with the defaults of Java's four-argument overload: a store chunk of 64 positions, the process-wide
    /// `backend.kv-q4-recent`, plain (unrotated) q8.
    pub fn create(dtype: KvDtype, layers: usize, a: HeadShape, ctx: usize) -> KvCache {
        KvCache::create_with(dtype, layers, a, ctx, 64, dtype::q4_recent().max(0) as usize, false)
    }

    /// `chunk`: most positions one [`KvCache::store`] call writes (the backend's batch): q4's recent window keeps `recent +
    /// chunk` rows so that a chunk never evicts a row one of its own queries reads. `recent`: q4's exact positions
    /// (`backend.kv-q4-recent`). `rotate_q8`: q8 stores Hadamard-rotated keys (`backend.kv-q8-rotate`), where the head size
    /// allows it. A q4 request for a head size that is not whole groups falls back to q8 with a note on stderr, like Java.
    /// `JLLM_Q4_SIM=true` (Java `-Dq4.sim=true`) makes q4 the accuracy-study simulation [`Q4Sim`].
    pub fn create_with(dtype: KvDtype, layers: usize, a: HeadShape, ctx: usize, chunk: usize, recent: usize, rotate_q8: bool) -> KvCache {
        let g = Geom::new(layers, a, ctx);
        let mut dtype = dtype;
        if dtype == KvDtype::Q4 && !q4::supports(g.head_dim) {
            eprintln!("note: backend.kv-dtype=q4 needs a head size that is a multiple of {} (this model: {}), using q8", q4::GROUP, g.head_dim);
            dtype = KvDtype::Q8;
        }
        let inner: Box<dyn Flat> = match dtype {
            KvDtype::F32 => Box::new(F32::new(g)),
            KvDtype::F16 => Box::new(F16::new(g)),
            KvDtype::Q8 => Box::new(Q8::new(g, rotate_q8 && q4::supports(g.head_dim))),
            KvDtype::Q4 => {
                if std::env::var("JLLM_Q4_SIM").is_ok_and(|v| v.eq_ignore_ascii_case("true")) {
                    Box::new(Q4Sim::new(g, super::q4sim::Q4SimConfig::from_env()))
                } else {
                    Box::new(Q4::new(g, chunk, recent))
                }
            }
        };
        KvCache { g, inner }
    }

    /// A cache of the accuracy-study simulation with an explicit configuration (Java: the `q4.*` system properties).
    pub fn q4_sim(layers: usize, a: HeadShape, ctx: usize, cfg: super::q4sim::Q4SimConfig) -> KvCache {
        let g = Geom::new(layers, a, ctx);
        KvCache { g, inner: Box::new(Q4Sim::new(g, cfg)) }
    }

    pub fn geom(&self) -> &Geom {
        &self.g
    }

    /// Stores the `n` rows of `k` and `v` (each `[n][kv_dim]` row-major, f32, already normalized / rotated) at positions
    /// `[pos, pos + n)` of layer `layer`.
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        assert!(pos + n <= self.g.ctx, "positions up to {} exceed the context {}", pos + n, self.g.ctx);
        assert!(k.len() >= n * self.g.kv_dim && v.len() >= n * self.g.kv_dim, "k / v shorter than n * kv_dim");
        self.inner.store(layer, pos, k, v, n);
    }

    /// Causal grouped-query attention for the tokens at positions `[pos, pos + n)`: reads the queries
    /// `q[t * q_dim + h * head_dim ..]`, writes `att` in the same layout. `opts` has the window, the chunked attention and
    /// attention sinks of gpt-oss and Llama 4, the score scale and the soft cap ([`AttnOpts`]).
    pub fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], opts: &AttnOpts) {
        self.inner.attention(pool, layer, n, pos, q, att, opts);
    }

    /// The element type this cache stores (a q4 request for an unsupported head size reports q8).
    pub fn stored_type(&self) -> KvDtype {
        self.inner.stored_type()
    }

    /// Layout of [`KvCache::write`]: the element type and the shape, so a file is only read into an equal cache.
    /// A detached copy of the whole cache (for save-while-serving; the arrays are cloned once).
    pub fn clone_cache(&self) -> KvCache {
        KvCache { g: self.g, inner: self.inner.clone_box() }
    }

    pub fn format(&self) -> String {
        let w = self.inner.window_size();
        let ty = self.inner.stored_type();
        let mut s = ty.to_string();
        if self.inner.rotated_keys() {
            s.push_str(" rot");
        }
        if ty == KvDtype::Q4 && w > 0 {
            s.push_str(&format!(" recent={w}"));
        }
        format!("{s} layers={} kvDim={} headDim={}", self.g.layers, self.g.kv_dim, self.g.head_dim)
    }

    /// Positions `[0, n)` of every layer copied from `o`, a cache of the same [`KvCache::format`].
    pub fn copy_from(&mut self, o: &KvCache, n: usize) -> Result<()> {
        if self.format() != o.format() || o.g.ctx < n || self.g.ctx < n {
            return Err(Error::invalid(format!("cannot copy a {} cache into a {} one", o.format(), self.format())));
        }
        let chunks_used = n.div_ceil(CHUNK);
        for layer in 0..self.g.layers {
            self.inner.copy_layer(&*o.inner, layer, n, chunks_used)?;
        }
        Ok(())
    }

    fn io_row_bytes(&self) -> usize {
        self.inner.stored_type().row_bytes(self.g.kv_dim, self.g.kv_heads)
    }

    /// Writes positions `[0, n)` of every layer: per layer, per position, the K row then the V row in natural element order,
    /// little-endian, as f32 or f16, or for q8 the `kv_dim` int8 values followed by the `kv_heads` f32 scales, for q4 the
    /// `jllm_kv::q4` row layout (the stored type, so nothing is rounded); q4 with a recent window then adds, per layer, the
    /// exact rows of the window. Byte-compatible with Java's `KvCache.write`.
    pub fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        assert!(n <= self.g.ctx);
        let mut buf = Vec::with_capacity(IO_ROWS * 2 * self.io_row_bytes());
        for layer in 0..self.g.layers {
            let mut s0 = 0;
            while s0 < n {
                buf.clear();
                for s in s0..n.min(s0 + IO_ROWS) {
                    self.inner.write_row(layer, false, s, &mut buf);
                    self.inner.write_row(layer, true, s, &mut buf);
                }
                out.write_all(&buf)?;
                s0 += IO_ROWS;
            }
        }
        if self.inner.window_size() > 0 {
            for layer in 0..self.g.layers {
                self.inner.write_recent(layer, n, out)?;
            }
        }
        Ok(())
    }

    /// Reads what [`KvCache::write`] wrote for `n` positions into positions `[0, n)`.
    pub fn read(&mut self, n: usize, input: &mut dyn Read) -> Result<()> {
        self.read_prefix(n, n, input)
    }

    /// Reads positions `[0, n)` of what [`KvCache::write`] wrote for `stored >= n` positions, skipping the rest of each layer
    /// by reading it (a stream).
    pub fn read_prefix(&mut self, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        self.read_impl(n, stored, &mut Stream(input))
    }

    /// [`KvCache::read_prefix`] from a seekable source (a file): the rest of each layer is skipped with a seek.
    pub fn read_prefix_seekable<S: Read + Seek>(&mut self, n: usize, stored: usize, input: &mut S) -> Result<()> {
        self.read_impl(n, stored, &mut Seeking(input))
    }

    fn read_impl(&mut self, n: usize, stored: usize, input: &mut dyn Skipper) -> Result<()> {
        if n > self.g.ctx {
            return Err(Error::Io(std::io::Error::other(format!("the saved cache holds {n} positions, the context is {}", self.g.ctx))));
        }
        if n > stored {
            return Err(Error::invalid(format!("{n} positions requested, {stored} saved")));
        }
        let rb = self.io_row_bytes();
        let mut buf = vec![0u8; IO_ROWS * 2 * rb];
        for layer in 0..self.g.layers {
            let mut s0 = 0;
            while s0 < n {
                let m = (n - s0).min(IO_ROWS);
                input.read_exact(&mut buf[..m * 2 * rb]).map_err(truncated)?;
                let mut cur: &[u8] = &buf[..m * 2 * rb];
                for r in 0..m {
                    self.inner.read_row(layer, false, s0 + r, &mut cur);
                    self.inner.read_row(layer, true, s0 + r, &mut cur);
                }
                s0 += IO_ROWS;
            }
            input.skip((stored - n) as u64 * 2 * rb as u64)?;
        }
        if self.inner.window_size() > 0 {
            for layer in 0..self.g.layers {
                self.inner.read_recent(layer, n, stored, input)?;
            }
        }
        Ok(())
    }
}

/// A reader that can skip bytes: by reading them (a stream) or by seeking (a file), Java's `Backend.skipState`.
trait Skipper: Read {
    fn skip(&mut self, bytes: u64) -> Result<()>;
}

struct Stream<'a>(&'a mut dyn Read);

impl Read for Stream<'_> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(b)
    }
}

impl Skipper for Stream<'_> {
    fn skip(&mut self, mut bytes: u64) -> Result<()> {
        let mut buf = vec![0u8; bytes.min(1 << 16) as usize];
        while bytes > 0 {
            let want = bytes.min(buf.len() as u64) as usize;
            self.0.read_exact(&mut buf[..want]).map_err(truncated)?;
            bytes -= want as u64;
        }
        Ok(())
    }
}

struct Seeking<'a, S>(&'a mut S);

impl<S: Read> Read for Seeking<'_, S> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(b)
    }
}

impl<S: Read + Seek> Skipper for Seeking<'_, S> {
    fn skip(&mut self, bytes: u64) -> Result<()> {
        if bytes > 0 {
            self.0.seek(SeekFrom::Current(bytes as i64))?;
        }
        Ok(())
    }
}
