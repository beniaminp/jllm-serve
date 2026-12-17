//! Port of `metal/StreamedKv.java` (work package X6, docs/26 §26.2.2): the KV cache of a slot whose context does not fit
//! the GPU's share of memory. The rows of every layer live in host memory (process memory for the first layers, a
//! memory-mapped unlinked file for the layers past the host budget) and the GPU sees one layer at a time in two small
//! windows (a K and a V buffer of `ctx` rows each, used by even and odd layers alternately).
//!
//! A forward pass over positions `[pos, pos + n)` does, for layer l: [`StreamedKv::stage`] copies rows `[0, pos)` of layer l
//! from the host into window `l & 1` (while the GPU is busy with layer l - 1, the other window); the GPU stores the new rows
//! of layer l into the window at `pos..` and attends over the window with the ordinary flat kernels; [`StreamedKv::write_back`]
//! copies the new rows from the window to the host. The GPU therefore runs the very kernels of the flat cache on the very
//! same bytes, so the results are bit-identical to it.

use crate::metal::Buffer;
use std::fs::OpenOptions;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

enum LayerBuf {
    Ram(Vec<u8>),
    Mapped(memmap2::MmapMut),
}

impl LayerBuf {
    fn as_slice(&self) -> &[u8] {
        match self {
            LayerBuf::Ram(v) => v,
            LayerBuf::Mapped(m) => m,
        }
    }

    fn as_mut(&mut self) -> &mut [u8] {
        match self {
            LayerBuf::Ram(v) => v,
            LayerBuf::Mapped(m) => m,
        }
    }
}

pub struct StreamedKv {
    layers: usize,
    ctx: usize,
    row_bytes: usize,
    win_k: [Buffer; 2],
    win_v: [Buffer; 2],
    host_k: Vec<LayerBuf>,
    host_v: Vec<LayerBuf>,
    ram_layers: usize,
    staged_bytes: u64,
    staged_nanos: u64,
    written_bytes: u64,
    passes: u64,
}

static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

fn map_file(dir: &Path, bytes: usize) -> io::Result<memmap2::MmapMut> {
    std::fs::create_dir_all(dir)?;
    let mut n = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    loop {
        let path = dir.join(format!("kvstream-{}-{n}.bin", std::process::id()));
        let f = match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                n += 1;
                continue;
            }
            Err(e) => return Err(e),
        };
        f.set_len(bytes as u64)?;
        // SAFETY: the file is created by us and unlinked immediately, nobody else maps, truncates or writes it; the
        // mapping lives in `LayerBuf::Mapped` until the `StreamedKv` is dropped.
        let m = unsafe { memmap2::MmapMut::map_mut(&f)? };
        let _ = std::fs::remove_file(&path);
        return Ok(m);
    }
}

impl StreamedKv {
    /// `layers, ctx, row_bytes` describe the cache; `win_k` / `win_v` are the two K / V windows (each `ctx * row_bytes`
    /// bytes); `host_bytes` is host memory for the layers' rows, layers beyond it go to memory-mapped files in `dir`
    /// (0 = all in memory).
    pub fn new(
        layers: usize,
        ctx: usize,
        row_bytes: usize,
        win_k: [Buffer; 2],
        win_v: [Buffer; 2],
        host_bytes: u64,
        dir: Option<PathBuf>,
    ) -> io::Result<StreamedKv> {
        let per_layer = 2u64 * (ctx as u64) * (row_bytes as u64);
        let ram_layers = if host_bytes == 0 || dir.is_none() {
            layers
        } else {
            (layers as u64).min(host_bytes / per_layer.max(1)) as usize
        };
        let mut host_k = Vec::with_capacity(layers);
        let mut host_v = Vec::with_capacity(layers);
        let bytes = ctx * row_bytes;
        for l in 0..layers {
            if l < ram_layers {
                host_k.push(LayerBuf::Ram(vec![0u8; bytes]));
                host_v.push(LayerBuf::Ram(vec![0u8; bytes]));
            } else {
                let dir = dir.as_ref().expect("mapped layers need a directory");
                host_k.push(LayerBuf::Mapped(map_file(dir, bytes)?));
                host_v.push(LayerBuf::Mapped(map_file(dir, bytes)?));
            }
        }
        Ok(StreamedKv {
            layers,
            ctx,
            row_bytes,
            win_k,
            win_v,
            host_k,
            host_v,
            ram_layers,
            staged_bytes: 0,
            staged_nanos: 0,
            written_bytes: 0,
            passes: 0,
        })
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    /// The host rows of layer `l`'s keys (row `p` at `p * row_bytes`).
    pub fn keys(&self, l: usize) -> &[u8] {
        self.host_k[l].as_slice()
    }

    pub fn values(&self, l: usize) -> &[u8] {
        self.host_v[l].as_slice()
    }

    pub fn keys_mut(&mut self, l: usize) -> &mut [u8] {
        self.host_k[l].as_mut()
    }

    pub fn values_mut(&mut self, l: usize) -> &mut [u8] {
        self.host_v[l].as_mut()
    }

    /// Rows of layer `l` are in memory-mapped files.
    pub fn mapped_layers(&self) -> usize {
        self.layers - self.ram_layers
    }

    /// Copies rows `[0, pos)` of layer `l` into window `l & 1`.
    pub fn stage(&mut self, l: usize, pos: usize) {
        if pos == 0 {
            return;
        }
        let t0 = Instant::now();
        let n = pos * self.row_bytes;
        self.win_k[l & 1].write_bytes(0, &self.host_k[l].as_slice()[..n]);
        self.win_v[l & 1].write_bytes(0, &self.host_v[l].as_slice()[..n]);
        self.staged_bytes += 2 * n as u64;
        self.staged_nanos += t0.elapsed().as_nanos() as u64;
    }

    /// Copies rows `[pos, pos + n)` of window `l & 1` (just computed by the GPU) back to layer `l`.
    pub fn write_back(&mut self, l: usize, pos: usize, n: usize) {
        let off = pos * self.row_bytes;
        let len = n * self.row_bytes;
        self.win_k[l & 1].read_bytes(off, &mut self.host_k[l].as_mut()[off..off + len]);
        self.win_v[l & 1].read_bytes(off, &mut self.host_v[l].as_mut()[off..off + len]);
        self.written_bytes += 2 * len as u64;
    }

    /// Advice to the operating system only; the pages are read when the copy touches them.
    pub fn prefetch(&self, _l: usize, _pos: usize) {}

    pub fn end_pass(&mut self) {
        self.passes += 1;
    }

    pub fn staged_bytes(&self) -> u64 {
        self.staged_bytes
    }

    pub fn staged_nanos(&self) -> u64 {
        self.staged_nanos
    }

    pub fn written_bytes(&self) -> u64 {
        self.written_bytes
    }

    pub fn passes(&self) -> u64 {
        self.passes
    }

    /// Bytes of host memory the rows occupy (memory of the process and mapped files).
    pub fn host_bytes(&self) -> u64 {
        2u64 * self.layers as u64 * self.ctx as u64 * self.row_bytes as u64
    }
}
