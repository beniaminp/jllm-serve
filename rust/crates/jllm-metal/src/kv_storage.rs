//! Port of `metal/MetalKvStorage.java` (work package X6): the Metal backend's block memory for the paged KV cache
//! (docs/24 §24.5). Per layer one K buffer and one V buffer of `maxBlocks * B` rows, row `r` being exactly the flat
//! cache's row (`dtype.row_bytes`). A block is `B` consecutive rows, so block `b`'s position `t` is row `b * B + t` and the
//! kernels reach it through the sequence's block table (`kv_row` in `kernels.metal`).
//!
//! With sparse decode attention every layer also has a buffer of key summaries (per block and kv head, `2 * headDim`
//! halves: the per-channel minimum then maximum of the block's keys, rounded outwards). The `kv_summary` kernel keeps them
//! current as blocks are written; [`MetalKvStorage::update_summary`] recomputes them on the host where rows arrive by other
//! means.

use crate::device::{MetalError, Result as MetalResult};
use crate::governor::MemoryGovernor;
use crate::ledger::{DeviceLedger, Resident};
use crate::metal::{Buffer, Metal, OpenOptions};
use jllm_formats::halves::f16_to_f32;
use jllm_kv::{Format, KvBlockCodec, KvDtype, KvStorage};
use jllm_kv::summary;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub struct MetalKvStorage {
    metal: Mutex<Metal>,
    layers: usize,
    dtype: KvDtype,
    kv_heads: usize,
    head_dim: usize,
    b: usize,
    row_bytes: usize,
    max_blocks: usize,
    kv_dim: usize,
    pub(crate) keys: Vec<Buffer>,
    pub(crate) vals: Vec<Buffer>,
    /// Per layer the key summaries of every block; empty without sparse decode attention.
    pub(crate) sums: Vec<Buffer>,
    committed_blocks: AtomicUsize,
    /// The memory planner's state for this pool's model (docs/26).
    pub governor: Arc<MemoryGovernor>,
    ledger: Mutex<Option<Arc<dyn Resident>>>,
}

impl MetalKvStorage {
    /// Creates the block buffers on a Metal context of their own (the OpenOptions select the device/emulator).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        opts: &OpenOptions,
        dtype: KvDtype,
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        block_tokens: usize,
        max_blocks: usize,
        summaries: bool,
    ) -> MetalResult<Arc<MetalKvStorage>> {
        if dtype == KvDtype::Q4 {
            return Err(MetalError::Usage("the paged Metal cache has no q4 blocks".into()));
        }
        let mut metal = Metal::create_kernels(opts)?;
        let kv_dim = kv_heads * head_dim;
        let row_bytes = dtype.row_bytes(kv_dim, kv_heads);
        let bytes = (max_blocks as u64) * (block_tokens as u64) * (row_bytes as u64);
        let sum_bytes = (kv_heads as u64) * 2 * (head_dim as u64) * 2;
        let mut keys = Vec::with_capacity(layers);
        let mut vals = Vec::with_capacity(layers);
        let mut sums = Vec::with_capacity(if summaries { layers } else { 0 });
        for _ in 0..layers {
            keys.push(metal.new_buffer_zeroed(bytes, false)?);
            vals.push(metal.new_buffer_zeroed(bytes, false)?);
            if summaries {
                sums.push(metal.new_buffer_zeroed(sum_bytes * max_blocks as u64, false)?);
            }
        }
        Ok(Arc::new(MetalKvStorage {
            metal: Mutex::new(metal),
            layers,
            dtype,
            kv_heads,
            head_dim,
            b: block_tokens,
            row_bytes,
            max_blocks,
            kv_dim,
            keys,
            vals,
            sums,
            committed_blocks: AtomicUsize::new(0),
            governor: Arc::new(MemoryGovernor::new()),
            ledger: Mutex::new(None),
        }))
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn dtype(&self) -> KvDtype {
        self.dtype
    }

    pub fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn has_summaries(&self) -> bool {
        !self.sums.is_empty()
    }

    fn sum_bytes(&self) -> usize {
        self.kv_heads * 2 * self.head_dim * 2
    }

    fn at(&self, block: u32, t: usize) -> usize {
        ((block as usize) * self.b + t) * self.row_bytes
    }

    pub fn committed_bytes(&self) -> u64 {
        self.committed_blocks.load(Ordering::Relaxed) as u64 * self.resident_bytes()
    }

    /// Recomputes the key summary of `layer` of `block` from its first `rows` rows, on the host (the memory is shared with
    /// the GPU, and nothing is in flight when blocks are copied, loaded or read back): the same numbers `kv_summary` writes.
    pub fn update_summary(&self, layer: usize, block: u32, rows: usize) {
        if self.sums.is_empty() || rows == 0 {
            return;
        }
        let k = self.keys[layer];
        let s = self.sums[layer];
        let mut row_buf = vec![0u8; self.row_bytes];
        for g in 0..self.kv_heads {
            let sb = (block as usize * self.kv_heads + g) * 2 * self.head_dim * 2;
            let mut lo = vec![f32::INFINITY; self.head_dim];
            let mut hi = vec![f32::NEG_INFINITY; self.head_dim];
            for t in 0..rows {
                k.read_bytes(self.at(block, t), &mut row_buf);
                for i in 0..self.head_dim {
                    let x = match self.dtype {
                        KvDtype::F32 => {
                            let o = (g * self.head_dim + i) * 4;
                            f32::from_le_bytes(row_buf[o..o + 4].try_into().unwrap())
                        }
                        KvDtype::F16 => {
                            let o = (g * self.head_dim + i) * 2;
                            f16_to_f32(u16::from_le_bytes(row_buf[o..o + 2].try_into().unwrap()))
                        }
                        _ => {
                            let o = g * self.head_dim + i;
                            let q = row_buf[o] as i8 as f32;
                            let so = self.kv_dim + g * 4;
                            q * f32::from_le_bytes(row_buf[so..so + 4].try_into().unwrap())
                        }
                    };
                    if x < lo[i] {
                        lo[i] = x;
                    }
                    if x > hi[i] {
                        hi[i] = x;
                    }
                }
            }
            let mut out = vec![0u8; self.head_dim * 4];
            for i in 0..self.head_dim {
                let a = summary::down(lo[i]).to_le_bytes();
                let b = summary::up(hi[i]).to_le_bytes();
                out[2 * i..2 * i + 2].copy_from_slice(&a);
                out[2 * (self.head_dim + i)..2 * (self.head_dim + i) + 2].copy_from_slice(&b);
            }
            s.write_bytes(sb, &out);
        }
    }

    pub fn update_summaries(&self, block: u32, rows: usize) {
        for l in 0..self.layers {
            self.update_summary(l, block, rows);
        }
    }

    /// Counts the pool in the [`DeviceLedger`]: its buffers belong to a Metal context of their own, so no backend's own
    /// buffers include them. What is counted is the pool's hot cap (the blocks it may commit).
    pub fn register(self: &Arc<Self>, weights: usize, pool: &Arc<jllm_kv::KvPool>) {
        struct PoolResident {
            weights: usize,
            storage: Weak<MetalKvStorage>,
            pool: Weak<jllm_kv::KvPool>,
        }
        impl Resident for PoolResident {
            fn weights(&self) -> usize {
                self.weights
            }
            fn gpu_weight_bytes(&self) -> u64 {
                0
            }
            fn own_bytes(&self) -> u64 {
                match (self.storage.upgrade(), self.pool.upgrade()) {
                    (Some(s), Some(p)) => p.hot_cap() as u64 * s.resident_bytes(),
                    _ => 0,
                }
            }
        }
        let r: Arc<dyn Resident> = Arc::new(PoolResident {
            weights,
            storage: Arc::downgrade(self),
            pool: Arc::downgrade(pool),
        });
        DeviceLedger::global().add(r.clone());
        *self.ledger.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
    }

    /// Makes the buffer allocation fallible at construction: `Ok` if all buffers were created.
    pub fn metal_allocated_bytes(&self) -> u64 {
        self.metal.lock().unwrap_or_else(|e| e.into_inner()).allocated_bytes()
    }
}

impl KvStorage for MetalKvStorage {
    fn block_tokens(&self) -> usize {
        self.b
    }

    fn spill_bytes(&self) -> usize {
        let n = self.layers as u64 * self.b as u64 * 2 * self.row_bytes as u64;
        if n > i32::MAX as u64 {
            panic!("a block of {n} bytes is too large to spill; lower backend.kv-block");
        }
        n as usize
    }

    fn resident_bytes(&self) -> u64 {
        self.layers as u64
            * (self.b as u64 * 2 * self.row_bytes as u64
                + if self.sums.is_empty() { 0 } else { self.sum_bytes() as u64 })
    }

    fn grow(&self, blocks: usize) {
        if blocks > self.max_blocks {
            panic!("block {blocks} is past the pool buffers ({})", self.max_blocks);
        }
        let mut cur = self.committed_blocks.load(Ordering::Relaxed);
        while blocks > cur {
            match self.committed_blocks.compare_exchange_weak(cur, blocks, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(v) => cur = v,
            }
        }
    }

    fn codec(&self, f: Format) -> Option<KvBlockCodec> {
        Some(KvBlockCodec::new(f, self.dtype, self.layers, self.b, self.kv_heads, self.head_dim))
    }

    fn copy(&self, src: u32, dst: u32, rows: usize) {
        let n = self.b * self.row_bytes; // the whole block: the tail past `rows` is overwritten before it is read
        let mut buf = vec![0u8; n];
        for l in 0..self.layers {
            self.keys[l].read_bytes(self.at(src, 0), &mut buf);
            self.keys[l].write_bytes(self.at(dst, 0), &buf);
            self.vals[l].read_bytes(self.at(src, 0), &mut buf);
            self.vals[l].write_bytes(self.at(dst, 0), &buf);
            if !self.sums.is_empty() {
                let sb = self.sum_bytes();
                let mut sbuf = vec![0u8; sb];
                self.sums[l].read_bytes(src as usize * sb, &mut sbuf);
                self.sums[l].write_bytes(dst as usize * sb, &sbuf);
                if rows < self.b {
                    self.update_summary(l, dst, rows);
                }
            }
        }
    }

    fn save(&self, block: u32, dst: &mut [u8]) {
        let mut o = 0;
        let rb = self.row_bytes;
        let mut buf = vec![0u8; rb];
        for l in 0..self.layers {
            for t in 0..self.b {
                self.keys[l].read_bytes(self.at(block, t), &mut buf);
                dst[o..o + rb].copy_from_slice(&buf);
                o += rb;
                self.vals[l].read_bytes(self.at(block, t), &mut buf);
                dst[o..o + rb].copy_from_slice(&buf);
                o += rb;
            }
        }
    }

    fn load(&self, block: u32, src: &[u8]) {
        let mut o = 0;
        let rb = self.row_bytes;
        for l in 0..self.layers {
            for t in 0..self.b {
                self.keys[l].write_bytes(self.at(block, t), &src[o..o + rb]);
                o += rb;
                self.vals[l].write_bytes(self.at(block, t), &src[o..o + rb]);
                o += rb;
            }
            self.update_summary(l, block, self.b);
        }
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn close(&self) {
        if let Some(r) = self.ledger.lock().unwrap_or_else(|e| e.into_inner()).take() {
            DeviceLedger::global().remove(&r);
        }
    }
}
