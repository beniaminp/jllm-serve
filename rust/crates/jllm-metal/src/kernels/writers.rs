//! One writer per kernel of `kernels.metal`: buffers, parameter struct, grid. The second half of `MetalKernels.java`.
//!
//! Each writer binds its buffers, fills the `#[repr(C)]` parameter struct of the kernel and calls `dispatch`. Fields
//! that depend on the decode step ([`Var`]) are declared with a `vars` entry, so a recorded step can patch them. The
//! `*_row` / `*_at` forms are the batched-decoding and mixed-pass variants of Java (the activation rows start at a byte
//! offset, the position is fixed, not a step variable).

use super::*;
use crate::params::*;
use crate::program::Var;

const POS: [(&str, Var); 1] = [("pos0", Var::Pos)];
const POS_PLAIN: [(&str, Var); 1] = [("pos", Var::Pos)];

impl MetalKernels {
    // ---------------------------------------------------------------- matmul family

    /// `out[t, row] (+)= W[row] . in[t]`. With `norm` (single token only) the kernel first applies rmsnorm with those
    /// weights to the input row, exactly as the rmsnorm kernel would; `softcap > 0` applies `tanh(out / softcap) *
    /// softcap` in the epilogue (not with `acc`). `bias` (f32, `t.rows`) is added to every product before it is stored
    /// or accumulated.
    pub fn matmul(
        &mut self,
        t: &QTensor,
        wbuf: &Buffer,
        input: &Buffer,
        in_off: u64,
        out: &Buffer,
        out_off: u64,
        n: i32,
        acc: bool,
        norm: Option<&Buffer>,
        softcap: f32,
        bias: Option<&Buffer>,
    ) -> Result<()> {
        if norm.is_some() && n != 1 {
            return Err(MetalError::Usage("fused rmsnorm needs a single token".into()));
        }
        if t.is_split() {
            return Err(MetalError::Usage("a split gate|up tensor is only multiplied by swiglu / moe_up".into()));
        }
        let (rows, cols, ty) = (t.rows() as i32, t.cols() as i32, t.qtype());
        self.bind(0, wbuf, 0)?;
        self.bind(1, wbuf, scale_off(t))?;
        self.bind(2, input, in_off)?;
        self.bind(3, out, out_off)?;
        self.bind_or_dummy(4, norm)?;
        self.bind_or_dummy(5, bias)?;
        let p = MatmulParams { rows, cols, ntok: n, accumulate: flag(acc), eps: self.eps, softcap, has_bias: flag(bias.is_some()) };
        if norm.is_none() && self.use_mma(n, ty) {
            let k = self.mma_kernel("matmul", MmaFamily::Matmul, ty, rows, cols, "");
            self.dispatch(&k, 6, &p, &[], 0, [mma_grid(rows, MMA_BR), mma_tiles(n), 1], [MM_THREADS, 1, 1])
        } else if norm.is_none() && n >= self.cfg.prefill_min_tokens {
            self.dispatch(&kernel_name("matmul_pf", ty, ""), 6, &p, &[], 0, [pf_grid(rows), pf_tiles(n), 1], [MM_THREADS, 1, 1])
        } else if self.mv() {
            let threads = if norm.is_some() { MM_THREADS } else { self.mv_threads };
            let k = kernel_name(&self.mv_name("matmul"), ty, if norm.is_some() { "_norm" } else { "" });
            let g = self.mv_grid(rows, threads);
            self.dispatch(&k, 6, &p, &[], norm_tg_mem(norm, cols), [g, tok_tiles(n), 1], [threads, 1, 1])
        } else if norm.is_none() && n == 1 {
            let sgs = self.decode_threads / 32;
            let t = self.decode_threads;
            self.dispatch(&kernel_name("matmul", ty, ""), 6, &p, &[], 0, [(rows + sgs - 1) / sgs, 1, 1], [t, 1, 1])
        } else {
            let k = kernel_name("matmul", ty, if norm.is_some() { "_norm" } else { "" });
            self.dispatch(&k, 6, &p, &[], norm_tg_mem(norm, cols), [row_grid(rows), tok_tiles(n), 1], [MM_THREADS, 1, 1])
        }
    }

    /// q, k and v projections of `input` in one dispatch: q to `q_out`, k to `k_out` at `k_off`, v to `v_out` at
    /// `v_off` (as half when `v_half`: the f16 cache rows). The three weights share the quant type and width; `norm`
    /// folds the preceding rmsnorm (single token); the biases are optional.
    pub fn matmul3(
        &mut self,
        wq: &QTensor,
        bwq: &Buffer,
        wk: &QTensor,
        bwk: &Buffer,
        wv: &QTensor,
        bwv: &Buffer,
        input: &Buffer,
        norm: Option<&Buffer>,
        q_out: &Buffer,
        k_out: &Buffer,
        k_off: u64,
        v_out: &Buffer,
        v_off: u64,
        v_half: bool,
        bq: Option<&Buffer>,
        bk: Option<&Buffer>,
        bv: Option<&Buffer>,
        n: i32,
    ) -> Result<()> {
        if wq.cols() != wk.cols() || wk.cols() != wv.cols() {
            return Err(MetalError::Usage("q/k/v projections differ in width".into())); // the loader guarantees they match
        }
        if norm.is_some() && n != 1 {
            return Err(MetalError::Usage("fused rmsnorm needs a single token".into()));
        }
        if wq.qtype() != wk.qtype() || wk.qtype() != wv.qtype() {
            // A GGUF file may quantize the three projections differently (Q4_K_M: v in Q6_K in half the layers), and a
            // kernel instantiation has one block format: one single-matrix dispatch per projection, each with the
            // kernel of its own type, writing where the fused dispatch would.
            self.matmul3_part(wq, bwq, input, norm, Some(q_out), 0, None, 0, false, bq, 0, n)?;
            self.matmul3_part(wk, bwk, input, norm, Some(k_out), k_off, None, 0, false, bk, 1, n)?;
            return self.matmul3_part(wv, bwv, input, norm, None, 0, Some(v_out), v_off, v_half, bv, 2, n);
        }
        let (rq, rk, rv, cols, ty) = (wq.rows() as i32, wk.rows() as i32, wv.rows() as i32, wq.cols() as i32, wq.qtype());
        self.bind(0, bwq, 0)?;
        self.bind(1, bwq, scale_off(wq))?;
        self.bind(2, bwk, 0)?;
        self.bind(3, bwk, scale_off(wk))?;
        self.bind(4, bwv, 0)?;
        self.bind(5, bwv, scale_off(wv))?;
        self.bind(6, input, 0)?;
        self.bind(7, q_out, 0)?;
        self.bind(8, k_out, k_off)?;
        self.bind(9, v_out, v_off)?;
        self.bind_or_dummy(10, norm)?;
        self.bind_or_dummy(11, bq)?;
        self.bind_or_dummy(12, bk)?;
        self.bind_or_dummy(13, bv)?;
        let p = Matmul3Params { rows0: rq, rows1: rk, rows2: rv, cols, ntok: n, eps: self.eps, has_bias: flag(bq.is_some()) };
        let rows = rq + rk + rv;
        self.matmul3_dispatch(&p, ty, rows, cols, n, norm, if v_half { "_h" } else { "" })
    }

    /// The kernel choice of the fused and the per-projection forms of matmul3 (same ladder as `matmul`).
    fn matmul3_dispatch(&mut self, p: &Matmul3Params, ty: QType, rows: i32, cols: i32, n: i32, norm: Option<&Buffer>, vh: &str) -> Result<()> {
        if norm.is_none() && self.use_mma(n, ty) {
            let k = self.mma_kernel("matmul3", MmaFamily::Matmul3, ty, rows, cols, vh);
            self.dispatch(&k, 14, p, &[], 0, [mma_grid(rows, MMA_BR), mma_tiles(n), 1], [MM_THREADS, 1, 1])
        } else if norm.is_none() && n >= self.cfg.prefill_min_tokens {
            self.dispatch(&kernel_name("matmul3_pf", ty, vh), 14, p, &[], 0, [pf_grid(rows), pf_tiles(n), 1], [MM_THREADS, 1, 1])
        } else if self.mv() {
            let threads = if norm.is_some() { MM_THREADS } else { self.mv_threads };
            let k = kernel_name(&self.mv_name("matmul3"), ty, &format!("{}{vh}", if norm.is_some() { "_norm" } else { "" }));
            let g = self.mv_grid(rows, threads);
            self.dispatch(&k, 14, p, &[], norm_tg_mem(norm, cols), [g, tok_tiles(n), 1], [threads, 1, 1])
        } else {
            let k = kernel_name("matmul3", ty, &format!("{}{vh}", if norm.is_some() { "_norm" } else { "" }));
            self.dispatch(&k, 14, p, &[], norm_tg_mem(norm, cols), [row_grid(rows), tok_tiles(n), 1], [MM_THREADS, 1, 1])
        }
    }

    /// q and k projections of `input` for a layer whose value is the key projection itself (Gemma 4's
    /// `attention_k_eq_v`: no `v_proj`): the fused dispatch computes k twice, writing the k rows to `k_out` at `k_off`
    /// and to `v_out` at `v_off`, so v is the pre-RoPE k projection bit for bit. V is left float (a parameterless
    /// V-norm follows it before the cache store). Such layers have no attention bias, so the k bias, if any, is not
    /// added to the v rows.
    pub fn matmul_qk_eq_v(
        &mut self,
        wq: &QTensor,
        bwq: &Buffer,
        wk: &QTensor,
        bwk: &Buffer,
        input: &Buffer,
        norm: Option<&Buffer>,
        q_out: &Buffer,
        k_out: &Buffer,
        k_off: u64,
        v_out: &Buffer,
        v_off: u64,
        bq: Option<&Buffer>,
        bk: Option<&Buffer>,
        n: i32,
    ) -> Result<()> {
        self.matmul3(wq, bwq, wk, bwk, wk, bwk, input, norm, q_out, k_out, k_off, v_out, v_off, false, bq, bk, None, n)
    }

    /// One projection of [`matmul3`](Self::matmul3) as a dispatch of its own: `which` 0 / 1 = q / k (float output at
    /// `out`, `out_off`), 2 = v (rows past the first two ranges, written to `v_out` at `v_off` as half when `v_half`).
    /// The unused weight bindings point at the same buffer; their row ranges are empty.
    fn matmul3_part(
        &mut self,
        w: &QTensor,
        bw: &Buffer,
        input: &Buffer,
        norm: Option<&Buffer>,
        out: Option<&Buffer>,
        out_off: u64,
        v_out: Option<&Buffer>,
        v_off: u64,
        v_half: bool,
        bias: Option<&Buffer>,
        which: i32,
        n: i32,
    ) -> Result<()> {
        let (rows, cols, ty) = (w.rows() as i32, w.cols() as i32, w.qtype());
        for i in [0, 2, 4] {
            self.bind(i, bw, 0)?;
            self.bind(i + 1, bw, scale_off(w))?;
        }
        self.bind(6, input, 0)?;
        if which == 2 {
            let v = v_out.ok_or_else(|| MetalError::Usage("matmul3 part 2 needs a v output".into()))?;
            self.bind(7, input, 0)?; // out0 / out1 are not written: their row ranges are empty
            self.bind(8, input, 0)?;
            self.bind(9, v, v_off)?;
        } else {
            let o = out.ok_or_else(|| MetalError::Usage("matmul3 part 0 / 1 needs an output".into()))?;
            self.bind(7, o, out_off)?;
            self.bind(8, o, out_off)?;
            self.bind(9, o, out_off)?;
        }
        self.bind_or_dummy(10, norm)?;
        self.bind_or_dummy(11, if which == 0 { bias } else { None })?;
        self.bind_or_dummy(12, if which == 1 { bias } else { None })?;
        self.bind_or_dummy(13, if which == 2 { bias } else { None })?;
        let p = Matmul3Params {
            rows0: if which == 0 { rows } else { 0 },
            rows1: if which == 1 { rows } else { 0 },
            rows2: if which == 2 { rows } else { 0 },
            cols,
            ntok: n,
            eps: self.eps,
            has_bias: flag(bias.is_some()),
        };
        self.matmul3_dispatch(&p, ty, rows, cols, n, norm, if which == 2 && v_half { "_h" } else { "" })
    }

    /// `out[t] = act(Wgate . in[t]) * (Wup . in[t])` from a stacked `[2 * hidden, cols]` gate|up tensor; act is SiLU, or
    /// Gemma's gelu_tanh with `gelu`. `norm` folds the preceding rmsnorm (single token).
    pub fn swiglu(&mut self, t: &QTensor, wbuf: &Buffer, input: &Buffer, norm: Option<&Buffer>, out: &Buffer, gelu: bool, n: i32) -> Result<()> {
        if norm.is_some() && n != 1 {
            return Err(MetalError::Usage("fused rmsnorm needs a single token".into()));
        }
        let (hidden, cols, ty) = (t.rows() as i32 / 2, t.cols() as i32, t.qtype());
        self.bind(0, wbuf, 0)?;
        if t.is_split() {
            let up = self.up_buffer(t)?; // the up rows' view of a GGUF file (the kernels read it in place of the scales)
            self.bind(1, &up, 0)?;
        } else {
            self.bind(1, wbuf, scale_off(t))?;
        }
        self.bind(2, input, 0)?;
        self.bind(3, out, 0)?;
        self.bind_or_dummy(4, norm)?;
        let p = SwigluParams { hidden, cols, ntok: n, eps: self.eps, gelu: flag(gelu) };
        if norm.is_none() && self.use_mma(n, ty) {
            let k = self.mma_kernel("matmul_swiglu", MmaFamily::Swiglu, ty, hidden, cols, "");
            self.dispatch(&k, 5, &p, &[], 0, [mma_grid(hidden, MMA_BR / 2), mma_tiles(n), 1], [MM_THREADS, 1, 1])
        } else if norm.is_none() && n >= self.cfg.prefill_min_tokens {
            let gx = (hidden + SG_PER_TG * PF_UNITS - 1) / (SG_PER_TG * PF_UNITS);
            self.dispatch(&kernel_name("matmul_swiglu_pf", ty, ""), 5, &p, &[], 0, [gx, pf_tiles(n), 1], [MM_THREADS, 1, 1])
        } else if self.mv() {
            let threads = if norm.is_some() { MM_THREADS } else { self.mv_threads };
            let k = kernel_name(&self.mv_name("matmul_swiglu"), ty, if norm.is_some() { "_norm" } else { "" });
            let g = self.mv_grid(hidden, threads);
            self.dispatch(&k, 5, &p, &[], norm_tg_mem(norm, cols), [g, tok_tiles(n), 1], [threads, 1, 1])
        } else {
            let k = kernel_name("matmul_swiglu", ty, if norm.is_some() { "_norm" } else { "" });
            self.dispatch(&k, 5, &p, &[], norm_tg_mem(norm, cols), [row_grid(hidden), tok_tiles(n), 1], [MM_THREADS, 1, 1])
        }
    }

    // ---------------------------------------------------------------- norms and rope

    /// `out[t] = rmsnorm(in[t]) * weight` for n rows of the given width (`input` read from byte `in_off`).
    pub fn rmsnorm(&mut self, input: &Buffer, in_off: u64, weight: &Buffer, out: &Buffer, n: i32, width: i32) -> Result<()> {
        self.rmsnorm_to(input, in_off, weight, out, 0, n, width)
    }

    /// [`rmsnorm`](Self::rmsnorm) of n rows read from byte `in_off` of `input` and written from byte `out_off` of `out`.
    pub fn rmsnorm_to(&mut self, input: &Buffer, in_off: u64, weight: &Buffer, out: &Buffer, out_off: u64, n: i32, width: i32) -> Result<()> {
        self.bind(0, input, in_off)?;
        self.bind(1, weight, 0)?;
        self.bind(2, out, out_off)?;
        let p = NormParams { n: width, eps: self.eps };
        self.dispatch("rmsnorm", 3, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// `out[t] += rmsnorm(y[t]) * weight` for n rows of the given width (Glm4's post-norms).
    pub fn rmsnorm_add(&mut self, y: &Buffer, weight: &Buffer, out: &Buffer, n: i32, width: i32) -> Result<()> {
        self.bind(0, y, 0)?;
        self.bind(1, weight, 0)?;
        self.bind(2, out, 0)?;
        let p = NormParams { n: width, eps: self.eps };
        self.dispatch("rmsnorm_add", 3, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// Rotary embedding (`rope`: rotate-half pairs, `rope_il`: adjacent pairs) of the `2 * rot_half` dims from
    /// `rot_off` of every head: `n_heads` q heads in place, `n_k_heads` k heads read from `k_src` and written to
    /// `k_out` (as half when `k_half`: the f16 cache rows); `qw` / `kw` non-null = qk-norm first.
    pub fn rope(
        &mut self,
        adjacent: bool,
        k_half: bool,
        q: &Buffer,
        k_src: &Buffer,
        k_src_off: u64,
        k_out: &Buffer,
        k_out_off: u64,
        qw: Option<&Buffer>,
        kw: Option<&Buffer>,
        cos: &Buffer,
        sin: &Buffer,
        head_dim: i32,
        q_stride: i32,
        kv_stride: i32,
        n_heads: i32,
        n_k_heads: i32,
        pos: i32,
        rot_off: i32,
        rot_half: i32,
        n: i32,
    ) -> Result<()> {
        self.rope_core(adjacent, k_half, q, 0, k_src, k_src_off, k_out, k_out_off, qw, kw, cos, sin, head_dim, q_stride, kv_stride, n_heads, n_k_heads, pos, rot_off, rot_half, n, true)
    }

    /// [`rope`](Self::rope) for the one token at `pos` whose q row starts at byte `q_off` of `q` (batched decoding).
    pub fn rope_row(
        &mut self,
        adjacent: bool,
        k_half: bool,
        q: &Buffer,
        q_off: u64,
        k_src: &Buffer,
        k_src_off: u64,
        k_out: &Buffer,
        k_out_off: u64,
        qw: Option<&Buffer>,
        kw: Option<&Buffer>,
        cos: &Buffer,
        sin: &Buffer,
        head_dim: i32,
        q_stride: i32,
        kv_stride: i32,
        n_heads: i32,
        n_k_heads: i32,
        pos: i32,
        rot_off: i32,
        rot_half: i32,
    ) -> Result<()> {
        self.rope_core(adjacent, k_half, q, q_off, k_src, k_src_off, k_out, k_out_off, qw, kw, cos, sin, head_dim, q_stride, kv_stride, n_heads, n_k_heads, pos, rot_off, rot_half, 1, false)
    }

    /// [`rope`](Self::rope) for `n` tokens whose q rows start at byte `q_off` of `q` (mixed passes).
    pub fn rope_at(
        &mut self,
        adjacent: bool,
        k_half: bool,
        q: &Buffer,
        q_off: u64,
        k_src: &Buffer,
        k_src_off: u64,
        k_out: &Buffer,
        k_out_off: u64,
        qw: Option<&Buffer>,
        kw: Option<&Buffer>,
        cos: &Buffer,
        sin: &Buffer,
        head_dim: i32,
        q_stride: i32,
        kv_stride: i32,
        n_heads: i32,
        n_k_heads: i32,
        pos: i32,
        rot_off: i32,
        rot_half: i32,
        n: i32,
    ) -> Result<()> {
        self.rope_core(adjacent, k_half, q, q_off, k_src, k_src_off, k_out, k_out_off, qw, kw, cos, sin, head_dim, q_stride, kv_stride, n_heads, n_k_heads, pos, rot_off, rot_half, n, false)
    }

    fn rope_core(
        &mut self,
        adjacent: bool,
        k_half: bool,
        q: &Buffer,
        q_off: u64,
        k_src: &Buffer,
        k_src_off: u64,
        k_out: &Buffer,
        k_out_off: u64,
        qw: Option<&Buffer>,
        kw: Option<&Buffer>,
        cos: &Buffer,
        sin: &Buffer,
        head_dim: i32,
        q_stride: i32,
        kv_stride: i32,
        n_heads: i32,
        n_k_heads: i32,
        pos: i32,
        rot_off: i32,
        rot_half: i32,
        n: i32,
        pos_var: bool,
    ) -> Result<()> {
        self.bind(0, q, q_off)?;
        self.bind(1, k_src, k_src_off)?;
        self.bind_or_dummy(2, qw)?;
        self.bind_or_dummy(3, kw)?;
        self.bind(4, cos, 0)?;
        self.bind(5, sin, 0)?;
        self.bind(6, k_out, k_out_off)?;
        let p = RopeParams { head_dim, q_stride, kv_stride, n_heads, pos0: pos, eps: self.eps, use_norm: flag(qw.is_some()), rot_off, rot_half };
        let name = format!("{}{}", if adjacent { "rope_il" } else { "rope" }, if k_half && n_k_heads > 0 { "_h" } else { "" });
        self.dispatch(&name, 7, &p, if pos_var { &POS } else { &[] }, 0, [n_heads + n_k_heads, n, 1], [rot_half, 1, 1])
    }

    /// The q8 cache's rope: [`rope`](Self::rope) for the q heads and the k heads of the f32 staging rows `k_stage`, and
    /// [`kv_store_q8`](Self::kv_store_q8) of the rotated k and of `v_stage` into the cache rows at byte offset
    /// `cache_off` of `kc` / `vc`, in one dispatch (`rope_store_q8`; the same cache bytes). With `rotate`
    /// (`rope_store_q8r`, a q8 cache of Hadamard-rotated keys) the k heads are rotated before they are quantized and the
    /// q heads are written rotated, so `kv_store_q8_rot` is not needed.
    pub fn rope_store_q8(
        &mut self,
        adjacent: bool,
        rotate: bool,
        q: &Buffer,
        k_stage: &Buffer,
        v_stage: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        cache_off: u64,
        qw: Option<&Buffer>,
        kw: Option<&Buffer>,
        cos: &Buffer,
        sin: &Buffer,
        head_dim: i32,
        q_stride: i32,
        n_heads: i32,
        n_kv_heads: i32,
        pos: i32,
        rot_off: i32,
        rot_half: i32,
        n: i32,
    ) -> Result<()> {
        let kv_dim = head_dim * n_kv_heads;
        self.bind(0, q, 0)?;
        self.bind(1, k_stage, 0)?;
        self.bind_or_dummy(2, qw)?;
        self.bind_or_dummy(3, kw)?;
        self.bind(4, cos, 0)?;
        self.bind(5, sin, 0)?;
        self.bind(6, kc, cache_off)?;
        self.bind(7, v_stage, 0)?;
        self.bind(8, vc, cache_off)?;
        let p = RopeQ8Params {
            head_dim,
            q_stride,
            kv_stride: kv_dim,
            n_heads,
            pos0: pos,
            eps: self.eps,
            use_norm: flag(qw.is_some()),
            rot_off,
            rot_half,
            n_kv_heads,
            stride: KvDtype::Q8.row_bytes(kv_dim, n_kv_heads) as i32,
        };
        let name = format!("{}{}", if adjacent { "rope_il_store_q8" } else { "rope_store_q8" }, if rotate { "r" } else { "" });
        self.dispatch(&name, 9, &p, &POS, 0, [n_heads + 2 * n_kv_heads, n, 1], [rot_half, 1, 1])
    }

    // ---------------------------------------------------------------- attention

    /// `attention_t` (`kernel` names the instantiation) for n tokens at `pos`, one dispatch per tile of `ATT_TILE`
    /// tokens (the scores scratch holds a row of ctx floats per tile token and head). `groups` query heads share a
    /// threadgroup; `kc` / `vc` are the full caches; `out` receives rows of `o_stride` floats.
    pub fn attention(
        &mut self,
        kernel: &str,
        groups: i32,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        out: &Buffer,
        scores: &Buffer,
        n_heads: i32,
        n_kv_heads: i32,
        qk_dim: i32,
        v_dim: i32,
        pos: i32,
        ctx: i32,
        scale: f32,
        q_stride: i32,
        k_stride: i32,
        v_stride: i32,
        o_stride: i32,
        window: i32,
        softcap: f32,
        n: i32,
        ex: AttnExtra,
    ) -> Result<()> {
        self.attention_core(kernel, groups, q, 0, kc, vc, out, 0, scores, 0, n_heads, n_kv_heads, qk_dim, v_dim, pos, ctx, scale, q_stride, k_stride, v_stride, o_stride, window, softcap, n, ex, true)
    }

    /// [`attention`](Self::attention) for n tokens whose q rows start at byte `q_off` of `q`; the output rows start at
    /// byte `out_off` of `out` (mixed passes).
    pub fn attention_at(
        &mut self,
        kernel: &str,
        groups: i32,
        q: &Buffer,
        q_off: u64,
        kc: &Buffer,
        vc: &Buffer,
        out: &Buffer,
        out_off: u64,
        scores: &Buffer,
        n_heads: i32,
        n_kv_heads: i32,
        qk_dim: i32,
        v_dim: i32,
        pos: i32,
        ctx: i32,
        scale: f32,
        q_stride: i32,
        k_stride: i32,
        v_stride: i32,
        o_stride: i32,
        window: i32,
        softcap: f32,
        n: i32,
        ex: AttnExtra,
    ) -> Result<()> {
        self.attention_core(kernel, groups, q, q_off, kc, vc, out, out_off, scores, 0, n_heads, n_kv_heads, qk_dim, v_dim, pos, ctx, scale, q_stride, k_stride, v_stride, o_stride, window, softcap, n, ex, false)
    }

    /// Where [`attention_row`](Self::attention_row) binds the scores scratch, in bytes: 0, or a row's own slice of it (the
    /// scratch holds one slice of `heads * ctx` floats per tile token), so the attention dispatches of several rows write
    /// disjoint memory and can sit in one independent group.
    pub fn row_scores(&mut self, off: u64) {
        self.row_scores_off = off;
    }

    /// [`attention`](Self::attention) of the one token at `pos` whose q row starts at byte `q_off`; its output row goes
    /// to byte `out_off` (batched decoding).
    pub fn attention_row(
        &mut self,
        kernel: &str,
        groups: i32,
        q: &Buffer,
        q_off: u64,
        kc: &Buffer,
        vc: &Buffer,
        out: &Buffer,
        out_off: u64,
        scores: &Buffer,
        n_heads: i32,
        n_kv_heads: i32,
        qk_dim: i32,
        v_dim: i32,
        pos: i32,
        ctx: i32,
        scale: f32,
        q_stride: i32,
        k_stride: i32,
        v_stride: i32,
        o_stride: i32,
        window: i32,
        softcap: f32,
        ex: AttnExtra,
    ) -> Result<()> {
        let so = self.row_scores_off;
        self.attention_core(kernel, groups, q, q_off, kc, vc, out, out_off, scores, so, n_heads, n_kv_heads, qk_dim, v_dim, pos, ctx, scale, q_stride, k_stride, v_stride, o_stride, window, softcap, 1, ex, false)
    }

    fn attention_core(
        &mut self,
        kernel: &str,
        groups: i32,
        q: &Buffer,
        q_off: u64,
        kc: &Buffer,
        vc: &Buffer,
        out: &Buffer,
        out_off: u64,
        scores: &Buffer,
        scores_off: u64,
        n_heads: i32,
        n_kv_heads: i32,
        qk_dim: i32,
        v_dim: i32,
        pos: i32,
        ctx: i32,
        scale: f32,
        q_stride: i32,
        k_stride: i32,
        v_stride: i32,
        o_stride: i32,
        window: i32,
        softcap: f32,
        n: i32,
        ex: AttnExtra,
        pos_var: bool,
    ) -> Result<()> {
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, out, out_off)?;
        self.bind(4, scores, scores_off)?;
        self.bind_or_dummy(5, ex.ext.as_ref())?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(6, tbl.as_ref())?;
        let mut t0 = 0;
        while t0 < n {
            let p = AttnParams {
                n_heads,
                n_kv_heads,
                qk_dim,
                v_dim,
                pos0: pos,
                ctx,
                scale,
                q_stride,
                k_stride,
                v_stride,
                o_stride,
                window,
                token_offset: t0,
                softcap,
                page_shift: self.page_shift,
            };
            self.dispatch(kernel, 7, &p, if pos_var { &POS } else { &[] }, 0, [n_heads / groups, ATT_TILE.min(n - t0), 1], [ATT_THREADS, 1, 1])?;
            t0 += ATT_TILE;
        }
        Ok(())
    }

    /// `x row 0 = scale * embedding row tokens[slot]` (the token a previous step's argmax chose).
    pub fn embed_token(&mut self, embed: &QTensor, embed_buf: &Buffer, tokens: &Buffer, slot: i32, x: &Buffer, dim: i32, scale: f32) -> Result<()> {
        self.bind(0, embed_buf, 0)?;
        self.bind(1, embed_buf, scale_off(embed))?;
        self.bind(2, tokens, 0)?;
        self.bind(3, x, 0)?;
        let p = EmbedParams { cols: dim, slot, scale };
        self.dispatch(&kernel_name("embed_token", embed.qtype(), ""), 4, &p, &[("slot", Var::SlotIn)], 0, [1, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// `tokens[slot] = argmax of v[0 .. n)` (lowest index among equal maxima).
    pub fn argmax(&mut self, v: &Buffer, n: i32, tokens: &Buffer, slot: i32) -> Result<()> {
        self.bind(0, v, 0)?;
        self.bind(1, tokens, 0)?;
        let p = ArgmaxParams { n, slot };
        self.dispatch("argmax", 2, &p, &[("slot", Var::SlotOut)], 0, [1, 1, 1], [ROW_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- KV cache stores

    /// `kv_store_q8`: quantizes the n f32 staging rows of k and v (`[n, kvDim]`) into the q8 cache rows at byte offset
    /// `off` of `kc` / `vc` (row stride `kvDim + 4 * kvHeads`: int8 values, then a scale per head).
    pub fn kv_store_q8(&mut self, k_stage: &Buffer, v_stage: &Buffer, kc: &Buffer, vc: &Buffer, off: u64, head_dim: i32, kv_heads: i32, pos: i32, n: i32) -> Result<()> {
        self.kv_store_q8_core(k_stage, 0, v_stage, 0, kc, vc, off, head_dim, kv_heads, pos, n, true)
    }

    /// [`kv_store_q8`](Self::kv_store_q8) of one token: its f32 staging rows at bytes `k_off` / `v_off`, its cache rows
    /// at byte offset `off`.
    pub fn kv_store_q8_row(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, off: u64, head_dim: i32, kv_heads: i32, pos: i32) -> Result<()> {
        self.kv_store_q8_core(k_stage, k_off, v_stage, v_off, kc, vc, off, head_dim, kv_heads, pos, 1, false)
    }

    /// [`kv_store_q8`](Self::kv_store_q8) (paged cache) for n staging rows that start at bytes `k_off` / `v_off`.
    pub fn kv_store_q8_at(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, head_dim: i32, kv_heads: i32, pos: i32, n: i32) -> Result<()> {
        self.kv_store_q8_core(k_stage, k_off, v_stage, v_off, kc, vc, 0, head_dim, kv_heads, pos, n, false)
    }

    fn kv_store_q8_core(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, off: u64, head_dim: i32, kv_heads: i32, pos: i32, n: i32, pos_var: bool) -> Result<()> {
        let kv_dim = head_dim * kv_heads;
        self.bind(0, k_stage, k_off)?;
        self.bind(1, v_stage, v_off)?;
        self.bind(2, kc, off)?;
        self.bind(3, vc, off)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(4, tbl.as_ref())?;
        // paged: the buffers are bound at row 0 (off == 0) and the rows of positions pos .. pos + n - 1 come from the table
        let p = KvStoreParams { head_dim, kv_dim, n_kv_heads: kv_heads, stride: KvDtype::Q8.row_bytes(kv_dim, kv_heads) as i32, pos, page_shift: self.page_shift };
        self.dispatch("kv_store_q8", 5, &p, if pos_var { &POS_PLAIN } else { &[] }, 0, [2 * kv_heads, n, 1], [32, 1, 1])
    }

    /// `kv_store_pg`: the paged f32 / f16 cache's store of the n f32 staging rows of k and v (`[n, kvDim]`, k already
    /// rotated) into the pool rows of positions `pos .. pos + n - 1` (rounded to half for `half`). The staging rows are
    /// bound at bytes `k_off` / `v_off`.
    pub fn kv_store_paged(&mut self, half: bool, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, kv_dim: i32, pos: i32, n: i32) -> Result<()> {
        self.bind(0, k_stage, k_off)?;
        self.bind(1, v_stage, v_off)?;
        self.bind(2, kc, 0)?;
        self.bind(3, vc, 0)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(4, tbl.as_ref())?;
        let p = KvPagedParams { kv_dim, stride: kv_dim, pos, page_shift: self.page_shift };
        self.dispatch(if half { "kv_store_pg_h" } else { "kv_store_pg" }, 5, &p, &POS_PLAIN, 0, [2 * channel_grid(kv_dim), n, 1], [CHANNEL_THREADS, 1, 1])
    }

    /// `kv_store_q8r`: [`kv_store_q8`](Self::kv_store_q8) for a q8 cache of rotated keys: k is Hadamard-rotated before it
    /// is quantized and the chunk's query rows (`q`, `[n, heads * headDim]`) are rotated in place.
    pub fn kv_store_q8_rot(&mut self, k_stage: &Buffer, v_stage: &Buffer, kc: &Buffer, vc: &Buffer, off: u64, q: &Buffer, head_dim: i32, kv_heads: i32, heads: i32, pos: i32, n: i32) -> Result<()> {
        self.kv_store_q8_rot_core(k_stage, 0, v_stage, 0, kc, vc, off, q, 0, head_dim, kv_heads, heads, pos, n, true)
    }

    /// [`kv_store_q8_rot`](Self::kv_store_q8_rot) of one token: staging rows at bytes `k_off` / `v_off`, its q row at
    /// byte `q_off`, its cache rows at `off`.
    pub fn kv_store_q8_rot_row(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, off: u64, q: &Buffer, q_off: u64, head_dim: i32, kv_heads: i32, heads: i32, pos: i32) -> Result<()> {
        self.kv_store_q8_rot_core(k_stage, k_off, v_stage, v_off, kc, vc, off, q, q_off, head_dim, kv_heads, heads, pos, 1, false)
    }

    /// [`kv_store_q8_rot`](Self::kv_store_q8_rot) (paged cache) for n staging rows that start at bytes `k_off` / `v_off`
    /// and query rows at `q_off`.
    pub fn kv_store_q8_rot_at(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, q: &Buffer, q_off: u64, head_dim: i32, kv_heads: i32, heads: i32, pos: i32, n: i32) -> Result<()> {
        self.kv_store_q8_rot_core(k_stage, k_off, v_stage, v_off, kc, vc, 0, q, q_off, head_dim, kv_heads, heads, pos, n, false)
    }

    fn kv_store_q8_rot_core(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, off: u64, q: &Buffer, q_off: u64, head_dim: i32, kv_heads: i32, heads: i32, pos: i32, n: i32, pos_var: bool) -> Result<()> {
        let kv_dim = head_dim * kv_heads;
        self.bind(0, k_stage, k_off)?;
        self.bind(1, v_stage, v_off)?;
        self.bind(2, kc, off)?;
        self.bind(3, vc, off)?;
        self.bind(4, q, q_off)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(5, tbl.as_ref())?;
        let p = KvStoreQ8RParams { head_dim, kv_dim, n_kv_heads: kv_heads, q_stride: heads * head_dim, stride: KvDtype::Q8.row_bytes(kv_dim, kv_heads) as i32, pos, page_shift: self.page_shift };
        self.dispatch("kv_store_q8r", 6, &p, if pos_var { &POS_PLAIN } else { &[] }, 0, [2 * kv_heads + heads, n, 1], [32, 1, 1])
    }

    fn bind_ring(&mut self, i: usize, ring: Option<&Q4Ring>) -> Result<()> {
        self.bind_or_dummy(i, ring.map(|r| &r.k))?;
        self.bind_or_dummy(i + 1, ring.map(|r| &r.v))?;
        self.bind_or_dummy(i + 2, ring.map(|r| &r.tags))
    }

    /// `kv_store_q4`: the n f32 staging rows of k (Hadamard-rotated here) and v quantized into the q4 cache rows at byte
    /// offset `off` of `kc` / `vc`, the chunk's query rows (`q`, `[n, heads * headDim]`) rotated in place, and with a
    /// ring the rows and tags of positions `[pos, pos + n)`.
    pub fn kv_store_q4(&mut self, k_stage: &Buffer, v_stage: &Buffer, kc: &Buffer, vc: &Buffer, off: u64, q: &Buffer, ring: Option<&Q4Ring>, head_dim: i32, kv_heads: i32, heads: i32, pos: i32, n: i32) -> Result<()> {
        self.kv_store_q4_core(k_stage, 0, v_stage, 0, kc, vc, off, q, 0, ring, head_dim, kv_heads, heads, pos, n, true)
    }

    /// [`kv_store_q4`](Self::kv_store_q4) of one token: its f32 staging rows at bytes `k_off` / `v_off`, its q row
    /// (rotated in place) at byte `q_off` of `q`, its cache rows at byte offset `off`, and the ring slot of its position.
    pub fn kv_store_q4_row(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, off: u64, q: &Buffer, q_off: u64, ring: Option<&Q4Ring>, head_dim: i32, kv_heads: i32, heads: i32, pos: i32) -> Result<()> {
        self.kv_store_q4_core(k_stage, k_off, v_stage, v_off, kc, vc, off, q, q_off, ring, head_dim, kv_heads, heads, pos, 1, false)
    }

    fn kv_store_q4_core(&mut self, k_stage: &Buffer, k_off: u64, v_stage: &Buffer, v_off: u64, kc: &Buffer, vc: &Buffer, off: u64, q: &Buffer, q_off: u64, ring: Option<&Q4Ring>, head_dim: i32, kv_heads: i32, heads: i32, pos: i32, n: i32, pos_var: bool) -> Result<()> {
        let kv_dim = head_dim * kv_heads;
        self.bind(0, k_stage, k_off)?;
        self.bind(1, v_stage, v_off)?;
        self.bind(2, kc, off)?;
        self.bind(3, vc, off)?;
        self.bind(4, q, q_off)?;
        self.bind_ring(5, ring)?;
        let p = KvStoreQ4Params {
            head_dim,
            kv_dim,
            n_kv_heads: kv_heads,
            q_stride: heads * head_dim,
            stride: KvDtype::Q4.row_bytes(kv_dim, kv_heads) as i32,
            pos0: pos,
            ring_cap: ring.map_or(0, |r| r.cap),
            rotate: flag(self.cfg.q4_rotate),
        };
        self.dispatch("kv_store_q4", 8, &p, if pos_var { &POS } else { &[] }, 0, [2 * kv_heads + heads, n, 1], [32, 1, 1])
    }

    /// `kv_put`: copies the f32 row of `kv_dim` values at byte `src_off` of `src` into the cache row at byte `dst_off`
    /// of `dst`, rounded to half when `half` (the f16 cache).
    pub fn kv_put(&mut self, half: bool, src: &Buffer, src_off: u64, dst: &Buffer, dst_off: u64, kv_dim: i32) -> Result<()> {
        self.kv_put_rows(half, src, src_off, dst, dst_off, kv_dim, kv_dim, 1)
    }

    /// `kv_put` for `n` contiguous f32 rows: row `t` at `src_off + t * kv_dim` elements of `src` into the cache row at
    /// `dst_off + t * row_stride` elements of `dst`, rounded to half when `half`. Used for Gemma 4's V-normed rows.
    pub fn kv_put_rows(&mut self, half: bool, src: &Buffer, src_off: u64, dst: &Buffer, dst_off: u64, kv_dim: i32, row_stride: i32, n: i32) -> Result<()> {
        self.bind(0, src, src_off)?;
        self.bind(1, dst, dst_off)?;
        let p = KvPutParams { kv_dim, stride: row_stride };
        self.dispatch(if half { "kv_put_h" } else { "kv_put" }, 2, &p, &[], 0, [channel_grid(kv_dim), n, 1], [CHANNEL_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- q4 cache attention

    /// `attention_q4_t` (`attention_q4` / `attention_g1_d{64,128,256}_q4`) for the n tokens at `pos`, in tiles of
    /// `ATT_TILE` tokens; `scale` is the score scale divided by the Hadamard block.
    pub fn attention_q4(&mut self, kernel: &str, q: &Buffer, kc: &Buffer, vc: &Buffer, out: &Buffer, scores: &Buffer, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, o_stride: i32, window: i32, softcap: f32, n: i32) -> Result<()> {
        self.attention_q4_core(kernel, q, 0, kc, vc, out, 0, scores, ring, n_heads, n_kv_heads, head_dim, pos, ctx, scale, q_stride, stride, o_stride, window, softcap, n, true)
    }

    /// [`attention_q4`](Self::attention_q4) of the one token at `pos` whose (rotated) q row starts at byte `q_off`; its
    /// output goes to byte `out_off`.
    pub fn attention_q4_row(&mut self, kernel: &str, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, out: &Buffer, out_off: u64, scores: &Buffer, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, o_stride: i32, window: i32, softcap: f32) -> Result<()> {
        self.attention_q4_core(kernel, q, q_off, kc, vc, out, out_off, scores, ring, n_heads, n_kv_heads, head_dim, pos, ctx, scale, q_stride, stride, o_stride, window, softcap, 1, false)
    }

    fn attention_q4_core(&mut self, kernel: &str, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, out: &Buffer, out_off: u64, scores: &Buffer, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, o_stride: i32, window: i32, softcap: f32, n: i32, pos_var: bool) -> Result<()> {
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, out, out_off)?;
        self.bind(4, scores, 0)?;
        self.bind_ring(5, ring)?;
        let mut t0 = 0;
        while t0 < n {
            let p = AttnQ4Params {
                n_heads,
                n_kv_heads,
                qk_dim: head_dim,
                pos0: pos,
                ctx,
                scale,
                q_stride,
                stride,
                o_stride,
                window,
                token_offset: t0,
                softcap,
                recent: ring.map_or(0, |r| r.recent),
                ring_cap: ring.map_or(0, |r| r.cap),
            };
            self.dispatch(kernel, 8, &p, if pos_var { &POS } else { &[] }, 0, [n_heads, ATT_TILE.min(n - t0), 1], [ATT_THREADS, 1, 1])?;
            t0 += ATT_TILE;
        }
        Ok(())
    }

    /// Flash prefill over a q4 cache: `attention_fa_d{headDim}_q4`.
    pub fn flash_prefill_q4(&mut self, head_dim: i32, q: &Buffer, kc: &Buffer, vc: &Buffer, out: &Buffer, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, pos: i32, n: i32, scale: f32, q_stride: i32, stride: i32, o_stride: i32, window: i32, softcap: f32) -> Result<()> {
        self.bind(0, q, 0)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, out, 0)?;
        self.bind_ring(4, ring)?;
        let p = FlashQ4Params { n_heads, n_kv_heads, pos0: pos, ntok: n, scale, q_stride, stride, o_stride, window, softcap, recent: ring.map_or(0, |r| r.recent), ring_cap: ring.map_or(0, |r| r.cap) };
        self.dispatch(&format!("attention_fa_d{head_dim}_q4"), 7, &p, &[], 0, [n_heads, (n + FA_ROWS - 1) / FA_ROWS, 1], [FA_THREADS, 1, 1])
    }

    /// Flash decoding over a q4 cache: `attention_split_q4`, then `attention_combine`.
    pub fn flash_attention_q4(&mut self, q: &Buffer, kc: &Buffer, vc: &Buffer, part: &Buffer, scores: &Buffer, out: &Buffer, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, window: i32, softcap: f32) -> Result<()> {
        self.flash_attention_q4_core(q, 0, kc, vc, part, scores, out, 0, ring, n_heads, n_kv_heads, head_dim, pos, ctx, scale, q_stride, stride, window, softcap, true)
    }

    /// [`flash_attention_q4`](Self::flash_attention_q4) of the one token at `pos` whose q row starts at byte `q_off`; its
    /// output goes to byte `out_off`.
    pub fn flash_attention_q4_row(&mut self, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, part: &Buffer, scores: &Buffer, out: &Buffer, out_off: u64, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, window: i32, softcap: f32) -> Result<()> {
        self.flash_attention_q4_core(q, q_off, kc, vc, part, scores, out, out_off, ring, n_heads, n_kv_heads, head_dim, pos, ctx, scale, q_stride, stride, window, softcap, false)
    }

    fn flash_attention_q4_core(&mut self, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, part: &Buffer, scores: &Buffer, out: &Buffer, out_off: u64, ring: Option<&Q4Ring>, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, window: i32, softcap: f32, pos_var: bool) -> Result<()> {
        let n_split = self.flash_splits(pos, window);
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, part, 0)?;
        self.bind(4, scores, 0)?;
        self.bind_ring(5, ring)?;
        // chunk 0: the kernel derives the keys per split from the position (as attention_split), so a recorded decode
        // step stays valid while n_split does
        let p = AttnSplitQ4Params { n_heads, n_kv_heads, head_dim, pos0: pos, ctx, scale, q_stride, stride, window, softcap, n_split, chunk: 0, recent: ring.map_or(0, |r| r.recent), ring_cap: ring.map_or(0, |r| r.cap) };
        self.dispatch("attention_split_q4", 8, &p, if pos_var { &POS } else { &[] }, 0, [n_heads, n_split, 1], [ATT_THREADS, 1, 1])?;
        self.combine(part, out, out_off, n_heads, head_dim, n_split)
    }

    /// `attention_combine`: merges the `n_split` partial softmaxes of `part` into `out` at byte `out_off`.
    fn combine(&mut self, part: &Buffer, out: &Buffer, out_off: u64, n_heads: i32, head_dim: i32, n_split: i32) -> Result<()> {
        self.bind(0, part, 0)?;
        self.bind(1, out, out_off)?;
        let p = AttnCombineParams { n_heads, head_dim, n_split };
        self.dispatch("attention_combine", 2, &p, &[], 0, [n_heads, 1, 1], [ROW_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- flash attention

    /// Flash-attention prefill of the n tokens at `pos` (`attention_fa`, or `attention_fb` when the tuner chose it): one
    /// dispatch over (heads, n / `FA_ROWS` tiles), no scores scratch. `kc` / `vc` are the full caches with row stride
    /// `k_stride` (elements; q8: bytes).
    pub fn flash_prefill(&mut self, kv: KvDtype, head_dim: i32, q: &Buffer, kc: &Buffer, vc: &Buffer, out: &Buffer, n_heads: i32, n_kv_heads: i32, pos: i32, n: i32, scale: f32, q_stride: i32, k_stride: i32, o_stride: i32, window: i32, softcap: f32) -> Result<()> {
        self.flash_prefill_at(kv, head_dim, q, 0, kc, vc, out, 0, n_heads, n_kv_heads, pos, n, scale, q_stride, k_stride, o_stride, window, softcap)
    }

    /// [`flash_prefill`](Self::flash_prefill) for n tokens whose q rows start at byte `q_off` of `q`; the output rows
    /// start at byte `out_off` of `out`.
    pub fn flash_prefill_at(&mut self, kv: KvDtype, head_dim: i32, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, out: &Buffer, out_off: u64, n_heads: i32, n_kv_heads: i32, pos: i32, n: i32, scale: f32, q_stride: i32, k_stride: i32, o_stride: i32, window: i32, softcap: f32) -> Result<()> {
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, out, out_off)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(4, tbl.as_ref())?;
        let p = FlashParams { n_heads, n_kv_heads, pos0: pos, ntok: n, scale, q_stride, k_stride, o_stride, window, softcap, page_shift: self.page_shift };
        let name = format!("{}_d{head_dim}{}", self.flash_prefill_kernel, kv.suffix());
        self.dispatch(&name, 5, &p, &[], 0, [n_heads, (n + FA_ROWS - 1) / FA_ROWS, 1], [FA_THREADS, 1, 1])
    }

    /// Flash decoding for the single token at `pos`: `attention_split` over (heads, n_split) into the partials buffer
    /// `part` (`heads * FLASH_SPLITS * (headDim + 2)` floats), then `attention_combine` into `out`.
    pub fn flash_attention(&mut self, kv: KvDtype, q: &Buffer, kc: &Buffer, vc: &Buffer, part: &Buffer, scores: &Buffer, out: &Buffer, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, kv_stride: i32, window: i32, softcap: f32) -> Result<()> {
        let n_split = self.flash_splits(pos, window);
        // chunk 0: the kernel derives the keys per split from the position, ceil(keys / nSplit), so a recorded decode
        // step stays valid while n_split does (MetalBackend's step key)
        self.flash_attention_core(kv, q, 0, kc, vc, part, scores, out, 0, n_heads, n_kv_heads, head_dim, pos, ctx, scale, q_stride, kv_stride, window, softcap, n_split, 0, true)
    }

    /// [`flash_attention`](Self::flash_attention) of the one token at `pos` whose q row starts at byte `q_off`; its
    /// output row goes to `out_off` (batched decoding: the chunk is explicit and `pos` is not a step variable).
    pub fn flash_attention_row(&mut self, kv: KvDtype, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, part: &Buffer, scores: &Buffer, out: &Buffer, out_off: u64, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, kv_stride: i32, window: i32, softcap: f32) -> Result<()> {
        let len = pos + 1;
        let first = if window > 0 { (len - window).max(0) } else { 0 };
        let keys = len - first;
        let n_split = self.flash_splits(pos, window); // the instance's chunk, as flash_attention uses
        let chunk = (keys + n_split - 1) / n_split;
        self.flash_attention_core(kv, q, q_off, kc, vc, part, scores, out, out_off, n_heads, n_kv_heads, head_dim, pos, ctx, scale, q_stride, kv_stride, window, softcap, n_split, chunk, false)
    }

    fn flash_attention_core(&mut self, kv: KvDtype, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, part: &Buffer, scores: &Buffer, out: &Buffer, out_off: u64, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, q_stride: i32, kv_stride: i32, window: i32, softcap: f32, n_split: i32, chunk: i32, pos_var: bool) -> Result<()> {
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, part, 0)?;
        self.bind(4, scores, 0)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(5, tbl.as_ref())?;
        let p = AttnSplitParams { n_heads, n_kv_heads, head_dim, pos0: pos, ctx, scale, q_stride, kv_stride, window, softcap, n_split, chunk, page_shift: self.page_shift };
        let name = format!("attention_split{}{}", split_suffix(head_dim), kv.suffix());
        self.dispatch(&name, 6, &p, if pos_var { &POS } else { &[] }, 0, [n_heads, n_split, 1], [ATT_THREADS, 1, 1])?;
        self.combine(part, out, out_off, n_heads, head_dim, n_split)
    }

    /// `attention_dec` for the single token at `pos` whose q row starts at byte `q_off`; its output row goes to byte
    /// `out_off` of `out`. With more than one split the partials go to `part` (`heads * splits * (headDim + 2)` floats)
    /// and `attention_combine` merges them into `out`.
    pub fn decode_attention(&mut self, kv: KvDtype, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, part: &Buffer, out: &Buffer, out_off: u64, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, kv_stride: i32, window: i32, softcap: f32) -> Result<()> {
        let n_split = self.dec_splits(pos, window);
        let group = dec_group_for(self.cfg.dec_group, n_heads, n_kv_heads, head_dim);
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, part, 0)?;
        self.bind(4, out, out_off)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(5, tbl.as_ref())?;
        // chunk 0: the kernel derives the keys per split from the position, so a recorded decode step stays valid while
        // n_split does (MetalBackend's step key)
        let p = AttnSplitParams { n_heads, n_kv_heads, head_dim, pos0: pos, ctx, scale, q_stride: n_heads * head_dim, kv_stride, window, softcap, n_split, chunk: 0, page_shift: self.page_shift };
        let suffix = if kv == KvDtype::F16 && !self.cfg.dec_wide { "_h4" } else { kv.suffix() };
        let name = format!("attention_dec_g{group}_d{head_dim}{suffix}");
        self.dispatch(&name, 6, &p, &POS, 0, [n_heads / group, (n_split + DEC_SG - 1) / DEC_SG, 1], [DEC_THREADS, 1, 1])?;
        if n_split > 1 {
            self.combine(part, out, out_off, n_heads, head_dim, n_split)?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------- sparse decode attention (docs/27)

    /// Recomputes the key summaries (`kv_summary`) of the blocks that hold the `n` positions starting at `pos`, from
    /// their valid rows, into `sums` (one layer's summary buffer). Run after the keys are stored.
    pub fn kv_summary(&mut self, kv: KvDtype, kc: &Buffer, sums: &Buffer, head_dim: i32, n_kv_heads: i32, stride: i32, pos: i32, n: i32) -> Result<()> {
        let shift = self.page_shift;
        let touched = ((pos + n - 1) >> shift) - (pos >> shift) + 1;
        self.bind(0, kc, 0)?;
        self.bind(1, sums, 0)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(2, tbl.as_ref())?;
        let p = KvSummaryParams { head_dim, n_kv_heads, stride, pos, n, page_shift: shift };
        self.dispatch(&format!("kv_summary{}", kv.suffix()), 3, &p, &POS_PLAIN, 0, [n_kv_heads, touched, 1], [head_dim, 1, 1])
    }

    /// Attention of the token at `pos` over the blocks its query selects (docs/27): `sparse_score` bounds every block
    /// with the query, `sparse_select` picks the sinks, the best `cfg.blocks` candidates and the window per kv head, and
    /// `attention_dec_sp` attends over them (partials in `part`, merged by `attention_combine`). The caller has run
    /// [`kv_summary`](Self::kv_summary) for this position and checked that the context has more blocks than
    /// `cfg.budget(B)`. `scores`: `nKvHeads * ctxBlocks` floats, `sel`: `nKvHeads * budget` ints, scratch shared by the
    /// layers.
    pub fn decode_attention_sparse(&mut self, kv: KvDtype, q: &Buffer, q_off: u64, kc: &Buffer, vc: &Buffer, sums: &Buffer, scores: &Buffer, sel: &Buffer, part: &Buffer, out: &Buffer, out_off: u64, n_heads: i32, n_kv_heads: i32, head_dim: i32, pos: i32, ctx: i32, scale: f32, kv_stride: i32, softcap: f32, cfg: &KvSparse) -> Result<()> {
        let shift = self.page_shift;
        let block_tokens = 1 << shift;
        let ctx_blocks = (ctx + block_tokens - 1) / block_tokens;
        let budget = cfg.budget(block_tokens);
        self.bind(0, q, q_off)?;
        self.bind(1, sums, 0)?;
        let tbl = self.page_tbl;
        self.bind_or_dummy(2, tbl.as_ref())?;
        self.bind(3, scores, 0)?;
        let p = SparseScoreParams { n_heads, n_kv_heads, pos, page_shift: shift, score_stride: ctx_blocks, per_group: SPARSE_PER_GROUP };
        self.dispatch(&format!("sparse_score_d{head_dim}"), 4, &p, &POS_PLAIN, 0, [(ctx_blocks + SPARSE_PER_GROUP - 1) / SPARSE_PER_GROUP, n_kv_heads, 1], [DEC_THREADS, 1, 1])?;
        self.bind(0, scores, 0)?;
        self.bind_or_dummy(1, tbl.as_ref())?;
        self.bind(2, sel, 0)?;
        let p = SparseSelectParams { n_kv_heads, pos, page_shift: shift, sink: cfg.sink_blocks(block_tokens), win: cfg.window_blocks(block_tokens), top_k: cfg.blocks, score_stride: ctx_blocks, sel_stride: budget };
        self.dispatch("sparse_select", 3, &p, &POS_PLAIN, 0, [n_kv_heads, 1, 1], [256, 1, 1])?;
        let n_split = self.sparse_splits(budget, block_tokens);
        let group = dec_group_for(self.cfg.dec_group, n_heads, n_kv_heads, head_dim);
        self.bind(0, q, q_off)?;
        self.bind(1, kc, 0)?;
        self.bind(2, vc, 0)?;
        self.bind(3, part, 0)?;
        self.bind(4, out, out_off)?;
        self.bind(5, sel, 0)?;
        let p = AttnDecSpParams { n_heads, n_kv_heads, head_dim, pos0: pos, ctx, scale, q_stride: n_heads * head_dim, kv_stride, window: 0, softcap, n_split, chunk: 0, page_shift: shift, sel_stride: budget, sel_blocks: budget };
        self.dispatch(&format!("attention_dec_sp_g{group}_d{head_dim}{}", kv.suffix()), 6, &p, &POS, 0, [n_heads / group, (n_split + DEC_SG - 1) / DEC_SG, 1], [DEC_THREADS, 1, 1])?;
        if n_split > 1 {
            self.combine(part, out, out_off, n_heads, head_dim, n_split)?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------- mixture of experts

    /// Softmax top-k routing of n rows of `x`: `assign[t * topK + k]` and the (optionally renormalised) weights. With
    /// `counts` (experts on the CPU): also `gassign[slot] = map[expert]` and `counts[expert] += 1` per pick.
    pub fn router(&mut self, x: &Buffer, w: &Buffer, assign: &Buffer, rw: &Buffer, n_experts: i32, dim: i32, top_k: i32, normalize: bool, map: Option<&Buffer>, gassign: Option<&Buffer>, counts: Option<&Buffer>, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, assign, 0)?;
        self.bind(3, rw, 0)?;
        self.bind_or_dummy(4, map)?;
        self.bind_or_dummy(5, gassign)?;
        self.bind_or_dummy(6, counts)?;
        let p = RouterParams { n_experts, dim, top_k, normalize: flag(normalize), remap: flag(counts.is_some()) };
        self.dispatch("router", 7, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// DeepSeek routing (see `router_ds` in kernels.metal and `DeepSeekRouter.java`); `bias` only for noaux_tc.
    pub fn router_ds(&mut self, x: &Buffer, w: &Buffer, assign: &Buffer, rw: &Buffer, bias: Option<&Buffer>, n_experts: i32, dim: i32, top_k: i32, normalize: bool, n_group: i32, topk_group: i32, sigmoid: bool, method: i32, scale_always: bool, routed_scale: f32, map: Option<&Buffer>, gassign: Option<&Buffer>, counts: Option<&Buffer>, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, assign, 0)?;
        self.bind(3, rw, 0)?;
        self.bind_or_dummy(4, bias)?;
        self.bind_or_dummy(5, map)?;
        self.bind_or_dummy(6, gassign)?;
        self.bind_or_dummy(7, counts)?;
        let p = RouterDsParams { n_experts, dim, top_k, normalize: flag(normalize), n_group, topk_group, sigmoid_score: flag(sigmoid), method, scale_always: flag(scale_always), routed_scale, remap: flag(counts.is_some()) };
        self.dispatch("router_ds", 8, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// [`rmsnorm`](Self::rmsnorm) of the n rows of `x` with `norm_w` into `xn`, and [`router`](Self::router) on `xn`, in
    /// one dispatch (`router_norm`, bit-identical): the norm before a MoE layer's experts.
    pub fn router_norm(&mut self, x: &Buffer, norm_w: &Buffer, xn: &Buffer, w: &Buffer, assign: &Buffer, rw: &Buffer, n_experts: i32, dim: i32, top_k: i32, normalize: bool, map: Option<&Buffer>, gassign: Option<&Buffer>, counts: Option<&Buffer>, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, assign, 0)?;
        self.bind(3, rw, 0)?;
        self.bind_or_dummy(4, map)?;
        self.bind_or_dummy(5, gassign)?;
        self.bind_or_dummy(6, counts)?;
        self.bind(7, norm_w, 0)?;
        self.bind(8, xn, 0)?;
        let p = RouterNormParams { n_experts, dim, top_k, normalize: flag(normalize), remap: flag(counts.is_some()), eps: self.eps };
        self.dispatch("router_norm", 9, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// [`rmsnorm`](Self::rmsnorm) into `xn` and [`router_ds`](Self::router_ds) on it in one dispatch (`router_ds_norm`).
    pub fn router_ds_norm(&mut self, x: &Buffer, norm_w: &Buffer, xn: &Buffer, w: &Buffer, assign: &Buffer, rw: &Buffer, bias: Option<&Buffer>, n_experts: i32, dim: i32, top_k: i32, normalize: bool, n_group: i32, topk_group: i32, sigmoid: bool, method: i32, scale_always: bool, routed_scale: f32, map: Option<&Buffer>, gassign: Option<&Buffer>, counts: Option<&Buffer>, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, assign, 0)?;
        self.bind(3, rw, 0)?;
        self.bind_or_dummy(4, bias)?;
        self.bind_or_dummy(5, map)?;
        self.bind_or_dummy(6, gassign)?;
        self.bind_or_dummy(7, counts)?;
        self.bind(8, norm_w, 0)?;
        self.bind(9, xn, 0)?;
        let p = RouterDsNormParams { n_experts, dim, top_k, normalize: flag(normalize), n_group, topk_group, sigmoid_score: flag(sigmoid), method, scale_always: flag(scale_always), routed_scale, remap: flag(counts.is_some()), eps: self.eps };
        self.dispatch("router_ds_norm", 10, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// Per-slot gate/up projections with SwiGLU: `out[slot, :]` for the `n * topK` slots of `assign` (`moe_up`);
    /// `mm` carries the experts' arithmetic beyond plain SwiGLU, `rw` is read for the weight on the input.
    pub fn moe_up(&mut self, gate_up: &QTensor, wbuf: &Buffer, x: &Buffer, assign: &Buffer, out: &Buffer, moe_dim: i32, top_k: i32, n: i32, mm: &MoeMath, rw: Option<&Buffer>) -> Result<()> {
        self.bind(0, wbuf, 0)?;
        if gate_up.is_split() {
            let up = self.up_buffer(gate_up)?; // the up experts' view of a GGUF file
            self.bind(1, &up, 0)?;
        } else {
            self.bind(1, wbuf, scale_off(gate_up))?;
        }
        self.bind(2, x, 0)?;
        self.bind(3, assign, 0)?;
        self.bind(4, out, 0)?;
        self.bind_or_dummy(5, mm.gub.as_ref())?;
        self.bind_or_dummy(6, rw)?;
        let p = MoeXParams { rows_per_expert: 2 * moe_dim, cols: gate_up.cols() as i32, top_k, flags: mm.flags, limit: mm.limit, alpha: mm.alpha }; // rows per expert: gate | up
        self.dispatch(&kernel_name("moe_up", gate_up.qtype(), ""), 7, &p, &[], 0, [row_grid(moe_dim), n * top_k, 1], [MM_THREADS, 1, 1])
    }

    /// The grouped MoE block of n tokens: slots sorted by expert into tiles, gate/up and down projections per tile on
    /// the simdgroup-matrix core, then `x[t] +=` the weighted rows of the token's topK slots.
    pub fn moe_grouped(&mut self, gate_up: &QTensor, b_gate_up: &Buffer, down: &QTensor, b_down: &Buffer, xb: &Buffer, assign: &Buffer, rw: &Buffer, order: &Buffer, tiles: &Buffer, hidden: &Buffer, ys: &Buffer, x: &Buffer, experts: i32, moe_dim: i32, dim: i32, top_k: i32, n: i32, mm: &MoeMath) -> Result<()> {
        let slots = n * top_k;
        let max_tiles = moe_max_tiles(slots, experts);
        self.bind(0, assign, 0)?;
        self.bind(1, order, 0)?;
        self.bind(2, tiles, 0)?;
        let p = MoeSortParams { slots, experts, max_tiles };
        self.dispatch("moe_sort", 3, &p, &[], 0, [1, 1, 1], [ROW_THREADS, 1, 1])?;
        self.moe_up_tiles(gate_up, b_gate_up, xb, order, tiles, hidden, moe_dim, top_k, max_tiles, mm, Some(rw))?;
        self.moe_down_tiles(down, b_down, hidden, order, tiles, rw, ys, dim, top_k, max_tiles, mm)?;
        self.bind(0, ys, 0)?;
        self.bind(1, assign, 0)?;
        self.bind(2, x, 0)?;
        let p = MoeParams { rows_per_expert: dim, cols: moe_dim, top_k };
        self.dispatch("moe_combine", 3, &p, &[], 0, [(dim + ROW_THREADS - 1) / ROW_THREADS, n, 1], [ROW_THREADS, 1, 1])
    }

    /// `hidden[s] = silu(Wgate_e . x[s / topK]) * (Wup_e . x[s / topK])` for the slots of the expert tiles in `tiles`
    /// (moe_sort's list, at most `max_tiles`): `moe_up_mma` or `moe_up_hmma`, as chosen for this shape.
    pub fn moe_up_tiles(&mut self, gate_up: &QTensor, b_gate_up: &Buffer, xb: &Buffer, order: &Buffer, tiles: &Buffer, hidden: &Buffer, moe_dim: i32, top_k: i32, max_tiles: i32, mm: &MoeMath, rw: Option<&Buffer>) -> Result<()> {
        self.bind(0, b_gate_up, 0)?;
        if gate_up.is_split() {
            let up = self.up_buffer(gate_up)?;
            self.bind(1, &up, 0)?;
        } else {
            self.bind(1, b_gate_up, scale_off(gate_up))?;
        }
        self.bind(2, xb, 0)?;
        self.bind(3, order, 0)?;
        self.bind(4, tiles, 0)?;
        self.bind(5, hidden, 0)?;
        self.bind_or_dummy(6, mm.gub.as_ref())?;
        self.bind_or_dummy(7, rw)?;
        let cols = gate_up.cols() as i32;
        let p = MoeXParams { rows_per_expert: 2 * moe_dim, cols, top_k, flags: mm.flags, limit: mm.limit, alpha: mm.alpha };
        let k = self.mma_kernel("moe_up", MmaFamily::MoeUp, gate_up.qtype(), moe_dim, cols, "");
        self.dispatch(&k, 8, &p, &[], 0, [mma_grid(moe_dim, MMA_BR / 2), max_tiles, 1], [MM_THREADS, 1, 1])
    }

    /// `ys[s] = rw[s] * W_e . hidden[s]` for the slots of the expert tiles: `moe_down_mma` or `moe_down_hmma`.
    pub fn moe_down_tiles(&mut self, down: &QTensor, b_down: &Buffer, hidden: &Buffer, order: &Buffer, tiles: &Buffer, rw: &Buffer, ys: &Buffer, dim: i32, top_k: i32, max_tiles: i32, mm: &MoeMath) -> Result<()> {
        self.bind(0, b_down, 0)?;
        self.bind(1, b_down, scale_off(down))?;
        self.bind(2, hidden, 0)?;
        self.bind(3, order, 0)?;
        self.bind(4, tiles, 0)?;
        self.bind(5, rw, 0)?;
        self.bind(6, ys, 0)?;
        self.bind_or_dummy(7, mm.dnb.as_ref())?;
        let cols = down.cols() as i32;
        let p = MoeXParams { rows_per_expert: dim, cols, top_k, flags: mm.flags, limit: mm.limit, alpha: mm.alpha };
        let k = self.mma_kernel("moe_down", MmaFamily::MoeDown, down.qtype(), dim, cols, "");
        self.dispatch(&k, 8, &p, &[], 0, [mma_grid(dim, MMA_BR), max_tiles, 1], [MM_THREADS, 1, 1])
    }

    /// `x[t] += sum_k rw[t, k] * W_assign[t, k] . h[t * topK + k]` (`moe_down`).
    pub fn moe_down(&mut self, down: &QTensor, wbuf: &Buffer, h: &Buffer, assign: &Buffer, rw: &Buffer, x: &Buffer, dim: i32, top_k: i32, n: i32, mm: &MoeMath) -> Result<()> {
        self.bind(0, wbuf, 0)?;
        self.bind(1, wbuf, scale_off(down))?;
        self.bind(2, h, 0)?;
        self.bind(3, assign, 0)?;
        self.bind(4, rw, 0)?;
        self.bind(5, x, 0)?;
        self.bind_or_dummy(6, mm.dnb.as_ref())?;
        let p = MoeXParams { rows_per_expert: dim, cols: down.cols() as i32, top_k, flags: mm.flags, limit: mm.limit, alpha: mm.alpha };
        self.dispatch(&kernel_name("moe_down", down.qtype(), ""), 7, &p, &[], 0, [row_grid(dim), n, 1], [MM_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- DeepSeek MLA

    fn mla_params(m: &MlaDims) -> MlaParams {
        MlaParams { nope: m.nope, rope: m.rope, kv_lora: m.kv_lora_rank, v_dim: m.v_dim, heads: m.heads }
    }

    /// Stores the latent cache rows `[c | k_pe]` of n tokens from `lat` / `kpe` at byte offset `off` of the cache (f32,
    /// half, or q8 with one scale per row).
    pub fn mla_lat_store(&mut self, kv: KvDtype, lat: &Buffer, kpe: &Buffer, cache: &Buffer, off: u64, m: &MlaDims, n: i32) -> Result<()> {
        self.mla_lat_store_at(kv, lat, 0, kpe, 0, cache, off, m, n)
    }

    /// [`mla_lat_store`](Self::mla_lat_store) of one token: its latent row at byte `lat_off`, its k_pe row at `kpe_off`,
    /// its cache row at `off`.
    pub fn mla_lat_store_row(&mut self, kv: KvDtype, lat: &Buffer, lat_off: u64, kpe: &Buffer, kpe_off: u64, cache: &Buffer, off: u64, m: &MlaDims) -> Result<()> {
        self.mla_lat_store_at(kv, lat, lat_off, kpe, kpe_off, cache, off, m, 1)
    }

    fn mla_lat_store_at(&mut self, kv: KvDtype, lat: &Buffer, lat_off: u64, kpe: &Buffer, kpe_off: u64, cache: &Buffer, off: u64, m: &MlaDims, n: i32) -> Result<()> {
        self.bind(0, lat, lat_off)?;
        self.bind(1, kpe, kpe_off)?;
        self.bind(2, cache, off)?;
        let p = Self::mla_params(m);
        self.dispatch(&format!("mla_lat_store{}", kv.suffix()), 3, &p, &[], 0, [n, 1, 1], [CHANNEL_THREADS, 1, 1])
    }

    /// `qa[t, h] = [W_kb_k[h]^T q_nope | q_pe]` for the n rows of `q` (`mla_absorb_q`); `wk` is `[heads][nope][kvLora]` f32.
    pub fn mla_absorb_q(&mut self, q: &Buffer, wk: &Buffer, qa: &Buffer, m: &MlaDims, n: i32) -> Result<()> {
        self.bind(0, q, 0)?;
        self.bind(1, wk, 0)?;
        self.bind(2, qa, 0)?;
        let p = Self::mla_params(m);
        self.dispatch("mla_absorb_q", 3, &p, &[], 0, [m.heads, n, 1], [ROW_THREADS, 1, 1])
    }

    /// `att[t, h] = W_kb_v[h] o[t, h]` for the n rows of `o` (`mla_apply_v`); `wv` is `[heads][kvLora][vDim]` f32.
    pub fn mla_apply_v(&mut self, o: &Buffer, wv: &Buffer, att: &Buffer, m: &MlaDims, n: i32) -> Result<()> {
        self.bind(0, o, 0)?;
        self.bind(1, wv, 0)?;
        self.bind(2, att, 0)?;
        let p = Self::mla_params(m);
        self.dispatch("mla_apply_v", 3, &p, &[], 0, [m.heads, n, 1], [ROW_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- Mamba

    /// Causal conv over the chunk with the carried state (`mamba_conv`).
    pub fn mamba_conv(&mut self, xz: &Buffer, w: &Buffer, bias: &Buffer, state: &Buffer, xc: &Buffer, d_inner: i32, d_conv: i32, n: i32) -> Result<()> {
        self.bind(0, xz, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, bias, 0)?;
        self.bind(3, state, 0)?;
        self.bind(4, xc, 0)?;
        let p = MambaConvParams { d_inner, d_conv, ntok: n };
        self.dispatch("mamba_conv", 5, &p, &[], 0, [channel_grid(d_inner), 1, 1], [CHANNEL_THREADS, 1, 1])
    }

    /// Selective scan over the chunk with the carried SSM state (`mamba_scan`).
    pub fn mamba_scan(&mut self, xc: &Buffer, xz: &Buffer, dbc: &Buffer, dtw: &Buffer, dtb: &Buffer, a: &Buffer, d: &Buffer, state: &Buffer, y: &Buffer, d_inner: i32, d_state: i32, dt_rank: i32, n: i32) -> Result<()> {
        for (i, b) in [xc, xz, dbc, dtw, dtb, a, d, state, y].into_iter().enumerate() {
            self.bind(i, b, 0)?;
        }
        let p = MambaScanParams { d_inner, d_state, dt_rank, ntok: n };
        self.dispatch("mamba_scan", 9, &p, &[], 0, [channel_grid(d_inner), 1, 1], [CHANNEL_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- attention / state-space hybrids

    /// `x[i] += s * y[i]` for `i < n` (`vec_axpy`).
    pub fn vec_axpy(&mut self, y: &Buffer, x: &Buffer, n: i32, s: f32) -> Result<()> {
        self.bind(0, y, 0)?;
        self.bind(1, x, 0)?;
        let p = VecParams { n, s };
        self.dispatch("vec_axpy", 2, &p, &[], 0, [(n + ROW_THREADS - 1) / ROW_THREADS, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// `x[i] = 0` for `i < n` (`vec_zero`).
    pub fn vec_zero(&mut self, x: &Buffer, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        let p = VecParams { n, s: 0.0 };
        self.dispatch("vec_zero", 1, &p, &[], 0, [(n + ROW_THREADS - 1) / ROW_THREADS, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// `x[i] *= s` for `i < n` (`vec_scale`): Gemma 4's per-layer `layer_scalar`.
    pub fn vec_scale(&mut self, x: &Buffer, n: i32, s: f32) -> Result<()> {
        self.bind(0, x, 0)?;
        let p = VecParams { n, s };
        self.dispatch("vec_scale", 1, &p, &[], 0, [(n + ROW_THREADS - 1) / ROW_THREADS, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// `y[i] = relu(x[i])^2` for `i < n` (`relu2`; `x` and `y` may be one buffer).
    pub fn relu2(&mut self, x: &Buffer, y: &Buffer, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, y, 0)?;
        let p = VecParams { n, s: 0.0 };
        self.dispatch("relu2", 2, &p, &[], 0, [(n + ROW_THREADS - 1) / ROW_THREADS, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// Mamba-2's causal conv + SiLU over the channels that start at float `proj_off` of every row of `proj` (rows of
    /// `proj_stride` floats), with the carried conv state; the result goes to `out` (`[n, convDim]`).
    pub fn m2_conv(&mut self, proj: &Buffer, w: &Buffer, bias: &Buffer, state: &Buffer, out: &Buffer, conv_dim: i32, kernel_width: i32, proj_stride: i32, proj_off: i32, n: i32) -> Result<()> {
        for (i, b) in [proj, w, bias, state, out].into_iter().enumerate() {
            self.bind(i, b, 0)?;
        }
        let p = M2ConvParams { conv_dim, kernel_width, ntok: n, proj_stride, proj_off };
        self.dispatch("m2_conv", 5, &p, &[], 0, [channel_grid(conv_dim), 1, 1], [CHANNEL_THREADS, 1, 1])
    }

    /// Mamba-2's recurrence over the n tokens (`m2_scan`); `y` is `[n, dInner]`.
    pub fn m2_scan(&mut self, conv: &Buffer, proj: &Buffer, dt_bias: &Buffer, a: &Buffer, d: &Buffer, state: &Buffer, y: &Buffer, heads: i32, head_dim: i32, groups: i32, ssm_state: i32, proj_stride: i32, dt_off: i32, conv_dim: i32, d_inner: i32, dt_min: f32, dt_max: f32, n: i32) -> Result<()> {
        for (i, b) in [conv, proj, dt_bias, a, d, state, y].into_iter().enumerate() {
            self.bind(i, b, 0)?;
        }
        let p = M2ScanParams { heads, head_dim, groups, state: ssm_state, ntok: n, proj_stride, dt_off, conv_dim, d_inner, dt_min, dt_max };
        self.dispatch("m2_scan", 7, &p, &[], 0, [channel_grid(heads * head_dim), 1, 1], [CHANNEL_THREADS, 1, 1])
    }

    /// Mamba-2's gated group RMSNorm of `y` in place (`m2_gnorm`); z is read from the rows of `proj`.
    pub fn m2_gnorm(&mut self, y: &Buffer, proj: &Buffer, w: &Buffer, d_inner: i32, group_size: i32, proj_stride: i32, eps: f32, n: i32) -> Result<()> {
        self.bind(0, y, 0)?;
        self.bind(1, proj, 0)?;
        self.bind(2, w, 0)?;
        let p = M2NormParams { d_inner, group_size, ntok: n, proj_stride, eps };
        self.dispatch("m2_gnorm", 3, &p, &[], 0, [d_inner / group_size, n, 1], [ROW_THREADS, 1, 1])
    }

    /// Jamba's norms of dt, B and C in the rows of x_proj's output, in place (`rms3`); `w = [dt | B | C]` gains.
    pub fn rms3(&mut self, x: &Buffer, w: &Buffer, rank: i32, state: i32, eps: f32, n: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        let p = Rms3Params { rank, state, stride: rank + 2 * state, ntok: n, eps };
        self.dispatch("rms3", 2, &p, &[], 0, [3, n, 1], [ROW_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- Qwen3-Next

    /// `y[t, c] = silu(causal conv of channel c)` over n tokens with the carried conv state (`gdn_conv`); with
    /// `snap_tok >= 0` the state after that token also goes to `snap` (same layout as `state`).
    pub fn gdn_conv(&mut self, x: &Buffer, w: &Buffer, state: &Buffer, y: &Buffer, channels: i32, kernel: i32, in_stride: i32, out_stride: i32, n: i32, snap: Option<&Buffer>, snap_tok: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, state, 0)?;
        self.bind(3, y, 0)?;
        self.bind(4, snap.unwrap_or(state), 0)?;
        let p = GdnConvParams { channels, taps: kernel, ntok: n, in_stride, out_stride, snap_tok: if snap.is_some() { snap_tok } else { -1 } };
        self.dispatch("gdn_conv", 5, &p, &[], 0, [channel_grid(channels), 1, 1], [CHANNEL_THREADS, 1, 1])
    }

    /// The gated delta rule over n tokens for every (value head, state column) (`gdn_rule`); `tiled`: value head h reads
    /// key head `h % keyHeads` (Qwen3.5 GGUF order) instead of `h / group`; `snap` as in [`gdn_conv`](Self::gdn_conv).
    pub fn gdn_rule(&mut self, qkv: &Buffer, proj: &Buffer, a: &Buffer, dt_bias: &Buffer, state: &Buffer, out: &Buffer, key_heads: i32, value_heads: i32, key_dim: i32, value_dim: i32, qkv_stride: i32, proj_stride: i32, b_off: i32, l2_eps: f32, tiled: bool, n: i32, snap: Option<&Buffer>, snap_tok: i32) -> Result<()> {
        self.bind(0, qkv, 0)?;
        self.bind(1, proj, 0)?;
        self.bind(2, a, 0)?;
        self.bind(3, dt_bias, 0)?;
        self.bind(4, state, 0)?;
        self.bind(5, out, 0)?;
        self.bind(6, snap.unwrap_or(state), 0)?;
        let p = GdnRuleParams { key_heads, value_heads, key_dim, value_dim, ntok: n, qkv_stride, proj_stride, b_off, eps: l2_eps, tiled: flag(tiled), snap_tok: if snap.is_some() { snap_tok } else { -1 } };
        self.dispatch("gdn_rule", 7, &p, &[], 0, [(value_dim + GDN_COLS - 1) / GDN_COLS, value_heads, 1], [GDN_COLS * 32, 1, 1])
    }

    /// `o[row] = rmsnorm(o[row]) * w * silu(z[row])` for the `n * valueHeads` rows of `value_dim` (`gdn_norm_gate`).
    pub fn gdn_norm_gate(&mut self, o: &Buffer, proj: &Buffer, w: &Buffer, value_dim: i32, value_heads: i32, proj_stride: i32, z_off: i32, n: i32) -> Result<()> {
        self.bind(0, o, 0)?;
        self.bind(1, proj, 0)?;
        self.bind(2, w, 0)?;
        let p = GdnNormParams { value_dim, value_heads, proj_stride, z_off, eps: self.eps };
        let threads = 32.max(ROW_THREADS.min((value_dim + 31) / 32 * 32));
        self.dispatch("gdn_norm_gate", 3, &p, &[], 0, [n * value_heads, 1, 1], [threads, 1, 1])
    }

    /// `a[i] *= sigmoid(g[i])` for `i < count` (`sigmoid_mul`).
    pub fn sigmoid_mul(&mut self, a: &Buffer, g: &Buffer, count: i32) -> Result<()> {
        self.bind(0, a, 0)?;
        self.bind(1, g, 0)?;
        let p = GateParams { n: count };
        self.dispatch("sigmoid_mul", 2, &p, &[], 0, [(count + ROW_THREADS - 1) / ROW_THREADS, 1, 1], [ROW_THREADS, 1, 1])
    }

    /// `x[t] += sigmoid(w . xb[t]) * y[t]` for n rows of `dim` (`shared_gate_add`).
    pub fn shared_gate_add(&mut self, xb: &Buffer, w: &Buffer, y: &Buffer, x: &Buffer, dim: i32, n: i32) -> Result<()> {
        self.bind(0, xb, 0)?;
        self.bind(1, w, 0)?;
        self.bind(2, y, 0)?;
        self.bind(3, x, 0)?;
        let p = GateParams { n: dim };
        self.dispatch("shared_gate_add", 4, &p, &[], 0, [n, 1, 1], [ROW_THREADS, 1, 1])
    }

    // ---------------------------------------------------------------- vision.metal (ClipMetal, WP V4)

    /// `out = act(x . W^T + bias) (+ out)` over `m_tok` token rows of `x` (`VitGemmParams`, buffer(1) is half).
    /// The context must have been compiled from [`crate::shader::Shader::Vision`].
    #[allow(clippy::too_many_arguments)]
    pub fn vit_gemm(
        &mut self,
        x: &Buffer,
        w: &Buffer,
        bias: Option<&Buffer>,
        out: &Buffer,
        m_tok: i32,
        rows: i32,
        cols: i32,
        ldx: i32,
        ldo: i32,
        act: i32,
        accumulate: bool,
    ) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, w, 0)?;
        self.bind_or_dummy(2, bias)?;
        self.bind(3, out, 0)?;
        let p = VitGemmParams {
            m: m_tok,
            n: rows,
            k: cols,
            ldx,
            ldo,
            act,
            accumulate: flag(accumulate),
            has_bias: flag(bias.is_some()),
        };
        self.dispatch("vit_gemm", 4, &p, &[], 0, [cdiv(rows, 64), cdiv(m_tok, 64), 1], [128, 1, 1])
    }

    /// LayerNorm (`rms = false`) or RMSNorm (`rms = true`) over `rows` rows of `cols` floats (`VitNormParams`).
    pub fn vit_norm(
        &mut self,
        x: &Buffer,
        out: &Buffer,
        w: Option<&Buffer>,
        b: Option<&Buffer>,
        rows: i32,
        cols: i32,
        rms: bool,
        eps: f32,
    ) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, out, 0)?;
        self.bind_or_dummy(2, w)?;
        self.bind_or_dummy(3, b)?;
        let p = VitNormParams {
            cols,
            rms: flag(rms),
            has_w: flag(w.is_some()),
            has_b: flag(b.is_some()),
            eps,
            ldx: cols,
            ldo: cols,
        };
        self.dispatch("vit_norm", 4, &p, &[], 0, [rows, 1, 1], [256, 1, 1])
    }

    /// Bidirectional attention inside the ranges `[lo[i], hi[i])` (`VitAttnParams`). Heads 64 / 72 / 80 / 128 take
    /// the half-precision simdgroup-matrix kernels `vit_attention_mma_d<dh>`; other widths take `vit_attention`.
    #[allow(clippy::too_many_arguments)]
    pub fn vit_attention(
        &mut self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        out: &Buffer,
        lo: &Buffer,
        hi: &Buffer,
        t: i32,
        heads: i32,
        dh: i32,
        scale: f32,
    ) -> Result<()> {
        self.bind(0, q, 0)?;
        self.bind(1, k, 0)?;
        self.bind(2, v, 0)?;
        self.bind(3, out, 0)?;
        self.bind(4, lo, 0)?;
        self.bind(5, hi, 0)?;
        let p = VitAttnParams { t, heads, dh, scale };
        if matches!(dh, 64 | 72 | 80 | 128) {
            let name = format!("vit_attention_mma_d{dh}");
            self.dispatch(&name, 6, &p, &[], 0, [heads, cdiv(t, 32), 1], [128, 1, 1])
        } else {
            self.dispatch("vit_attention", 6, &p, &[], 0, [cdiv(t, 16), heads, 1], [128, 1, 1])
        }
    }

    /// In-place 2-D rotary embedding of `x[t][h][j]` / `x[t][h][j + dh/2]` with the cos/sin table `cs` (`VitRopeParams`).
    pub fn vit_rope(&mut self, x: &Buffer, cs: &Buffer, t: i32, heads: i32, dh: i32) -> Result<()> {
        self.bind(0, x, 0)?;
        self.bind(1, cs, 0)?;
        let p = VitRopeParams { t, heads, dh };
        self.dispatch("vit_rope", 2, &p, &[], 0, [cdiv(dh / 2, 8), heads, t], [8, 1, 1])
    }

    /// `a[i] = act(a[i]) * b[i]` (`VitElemParams`, SwiGLU's gate/up product).
    pub fn vit_gated(&mut self, a: &Buffer, b: &Buffer, n: i32, act: i32) -> Result<()> {
        self.bind(0, a, 0)?;
        self.bind(1, b, 0)?;
        let p = VitElemParams { n, act };
        self.dispatch("vit_gated", 2, &p, &[], 0, [cdiv(n, 256), 1, 1], [256, 1, 1])
    }

    /// `a[i] = act(a[i])` (`VitElemParams`).
    pub fn vit_act(&mut self, a: &Buffer, n: i32, act: i32) -> Result<()> {
        self.bind(0, a, 0)?;
        let p = VitElemParams { n, act };
        self.dispatch("vit_act", 1, &p, &[], 0, [cdiv(n, 256), 1, 1], [256, 1, 1])
    }

    /// `a[i] += b[i]` (`VitElemParams`).
    pub fn vit_add(&mut self, a: &Buffer, b: &Buffer, n: i32) -> Result<()> {
        self.bind(0, a, 0)?;
        self.bind(1, b, 0)?;
        let p = VitElemParams { n, act: 0 };
        self.dispatch("vit_add", 2, &p, &[], 0, [cdiv(n, 256), 1, 1], [256, 1, 1])
    }

    /// `out[r][c] = in[idx[r]][c]` for `rows` rows of `width` floats (`VitGatherParams`).
    pub fn vit_gather(&mut self, input: &Buffer, out: &Buffer, idx: &Buffer, rows: i32, width: i32) -> Result<()> {
        self.bind(0, input, 0)?;
        self.bind(1, out, 0)?;
        self.bind(2, idx, 0)?;
        let p = VitGatherParams { rows, width, group: 1 };
        self.dispatch("vit_gather", 3, &p, &[], 0, [cdiv(width, 16), cdiv(rows, 4), 1], [16, 4, 1])
    }

    /// `out[r][c] = mean over g < group of in[idx[r * group + g]][c]` (`VitGatherParams`).
    pub fn vit_gather_mean(&mut self, input: &Buffer, out: &Buffer, idx: &Buffer, rows: i32, width: i32, group: i32) -> Result<()> {
        self.bind(0, input, 0)?;
        self.bind(1, out, 0)?;
        self.bind(2, idx, 0)?;
        let p = VitGatherParams { rows, width, group };
        self.dispatch("vit_gather_mean", 3, &p, &[], 0, [cdiv(width, 16), cdiv(rows, 4), 1], [16, 4, 1])
    }

    // ---------------------------------------------------------------- audio.metal (Whisper, work package A6)

    /// `wh_gemm_<w><t>`: `out[t][r] (+)= act(bias[r] + sum_k x[t][k] * w[r][k])` for `rows` weight rows, `cols`
    /// inputs and `ntok` tokens, batched over `batch` heads with strides (in elements) between the batches of `w`,
    /// `x` and `out`. `ldw`, `ldx` and `ldo` are the row strides of `w`, `x` and `out` (the attention products pass
    /// a capacity `ldw` / token-major `ldo` different from the tile size); the linear layers pass `cols`, `cols`,
    /// `rows`. `flags` is `WH_BIAS | WH_GELU | WH_ACC`; `bias` is required with `WH_BIAS` and ignored otherwise (`x` is
    /// bound as the unused bias argument, as in Java's `GpuCtx.run`). `kernel` is `wh_gemm_hh` / `_hf` / `_fh` / `_ff`
    /// (weight and tile element types).
    #[allow(clippy::too_many_arguments)]
    pub fn wh_gemm(
        &mut self,
        kernel: &str,
        rows: i32,
        cols: i32,
        ntok: i32,
        ldw: i32,
        ldx: i32,
        ldo: i32,
        flags: i32,
        w_stride_z: i32,
        x_stride_z: i32,
        o_stride_z: i32,
        batch: i32,
        w: &Buffer,
        x: &Buffer,
        out: &Buffer,
        bias: Option<&Buffer>,
    ) -> Result<()> {
        if flags & WH_BIAS != 0 && bias.is_none() {
            return Err(MetalError::Usage("wh_gemm: the bias flag needs a bias buffer".into()));
        }
        self.bind(0, w, 0)?;
        self.bind(1, x, 0)?;
        self.bind(2, out, 0)?;
        self.bind(3, bias.unwrap_or(x), 0)?;
        let p = WhGemmParams {
            rows,
            cols,
            ntok,
            ldw,
            ldx,
            ldo,
            flags,
            w_stride_z,
            x_stride_z,
            o_stride_z,
        };
        let grid = [audio_ceil_div(rows, WH_BR), audio_ceil_div(ntok, WH_BT), batch];
        self.dispatch(kernel, 4, &p, &[], 0, grid, [WH_THREADS, 1, 1])
    }

    /// `wh_layernorm`: one row of `d` values per threadgroup, `n` rows; `x_off` is a byte offset into `x`
    /// (`GpuCtx.runAt` at the decoder's last token). `beta` absent sets the parameter's `hasBeta` flag to 0.
    #[allow(clippy::too_many_arguments)]
    pub fn wh_layernorm(
        &mut self,
        x: &Buffer,
        x_off: u64,
        out: &Buffer,
        gamma: &Buffer,
        beta: Option<&Buffer>,
        n: i32,
        d: i32,
        eps: f32,
    ) -> Result<()> {
        self.bind(0, x, x_off)?;
        self.bind(1, out, 0)?;
        self.bind(2, gamma, 0)?;
        self.bind(3, beta.unwrap_or(gamma), 0)?;
        let p = WhLnParams { n: d, eps, has_beta: flag(beta.is_some()) };
        self.dispatch("wh_layernorm", 4, &p, &[], 0, [n, 1, 1], [WH_ROW_THREADS, 1, 1])
    }

    /// `wh_im2col_mel`: conv1 patches `X[t][ch * 3 + k] = mel[ch][t + k - 1]` for `t` output positions and `c`
    /// mel channels of a `tin`-frame input (`tin = t` for a full window); one thread per element.
    pub fn wh_im2col_mel(&mut self, mel: &Buffer, col: &Buffer, t: i32, c: i32, tin: i32) -> Result<()> {
        self.bind(0, mel, 0)?;
        self.bind(1, col, 0)?;
        let p = WhConvParams { t, c, tin };
        self.dispatch("wh_im2col_mel", 2, &p, &[], 0, [audio_ceil_div(t * c * 3, WH_ROW_THREADS), 1, 1], [WH_ROW_THREADS, 1, 1])
    }

    /// `wh_im2col_s2`: conv2 (stride 2) patches `X[t][ch * 3 + k] = h[2 t + k - 1][ch]` for `t` output positions and
    /// `c` channels of a `tin`-position time-major input.
    pub fn wh_im2col_s2(&mut self, h: &Buffer, col: &Buffer, t: i32, c: i32, tin: i32) -> Result<()> {
        self.bind(0, h, 0)?;
        self.bind(1, col, 0)?;
        let p = WhConvParams { t, c, tin };
        self.dispatch("wh_im2col_s2", 2, &p, &[], 0, [audio_ceil_div(t * c * 3, WH_ROW_THREADS), 1, 1], [WH_ROW_THREADS, 1, 1])
    }

    /// `wh_split_heads`: token-major `q`, `k`, `v` `[n][heads * hd]` into `qh[h][n][hd]` (times `scale`, when
    /// `do_q`), `kh[h][cap][hd]` at positions `pos0 .. pos0 + n` and transposed `vt[h][hd][cap]` columns there (when
    /// `do_kv`). The unused inputs are still bound, as in Java.
    #[allow(clippy::too_many_arguments)]
    pub fn wh_split_heads(
        &mut self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        qh: &Buffer,
        kh: &Buffer,
        vt: &Buffer,
        n: i32,
        heads: i32,
        hd: i32,
        cap: i32,
        pos0: i32,
        scale: f32,
        do_q: bool,
        do_kv: bool,
    ) -> Result<()> {
        self.bind(0, q, 0)?;
        self.bind(1, k, 0)?;
        self.bind(2, v, 0)?;
        self.bind(3, qh, 0)?;
        self.bind(4, kh, 0)?;
        self.bind(5, vt, 0)?;
        let p = WhSplitParams { n, heads, hd, cap, pos0, scale, do_q: flag(do_q), do_kv: flag(do_kv) };
        self.dispatch("wh_split_heads", 6, &p, &[], 0, [audio_ceil_div(n * heads * hd, WH_ROW_THREADS), 1, 1], [WH_ROW_THREADS, 1, 1])
    }

    /// `wh_softmax`: in-place softmax over the first `len` entries of every row `(t < n, h < heads)` of
    /// `s[h][n][len]`, causal from `pos0` when `causal`; the tail is zeroed.
    pub fn wh_softmax(&mut self, s: &Buffer, n: i32, heads: i32, len: i32, causal: bool, pos0: i32) -> Result<()> {
        self.bind(0, s, 0)?;
        let p = WhSoftmaxParams { n, len, causal: flag(causal), pos0 };
        self.dispatch("wh_softmax", 1, &p, &[], 0, [n, heads, 1], [WH_ROW_THREADS, 1, 1])
    }

    /// `wh_add`: `a[i] += b[i]` for `i < n`.
    pub fn wh_add(&mut self, a: &Buffer, b: &Buffer, n: i32) -> Result<()> {
        self.bind(0, a, 0)?;
        self.bind(1, b, 0)?;
        let p = WhCopyParams { n };
        self.dispatch("wh_add", 2, &p, &[], 0, [audio_ceil_div(n, WH_ROW_THREADS), 1, 1], [WH_ROW_THREADS, 1, 1])
    }

    /// `wh_embed_h` / `wh_embed_f`: `x[t][i] = table[tok[t]][i] + pos[pos0 + t][i]` for `n` tokens of width `d`.
    /// `half_table` selects the instantiation (`WT` half or float).
    #[allow(clippy::too_many_arguments)]
    pub fn wh_embed(
        &mut self,
        half_table: bool,
        table: &Buffer,
        pos: &Buffer,
        tok: &Buffer,
        x: &Buffer,
        n: i32,
        d: i32,
        pos0: i32,
    ) -> Result<()> {
        self.bind(0, table, 0)?;
        self.bind(1, pos, 0)?;
        self.bind(2, tok, 0)?;
        self.bind(3, x, 0)?;
        let p = WhEmbedParams { n, d, pos0 };
        let kernel = if half_table { "wh_embed_h" } else { "wh_embed_f" };
        self.dispatch(kernel, 4, &p, &[], 0, [audio_ceil_div(n * d, WH_ROW_THREADS), 1, 1], [WH_ROW_THREADS, 1, 1])
    }}

fn cdiv(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}

/// `ceilDiv` of the audio dispatch sites (`GpuCtx.ceilDiv`).
fn audio_ceil_div(a: i32, b: i32) -> i32 {
    (a + b - 1) / b
}
