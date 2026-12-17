//! The parameter structs of `kernels.metal`, one `#[repr(C)]` Rust struct per `struct ... Params`.
//!
//! Port of `KernelParams.java` + `Params.java`. Java writes the 4-byte fields one by one through a typed writer that
//! checks kinds and count at every dispatch; Rust makes each struct a plain `#[repr(C)]` value whose size is asserted
//! at compile time against its field count (every field is 4 bytes, no padding, as the Java side relies on), and the
//! test `tests/params.rs` (the twin of `MetalParamsTest`) parses `kernels.metal` and checks that the structs here list
//! the same names, field kinds (int / float), field names and order, and that no shader struct is left without one.
//! A grid, threadgroup or offset mismatch still fails silently, which is why every kernel is also run through the
//! emulator (`tests/emu_kernels.rs`).

use std::mem::size_of;

/// The scalar kinds a parameter field may have (`i32` = `int`, `f32` = `float`).
pub trait ParamKind: Copy + Default {
    const CHAR: char;
}
impl ParamKind for i32 {
    const CHAR: char = 'i';
}
impl ParamKind for f32 {
    const CHAR: char = 'f';
}

/// A kernel parameter struct: plain 4-byte fields, written to the dispatch as its bytes.
pub trait KernelParam: Copy {
    /// The field names in declaration order (snake_case of the shader's camelCase names).
    const FIELDS: &'static [&'static str];
    /// One char per field: `i` or `f`.
    fn kinds() -> String;
    /// The struct bytes, `size_of::<Self>()` of them.
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: repr(C) struct of 4-byte i32 / f32 fields, no padding (asserted at compile time per struct).
        unsafe { std::slice::from_raw_parts(self as *const Self as *const u8, size_of::<Self>()) }
    }
    /// Index of the field `name` (a decode-step variable patches fields by index).
    fn field(name: &str) -> usize {
        Self::FIELDS
            .iter()
            .position(|f| *f == name)
            .unwrap_or_else(|| panic!("{}: no field {name}", std::any::type_name::<Self>()))
    }
}

/// A plain 4-byte-field parameter struct that a kernel writer can send to a dispatch. [`KernelParam`] is the
/// `kernels.metal` group; the `audio.metal` structs below (`Wh...Params`) implement it directly too, so the writers in
/// `kernels/writers.rs` share the same dispatch path.
pub trait DispatchParam: Copy {
    /// The shader struct name.
    const NAME: &'static str;
    /// Field names in declaration order (snake_case of the shader's camelCase names).
    const FIELDS: &'static [&'static str];
    /// One char per field: `i` or `f`.
    fn kinds() -> String;
    /// The struct bytes.
    fn as_bytes(&self) -> &[u8];
    /// Index of the field `name`.
    fn field(name: &str) -> usize {
        Self::FIELDS
            .iter()
            .position(|f| *f == name)
            .unwrap_or_else(|| panic!("{}: no field {name}", Self::NAME))
    }
}

impl<T: KernelParam> DispatchParam for T {
    const NAME: &'static str = "kernel";
    const FIELDS: &'static [&'static str] = T::FIELDS;
    fn kinds() -> String {
        <T as KernelParam>::kinds()
    }
    fn as_bytes(&self) -> &[u8] {
        <T as KernelParam>::as_bytes(self)
    }
    fn field(name: &str) -> usize {
        <T as KernelParam>::field(name)
    }
}

macro_rules! kernel_params {
    ($( $sname:ident / $variant:ident { $($field:ident : $ty:ident),* $(,)? } )*) => {
        /// One constant per `struct ... Params` of `kernels.metal` (Java enum `KernelParams`).
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum KernelParams { $($variant),* }

        impl KernelParams {
            /// Every layout, in declaration order.
            pub const ALL: &'static [KernelParams] = &[$(KernelParams::$variant),*];

            /// The struct's name in kernels.metal.
            pub const fn struct_name(self) -> &'static str {
                match self { $(KernelParams::$variant => stringify!($sname)),* }
            }

            /// One character per field in declaration order: `i` for int, `f` for float.
            pub fn kinds(self) -> String {
                match self { $(KernelParams::$variant => <$sname as KernelParam>::kinds()),* }
            }

            /// The field names in declaration order.
            pub fn fields(self) -> &'static [&'static str] {
                match self { $(KernelParams::$variant => <$sname as KernelParam>::FIELDS),* }
            }

            /// The struct's size: every field is 4 bytes and there is no padding.
            pub const fn bytes(self) -> usize {
                match self { $(KernelParams::$variant => size_of::<$sname>()),* }
            }
        }

        $(
            #[repr(C)]
            #[derive(Clone, Copy, Debug, Default, PartialEq)]
            pub struct $sname { $(pub $field: $ty),* }

            const _: () = assert!(size_of::<$sname>() == 4 * [$(stringify!($field)),*].len(),
                "parameter struct has padding or a field that is not 4 bytes");
            const _: () = assert!(size_of::<$sname>() <= 64, "parameter struct does not fit a JMCmd");

            impl KernelParam for $sname {
                const FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];
                fn kinds() -> String {
                    [$(<$ty as ParamKind>::CHAR),*].iter().collect()
                }
            }
        )*
    };
}

/// Parameter structs that are not part of `KernelParams` (the `kernels.metal` list checked by `tests/params.rs`):
/// the parameter layouts of `vision.metal` (work package V4, `ClipMetal`). Same 4-byte fields and compile-time size
/// assertions; the vision writer tests and the emulator runs exercise them.
macro_rules! standalone_kernel_params {
    ($( $sname:ident { $($field:ident : $ty:ident),* $(,)? } )*) => {
        $(
            #[repr(C)]
            #[derive(Clone, Copy, Debug, Default, PartialEq)]
            pub struct $sname { $(pub $field: $ty),* }

            const _: () = assert!(size_of::<$sname>() == 4 * [$(stringify!($field)),*].len(),
                "parameter struct has padding or a field that is not 4 bytes");
            const _: () = assert!(size_of::<$sname>() <= 64, "parameter struct does not fit a JMCmd");

            impl KernelParam for $sname {
                const FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];
                fn kinds() -> String {
                    [$(<$ty as ParamKind>::CHAR),*].iter().collect()
                }
            }
        )*
    };
}

kernel_params! {
    MatmulParams / Matmul { rows: i32, cols: i32, ntok: i32, accumulate: i32, eps: f32, softcap: f32, has_bias: i32 }
    Matmul3Params / Matmul3 { rows0: i32, rows1: i32, rows2: i32, cols: i32, ntok: i32, eps: f32, has_bias: i32 }
    SwigluParams / Swiglu { hidden: i32, cols: i32, ntok: i32, eps: f32, gelu: i32 }
    NormParams / Norm { n: i32, eps: f32 }
    RopeParams / Rope { head_dim: i32, q_stride: i32, kv_stride: i32, n_heads: i32, pos0: i32, eps: f32, use_norm: i32, rot_off: i32, rot_half: i32 }
    AttnParams / Attn { n_heads: i32, n_kv_heads: i32, qk_dim: i32, v_dim: i32, pos0: i32, ctx: i32, scale: f32, q_stride: i32, k_stride: i32, v_stride: i32, o_stride: i32, window: i32, token_offset: i32, softcap: f32, page_shift: i32 }
    AttnSplitParams / AttnSplit { n_heads: i32, n_kv_heads: i32, head_dim: i32, pos0: i32, ctx: i32, scale: f32, q_stride: i32, kv_stride: i32, window: i32, softcap: f32, n_split: i32, chunk: i32, page_shift: i32 }
    AttnCombineParams / AttnCombine { n_heads: i32, head_dim: i32, n_split: i32 }
    AttnDecSpParams / AttnDecSp { n_heads: i32, n_kv_heads: i32, head_dim: i32, pos0: i32, ctx: i32, scale: f32, q_stride: i32, kv_stride: i32, window: i32, softcap: f32, n_split: i32, chunk: i32, page_shift: i32, sel_stride: i32, sel_blocks: i32 }
    KvSummaryParams / KvSummary { head_dim: i32, n_kv_heads: i32, stride: i32, pos: i32, n: i32, page_shift: i32 }
    SparseScoreParams / SparseScore { n_heads: i32, n_kv_heads: i32, pos: i32, page_shift: i32, score_stride: i32, per_group: i32 }
    SparseSelectParams / SparseSelect { n_kv_heads: i32, pos: i32, page_shift: i32, sink: i32, win: i32, top_k: i32, score_stride: i32, sel_stride: i32 }
    KvStoreParams / KvStore { head_dim: i32, kv_dim: i32, n_kv_heads: i32, stride: i32, pos: i32, page_shift: i32 }
    RopeQ8Params / RopeQ8 { head_dim: i32, q_stride: i32, kv_stride: i32, n_heads: i32, pos0: i32, eps: f32, use_norm: i32, rot_off: i32, rot_half: i32, n_kv_heads: i32, stride: i32 }
    KvPutParams / KvPut { kv_dim: i32, stride: i32 }
    KvPagedParams / KvPaged { kv_dim: i32, stride: i32, pos: i32, page_shift: i32 }
    RouterParams / Router { n_experts: i32, dim: i32, top_k: i32, normalize: i32, remap: i32 }
    RouterNormParams / RouterNorm { n_experts: i32, dim: i32, top_k: i32, normalize: i32, remap: i32, eps: f32 }
    MoeParams / Moe { rows_per_expert: i32, cols: i32, top_k: i32 }
    MoeXParams / MoeX { rows_per_expert: i32, cols: i32, top_k: i32, flags: i32, limit: f32, alpha: f32 }
    MoeSortParams / MoeSort { slots: i32, experts: i32, max_tiles: i32 }
    RouterDsParams / RouterDs { n_experts: i32, dim: i32, top_k: i32, normalize: i32, n_group: i32, topk_group: i32, sigmoid_score: i32, method: i32, scale_always: i32, routed_scale: f32, remap: i32 }
    RouterDsNormParams / RouterDsNorm { n_experts: i32, dim: i32, top_k: i32, normalize: i32, n_group: i32, topk_group: i32, sigmoid_score: i32, method: i32, scale_always: i32, routed_scale: f32, remap: i32, eps: f32 }
    MambaConvParams / MambaConv { d_inner: i32, d_conv: i32, ntok: i32 }
    MambaScanParams / MambaScan { d_inner: i32, d_state: i32, dt_rank: i32, ntok: i32 }
    MlaParams / Mla { nope: i32, rope: i32, kv_lora: i32, v_dim: i32, heads: i32 }
    FlashParams / Flash { n_heads: i32, n_kv_heads: i32, pos0: i32, ntok: i32, scale: f32, q_stride: i32, k_stride: i32, o_stride: i32, window: i32, softcap: f32, page_shift: i32 }
    EmbedParams / Embed { cols: i32, slot: i32, scale: f32 }
    ArgmaxParams / Argmax { n: i32, slot: i32 }
    GdnConvParams / GdnConv { channels: i32, taps: i32, ntok: i32, in_stride: i32, out_stride: i32, snap_tok: i32 }
    GdnRuleParams / GdnRule { key_heads: i32, value_heads: i32, key_dim: i32, value_dim: i32, ntok: i32, qkv_stride: i32, proj_stride: i32, b_off: i32, eps: f32, tiled: i32, snap_tok: i32 }
    GdnNormParams / GdnNorm { value_dim: i32, value_heads: i32, proj_stride: i32, z_off: i32, eps: f32 }
    GateParams / Gate { n: i32 }
    KvStoreQ4Params / KvStoreQ4 { head_dim: i32, kv_dim: i32, n_kv_heads: i32, q_stride: i32, stride: i32, pos0: i32, ring_cap: i32, rotate: i32 }
    KvStoreQ8RParams / KvStoreQ8r { head_dim: i32, kv_dim: i32, n_kv_heads: i32, q_stride: i32, stride: i32, pos: i32, page_shift: i32 }
    AttnQ4Params / AttnQ4 { n_heads: i32, n_kv_heads: i32, qk_dim: i32, pos0: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, o_stride: i32, window: i32, token_offset: i32, softcap: f32, recent: i32, ring_cap: i32 }
    AttnSplitQ4Params / AttnSplitQ4 { n_heads: i32, n_kv_heads: i32, head_dim: i32, pos0: i32, ctx: i32, scale: f32, q_stride: i32, stride: i32, window: i32, softcap: f32, n_split: i32, chunk: i32, recent: i32, ring_cap: i32 }
    FlashQ4Params / FlashQ4 { n_heads: i32, n_kv_heads: i32, pos0: i32, ntok: i32, scale: f32, q_stride: i32, stride: i32, o_stride: i32, window: i32, softcap: f32, recent: i32, ring_cap: i32 }
    VecParams / Vec { n: i32, s: f32 }
    M2ConvParams / M2Conv { conv_dim: i32, kernel_width: i32, ntok: i32, proj_stride: i32, proj_off: i32 }
    M2ScanParams / M2Scan { heads: i32, head_dim: i32, groups: i32, state: i32, ntok: i32, proj_stride: i32, dt_off: i32, conv_dim: i32, d_inner: i32, dt_min: f32, dt_max: f32 }
    M2NormParams / M2Norm { d_inner: i32, group_size: i32, ntok: i32, proj_stride: i32, eps: f32 }
    Rms3Params / Rms3 { rank: i32, state: i32, stride: i32, ntok: i32, eps: f32 }
}

standalone_kernel_params! {
    VitGemmParams { m: i32, n: i32, k: i32, ldx: i32, ldo: i32, act: i32, accumulate: i32, has_bias: i32 }
    VitNormParams { cols: i32, rms: i32, has_w: i32, has_b: i32, eps: f32, ldx: i32, ldo: i32 }
    VitAttnParams { t: i32, heads: i32, dh: i32, scale: f32 }
    VitRopeParams { t: i32, heads: i32, dh: i32 }
    VitElemParams { n: i32, act: i32 }
    VitGatherParams { rows: i32, width: i32, group: i32 }
}

/// The parameter structs of `audio.metal` (Whisper, work package A6). Kept apart from [`KernelParams`] because
/// `audio.metal` is a separate shader library; `tests/params.rs` checks these against `shader::AUDIO` and the
/// constants of `constants::audio_mirrored()`.
macro_rules! audio_params {
    ($( $sname:ident { $($field:ident : $ty:ident),* $(,)? } )*) => {
        $(
            #[repr(C)]
            #[derive(Clone, Copy, Debug, Default, PartialEq)]
            pub struct $sname { $(pub $field: $ty),* }

            const _: () = assert!(size_of::<$sname>() == 4 * [$(stringify!($field)),*].len(),
                "audio parameter struct has padding or a field that is not 4 bytes");
            const _: () = assert!(size_of::<$sname>() <= 64, "audio parameter struct does not fit a JMCmd");

            impl DispatchParam for $sname {
                const NAME: &'static str = stringify!($sname);
                const FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];
                fn kinds() -> String {
                    [$(<$ty as ParamKind>::CHAR),*].iter().collect()
                }
                fn as_bytes(&self) -> &[u8] {
                    // SAFETY: repr(C) struct of 4-byte i32 / f32 fields, no padding (asserted at compile time).
                    unsafe { std::slice::from_raw_parts(self as *const Self as *const u8, size_of::<Self>()) }
                }
            }
        )*

        /// (struct name, kinds, field names, bytes) of every `audio.metal` parameter struct.
        pub fn audio_layouts() -> Vec<(&'static str, String, &'static [&'static str], usize)> {
            vec![$(
                (stringify!($sname), <$sname as DispatchParam>::kinds(), <$sname as DispatchParam>::FIELDS, size_of::<$sname>()),
            )*]
        }
    };
}

audio_params! {
    WhGemmParams { rows: i32, cols: i32, ntok: i32, ldw: i32, ldx: i32, ldo: i32, flags: i32, w_stride_z: i32, x_stride_z: i32, o_stride_z: i32 }
    WhLnParams { n: i32, eps: f32, has_beta: i32 }
    WhConvParams { t: i32, c: i32, tin: i32 }
    WhSplitParams { n: i32, heads: i32, hd: i32, cap: i32, pos0: i32, scale: f32, do_q: i32, do_kv: i32 }
    WhSoftmaxParams { n: i32, len: i32, causal: i32, pos0: i32 }
    WhCopyParams { n: i32 }
    WhEmbedParams { n: i32, d: i32, pos0: i32 }
}
