//! Port of gguf/GgmlType.java: the tensor element types of the ggml / GGUF format, with the ids a GGUF file stores
//! and the block geometry (`block_size` elements in `type_size` bytes) that determines a row's size. Not every type
//! can be computed with (see [`crate::codec`]); all of them are listed so a file's tensor sizes can be validated and
//! an unsupported type is reported by name instead of as a number.
#![forbid(unsafe_code)]
#![allow(non_camel_case_types)]

use std::fmt;

macro_rules! ggml_types {
    ($($name:ident = $id:expr, $bs:expr, $ts:expr;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum GgmlType { $($name),* }

        impl GgmlType {
            /// Every type this build knows, in the order of the Java enum.
            pub const ALL: &'static [GgmlType] = &[$(GgmlType::$name),*];

            /// The id stored in the file.
            pub const fn id(self) -> u32 {
                match self { $(GgmlType::$name => $id),* }
            }

            /// Elements per block (1 for the plain types).
            pub const fn block_size(self) -> u64 {
                match self { $(GgmlType::$name => $bs),* }
            }

            /// Bytes per block.
            pub const fn type_size(self) -> u64 {
                match self { $(GgmlType::$name => $ts),* }
            }

            pub const fn name(self) -> &'static str {
                match self { $(GgmlType::$name => stringify!($name)),* }
            }

            /// The type with the given file id, or `None` if this build does not know it.
            pub fn of(id: u32) -> Option<GgmlType> {
                match id { $($id => Some(GgmlType::$name),)* _ => None }
            }
        }
    };
}

ggml_types! {
    F32 = 0, 1, 4;
    F16 = 1, 1, 2;
    Q4_0 = 2, 32, 18;
    Q4_1 = 3, 32, 20;
    Q5_0 = 6, 32, 22;
    Q5_1 = 7, 32, 24;
    Q8_0 = 8, 32, 34;
    Q8_1 = 9, 32, 36;
    Q2_K = 10, 256, 84;
    Q3_K = 11, 256, 110;
    Q4_K = 12, 256, 144;
    Q5_K = 13, 256, 176;
    Q6_K = 14, 256, 210;
    Q8_K = 15, 256, 292;
    IQ2_XXS = 16, 256, 66;
    IQ2_XS = 17, 256, 74;
    IQ3_XXS = 18, 256, 98;
    IQ1_S = 19, 256, 50;
    IQ4_NL = 20, 32, 18;
    IQ3_S = 21, 256, 110;
    IQ2_S = 22, 256, 82;
    IQ4_XS = 23, 256, 136;
    I8 = 24, 1, 1;
    I16 = 25, 1, 2;
    I32 = 26, 1, 4;
    I64 = 27, 1, 8;
    F64 = 28, 1, 8;
    IQ1_M = 29, 256, 56;
    BF16 = 30, 1, 2;
    TQ1_0 = 34, 256, 54;
    TQ2_0 = 35, 256, 66;
    MXFP4 = 39, 32, 17;
}

impl GgmlType {
    /// Bytes of a row of `n` elements (`n` must be a multiple of [`GgmlType::block_size`]).
    pub fn row_bytes(self, n: u64) -> u64 {
        n / self.block_size() * self.type_size()
    }

    /// Case-insensitive lookup by name (the `jllm.gguf.requantize` list).
    pub fn from_name(name: &str) -> Option<GgmlType> {
        GgmlType::ALL.iter().copied().find(|t| t.name().eq_ignore_ascii_case(name))
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_and_unknown_ids_are_none() {
        for &t in GgmlType::ALL {
            assert_eq!(GgmlType::of(t.id()), Some(t));
        }
        assert_eq!(GgmlType::ALL.len(), 32);
        assert_eq!(GgmlType::of(4), None); // Q4_2 was removed from ggml
        assert_eq!(GgmlType::of(777), None);
        assert_eq!(GgmlType::of(39), Some(GgmlType::MXFP4));
    }

    #[test]
    fn row_bytes_and_names() {
        assert_eq!(GgmlType::Q8_0.row_bytes(64), 68);
        assert_eq!(GgmlType::Q6_K.row_bytes(1024), 4 * 210);
        assert_eq!(GgmlType::F32.row_bytes(5), 20);
        assert_eq!(GgmlType::from_name("q4_k"), Some(GgmlType::Q4_K));
        assert_eq!(GgmlType::from_name("nope"), None);
        assert_eq!(GgmlType::IQ4_XS.to_string(), "IQ4_XS");
    }
}
