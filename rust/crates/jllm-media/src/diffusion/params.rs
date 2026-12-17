//! Port of `diffusion/DiffusionParams.java`: the parameter structs of `diffusion.metal`, one constant per
//! `struct ... Params` as its field kinds (`i` = 4-byte int, `f` = 4-byte float, `l` = 8-byte long, always first).
//! `MetalOps` (D7) writes every struct against its layout; the test checks them against the shader source.

#![forbid(unsafe_code)]

/// The enum of Java `DiffusionParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffusionParams {
    Gemm,
    Conv,
    Norm,
    Gn,
    Flash,
    Softmax,
    Ew,
    Mod,
}

impl DiffusionParams {
    pub const ALL: [DiffusionParams; 8] = [
        DiffusionParams::Gemm,
        DiffusionParams::Conv,
        DiffusionParams::Norm,
        DiffusionParams::Gn,
        DiffusionParams::Flash,
        DiffusionParams::Softmax,
        DiffusionParams::Ew,
        DiffusionParams::Mod,
    ];

    pub fn struct_name(self) -> &'static str {
        match self {
            DiffusionParams::Gemm => "DfGemmParams",
            DiffusionParams::Conv => "DfConvParams",
            DiffusionParams::Norm => "DfNormParams",
            DiffusionParams::Gn => "DfGnParams",
            DiffusionParams::Flash => "DfFlashParams",
            DiffusionParams::Softmax => "DfSoftmaxParams",
            DiffusionParams::Ew => "DfEwParams",
            DiffusionParams::Mod => "DfModParams",
        }
    }

    pub fn kinds(self) -> &'static str {
        match self {
            DiffusionParams::Gemm => "iiiiiiiiiiiiifiiii",
            DiffusionParams::Conv => "iiiiiiiiiiiiiiii",
            DiffusionParams::Norm => "iiifii",
            DiffusionParams::Gn => "iiifiiii",
            DiffusionParams::Flash => "iiiiiiifi",
            DiffusionParams::Softmax => "iiii",
            DiffusionParams::Ew => "liiii",
            DiffusionParams::Mod => "liiiiiii",
        }
    }

    pub fn bytes(self) -> usize {
        self.kinds().chars().map(|c| if c == 'l' { 8 } else { 4 }).sum()
    }
}
