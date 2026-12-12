//! Port of model/TensorSource.java: where the model weights get their tensors from, by the canonical names the model
//! converter writes (`model.layers.N.self_attn.q_proj.weight`, `model.layers.N.mlp.gate_up`, ...): the quantized cache
//! file converted from safetensors (package M3), or a GGUF file whose llama.cpp tensor names are translated to these
//! (package G1).
#![forbid(unsafe_code)]

use crate::qtensor::QTensor;
use jllm_base::Result;

pub trait TensorSource: Send + Sync {
    fn has(&self, name: &str) -> bool;

    /// A quantized matrix.
    ///
    /// Errors (`InvalidArgument`) if there is no such tensor or it is not a quantized matrix.
    fn tensor(&self, name: &str) -> Result<QTensor>;

    /// A vector of floats (norm gains, biases, the MoE router).
    ///
    /// Errors (`InvalidArgument`) if there is no such tensor or it cannot be read as floats.
    fn floats(&self, name: &str) -> Result<Vec<f32>>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bytes, QType};
    use jllm_base::Error;
    use std::collections::HashMap;

    /// A map-backed source: proves the trait is object safe and usable behind an `Arc<dyn TensorSource>`.
    struct MapSource {
        mats: HashMap<String, QTensor>,
        vecs: HashMap<String, Vec<f32>>,
    }

    impl TensorSource for MapSource {
        fn has(&self, name: &str) -> bool {
            self.mats.contains_key(name) || self.vecs.contains_key(name)
        }
        fn tensor(&self, name: &str) -> Result<QTensor> {
            self.mats.get(name).cloned().ok_or_else(|| Error::invalid(format!("no tensor {name}")))
        }
        fn floats(&self, name: &str) -> Result<Vec<f32>> {
            self.vecs.get(name).cloned().ok_or_else(|| Error::invalid(format!("no tensor {name}")))
        }
    }

    #[test]
    fn usable_as_a_trait_object() {
        let t = QTensor::mapped(QType::Q8_0G, 1, 32, Bytes::from_vec(vec![0; 34])).unwrap();
        let mut s = MapSource { mats: HashMap::new(), vecs: HashMap::new() };
        s.mats.insert("w".into(), t);
        s.vecs.insert("norm".into(), vec![1.0, 2.0]);
        let src: std::sync::Arc<dyn TensorSource> = std::sync::Arc::new(s);
        assert!(src.has("w") && src.has("norm") && !src.has("x"));
        assert_eq!(src.tensor("w").unwrap().rows(), 1);
        assert_eq!(src.floats("norm").unwrap(), vec![1.0, 2.0]);
        assert!(src.tensor("x").is_err());
    }
}
