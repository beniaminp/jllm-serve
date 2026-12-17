//! Port of `metal/MoeSplit.java`: which mixture-of-experts layers of a Metal model keep their routed experts in CPU
//! memory and run them on the CPU (`backend.metal.cpu-moe`).
//!
//! The experts are almost all of an MoE model's bytes and Metal will only keep about `recommendedMaxWorkingSetSize`
//! resident for the GPU; a model above that pages on every token. Leaving some experts out of the GPU buffers keeps the
//! GPU's share resident, while those experts are read by the CPU from the memory-mapped file like any other file data.
#![forbid(unsafe_code)]

/// Java `MoeSplit.AUTO`: plan just enough CPU experts to fit the working set (none when the model fits).
pub const AUTO: i32 = -1;

/// Which routed experts of the Metal model run on the CPU.
///
/// * `layers`: [`AUTO`], a count of whole MoE layers (the last ones), or `i32::MAX` for all layers;
/// * `threads`: CPU threads for the experts;
/// * `int8_activations`: integer dot products for single tokens, as `backend.cpu.int8-activations`;
/// * `cold`: an explicit placement instead of `layers`: `cold[l][e]` for the experts of layer `l` left on the CPU
///   (`None` rows for none), e.g. to test split layers; normally `None`;
/// * `backends`: how many backends will run on these weights (a server's slots): `AUTO` budgets for all of their caches,
///   since the later ones reuse the first one's placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSplit {
    pub layers: i32,
    pub threads: usize,
    pub int8_activations: bool,
    pub cold: Option<Vec<Option<Vec<bool>>>>,
    pub backends: usize,
}

impl Default for MoeSplit {
    fn default() -> MoeSplit {
        MoeSplit::OFF
    }
}

impl MoeSplit {
    /// Every expert on the GPU.
    pub const OFF: MoeSplit = MoeSplit {
        layers: 0,
        threads: 1,
        int8_activations: false,
        cold: None,
        backends: 1,
    };

    /// The four-argument constructor of the Java record (`backends` = 1, no explicit placement).
    pub fn new(layers: i32, threads: usize, int8_activations: bool) -> MoeSplit {
        MoeSplit::with(layers, threads, int8_activations, None, 1)
    }

    /// The full constructor with the Java record's compact-constructor checks.
    pub fn with(
        layers: i32,
        threads: usize,
        int8_activations: bool,
        cold: Option<Vec<Option<Vec<bool>>>>,
        backends: usize,
    ) -> MoeSplit {
        assert!(
            layers >= AUTO && threads >= 1 && backends >= 1,
            "bad MoE split {layers} layers, {threads} threads, {backends} backends"
        );
        MoeSplit { layers, threads, int8_activations, cold, backends }
    }

    /// If the full constructor fails, the Java `IllegalArgumentException` message (for callers that validate settings).
    pub fn checked(
        layers: i32,
        threads: usize,
        int8_activations: bool,
        cold: Option<Vec<Option<Vec<bool>>>>,
        backends: usize,
    ) -> Result<MoeSplit, String> {
        if layers < AUTO || threads < 1 || backends < 1 {
            return Err(format!("bad MoE split {layers} layers, {threads} threads, {backends} backends"));
        }
        Ok(MoeSplit { layers, threads, int8_activations, cold, backends })
    }

    /// These experts on the CPU, the rest on the GPU.
    pub fn experts(cold: Vec<Option<Vec<bool>>>, threads: usize, int8_activations: bool) -> MoeSplit {
        MoeSplit::with(0, threads, int8_activations, Some(cold), 1)
    }

    /// What the placement depends on (backends sharing weights reuse a placement made for the same config):
    /// Java `layers + "|" + Arrays.deepToString(cold)`.
    pub fn config(&self) -> String {
        format!("{}|{}", self.layers, deep_to_string(&self.cold))
    }

    /// `auto`, `off` (= 0), `all` or a number of layers (Java `MoeSplit.parseLayers`).
    pub fn parse_layers(s: &str) -> Result<i32, String> {
        match s.trim().to_lowercase().as_str() {
            "auto" => Ok(AUTO),
            "off" => Ok(0),
            "all" => Ok(i32::MAX),
            _ => {
                let n = s.trim().parse::<i32>().unwrap_or(-1);
                if n < 0 {
                    return Err(format!("must be auto, off, all or a number of layers, got '{s}'"));
                }
                Ok(n)
            }
        }
    }
}

/// Java `Arrays.deepToString` for the nested boolean array: `null`, `[]`, `[true, false]`, rows joined by `, `.
fn deep_to_string(cold: &Option<Vec<Option<Vec<bool>>>>) -> String {
    let Some(rows) = cold else { return "null".into() };
    let mut s = String::from("[");
    for (i, row) in rows.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        match row {
            None => s.push_str("null"),
            Some(cells) => {
                s.push('[');
                for (j, &b) in cells.iter().enumerate() {
                    if j > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(if b { "true" } else { "false" });
                }
                s.push(']');
            }
        }
    }
    s.push(']');
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_layers_matches_java() {
        assert_eq!(MoeSplit::parse_layers("auto").unwrap(), AUTO);
        assert_eq!(MoeSplit::parse_layers(" OFF ").unwrap(), 0);
        assert_eq!(MoeSplit::parse_layers("ALL").unwrap(), i32::MAX);
        assert_eq!(MoeSplit::parse_layers("3").unwrap(), 3);
        assert_eq!(MoeSplit::parse_layers("-2").unwrap_err(), "must be auto, off, all or a number of layers, got '-2'");
        assert_eq!(MoeSplit::parse_layers("x").unwrap_err(), "must be auto, off, all or a number of layers, got 'x'");
    }

    #[test]
    fn config_matches_java_deep_to_string() {
        assert_eq!(MoeSplit::OFF.config(), "0|null");
        let cold = Some(vec![Some(vec![true, false]), None, Some(vec![])]);
        let s = MoeSplit::experts(cold.unwrap(), 2, false);
        assert_eq!(s.config(), "0|[[true, false], null, []]");
    }

    #[test]
    fn validation_matches_java_message() {
        assert_eq!(MoeSplit::checked(-2, 1, false, None, 1).unwrap_err(), "bad MoE split -2 layers, 1 threads, 1 backends");
        assert_eq!(MoeSplit::checked(0, 0, false, None, 1).unwrap_err(), "bad MoE split 0 layers, 0 threads, 1 backends");
        assert_eq!(MoeSplit::checked(0, 1, false, None, 0).unwrap_err(), "bad MoE split 0 layers, 1 threads, 0 backends");
        assert_eq!(MoeSplit::checked(AUTO, 4, false, None, 1).unwrap().threads, 4);
    }
}
