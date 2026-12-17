//! Port of `diffusion/FlowScheduler.java`: the flow-matching samplers of Wan 2.1. The network predicts the velocity
//! `v = ε − x₀` of the straight path `x_σ = (1 − σ) x₀ + σ ε`; generation walks σ from about 1 down to 0.
//!
//! The sigmas are diffusers' `UniPCMultistepScheduler` with `use_flow_sigmas`: `linspace(1, 1/1000, n)` (without the
//! last point), shifted by `σ ← s σ / (1 + (s − 1) σ)` with `s = flow_shift`, the first nudged by `1e-6` below 1, a
//! final 0, and the network sees the integer `⌊1000 σ⌋`. UniPC (`bh2`, order 2, data prediction) is predictor and
//! corrector in double precision, line for line as Java and diffusers; Euler is `x ← x + (σ_next − σ) v`.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Value};

/// The sampler kind (Java `FlowScheduler.Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Unipc,
    Euler,
}

impl Kind {
    /// `FlowScheduler.Kind.parse`: lower-case, `-` -> `_`, then the alias list.
    pub fn parse(s: &str) -> Result<Kind> {
        let n = s.to_lowercase().replace('-', "_");
        match n.as_str() {
            "" | "unipc" | "uni_pc" | "default" => Ok(Kind::Unipc),
            "euler" | "flow_euler" => Ok(Kind::Euler),
            _ => Err(Error::invalid(format!(
                "unknown scheduler '{s}' for a flow-matching model (unipc, euler)"
            ))),
        }
    }
}

/// Flow-matching sampler (Java `FlowScheduler`).
pub struct FlowScheduler {
    pub kind: Kind,
    train_steps: i32,
    shift: f64,
    order: i32,
    sigmas: Vec<f64>,
    timesteps: Vec<i32>,
    // UniPC state
    outputs: [Option<Vec<f32>>; 2],
    last_sample: Option<Vec<f32>>,
    lower_order_nums: i32,
    this_order: i32,
}

impl FlowScheduler {
    pub fn new(config: &Value, kind: Kind) -> Result<FlowScheduler> {
        let train_steps = config.num("num_train_timesteps", 1000) as i32;
        let shift = config.dbl("flow_shift", 3.0);
        let order = config.num("solver_order", 2) as i32;
        if !(1..=2).contains(&order) {
            return Err(Error::invalid("only solver_order 1 and 2 are supported"));
        }
        Ok(FlowScheduler {
            kind,
            train_steps,
            shift,
            order,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            outputs: [None, None],
            last_sample: None,
            lower_order_nums: 0,
            this_order: 0,
        })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    pub fn timestep(&self, i: usize) -> i32 {
        self.timesteps[i]
    }

    pub fn sigma(&self, i: usize) -> f64 {
        self.sigmas[i]
    }

    pub fn set_timesteps(&mut self, n: usize) -> Result<()> {
        if n < 1 {
            return Err(Error::invalid("steps must be at least 1"));
        }
        self.sigmas = vec![0f64; n + 1];
        self.timesteps = vec![0i32; n];
        let train = f64::from(self.train_steps);
        for i in 0..n {
            // np.linspace(1, 1/N, n + 1)[:-1]
            let s0 = 1.0 + (1.0 / train - 1.0) * i as f64 / n as f64;
            let mut s = self.shift * s0 / (1.0 + (self.shift - 1.0) * s0);
            if i == 0 && (s - 1.0).abs() < 1e-6 {
                s -= 1e-6;
            }
            self.sigmas[i] = f64::from(s as f32); // diffusers keeps the sigmas as float32
            self.timesteps[i] = (s * train) as i32;
        }
        self.sigmas[n] = 0.0;
        self.outputs = [None, None];
        self.last_sample = None;
        self.lower_order_nums = 0;
        self.this_order = 0;
        Ok(())
    }

    /// One update: `v` is the network's output for `x` at step `i`.
    pub fn step(&mut self, v: &[f32], i: usize, x: &[f32]) -> Vec<f32> {
        let n = x.len();
        let mut out = vec![0f32; n];
        if self.kind == Kind::Euler {
            let dt = (self.sigmas[i + 1] - self.sigmas[i]) as f32;
            for k in 0..n {
                out[k] = x[k] + dt * v[k];
            }
            return out;
        }
        let sg = self.sigmas[i] as f32;
        let mut m = vec![0f32; n];
        for k in 0..n {
            m[k] = x[k] - sg * v[k];
        }
        let cur = if i > 0 && self.last_sample.is_some() {
            let last = self.last_sample.as_deref().unwrap();
            self.corrector(&m, last, x, self.this_order, i)
        } else {
            x.to_vec()
        };
        self.outputs[0] = self.outputs[1].take();
        self.outputs[1] = Some(m);
        let to = self
            .order
            .min(self.sigmas.len() as i32 - 1 - i as i32); // lower_order_final
        self.this_order = to.min(self.lower_order_nums + 1);
        self.last_sample = Some(cur);
        let prev = self.predictor(self.last_sample.as_deref().unwrap(), self.this_order, i);
        if self.lower_order_nums < self.order {
            self.lower_order_nums += 1;
        }
        prev
    }

    fn lambda(sigma: f64) -> f64 {
        (1.0 - sigma).ln() - sigma.ln()
    }

    /// UniP (order 1 or 2): x at sigma_i to sigma_{i+1}.
    fn predictor(&self, x: &[f32], p: i32, i: usize) -> Vec<f32> {
        let st = self.sigmas[i + 1];
        let ss = self.sigmas[i];
        let at = 1.0 - st;
        let h = Self::lambda(st) - Self::lambda(ss);
        let hh = -h;
        let h_phi1 = hh.exp_m1();
        let bh = hh.exp_m1();
        let m0 = self.outputs[1].as_deref().unwrap();
        let mut out = vec![0f32; x.len()];
        let c1 = st / ss;
        let c2 = at * h_phi1;
        if p == 1 {
            for k in 0..x.len() {
                out[k] = (c1 * f64::from(x[k]) - c2 * f64::from(m0[k])) as f32;
            }
            return out;
        }
        let rk = (Self::lambda(self.sigmas[i - 1]) - Self::lambda(ss)) / h;
        let mi = self.outputs[0].as_deref().unwrap();
        for k in 0..x.len() {
            let d1 = (f64::from(mi[k]) - f64::from(m0[k])) / rk;
            out[k] = (c1 * f64::from(x[k]) - c2 * f64::from(m0[k]) - at * bh * 0.5 * d1) as f32;
        }
        out
    }

    /// UniC: corrects the sample the previous predictor made (from `last` at sigma_{i-1}) with the new model output
    /// at sigma_i.
    fn corrector(&self, model_t: &[f32], last: &[f32], this_sample: &[f32], p: i32, i: usize) -> Vec<f32> {
        let st = self.sigmas[i];
        let ss = self.sigmas[i - 1];
        let at = 1.0 - st;
        let h = Self::lambda(st) - Self::lambda(ss);
        let hh = -h;
        let h_phi1 = hh.exp_m1();
        let bh = hh.exp_m1();
        let m0 = self.outputs[1].as_deref().unwrap();
        let c1 = st / ss;
        let c2 = at * h_phi1;
        let mut out = vec![0f32; last.len()];
        let rho0;
        let rho1;
        let mut rk = 1.0;
        if p == 1 {
            rho1 = 0.5;
            rho0 = 0.0;
        } else {
            rk = (Self::lambda(self.sigmas[i - 2]) - Self::lambda(ss)) / h;
            // R = [[1, 1], [rk, 1]], b_i = h_phi_k · i! / B_h (h_phi_k recursed as diffusers does)
            let mut h_phi_k = h_phi1 / hh - 1.0;
            let mut fact = 1.0;
            let mut b = [0f64; 2];
            for j in 1..=2 {
                b[j - 1] = h_phi_k * fact / bh;
                fact *= (j + 1) as f64;
                h_phi_k = h_phi_k / hh - 1.0 / fact;
            }
            let det = 1.0 * 1.0 - 1.0 * rk;
            rho0 = (b[0] * 1.0 - 1.0 * b[1]) / det;
            rho1 = (1.0 * b[1] - rk * b[0]) / det;
        }
        let mi = self.outputs[0].as_deref();
        // `thisSample` is unused on purpose, as in Java: `last` is the sample being corrected.
        let _ = this_sample;
        for k in 0..out.len() {
            let d1t = f64::from(model_t[k]) - f64::from(m0[k]);
            let corr = if p == 1 {
                0.0
            } else {
                rho0 * (f64::from(mi.unwrap()[k]) - f64::from(m0[k])) / rk
            };
            out[k] = (c1 * f64::from(last[k])
                - c2 * f64::from(m0[k])
                - at * bh * (corr + rho1 * d1t)) as f32;
        }
        out
    }
}
