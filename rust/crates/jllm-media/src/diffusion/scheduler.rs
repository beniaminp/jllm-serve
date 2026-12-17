//! Port of `diffusion/Scheduler.java`: the noise schedules and sampler updates of Euler, Euler ancestral, DPM-Solver++
//! 2M (with Karras sigmas) and DDIM, following the diffusers implementations line for line so the results agree
//! number for number. Java's `Math.rint` is [`f64::round_ties_even`]; every double-to-float cast is written out.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Value};

/// The sampler kind (Java `Scheduler.Kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Euler,
    EulerAncestral,
    Dpmpp2m,
    Dpmpp2mKarras,
    Ddim,
}

impl Kind {
    /// `Scheduler.Kind.parse`: lower-case, `-` -> `_`, `+` -> `p`, space -> `_`, then the alias list.
    pub fn parse(s: &str) -> Result<Kind> {
        let n = s
            .to_lowercase()
            .replace('-', "_")
            .replace('+', "p")
            .replace(' ', "_");
        match n.as_str() {
            "" | "default" | "euler" | "eulerdiscrete" => Ok(Kind::Euler),
            "euler_a" | "euler_ancestral" | "eulerancestral" | "k_euler_a" => Ok(Kind::EulerAncestral),
            "dpmpp_2m" | "dpmpp2m" | "dpmsolver++" | "dpmsolver_multistep" | "dpmpp_2m_k_off" => Ok(Kind::Dpmpp2m),
            "dpmpp_2m_karras" | "dpmpp2m_karras" | "karras" | "k_dpmpp_2m" => Ok(Kind::Dpmpp2mKarras),
            "ddim" => Ok(Kind::Ddim),
            _ => Err(Error::invalid(format!(
                "unknown scheduler '{s}' (euler, euler_a, dpmpp_2m, dpmpp_2m_karras, ddim)"
            ))),
        }
    }
}

/// Noise schedules and sampler updates (Java `Scheduler`).
pub struct Scheduler {
    pub kind: Kind,
    train_steps: i32,
    spacing: String,
    steps_offset: i32,
    v_prediction: bool,
    sigma_table: Vec<f64>,
    alpha_cum: Vec<f64>,
    clip_sample: bool,
    clip_range: f64,
    final_alpha_cum: f64,
    timesteps: Vec<f32>,
    sigmas: Vec<f32>,
    prev_x0: Option<Vec<f32>>,
    lower_order_nums: i32,
}

impl Scheduler {
    pub fn new(config: &Value, kind: Kind) -> Result<Scheduler> {
        Scheduler::with_spacing(config, kind, None)
    }

    /// `spacing_override`: `leading`, `trailing` or `linspace`; `None`: the model's own.
    pub fn with_spacing(config: &Value, kind: Kind, spacing_override: Option<&str>) -> Result<Scheduler> {
        let train_steps = config.num("num_train_timesteps", 1000) as i32;
        let bs = config.dbl("beta_start", 0.00085);
        let be = config.dbl("beta_end", 0.012);
        let sched = config.str("beta_schedule", "scaled_linear");
        let cls = config.str("_class_name", "");
        let class_default =
            if cls.starts_with("PNDM") || cls.starts_with("DDIM") || cls.starts_with("DDPM") {
                "leading"
            } else {
                "linspace"
            };
        let sp = match spacing_override {
            Some(s) => s.to_string(),
            None => config.str("timestep_spacing", class_default).to_string(),
        };
        let steps_offset = config.num("steps_offset", 0) as i32;
        let pred = config.str("prediction_type", "epsilon");
        if pred != "epsilon" && pred != "v_prediction" {
            return Err(Error::invalid(format!("unsupported prediction_type {pred}")));
        }
        let v_prediction = pred == "v_prediction";
        let ntrain = train_steps.max(0) as usize;
        let mut betas = vec![0f64; ntrain];
        for (i, b) in betas.iter_mut().enumerate() {
            let f = if train_steps == 1 { 0.0 } else { i as f64 / (train_steps - 1) as f64 };
            *b = match sched {
                "linear" => bs + (be - bs) * f,
                "scaled_linear" => {
                    let a = bs.sqrt() + (be.sqrt() - bs.sqrt()) * f;
                    a * a
                }
                "squaredcos_cap_v2" => cosine_beta(i as i32, train_steps),
                _ => return Err(Error::invalid(format!("unsupported beta_schedule {sched}"))),
            };
        }
        let mut sigma_table = vec![0f64; ntrain];
        let mut alpha_cum = vec![0f64; ntrain];
        let mut cum = 1f64;
        for i in 0..ntrain {
            // Java: `cum *= 1 - (float) betas[i]` — the subtraction is float, then widened for `*=`.
            let one_minus = 1f32 - (betas[i] as f32);
            cum *= f64::from(one_minus);
            let ac = f64::from(cum as f32);
            alpha_cum[i] = ac;
            sigma_table[i] = ((1.0 - ac) / ac).sqrt() as f32 as f64;
        }
        let clip_sample = config.bool("clip_sample", cls.starts_with("DDIM"));
        let clip_range = config.dbl("clip_sample_range", 1.0);
        let final_alpha_cum = if config.bool("set_alpha_to_one", true) {
            1.0
        } else {
            alpha_cum.first().copied().unwrap_or(1.0)
        };
        Ok(Scheduler {
            kind,
            train_steps,
            spacing: sp,
            steps_offset,
            v_prediction,
            sigma_table,
            alpha_cum,
            clip_sample,
            clip_range,
            final_alpha_cum,
            timesteps: Vec::new(),
            sigmas: Vec::new(),
            prev_x0: None,
            lower_order_nums: 0,
        })
    }

    pub fn steps(&self) -> usize {
        self.timesteps.len()
    }

    pub fn timestep(&self, i: usize) -> f32 {
        self.timesteps[i]
    }

    pub fn sigma(&self, i: usize) -> f32 {
        self.sigmas[i]
    }

    /// Chooses `n` timesteps (and the sigmas between them) and clears the sampler history.
    pub fn set_timesteps(&mut self, n: usize) -> Result<()> {
        if n < 1 {
            return Err(Error::invalid("steps must be at least 1"));
        }
        let mut ts = vec![0f64; n];
        let dpm = self.kind == Kind::Dpmpp2m || self.kind == Kind::Dpmpp2mKarras;
        if self.kind == Kind::Ddim {
            match self.spacing.as_str() {
                "linspace" => {
                    let l = linspace(0.0, f64::from(self.train_steps - 1), n);
                    for i in 0..n {
                        ts[i] = l[n - 1 - i].round_ties_even();
                    }
                }
                "leading" => {
                    let ratio = self.train_steps / n as i32;
                    for i in 0..n {
                        ts[i] = ((n - 1 - i) as i32 * ratio + self.steps_offset) as f64;
                    }
                }
                "trailing" => {
                    let ratio = self.train_steps as f64 / n as f64;
                    for i in 0..n {
                        ts[i] = (self.train_steps as f64 - i as f64 * ratio).round_ties_even() - 1.0;
                    }
                }
                other => {
                    return Err(Error::invalid(format!("unsupported timestep_spacing {other}")));
                }
            }
            self.timesteps = vec![0f32; n];
            self.sigmas = vec![0f32; n + 1];
            for i in 0..n {
                self.timesteps[i] = ts[i] as f32;
                self.sigmas[i] = self.interp(ts[i]) as f32;
            }
            self.reset();
            return Ok(());
        }
        match self.spacing.as_str() {
            "linspace" => {
                if dpm {
                    let l = linspace(0.0, f64::from(self.train_steps - 1), n + 1);
                    for i in 0..n {
                        ts[i] = l[n - i].round_ties_even();
                    }
                } else {
                    let l = linspace(0.0, f64::from(self.train_steps - 1), n);
                    for i in 0..n {
                        ts[i] = f64::from(l[n - 1 - i] as f32);
                    }
                }
            }
            "leading" => {
                if dpm {
                    let ratio = self.train_steps / (n as i32 + 1);
                    for i in 0..n {
                        ts[i] = ((n - i) as i32 * ratio) as f64 + f64::from(self.steps_offset);
                        ts[i] = ts[i].round_ties_even();
                    }
                } else {
                    let ratio = self.train_steps / n as i32;
                    for i in 0..n {
                        ts[i] = ((n - 1 - i) as i32 * ratio) as f64 + f64::from(self.steps_offset);
                        ts[i] = ts[i].round_ties_even();
                    }
                }
            }
            "trailing" => {
                let ratio = self.train_steps as f64 / n as f64;
                for i in 0..n {
                    ts[i] = (self.train_steps as f64 - i as f64 * ratio).round_ties_even() - 1.0;
                }
            }
            other => {
                return Err(Error::invalid(format!("unsupported timestep_spacing {other}")));
            }
        }
        let mut sg = vec![0f64; n + 1];
        if self.kind == Kind::Dpmpp2mKarras {
            let smin = self.sigma_table[0];
            let smax = self.sigma_table[self.train_steps as usize - 1];
            let rho = 7.0;
            for i in 0..n {
                let ramp = if n == 1 { 0.0 } else { i as f64 / (n - 1) as f64 };
                sg[i] = (smax.powf(1.0 / rho)
                    + ramp * (smin.powf(1.0 / rho) - smax.powf(1.0 / rho)))
                .powf(rho);
                ts[i] = self.sigma_to_t(sg[i]).round_ties_even();
            }
        } else {
            for i in 0..n {
                sg[i] = self.interp(ts[i]);
            }
        }
        sg[n] = 0.0;
        self.timesteps = vec![0f32; n];
        self.sigmas = vec![0f32; n + 1];
        for i in 0..n {
            self.timesteps[i] = ts[i] as f32;
        }
        for i in 0..=n {
            self.sigmas[i] = sg[i] as f32;
        }
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.prev_x0 = None;
        self.lower_order_nums = 0;
    }

    /// `np.interp(t, arange(N), sigmaTable)`.
    fn interp(&self, t: f64) -> f64 {
        if t <= 0.0 {
            return self.sigma_table[0];
        }
        if t >= f64::from(self.train_steps - 1) {
            return self.sigma_table[self.train_steps as usize - 1];
        }
        let lo = t.floor() as usize;
        let w = t - lo as f64;
        self.sigma_table[lo] * (1.0 - w) + self.sigma_table[lo + 1] * w
    }

    /// diffusers `_sigma_to_t`: the fractional training timestep whose sigma is `sigma`, by log interpolation.
    fn sigma_to_t(&self, sigma: f64) -> f64 {
        let ls = sigma.max(1e-10).ln();
        let mut low = 0usize;
        for i in 0..self.train_steps as usize {
            if ls - self.sigma_table[i].ln() >= 0.0 {
                low = i;
            }
        }
        low = low.min(self.train_steps as usize - 2);
        let lo = self.sigma_table[low].ln();
        let hi = self.sigma_table[low + 1].ln();
        let w = ((lo - ls) / (lo - hi)).clamp(0.0, 1.0);
        (1.0 - w) * low as f64 + w * (low + 1) as f64
    }

    /// The scale of the initial noise: σ_max (trailing / linspace) or √(σ_max²+1) (leading) for Euler, 1 for
    /// DPM-Solver and DDIM.
    pub fn init_noise_sigma(&self) -> f32 {
        if matches!(self.kind, Kind::Dpmpp2m | Kind::Dpmpp2mKarras | Kind::Ddim) {
            return 1f32;
        }
        let max = self.sigmas[0];
        if self.spacing == "linspace" || self.spacing == "trailing" {
            max
        } else {
            (f64::from(max) * f64::from(max) + 1.0).sqrt() as f32
        }
    }

    /// diffusers `DDIMScheduler.step` with eta = 0 (deterministic).
    fn ddim_step(&self, out: &[f32], i: usize, x: &[f32]) -> Vec<f32> {
        let n = x.len();
        let t = self.timesteps[i] as i32;
        let prev = t - self.train_steps / self.timesteps.len() as i32;
        let at = self.alpha_cum[t as usize];
        let ap = if prev >= 0 { self.alpha_cum[prev as usize] } else { self.final_alpha_cum };
        let sa = at.sqrt();
        let sb = (1.0 - at).sqrt();
        let sap = ap.sqrt();
        let sbp = (1.0 - ap).sqrt();
        let mut res = vec![0f32; n];
        for k in 0..n {
            let mut x0;
            let eps;
            if self.v_prediction {
                x0 = sa * f64::from(x[k]) - sb * f64::from(out[k]);
                eps = sa * f64::from(out[k]) + sb * f64::from(x[k]);
            } else {
                eps = f64::from(out[k]);
                x0 = (f64::from(x[k]) - sb * eps) / sa;
            }
            if self.clip_sample {
                if x0.is_nan() {
                    // Java Math.max / Math.min propagate NaN
                } else {
                    x0 = (-self.clip_range).max(self.clip_range.min(x0));
                }
            }
            res[k] = (sap * x0 + sbp * eps) as f32;
        }
        res
    }

    fn ve(&self) -> bool {
        matches!(self.kind, Kind::Euler | Kind::EulerAncestral)
    }

    /// What the network sees: `x / √(σ²+1)` for the Euler samplers, `x` for DPM-Solver / DDIM.
    pub fn scale_input(&self, x: &[f32], i: usize) -> Vec<f32> {
        if !self.ve() {
            return x.to_vec();
        }
        let s = (1.0 / (f64::from(self.sigmas[i]) * f64::from(self.sigmas[i]) + 1.0).sqrt()) as f32;
        x.iter().map(|&v| v * s).collect()
    }

    /// The noisy version of `x0` at step `i` (img2img, inpainting).
    pub fn add_noise(&self, x0: &[f32], noise: &[f32], i: usize) -> Vec<f32> {
        let mut out = vec![0f32; x0.len()];
        if self.kind == Kind::Ddim {
            let ac = self.alpha_cum[self.timesteps[i] as usize];
            let a = ac.sqrt() as f32;
            let sg = (1.0 - ac).sqrt() as f32;
            for k in 0..out.len() {
                out[k] = a * x0[k] + sg * noise[k];
            }
            return out;
        }
        let s = self.sigmas[i];
        if self.ve() {
            for k in 0..out.len() {
                out[k] = x0[k] + noise[k] * s;
            }
        } else {
            let alpha = (1.0 / (f64::from(s) * f64::from(s) + 1.0).sqrt()) as f32;
            let sg = s * alpha;
            for k in 0..out.len() {
                out[k] = alpha * x0[k] + sg * noise[k];
            }
        }
        out
    }

    /// The network's estimate of x_0 at step `i`, from its output `out` and the state `x` before the step.
    pub fn predict_original(&self, out: &[f32], i: usize, x: &[f32]) -> Vec<f32> {
        let n = x.len();
        if self.kind == Kind::Ddim {
            let ac = self.alpha_cum[self.timesteps[i] as usize];
            let sa = ac.sqrt();
            let sb = (1.0 - ac).sqrt();
            let mut x0 = vec![0f32; n];
            for k in 0..n {
                x0[k] = if self.v_prediction {
                    (sa * f64::from(x[k]) - sb * f64::from(out[k])) as f32
                } else {
                    ((f64::from(x[k]) - sb * f64::from(out[k])) / sa) as f32
                };
            }
            return x0;
        }
        let sigma = self.sigmas[i];
        let mut x0 = vec![0f32; n];
        if self.ve() {
            if self.v_prediction {
                let c = (-f64::from(sigma)
                    / (f64::from(sigma) * f64::from(sigma) + 1.0).sqrt()) as f32;
                let sk = (1.0 / (f64::from(sigma) * f64::from(sigma) + 1.0)) as f32;
                for k in 0..n {
                    x0[k] = out[k] * c + x[k] * sk;
                }
            } else {
                for k in 0..n {
                    x0[k] = x[k] - sigma * out[k];
                }
            }
        } else {
            let alpha = 1.0 / (f64::from(sigma) * f64::from(sigma) + 1.0).sqrt();
            let sg = f64::from(sigma) * alpha;
            for k in 0..n {
                x0[k] = if self.v_prediction {
                    (alpha * f64::from(x[k]) - sg * f64::from(out[k])) as f32
                } else {
                    ((f64::from(x[k]) - sg * f64::from(out[k])) / alpha) as f32
                };
            }
        }
        x0
    }

    /// One update: `x` is the state before the step, `out` the network's output for its scaled version.
    /// `noise_source` is called once per step, only when the ancestral sampler needs fresh noise.
    pub fn step<F: FnOnce() -> Vec<f32>>(
        &mut self,
        out: &[f32],
        i: usize,
        x: &[f32],
        noise_source: F,
    ) -> Vec<f32> {
        let n = x.len();
        if self.kind == Kind::Ddim {
            return self.ddim_step(out, i, x);
        }
        let sigma = self.sigmas[i];
        let sigma_next = self.sigmas[i + 1];
        let mut res = vec![0f32; n];
        let x0 = self.predict_original(out, i, x);
        if self.ve() {
            if self.kind == Kind::Euler {
                let dt = sigma_next - sigma;
                for k in 0..n {
                    res[k] = x[k] + (x[k] - x0[k]) / sigma * dt;
                }
            } else {
                let up2 = f64::from(sigma_next) * f64::from(sigma_next)
                    * (f64::from(sigma) * f64::from(sigma)
                        - f64::from(sigma_next) * f64::from(sigma_next))
                    / (f64::from(sigma) * f64::from(sigma));
                let sigma_up = up2.max(0.0).sqrt() as f32;
                let sigma_down = (f64::from(sigma_next) * f64::from(sigma_next)
                    - f64::from(sigma_up) * f64::from(sigma_up))
                .max(0.0)
                .sqrt() as f32;
                let dt = sigma_down - sigma;
                let noise = noise_source();
                for k in 0..n {
                    res[k] = x[k] + (x[k] - x0[k]) / sigma * dt + noise[k] * sigma_up;
                }
            }
            return res;
        }
        // DPM-Solver++ (data prediction), midpoint second order
        let alpha_s = 1.0 / (f64::from(sigma) * f64::from(sigma) + 1.0).sqrt();
        let sig_s = f64::from(sigma) * alpha_s;
        let last = i == self.sigmas.len() - 2;
        let alpha_t = 1.0 / (f64::from(sigma_next) * f64::from(sigma_next) + 1.0).sqrt();
        let sig_t = f64::from(sigma_next) * alpha_t;
        let lam_t = alpha_t.ln() - sig_t.ln();
        let lam_s = alpha_s.ln() - sig_s.ln();
        let h = lam_t - lam_s;
        let em1 = (-h).exp() - 1.0;
        if self.lower_order_nums < 1 || last || self.prev_x0.is_none() {
            let c1 = sig_t / sig_s;
            let c2 = alpha_t * em1;
            for k in 0..n {
                res[k] = (c1 * f64::from(x[k]) - c2 * f64::from(x0[k])) as f32;
            }
        } else {
            let prev_x0 = self.prev_x0.as_deref().unwrap();
            let sigma_prev = self.sigmas[i - 1];
            let alpha_p = 1.0 / (f64::from(sigma_prev) * f64::from(sigma_prev) + 1.0).sqrt();
            let sig_p = f64::from(sigma_prev) * alpha_p;
            let lam_p = alpha_p.ln() - sig_p.ln();
            let h0 = lam_s - lam_p;
            let r0 = h0 / h;
            let c1 = sig_t / sig_s;
            let c2 = alpha_t * em1;
            for k in 0..n {
                let d0 = f64::from(x0[k]);
                let d1 = (1.0 / r0) * (f64::from(x0[k]) - f64::from(prev_x0[k]));
                res[k] = (c1 * f64::from(x[k]) - c2 * d0 - 0.5 * c2 * d1) as f32;
            }
        }
        self.prev_x0 = Some(x0);
        self.lower_order_nums = (self.lower_order_nums + 1).min(2);
        res
    }
}

fn cosine_beta(i: i32, n: i32) -> f64 {
    let bar = |t: f64| ((t + 0.008) / 1.008 * std::f64::consts::PI / 2.0).cos().powf(2.0);
    let t1 = f64::from(i) / f64::from(n);
    let t2 = f64::from(i + 1) / f64::from(n);
    (1.0 - bar(t2) / bar(t1)).min(0.999)
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let mut r = vec![0f64; n];
    for (i, v) in r.iter_mut().enumerate() {
        *v = if n == 1 { a } else { a + (b - a) * i as f64 / (n - 1) as f64 };
    }
    r
}
