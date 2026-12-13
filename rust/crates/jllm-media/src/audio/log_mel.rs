//! Port of `audio/LogMel.java`: Whisper's log-mel spectrogram.
//!
//! As `WhisperFeatureExtractor` (and OpenAI's `log_mel_spectrogram`) compute it: a Hann-windowed STFT (n_fft 400,
//! hop 160, reflect padding of n_fft/2 on both sides, last frame dropped), power spectrum, a Slaney-scale mel filter
//! bank with Slaney area normalisation (80 bins, or 128 for large-v3), `log10(max(x, 1e-10))`, a floor at `max - 8`
//! and `(x + 4) / 4`. The FFT and the filters are evaluated in double precision.
//!
//! The FFT is `realfft` (a real-to-complex transform of the 400 windowed samples, giving the 201 bins the power
//! spectrum needs) instead of the Java complex FFT of a zero imaginary part; same numbers to ~1e-13. The mel
//! filters and the window are computed exactly as in Java. The frames are spread over the cores with scoped threads,
//! as the Java code uses a parallel stream.

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const SAMPLE_RATE: i32 = 16000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const CHUNK_SECONDS: usize = 30;
/// 480000
pub const N_SAMPLES: usize = SAMPLE_RATE as usize * CHUNK_SECONDS;
/// 3000
pub const N_FRAMES: usize = N_SAMPLES / HOP;
const BINS: usize = N_FFT / 2 + 1; // 201

/// The log-mel front end for a given number of mel bins.
pub struct LogMel {
    n_mels: usize,
    filters: Vec<Vec<f64>>, // [n_mels][BINS]
    window: Vec<f64>,
    plan: Arc<dyn RealToComplex<f64>>,
}

fn hz_to_mel(f: f64) -> f64 {
    let min_log_hz = 1000.0;
    let min_log_mel = 15.0;
    let logstep = 27.0 / 6.4f64.ln();
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() * logstep } else { 3.0 * f / 200.0 }
}

fn mel_to_hz(m: f64) -> f64 {
    let min_log_hz = 1000.0;
    let min_log_mel = 15.0;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { 200.0 * m / 3.0 }
}

/// Java `Math.max(0, Math.min(a, b))` for doubles (NaN propagates).
fn clamp_pos(down: f64, up: f64) -> f64 {
    let m = if down.is_nan() || up.is_nan() { f64::NAN } else { down.min(up) };
    if m.is_nan() { f64::NAN } else { m.max(0.0) }
}

/// The Slaney mel filter bank, as `transformers.audio_utils.mel_filter_bank` builds it; `[n_mels][bins]`.
pub fn mel_filters(n_mels: usize, bins: usize, sample_rate: i32, f_min: f64, f_max: f64) -> Vec<Vec<f64>> {
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let filter_freqs: Vec<f64> =
        (0..n_mels + 2).map(|i| mel_to_hz(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64)).collect();
    let fft_freqs: Vec<f64> = (0..bins).map(|i| (f64::from(sample_rate) / 2.0) * i as f64 / (bins - 1) as f64).collect();
    let mut f = vec![vec![0f64; bins]; n_mels];
    for m in 0..n_mels {
        let lo = filter_freqs[m];
        let mid = filter_freqs[m + 1];
        let hi = filter_freqs[m + 2];
        let enorm = 2.0 / (hi - lo);
        for b in 0..bins {
            let down = -(lo - fft_freqs[b]) / (mid - lo);
            let up = (hi - fft_freqs[b]) / (hi - mid);
            f[m][b] = clamp_pos(down, up) * enorm;
        }
    }
    f
}

impl LogMel {
    pub fn new(n_mels: usize) -> LogMel {
        let filters = mel_filters(n_mels, BINS, SAMPLE_RATE, 0.0, f64::from(SAMPLE_RATE) / 2.0);
        let window = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()).collect(); // periodic Hann
        let plan = RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT);
        LogMel { n_mels, filters, window, plan }
    }

    pub fn mels(&self) -> usize {
        self.n_mels
    }

    /// The mel filter bank, `[n_mels][201]` (exposed for tests and docs).
    pub fn filters(&self) -> &[Vec<f64>] {
        &self.filters
    }

    /// Log-mel of `audio` (16 kHz mono) followed by `pad_samples` zeros: `[n_mels][frames]` with
    /// `frames = (len + pad) / 160`.
    pub fn compute(&self, audio: &[f32], pad_samples: usize) -> Vec<Vec<f32>> {
        let total = audio.len() + pad_samples;
        let frames = total / HOP; // frames of the centred STFT (1 + total/hop) minus the dropped last one
        let nm = self.n_mels;
        let mut mel = vec![vec![0f32; frames]; nm];
        if frames > 0 {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(frames);
            let per = frames.div_ceil(threads);
            // each worker returns its frames as [frame][mel]; the transpose into [mel][frame] happens here
            let blocks: Vec<(usize, Vec<f32>)> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .map(|k| {
                        let (t0, t1) = (k * per, ((k + 1) * per).min(frames));
                        s.spawn(move || (t0, self.frames_block(audio, total, t0, t1)))
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().expect("log-mel worker panicked")).collect()
            });
            for (t0, block) in blocks {
                for (j, row) in block.chunks_exact(nm).enumerate() {
                    for (m, v) in row.iter().enumerate() {
                        mel[m][t0 + j] = *v;
                    }
                }
            }
        }
        let mut max = f32::NEG_INFINITY;
        for row in &mel {
            for &v in row {
                max = if v.is_nan() || max.is_nan() { f32::NAN } else { max.max(v) };
            }
        }
        let floor = max - 8f32;
        for row in &mut mel {
            for v in row.iter_mut() {
                let m = if v.is_nan() || floor.is_nan() { f32::NAN } else { v.max(floor) };
                *v = (m + 4f32) / 4f32;
            }
        }
        mel
    }

    fn frames_block(&self, audio: &[f32], total: usize, t0: usize, t1: usize) -> Vec<f32> {
        let half = (N_FFT / 2) as i64;
        let mut x = vec![0f64; N_FFT];
        let mut y = vec![Complex::new(0f64, 0f64); BINS];
        let mut scratch = self.plan.make_scratch_vec();
        let mut power = vec![0f64; BINS];
        let mut out = Vec::with_capacity((t1 - t0) * self.n_mels);
        for t in t0..t1 {
            let start = (t * HOP) as i64 - half;
            for (i, (xi, w)) in x.iter_mut().zip(&self.window).enumerate() {
                *xi = f64::from(sample(audio, total, start + i as i64)) * w;
            }
            self.plan.process_with_scratch(&mut x, &mut y, &mut scratch).expect("buffer sizes are fixed");
            for b in 0..BINS {
                power[b] = y[b].re * y[b].re + y[b].im * y[b].im;
            }
            for fm in &self.filters {
                let mut s = 0f64;
                for b in 0..BINS {
                    s += fm[b] * power[b];
                }
                // Java Math.max: NaN wins (f64::max would give 1e-10)
                out.push(if s.is_nan() { f32::NAN } else { s.max(1e-10).log10() as f32 });
            }
        }
        out
    }
}

/// Sample `i` of `audio` extended with zeros to `total` samples and reflected around both ends.
fn sample(a: &[f32], total: usize, i: i64) -> f32 {
    let total = total as i64;
    let mut i = i;
    if i < 0 {
        i = -i;
    } else if i >= total {
        i = 2 * (total - 1) - i;
    }
    if i < 0 || i >= total {
        return 0.0; // only for degenerate (shorter than n_fft/2) inputs
    }
    a.get(i as usize).copied().unwrap_or(0.0)
}
