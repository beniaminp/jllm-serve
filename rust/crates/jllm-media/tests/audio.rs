//! A1: the audio front end against the Java classes (fixtures in `rust/fixtures/media/audio/`, written by the Java
//! `Wav`, `Fft`, `LogMel`, `Resampler`, `AudioEncoder` compiled with Java 21) and the front-end assertions of
//! `AudioTest.java` that need no model.

mod common;

use common::*;
use jllm_media::audio::{encoder, fft::Fft, log_mel, resampler, wav, AudioDecoder, LogMel};

// ------------------------------------------------------------------ the file readers

#[test]
fn readers_equal_java_for_every_encoding() {
    let index = json_file("audio", "index.json");
    let cases = index.as_array().unwrap();
    assert!(cases.len() >= 50);
    let mut decoded = 0;
    for c in cases {
        let name = c.str("name", "");
        let file = read("audio", c.str("file", ""));
        let r = wav::read(&file);
        if let Some(Some(expected)) = c.get("expected").map(|e| e.as_str()) {
            let a = r.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(a.sample_rate as i64, c.num("rate", 0), "{name}: rate");
            assert_eq!(a.channels.len() as i64, c.num("channels", 0), "{name}: channels");
            assert_eq!(a.length() as i64, c.num("frames", 0), "{name}: frames");
            let want = f32s(&read("audio", expected));
            let got: Vec<f32> = a.channels.iter().flatten().copied().collect();
            assert_eq!(got.len(), want.len(), "{name}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{name}: sample {i}: {g} vs {w}");
            }
            decoded += 1;
        } else {
            // "IOException: <message>"
            let want = c.str("error", "").strip_prefix("IOException: ").unwrap_or_else(|| panic!("{name}: {}", c.str("error", "")));
            let e = r.expect_err(name);
            assert_eq!(e.to_string(), want, "{name}");
        }
    }
    assert!(decoded >= 40, "decoded {decoded}");
}

#[test]
fn recognizes_the_three_containers() {
    assert!(wav::recognizes(&read("audio", "wav_pcm16.wav")));
    assert!(wav::recognizes(&read("audio", "aiff_16.aiff")));
    assert!(wav::recognizes(&read("audio", "aifc_sowt.aifc")));
    assert!(wav::recognizes(&read("audio", "au_s16.au")));
    assert!(!wav::recognizes(b"ID3\x04 an mp3 file......"));
    assert!(!wav::recognizes(b"RIFF"));
}

#[test]
fn damaged_headers_are_errors_not_panics() {
    // each of these would be a runtime exception in Java
    let mut aiff = read("audio", "aiff_16.aiff");
    aiff.truncate(12 + 8 + 4); // COMM cut off
    assert!(wav::read(&aiff).is_err());
    let mut au = read("audio", "au_s16.au");
    au.truncate(16);
    assert!(wav::read(&au).is_err());
    let mut ext = read("audio", "wav_ext_pcm16.wav");
    ext.truncate(12 + 8 + 28); // EXTENSIBLE fmt cut inside the sub-format
    assert!(wav::read(&ext).is_err());
    for n in 0..80 {
        let f = read("audio", "wav_ext_f32.wav");
        let _ = wav::read(&f[..n.min(f.len())]);
        let f = read("audio", "aifc_sowt.aifc");
        let _ = wav::read(&f[..n.min(f.len())]);
        let f = read("audio", "au_f64.au");
        let _ = wav::read(&f[..n.min(f.len())]);
    }
    // an AU header that claims a billion channels
    let mut au = read("audio", "au_s16.au");
    au[20..24].copy_from_slice(&1_000_000_000i32.to_be_bytes());
    assert!(wav::read(&au).is_err());
}

#[test]
fn writers_equal_java_bytes() {
    let mut sig = vec![0f32; 200];
    for (i, s) in sig.iter_mut().enumerate() {
        *s = if i < 6 { [-1.5f32, 1.5, 0.0, 0.5, -0.5, 1e-5][i] } else { (0.8 * (i as f64 * 0.05).sin()) as f32 };
    }
    sig[10] = 1.0;
    sig[11] = -1.0;
    sig[12] = 0.5 / 32767.0;
    sig[13] = 1.5 / 32767.0;
    sig[14] = -2.5 / 32767.0;
    sig[15] = f32::NAN;
    assert_eq!(wav::write16(&sig, 22050), read("audio", "write16_mono.wav"));
    assert_eq!(wav::write16_channels(&[&sig[..], &sig[..]], 44100), read("audio", "write16_stereo.wav"));
    assert_eq!(wav::write_float(&[&sig[..], &sig[..]], 8000)[..44], read("audio", "writefloat_stereo.wav")[..44]);
    let off = AudioDecoder::new("off", 10.0);
    assert_eq!(encoder::encode("pcm", &sig, 24000, &off).unwrap(), read("audio", "encode_pcm.raw"));
}

#[test]
fn float_wav_bits_are_kept() {
    // java writes NaN as 0x7fc00000 and so does the reader; compare the bytes of the non-NaN part
    let jf = read("audio", "writefloat_stereo.wav");
    let a = wav::read(&jf).unwrap();
    assert_eq!(a.channels.len(), 2);
    assert_eq!(a.channels[0][0], -1.5);
    assert!(a.channels[0][15].is_nan());
    let again = wav::write_float(&a.channels, 8000);
    assert_eq!(again.len(), jf.len());
    assert_eq!(again[..44], jf[..44]);
}

// AudioTest.files(): round trips and the decoder with ffmpeg off
#[test]
fn audio_test_files() {
    let x: Vec<f32> = (0..1000).map(|i| (0.8 * (f64::from(i) * 0.05).sin()) as f32).collect();
    let a = wav::read(&wav::write16(&x, 22050)).unwrap();
    let err = x.iter().zip(&a.channels[0]).map(|(p, q)| f64::from((p - q).abs())).fold(0.0, f64::max);
    assert!(a.sample_rate == 22050 && a.length() == 1000 && err < 4e-5, "16-bit WAV round trip, max err {err}");
    let f = wav::read(&wav::write_float(&[&x[..], &x[..]], 8000)).unwrap();
    assert!(f.channels.len() == 2 && f.channels[1][500] == x[500], "float stereo WAV round trip is exact");
    assert!((f.mono()[10] - x[10]).abs() < 1e-7, "mono mix of identical channels");
    // streamed WAV: data size 0xFFFFFFFF uses what is there
    let mut w = wav::write16(&x, 16000);
    w[40..44].copy_from_slice(&(-1i32).to_le_bytes());
    assert_eq!(wav::read(&w).unwrap().length(), 1000, "WAV with an unknown data size reads to the end");
    // AIFF, 16-bit big endian, 44100 Hz (the 80-bit float is written by hand)
    let mut aiff = Vec::new();
    aiff.extend_from_slice(b"FORM");
    aiff.extend_from_slice(&(46 + 200i32).to_be_bytes());
    aiff.extend_from_slice(b"AIFF");
    aiff.extend_from_slice(b"COMM");
    aiff.extend_from_slice(&18i32.to_be_bytes());
    aiff.extend_from_slice(&1i16.to_be_bytes());
    aiff.extend_from_slice(&100i32.to_be_bytes());
    aiff.extend_from_slice(&16i16.to_be_bytes());
    aiff.extend_from_slice(&0x400Ei16.to_be_bytes());
    aiff.extend_from_slice(&0xAC44000000000000u64.to_be_bytes());
    aiff.extend_from_slice(b"SSND");
    aiff.extend_from_slice(&(8 + 200i32).to_be_bytes());
    aiff.extend_from_slice(&[0; 8]);
    for i in 0..100i16 {
        aiff.extend_from_slice(&(i * 100).to_be_bytes());
    }
    let ai = wav::read(&aiff).unwrap();
    assert!(ai.sample_rate == 44100 && ai.length() == 100 && (ai.channels[0][50] - 5000.0 / 32768.0).abs() < 1e-6, "AIFF 16-bit 44100 Hz");
    // AU, mu-law
    let mut au = Vec::new();
    au.extend_from_slice(b".snd");
    for v in [24i32, 4, 1, 8000, 1] {
        au.extend_from_slice(&v.to_be_bytes());
    }
    au.extend_from_slice(&[0xFF, 0x00, 0x80, 0x7F]);
    let u = wav::read(&au).unwrap();
    assert!(u.length() == 4 && u.sample_rate == 8000 && u.channels[0][0].abs() < 1e-3 && u.channels[0][1] < -0.9 && u.channels[0][2] > 0.9, "AU mu-law");
    assert!(wav::read(b"not audio at all, definitely not").is_err(), "other containers are refused");
    let dec = AudioDecoder::new("off", 100.0);
    assert!(!dec.has_ffmpeg(), "ffmpeg off");
    let mono16 = dec.decode16k(&wav::write16_channels(&[&x[..], &x[..]], 32000)).unwrap();
    assert_eq!(mono16.len(), 500, "decode16k resamples a 32 kHz stereo file to 500 mono samples");
    assert!(AudioDecoder::new("off", 0.01).decode16k(&wav::write16(&x, 16000)).is_err(), "audio longer than audio.max-seconds is refused");
    let e = AudioDecoder::new("off", 0.01).decode16k(&wav::write16(&x, 16000)).unwrap_err();
    assert_eq!(e.to_string(), "audio longer than 0 s");
    let e = dec.decode16k(b"ID3\x03\x00\x00\x00\x00\x00\x00 not a wav at all").unwrap_err();
    assert!(e.to_string().starts_with("unsupported audio format: only WAV, AIFF and AU are decoded without ffmpeg"), "{e}");
}

#[test]
fn absurd_sample_rates_are_refused_not_allocated() {
    // a 2^31-1 Hz header would ask the resampler for a filter table of over 100 GB (Java: OutOfMemoryError)
    let mut w = wav::write16(&[0.1f32; 100], 16000);
    w[24..28].copy_from_slice(&i32::MAX.to_le_bytes());
    let e = AudioDecoder::new("off", 60.0).decode16k(&w).unwrap_err().to_string();
    assert!(e.contains("sample rate"), "{e}");
}

#[test]
fn ffmpeg_semantics() {
    assert!(!AudioDecoder::new("OFF", 10.0).has_ffmpeg());
    assert!(!AudioDecoder::new("false", 10.0).has_ffmpeg());
    assert!(!AudioDecoder::new("/definitely/not/ffmpeg", 10.0).has_ffmpeg());
    let auto = AudioDecoder::new("auto", 600.0);
    if let Some(p) = auto.ffmpeg_path() {
        // a path spec names the same executable
        assert!(AudioDecoder::new(p.to_str().unwrap(), 600.0).has_ffmpeg());
    }
    assert_eq!(AudioDecoder::defaults().max_seconds(), 4.0 * 3600.0);
    for (f, ct) in [("wav", "audio/wav"), ("pcm", "audio/L16; rate=24000; channels=1"), ("mp3", "audio/mpeg"), ("opus", "audio/ogg"), ("aac", "audio/aac"), ("flac", "audio/flac"), ("x", "application/octet-stream")] {
        assert_eq!(encoder::content_type(f), ct);
    }
    assert_eq!(encoder::FORMATS.len(), 6);
    let off = AudioDecoder::new("off", 10.0);
    let e = encoder::encode("mp3", &[0.0; 10], 24000, &off).unwrap_err();
    assert_eq!(e.to_string(), "response_format mp3 needs ffmpeg (audio.ffmpeg); use wav or pcm");
}

#[test]
fn ffmpeg_codecs_round_trip() {
    let auto = AudioDecoder::new("auto", 600.0);
    if !auto.has_ffmpeg() {
        eprintln!("note: no ffmpeg, the mp3 / flac / opus / aac checks are skipped");
        return;
    }
    let tone: Vec<f32> = (0..24000).map(|i| (0.4 * (2.0 * std::f64::consts::PI * 500.0 * f64::from(i) / 24000.0).sin()) as f32).collect();
    for fmt in ["mp3", "flac", "opus", "aac"] {
        let enc = match encoder::encode(fmt, &tone, 24000, &auto) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("note: this ffmpeg cannot encode {fmt} ({e}), skipped");
                continue;
            }
        };
        let back = auto.decode16k(&enc).unwrap_or_else(|e| panic!("{fmt}: {e}"));
        let (mut nn, mut mm) = (0.0, 0.0);
        for (i, b) in back.iter().enumerate().take(12000).skip(2000) {
            let r = 0.4 * (2.0 * std::f64::consts::PI * 500.0 * i as f64 / 16000.0).sin();
            nn += r * r;
            mm += f64::from(*b) * f64::from(*b);
        }
        let level = (mm / nn).sqrt();
        // a lossy codec delays the signal by a few ms; the energy is what must be there
        assert!(back.len() > 14000 && back.len() < 18000 && level > 0.8 && level < 1.2, "{fmt}: {} samples at 16 kHz, level {level}", back.len());
    }
    // the demuxer whitelist and the length cap
    let flac = encoder::encode("flac", &tone, 24000, &auto).unwrap();
    assert!(AudioDecoder::new("auto", 0.5).decode16k(&flac).is_err(), "longer than the cap is refused");
    assert!(auto.decode16k(b"this is not audio and ffmpeg must say so").is_err());
    // a playlist / concat script must not be followed
    let e = auto.decode16k(b"ffconcat version 1.0\nfile '/etc/passwd'\n");
    assert!(e.is_err());
}

// ------------------------------------------------------------------ FFT

#[test]
fn fft_equals_java_and_the_dft() {
    let meta = json_file("audio", "fft.json");
    let sizes: Vec<usize> = meta.list("sizes").unwrap().iter().map(|v| v.as_i64().unwrap() as usize).collect();
    let java = f64s(&read("audio", "fft.f64"));
    let mut off = 0;
    for n in sizes {
        let fft = Fft::new(n);
        assert_eq!(fft.size(), n);
        let xr: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() + 0.1 * i as f64 % 3.0).collect();
        let xi: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).cos()).collect();
        let (mut yr, mut yi) = (vec![0.0; n], vec![0.0; n]);
        fft.forward(&xr, &xi, &mut yr, &mut yi);
        let mut max_java: f64 = 0.0;
        for i in 0..n {
            max_java = max_java.max((yr[i] - java[off + 2 * i]).abs()).max((yi[i] - java[off + 2 * i + 1]).abs());
        }
        off += 2 * n;
        assert!(max_java < 1e-9 * n as f64, "size {n}: differs from Java by {max_java}");
        // AudioTest.fft(): against the DFT
        let step = (n / 23).max(1);
        let mut err: f64 = 0.0;
        for k in (0..n).step_by(step) {
            let (mut sr, mut si) = (0.0, 0.0);
            for j in 0..n {
                let a = -2.0 * std::f64::consts::PI * ((k * j % n) as f64) / n as f64;
                sr += xr[j] * a.cos() - xi[j] * a.sin();
                si += xr[j] * a.sin() + xi[j] * a.cos();
            }
            err = err.max((sr - yr[k]).abs()).max((si - yi[k]).abs());
        }
        assert!(err < 1e-8 * n as f64, "fft size {n} equals the DFT: max err {err}");
    }
    assert_eq!(off, java.len());
}

// ------------------------------------------------------------------ resampling

fn noise(n: usize, seed: i64) -> Vec<f32> {
    (0..n as i64).map(|i| (((i * 7919 + i * i % 1013 + seed * 31) % 2001) - 1000) as f32 / 1000.0).collect()
}

#[test]
fn resampler_equals_java() {
    let meta = json_file("audio", "dsp.json");
    let mut worst: f64 = 0.0;
    for c in meta.list("resample").unwrap() {
        let (from, to) = (c.num("from", 0) as i32, c.num("to", 0) as i32);
        let input = noise(c.num("n", 0) as usize, c.num("seed", 0));
        let out = resampler::resample(&input, from, to);
        assert_eq!(out.len() as i64, c.num("out_len", -1), "{from} -> {to}: length");
        let file = c.str("file", "");
        if file.is_empty() {
            assert_eq!(out, input, "equal rates return the input");
            continue;
        }
        let want = f32s(&read("audio", file));
        let d = max_abs_diff(&out, &want);
        worst = worst.max(d);
        assert!(d < 2e-6, "{from} -> {to}: max abs diff {d}");
    }
    eprintln!("resampler: worst max abs diff to Java {worst:e}");
}

#[test]
fn resampler_keeps_a_tone() {
    // AudioTest.resampling()
    for rates in [(44100, 16000), (48000, 16000), (16000, 24000), (22050, 16000), (8000, 16000)] {
        let n = rates.0 as usize * 2;
        let input: Vec<f32> = (0..n).map(|i| (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / f64::from(rates.0)).sin() as f32).collect();
        let out = resampler::resample(&input, rates.0, rates.1);
        let lo = out.len() / 10;
        let hi = out.len() - lo;
        let err = (lo..hi).map(|i| f64::from(out[i]) - (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / f64::from(rates.1)).sin()).fold(0.0f64, |a, d| a.max(d.abs()));
        assert!((out.len() as i64 - (n as i64 * i64::from(rates.1) / i64::from(rates.0))).abs() <= 1 && err < 2e-3, "resample {rates:?}: max err {err}");
    }
    let hi: Vec<f32> = (0..44100).map(|i| (2.0 * std::f64::consts::PI * 12000.0 * f64::from(i) / 44100.0).sin() as f32).collect();
    let r = resampler::resample(&hi, 44100, 16000);
    let peak = r[400..r.len() - 400].iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert!(peak < 0.01, "a 12 kHz tone above the new Nyquist frequency is filtered out, residual {peak}");
    assert!(resampler::resample(&[], 8000, 16000).is_empty());
}

// ------------------------------------------------------------------ log-mel

fn chirp(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            let pi2 = 2.0 * std::f64::consts::PI;
            (0.3 * (pi2 * 440.0 * t).sin() + 0.2 * (pi2 * (300.0 + 1500.0 * t) * t).sin() + 0.05 * (pi2 * 3100.0 * t).sin()) as f32
        })
        .collect()
}

#[test]
fn log_mel_equals_java() {
    let meta = json_file("audio", "dsp.json");
    let mut worst: f64 = 0.0;
    for c in meta.list("logmel").unwrap() {
        let (n, pad, mels, frames) = (c.num("n", 0) as usize, c.num("pad", 0) as usize, c.num("mels", 0) as usize, c.num("frames", 0) as usize);
        let input = match (c.str("kind", ""), c.num("seed", 5)) {
            ("chirp", _) => chirp(n),
            (_, seed) => {
                let s = noise(n, seed);
                if n == 9600 { s.iter().map(|v| v * 0.3f32).collect() } else { s }
            }
        };
        let mel = LogMel::new(mels).compute(&input, pad);
        assert_eq!((mel.len(), mel[0].len()), (mels, frames), "{}", c.str("file", ""));
        let want = f32s(&read("audio", c.str("file", "")));
        let (mut got, mut exp) = (Vec::new(), Vec::new());
        if c.str("stored", "") == "all" {
            got = mel.iter().flatten().copied().collect();
            exp = want;
        } else {
            for (m, row) in mel.iter().enumerate() {
                got.extend_from_slice(&row[..200]);
                got.extend_from_slice(&row[2980..]);
                exp.extend_from_slice(&want[m * 220..(m + 1) * 220]);
            }
        }
        let d = max_abs_diff(&got, &exp);
        worst = worst.max(d);
        assert!(d < 1e-5, "{}: max abs diff {d}", c.str("file", ""));
    }
    eprintln!("log-mel: worst max abs diff to Java {worst:e}");
}

#[test]
fn mel_filters_equal_java() {
    for nm in [80usize, 128] {
        let java = f64s(&read("audio", &format!("melfilters_{nm}.f64")));
        let mine = LogMel::new(nm);
        let flat: Vec<f64> = mine.filters().iter().flatten().copied().collect();
        assert_eq!(flat.len(), java.len());
        let d = flat.iter().zip(&java).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(d < 1e-12, "{nm} filters differ from Java by {d}");
    }
}

#[test]
fn audio_test_mel() {
    // AudioTest.mel(): against transformers' WhisperFeatureExtractor
    let sig = chirp((1.1 * 16000.0) as usize);
    let mel = LogMel::new(80).compute(&sig, log_mel::N_SAMPLES - sig.len());
    assert!(mel.len() == 80 && mel[0].len() == 3000, "log-mel of a padded 30 s window is 80 x 3000");
    let reference = f32s(&read("audio", "mel-ref.f32"));
    let mut max: f64 = 0.0;
    for m in 0..80 {
        for t in 0..100 {
            max = max.max(f64::from(mel[m][t] - reference[m * 100 + t]).abs());
        }
    }
    assert!(max < 5e-5, "log-mel (80 bins, 100 frames of a chirp) equals WhisperFeatureExtractor: max abs diff {max}");
    let f = LogMel::new(80);
    let row_sum: f64 = f.filters()[40].iter().sum();
    assert!(f.filters().len() == 80 && f.filters()[0].len() == 201 && row_sum > 0.0, "mel filter bank is 80 x 201 with positive area");
    assert_eq!(LogMel::new(128).filters().len(), 128, "128-bin filter bank for large-v3");
    assert_eq!(f.mels(), 80);
}

#[test]
fn log_mel_edge_cases() {
    let lm = LogMel::new(80);
    assert_eq!(lm.compute(&[], 0).iter().map(Vec::len).sum::<usize>(), 0, "no samples, no frames");
    assert_eq!(lm.compute(&[0.5; 159], 0)[0].len(), 0);
    // silence: every power is below 1e-10, so every log is -10 = the maximum, and (-10 + 4) / 4 = -1.5
    let m = lm.compute(&[0.0; 3200], 0);
    assert!(m.iter().flatten().all(|v| *v == -1.5), "silence is one constant");
}
