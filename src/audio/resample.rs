//! Pure-Rust audio helpers: channel mixdown, RMS metering, silence trimming
//! and high-quality resampling to 16 kHz mono via rubato.

use anyhow::{anyhow, Context, Result};
use rubato::{FftFixedInOut, Resampler};

pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Mix interleaved multi-channel samples down to mono by averaging channels.
pub fn mixdown(interleaved: &[f32], channels: u16) -> Vec<f32> {
    let ch = channels.max(1) as usize;
    if ch == 1 {
        return interleaved.to_vec();
    }
    interleaved
        .chunks_exact(ch)
        .map(|frame| frame.iter().sum::<f32>() / ch as f32)
        .collect()
}

/// Resample mono f32 PCM from `in_rate` to 16 kHz using `FftFixedInOut`.
pub fn resample_mono_to_16k(input: &[f32], in_rate: u32) -> Result<Vec<f32>> {
    if in_rate == 0 {
        return Err(anyhow!("invalid input sample rate 0"));
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }
    if in_rate == TARGET_SAMPLE_RATE {
        return Ok(input.to_vec());
    }

    let chunk = 1024usize;
    let mut resampler = FftFixedInOut::<f32>::new(
        in_rate as usize,
        TARGET_SAMPLE_RATE as usize,
        chunk,
        1,
    )
    .map_err(|e| anyhow!("resampler init failed: {e}"))?;

    let expected_out = ((input.len() as u64 * TARGET_SAMPLE_RATE as u64) / in_rate as u64) as usize;
    let mut output: Vec<f32> = Vec::with_capacity(expected_out + 64);
    let mut pos = 0usize;
    let mut pending: Vec<Vec<f32>>;

    while pos < input.len() {
        let need = resampler.input_frames_next();
        let take = (input.len() - pos).min(need);
        let mut block = vec![0f32; need];
        block[..take].copy_from_slice(&input[pos..pos + take]);
        pos += take;
        pending = vec![block];
        let out = resampler
            .process(&pending, None)
            .context("rubato process failed")?;
        output.extend_from_slice(&out[0]);
        if take < need {
            break;
        }
    }

    // FftFixedInOut produces output proportional to padded input; trim to the
    // exact duration so sentence timestamps stay aligned.
    if output.len() > expected_out {
        output.truncate(expected_out);
    }
    Ok(output)
}

/// Resample interleaved multi-channel audio to 16 kHz mono.
pub fn resample_to_16k_mono(interleaved: &[f32], in_rate: u32, channels: u16) -> Result<Vec<f32>> {
    let mono = mixdown(interleaved, channels);
    resample_mono_to_16k(&mono, in_rate)
}

/// RMS in dBFS of a sample window. Returns -90 dB for silence/empty.
pub fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -90.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if rms <= 1e-9 {
        -90.0
    } else {
        (20.0 * rms.log10()).clamp(-90.0, 0.0) as f32
    }
}

/// Trim leading/trailing silence at `threshold_db`, keeping `pad_ms` of padding
/// on both ends. Never introduces silence and returns the original audio when
/// no frame crosses the threshold.
pub fn trim_silence(samples: &[f32], sample_rate: u32, threshold_db: f32, pad_ms: u32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let frame = ((sample_rate as usize * 20) / 1000).max(1); // 20 ms frames
    let frames = samples.len() / frame;
    if frames == 0 {
        return samples.to_vec();
    }
    let mut first = None;
    let mut last = None;
    for i in 0..frames {
        let slice = &samples[i * frame..(i + 1) * frame];
        if rms_db(slice) >= threshold_db {
            if first.is_none() {
                first = Some(i);
            }
            last = Some(i);
        }
    }
    let (Some(f), Some(l)) = (first, last) else {
        return samples.to_vec();
    };
    let pad = (sample_rate as usize * pad_ms as usize) / 1000;
    let start = (f * frame).saturating_sub(pad);
    let end = ((l + 1) * frame + pad).min(samples.len());
    samples[start..end].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine(freq: f32, rate: u32, secs: f32, amp: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n)
            .map(|i| amp * (2.0 * PI * freq * i as f32 / rate as f32).sin())
            .collect()
    }

    fn estimate_freq(samples: &[f32], rate: f32) -> f32 {
        // zero crossings over the middle portion
        let start = samples.len() / 4;
        let end = samples.len() * 3 / 4;
        let mut crossings = 0;
        for w in samples[start..end].windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        let secs = (end - start) as f32 / rate;
        crossings as f32 / secs
    }

    #[test]
    fn resample_44100_to_16000_preserves_duration_and_frequency() {
        let input = sine(440.0, 44_100, 2.0, 0.5);
        let out = resample_mono_to_16k(&input, 44_100).unwrap();
        assert!((out.len() as i64 - 32_000).abs() <= 2, "len={}", out.len());
        let f = estimate_freq(&out, 16_000.0);
        assert!((f - 440.0).abs() < 8.0, "freq={f}");
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn resample_48000_stereo_to_16k_mono() {
        let mono = sine(1000.0, 48_000, 1.0, 0.4);
        let mut stereo = Vec::with_capacity(mono.len() * 2);
        for s in mono {
            stereo.push(s);
            stereo.push(s);
        }
        let out = resample_to_16k_mono(&stereo, 48_000, 2).unwrap();
        assert!((out.len() as i64 - 16_000).abs() <= 2);
        let f = estimate_freq(&out, 16_000.0);
        assert!((f - 1000.0).abs() < 10.0, "freq={f}");
    }

    #[test]
    fn resample_16k_is_noop() {
        let input = sine(300.0, 16_000, 0.5, 0.5);
        assert_eq!(resample_mono_to_16k(&input, 16_000).unwrap(), input);
    }

    #[test]
    fn mixdown_averages_channels() {
        let inter = [1.0, 0.0, 0.5, 0.5, -1.0, 1.0];
        assert_eq!(mixdown(&inter, 2), vec![0.5, 0.5, 0.0]);
    }

    #[test]
    fn rms_db_bounds() {
        assert_eq!(rms_db(&[]), -90.0);
        assert_eq!(rms_db(&[0.0; 100]), -90.0);
        let full = rms_db(&sine(440.0, 16_000, 0.2, 1.0));
        assert!(full > -4.0 && full <= 0.0);
    }

    #[test]
    fn trim_silence_keeps_padding_and_speech() {
        let rate = 16_000;
        let mut audio = vec![0f32; rate as usize]; // 1s silence
        audio.extend(sine(300.0, rate, 1.0, 0.5)); // 1s speech
        audio.extend(vec![0f32; rate as usize]); // 1s silence
        let trimmed = trim_silence(&audio, rate, -40.0, 200);
        // expected ~1s speech + 400ms pad (within one 20ms frame)
        assert!(trimmed.len() >= rate as usize, "len={}", trimmed.len());
        assert!(
            trimmed.len() <= rate as usize * 14 / 10 + 320,
            "len={}",
            trimmed.len()
        );
    }

    #[test]
    fn trim_silence_all_silent_returns_original() {
        let audio = vec![0f32; 1600];
        assert_eq!(trim_silence(&audio, 16_000, -40.0, 200).len(), 1600);
    }
}
