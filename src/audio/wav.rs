//! WAV read/write helpers and external file decoding via symphonia.

use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, Context, Result};

use super::resample::{resample_to_16k_mono, trim_silence, TARGET_SAMPLE_RATE};

/// Write mono f32 samples (already 16 kHz) as 16-bit PCM WAV atomically.
pub fn write_wav_16k(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let tmp = path.with_extension("wav.tmp");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut writer = hound::WavWriter::create(&tmp, spec).context("create wav writer")?;
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            writer.write_sample(v)?;
        }
        writer.finalize()?;
    }
    // Flush file contents to disk before atomic rename.
    if let Ok(f) = File::open(&tmp) {
        let _ = f.sync_all();
    }
    std::fs::rename(&tmp, path).with_context(|| format!("rename wav to {}", path.display()))?;
    Ok(())
}

/// Read a PCM WAV file into mono f32 samples at its native rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, _) => reader
            .samples::<f32>()
            .collect::<Result<Vec<_>, _>>()
            .context("read float wav")?,
        (hound::SampleFormat::Int, bits) => {
            let max = (1i64 << (bits.min(32) - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<Vec<_>, _>>()
                .context("read int wav")?
        }
    };
    let mono = super::resample::mixdown(&raw, ch as u16);
    Ok((mono, spec.sample_rate))
}

/// Decode an audio file of any supported format (WAV/MP3/FLAC/M4A/OGG) to
/// mono f32 samples resampled to 16 kHz.
pub fn decode_file_to_16k_mono(path: &Path) -> Result<Vec<f32>> {
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    // Fast path for standard WAV files via hound.
    if path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("wav"))
        .unwrap_or(false)
    {
        if let Ok((mono, rate)) = read_wav_mono(path) {
            let out = resample_to_16k_mono(&mono, rate, 1)?;
            return Ok(out);
        }
    }

    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("symphonia probe failed")?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow!("no audio track in {}", path.display()))?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("create decoder")?;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut channels: u16 = track
        .codec_params
        .channels
        .map(|c| c.count() as u16)
        .unwrap_or(1);
    let mut sample_rate: u32 = track.codec_params.sample_rate.unwrap_or(16_000);

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(anyhow!("decode packet: {e}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                use symphonia::core::audio::{AudioBufferRef, Signal};
                let spec = *decoded.spec();
                channels = spec.channels.count() as u16;
                sample_rate = spec.rate;
                let frames = decoded.frames();
                match decoded {
                    AudioBufferRef::F32(buf) => {
                        for i in 0..frames {
                            for ch in 0..spec.channels.count() {
                                interleaved.push(buf.chan(ch)[i]);
                            }
                        }
                    }
                    AudioBufferRef::F64(buf) => {
                        for i in 0..frames {
                            for ch in 0..spec.channels.count() {
                                interleaved.push(buf.chan(ch)[i] as f32);
                            }
                        }
                    }
                    AudioBufferRef::S16(buf) => {
                        for i in 0..frames {
                            for ch in 0..spec.channels.count() {
                                interleaved.push(buf.chan(ch)[i] as f32 / 32768.0);
                            }
                        }
                    }
                    AudioBufferRef::S32(buf) => {
                        for i in 0..frames {
                            for ch in 0..spec.channels.count() {
                                interleaved.push(buf.chan(ch)[i] as f32 / 2147483648.0);
                            }
                        }
                    }
                    AudioBufferRef::U8(buf) => {
                        for i in 0..frames {
                            for ch in 0..spec.channels.count() {
                                interleaved.push((buf.chan(ch)[i] as f32 - 128.0) / 128.0);
                            }
                        }
                    }
                    other => {
                        // convert via Symphonia's sample conversion is complex; handle common formats above
                        return Err(anyhow!("unsupported decoded sample format: {:?}", other.spec()));
                    }
                }
            }
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(anyhow!("decode failed: {e}")),
        }
    }

    if interleaved.is_empty() {
        return Err(anyhow!("decoded audio is empty"));
    }
    let mono = super::resample::mixdown(&interleaved, channels);
    resample_to_16k_mono(&mono, sample_rate, 1)
}

/// Save captured 16k mono audio; applies light silence trimming with 200 ms padding.
pub fn save_capture(path: &Path, samples_16k: &[f32]) -> Result<()> {
    let trimmed = trim_silence(samples_16k, TARGET_SAMPLE_RATE, -45.0, 200);
    write_wav_16k(path, &trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::resample::rms_db;
    use std::f32::consts::PI;

    #[test]
    fn write_and_read_wav_roundtrip_16k_mono_16bit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.wav");
        let samples: Vec<f32> = (0..16_000)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        write_wav_16k(&path, &samples).unwrap();

        // verify spec using hound directly
        let reader = hound::WavReader::open(&path).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 16);
        assert_eq!(reader.len(), 16_000);

        let (mono, rate) = read_wav_mono(&path).unwrap();
        assert_eq!(rate, 16_000);
        assert!((mono.len() as i64 - 16_000).abs() <= 1);
        assert!(rms_db(&mono) > -12.0);
        assert!(!path.with_extension("wav.tmp").exists());
    }

    #[test]
    fn decode_wav_file_to_16k_mono_resamples() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("in44.wav");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for i in 0..44_100 {
            let v = (0.4 * (2.0 * PI * 500.0 * i as f32 / 44_100.0).sin() * 32767.0) as i16;
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        let out = decode_file_to_16k_mono(&path).unwrap();
        assert!((out.len() as i64 - 16_000).abs() <= 2);
    }

    #[test]
    fn write_five_second_wav_meets_spec_no_clipping() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("five.wav");
        let samples: Vec<f32> = (0..80_000)
            .map(|i| 0.6 * (2.0 * PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        write_wav_16k(&path, &samples).unwrap();
        let reader = hound::WavReader::open(&path).unwrap();
        let spec = reader.spec();
        assert_eq!((spec.sample_rate, spec.channels, spec.bits_per_sample), (16_000, 1, 16));
        let max = reader
            .into_samples::<i16>()
            .map(|s| s.unwrap().unsigned_abs())
            .max()
            .unwrap();
        assert!(max < 32767, "clipping detected: {max}");
    }
}
