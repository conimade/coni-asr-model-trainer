//! Voice activity detection and intelligent 3~12 s sentence segmentation.
//!
//! Uses Silero VAD ONNX when `silero_vad.onnx` is available through `ort`, and
//! falls back to an RMS-energy detector so the whole pipeline remains usable
//! (and testable) without the model file.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use ort::session::Session;

use super::resample::TARGET_SAMPLE_RATE;
use super::wav::write_wav_16k;

/// Silero VAD operates on fixed 512-sample windows at 16 kHz (32 ms).
pub const FRAME_SAMPLES: usize = 512;

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub speech_threshold: f32,
    pub min_silence_ms: u32,
    pub min_speech_ms: u32,
    pub ideal_clip_ms: u32,
    pub max_clip_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            speech_threshold: 0.5,
            min_silence_ms: 350,
            min_speech_ms: 1500,
            ideal_clip_ms: 3000,
            max_clip_ms: 12000,
        }
    }
}

/// A detected speech segment in sample coordinates at 16 kHz.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpeechSegment {
    pub start_sample: usize,
    pub end_sample: usize,
}

impl SpeechSegment {
    pub fn duration_samples(&self) -> usize {
        self.end_sample.saturating_sub(self.start_sample)
    }
    pub fn duration_ms(&self) -> u64 {
        self.duration_samples() as u64 * 1000 / TARGET_SAMPLE_RATE as u64
    }
}

/// A finalized clip ready to be persisted as WAV.
#[derive(Debug, Clone)]
pub struct VadClip {
    pub index: usize,
    pub segment: SpeechSegment,
    pub duration_ms: u64,
    pub samples: Vec<f32>,
}

/// Which backend produced the speech probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadBackend {
    Silero,
    EnergyFallback,
}

/// Stateful VAD engine. Holds an optional ONNX session, released on drop.
pub struct VadEngine {
    session: Option<Session>,
    pub config: VadConfig,
}

impl VadEngine {
    /// Create an engine. If `model_path` exists, Silero ONNX is loaded; otherwise
    /// the energy fallback is used.
    pub fn new(model_path: Option<&Path>, config: VadConfig) -> Result<Self> {
        let session = match model_path {
            Some(p) if p.exists() => {
                let session = Session::builder()
                    .context("ort session builder failed (is onnxruntime.dll available?)")?
                    .with_intra_threads(1)?
                    .commit_from_file(p)
                    .with_context(|| format!("failed to load VAD model {}", p.display()))?;
                Some(session)
            }
            _ => None,
        };
        Ok(Self { session, config })
    }

    pub fn backend(&self) -> VadBackend {
        if self.session.is_some() {
            VadBackend::Silero
        } else {
            VadBackend::EnergyFallback
        }
    }

    /// Compute speech probability for each 512-sample frame of 16 kHz audio.
    pub fn speech_probabilities(&mut self, samples_16k: &[f32]) -> Result<Vec<f32>> {
        if self.session.is_some() {
            self.silero_probabilities(samples_16k)
        } else {
            Ok(energy_probabilities(samples_16k))
        }
    }

    fn silero_probabilities(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let session = self.session.as_mut().unwrap();
        let frames = samples.len().div_ceil(FRAME_SAMPLES).max(1);
        let mut probs = Vec::with_capacity(frames);
        // Silero VAD v5/v6 ONNX expects an effective window of
        // 512 new samples + 64 samples of left context (= 576) at 16 kHz.
        // Feeding only 512 samples makes the model return near-zero speech
        // probabilities on clear speech.
        const CONTEXT_SAMPLES: usize = 64;
        const INPUT_SAMPLES: usize = FRAME_SAMPLES + CONTEXT_SAMPLES;
        // state shape [2, 1, 128], flattened
        let mut state = vec![0f32; 2 * 1 * 128];
        let mut context = vec![0f32; CONTEXT_SAMPLES];

        let input_names: Vec<String> = session
            .inputs
            .iter()
            .map(|i| i.name.clone())
            .collect();
        let has_sr = input_names.iter().any(|n| n == "sr");
        let state_shape = [2usize, 1, 128];

        for i in 0..frames {
            let mut frame = vec![0f32; FRAME_SAMPLES];
            let start = i * FRAME_SAMPLES;
            if start < samples.len() {
                let end = (start + FRAME_SAMPLES).min(samples.len());
                frame[..end - start].copy_from_slice(&samples[start..end]);
            }
            // Input window = [previous 64 samples context | current 512 samples].
            let mut window = Vec::with_capacity(INPUT_SAMPLES);
            window.extend_from_slice(&context);
            window.extend_from_slice(&frame);
            // Next context = the last 64 samples of this new window.
            context.copy_from_slice(&window[INPUT_SAMPLES - CONTEXT_SAMPLES..]);

            let input_tensor = ort::value::Tensor::from_array(([1usize, INPUT_SAMPLES], window))
                .context("vad input tensor")?;
            let state_tensor =
                ort::value::Tensor::from_array((state_shape, state.clone()))
                    .context("vad state tensor")?;

            let outputs = if has_sr {
                // Matches the C++ reference: 1-D int64 tensor with shape [1].
                let sr = ort::value::Tensor::from_array(([1usize], vec![TARGET_SAMPLE_RATE as i64]))
                    .context("vad sr tensor")?;
                session
                    .run(ort::inputs![
                        "input" => input_tensor,
                        "state" => state_tensor,
                        "sr" => sr
                    ])
                    .context("silero vad inference failed")?
            } else {
                session
                    .run(ort::inputs!["input" => input_tensor, "state" => state_tensor])
                    .context("silero vad inference failed")?
            };

            let prob = outputs
                .get("output")
                .or_else(|| outputs.get("outputs"))
                .ok_or_else(|| anyhow!("silero vad output missing"))?
                .try_extract_tensor::<f32>()
                .context("vad output extract")?
                .1
                .first()
                .copied()
                .unwrap_or(0.0);
            probs.push(prob.clamp(0.0, 1.0));

            if let Some(next_state) = outputs.get("stateN").or_else(|| outputs.get("state_out")) {
                if let Ok((_, data)) = next_state.try_extract_tensor::<f32>() {
                    if data.len() == state.len() {
                        state.copy_from_slice(data);
                    }
                }
            }
        }
        Ok(probs)
    }

    /// Run VAD and return finalized clips (min 1.5s, max 12s) plus total effective ms.
    pub fn segment(&mut self, samples_16k: &[f32]) -> Result<(Vec<VadClip>, u64)> {
        let probs = self.speech_probabilities(samples_16k)?;
        let segments = segments_from_probs(&probs, samples_16k.len(), &self.config);
        let mut clips = Vec::with_capacity(segments.len());
        let mut total_ms = 0u64;
        for (index, seg) in segments.into_iter().enumerate() {
            let samples = samples_16k[seg.start_sample..seg.end_sample].to_vec();
            let duration_ms = seg.duration_ms();
            total_ms += duration_ms;
            clips.push(VadClip {
                index,
                segment: seg,
                duration_ms,
                samples,
            });
        }
        Ok((clips, total_ms))
    }
}

/// Energy-based fallback probabilities, one per 512-sample frame.
pub fn energy_probabilities(samples: &[f32]) -> Vec<f32> {
    let frames = samples.len().div_ceil(FRAME_SAMPLES).max(1);
    let mut probs = Vec::with_capacity(frames);
    for i in 0..frames {
        let start = i * FRAME_SAMPLES;
        if start >= samples.len() {
            probs.push(0.0);
            continue;
        }
        let end = (start + FRAME_SAMPLES).min(samples.len());
        let db = super::resample::rms_db(&samples[start..end]);
        // -55 dBFS -> 0.0, -30 dBFS -> 1.0, linear in between
        let p = ((db + 55.0) / 25.0).clamp(0.0, 1.0);
        probs.push(p);
    }
    probs
}

/// Segment speech from per-frame probabilities.
pub fn segments_from_probs(
    probs: &[f32],
    total_samples: usize,
    cfg: &VadConfig,
) -> Vec<SpeechSegment> {
    if probs.is_empty() || total_samples == 0 {
        return Vec::new();
    }
    let frame_ms = (FRAME_SAMPLES as u32 * 1000) / TARGET_SAMPLE_RATE; // 32 ms
    let gap_frames = (cfg.min_silence_ms / frame_ms).max(1) as usize;
    let min_speech_frames = (cfg.min_speech_ms / frame_ms).max(1) as usize;
    let ideal_frames = (cfg.ideal_clip_ms / frame_ms).max(1) as usize;
    let max_frames = (cfg.max_clip_ms / frame_ms).max(min_speech_frames as u32) as usize;

    // 1. collect raw speech runs
    let mut runs: Vec<(usize, usize)> = Vec::new(); // [start, end)
    let mut i = 0;
    while i < probs.len() {
        if probs[i] >= cfg.speech_threshold {
            let start = i;
            let mut last = i;
            let mut j = i + 1;
            while j < probs.len() {
                if probs[j] >= cfg.speech_threshold {
                    last = j;
                    j += 1;
                } else {
                    // count consecutive silence
                    let mut k = j;
                    while k < probs.len() && probs[k] < cfg.speech_threshold {
                        k += 1;
                    }
                    if k - j > gap_frames || k >= probs.len() {
                        break;
                    }
                    j = k;
                }
            }
            runs.push((start, last + 1));
            i = last + 1;
        } else {
            i += 1;
        }
    }

    // 2. merge runs whose gap <= min silence
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in runs {
        if let Some(last) = merged.last_mut() {
            if s - last.1 <= gap_frames {
                last.1 = e;
                continue;
            }
        }
        merged.push((s, e));
    }

    // 3. drop too-short blips
    let min_frames = min_speech_frames.min(probs.len());
    let merged: Vec<(usize, usize)> = merged
        .into_iter()
        .filter(|(s, e)| e - s >= min_frames)
        .collect();

    // 4. split long segments at the lowest-probability valley inside
    //    [start + ideal, start + max], falling back to a forced cut at max.
    let mut final_ranges: Vec<(usize, usize)> = Vec::new();
    for (s, e) in merged {
        let mut start = s;
        loop {
            let len = e - start;
            if len <= max_frames {
                final_ranges.push((start, e));
                break;
            }
            let search_start = start + ideal_frames.min(max_frames.saturating_sub(1));
            let search_end = (start + max_frames).min(e);
            // choose the frame with minimum probability (deepest pause)
            let mut best = search_start;
            let mut best_p = f32::INFINITY;
            for idx in search_start..search_end {
                if probs[idx] < best_p {
                    best_p = probs[idx];
                    best = idx;
                }
            }
            // avoid creating an unusably short tail
            let cut = best.max(start + min_frames);
            let cut = cut.min(start + max_frames);
            if cut <= start {
                final_ranges.push((start, e));
                break;
            }
            final_ranges.push((start, cut));
            start = cut;
            if e - start < min_frames {
                // absorb a tiny tail into the previous segment when it still fits
                if let Some(prev) = final_ranges.last_mut() {
                    if e - prev.0 <= max_frames {
                        prev.1 = e;
                    }
                }
                break;
            }
        }
    }

    final_ranges
        .into_iter()
        .map(|(s, e)| {
            let start_sample = s * FRAME_SAMPLES;
            let end_sample = ((e * FRAME_SAMPLES).min(total_samples)).max(start_sample);
            SpeechSegment {
                start_sample,
                end_sample,
            }
        })
        .filter(|seg| seg.end_sample > seg.start_sample)
        .collect()
}

/// Write each VAD clip as an individual 16 kHz mono WAV into `out_dir`.
pub fn export_clips_to_wavs(
    clips: &[VadClip],
    out_dir: &Path,
    prefix: &str,
) -> Result<Vec<(PathBuf, u64)>> {
    std::fs::create_dir_all(out_dir).with_context(|| format!("create {}", out_dir.display()))?;
    let mut out = Vec::with_capacity(clips.len());
    for clip in clips {
        let name = format!("{prefix}_{:04}.wav", clip.index + 1);
        let path = out_dir.join(name);
        write_wav_16k(&path, &clip.samples)?;
        out.push((path, clip.duration_ms));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn tone(secs: f32, freq: f32, amp: f32) -> Vec<f32> {
        let n = (TARGET_SAMPLE_RATE as f32 * secs) as usize;
        (0..n)
            .map(|i| amp * (2.0 * PI * freq * i as f32 / TARGET_SAMPLE_RATE as f32).sin())
            .collect()
    }

    /// 30s audio: 10s silence then 20s of speech made of 4 sentences with 500ms pauses.
    fn thirty_second_fixture() -> Vec<f32> {
        let mut audio = vec![0f32; TARGET_SAMPLE_RATE as usize * 10];
        for i in 0..4 {
            audio.extend(tone(4.625, 220.0 + i as f32 * 40.0, 0.35));
            if i < 3 {
                audio.extend(vec![0f32; TARGET_SAMPLE_RATE as usize / 2]);
            }
        }
        audio
    }

    #[test]
    fn thirty_second_fixture_segments_into_3_to_12s_and_counts_speech() {
        let audio = thirty_second_fixture();
        assert_eq!(audio.len(), TARGET_SAMPLE_RATE as usize * 30);
        let mut engine = VadEngine::new(None, VadConfig::default()).unwrap();
        assert_eq!(engine.backend(), VadBackend::EnergyFallback);
        let (clips, total_ms) = engine.segment(&audio).unwrap();
        assert_eq!(clips.len(), 4, "clips={clips:?}");
        for c in &clips {
            assert!(
                (3000..=12000).contains(&c.duration_ms),
                "clip duration {} out of 3..12s",
                c.duration_ms
            );
        }
        // 4 sentences * 4.625s = 18.5s of actual speech (the 0.5s pauses are
        // silence and must NOT be counted as effective speech); ±500 ms tolerance
        let expected = 18_500i64;
        assert!(
            (total_ms as i64 - expected).abs() <= 500,
            "total_ms={total_ms}"
        );

        let dir = tempfile::tempdir().unwrap();
        let wavs = export_clips_to_wavs(&clips, dir.path(), "clip").unwrap();
        assert_eq!(wavs.len(), 4);
        for (path, ms) in &wavs {
            assert!(path.exists());
            let reader = hound::WavReader::open(path).unwrap();
            let spec = reader.spec();
            assert_eq!((spec.sample_rate, spec.channels, spec.bits_per_sample), (16_000, 1, 16));
            let expected_samples = (*ms as usize * 16) as usize;
            assert!((reader.len() as i64 - expected_samples as i64).abs() <= 2);
        }
    }

    #[test]
    fn silences_are_filtered_and_short_blips_dropped() {
        // 0.5s blip (<1.5s min) surrounded by silence must be dropped
        let mut probs = vec![0.0f32; 200];
        for p in probs.iter_mut().skip(20).take(10) {
            *p = 0.9;
        }
        // 4s speech at frame 50..175
        for p in probs.iter_mut().skip(50).take(125) {
            *p = 0.95;
        }
        let total = 200 * FRAME_SAMPLES;
        let segs = segments_from_probs(&probs, total, &VadConfig::default());
        assert_eq!(segs.len(), 1);
        let ms = segs[0].duration_ms();
        assert!((3800..=4300).contains(&ms), "ms={ms}");
    }

    #[test]
    fn long_speech_is_split_at_pause_under_12s() {
        // 20s continuous speech with a low-prob pause around 8s
        let mut probs = vec![0.95f32; 625]; // 20s
        for p in probs.iter_mut().skip(250).take(10) {
            *p = 0.1; // pause at 8s
        }
        let total = 625 * FRAME_SAMPLES;
        let segs = segments_from_probs(&probs, total, &VadConfig::default());
        assert!(segs.len() >= 2, "segments={segs:?}");
        for s in &segs {
            assert!(s.duration_ms() <= 12_000 + 32, "duration={}", s.duration_ms());
            assert!(s.duration_ms() >= 1500, "duration={}", s.duration_ms());
        }
        // first split should be near the 8s pause
        let first = segs[0].duration_ms();
        assert!((7400..=8600).contains(&first), "first={first}");
    }

    #[test]
    fn empty_and_silent_audio_produce_no_clips() {
        let cfg = VadConfig::default();
        assert!(segments_from_probs(&[], 0, &cfg).is_empty());
        let probs = vec![0.0f32; 100];
        assert!(segments_from_probs(&probs, 100 * FRAME_SAMPLES, &cfg).is_empty());
        let mut engine = VadEngine::new(None, cfg).unwrap();
        let (clips, ms) = engine.segment(&[]).unwrap();
        assert!(clips.is_empty());
        assert_eq!(ms, 0);
    }
}
