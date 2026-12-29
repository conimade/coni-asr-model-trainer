//! Microphone capture via cpal, real-time RMS metering, and resampling to
//! 16 kHz / Mono / 16-bit PCM WAV output.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, StreamConfig};

use super::resample::{mixdown, resample_mono_to_16k, rms_db, trim_silence, TARGET_SAMPLE_RATE};
use super::wav::write_wav_16k;

/// List names of available input devices (best effort).
pub fn list_input_devices() -> Result<Vec<String>> {
    let host = cpal::default_host();
    let mut names = Vec::new();
    if let Ok(devices) = host.input_devices() {
        for d in devices {
            if let Ok(name) = d.name() {
                names.push(name);
            }
        }
    }
    Ok(names)
}

/// Captured audio resampled to 16 kHz mono, ready to save or run through VAD.
#[derive(Debug, Clone)]
pub struct CapturedAudio {
    pub samples_16k: Vec<f32>,
    pub duration_ms: u64,
}

impl CapturedAudio {
    /// Save as standard 16 kHz / mono / 16-bit PCM WAV (atomic write).
    pub fn save_wav(&self, path: &Path) -> Result<()> {
        write_wav_16k(path, &self.samples_16k)
    }
}

/// Active microphone recording. Dropping without `stop` still stops the thread.
pub struct Recorder {
    stop: Arc<AtomicBool>,
    rms_bits: Arc<AtomicU32>,
    frames: Arc<AtomicU64>,
    sample_rate: u32,
    started: Instant,
    join: Option<JoinHandle<Result<RawCapture>>>,
}

struct RawCapture {
    samples: Vec<f32>,
    in_rate: u32,
}

impl Recorder {
    /// Open the default input device and begin recording on a dedicated thread.
    pub fn start() -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let rms_bits = Arc::new(AtomicU32::new((-90.0f32).to_bits()));
        let frames = Arc::new(AtomicU64::new(0));
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(u32, u16), String>>();

        let stop_t = stop.clone();
        let rms_t = rms_bits.clone();
        let frames_t = frames.clone();

        let join = thread::Builder::new()
            .name("sv-capture".into())
            .spawn(move || -> Result<RawCapture> {
                let host = cpal::default_host();
                let device = host
                    .default_input_device()
                    .ok_or_else(|| anyhow!("未检测到默认麦克风输入设备"))?;
                let supported = device
                    .default_input_config()
                    .context("读取默认输入设备配置失败")?;
                let sample_format = supported.sample_format();
                let config: StreamConfig = supported.into();
                let in_rate = config.sample_rate.0;
                let channels = config.channels;
                let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));

                let err_fn = |err| eprintln!("[audio] input stream error: {err}");

                let stream = match sample_format {
                    SampleFormat::F32 => {
                        let buf = buffer.clone();
                        let rms = rms_t.clone();
                        let fr = frames_t.clone();
                        device.build_input_stream(
                            &config,
                            move |data: &[f32], _| {
                                ingest(data, channels, 1.0, &buf, &rms, &fr)
                            },
                            err_fn,
                            None,
                        )
                    }
                    SampleFormat::I16 => {
                        let buf = buffer.clone();
                        let rms = rms_t.clone();
                        let fr = frames_t.clone();
                        device.build_input_stream(
                            &config,
                            move |data: &[i16], _| {
                                let f: Vec<f32> =
                                    data.iter().map(|&s| s as f32 / 32768.0).collect();
                                ingest(&f, channels, 1.0, &buf, &rms, &fr)
                            },
                            err_fn,
                            None,
                        )
                    }
                    SampleFormat::U16 => {
                        let buf = buffer.clone();
                        let rms = rms_t.clone();
                        let fr = frames_t.clone();
                        device.build_input_stream(
                            &config,
                            move |data: &[u16], _| {
                                let f: Vec<f32> = data
                                    .iter()
                                    .map(|&s| (s as f32 - 32768.0) / 32768.0)
                                    .collect();
                                ingest(&f, channels, 1.0, &buf, &rms, &fr)
                            },
                            err_fn,
                            None,
                        )
                    }
                    SampleFormat::I32 => {
                        let buf = buffer.clone();
                        let rms = rms_t.clone();
                        let fr = frames_t.clone();
                        device.build_input_stream(
                            &config,
                            move |data: &[i32], _| {
                                let f: Vec<f32> = data
                                    .iter()
                                    .map(|&s| s as f32 / 2147483648.0)
                                    .collect();
                                ingest(&f, channels, 1.0, &buf, &rms, &fr)
                            },
                            err_fn,
                            None,
                        )
                    }
                    other => {
                        let msg = format!("不支持的输入采样格式: {other:?}");
                        let _ = ready_tx.send(Err(msg.clone()));
                        return Err(anyhow!(msg));
                    }
                };

                let stream = match stream {
                    Ok(s) => s,
                    Err(e) => {
                        let msg = format!("无法打开麦克风输入流: {e}");
                        let _ = ready_tx.send(Err(msg.clone()));
                        return Err(anyhow!(msg));
                    }
                };
                if let Err(e) = stream.play() {
                    let msg = format!("启动麦克风失败: {e}");
                    let _ = ready_tx.send(Err(msg.clone()));
                    return Err(anyhow!(msg));
                }
                let _ = ready_tx.send(Ok((in_rate, channels)));

                while !stop_t.load(Ordering::SeqCst) {
                    thread::sleep(Duration::from_millis(10));
                }
                drop(stream);
                let samples = buffer.lock().unwrap().clone();
                Ok(RawCapture { samples, in_rate })
            })
            .context("spawn capture thread")?;

        let (sample_rate, _channels) = match ready_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(info)) => info,
            Ok(Err(msg)) => {
                let _ = join.join();
                return Err(anyhow!(msg));
            }
            Err(_) => {
                stop.store(true, Ordering::SeqCst);
                let _ = join.join();
                return Err(anyhow!("打开麦克风超时"));
            }
        };

        Ok(Self {
            stop,
            rms_bits,
            frames,
            sample_rate,
            started: Instant::now(),
            join: Some(join),
        })
    }

    /// Current smoothed input level in dBFS (-90..=0).
    pub fn rms_db(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    pub fn captured_frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    pub fn native_sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Stop recording and return 16 kHz mono audio with leading/trailing silence trimmed.
    pub fn stop(mut self) -> Result<CapturedAudio> {
        self.stop.store(true, Ordering::SeqCst);
        let raw = self
            .join
            .take()
            .ok_or_else(|| anyhow!("recorder already stopped"))?
            .join()
            .map_err(|_| anyhow!("capture thread panicked"))??;
        let resampled = resample_mono_to_16k(&raw.samples, raw.in_rate)?;
        let trimmed = trim_silence(&resampled, TARGET_SAMPLE_RATE, -45.0, 200);
        let duration_ms = trimmed.len() as u64 * 1000 / TARGET_SAMPLE_RATE as u64;
        Ok(CapturedAudio {
            samples_16k: trimmed,
            duration_ms,
        })
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Push a callback buffer into the shared mono buffer and update RMS/frame stats.
fn ingest(
    data: &[f32],
    channels: u16,
    _gain: f32,
    buffer: &Arc<Mutex<Vec<f32>>>,
    rms_bits: &Arc<AtomicU32>,
    frames: &Arc<AtomicU64>,
) {
    if data.is_empty() || channels == 0 {
        return;
    }
    let mono = mixdown(data, channels);
    frames.fetch_add(mono.len() as u64, Ordering::Relaxed);
    let db = rms_db(&mono);
    let old = f32::from_bits(rms_bits.load(Ordering::Relaxed));
    // fast attack, moderate release for a responsive level meter
    let smoothed = if db > old { old * 0.3 + db * 0.7 } else { old * 0.75 + db * 0.25 };
    rms_bits.store(smoothed.to_bits(), Ordering::Relaxed);
    if let Ok(mut buf) = buffer.lock() {
        buf.extend_from_slice(&mono);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ingest_mixes_stereo_and_updates_stats() {
        let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
        let rms = Arc::new(AtomicU32::new((-90.0f32).to_bits()));
        let frames = Arc::new(AtomicU64::new(0));
        let data = vec![0.5f32, 0.5, -0.5, -0.5, 0.25, 0.25, -0.25, -0.25];
        ingest(&data, 2, 1.0, &buffer, &rms, &frames);
        assert_eq!(frames.load(Ordering::Relaxed), 4);
        let buf = buffer.lock().unwrap();
        assert_eq!(buf.len(), 4);
        assert!((buf[0] - 0.5).abs() < 1e-6);
        assert!((buf[1] + 0.5).abs() < 1e-6);
        let db = f32::from_bits(rms.load(Ordering::Relaxed));
        assert!(db > -40.0 && db <= 0.0, "db={db}");
    }

    #[test]
    fn ingest_ignores_empty_buffers() {
        let buffer: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
        let rms = Arc::new(AtomicU32::new((-90.0f32).to_bits()));
        let frames = Arc::new(AtomicU64::new(0));
        ingest(&[], 1, 1.0, &buffer, &rms, &frames);
        assert_eq!(frames.load(Ordering::Relaxed), 0);
        assert!(buffer.lock().unwrap().is_empty());
    }

    /// Manual hardware test: `cargo test audio::capture -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn record_5_seconds_from_default_microphone() {
        let rec = Recorder::start().expect("microphone available");
        thread::sleep(Duration::from_secs(5));
        let audio = rec.stop().expect("stop ok");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mic5s.wav");
        audio.save_wav(&path).unwrap();
        let reader = hound::WavReader::open(&path).unwrap();
        let spec = reader.spec();
        assert_eq!(spec.sample_rate, 16_000);
        assert_eq!(spec.channels, 1);
        assert_eq!(spec.bits_per_sample, 16);
        assert!(reader.len() > 0);
    }
}
