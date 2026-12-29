//! Tokio background worker: audio capture, VAD, ONNX inference, training
//! process supervision and export orchestration.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use tokio::runtime::Runtime;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::oneshot;

use crate::audio::vad::{export_clips_to_wavs, VadConfig, VadEngine};
use crate::audio::{decode_file_to_16k_mono, Recorder};
use crate::inference::{SenseVoiceConfig, SenseVoiceEngine};
use crate::state::{AudioClipItem, ClipSource, CpuSafeTrainConfig, WizardStage};
use crate::trainer::dataset_export::export_dataset;
use crate::trainer::package::export_model_package;
use crate::trainer::process_mgr::{parse_train_line, TrainEvent, TrainingProcess};

use super::model::AppModel;
use super::shell_window::WM_APP_STATE_UPDATED;

#[derive(Debug, Clone)]
pub enum AppCommand {
    Refresh,
    StartRecord {
        text: String,
        source: ClipSource,
    },
    StopRecord,
    ImportFile(PathBuf),
    ImportDemoAudio,
    DraftPendingClips,
    PlayClip(PathBuf),
    RunAb,
    ToggleAbRecord,
    StartTraining,
    StopTraining,
    ToggleAutoSleep,
    ExportPackage {
        dir: Option<PathBuf>,
    },
    BackToStage1,
    Shutdown,
}

pub struct BackendHandle {
    tx: UnboundedSender<AppCommand>,
    runtime: Option<Runtime>,
    hwnd: Arc<AtomicIsize>,
}

impl BackendHandle {
    pub fn spawn(project_dir: PathBuf, model: Arc<Mutex<AppModel>>) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("sv-studio-worker")
            .enable_all()
            .build()?;
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let hwnd = Arc::new(AtomicIsize::new(0));
        let notify_hwnd = hwnd.clone();
        runtime.spawn(async move {
            let mut worker = Worker {
                project_dir,
                model,
                hwnd: notify_hwnd,
                recorder: None,
                vad: None,
                engine: None,
                training: None,
                training_stop: None,
                ab_recorder: None,
                recording_source: ClipSource::PromptRead,
                recording_prompt: String::new(),
            };
            worker.run(rx).await;
        });
        Ok(Self {
            tx,
            runtime: Some(runtime),
            hwnd,
        })
    }

    pub fn send(&self, cmd: AppCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn set_hwnd(&self, hwnd: isize) {
        self.hwnd.store(hwnd, Ordering::SeqCst);
    }

    pub fn shutdown(mut self) {
        let _ = self.tx.send(AppCommand::Shutdown);
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_timeout(Duration::from_millis(1500));
        }
    }
}

pub struct Worker {
    pub project_dir: PathBuf,
    pub model: Arc<Mutex<AppModel>>,
    pub hwnd: Arc<AtomicIsize>,
    recorder: Option<Recorder>,
    vad: Option<VadEngine>,
    engine: Option<SenseVoiceEngine>,
    /// Kept for legacy field compatibility; the actual supervised process lives
    /// inside the spawned training pipeline task.
    training: Option<TrainingProcess>,
    training_stop: Option<oneshot::Sender<()>>,
    ab_recorder: Option<Recorder>,
    recording_source: ClipSource,
    recording_prompt: String,
}

fn notify_hwnd(hwnd: &AtomicIsize) {
    let h = hwnd.load(Ordering::SeqCst);
    if h != 0 {
        unsafe {
            windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                h as _,
                WM_APP_STATE_UPDATED,
                0,
                0,
            );
        }
    }
}

fn update_shared(model: &Arc<Mutex<AppModel>>, hwnd: &AtomicIsize, f: impl FnOnce(&mut AppModel)) {
    {
        let mut m = model.lock().unwrap();
        f(&mut m);
    }
    notify_hwnd(hwnd);
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

fn has_checkpoint(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten().any(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("checkpoint-")
            })
        })
        .unwrap_or(false)
}

/// Async training -> INT8 export pipeline. Communicates exclusively through
/// the shared [`AppModel`] and the Python worker stdout protocol.
#[allow(clippy::too_many_arguments)]
async fn run_training_pipeline(
    project_dir: PathBuf,
    model: Arc<Mutex<AppModel>>,
    hwnd: Arc<AtomicIsize>,
    config: CpuSafeTrainConfig,
    epochs: u32,
    dataset_dir: PathBuf,
    dry_run: bool,
    demo_delay_ms: u64,
    mut stop_rx: oneshot::Receiver<()>,
) {
    let train_out = project_dir.join("train_output");
    std::fs::create_dir_all(&train_out).ok();
    let resume = has_checkpoint(&train_out);
    let threads = config.max_threads.max(1);

    let spawned = TrainingProcess::spawn_finetune(
        &project_dir,
        &dataset_dir,
        &train_out,
        &config.base_model,
        epochs,
        threads,
        resume,
        dry_run,
        demo_delay_ms,
    );
    let mut proc = match spawned {
        Ok(p) => p,
        Err(e) => {
            update_shared(&model, &hwnd, |m| {
                m.training.running = false;
                m.training.error = Some(e.to_string());
                m.error = Some(format!("无法启动训练进程: {e}"));
                m.status = "训练启动失败".into();
            });
            return;
        }
    };

    update_shared(&model, &hwnd, |m| {
        m.status = format!(
            "训练进程已启动（PID {}，{} 线程 CPU 限制{}）",
            proc.pid,
            threads,
            if dry_run { "，dry-run 模式" } else { "" }
        );
    });

    let mut last_error: Option<String> = None;
    let mut stopped = false;
    let mut done_event = false;
    loop {
        tokio::select! {
            biased;
            _ = &mut stop_rx => {
                stopped = true;
                break;
            }
            line = proc.next_line() => {
                match line {
                    Ok(Some(text)) => {
                        if let Some(ev) = parse_train_line(&text) {
                            match ev {
                                TrainEvent::Progress { epoch, total_epochs, step, total_steps, loss } => {
                                    update_shared(&model, &hwnd, |m| {
                                        m.training.epoch = epoch;
                                        m.training.total_epochs = total_epochs.max(epochs);
                                        m.training.step = step;
                                        m.training.total_steps = total_steps;
                                        m.training.loss = Some(loss);
                                        let log = format!(
                                            "Epoch {}/{}  Step {}/{}  Loss {:.4}",
                                            epoch, total_epochs, step, total_steps, loss
                                        );
                                        if m.training.log_lines.last().map(|s| s.as_str()) != Some(log.as_str()) {
                                            m.training.log_lines.push(log);
                                            if m.training.log_lines.len() > 500 {
                                                let overflow = m.training.log_lines.len() - 500;
                                                m.training.log_lines.drain(0..overflow);
                                            }
                                        }
                                        if let WizardStage::FineTuning {
                                            current_epoch,
                                            total_epochs: te,
                                            current_step,
                                            total_steps: ts,
                                            last_loss,
                                            ..
                                        } = &mut m.manifest.stage {
                                            *current_epoch = epoch;
                                            *te = total_epochs.max(epochs);
                                            *current_step = step;
                                            *ts = total_steps;
                                            *last_loss = Some(loss);
                                        }
                                        m.status = format!(
                                            "正在训练：Epoch {}/{}  Step {}/{}  Loss {:.4}",
                                            epoch, total_epochs, step, total_steps, loss
                                        );
                                    });
                                }
                                TrainEvent::Error(e) => {
                                    last_error = Some(e.clone());
                                    update_shared(&model, &hwnd, |m| {
                                        m.training.log_lines.push(format!("[ERROR] {e}"));
                                    });
                                }
                                TrainEvent::Warn(w) | TrainEvent::Info(w) => {
                                    update_shared(&model, &hwnd, |m| {
                                        m.training.log_lines.push(format!("[INFO] {w}"));
                                        if m.training.log_lines.len() > 500 {
                                            m.training.log_lines.remove(0);
                                        }
                                    });
                                }
                                TrainEvent::Done(_) => {
                                    done_event = true;
                                }
                                TrainEvent::Raw(r) if r.starts_with("[TRAIN]") || r.starts_with("[CHECKPOINT]") => {
                                    update_shared(&model, &hwnd, |m| {
                                        m.training.log_lines.push(r);
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        last_error = Some(format!("读取训练输出失败: {e}"));
                        break;
                    }
                }
            }
        }
    }

    if stopped {
        let kill_res = proc.terminate().await;
        update_shared(&model, &hwnd, |m| {
            m.training.running = false;
            m.training.paused = true;
            m.training.export_running = false;
            m.status = match kill_res {
                Ok(_) => "已安全停止训练：子进程已终止并释放内存（可从断点续训）".into(),
                Err(e) => format!("训练已停止（{}）", e),
            };
        });
        return;
    }

    let status = proc.wait().await;
    match status {
        Ok(st) if st.success() && last_error.is_none() && done_event => {}
        Ok(st) => {
            let msg = last_error.unwrap_or_else(|| format!("训练进程退出码 {:?}", st.code()));
            update_shared(&model, &hwnd, |m| {
                m.training.running = false;
                m.training.error = Some(msg.clone());
                m.error = Some(format!("训练失败: {msg}"));
                m.status = "训练失败".into();
            });
            return;
        }
        Err(e) => {
            update_shared(&model, &hwnd, |m| {
                m.training.running = false;
                m.training.error = Some(e.to_string());
                m.error = Some(format!("训练进程异常: {e}"));
            });
            return;
        }
    }

    // ---- Export phase ----
    let export_path = project_dir.join("exports").join("model_quant.onnx");
    let base_dir = sensevoice_model_dir(&project_dir);
    let tokens = base_dir.join("tokens.txt");
    let mvn = base_dir.join("am.mvn");
    update_shared(&model, &hwnd, |m| {
        m.training.export_running = true;
        m.training.paused = false;
        m.status = "训练完成，正在合并 LoRA 并导出 INT8 ONNX…".into();
    });
    let spawned = TrainingProcess::spawn_export(
        &project_dir,
        &train_out,
        &export_path,
        &config.base_model,
        if tokens.exists() { Some(tokens.as_path()) } else { None },
        if mvn.exists() { Some(mvn.as_path()) } else { None },
        threads,
        dry_run,
    );
    let mut exp = match spawned {
        Ok(p) => p,
        Err(e) => {
            update_shared(&model, &hwnd, |m| {
                m.training.running = false;
                m.training.export_running = false;
                m.training.error = Some(e.to_string());
                m.error = Some(format!("导出启动失败: {e}"));
            });
            return;
        }
    };
    let mut export_ok = false;
    let mut export_path_from_worker: Option<String> = None;
    let mut export_err: Option<String> = None;
    let mut export_stopped = false;
    loop {
        tokio::select! {
            biased;
            _ = &mut stop_rx => {
                export_stopped = true;
                break;
            }
            line = exp.next_line() => {
                match line {
                    Ok(Some(text)) => {
                        if let Some(ev) = parse_train_line(&text) {
                            match ev {
                                TrainEvent::ExportSuccess(p) => {
                                    export_ok = true;
                                    export_path_from_worker = Some(p);
                                }
                                TrainEvent::Export { path, size, md5, .. } => {
                                    export_path_from_worker = Some(path);
                                    update_shared(&model, &hwnd, |m| {
                                        m.training.log_lines.push(format!(
                                            "[EXPORT] size={} md5={}", size, md5
                                        ));
                                    });
                                }
                                TrainEvent::Error(e) => export_err = Some(e),
                                _ => {}
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(e) => {
                        export_err = Some(e.to_string());
                        break;
                    }
                }
            }
        }
    }
    if export_stopped {
        let _ = exp.terminate().await;
        update_shared(&model, &hwnd, |m| {
            m.training.running = false;
            m.training.export_running = false;
            m.training.paused = true;
            m.status = "已停止导出进程".into();
        });
        return;
    }
    let exp_status = exp.wait().await;
    let export_exe_ok = matches!(&exp_status, Ok(s) if s.success());
    let final_path = export_path_from_worker
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .unwrap_or_else(|| export_path.clone());
    if !export_ok || !export_exe_ok || !final_path.exists() || export_err.is_some() {
        let msg = export_err.unwrap_or_else(|| {
            format!(
                "导出失败（退出码 {:?}，产物存在={}）",
                exp_status.as_ref().ok().and_then(|s| s.code()),
                final_path.exists()
            )
        });
        update_shared(&model, &hwnd, |m| {
            m.training.running = false;
            m.training.export_running = false;
            m.training.error = Some(msg.clone());
            m.error = Some(format!("导出失败: {msg}"));
            m.status = "训练已完成，但 ONNX 导出失败".into();
        });
        return;
    }

    let mut sleep_after = false;
    update_shared(&model, &hwnd, |m| {
        m.training.running = false;
        m.training.export_running = false;
        m.training.export_done = true;
        m.training.error = None;
        m.error = None;
        let (ep, sp, loss) = (m.training.epoch, m.training.step, m.training.loss);
        if let WizardStage::FineTuning {
            current_epoch,
            total_epochs,
            current_step,
            total_steps,
            last_loss,
            is_completed,
        } = &mut m.manifest.stage
        {
            *current_epoch = ep.max(epochs);
            *total_epochs = (*total_epochs).max(epochs);
            *current_step = sp;
            *total_steps = m.training.total_steps;
            *last_loss = loss;
            *is_completed = true;
        }
        let _ = m.save();
        m.status = format!(
            "训练与 INT8 导出完成：{}（已解锁进入 Stage 4 AB 验收）",
            final_path.display()
        );
        sleep_after = m.manifest.train_config.auto_sleep_after_training;
    });

    if sleep_after {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("rundll32.exe")
                .args(["powrprof.dll,SetSuspendState", "0,1,0"])
                .spawn();
        }
    }
}

/// Locate SenseVoice model files inside `<project_dir>/models/sensevoice-small/`.
pub fn sensevoice_model_dir(project_dir: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("SVAS_MODEL_DIR") {
        return PathBuf::from(p);
    }
    project_dir.join("models").join("sensevoice-small")
}

/// Pick the ONNX model file among common export names.
pub fn find_onnx_model(dir: &Path, preferred: &str) -> Option<PathBuf> {
    let preferred = dir.join(preferred);
    if preferred.exists() {
        return Some(preferred);
    }
    for name in ["model_quant.onnx", "model.onnx", "model.int8.onnx", "sensevoice.onnx"] {
        let p = dir.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

impl Worker {
    /// Notify the UI thread that shared state changed.
    pub fn notify(&self) {
        let hwnd = self.hwnd.load(Ordering::SeqCst);
        if hwnd != 0 {
            unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                    hwnd as _,
                    WM_APP_STATE_UPDATED,
                    0,
                    0,
                );
            }
        }
    }

    pub fn update(&self, f: impl FnOnce(&mut AppModel)) {
        {
            let mut m = self.model.lock().unwrap();
            f(&mut m);
        }
        self.notify();
    }

    fn ensure_vad(&mut self) -> Result<&mut VadEngine> {
        if self.vad.is_none() {
            let model = self.project_dir.join("models").join("silero_vad.onnx");
            let path = if model.exists() { Some(model.as_path()) } else { None };
            let engine = VadEngine::new(path, VadConfig::default())?;
            self.vad = Some(engine);
        }
        Ok(self.vad.as_mut().unwrap())
    }

    fn ensure_engine(&mut self) -> Result<&mut SenseVoiceEngine> {
        if self.engine.is_none() {
            let dir = sensevoice_model_dir(&self.project_dir);
            let model_path = find_onnx_model(&dir, "model_quant.onnx")
                .ok_or_else(|| anyhow!("未找到 SenseVoice 模型文件（目录：{}）", dir.display()))?;
            let tokens = dir.join("tokens.txt");
            let mvn = dir.join("am.mvn");
            let cfg = SenseVoiceConfig {
                language: 0,
                text_norm: 0,
                num_threads: 2,
            };
            let engine = SenseVoiceEngine::load(&model_path, &tokens, Some(&mvn), cfg)?;
            self.engine = Some(engine);
            self.update(|m| m.inference_loaded = true);
        }
        Ok(self.engine.as_mut().unwrap())
    }

    fn unload_engine(&mut self) {
        if let Some(mut e) = self.engine.take() {
            e.unload();
            drop(e);
        }
        self.update(|m| m.inference_loaded = false);
    }

    fn wav_path(&self, rel: &str) -> PathBuf {
        self.project_dir.join(rel)
    }

    /// Persist a new clip entry (wav already on disk) and refresh counters.
    fn add_clip_record(
        &mut self,
        id_prefix: &str,
        wav_rel: &str,
        duration_ms: u64,
        text: String,
        source: ClipSource,
        is_verified: bool,
    ) -> AudioClipItem {
        let mut m = self.model.lock().unwrap();
        let id = m.manifest.next_clip_id();
        let _ = id_prefix;
        let item = AudioClipItem {
            id,
            wav_rel_path: wav_rel.to_string(),
            duration_ms,
            text,
            source,
            is_verified,
            is_discarded: false,
            created_at_ts: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };
        m.manifest.add_clip(item.clone());
        let _ = m.save();
        item
    }

    async fn handle(&mut self, cmd: AppCommand) {
        match cmd {
            AppCommand::Refresh => self.update(|m| m.status = "就绪".into()),
            AppCommand::StartRecord { text, source } => self.start_record(text, source),
            AppCommand::StopRecord => self.stop_record(),
            AppCommand::ImportFile(path) => self.import_file(path),
            AppCommand::ImportDemoAudio => self.import_demo_audio(),
            AppCommand::DraftPendingClips => self.draft_pending_clips(),
            AppCommand::PlayClip(_) => { /* handled on UI thread via PlaySoundW */ }
            AppCommand::RunAb => self.run_ab(),
            AppCommand::ToggleAbRecord => self.toggle_ab_record(),
            AppCommand::StartTraining => self.start_training(),
            AppCommand::StopTraining => self.stop_training(),
            AppCommand::ToggleAutoSleep => self.toggle_auto_sleep(),
            AppCommand::ExportPackage { dir } => self.export_package(dir),
            AppCommand::BackToStage1 => self.back_to_stage1(),
            AppCommand::Shutdown => {
                if let Some(rec) = self.recorder.take() {
                    let _ = rec.stop();
                }
                if let Some(rec) = self.ab_recorder.take() {
                    let _ = rec.stop();
                }
                if let Some(tx) = self.training_stop.take() {
                    let _ = tx.send(());
                }
                self.unload_engine();
            }
        }
    }

    fn start_record(&mut self, text: String, source: ClipSource) {
        if self.recorder.is_some() {
            // toggle: second press stops
            self.stop_record();
            return;
        }
        match Recorder::start() {
            Ok(rec) => {
                self.recorder = Some(rec);
                self.recording_source = source;
                self.recording_prompt = text.clone();
                self.update(|m| {
                    m.is_recording = true;
                    m.recording_elapsed_ms = 0;
                    m.rms_db = -90.0;
                    m.error = None;
                    m.status = match source {
                        ClipSource::FreeRecord => "正在自由录音…再按空格结束".into(),
                        _ => "正在录音…再按空格停止并保存".into(),
                    };
                });
            }
            Err(e) => {
                self.update(|m| {
                    m.is_recording = false;
                    m.error = Some(format!("无法开始录音: {e}"));
                });
            }
        }
    }

    fn stop_record(&mut self) {
        let Some(rec) = self.recorder.take() else {
            self.update(|m| m.is_recording = false);
            return;
        };
        let audio = match rec.stop() {
            Ok(a) => a,
            Err(e) => {
                self.update(|m| {
                    m.is_recording = false;
                    m.error = Some(format!("录音停止失败: {e}"));
                });
                return;
            }
        };

        let source = self.recording_source;
        let prompt = self.recording_prompt.clone();

        if audio.samples_16k.is_empty() || audio.duration_ms < 300 {
            self.update(|m| {
                m.is_recording = false;
                m.rms_db = -90.0;
                m.status = "录音过短，已忽略".into();
            });
            return;
        }

        if source == ClipSource::FreeRecord {
            match self.process_free_or_imported(&audio.samples_16k, ClipSource::FreeRecord, "free") {
                Ok((clips, ms)) => {
                    self.update(|m| {
                        m.is_recording = false;
                        m.rms_db = -90.0;
                        m.last_record_ok = None;
                        m.prompt_text = m.current_prompt().unwrap_or_default();
                        m.status = format!("自由录音完成：{} 个切片，有效人声 {:.1}s", clips, ms as f64 / 1000.0);
                    });
                }
                Err(e) => self.update(|m| {
                    m.is_recording = false;
                    m.error = Some(format!("自由录音切分失败: {e}"));
                }),
            }
            return;
        }

        // Teleprompter reading: save captured audio directly, auto-verified.
        let mut m = self.model.lock().unwrap();
        let id = m.manifest.next_clip_id();
        let rel = format!("wavs/{id}.wav");
        let path = self.project_dir.join(&rel);
        if let Err(e) = audio.save_wav(&path) {
            m.is_recording = false;
            m.error = Some(format!("保存 WAV 失败: {e}"));
            return;
        }
        let item = AudioClipItem {
            id: id.clone(),
            wav_rel_path: rel,
            duration_ms: audio.duration_ms,
            text: prompt,
            source: ClipSource::PromptRead,
            is_verified: true,
            is_discarded: false,
            created_at_ts: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };
        drop(m);
        self.add_clip_record("", &item.wav_rel_path.clone(), item.duration_ms, item.text.clone(), ClipSource::PromptRead, true);
        self.update(|m| {
            m.is_recording = false;
            m.rms_db = -90.0;
            m.last_record_ok = Some(true);
            m.next_prompt();
            m.error = None;
            m.status = format!(
                "已保存 {}（{:.1}s），累计有效人声 {}",
                id,
                item.duration_ms as f64 / 1000.0,
                m.progress_label()
            );
        });
    }

    /// Run VAD on 16k mono audio and persist each resulting clip.
    fn process_free_or_imported(
        &mut self,
        samples_16k: &[f32],
        source: ClipSource,
        _prefix: &str,
    ) -> Result<(usize, u64)> {
        let (clips, total_ms) = {
            let vad = self.ensure_vad()?;
            vad.segment(samples_16k)?
        };
        if clips.is_empty() {
            return Ok((0, 0));
        }
        let wav_dir = self.project_dir.join("wavs");
        std::fs::create_dir_all(&wav_dir).ok();
        // Assign clip ids sequentially under a single lock so every clip of this
        // batch gets a unique id (next_clip_id only sees already-committed clips).
        let mut ids = Vec::new();
        {
            let m = self.model.lock().unwrap();
            let base = m
                .manifest
                .clips
                .iter()
                .filter_map(|c| c.id.strip_prefix("clip_").and_then(|n| n.parse::<u32>().ok()))
                .max()
                .unwrap_or(0);
            for i in 1..=clips.len() as u32 {
                ids.push(format!("clip_{:04}", base + i));
            }
        }
        // Write files with those ids.
        let mut written = Vec::new();
        for (clip, id) in clips.iter().zip(ids.iter()) {
            let path = wav_dir.join(format!("{id}.wav"));
            crate::audio::write_wav_16k(&path, &clip.samples)?;
            written.push((id.clone(), format!("wavs/{id}.wav"), clip.duration_ms));
        }
        let mut m = self.model.lock().unwrap();
        for (id, rel, ms) in written {
            m.manifest.add_clip(AudioClipItem {
                id,
                wav_rel_path: rel,
                duration_ms: ms,
                text: String::new(),
                source,
                is_verified: false,
                is_discarded: false,
                created_at_ts: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
            });
        }
        let _ = m.save();
        Ok((clips.len(), total_ms))
    }

    fn import_file(&mut self, path: PathBuf) {
        self.update(|m| {
            m.import_running = true;
            m.error = None;
            m.status = format!("正在解码并切分 {} …", path.display());
        });
        let result = (|| -> Result<(usize, u64)> {
            let samples = decode_file_to_16k_mono(&path)
                .with_context(|| format!("解码音频失败: {}", path.display()))?;
            self.process_free_or_imported(&samples, ClipSource::Imported, "imp")
        })();
        match result {
            Ok((n, ms)) => self.update(|m| {
                m.import_running = false;
                if n == 0 {
                    m.status = "导入完成，但未检测到有效人声".into();
                } else {
                    m.status = format!("导入完成：{} 个切片，有效人声 {:.1}s，累计 {}", n, ms as f64 / 1000.0, m.progress_label());
                }
            }),
            Err(e) => self.update(|m| {
                m.import_running = false;
                m.error = Some(format!("导入失败: {e}"));
            }),
        }
    }

    /// Generate a synthetic 30s demo WAV (10s silence + 20s actual speech-like tone
    /// bursts) so the whole VAD pipeline can be exercised without external assets.
    fn import_demo_audio(&mut self) {
        self.update(|m| {
            m.status = "正在生成并导入演示音频…".into();
            m.error = None;
        });
        let result = (|| -> Result<(usize, u64)> {
            let dir = self.project_dir.join("imports");
            std::fs::create_dir_all(&dir).ok();
            let path = dir.join("demo_30s.wav");
            if !path.exists() {
                let rate = 16_000u32;
                let mut audio = vec![0f32; rate as usize * 10];
                for i in 0..4 {
                    let n = (rate as f32 * 4.625) as usize;
                    let freq = 220.0 + i as f32 * 40.0;
                    audio.extend((0..n).map(|k| {
                        0.35 * (2.0 * std::f32::consts::PI * freq * k as f32 / rate as f32).sin()
                    }));
                    if i < 3 {
                        audio.extend(vec![0f32; rate as usize / 2]);
                    }
                }
                crate::audio::write_wav_16k(&path, &audio)?;
            }
            let samples = decode_file_to_16k_mono(&path)?;
            self.process_free_or_imported(&samples, ClipSource::Imported, "demo")
        })();
        match result {
            Ok((n, ms)) => self.update(|m| {
                m.status = format!("演示音频导入完成：{} 个切片，{:.1}s", n, ms as f64 / 1000.0);
            }),
            Err(e) => self.update(|m| m.error = Some(format!("演示音频导入失败: {e}"))),
        }
    }

    /// Stage 2 batch draft: fill empty transcriptions for unverified clips.
    fn draft_pending_clips(&mut self) {
        let pending: Vec<(String, String)> = {
            let m = self.model.lock().unwrap();
            m.manifest
                .clips
                .iter()
                .filter(|c| !c.is_verified && !c.is_discarded && c.text.trim().is_empty())
                .map(|c| (c.id.clone(), c.wav_rel_path.clone()))
                .collect()
        };
        if pending.is_empty() {
            return;
        }
        let model_available = sensevoice_model_dir(&self.project_dir).exists()
            && find_onnx_model(&sensevoice_model_dir(&self.project_dir), "model_quant.onnx")
                .is_some();
        if !model_available {
            // Fall back to a placeholder so review can still proceed manually.
            {
                let mut m = self.model.lock().unwrap();
                for (id, _) in &pending {
                    if let Some(c) = m.manifest.find_clip_mut(id) {
                        c.text = "（未安装 SenseVoice 模型，请手动输入文本）".into();
                    }
                }
                m.status = format!("已为 {} 个片段生成占位初稿（未检测到模型文件）", pending.len());
                let _ = m.save();
            }
            self.notify();
            return;
        }
        self.update(|m| m.status = format!("正在批量粗标 {} 个片段…", pending.len()));
        let mut ok = 0usize;
        let mut errors = 0usize;
        for (id, rel) in pending {
            let path = self.wav_path(&rel);
            let result = (|| -> Result<String> {
                let samples = crate::audio::read_wav_mono(&path)?.0;
                let engine = self.ensure_engine()?;
                engine.transcribe(&samples)
            })();
            match result {
                Ok(text) if !text.trim().is_empty() => {
                    ok += 1;
                    let mut m = self.model.lock().unwrap();
                    if let Some(c) = m.manifest.find_clip_mut(&id) {
                        c.text = text;
                    }
                }
                Ok(_) => {
                    errors += 1;
                    let mut m = self.model.lock().unwrap();
                    if let Some(c) = m.manifest.find_clip_mut(&id) {
                        c.text = "（识别为空，请手动输入）".into();
                    }
                }
                Err(e) => {
                    errors += 1;
                    let mut m = self.model.lock().unwrap();
                    if let Some(c) = m.manifest.find_clip_mut(&id) {
                        c.text = "（粗标失败，请手动输入）".into();
                    }
                    m.error = Some(format!("粗标失败: {e}"));
                }
            }
        }
        {
            let mut m = self.model.lock().unwrap();
            let _ = m.save();
            m.status = format!("粗标完成：成功 {ok}，需手动处理 {errors}");
        }
        self.notify();
    }

    /// Pick the first validation clip (or last trainable clip) and compare the
    /// baseline vs finetuned ONNX models on it.
    fn run_ab(&mut self) {
        let picked = (|| -> Result<(Vec<f32>, String)> {
            let wav_path = {
                let m = self.model.lock().unwrap();
                let val = std::fs::read_to_string(self.project_dir.join("dataset").join("val_wav.scp"))
                    .ok()
                    .and_then(|s| {
                        s.lines().next().and_then(|l| {
                            l.split_whitespace().nth(1).map(|p| PathBuf::from(p))
                        })
                    });
                match val {
                    Some(p) if p.exists() => p,
                    _ => {
                        let clip = m
                            .manifest
                            .clips
                            .iter()
                            .rev()
                            .find(|c| c.is_trainable())
                            .ok_or_else(|| anyhow!("没有可用于对比的已确认片段"))?;
                        self.project_dir.join(&clip.wav_rel_path)
                    }
                }
            };
            let samples = crate::audio::read_wav_mono(&wav_path)?.0;
            let label = wav_path.file_name().unwrap_or_default().to_string_lossy().to_string();
            Ok((samples, label))
        })();
        match picked {
            Ok((samples, label)) => self.run_ab_on_samples(&samples, label),
            Err(e) => self.update(|m| {
                m.ab.running = false;
                m.error = Some(format!("AB 对比失败: {e}"));
            }),
        }
    }

    /// Toggle recording a live sample for Stage 4 AB comparison.
    fn toggle_ab_record(&mut self) {
        if let Some(rec) = self.ab_recorder.take() {
            self.update(|m| {
                m.ab.recording = false;
                m.ab.running = true;
                m.ab.baseline_text = "推理中…".into();
                m.ab.finetuned_text = "推理中…".into();
                m.status = "正在对实时录音样本执行双模型对比…".into();
            });
            match rec.stop() {
                Ok(audio) => {
                    if audio.samples_16k.is_empty() || audio.duration_ms < 300 {
                        self.update(|m| {
                            m.ab.running = false;
                            m.status = "录音过短，已取消 AB 对比".into();
                        });
                        return;
                    }
                    let dir = self.project_dir.join("ab_samples");
                    std::fs::create_dir_all(&dir).ok();
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_millis())
                        .unwrap_or(0);
                    let label = format!("实时录音_{ts}.wav");
                    let _ = audio.save_wav(&dir.join(&label));
                    self.run_ab_on_samples(&audio.samples_16k, label);
                }
                Err(e) => self.update(|m| {
                    m.ab.running = false;
                    m.error = Some(format!("AB 录音停止失败: {e}"));
                }),
            }
            return;
        }
        // Do not start a second recorder while Stage 1 is recording.
        if self.recorder.is_some() {
            self.update(|m| m.status = "正在 Stage 1 录音，请先停止后再录制 AB 样本".into());
            return;
        }
        match Recorder::start() {
            Ok(rec) => {
                self.ab_recorder = Some(rec);
                self.update(|m| {
                    m.ab.recording = true;
                    m.ab.running = false;
                    m.error = None;
                    m.status = "正在录制 AB 对比样本…再次点击结束并对比".into();
                });
            }
            Err(e) => self.update(|m| {
                m.ab.recording = false;
                m.error = Some(format!("无法开始 AB 录音: {e}"));
            }),
        }
    }

    fn run_ab_on_samples(&mut self, samples: &[f32], label: String) {
        self.update(|m| {
            m.ab.running = true;
            m.ab.source_label = label.clone();
            m.ab.baseline_text = "推理中…".into();
            m.ab.finetuned_text = "推理中…".into();
            m.error = None;
        });
        let label_for_task = label.clone();
        let result = (|| -> Result<(String, String)> {
            let ft_path = self.project_dir.join("exports").join("model_quant.onnx");
            if !ft_path.exists() {
                return Err(anyhow!(
                    "未找到微调后的 exports/model_quant.onnx，请先完成训练导出"
                ));
            }
            if env_flag("SVAS_DRY_RUN") {
                let secs = samples.len() as f64 / 16_000.0;
                return Ok((
                    format!(
                        "【dry-run 原版模型】样本 {}（{:.1}s）：未加载真实 ONNX，基线输出占位",
                        label_for_task, secs
                    ),
                    format!(
                        "【dry-run 微调模型】样本 {}（{:.1}s）：未加载真实 ONNX，微调输出占位",
                        label_for_task, secs
                    ),
                ));
            }
            let base_dir = sensevoice_model_dir(&self.project_dir);
            let base_model = find_onnx_model(&base_dir, "model_quant.onnx")
                .ok_or_else(|| anyhow!("未找到原版模型，目录 {}", base_dir.display()))?;
            let tokens = base_dir.join("tokens.txt");
            let mvn = base_dir.join("am.mvn");

            // Baseline and finetuned models are loaded one at a time so peak RAM
            // never holds two SenseVoice sessions simultaneously.
            let mut base = SenseVoiceEngine::load(
                &base_model,
                &tokens,
                Some(&mvn),
                SenseVoiceConfig::default(),
            )?;
            let base_text = base.transcribe(samples)?;
            base.unload();
            drop(base);

            let mut ft = SenseVoiceEngine::load(
                &ft_path,
                &tokens,
                Some(&mvn),
                SenseVoiceConfig::default(),
            )?;
            let ft_text = ft.transcribe(samples)?;
            ft.unload();
            drop(ft);
            Ok((base_text, ft_text))
        })();
        match result {
            Ok((base_text, ft_text)) => self.update(|m| {
                m.ab.running = false;
                m.ab.is_accepted = false;
                m.ab.baseline_text = base_text;
                m.ab.finetuned_text = ft_text;
                m.status = format!("AB 对比完成：{}（请人工判断是否验收通过）", label);
            }),
            Err(e) => self.update(|m| {
                m.ab.running = false;
                m.ab.baseline_text = String::new();
                m.ab.finetuned_text = String::new();
                m.error = Some(format!("AB 对比失败: {e}"));
            }),
        }
    }

    /// Start the isolated training -> export pipeline. Unloads the ONNX
    /// inference engine first so the CPU/RAM budget is reserved for training.
    fn start_training(&mut self) {
        let already_running = {
            let m = self.model.lock().unwrap();
            m.training.running || self.training_stop.is_some()
        };
        if already_running {
            return;
        }
        // Critical: release SenseVoice ONNX session memory before training.
        self.unload_engine();

        let (config, epochs) = {
            let mut m = self.model.lock().unwrap();
            let epochs = m.manifest.train_config.num_train_epochs.max(1);
            m.training.running = true;
            m.training.paused = false;
            m.training.epoch = 0;
            m.training.total_epochs = epochs;
            m.training.step = 0;
            m.training.total_steps = 0;
            m.training.loss = None;
            m.training.log_lines.clear();
            m.training.export_running = false;
            m.training.export_done = false;
            m.training.error = None;
            m.error = None;
            m.manifest.stage = WizardStage::FineTuning {
                current_epoch: 0,
                total_epochs: epochs,
                current_step: 0,
                total_steps: 0,
                last_loss: None,
                is_completed: false,
            };
            let _ = m.save();
            m.status = "正在导出训练/验证集清单…".into();
            (m.manifest.train_config.clone(), epochs)
        };

        let dataset_dir = match export_dataset(&self.project_dir) {
            Ok(d) => d,
            Err(e) => {
                self.update(|m| {
                    m.training.running = false;
                    m.training.error = Some(e.to_string());
                    m.error = Some(format!("导出训练集失败: {e}"));
                    m.status = "训练未启动".into();
                });
                return;
            }
        };

        let dry_run = env_flag("SVAS_DRY_RUN");
        let demo_delay_ms = std::env::var("SVAS_DEMO_DELAY_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let (tx, rx) = oneshot::channel();
        self.training_stop = Some(tx);
        self.update(|m| {
            m.status = "正在启动 Python 训练进程…".into();
        });
        let project_dir = self.project_dir.clone();
        let model = self.model.clone();
        let hwnd = self.hwnd.clone();
        tokio::spawn(async move {
            run_training_pipeline(
                project_dir,
                model,
                hwnd,
                config,
                epochs,
                dataset_dir,
                dry_run,
                demo_delay_ms,
                rx,
            )
            .await;
        });
    }

    fn stop_training(&mut self) {
        if let Some(tx) = self.training_stop.take() {
            let _ = tx.send(());
            self.update(|m| {
                m.status = "正在安全停止训练进程…".into();
            });
        } else {
            self.update(|m| m.status = "当前没有正在运行的训练进程".into());
        }
    }

    fn export_package(&mut self, dir: Option<PathBuf>) {
        let running = self.model.lock().unwrap().export.running;
        if running {
            return;
        }
        let out_dir = dir.unwrap_or_else(|| self.project_dir.join("deliverable"));
        self.update(|m| {
            m.export.running = true;
            m.export.last_summary.clear();
            m.error = None;
            m.status = format!("正在打包离线模型包到 {} …", out_dir.display());
        });
        let result = export_model_package(&self.project_dir, &out_dir);
        match result {
            Ok(summary) => {
                let summary_text = summary.summary_text();
                let dir_string = out_dir.to_string_lossy().to_string();
                self.update(|m| {
                    m.export.running = false;
                    m.export.last_dir = dir_string.clone();
                    m.export.last_summary = summary_text.clone();
                    m.manifest.stage = WizardStage::Exported {
                        export_dir: dir_string.clone(),
                    };
                    let _ = m.save();
                    m.status = format!(
                        "离线模型包导出成功，MD5/大小完整性校验通过：{}",
                        out_dir.display()
                    );
                });
                // Open the folder automatically only in the real GUI session.
                if self.hwnd.load(Ordering::SeqCst) != 0 {
                    crate::ui::controller::open_folder(&out_dir);
                }
            }
            Err(e) => self.update(|m| {
                m.export.running = false;
                m.error = Some(format!("导出模型包失败: {e}"));
                m.status = "导出失败".into();
            }),
        }
    }

    fn toggle_auto_sleep(&mut self) {
        let mut m = self.model.lock().unwrap();
        m.manifest.train_config.auto_sleep_after_training =
            !m.manifest.train_config.auto_sleep_after_training;
        let on = m.manifest.train_config.auto_sleep_after_training;
        let _ = m.save();
        m.status = if on { "已开启：训练完成后自动休眠".into() } else { "已关闭自动休眠".into() };
        drop(m);
        self.notify();
    }

    fn back_to_stage1(&mut self) {
        let mut m = self.model.lock().unwrap();
        m.manifest.stage = WizardStage::DataCollection {
            valid_speech_ms: m.manifest.retained_speech_ms(),
            target_ms: crate::state::TARGET_SPEECH_MS,
        };
        let _ = m.save();
        m.status = "已返回 Stage 1 补充语料".into();
        drop(m);
        self.notify();
    }

    pub async fn run(&mut self, mut rx: UnboundedReceiver<AppCommand>) {
        loop {
            tokio::select! {
                cmd = rx.recv() => {
                    match cmd {
                        Some(AppCommand::Shutdown) | None => {
                            self.handle(AppCommand::Shutdown).await;
                            break;
                        }
                        Some(cmd) => self.handle(cmd).await,
                    }
                }
                _ = tokio::time::sleep(Duration::from_millis(50)), if self.recorder.is_some() || self.ab_recorder.is_some() => {
                    if let Some(rec) = &self.recorder {
                        let rms = rec.rms_db();
                        let elapsed = rec.elapsed_ms();
                        self.update(|m| {
                            m.rms_db = rms;
                            m.recording_elapsed_ms = elapsed;
                        });
                    } else if let Some(rec) = &self.ab_recorder {
                        let rms = rec.rms_db();
                        let elapsed = rec.elapsed_ms();
                        self.update(|m| {
                            m.rms_db = rms;
                            m.recording_elapsed_ms = elapsed;
                            m.status = format!(
                                "正在录制 AB 对比样本… {:.1}s（再次点击结束并对比）",
                                elapsed as f64 / 1000.0
                            );
                        });
                    }
                }
            }
        }
    }
}

// Keep imports referenced for later training tasks.
#[allow(dead_code)]
fn _refs() {
    let _ = export_dataset;
    let _ = export_clips_to_wavs;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_until<F: Fn(&AppModel) -> bool>(model: &Arc<Mutex<AppModel>>, timeout: Duration, f: F) -> bool {
        let start = std::time::Instant::now();
        while start.elapsed() < timeout {
            if f(&model.lock().unwrap()) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(30));
        }
        false
    }

    #[test]
    fn import_demo_audio_end_to_end_updates_progress_and_persists() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
        let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
        handle.send(AppCommand::ImportDemoAudio);
        let done = wait_until(&model, Duration::from_secs(20), |m| {
            !m.import_running
                && m.manifest.clips.len() == 4
                && m.status.contains("演示音频导入完成")
        });
        {
            let m = model.lock().unwrap();
            assert!(done, "status={} error={:?} clips={}", m.status, m.error, m.manifest.clips.len());
            let speech = m.manifest.retained_speech_ms();
            assert!(
                (speech as i64 - 18_500).abs() <= 600,
                "speech_ms={speech}"
            );
            assert!(m.manifest.clips.iter().all(|c| !c.is_verified));
            for c in &m.manifest.clips {
                assert!(project.join(&c.wav_rel_path).exists());
                let reader = hound::WavReader::open(project.join(&c.wav_rel_path)).unwrap();
                let spec = reader.spec();
                assert_eq!((spec.sample_rate, spec.channels, spec.bits_per_sample), (16_000, 1, 16));
            }
        }
        // persisted state reloads
        let reloaded = AppModel::load(&project).unwrap();
        assert_eq!(reloaded.manifest.clips.len(), 4);
        handle.shutdown();
    }

    #[test]
    fn draft_pending_falls_back_without_model_files() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("project");
        std::fs::create_dir_all(&project).unwrap();
        let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
        let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
        handle.send(AppCommand::ImportDemoAudio);
        assert!(wait_until(&model, Duration::from_secs(20), |m| {
            m.manifest.clips.len() == 4 && m.status.contains("演示音频导入完成")
        }));
        handle.send(AppCommand::DraftPendingClips);
        let drafted = wait_until(&model, Duration::from_secs(10), |m| {
            m.manifest.clips.iter().all(|c| !c.text.is_empty())
        });
        {
            let m = model.lock().unwrap();
            assert!(
                drafted,
                "status={} error={:?} texts={:?}",
                m.status,
                m.error,
                m.manifest.clips.iter().map(|c| &c.text).collect::<Vec<_>>()
            );
            assert!(m.manifest.clips.iter().any(|c| c.text.contains("占位初稿") || c.text.contains("手动")));
        }
        handle.shutdown();
    }

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn project_with_verified_clips(dir: &Path, n: usize) -> PathBuf {
        let project = dir.join("project");
        std::fs::create_dir_all(project.join("wavs")).unwrap();
        let mut model = AppModel::load(&project).unwrap();
        for i in 1..=n {
            let id = format!("clip_{:04}", i);
            let rel = format!("wavs/{id}.wav");
            crate::audio::write_wav_16k(&project.join(&rel), &vec![0.05f32; 1600]).unwrap();
            model.manifest.clips.push(AudioClipItem {
                id,
                wav_rel_path: rel,
                duration_ms: 1000,
                text: format!("测试文本{i}"),
                source: ClipSource::PromptRead,
                is_verified: true,
                is_discarded: false,
                created_at_ts: 0,
            });
        }
        model.manifest.train_config.num_train_epochs = 2;
        model.save().unwrap();
        project
    }

    #[test]
    fn start_training_dry_run_exports_and_unlocks_stage4() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("SVAS_DRY_RUN", "1");
        std::env::remove_var("SVAS_DEMO_DELAY_MS");
        let dir = tempfile::tempdir().unwrap();
        let project = project_with_verified_clips(dir.path(), 10);
        let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
        let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
        handle.send(AppCommand::StartTraining);
        let finished = wait_until(&model, Duration::from_secs(30), |m| {
            m.training.export_done || m.training.error.is_some()
        });
        {
            let m = model.lock().unwrap();
            assert!(
                finished,
                "status={} error={:?} train_error={:?}",
                m.status, m.error, m.training.error
            );
            assert!(m.training.export_done, "status={} err={:?}", m.status, m.training.error);
            assert!(!m.training.running);
            assert!(m.training.epoch >= 1);
            assert!(m.training.step >= 1);
            assert!(m.training.loss.is_some());
            assert!(!m.training.log_lines.is_empty());
            match &m.manifest.stage {
                WizardStage::FineTuning { is_completed, .. } => assert!(*is_completed),
                other => panic!("unexpected stage: {other:?}"),
            }
        }
        assert!(project.join("dataset").join("train_wav.scp").exists());
        assert!(project.join("train_output").join("train_done.json").exists());
        assert!(project.join("exports").join("model_quant.onnx").exists());
        // persisted manifest unlocks the Stage 3 -> Stage 4 gate
        let reloaded = AppModel::load(&project).unwrap();
        assert!(reloaded.manifest.stage.can_proceed());
        handle.shutdown();
        std::env::remove_var("SVAS_DRY_RUN");
    }

    #[test]
    fn ab_compare_after_dry_run_export_outputs_both_models() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("SVAS_DRY_RUN", "1");
        std::env::remove_var("SVAS_DEMO_DELAY_MS");
        let dir = tempfile::tempdir().unwrap();
        let project = project_with_verified_clips(dir.path(), 10);
        let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
        let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
        handle.send(AppCommand::StartTraining);
        assert!(wait_until(&model, Duration::from_secs(30), |m| {
            m.training.export_done || m.training.error.is_some()
        }));
        assert!(model.lock().unwrap().training.export_done);
        handle.send(AppCommand::RunAb);
        let done = wait_until(&model, Duration::from_secs(10), |m| {
            !m.ab.running && !m.ab.baseline_text.is_empty()
        });
        {
            let m = model.lock().unwrap();
            assert!(
                done,
                "status={} err={:?} ab=({:?}, {:?})",
                m.status, m.error, m.ab.baseline_text, m.ab.finetuned_text
            );
            assert!(m.ab.baseline_text.contains("dry-run 原版"));
            assert!(m.ab.finetuned_text.contains("dry-run 微调"));
            assert!(!m.ab.source_label.is_empty());
            assert!(!m.ab.is_accepted);
        }
        handle.shutdown();
        std::env::remove_var("SVAS_DRY_RUN");
    }

    #[test]
    fn export_package_creates_verified_deliverable_and_marks_exported() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("SVAS_DRY_RUN", "1");
        std::env::remove_var("SVAS_DEMO_DELAY_MS");
        let dir = tempfile::tempdir().unwrap();
        let project = project_with_verified_clips(dir.path(), 10);
        let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
        let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
        handle.send(AppCommand::StartTraining);
        assert!(wait_until(&model, Duration::from_secs(30), |m| {
            m.training.export_done || m.training.error.is_some()
        }));
        let out = dir.path().join("delivery_out");
        handle.send(AppCommand::ExportPackage {
            dir: Some(out.clone()),
        });
        let done = wait_until(&model, Duration::from_secs(10), |m| {
            !m.export.running && !m.export.last_summary.is_empty()
        });
        {
            let m = model.lock().unwrap();
            assert!(
                done,
                "status={} error={:?}",
                m.status, m.error
            );
            assert_eq!(m.export.last_dir, out.to_string_lossy());
            assert!(m.export.last_summary.contains("完整性校验通过"));
            match &m.manifest.stage {
                WizardStage::Exported { export_dir } => assert_eq!(export_dir, &out.to_string_lossy()),
                other => panic!("unexpected stage {other:?}"),
            }
        }
        for name in ["model_quant.onnx", "tokens.txt", "am.mvn", "README_DEPLOY.txt"] {
            assert!(out.join(name).exists(), "missing {name}");
        }
        let reloaded = AppModel::load(&project).unwrap();
        assert!(matches!(reloaded.manifest.stage, WizardStage::Exported { .. }));
        handle.shutdown();
        std::env::remove_var("SVAS_DRY_RUN");
    }

    #[test]
    fn stop_training_kills_process_within_two_seconds() {
        let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("SVAS_DRY_RUN", "1");
        std::env::set_var("SVAS_DEMO_DELAY_MS", "400");
        let dir = tempfile::tempdir().unwrap();
        let project = project_with_verified_clips(dir.path(), 10);
        let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
        {
            let mut m = model.lock().unwrap();
            m.manifest.train_config.num_train_epochs = 5;
        }
        // persist epochs so start_training picks them up
        model.lock().unwrap().save().unwrap();
        let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
        handle.send(AppCommand::StartTraining);
        let started = wait_until(&model, Duration::from_secs(10), |m| {
            m.training.running && m.training.step >= 1
        });
        assert!(started, "training did not start");
        let t0 = std::time::Instant::now();
        handle.send(AppCommand::StopTraining);
        let stopped = wait_until(&model, Duration::from_secs(5), |m| !m.training.running);
        let elapsed = t0.elapsed();
        {
            let m = model.lock().unwrap();
            assert!(stopped, "status={} err={:?}", m.status, m.error);
            assert!(elapsed < Duration::from_millis(2000), "stop took {elapsed:?}");
            assert!(m.training.paused || m.status.contains("安全停止"), "status={}", m.status);
            assert!(!m.training.export_done);
        }
        handle.shutdown();
        std::env::remove_var("SVAS_DEMO_DELAY_MS");
        std::env::remove_var("SVAS_DRY_RUN");
    }
}
