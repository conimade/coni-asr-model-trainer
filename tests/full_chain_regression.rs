//! T16 — end-to-end regression & pressure tests for the full 5-stage chain.
//!
//! All tests run inside isolated temp directories and never touch real user
//! data. Training/export steps run in `SVAS_DRY_RUN=1` so the complete Rust ->
//! Python worker protocol, dataset export, checkpoint resume and package
//! verification are exercised without heavy ML dependencies.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use studio::audio::write_wav_16k;
use studio::state::{AudioClipItem, ClipSource, WizardStage};
use studio::ui::backend::{AppCommand, BackendHandle};
use studio::ui::model::AppModel;

static ENV_LOCK: Mutex<()> = Mutex::new(());

struct ScopedEnv {
    _guard: MutexGuard<'static, ()>,
    keys: Vec<String>,
}

impl ScopedEnv {
    fn acquire() -> Self {
        let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Start from a clean slate for the env vars this file touches.
        for k in ["SVAS_DRY_RUN", "SVAS_DEMO_DELAY_MS", "SVAS_MODEL_DIR", "SVAS_PYTHON"] {
            std::env::remove_var(k);
        }
        Self {
            _guard: guard,
            keys: Vec::new(),
        }
    }

    fn set(&mut self, key: &str, value: &str) {
        std::env::set_var(key, value);
        if !self.keys.iter().any(|k| k == key) {
            self.keys.push(key.to_string());
        }
    }
}

impl Drop for ScopedEnv {
    fn drop(&mut self) {
        for k in &self.keys {
            std::env::remove_var(k);
        }
    }
}

fn wait_until<F: Fn(&AppModel) -> bool>(
    model: &Arc<Mutex<AppModel>>,
    timeout: Duration,
    f: F,
) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if f(&model.lock().unwrap()) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    false
}

/// Create `n` clips with valid small WAV files and metadata duration `per_clip_ms`.
fn make_clips(
    project: &Path,
    n: usize,
    per_clip_ms: u64,
    verified: bool,
    text_prefix: &str,
) -> AppModel {
    std::fs::create_dir_all(project.join("wavs")).unwrap();
    let mut model = AppModel::load(project).unwrap();
    for i in 1..=n {
        let id = format!("clip_{:04}", i);
        let rel = format!("wavs/{id}.wav");
        // Actual audio is 0.1s of near-silence; duration_ms simulates a 27s utterance.
        write_wav_16k(&project.join(&rel), &vec![0.001f32; 1600]).unwrap();
        model.manifest.clips.push(AudioClipItem {
            id,
            wav_rel_path: rel,
            duration_ms: per_clip_ms,
            text: if verified {
                format!("{text_prefix}{i}")
            } else {
                String::new()
            },
            source: ClipSource::Imported,
            is_verified: verified,
            is_discarded: false,
            created_at_ts: 0,
        });
    }
    model.manifest.refresh_stage_counters();
    model.save().unwrap();
    model
}

#[test]
fn restart_recovery_preserves_partial_review_and_resumes() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("project");
    let mut model = make_clips(&project, 5, 600_000, false, "文本");
    model.manifest.stage = WizardStage::SegmentAndReview {
        total_active_clips: 0,
        verified_clips: 0,
        valid_speech_ms: 0,
    };
    model.manifest.refresh_stage_counters();
    model.save().unwrap();

    // Simulate reviewing part of the clips, editing text, then exiting.
    model.select_clip("clip_0001");
    model.edit_text.clear();
    for ch in "第一句校对后的文本".chars() {
        model.edit_push_char(ch);
    }
    assert!(model.confirm_current_clip().unwrap());
    assert_eq!(model.selected_clip.as_deref(), Some("clip_0002"));

    // Reload from disk as a fresh process would.
    let mut reloaded = AppModel::load(&project).unwrap();
    assert_eq!(reloaded.manifest.clips.len(), 5);
    let c1 = reloaded.manifest.find_clip("clip_0001").unwrap();
    assert!(c1.is_verified);
    assert_eq!(c1.text, "第一句校对后的文本");
    assert!(!reloaded.manifest.find_clip("clip_0002").unwrap().is_verified);
    match &reloaded.manifest.stage {
        WizardStage::SegmentAndReview {
            total_active_clips,
            verified_clips,
            valid_speech_ms,
        } => {
            assert_eq!(*total_active_clips, 5);
            assert_eq!(*verified_clips, 1);
            assert_eq!(*valid_speech_ms, 3_000_000);
        }
        other => panic!("unexpected stage: {other:?}"),
    }
    // Review resumes and completes after restart.
    for i in 2..=5 {
        reloaded.select_clip(&format!("clip_{:04}", i));
        reloaded.edit_text = format!("恢复后确认{i}");
        assert!(reloaded.confirm_current_clip().unwrap());
    }
    assert!(reloaded.manifest.stage.can_proceed());
    let final_reload = AppModel::load(&project).unwrap();
    assert_eq!(final_reload.manifest.verified_active_clip_count(), 5);
    assert_eq!(final_reload.manifest.find_clip("clip_0005").unwrap().text, "恢复后确认5");
}

#[test]
fn full_45_minute_chain_dry_run_to_verified_package() {
    let mut env = ScopedEnv::acquire();
    env.set("SVAS_DRY_RUN", "1");

    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("project");
    // 100 clips * 27,000 ms = 2,700,000 ms = exactly 45:00.
    let mut model = make_clips(&project, 100, 27_000, false, "");
    assert_eq!(model.manifest.retained_speech_ms(), 2_700_000);
    assert!(model.manifest.stage.can_proceed(), "45min gate must unlock");

    // Stage 1 -> Stage 2
    assert!(model.next());
    assert_eq!(model.manifest.stage.index(), 2);
    // Review all 100 clips through the keyboard workbench model methods.
    for i in 0..100 {
        if model.selected_clip.is_none() {
            model.select_next_clip();
        }
        if model.manifest.stage.can_proceed() {
            break;
        }
        model.edit_text = format!("全链路回归文本第{}条", i + 1);
        assert!(model.confirm_current_clip().unwrap());
    }
    assert!(model.manifest.stage.can_proceed(), "stage 2 gate must unlock after review");
    assert_eq!(model.manifest.verified_active_clip_count(), 100);

    // Stage 2 -> Stage 3
    assert!(model.next());
    assert_eq!(model.manifest.stage.index(), 3);

    let model = Arc::new(Mutex::new(model));
    let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
    handle.send(AppCommand::StartTraining);
    let trained = wait_until(&model, Duration::from_secs(40), |m| {
        m.training.export_done || m.training.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(
            trained && m.training.export_done,
            "training failed: status={} error={:?} training_error={:?}",
            m.status, m.error, m.training.error
        );
        assert!(!m.training.running);
        assert_eq!(m.training.total_epochs, 3);
        assert!(m.manifest.stage.can_proceed());
    }
    // Stage 3 -> Stage 4
    assert!(model.lock().unwrap().next());
    assert_eq!(model.lock().unwrap().manifest.stage.index(), 4);

    // AB comparison on validation sample.
    handle.send(AppCommand::RunAb);
    let ab_done = wait_until(&model, Duration::from_secs(15), |m| {
        !m.ab.running && (!m.ab.baseline_text.is_empty() || m.error.is_some())
    });
    {
        let mut m = model.lock().unwrap();
        assert!(
            ab_done && m.ab.baseline_text.contains("dry-run 原版")
                && m.ab.finetuned_text.contains("dry-run 微调"),
            "AB failed: status={} err={:?} ab={:?}/{:?}",
            m.status, m.error, m.ab.baseline_text, m.ab.finetuned_text
        );
        // Simulate clicking "验收通过" then Next.
        if let WizardStage::AbTesting {
            finetuned_onnx_path,
            ..
        } = &m.manifest.stage
        {
            let path = finetuned_onnx_path.clone();
            m.manifest.stage = WizardStage::AbTesting {
                finetuned_onnx_path: path,
                is_accepted: true,
            };
            m.ab.is_accepted = true;
            m.save().unwrap();
        }
    }
    assert!(model.lock().unwrap().next());
    assert_eq!(model.lock().unwrap().manifest.stage.index(), 5);

    // Stage 5: export delivery package.
    let out = dir.path().join("deliverable_out");
    handle.send(AppCommand::ExportPackage {
        dir: Some(out.clone()),
    });
    let exported = wait_until(&model, Duration::from_secs(15), |m| {
        (!m.export.running && !m.export.last_summary.is_empty()) || m.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(exported, "export timeout");
        assert!(m.error.is_none(), "export error: {:?}", m.error);
        assert!(m.export.last_summary.contains("完整性校验通过"));
        match &m.manifest.stage {
            WizardStage::Exported { export_dir } => {
                assert_eq!(export_dir, &out.to_string_lossy().to_string())
            }
            other => panic!("unexpected final stage: {other:?}"),
        }
    }
    for name in ["model_quant.onnx", "tokens.txt", "am.mvn", "README_DEPLOY.txt"] {
        let p = out.join(name);
        assert!(p.exists(), "deliverable missing {name}");
        assert!(p.metadata().unwrap().len() > 0);
    }
    // Restart recovery of the final state.
    let reloaded = AppModel::load(&project).unwrap();
    assert_eq!(reloaded.manifest.stage.index(), 5);
    assert_eq!(reloaded.manifest.clips.len(), 100);
    assert_eq!(reloaded.manifest.verified_active_clip_count(), 100);
    handle.shutdown();
}

fn make_many_verified(project: &Path, n: usize) -> AppModel {
    std::fs::create_dir_all(project.join("wavs")).unwrap();
    let mut model = AppModel::load(project).unwrap();
    for i in 1..=n {
        let id = format!("clip_{:04}", i);
        let rel = format!("wavs/{id}.wav");
        write_wav_16k(&project.join(&rel), &vec![0.001f32; 1600]).unwrap();
        model.manifest.clips.push(AudioClipItem {
            id,
            wav_rel_path: rel,
            duration_ms: 1000,
            text: format!("压力测试文本{i}"),
            source: ClipSource::PromptRead,
            is_verified: true,
            is_discarded: false,
            created_at_ts: 0,
        });
    }
    model.manifest.train_config.num_train_epochs = 5;
    model.manifest.refresh_stage_counters();
    model.save().unwrap();
    model
}

#[test]
fn pause_then_resume_training_from_checkpoint() {
    let mut env = ScopedEnv::acquire();
    env.set("SVAS_DRY_RUN", "1");
    env.set("SVAS_DEMO_DELAY_MS", "20");

    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("project");
    // 200 samples -> 180 train -> 23 steps/epoch * 5 epochs = 115 steps.
    // Checkpoints are saved at step 50 and 100.
    let model = Arc::new(Mutex::new(make_many_verified(&project, 200)));
    let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
    handle.send(AppCommand::StartTraining);
    let reached = wait_until(&model, Duration::from_secs(25), |m| {
        m.training.step >= 51 || m.training.export_done || m.training.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(
            reached && m.training.running,
            "did not reach checkpoint before stop: status={} err={:?} step={} done={}",
            m.status, m.error, m.training.step, m.training.export_done
        );
    }
    let t0 = Instant::now();
    handle.send(AppCommand::StopTraining);
    let stopped = wait_until(&model, Duration::from_secs(5), |m| !m.training.running);
    let elapsed = t0.elapsed();
    {
        let m = model.lock().unwrap();
        assert!(stopped, "stop failed: status={} err={:?}", m.status, m.error);
        assert!(elapsed < Duration::from_millis(2000), "stop took {elapsed:?}");
        assert!(m.training.paused, "status={}", m.status);
        assert!(!m.training.export_done);
    }
    let train_out = project.join("train_output");
    assert!(train_out.join("checkpoint-50").is_dir(), "checkpoint-50 missing after pause");
    assert!(!train_out.join("train_done.json").exists(), "must not mark done when paused");

    // Resume: second StartTraining must detect the checkpoint and finish.
    handle.send(AppCommand::StartTraining);
    let resumed_done = wait_until(&model, Duration::from_secs(40), |m| {
        m.training.export_done || m.training.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(
            resumed_done && m.training.export_done,
            "resume failed: status={} error={:?} training_error={:?}",
            m.status, m.error, m.training.error
        );
        assert!(!m.training.running);
        assert!(m.training.step >= 100, "resumed run should pass step 100, got {}", m.training.step);
        assert!(m.manifest.stage.can_proceed());
    }
    assert!(train_out.join("checkpoint-100").is_dir());
    let done_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(train_out.join("train_done.json")).unwrap())
            .unwrap();
    assert_eq!(done_json["total_steps"], 115);
    assert!(project.join("exports").join("model_quant.onnx").exists());
    handle.shutdown();
}

#[test]
fn disk_write_failures_are_reported_without_state_corruption() {
    let mut env = ScopedEnv::acquire();
    env.set("SVAS_DRY_RUN", "1");

    // ---- Case A: dataset directory cannot be created (disk/path error) ----
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("project");
    let model = Arc::new(Mutex::new(make_many_verified(&project, 10)));
    // Occupy `dataset` with a regular file so create_dir_all fails.
    std::fs::write(project.join("dataset"), b"not a directory").unwrap();
    let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
    handle.send(AppCommand::StartTraining);
    let failed = wait_until(&model, Duration::from_secs(10), |m| {
        !m.training.running && m.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(failed, "expected training start failure, status={}", m.status);
        let err = m.error.clone().unwrap_or_default();
        assert!(err.contains("导出训练集失败"), "unexpected error: {err}");
        assert!(!m.training.running);
        assert!(matches!(
            m.manifest.stage,
            WizardStage::FineTuning { is_completed: false, .. }
        ));
        // State on disk is still valid JSON and recoverable.
        let reloaded = AppModel::load(&project).unwrap();
        assert_eq!(reloaded.manifest.clips.len(), 10);
        assert!(!reloaded.manifest.stage.can_proceed());
    }
    handle.shutdown();
    std::fs::remove_file(project.join("dataset")).unwrap();

    // ---- Case B: package output path is blocked by a file ----
    let model = Arc::new(Mutex::new(AppModel::load(&project).unwrap()));
    let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
    handle.send(AppCommand::StartTraining);
    let trained = wait_until(&model, Duration::from_secs(40), |m| {
        m.training.export_done || m.training.error.is_some()
    });
    assert!(trained && model.lock().unwrap().training.export_done, "dry-run training failed");
    let blocked_out = dir.path().join("blocked_output");
    std::fs::write(&blocked_out, b"file blocks directory creation").unwrap();
    handle.send(AppCommand::ExportPackage {
        dir: Some(blocked_out.clone()),
    });
    let export_failed = wait_until(&model, Duration::from_secs(10), |m| {
        !m.export.running && m.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(export_failed, "expected export failure, status={}", m.status);
        let err = m.error.clone().unwrap_or_default();
        assert!(err.contains("导出模型包失败"), "unexpected error: {err}");
        assert!(m.export.last_summary.is_empty());
        // Exported ONNX and project manifest remain intact after failure.
        assert!(matches!(
            m.manifest.stage,
            WizardStage::FineTuning { is_completed: true, .. }
        ));
    }
    assert!(project.join("exports").join("model_quant.onnx").exists());
    let reloaded = AppModel::load(&project).unwrap();
    assert_eq!(reloaded.manifest.clips.len(), 10);
    assert!(reloaded.manifest.stage.can_proceed());
    handle.shutdown();
}
