//! Real-model acceptance tests (T06 / T13 / T14) using the downloaded
//! SenseVoiceSmall ONNX bundle, Silero VAD and ONNX Runtime.
//!
//! These tests are `#[ignore]` by default because they need the model assets.
//! Run explicitly after `scripts/fetch_models.ps1`:
//!
//! ```powershell
//! $env:SVAS_REAL_MODEL_TEST = "1"
//! cargo test --test real_model_acceptance -- --ignored --test-threads=1 --nocapture
//! ```

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use studio::audio::vad::{VadBackend, VadConfig, VadEngine};
use studio::audio::{decode_file_to_16k_mono, write_wav_16k};
use studio::inference::{SenseVoiceConfig, SenseVoiceEngine};
use studio::state::{AudioClipItem, ClipSource, WizardStage};
use studio::trainer::package::{export_model_package, md5_file};
use studio::ui::backend::{AppCommand, BackendHandle};
use studio::ui::model::AppModel;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Locate the model directory: env override, project/models, then repo models.
fn model_dir() -> PathBuf {
    if let Ok(p) = std::env::var("SVAS_MODEL_DIR") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let root = workspace_root();
    let custom = root.join("project").join("models").join("sensevoice-small");
    if custom.join("model.int8.onnx").exists() || custom.join("model_quant.onnx").exists() {
        return custom;
    }
    root.join("models").join("sensevoice-small")
}

/// Ensure ONNX Runtime finds `onnxruntime.dll` without polluting project assets.
fn setup_ort() {
    if std::env::var("ORT_DYLIB_PATH").is_ok() {
        return;
    }
    let root = workspace_root();
    let candidates = [
        root.join("project")
            .join("models")
            .join("onnxruntime")
            .join("onnxruntime.dll"),
        root.join("models").join("onnxruntime").join("onnxruntime.dll"),
    ];
    for dll in candidates {
        if dll.exists() {
            std::env::set_var("ORT_DYLIB_PATH", &dll);
            let dir = dll.parent().unwrap().to_string_lossy().to_string();
            let path = std::env::var("PATH").unwrap_or_default();
            std::env::set_var("PATH", format!("{dir};{path}"));
            return;
        }
    }
}

fn real_model_file(dir: &Path) -> PathBuf {
    for name in ["model_quant.onnx", "model.int8.onnx", "model.onnx"] {
        let p = dir.join(name);
        if p.exists() {
            return p;
        }
    }
    panic!(
        "no model file in {} — run scripts/fetch_models.ps1 first",
        dir.display()
    );
}

#[test]
#[ignore]
fn real_sensevoice_engine_transcribes_upstream_test_wavs() {
    setup_ort();
    let dir = model_dir();
    let model_path = real_model_file(&dir);
    let tokens = dir.join("tokens.txt");
    let mvn = dir.join("am.mvn");
    let mvn_opt = if mvn.exists() { Some(mvn.as_path()) } else { None };
    let mut engine = SenseVoiceEngine::load(&model_path, &tokens, mvn_opt, SenseVoiceConfig::default())
        .expect("load real SenseVoice model");
    assert!(engine.is_loaded());

    let wav_dir = workspace_root().join("project").join("models").join("test_wavs");
    let fallback_wavs = workspace_root().join("models").join("test_wavs");
    let wav_dir = if wav_dir.exists() { wav_dir } else { fallback_wavs };
    assert!(
        wav_dir.exists(),
        "test_wavs not found; run scripts/fetch_models.ps1 ({})",
        wav_dir.display()
    );

    let cases: [(&str, &[&str]); 2] = [
        ("zh.wav", &["今天", "天气", "我", "我们", "是", "的"]),
        ("en.wav", &["the", "a", "to", "and", "is"]),
    ];
    for (file, _keywords) in cases {
        let wav = wav_dir.join(file);
        let samples = decode_file_to_16k_mono(&wav).expect("decode wav");
        let text = engine.transcribe(&samples).expect("transcribe");
        println!("[{file}] -> {text}");
        assert!(!text.trim().is_empty(), "empty transcript for {file}");
    }
    // Explicit unload releases the ONNX session.
    engine.unload();
    assert!(!engine.is_loaded());
}

#[test]
#[ignore]
fn real_silero_vad_detects_speech_in_upstream_wavs() {
    setup_ort();
    let root = workspace_root();
    let vad_path = [
        root.join("project").join("models").join("silero_vad.onnx"),
        root.join("models").join("silero_vad.onnx"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .expect("silero_vad.onnx missing; run scripts/fetch_models.ps1");
    let mut vad = VadEngine::new(Some(&vad_path), VadConfig::default()).expect("load silero VAD");
    assert_eq!(vad.backend(), VadBackend::Silero, "expected Silero backend");
    let wav_dir = root.join("project").join("models").join("test_wavs");
    let wav_dir = if wav_dir.exists() {
        wav_dir
    } else {
        root.join("models").join("test_wavs")
    };
    let samples = decode_file_to_16k_mono(&wav_dir.join("zh.wav")).expect("decode");
    let (clips, speech_ms) = vad.segment(&samples).expect("segment");
    println!("silero vad: {} clips, {} ms speech", clips.len(), speech_ms);
    assert!(!clips.is_empty(), "expected at least one speech segment");
    assert!(speech_ms > 0);
    for c in &clips {
        assert!(c.samples.len() >= 1600, "segment shorter than 100ms");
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

/// Real-model Stage 2 draft transcription and Stage 4 baseline-vs-baseline AB
/// comparison through the backend worker. Training is skipped by copying the
/// real baseline model into `exports/model_quant.onnx` as the "finetuned" stand-in.
#[test]
#[ignore]
fn real_backend_stage2_draft_and_stage4_ab_compare() {
    setup_ort();
    let dir = model_dir();
    let model_path = real_model_file(&dir);
    let tokens = dir.join("tokens.txt");
    let root = workspace_root();
    let wav_src = root.join("project").join("models").join("test_wavs").join("zh.wav");
    let wav_src = if wav_src.exists() {
        wav_src
    } else {
        root.join("models").join("test_wavs").join("zh.wav")
    };

    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("project");
    std::fs::create_dir_all(project.join("wavs")).unwrap();
    std::fs::create_dir_all(project.join("exports")).unwrap();
    let mdir = project.join("models").join("sensevoice-small");
    std::fs::create_dir_all(&mdir).unwrap();
    // Symlink/hardlink big model files are fragile on Windows; copy tokens and
    // point SVAS_MODEL_DIR at the real model directory instead.
    std::fs::copy(&tokens, mdir.join("tokens.txt")).unwrap();
    std::fs::copy(&model_path, project.join("exports").join("model_quant.onnx")).unwrap();
    std::env::set_var("SVAS_MODEL_DIR", &dir);

    // Two real clips: use zh.wav and en.wav (each split into a 3s chunk is
    // unnecessary; the engine handles the whole utterance).
    let samples = decode_file_to_16k_mono(&wav_src).unwrap();
    let mut model = AppModel::load(&project).unwrap();
    for (id, file) in [("clip_0001", "zh.wav"), ("clip_0002", "en.wav")] {
        let rel = format!("wavs/{id}.wav");
        let src = wav_src.parent().unwrap().join(file);
        let s = decode_file_to_16k_mono(&src).unwrap();
        write_wav_16k(&project.join(&rel), &s).unwrap();
        model.manifest.clips.push(AudioClipItem {
            id: id.into(),
            wav_rel_path: rel,
            duration_ms: (s.len() as u64 * 1000) / 16_000,
            text: String::new(),
            source: ClipSource::Imported,
            is_verified: false,
            is_discarded: false,
            created_at_ts: 0,
        });
    }
    model.manifest.refresh_stage_counters();
    model.manifest.stage = WizardStage::SegmentAndReview {
        total_active_clips: 0,
        verified_clips: 0,
        valid_speech_ms: 0,
    };
    // Stage 2 draft generation (SenseVoice real model).
    let model = Arc::new(Mutex::new(model));
    let handle = BackendHandle::spawn(project.clone(), model.clone()).unwrap();
    handle.send(AppCommand::DraftPendingClips);
    let drafted = wait_until(&model, Duration::from_secs(120), |m| {
        (m.manifest.clips.iter().all(|c| !c.text.is_empty()) && !m.status.contains("正在"))
            || m.error.is_some()
    });
    {
        let m = model.lock().unwrap();
        assert!(
            drafted,
            "draft timeout: status={} error={:?}",
            m.status, m.error
        );
        assert!(m.error.is_none(), "draft error: {:?}", m.error);
        let texts: Vec<_> = m
            .manifest
            .clips
            .iter()
            .map(|c| c.text.clone())
            .collect();
        println!("draft texts: {texts:?}");
        assert!(
            texts.iter().any(|t| !t.trim().is_empty()),
            "expected non-empty draft texts, status={}",
            m.status
        );
    }
    // Verify the first drafted clip so Stage 4 has a trainable validation
    // sample to compare on (same flow as accepting a draft in Stage 2).
    {
        let mut m = model.lock().unwrap();
        if let Some(c) = m.manifest.find_clip_mut("clip_0001") {
            c.is_verified = true;
        }
        m.manifest.refresh_stage_counters();
        m.save().unwrap();
    }
    let _ = samples;

    // Stage 4 AB compare with real engines (baseline == copied stand-in model).
    let mut m = model.lock().unwrap();
    m.manifest.stage = WizardStage::AbTesting {
        finetuned_onnx_path: project
            .join("exports")
            .join("model_quant.onnx")
            .to_string_lossy()
            .to_string(),
        is_accepted: false,
    };
    m.save().unwrap();
    drop(m);
    handle.send(AppCommand::RunAb);
    let ab_done = wait_until(&model, Duration::from_secs(180), |m| {
        !m.ab.running
            && ((!m.ab.baseline_text.is_empty() && m.ab.baseline_text != "推理中…")
                || m.error.is_some())
    });
    {
        let m = model.lock().unwrap();
        println!(
            "AB source={} baseline={:?} finetuned={:?} err={:?}",
            m.ab.source_label, m.ab.baseline_text, m.ab.finetuned_text, m.error
        );
        assert!(ab_done, "AB timeout: status={} err={:?}", m.status, m.error);
        assert!(m.error.is_none(), "AB error: {:?}", m.error);
        assert!(!m.ab.baseline_text.trim().is_empty());
        assert!(!m.ab.finetuned_text.trim().is_empty());
    }
    handle.shutdown();
    std::env::remove_var("SVAS_MODEL_DIR");
}

/// T14 real-model packaging: 239MB model copied, tokens included, am.mvn
/// optional (absent in the official bundle), MD5 verified against source.
#[test]
#[ignore]
fn real_model_package_export_and_md5_verification() {
    let dir = model_dir();
    let model_path = real_model_file(&dir);
    let tokens = dir.join("tokens.txt");
    let tmp = tempfile::tempdir().unwrap();
    let project = tmp.path().join("project");
    let exports = project.join("exports");
    let sv = project.join("models").join("sensevoice-small");
    std::fs::create_dir_all(&exports).unwrap();
    std::fs::create_dir_all(&sv).unwrap();
    std::fs::copy(&tokens, sv.join("tokens.txt")).unwrap();
    std::fs::copy(&model_path, exports.join("model_quant.onnx")).unwrap();

    let out = tmp.path().join("deliverable");
    let summary = export_model_package(&project, &out).expect("export real model package");
    let src_md5 = md5_file(&model_path).unwrap();
    let model_entry = summary
        .files
        .iter()
        .find(|f| f.name == "model_quant.onnx")
        .expect("model entry");
    assert_eq!(model_entry.md5, src_md5);
    assert_eq!(model_entry.size, std::fs::metadata(&model_path).unwrap().len());
    assert!(summary.total_size > 200_000_000);
    for name in ["model_quant.onnx", "tokens.txt", "README_DEPLOY.txt"] {
        assert!(out.join(name).exists(), "missing {name}");
    }
    if !dir.join("am.mvn").exists() {
        assert!(!out.join("am.mvn").exists());
        assert_eq!(summary.files.len(), 3);
        let readme = std::fs::read_to_string(out.join("README_DEPLOY.txt")).unwrap();
        assert!(readme.contains("不含 am.mvn"));
    }
    println!("{}", summary.summary_text());
}
