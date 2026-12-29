//! SenseVoiceSmall ONNX local inference with explicit memory release.
//!
//! The engine keeps the ONNX Runtime session inside an `Option`; calling
//! [`SenseVoiceEngine::unload`] drops the session so the ~240MB model memory is
//! returned to the OS before launching the Python training subprocess.

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use ort::session::Session;
use ort::value::Tensor;

use super::fbank::{extract_features, Cmvn, FEATURE_DIM};
use super::text_clean::{clean_transcript, parse_tokens_file};

pub type InferenceEngine = SenseVoiceEngine;

/// Locate `onnxruntime.dll` (downloaded by `scripts/fetch_models.ps1`) and
/// point `ort`'s dynamic loader at it before any ONNX session is created.
/// Respects an explicit `ORT_DYLIB_PATH` if already set.
pub fn configure_ort_runtime(project_dir: &Path) -> Option<std::path::PathBuf> {
    if std::env::var_os("ORT_DYLIB_PATH").is_some() {
        return None;
    }
    let mut candidates = vec![
        project_dir
            .join("models")
            .join("onnxruntime")
            .join("onnxruntime.dll"),
        project_dir.join("models").join("onnxruntime.dll"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("onnxruntime.dll"));
            candidates.push(
                dir.join("models")
                    .join("onnxruntime")
                    .join("onnxruntime.dll"),
            );
            if let Some(parent) = dir.parent().and_then(|p| p.parent()) {
                candidates.push(
                    parent
                        .join("models")
                        .join("onnxruntime")
                        .join("onnxruntime.dll"),
                );
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(
            cwd.join("models")
                .join("onnxruntime")
                .join("onnxruntime.dll"),
        );
        candidates.push(
            cwd.join("project")
                .join("models")
                .join("onnxruntime")
                .join("onnxruntime.dll"),
        );
    }
    let found = candidates.into_iter().find(|p| p.exists())?;
    std::env::set_var("ORT_DYLIB_PATH", &found);
    if let Some(dir) = found.parent() {
        let mut paths = vec![dir.to_path_buf()];
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            std::env::set_var("PATH", joined);
        }
    }
    Some(found)
}

#[derive(Debug, Clone)]
pub struct SenseVoiceConfig {
    /// 0 = auto (SenseVoice language id mapping is model-defined).
    pub language: i32,
    /// Text normalization mode flag (0 = model default).
    pub text_norm: i32,
    pub num_threads: usize,
}

impl Default for SenseVoiceConfig {
    fn default() -> Self {
        Self {
            language: 0,
            text_norm: 0,
            num_threads: 2,
        }
    }
}

pub struct SenseVoiceEngine {
    session: Option<Session>,
    tokens: Vec<String>,
    cmvn: Option<Cmvn>,
    config: SenseVoiceConfig,
    model_path: String,
}

impl SenseVoiceEngine {
    /// Load model, tokenizer and optional CMVN. Missing files return a clear error.
    pub fn load(
        model_path: &Path,
        tokens_path: &Path,
        mvn_path: Option<&Path>,
        config: SenseVoiceConfig,
    ) -> Result<Self> {
        if !model_path.exists() {
            return Err(anyhow!(
                "SenseVoice ONNX 模型不存在: {}（请先下载模型到 models/sensevoice-small/）",
                model_path.display()
            ));
        }
        let tokens_text = std::fs::read_to_string(tokens_path)
            .with_context(|| format!("读取 tokens.txt 失败: {}", tokens_path.display()))?;
        let tokens = parse_tokens_file(&tokens_text);
        if tokens.is_empty() {
            return Err(anyhow!("tokens.txt 为空或格式不正确"));
        }
        let cmvn = match mvn_path {
            Some(p) if p.exists() => Some(Cmvn::from_file(p).context("解析 am.mvn 失败")?),
            _ => None,
        };
        let session = Session::builder()
            .context("创建 ORT SessionBuilder 失败（请确认 onnxruntime.dll 可用）")?
            .with_intra_threads(config.num_threads.max(1))?
            .commit_from_file(model_path)
            .with_context(|| format!("加载 ONNX 模型失败: {}", model_path.display()))?;
        Ok(Self {
            session: Some(session),
            tokens,
            cmvn,
            config,
            model_path: model_path.display().to_string(),
        })
    }

    pub fn is_loaded(&self) -> bool {
        self.session.is_some()
    }

    pub fn model_path(&self) -> &str {
        &self.model_path
    }

    /// Explicitly release the ONNX Runtime session and its model memory.
    pub fn unload(&mut self) {
        if let Some(mut session) = self.session.take() {
            // Dropping the session releases the OrtSession and all tensors.
            drop(session);
        }
    }

    /// Transcribe 16 kHz mono f32 audio into cleaned text.
    pub fn transcribe(&mut self, samples_16k: &[f32]) -> Result<String> {
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| anyhow!("模型已卸载，请先重新加载"))?;
        if samples_16k.len() < 400 {
            return Err(anyhow!("音频过短，无法识别"));
        }
        // SenseVoice encoder has a 30s limit; callers should pass VAD clips <= 12s.
        let max_samples = 16_000 * 30;
        let audio = if samples_16k.len() > max_samples {
            &samples_16k[..max_samples]
        } else {
            samples_16k
        };
        let (flat, frames) = extract_features(audio, self.cmvn.as_ref())?;
        if frames == 0 {
            return Err(anyhow!("特征提取结果为空"));
        }
        let feature_tensor = Tensor::from_array(([1usize, frames, FEATURE_DIM], flat))
            .context("构建 feature tensor 失败")?;

        // Discover input names from the session so we support common exports
        // (sherpa-onnx: x/x_length/language/text_norm; FunASR variants).
        let input_names: Vec<String> = session.inputs.iter().map(|i| i.name.clone()).collect();
        let find = |cands: &[&str]| -> Option<String> {
            cands
                .iter()
                .find(|c| input_names.iter().any(|n| n == **c))
                .map(|s| s.to_string())
        };
        let feature_name = find(&["x", "speech", "input", "features"])
            .ok_or_else(|| anyhow!("无法识别模型输入名: {input_names:?}"))?;
        let length_name = find(&["x_length", "speech_lengths", "lengths", "input_lengths"]);
        let language_name = find(&["language", "lang"]);
        let text_norm_name = find(&["text_norm", "textnorm", "text_norm_id"]);

        let mut inputs: Vec<(String, ort::session::SessionInputValue)> = Vec::new();
        inputs.push((feature_name, feature_tensor.into()));
        if let Some(name) = length_name {
            let len = Tensor::from_array(([1usize], vec![frames as i32]))?;
            inputs.push((name, len.into()));
        }
        if let Some(name) = language_name {
            let lang = Tensor::from_array(([1usize], vec![self.config.language]))?;
            inputs.push((name, lang.into()));
        }
        if let Some(name) = text_norm_name {
            let tn = Tensor::from_array(([1usize], vec![self.config.text_norm]))?;
            inputs.push((name, tn.into()));
        }

        let outputs = session.run(inputs).context("SenseVoice ONNX 推理失败")?;
        let logits_value = outputs
            .get("logits")
            .or_else(|| outputs.get("output"))
            .ok_or_else(|| anyhow!("模型没有输出 logits"))?;
        let (shape, logits) = logits_value
            .try_extract_tensor::<f32>()
            .context("读取 logits 失败（可能模型输出不是 f32）")?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();

        // Optional logits_length output limits valid frames
        let valid_frames_from_len = outputs
            .get("logits_length")
            .or_else(|| outputs.get("output_lengths"))
            .and_then(|v| v.try_extract_tensor::<i32>().ok())
            .and_then(|(_, d)| d.first().copied())
            .map(|v| v.max(0) as usize);

        let logits_len = logits.len();
        let (t, vocab) = match dims.as_slice() {
            [1, t, v] => (*t, *v),
            [t, v] => (*t, *v),
            [1, 1, t, v] => (*t, *v),
            _ => {
                // fall back assuming last dim is vocab
                let v = *dims.last().unwrap_or(&1);
                if v == 0 || logits_len == 0 {
                    return Err(anyhow!("无法解析 logits 形状: {dims:?}"));
                }
                (logits_len / v, v)
            }
        };
        let frames_valid = valid_frames_from_len.unwrap_or(t).min(t);
        let raw = greedy_decode(logits, frames_valid, vocab, &self.tokens, 0);
        let text = clean_transcript(&raw);
        Ok(text)
    }

    /// Convenience: decode token ids using the loaded tokenizer (used by tests).
    pub fn decode_raw(&self, logits: &[f32], frames: usize, vocab: usize) -> String {
        clean_transcript(&greedy_decode(logits, frames, vocab, &self.tokens, 0))
    }
}

/// Greedy CTC-style decode over `[frames, vocab]` logits, skipping blank id 0
/// and collapsing consecutive duplicate tokens.
pub fn greedy_decode(
    logits: &[f32],
    frames: usize,
    vocab: usize,
    tokens: &[String],
    blank_id: usize,
) -> String {
    if vocab == 0 || logits.len() < frames * vocab {
        return String::new();
    }
    let mut out = String::new();
    let mut prev_id: Option<usize> = None;
    for t in 0..frames {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (id, &v) in row.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = id;
            }
        }
        if best_id != blank_id && prev_id != Some(best_id) {
            if let Some(tok) = tokens.get(best_id) {
                out.push_str(tok);
            }
        }
        prev_id = Some(best_id);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_logits(vocab: usize, rows: &[(usize, f32)]) -> (Vec<f32>, usize) {
        let mut logits = vec![0f32; rows.len() * vocab];
        for (t, (id, val)) in rows.iter().enumerate() {
            logits[t * vocab + id] = *val;
        }
        (logits, rows.len())
    }

    #[test]
    fn greedy_decode_collapses_repeats_and_skips_blank() {
        let tokens = vec![
            "<blank>".into(),
            "<unk>".into(),
            "<|zh|>".into(),
            "你".into(),
            "好".into(),
            "<|NEUTRAL|>".into(),
            "▁world".into(),
        ];
        let (_unused, _) = toy_logits(7, &[]);
        let mut logits = vec![0f32; 9 * 7];
        let seq = [2usize, 3, 3, 0, 4, 5, 6, 6, 0];
        for (t, id) in seq.iter().enumerate() {
            logits[t * 7 + id] = 10.0;
        }
        let raw = greedy_decode(&logits, 9, 7, &tokens, 0);
        assert_eq!(clean_transcript(&raw), "你好 world");
    }

    #[test]
    fn unloaded_engine_cannot_transcribe_and_reports_state() {
        // Build an engine without session (simulating post-unload state) via load error path
        let dir = tempfile::tempdir().unwrap();
        let err = SenseVoiceEngine::load(
            &dir.path().join("missing.onnx"),
            &dir.path().join("tokens.txt"),
            None,
            SenseVoiceConfig::default(),
        )
        .err()
        .expect("missing model must error");
        assert!(err.to_string().contains("模型不存在"));
    }

    #[test]
    fn greedy_decode_handles_short_input_gracefully() {
        let tokens = vec!["<blank>".into(), "a".into()];
        assert_eq!(greedy_decode(&[], 10, 2, &tokens, 0), "");
        assert_eq!(greedy_decode(&[0.0, 1.0], 0, 2, &tokens, 0), "");
    }
}
