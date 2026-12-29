//! UI-independent application model shared between the Win32 UI thread and the
//! Tokio backend worker.

use std::path::{Path, PathBuf};

use crate::state::{
    load_or_default, save_manifest_with_backup, ProjectManifest, WizardStage, TARGET_SPEECH_MS,
};

/// 16GB pure-CPU training progress snapshot.
#[derive(Debug, Clone, Default)]
pub struct TrainingUiState {
    pub running: bool,
    pub paused: bool,
    pub epoch: u32,
    pub total_epochs: u32,
    pub step: u32,
    pub total_steps: u32,
    pub loss: Option<f32>,
    pub log_lines: Vec<String>,
    pub export_running: bool,
    pub export_done: bool,
    pub error: Option<String>,
}

/// Stage 4 AB comparison results for the latest utterance.
#[derive(Debug, Clone, Default)]
pub struct AbUiState {
    pub source_label: String,
    pub baseline_text: String,
    pub finetuned_text: String,
    pub running: bool,
    pub is_accepted: bool,
    pub recording: bool,
}

/// Stage 5 export result.
#[derive(Debug, Clone, Default)]
pub struct ExportUiState {
    pub running: bool,
    pub last_dir: String,
    pub last_summary: String,
}

/// A single Stage 2 review row for rendering.
#[derive(Debug, Clone)]
pub struct ReviewRow {
    pub id: String,
    pub text: String,
    pub duration_ms: u64,
    pub source: &'static str,
    pub verified: bool,
    pub discarded: bool,
}

/// All mutable application state. Guarded by a mutex; mutated by the worker
/// thread and read by the UI paint routine.
pub struct AppModel {
    pub project_dir: PathBuf,
    pub manifest: ProjectManifest,
    pub status: String,
    pub error: Option<String>,

    // Stage 1
    pub prompt_index: usize,
    pub prompt_text: String,
    pub is_recording: bool,
    pub recording_elapsed_ms: u64,
    pub rms_db: f32,
    pub import_running: bool,
    pub last_record_ok: Option<bool>,
    /// false = teleprompter reading (prompt+verified), true = free-form recording.
    pub free_record_mode: bool,

    // Stage 2
    pub selected_clip: Option<String>,
    pub only_unverified: bool,
    pub edit_text: String,
    pub edit_dirty: bool,
    pub tag: u32,

    // Stage 3
    pub training: TrainingUiState,

    // Stage 4 / 5
    pub ab: AbUiState,
    pub export: ExportUiState,

    /// Whether the ONNX engine is currently loaded (for memory display).
    pub inference_loaded: bool,
}

impl AppModel {
    pub fn load(project_dir: &Path) -> Result<Self, String> {
        let manifest = load_or_default(project_dir).map_err(|e| e.to_string())?;
        let mut m = Self {
            project_dir: project_dir.to_path_buf(),
            manifest,
            status: "就绪".into(),
            error: None,
            prompt_index: 0,
            prompt_text: String::new(),
            is_recording: false,
            recording_elapsed_ms: 0,
            rms_db: -90.0,
            import_running: false,
            last_record_ok: None,
            free_record_mode: false,
            selected_clip: None,
            only_unverified: true,
            edit_text: String::new(),
            edit_dirty: false,
            tag: 0,
            training: TrainingUiState::default(),
            ab: AbUiState::default(),
            export: ExportUiState::default(),
            inference_loaded: false,
        };
        m.prompt_text = m.current_prompt().unwrap_or_default();
        m.ensure_stage_defaults();
        Ok(m)
    }

    pub fn save(&mut self) -> Result<(), String> {
        save_manifest_with_backup(&self.project_dir, &self.manifest)
            .map_err(|e| {
                self.error = Some(format!("保存失败: {e}"));
                self.error.clone().unwrap()
            })
    }

    fn ensure_stage_defaults(&mut self) {
        match &self.manifest.stage {
            WizardStage::DataCollection { .. } => {
                if self.prompt_text.is_empty() {
                    self.prompt_text = self.current_prompt().unwrap_or_default();
                }
            }
            WizardStage::SegmentAndReview { .. } => {
                if self.selected_clip.is_none() {
                    self.select_next_clip();
                }
            }
            WizardStage::FineTuning {
                total_epochs, ..
            } => {
                if self.training.total_epochs == 0 {
                    self.training.total_epochs = *total_epochs;
                }
            }
            _ => {}
        }
    }

    /// Built-in prompting corpus. Kept in memory so the app works offline.
    pub fn corpus() -> &'static [&'static str] {
        &[
            "今天天气不错，我们一起去公园散步吧。",
            "请帮我设置明天早上七点半的闹钟。",
            "人工智能正在改变我们的工作和生活方式。",
            "请把这份文件的第三页和第五页打印出来。",
            "这个项目需要在周五之前完成初步测试。",
            "我想预订一张从北京到上海的高铁车票。",
            "请打开客厅的灯，并把空调温度调到二十六度。",
            "他的手机号码是幺三八零零一三八零零零。",
            "会议改到下午三点，地点在三楼第二会议室。",
            "请用中文和英文分别介绍一下你自己。",
            "语音识别模型需要高质量的标注数据。",
            "请在下午五点前把会议纪要发送给所有同事。",
            "导航到最近的加油站，然后找一家餐厅。",
            "今天我要练习一些专业术语，比如向量机, 神经网络和梯度下降。",
            "请提醒我下周三下午两点去医院复查。",
            "打开浏览器，搜索最近的天气预报。",
            "这道菜需要盐、糖、酱油和少许胡椒粉。",
            "把音量调小一点，孩子正在睡觉。",
            "明天的航班是上午十点四十分起飞。",
            "我想给妈妈发一条语音消息，祝她生日快乐。",
        ]
    }

    pub fn current_prompt(&self) -> Option<String> {
        let c = Self::corpus();
        Some(c[self.prompt_index % c.len()].to_string())
    }

    pub fn next_prompt(&mut self) {
        let c = Self::corpus();
        self.prompt_index = (self.prompt_index + 1) % c.len();
        self.prompt_text = c[self.prompt_index].to_string();
    }

    pub fn valid_speech_ms(&self) -> u64 {
        match &self.manifest.stage {
            WizardStage::DataCollection { valid_speech_ms, .. } => *valid_speech_ms,
            _ => self.manifest.retained_speech_ms(),
        }
    }

    pub fn progress_label(&self) -> String {
        let ms = self.valid_speech_ms();
        let secs = ms / 1000;
        format!("{:02}:{:02} / 45:00", secs / 60, secs % 60)
    }

    pub fn progress_fraction(&self) -> f32 {
        let target = match &self.manifest.stage {
            WizardStage::DataCollection { target_ms, .. } => (*target_ms).max(1),
            _ => TARGET_SPEECH_MS,
        };
        (self.valid_speech_ms() as f32 / target as f32).clamp(0.0, 1.0)
    }

    /// Navigate forward if the current stage gate unlocks it.
    pub fn next(&mut self) -> bool {
        if !self.manifest.stage.can_proceed() {
            self.status = "当前阶段门禁未满足，无法进入下一步".into();
            return false;
        }
        if self.manifest.try_advance() {
            self.ensure_stage_defaults();
            let _ = self.save();
            self.status = format!("进入阶段 {}", self.manifest.stage.index());
            true
        } else {
            false
        }
    }

    pub fn prev(&mut self) -> bool {
        if self.manifest.go_back() {
            self.ensure_stage_defaults();
            let _ = self.save();
            self.status = format!("返回阶段 {}", self.manifest.stage.index());
            true
        } else {
            false
        }
    }

    /// Hidden developer shortcut (Ctrl+Shift+Right): bypass gate and jump forward.
    pub fn debug_skip(&mut self) -> bool {
        let idx = self.manifest.stage.index();
        if idx >= 5 {
            return false;
        }
        let total_epochs = self.manifest.train_config.num_train_epochs;
        let next_stage = match idx {
            1 => WizardStage::SegmentAndReview {
                total_active_clips: 0,
                verified_clips: 0,
                valid_speech_ms: 0,
            },
            2 => WizardStage::FineTuning {
                current_epoch: 0,
                total_epochs,
                current_step: 0,
                total_steps: 0,
                last_loss: None,
                is_completed: true,
            },
            3 => WizardStage::AbTesting {
                finetuned_onnx_path: self
                    .project_dir
                    .join("exports")
                    .join("model_quant.onnx")
                    .to_string_lossy()
                    .into(),
                is_accepted: true,
            },
            _ => WizardStage::Exported {
                export_dir: self.project_dir.join("exports").to_string_lossy().into(),
            },
        };
        self.manifest.stage = next_stage;
        self.manifest.refresh_stage_counters();
        self.ensure_stage_defaults();
        let _ = self.save();
        self.status = format!("[调试] 跳转到阶段 {}", self.manifest.stage.index());
        true
    }

    // ---------- Stage 2 review helpers ----------

    pub fn review_rows(&self) -> Vec<ReviewRow> {
        self.manifest
            .clips
            .iter()
            .filter(|c| !self.only_unverified || !c.is_verified)
            .filter(|c| !c.is_discarded)
            .map(|c| ReviewRow {
                id: c.id.clone(),
                text: c.text.clone(),
                duration_ms: c.duration_ms,
                source: match c.source {
                    crate::state::ClipSource::PromptRead => "提词跟读",
                    crate::state::ClipSource::FreeRecord => "自由录音",
                    crate::state::ClipSource::Imported => "外部导入",
                },
                verified: c.is_verified,
                discarded: c.is_discarded,
            })
            .collect()
    }

    pub fn select_next_clip(&mut self) {
        let rows = self.review_rows();
        if rows.is_empty() {
            // fall back to any active clip
            if let Some(c) = self.manifest.clips.iter().find(|c| !c.is_discarded) {
                self.selected_clip = Some(c.id.clone());
                self.edit_text = c.text.clone();
            } else {
                self.selected_clip = None;
                self.edit_text.clear();
            }
            self.edit_dirty = false;
            return;
        }
        let next_id = match &self.selected_clip {
            Some(cur) => {
                let idx = rows.iter().position(|r| &r.id == cur);
                match idx {
                    Some(i) if i + 1 < rows.len() => Some(rows[i + 1].id.clone()),
                    _ => rows.first().map(|r| r.id.clone()),
                }
            }
            None => rows.first().map(|r| r.id.clone()),
        };
        if let Some(id) = next_id {
            self.select_clip(&id);
        }
    }

    pub fn select_clip(&mut self, id: &str) {
        if let Some(c) = self.manifest.find_clip(id) {
            self.selected_clip = Some(c.id.clone());
            self.edit_text = c.text.clone();
            self.edit_dirty = false;
        }
    }

    pub fn step_selection(&mut self, delta: i32) {
        let rows = self.review_rows();
        if rows.is_empty() {
            return;
        }
        let idx = self
            .selected_clip
            .as_ref()
            .and_then(|id| rows.iter().position(|r| &r.id == id))
            .unwrap_or(0) as i32;
        let next = (idx + delta).clamp(0, rows.len() as i32 - 1) as usize;
        self.select_clip(&rows[next].id);
    }

    /// Confirm edited text (Enter): save, mark verified, advance to next unverified.
    pub fn confirm_current_clip(&mut self) -> Result<bool, String> {
        let Some(id) = self.selected_clip.clone() else {
            return Ok(false);
        };
        let text = self.edit_text.trim().to_string();
        if text.is_empty() {
            self.error = Some("文本为空，无法确认".into());
            return Ok(false);
        }
        if !self.manifest.verify_clip(&id, text) {
            return Ok(false);
        }
        self.edit_dirty = false;
        self.save()?;
        self.select_next_clip();
        self.status = format!("已确认 {id}");
        Ok(true)
    }

    /// Discard the currently selected noisy clip and recompute counters.
    pub fn discard_current_clip(&mut self) -> Result<bool, String> {
        let Some(id) = self.selected_clip.clone() else {
            return Ok(false);
        };
        if !self.manifest.discard_clip(&id) {
            return Ok(false);
        }
        self.edit_dirty = false;
        self.save()?;
        self.select_next_clip();
        self.status = format!("已废弃 {id}");
        Ok(true)
    }

    /// Type a Unicode character into the review text box.
    pub fn edit_push_char(&mut self, ch: char) {
        if ch == '\r' || ch == '\n' {
            return;
        }
        self.edit_text.push(ch);
        self.edit_dirty = true;
    }

    pub fn edit_backspace(&mut self) {
        if self.edit_text.pop().is_some() {
            self.edit_dirty = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{AudioClipItem, ClipSource};

    fn test_model() -> AppModel {
        let dir = tempfile::tempdir().unwrap();
        // keep dir alive by leaking TempDir path into a normal path under another temp root
        let project = std::env::temp_dir().join(format!(
            "svas_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = dir;
        let mut m = AppModel::load(&project).unwrap();
        m.project_dir = project;
        m
    }

    fn add_clip(m: &mut AppModel, id: &str, ms: u64, verified: bool) {
        m.manifest.add_clip(AudioClipItem {
            id: id.into(),
            wav_rel_path: format!("wavs/{id}.wav"),
            duration_ms: ms,
            text: format!("文本{id}"),
            source: if verified {
                ClipSource::PromptRead
            } else {
                ClipSource::FreeRecord
            },
            is_verified: verified,
            is_discarded: false,
            created_at_ts: 0,
        });
    }

    #[test]
    fn next_is_blocked_until_gate_then_advances_and_persists() {
        let mut m = test_model();
        add_clip(&mut m, "clip_0001", 2_699_999, true);
        m.manifest.refresh_stage_counters();
        assert!(!m.next());
        assert_eq!(m.manifest.stage.index(), 1);

        add_clip(&mut m, "clip_0002", 1, true);
        m.manifest.refresh_stage_counters();
        assert!(m.next());
        assert_eq!(m.manifest.stage.index(), 2);

        // reload from disk confirms persistence
        let reloaded = AppModel::load(&m.project_dir).unwrap();
        assert_eq!(reloaded.manifest.stage.index(), 2);
        let _ = std::fs::remove_dir_all(&m.project_dir);
    }

    #[test]
    fn prev_navigation_restores_stage() {
        let mut m = test_model();
        add_clip(&mut m, "clip_0001", 2_700_000, true);
        m.manifest.refresh_stage_counters();
        assert!(m.next());
        m.prev();
        assert_eq!(m.manifest.stage.index(), 1);
        assert!(!m.prev());
        let _ = std::fs::remove_dir_all(&m.project_dir);
    }

    #[test]
    fn debug_skip_bypasses_all_stages() {
        let mut m = test_model();
        for expected in 2..=5 {
            assert!(m.debug_skip());
            assert_eq!(m.manifest.stage.index(), expected);
        }
        assert!(!m.debug_skip());
        let _ = std::fs::remove_dir_all(&m.project_dir);
    }

    #[test]
    fn review_confirm_saves_and_advances() {
        let mut m = test_model();
        add_clip(&mut m, "clip_0001", 1000, false);
        add_clip(&mut m, "clip_0002", 1000, false);
        m.manifest.stage = WizardStage::SegmentAndReview {
            total_active_clips: 2,
            verified_clips: 0,
            valid_speech_ms: 2000,
        };
        m.manifest.refresh_stage_counters();
        m.select_clip("clip_0001");
        m.edit_text = "修正后的文本".into();
        assert!(m.confirm_current_clip().unwrap());
        assert_eq!(
            m.manifest.find_clip("clip_0001").unwrap().text,
            "修正后的文本"
        );
        assert_eq!(m.selected_clip.as_deref(), Some("clip_0002"));
        let reloaded = AppModel::load(&m.project_dir).unwrap();
        assert!(reloaded.manifest.find_clip("clip_0001").unwrap().is_verified);
        let _ = std::fs::remove_dir_all(&m.project_dir);
    }
}
