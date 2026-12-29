//! Five-stage wizard state machine and gatekeeper rules.

use serde::{Deserialize, Serialize};

/// Stage 1 hard gate: 45 minutes of verified effective speech.
pub const TARGET_SPEECH_MS: u64 = 45 * 60 * 1000;
/// Stage 2 hard gate: at least 40 minutes of retained speech after discarding.
pub const MIN_RETAINED_SPEECH_MS: u64 = 40 * 60 * 1000;
/// Default number of fine-tuning epochs.
pub const DEFAULT_TOTAL_EPOCHS: u32 = 3;

/// Where an audio clip came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipSource {
    /// Stage 1 teleprompter reading (standard text known, verified by default).
    PromptRead,
    /// Stage 1 free-form recording (needs Stage 2 draft + review).
    FreeRecord,
    /// Split from an imported audio file (needs Stage 2 draft + review).
    Imported,
}

/// One persisted audio clip entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioClipItem {
    pub id: String,
    pub wav_rel_path: String,
    pub duration_ms: u64,
    pub text: String,
    pub source: ClipSource,
    pub is_verified: bool,
    pub is_discarded: bool,
    pub created_at_ts: u64,
}

impl AudioClipItem {
    /// A clip contributes to retained speech iff not discarded.
    pub fn is_active(&self) -> bool {
        !self.is_discarded
    }

    /// A clip is usable for training iff verified and not discarded.
    pub fn is_trainable(&self) -> bool {
        self.is_verified && !self.is_discarded
    }
}

/// 16GB pure-CPU safe fine-tuning preset. Defaults match TECH_SPEC §5.3.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuSafeTrainConfig {
    pub base_model: String,
    pub lora_rank: u32,
    pub lora_alpha: u32,
    pub lora_dropout: f32,
    pub per_device_train_batch_size: u32,
    pub gradient_accumulation_steps: u32,
    pub dataloader_num_workers: u32,
    pub learning_rate: f64,
    pub num_train_epochs: u32,
    pub save_steps: u32,
    pub max_threads: u32,
    pub auto_sleep_after_training: bool,
}

impl Default for CpuSafeTrainConfig {
    fn default() -> Self {
        Self {
            base_model: "iic/SenseVoiceSmall".to_string(),
            lora_rank: 8,
            lora_alpha: 16,
            lora_dropout: 0.05,
            per_device_train_batch_size: 1,
            gradient_accumulation_steps: 8,
            dataloader_num_workers: 0,
            learning_rate: 2e-4,
            num_train_epochs: DEFAULT_TOTAL_EPOCHS,
            save_steps: 50,
            max_threads: 4,
            auto_sleep_after_training: false,
        }
    }
}

/// The wizard stage with the data required for its gate check.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WizardStage {
    /// Stage 1: collect >= 45 min of effective speech.
    DataCollection {
        valid_speech_ms: u64,
        target_ms: u64,
    },
    /// Stage 2: review all clips, keep >= 40 min.
    SegmentAndReview {
        total_active_clips: usize,
        verified_clips: usize,
        valid_speech_ms: u64,
    },
    /// Stage 3: low-load local LoRA fine-tuning.
    FineTuning {
        current_epoch: u32,
        total_epochs: u32,
        current_step: u32,
        total_steps: u32,
        last_loss: Option<f32>,
        is_completed: bool,
    },
    /// Stage 4: dual-model AB comparison.
    AbTesting {
        finetuned_onnx_path: String,
        is_accepted: bool,
    },
    /// Stage 5: delivery package exported.
    Exported { export_dir: String },
}

impl Default for WizardStage {
    fn default() -> Self {
        Self::DataCollection {
            valid_speech_ms: 0,
            target_ms: TARGET_SPEECH_MS,
        }
    }
}

impl WizardStage {
    /// Human-readable stage number (1..=5).
    pub fn index(&self) -> usize {
        match self {
            Self::DataCollection { .. } => 1,
            Self::SegmentAndReview { .. } => 2,
            Self::FineTuning { .. } => 3,
            Self::AbTesting { .. } => 4,
            Self::Exported { .. } => 5,
        }
    }

    /// Title shown in the top navigation bar.
    pub fn title(&self) -> &'static str {
        match self {
            Self::DataCollection { .. } => "语料积累",
            Self::SegmentAndReview { .. } => "切分校对",
            Self::FineTuning { .. } => "低负载微调",
            Self::AbTesting { .. } => "AB 对比验收",
            Self::Exported { .. } => "打包交付",
        }
    }

    /// Gate check deciding whether the "Next" button is enabled.
    pub fn can_proceed(&self) -> bool {
        match self {
            WizardStage::DataCollection {
                valid_speech_ms,
                target_ms,
            } => valid_speech_ms >= target_ms,
            WizardStage::SegmentAndReview {
                total_active_clips,
                verified_clips,
                valid_speech_ms,
            } => {
                *total_active_clips > 0
                    && verified_clips == total_active_clips
                    && *valid_speech_ms >= MIN_RETAINED_SPEECH_MS
            }
            WizardStage::FineTuning { is_completed, .. } => *is_completed,
            WizardStage::AbTesting { is_accepted, .. } => *is_accepted,
            WizardStage::Exported { .. } => false,
        }
    }

    /// Whether the user may navigate backwards from this stage.
    pub fn can_go_back(&self) -> bool {
        self.index() > 1
    }
}

/// Root `project.json` manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub version: String,
    pub project_name: String,
    pub stage: WizardStage,
    pub clips: Vec<AudioClipItem>,
    pub train_config: CpuSafeTrainConfig,
}

impl Default for ProjectManifest {
    fn default() -> Self {
        Self::new("我的专属语音模型")
    }
}

impl ProjectManifest {
    pub fn new(project_name: impl Into<String>) -> Self {
        Self {
            version: crate::APP_VERSION.to_string(),
            project_name: project_name.into(),
            stage: WizardStage::DataCollection {
                valid_speech_ms: 0,
                target_ms: TARGET_SPEECH_MS,
            },
            clips: Vec::new(),
            train_config: CpuSafeTrainConfig::default(),
        }
    }

    /// Sum of effective speech ms across non-discarded clips.
    pub fn retained_speech_ms(&self) -> u64 {
        self.clips
            .iter()
            .filter(|c| c.is_active())
            .map(|c| c.duration_ms)
            .sum()
    }

    /// Sum of verified + non-discarded clips (what training may consume).
    pub fn trainable_speech_ms(&self) -> u64 {
        self.clips
            .iter()
            .filter(|c| c.is_trainable())
            .map(|c| c.duration_ms)
            .sum()
    }

    pub fn active_clip_count(&self) -> usize {
        self.clips.iter().filter(|c| c.is_active()).count()
    }

    pub fn verified_active_clip_count(&self) -> usize {
        self.clips.iter().filter(|c| c.is_trainable()).count()
    }

    /// Generate the next sequential clip id (`clip_0001`, ...).
    pub fn next_clip_id(&self) -> String {
        let max = self
            .clips
            .iter()
            .filter_map(|c| c.id.strip_prefix("clip_").and_then(|n| n.parse::<u32>().ok()))
            .max()
            .unwrap_or(0);
        format!("clip_{:04}", max + 1)
    }

    pub fn find_clip(&self, id: &str) -> Option<&AudioClipItem> {
        self.clips.iter().find(|c| c.id == id)
    }

    pub fn find_clip_mut(&mut self, id: &str) -> Option<&mut AudioClipItem> {
        self.clips.iter_mut().find(|c| c.id == id)
    }

    /// Add a clip and update Stage 1 counters. Keeps the stage gate in sync.
    pub fn add_clip(&mut self, clip: AudioClipItem) {
        self.clips.push(clip);
        self.refresh_stage_counters();
    }

    /// Mark a clip verified with reviewed text.
    pub fn verify_clip(&mut self, id: &str, text: String) -> bool {
        if let Some(clip) = self.find_clip_mut(id) {
            clip.text = text;
            clip.is_verified = true;
            self.refresh_stage_counters();
            true
        } else {
            false
        }
    }

    /// Mark a clip discarded (soft delete) and refresh counters.
    pub fn discard_clip(&mut self, id: &str) -> bool {
        if let Some(clip) = self.find_clip_mut(id) {
            clip.is_discarded = true;
            clip.is_verified = false;
            self.refresh_stage_counters();
            true
        } else {
            false
        }
    }

    /// Recompute derived stage counters from `clips` without changing the stage.
    pub fn refresh_stage_counters(&mut self) {
        let active_ms = self.retained_speech_ms();
        let active_count = self.active_clip_count();
        let trainable_count = self.verified_active_clip_count();
        match &mut self.stage {
            WizardStage::DataCollection { valid_speech_ms, .. } => {
                *valid_speech_ms = active_ms;
            }
            WizardStage::SegmentAndReview {
                total_active_clips,
                verified_clips,
                valid_speech_ms,
            } => {
                *total_active_clips = active_count;
                *verified_clips = trainable_count;
                *valid_speech_ms = active_ms;
            }
            _ => {}
        }
    }

    /// Advance to the next stage if the current gate is satisfied.
    pub fn try_advance(&mut self) -> bool {
        if !self.stage.can_proceed() {
            return false;
        }
        let total_epochs = self.train_config.num_train_epochs;
        let next = match &self.stage {
            WizardStage::DataCollection { .. } => {
                self.stage = WizardStage::SegmentAndReview {
                    total_active_clips: 0,
                    verified_clips: 0,
                    valid_speech_ms: 0,
                };
                self.refresh_stage_counters();
                return true;
            }
            WizardStage::SegmentAndReview { .. } => WizardStage::FineTuning {
                current_epoch: 0,
                total_epochs,
                current_step: 0,
                total_steps: 0,
                last_loss: None,
                is_completed: false,
            },
            WizardStage::FineTuning { .. } => WizardStage::AbTesting {
                finetuned_onnx_path: String::new(),
                is_accepted: false,
            },
            WizardStage::AbTesting { .. } => WizardStage::Exported {
                export_dir: String::new(),
            },
            WizardStage::Exported { .. } => return false,
        };
        self.stage = next;
        true
    }

    /// Step back to the previous stage. Any stage can be revisited; counters are refreshed.
    pub fn go_back(&mut self) -> bool {
        let total_epochs = self.train_config.num_train_epochs;
        let prev = match &self.stage {
            WizardStage::DataCollection { .. } => return false,
            WizardStage::SegmentAndReview { .. } => WizardStage::DataCollection {
                valid_speech_ms: self.retained_speech_ms(),
                target_ms: TARGET_SPEECH_MS,
            },
            WizardStage::FineTuning { .. } => WizardStage::SegmentAndReview {
                total_active_clips: 0,
                verified_clips: 0,
                valid_speech_ms: 0,
            },
            WizardStage::AbTesting { .. } => WizardStage::FineTuning {
                current_epoch: 0,
                total_epochs,
                current_step: 0,
                total_steps: 0,
                last_loss: None,
                is_completed: false,
            },
            WizardStage::Exported { .. } => WizardStage::AbTesting {
                finetuned_onnx_path: String::new(),
                is_accepted: false,
            },
        };
        self.stage = prev;
        self.refresh_stage_counters();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(id: &str, ms: u64, verified: bool) -> AudioClipItem {
        AudioClipItem {
            id: id.into(),
            wav_rel_path: format!("wavs/{id}.wav"),
            duration_ms: ms,
            text: "测试".into(),
            source: ClipSource::PromptRead,
            is_verified: verified,
            is_discarded: false,
            created_at_ts: 0,
        }
    }

    #[test]
    fn stage1_gate_boundary_2699999_locked() {
        let stage = WizardStage::DataCollection {
            valid_speech_ms: 2_699_999,
            target_ms: TARGET_SPEECH_MS,
        };
        assert!(!stage.can_proceed());
    }

    #[test]
    fn stage1_gate_boundary_2700000_unlocked() {
        let stage = WizardStage::DataCollection {
            valid_speech_ms: 2_700_000,
            target_ms: TARGET_SPEECH_MS,
        };
        assert!(stage.can_proceed());
    }

    #[test]
    fn stage2_gate_requires_all_verified_and_40min() {
        let ok = WizardStage::SegmentAndReview {
            total_active_clips: 10,
            verified_clips: 10,
            valid_speech_ms: 2_400_000,
        };
        assert!(ok.can_proceed());

        let unverified = WizardStage::SegmentAndReview {
            total_active_clips: 10,
            verified_clips: 9,
            valid_speech_ms: 2_400_000,
        };
        assert!(!unverified.can_proceed());

        let too_short = WizardStage::SegmentAndReview {
            total_active_clips: 10,
            verified_clips: 10,
            valid_speech_ms: 2_399_999,
        };
        assert!(!too_short.can_proceed());

        let empty = WizardStage::SegmentAndReview {
            total_active_clips: 0,
            verified_clips: 0,
            valid_speech_ms: 2_400_000,
        };
        assert!(!empty.can_proceed());
    }

    #[test]
    fn stage3_stage4_stage5_gates() {
        assert!(!WizardStage::FineTuning {
            current_epoch: 3,
            total_epochs: 3,
            current_step: 10,
            total_steps: 10,
            last_loss: Some(0.1),
            is_completed: false,
        }
        .can_proceed());
        assert!(WizardStage::FineTuning {
            current_epoch: 3,
            total_epochs: 3,
            current_step: 10,
            total_steps: 10,
            last_loss: Some(0.1),
            is_completed: true,
        }
        .can_proceed());
        assert!(!WizardStage::AbTesting {
            finetuned_onnx_path: "x".into(),
            is_accepted: false,
        }
        .can_proceed());
        assert!(WizardStage::AbTesting {
            finetuned_onnx_path: "x".into(),
            is_accepted: true,
        }
        .can_proceed());
        assert!(!WizardStage::Exported {
            export_dir: "x".into(),
        }
        .can_proceed());
    }

    #[test]
    fn manifest_counters_and_advance() {
        let mut m = ProjectManifest::default();
        m.add_clip(clip("clip_0001", 1_500_000, true));
        // still locked
        assert!(!m.try_advance());
        m.add_clip(clip("clip_0002", 1_200_000, true));
        assert!(m.stage.can_proceed());
        assert!(m.try_advance());
        match &m.stage {
            WizardStage::SegmentAndReview {
                total_active_clips,
                verified_clips,
                valid_speech_ms,
            } => {
                assert_eq!(*total_active_clips, 2);
                assert_eq!(*verified_clips, 2);
                assert_eq!(*valid_speech_ms, 2_700_000);
            }
            other => panic!("unexpected stage {other:?}"),
        }
        // discard one clip -> gate relocks
        assert!(m.discard_clip("clip_0002"));
        assert!(!m.stage.can_proceed());
        assert!(m.go_back());
        assert!(matches!(m.stage, WizardStage::DataCollection { .. }));
    }

    #[test]
    fn clip_ids_increment_sequentially() {
        let mut m = ProjectManifest::default();
        assert_eq!(m.next_clip_id(), "clip_0001");
        m.add_clip(clip("clip_0001", 1000, true));
        assert_eq!(m.next_clip_id(), "clip_0002");
        m.add_clip(clip("clip_0009", 1000, true));
        assert_eq!(m.next_clip_id(), "clip_0010");
    }
}
