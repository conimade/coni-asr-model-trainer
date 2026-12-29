//! Project state machine and crash-safe storage.

pub mod machine;
pub mod storage;

pub use machine::{
    AudioClipItem, ClipSource, CpuSafeTrainConfig, ProjectManifest, WizardStage,
    DEFAULT_TOTAL_EPOCHS, MIN_RETAINED_SPEECH_MS, TARGET_SPEECH_MS,
};
pub use storage::{
    atomic_write, load_manifest, load_or_default, save_manifest, save_manifest_with_backup,
    StorageError, MANIFEST_FILE,
};
