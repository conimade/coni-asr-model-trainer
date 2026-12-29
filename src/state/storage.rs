//! Crash-safe atomic persistence for `project.json`.
//!
//! Write protocol: serialize -> `project.json.tmp` -> `sync_all` -> rename over
//! `project.json`. A crash at any point leaves either the old or new complete file.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use super::machine::ProjectManifest;

pub const MANIFEST_FILE: &str = "project.json";
pub const MANIFEST_TMP_FILE: &str = "project.json.tmp";
/// Backup kept when the main manifest is unreadable, so user data is never destroyed.
pub const MANIFEST_BACKUP_FILE: &str = "project.json.bak";

#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("manifest is corrupted: {0}")]
    Corrupt(String),
}

fn io_err(path: &Path) -> impl FnOnce(io::Error) -> StorageError + '_ {
    move |source| StorageError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Atomic write of arbitrary bytes to `path`: tmp -> fsync -> rename.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), StorageError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(io_err(parent))?;
        }
    }
    let tmp = tmp_path_for(path);
    {
        let mut f = File::create(&tmp).map_err(io_err(&tmp))?;
        f.write_all(bytes).map_err(io_err(&tmp))?;
        f.flush().map_err(io_err(&tmp))?;
        f.sync_all().map_err(io_err(&tmp))?;
    }
    // On Windows std::fs::rename uses MoveFileEx(REPLACE_EXISTING) and is atomic on NTFS.
    fs::rename(&tmp, path).map_err(io_err(path))?;
    Ok(())
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Save `manifest` atomically to `<project_dir>/project.json`.
pub fn save_manifest(project_dir: &Path, manifest: &ProjectManifest) -> Result<(), StorageError> {
    fs::create_dir_all(project_dir).map_err(io_err(project_dir))?;
    let json = serde_json::to_vec_pretty(manifest)
        .map_err(|e| StorageError::Corrupt(format!("serialize: {e}")))?;
    let path = project_dir.join(MANIFEST_FILE);
    atomic_write(&path, &json)
}

/// Load `<project_dir>/project.json`, returning `Ok(None)` when it does not exist yet.
///
/// If the main file is corrupted but a `.tmp`/`.bak` exists, recovery is attempted;
/// corrupted data is never silently overwritten.
pub fn load_manifest(project_dir: &Path) -> Result<Option<ProjectManifest>, StorageError> {
    let path = project_dir.join(MANIFEST_FILE);
    if !path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&path).map_err(io_err(&path))?;
    match serde_json::from_slice::<ProjectManifest>(&bytes) {
        Ok(m) => Ok(Some(m)),
        Err(primary_err) => {
            // Try backup entries without modifying the corrupt primary.
            for alt in [MANIFEST_BACKUP_FILE, MANIFEST_TMP_FILE] {
                let alt_path = project_dir.join(alt);
                if let Ok(bytes) = fs::read(&alt_path) {
                    if let Ok(m) = serde_json::from_slice::<ProjectManifest>(&bytes) {
                        return Ok(Some(m));
                    }
                }
            }
            Err(StorageError::Corrupt(format!(
                "{}: {primary_err}",
                path.display()
            )))
        }
    }
}

/// Load existing manifest or create a fresh default one (without writing it yet).
pub fn load_or_default(project_dir: &Path) -> Result<ProjectManifest, StorageError> {
    Ok(load_manifest(project_dir)?.unwrap_or_default())
}

/// Save plus keep a last-known-good backup copy (`project.json.bak`) via atomic write.
pub fn save_manifest_with_backup(
    project_dir: &Path,
    manifest: &ProjectManifest,
) -> Result<(), StorageError> {
    let json = serde_json::to_vec_pretty(manifest)
        .map_err(|e| StorageError::Corrupt(format!("serialize: {e}")))?;
    let backup = project_dir.join(MANIFEST_BACKUP_FILE);
    atomic_write(&backup, &json)?;
    save_manifest(project_dir, manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::machine::{ClipSource, WizardStage};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_manifest() -> ProjectManifest {
        let mut m = ProjectManifest::new("重启恢复测试");
        m.stage = WizardStage::SegmentAndReview {
            total_active_clips: 1,
            verified_clips: 1,
            valid_speech_ms: 2_700_000,
        };
        m.clips.push(crate::state::machine::AudioClipItem {
            id: "clip_0001".into(),
            wav_rel_path: "wavs/clip_0001.wav".into(),
            duration_ms: 2_700_000,
            text: "你好世界".into(),
            source: ClipSource::PromptRead,
            is_verified: true,
            is_discarded: false,
            created_at_ts: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs(),
        });
        m.train_config.num_train_epochs = 3;
        m
    }

    #[test]
    fn save_and_reload_roundtrip_restores_full_state() {
        let dir = tempfile::tempdir().unwrap();
        let original = sample_manifest();
        save_manifest(dir.path(), &original).unwrap();

        // no stray tmp files after successful write
        assert!(!dir.path().join("project.json.tmp").exists());

        let loaded = load_manifest(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.project_name, original.project_name);
        assert_eq!(loaded.stage, original.stage);
        assert_eq!(loaded.clips.len(), 1);
        assert_eq!(loaded.clips[0].text, "你好世界");
        assert_eq!(loaded.clips[0].duration_ms, 2_700_000);
        assert_eq!(loaded.train_config.lora_rank, 8);
        assert_eq!(loaded.version, crate::APP_VERSION);
    }

    #[test]
    fn missing_manifest_returns_none_and_default() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load_manifest(dir.path()).unwrap().is_none());
        let def = load_or_default(dir.path()).unwrap();
        assert_eq!(def.stage, ProjectManifest::default().stage);
    }

    #[test]
    fn overwrite_is_atomic_and_keeps_valid_json_without_bom() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = sample_manifest();
        save_manifest(dir.path(), &m).unwrap();
        m.project_name = "second".into();
        save_manifest(dir.path(), &m).unwrap();
        let raw = fs::read(dir.path().join("project.json")).unwrap();
        assert_ne!(&raw[..3], &[0xEF, 0xBB, 0xBF]);
        let loaded = load_manifest(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.project_name, "second");
        assert!(!dir.path().join("project.json.tmp").exists());
    }

    #[test]
    fn corrupted_primary_recovers_from_backup() {
        let dir = tempfile::tempdir().unwrap();
        let m = sample_manifest();
        save_manifest_with_backup(dir.path(), &m).unwrap();
        fs::write(dir.path().join("project.json"), b"{broken").unwrap();
        let loaded = load_manifest(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.project_name, "重启恢复测试");
        // primary corrupt file is left untouched for diagnosis
        assert_eq!(
            fs::read(dir.path().join("project.json")).unwrap(),
            b"{broken"
        );
    }

    #[test]
    fn corrupted_without_backup_returns_error_not_panic() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("project.json"), b"not json").unwrap();
        assert!(matches!(
            load_manifest(dir.path()),
            Err(StorageError::Corrupt(_))
        ));
    }
}
