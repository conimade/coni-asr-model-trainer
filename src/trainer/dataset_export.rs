//! Training/validation manifest generator (9:1 stratified random split).
//!
//! Outputs UTF-8 (no BOM) files into `<project_dir>/dataset/`:
//! - `train_wav.scp`, `val_wav.scp`: `<clip_id> <absolute wav path>`
//! - `train_text.txt`, `val_text.txt`: `<clip_id> <verified text>`

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Context, Result};
use rand::seq::SliceRandom;
use rand::SeedableRng;

use crate::state::{load_or_default, ClipSource, ProjectManifest};

#[derive(Debug, Clone)]
pub struct DatasetStats {
    pub dataset_dir: PathBuf,
    pub train_count: usize,
    pub val_count: usize,
    pub total_trainable: usize,
    pub seed: u64,
}

/// Export dataset with a deterministic seed (used by tests and resumable runs).
pub fn export_dataset_with_seed(
    project_dir: &Path,
    seed: u64,
    val_ratio: f32,
) -> Result<DatasetStats> {
    let manifest = load_or_default(project_dir).map_err(|e| anyhow!("加载 project.json 失败: {e}"))?;
    export_manifest_dataset(project_dir, &manifest, seed, val_ratio)
}

/// Export dataset using `SVAS_SPLIT_SEED` if set, otherwise a time-derived seed.
pub fn export_dataset(project_dir: &Path) -> Result<PathBuf> {
    let seed = std::env::var("SVAS_SPLIT_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        });
    let stats = export_dataset_with_seed(project_dir, seed, 0.1)?;
    Ok(stats.dataset_dir)
}

/// Core export logic operating on an in-memory manifest.
pub fn export_manifest_dataset(
    project_dir: &Path,
    manifest: &ProjectManifest,
    seed: u64,
    val_ratio: f32,
) -> Result<DatasetStats> {
    let dataset_dir = project_dir.join("dataset");
    std::fs::create_dir_all(&dataset_dir)
        .with_context(|| format!("create {}", dataset_dir.display()))?;

    struct Item {
        id: String,
        abs_wav: PathBuf,
        text: String,
    }

    let mut items: Vec<Item> = Vec::new();
    for clip in manifest
        .clips
        .iter()
        .filter(|c| c.is_verified && !c.is_discarded)
    {
        let text = clip.text.replace(['\r', '\n'], " ").trim().to_string();
        if text.is_empty() {
            continue;
        }
        let rel = project_dir.join(&clip.wav_rel_path);
        let abs = std::fs::canonicalize(&rel).unwrap_or(rel);
        if !abs.exists() {
            return Err(anyhow!(
                "片段 {} 的音频文件不存在: {}",
                clip.id,
                abs.display()
            ));
        }
        items.push(Item {
            id: clip.id.clone(),
            abs_wav: abs,
            text,
        });
    }
    if items.is_empty() {
        return Err(anyhow!("没有已确认且未废弃的片段可用于训练"));
    }

    // Stratify by clip source so every provenance keeps its share in validation.
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut by_source: BTreeMap<u8, Vec<Item>> = BTreeMap::new();
    for item in items {
        // source isn't stored on Item; recompute from manifest map below.
        let src = manifest
            .clips
            .iter()
            .find(|c| c.id == item.id)
            .map(|c| match c.source {
                ClipSource::PromptRead => 0u8,
                ClipSource::FreeRecord => 1u8,
                ClipSource::Imported => 2u8,
            })
            .unwrap_or(0);
        by_source.entry(src).or_default().push(item);
    }
    let total: usize = by_source.values().map(|v| v.len()).sum();
    let mut train: Vec<Item> = Vec::new();
    let mut val: Vec<Item> = Vec::new();
    let ratio = val_ratio.clamp(0.01, 0.5);

    // Shuffle each stratum deterministically.
    for group in by_source.values_mut() {
        group.shuffle(&mut rng);
    }
    // Allocate validation counts per stratum proportional to size, ensuring a
    // non-empty validation set when total >= 10.
    let mut remaining_val = if total >= 2 {
        ((total as f32 * ratio).round() as usize).max(1)
    } else {
        0
    };
    remaining_val = remaining_val.min(total.saturating_sub(1));
    let mut strata: Vec<(usize, usize)> = by_source
        .iter()
        .map(|(k, v)| (*k as usize, v.len()))
        .collect();
    strata.sort_by_key(|(_, len)| *len);
    let mut alloc: BTreeMap<u8, usize> = BTreeMap::new();
    let mut budget = remaining_val;
    for (k, len) in strata {
        let share = ((len as f32 * ratio).round() as usize)
            .min(budget)
            .min(len);
        alloc.insert(k as u8, share);
        budget -= share;
    }
    // distribute any remaining quota to strata that still have capacity
    loop {
        let used: usize = alloc.values().sum();
        if used >= remaining_val {
            break;
        }
        let mut progressed = false;
        for (k, len) in by_source.iter() {
            let cur = alloc.get(k).copied().unwrap_or(0);
            let used: usize = alloc.values().sum();
            if used >= remaining_val {
                break;
            }
            // keep at least one training sample overall: prefer large strata
            if cur < len.len() {
                // don't send an entire stratum to val if it would leave no train at all
                let new_total_val: usize = used + 1;
                if new_total_val >= total {
                    continue;
                }
                alloc.insert(*k, cur + 1);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    // Final safety: guarantee at least one train sample.
    let mut val_total: usize = alloc.values().sum();
    while val_total >= total && val_total > 0 {
        if let Some((k, v)) = alloc.iter_mut().find(|(_, v)| **v > 0) {
            *v -= 1;
            val_total -= 1;
            let _ = k;
        } else {
            break;
        }
    }

    for (k, mut group) in by_source.into_iter() {
        let take_val = alloc.get(&k).copied().unwrap_or(0).min(group.len());
        let rest = group.split_off(take_val);
        val.extend(group);
        train.extend(rest);
    }
    // Shuffle final output order for reproducible randomness in manifests.
    train.shuffle(&mut rng);
    val.shuffle(&mut rng);

    let train_wav: String = train
        .iter()
        .map(|i| format!("{} {}\n", i.id, i.abs_wav.display()))
        .collect();
    let train_txt: String = train
        .iter()
        .map(|i| format!("{} {}\n", i.id, i.text))
        .collect();
    let val_wav: String = val
        .iter()
        .map(|i| format!("{} {}\n", i.id, i.abs_wav.display()))
        .collect();
    let val_txt: String = val
        .iter()
        .map(|i| format!("{} {}\n", i.id, i.text))
        .collect();

    // atomic writes, UTF-8 without BOM (String bytes are always BOM-less)
    crate::state::atomic_write(&dataset_dir.join("train_wav.scp"), train_wav.as_bytes())?;
    crate::state::atomic_write(&dataset_dir.join("train_text.txt"), train_txt.as_bytes())?;
    crate::state::atomic_write(&dataset_dir.join("val_wav.scp"), val_wav.as_bytes())?;
    crate::state::atomic_write(&dataset_dir.join("val_text.txt"), val_txt.as_bytes())?;

    let meta = serde_json::json!({
        "seed": seed,
        "val_ratio": ratio,
        "train_count": train.len(),
        "val_count": val.len(),
        "total_trainable": total,
    });
    crate::state::atomic_write(
        &dataset_dir.join("dataset_meta.json"),
        serde_json::to_string_pretty(&meta)?.as_bytes(),
    )?;

    Ok(DatasetStats {
        dataset_dir,
        train_count: train.len(),
        val_count: val.len(),
        total_trainable: total,
        seed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{AudioClipItem, WizardStage};

    fn make_project(n: usize) -> (tempfile::TempDir, PathBuf, ProjectManifest) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("project");
        std::fs::create_dir_all(root.join("wavs")).unwrap();
        let mut m = ProjectManifest::new("dataset-test");
        m.stage = WizardStage::SegmentAndReview {
            total_active_clips: n,
            verified_clips: n,
            valid_speech_ms: 0,
        };
        for i in 1..=n {
            let id = format!("clip_{:04}", i);
            let wav = root.join("wavs").join(format!("{id}.wav"));
            crate::audio::write_wav_16k(&wav, &vec![0.1f32; 1600]).unwrap();
            m.clips.push(AudioClipItem {
                id: id.clone(),
                wav_rel_path: format!("wavs/{id}.wav"),
                duration_ms: 100,
                text: format!("测试文本{i}"),
                source: match i % 3 {
                    0 => ClipSource::PromptRead,
                    1 => ClipSource::FreeRecord,
                    _ => ClipSource::Imported,
                },
                is_verified: true,
                is_discarded: false,
                created_at_ts: 0,
            });
        }
        (dir, root, m)
    }

    fn lines(p: &Path) -> Vec<String> {
        std::fs::read_to_string(p)
            .unwrap()
            .lines()
            .map(|s| s.to_string())
            .collect()
    }

    #[test]
    fn export_50_clips_is_9_to_1_and_line_counts_match_paths_exist() {
        let (dir, root, m) = make_project(50);
        // add junk that must be filtered out
        let mut m = m;
        m.clips.push(AudioClipItem {
            id: "clip_9001".into(),
            wav_rel_path: "wavs/missing.wav".into(),
            duration_ms: 100,
            text: "不应出现".into(),
            source: ClipSource::FreeRecord,
            is_verified: false,
            is_discarded: false,
            created_at_ts: 0,
        });
        let stats = export_manifest_dataset(&root, &m, 12345, 0.1).unwrap();
        assert_eq!(stats.total_trainable, 50);
        assert_eq!(stats.val_count, 5);
        assert_eq!(stats.train_count, 45);

        let ds = root.join("dataset");
        let tw = lines(&ds.join("train_wav.scp"));
        let tt = lines(&ds.join("train_text.txt"));
        let vw = lines(&ds.join("val_wav.scp"));
        let vt = lines(&ds.join("val_text.txt"));
        assert_eq!(tw.len(), 45);
        assert_eq!(tt.len(), 45);
        assert_eq!(vw.len(), 5);
        assert_eq!(vt.len(), 5);

        let ids = |ls: &[String]| -> Vec<String> {
            ls.iter()
                .map(|l| l.split_whitespace().next().unwrap().to_string())
                .collect()
        };
        assert_eq!(ids(&tw), ids(&tt));
        assert_eq!(ids(&vw), ids(&vt));

        for line in tw.iter().chain(vw.iter()) {
            let path = line.split_once(' ').unwrap().1;
            let p = Path::new(path);
            assert!(p.is_absolute(), "path not absolute: {path}");
            assert!(p.exists(), "missing wav: {path}");
            assert!(!path.contains("clip_9001"));
        }
        // utf-8 no BOM
        let raw = std::fs::read(ds.join("train_wav.scp")).unwrap();
        assert_ne!(&raw[..3.min(raw.len())], &[0xEF, 0xBB, 0xBF]);
        let raw_text = std::fs::read(ds.join("train_text.txt")).unwrap();
        assert!(std::str::from_utf8(&raw_text).is_ok());
        drop(dir);
    }

    #[test]
    fn deterministic_for_same_seed() {
        let (_d1, root1, m1) = make_project(20);
        let (_d2, root2, m2) = make_project(20);
        export_manifest_dataset(&root1, &m1, 7, 0.1).unwrap();
        export_manifest_dataset(&root2, &m2, 7, 0.1).unwrap();
        assert_eq!(
            lines(&root1.join("dataset").join("val_text.txt")),
            lines(&root2.join("dataset").join("val_text.txt"))
        );
    }

    #[test]
    fn small_dataset_still_keeps_train_and_val() {
        let (_d, root, m) = make_project(2);
        let stats = export_manifest_dataset(&root, &m, 1, 0.1).unwrap();
        assert_eq!(stats.train_count, 1);
        assert_eq!(stats.val_count, 1);
    }

    #[test]
    fn single_clip_goes_to_train_only() {
        let (_d, root, m) = make_project(1);
        let stats = export_manifest_dataset(&root, &m, 1, 0.1).unwrap();
        assert_eq!(stats.train_count, 1);
        assert_eq!(stats.val_count, 0);
    }

    #[test]
    fn no_trainable_clips_is_an_error() {
        let (_d, root, mut m) = make_project(3);
        for c in &mut m.clips {
            c.is_verified = false;
        }
        assert!(export_manifest_dataset(&root, &m, 1, 0.1).is_err());
        let mut m2 = make_project(3).2;
        for c in &mut m2.clips {
            c.is_discarded = true;
        }
        assert!(export_manifest_dataset(&root, &m2, 1, 0.1).is_err());
    }

    #[test]
    fn missing_wav_is_reported() {
        let (_d, root, m) = make_project(3);
        std::fs::remove_file(root.join("wavs").join("clip_0002.wav")).unwrap();
        let err = export_manifest_dataset(&root, &m, 1, 0.1).unwrap_err();
        assert!(err.to_string().contains("clip_0002"));
    }
}
