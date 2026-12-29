//! Stage 5 delivery package builder with MD5/size integrity verification.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context, Result};
use serde::Serialize;

/// One file in the delivered package with integrity metadata.
#[derive(Debug, Clone, Serialize)]
pub struct PackagedFile {
    pub name: String,
    pub size: u64,
    pub md5: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PackageSummary {
    pub dir: PathBuf,
    pub files: Vec<PackagedFile>,
    pub total_size: u64,
    pub dry_run_placeholder: bool,
}

impl PackageSummary {
    pub fn summary_text(&self) -> String {
        let mut s = format!("导出目录：{}\n", self.dir.display());
        for f in &self.files {
            s.push_str(&format!(
                "{}  {} bytes  MD5 {}\n",
                f.name, f.size, f.md5
            ));
        }
        s.push_str(&format!(
            "完整性校验通过：{} 个文件，共 {} 字节{}",
            self.files.len(),
            self.total_size,
            if self.dry_run_placeholder {
                "（dry-run 占位模型）"
            } else {
                ""
            }
        ));
        s
    }
}

/// Resolve the directory holding the baseline SenseVoice model assets.
pub fn model_assets_dir(project_dir: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("SVAS_MODEL_DIR") {
        return PathBuf::from(p);
    }
    project_dir.join("models").join("sensevoice-small")
}

fn is_dry_run_placeholder(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64];
    let n = f.read(&mut buf).unwrap_or(0);
    buf[..n].starts_with(b"DRY_RUN_SENSEVOICE_QUANTIZED_ONNX")
}

/// Atomic binary copy: write to `<dest>.tmp`, fsync, rename over destination.
fn copy_atomic(src: &Path, dest: &Path) -> Result<(u64, String)> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let tmp = dest.with_extension(format!(
        "{}.tmp",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    std::fs::copy(src, &tmp)
        .with_context(|| format!("copy {} -> {}", src.display(), tmp.display()))?;
    if let Ok(f) = File::open(&tmp) {
        let _ = f.sync_all();
    }
    // Atomic replace on Windows: rename fails if dest exists, so remove old
    // destination after temp is fully written and flushed.
    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&tmp, dest)
        .with_context(|| format!("rename {} -> {}", tmp.display(), dest.display()))?;
    let size = std::fs::metadata(dest)?.len();
    let md5 = md5_file(dest)?;
    Ok((size, md5))
}

fn write_text_atomic(dest: &Path, text: &str) -> Result<(u64, String)> {
    let tmp = dest.with_extension("txt.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
    }
    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&tmp, dest)?;
    Ok((dest.metadata()?.len(), md5_file(dest)?))
}

fn find_aux(project_dir: &Path, base_dir: &Path, name: &str) -> Option<PathBuf> {
    let candidates = [
        base_dir.join(name),
        project_dir.join("models").join(name),
        project_dir.join("exports").join(name),
    ];
    candidates.into_iter().find(|p| p.exists())
}

/// Build the offline delivery package:
/// `model_quant.onnx`, `tokens.txt`, `am.mvn`, `README_DEPLOY.txt`, plus
/// integrity re-check of every output file.
pub fn export_model_package(project_dir: &Path, out_dir: &Path) -> Result<PackageSummary> {
    let model_src = project_dir.join("exports").join("model_quant.onnx");
    if !model_src.exists() {
        return Err(anyhow!(
            "未找到微调模型 {}，请先在 Stage 3 完成训练并导出",
            model_src.display()
        ));
    }
    let dry_run = is_dry_run_placeholder(&model_src);
    let base_dir = model_assets_dir(project_dir);
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("创建导出目录失败: {}", out_dir.display()))?;

    // ---- model_quant.onnx ----
    let out_model = out_dir.join("model_quant.onnx");
    if model_src != out_model {
        copy_atomic(&model_src, &out_model)?;
    }

    // ---- tokens.txt ----
    let out_tokens = out_dir.join("tokens.txt");
    let tokens_src = find_aux(project_dir, &base_dir, "tokens.txt");
    match tokens_src {
        Some(src) if src != out_tokens => {
            copy_atomic(&src, &out_tokens)?;
        }
        Some(_) => {}
        None if dry_run => {
            let placeholder = "<blank> 0\n<unk> 1\n<|zh|> 2\n<|en|> 3\n";
            write_text_atomic(&out_tokens, placeholder)?;
        }
        None => {
            return Err(anyhow!(
                "缺少 tokens.txt（应位于 {}），无法构建可用推理包",
                base_dir.join("tokens.txt").display()
            ));
        }
    }

    // ---- am.mvn (optional) ----
    // The official sherpa-onnx SenseVoiceSmall bundle does not ship am.mvn;
    // FunASR-style exports do. Include it when present, otherwise skip it.
    let out_mvn = out_dir.join("am.mvn");
    let mvn_src = find_aux(project_dir, &base_dir, "am.mvn");
    let has_mvn = match mvn_src {
        Some(src) if src != out_mvn => {
            copy_atomic(&src, &out_mvn)?;
            true
        }
        Some(_) => true,
        None if dry_run => {
            write_text_atomic(
                &out_mvn,
                "<Nnet> 80 80\n<AddShift> 80 80\n<Rescale> 80 80\n",
            )?;
            true
        }
        None => false,
    };
    if !has_mvn && out_mvn.exists() {
        // Stale am.mvn from a previous export into the same directory.
        let _ = std::fs::remove_file(&out_mvn);
    }

    // ---- integrity check of the delivered inference files ----
    let mut files = Vec::new();
    let mut total = 0u64;
    let mut required_files = vec!["model_quant.onnx", "tokens.txt"];
    if has_mvn {
        required_files.push("am.mvn");
    }
    for name in required_files {
        let p = out_dir.join(name);
        if !p.exists() {
            return Err(anyhow!("打包校验失败：缺少 {}", p.display()));
        }
        let size = p.metadata()?.len();
        if size == 0 {
            return Err(anyhow!("打包校验失败：{} 为空文件", p.display()));
        }
        let md5 = md5_file(&p)?;
        if name == "model_quant.onnx" {
            let src_md5 = md5_file(&model_src)?;
            if md5 != src_md5 {
                return Err(anyhow!(
                    "打包校验失败：model_quant.onnx MD5 不一致（src={src_md5}, out={md5}）"
                ));
            }
        }
        total += size;
        files.push(PackagedFile {
            name: name.to_string(),
            size,
            md5,
        });
    }

    // ---- README_DEPLOY.txt (includes checksums of the files above) ----
    let generated = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
    let mut readme = String::new();
    readme.push_str("SenseVoice Personal Studio — 离线模型交付包\n");
    readme.push_str("===============================================\n");
    readme.push_str(&format!("生成时间：{generated}\n"));
    if dry_run {
        readme.push_str("注意：本包由 dry-run 离线演示模式生成，model_quant.onnx 为占位文件，\n");
        readme.push_str("      仅用于验证打包/校验流程，不能用于真实语音识别。\n");
    }
    readme.push_str("\n包含文件与校验值：\n");
    for f in &files {
        readme.push_str(&format!("  {:<20} {:>12} bytes  MD5 {}\n", f.name, f.size, f.md5));
    }
    readme.push_str("\n推理文件清单：\n");
    readme.push_str("  - model_quant.onnx : 合并 LoRA 并动态 INT8 量化后的 SenseVoiceSmall ONNX 模型\n");
    readme.push_str("  - tokens.txt       : 模型词表（与模型配套）\n");
    if has_mvn {
        readme.push_str("  - am.mvn           : 前端特征归一化参数（与模型配套）\n");
    }
    readme.push_str("\n调用说明（sherpa-onnx 离线 SenseVoice）：\n");
    readme.push_str("  sherpa-onnx-offline \\\n");
    readme.push_str("    --sense-voice-model=model_quant.onnx \\\n");
    readme.push_str("    --sense-voice-tokens=tokens.txt \\\n");
    readme.push_str("    --sense-voice-use-itn=1 \\\n");
    readme.push_str("    --num-threads=4 \\\n");
    readme.push_str("    input.wav\n\n");
    readme.push_str("Python (sherpa-onnx) 示例：\n");
    readme.push_str("  import sherpa_onnx\n");
    readme.push_str("  rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(\n");
    readme.push_str("      model='model_quant.onnx', tokens='tokens.txt', num_threads=4, use_itn=True)\n");
    readme.push_str("  stream = rec.create_stream()\n");
    readme.push_str("  stream.accept_waveform(16000, samples_16k_mono_f32)\n");
    readme.push_str("  rec.decode_stream(stream)\n");
    readme.push_str("  print(stream.result.text)\n\n");
    readme.push_str("原始 ONNX Runtime 直接推理：\n");
    readme.push_str("  输入 x[1, T, 560] (Fbank+LFR 特征), x_length[1] (int32),\n");
    readme.push_str("       language[1] (int32, 0=auto), text_norm[1] (int32, 0=默认)\n");
    readme.push_str("  输出 logits[1, T', vocab] (f32)，使用贪心解码并过滤空白与 <|zh|>/<|NEUTRAL|> 控制标签。\n");
    readme.push_str("  采样率固定 16000Hz 单声道。\n");
    if has_mvn {
        readme.push_str("  Fbank 使用 am.mvn 中的 CMVN 均值/方差做归一化。\n");
    } else {
        readme.push_str("  本包不含 am.mvn（官方 sherpa-onnx SenseVoice ONNX 自带前端归一化，无需外部 CMVN）。\n");
    }

    let out_readme = out_dir.join("README_DEPLOY.txt");
    let (readme_size, readme_md5) = write_text_atomic(&out_readme, &readme)?;
    total += readme_size;
    files.push(PackagedFile {
        name: "README_DEPLOY.txt".to_string(),
        size: readme_size,
        md5: readme_md5,
    });

    // Final existence check of the full package.
    let mut final_required = vec![
        "model_quant.onnx",
        "tokens.txt",
        "README_DEPLOY.txt",
    ];
    if has_mvn {
        final_required.push("am.mvn");
    }
    for required in final_required {
        if !out_dir.join(required).exists() {
            return Err(anyhow!("打包校验失败：最终缺少 {required}"));
        }
    }

    Ok(PackageSummary {
        dir: out_dir.to_path_buf(),
        files,
        total_size: total,
        dry_run_placeholder: dry_run,
    })
}

/// Streaming MD5 (RFC 1321), used for package integrity checks.
pub struct Md5 {
    state: [u32; 4],
    buffer: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
    9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
    15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
    0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
    0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
    0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
    0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
    0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
    0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
    0xeb86d391,
];

impl Md5 {
    pub fn new() -> Self {
        Self {
            state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476],
            buffer: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn transform(&mut self, block: &[u8; 64]) {
        let mut m = [0u32; 16];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            m[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let (mut a, mut b, mut c, mut d) = (
            self.state[0],
            self.state[1],
            self.state[2],
            self.state[3],
        );
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | (!b & d), i),
                16..=31 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a
                .wrapping_add(f)
                .wrapping_add(MD5_K[i])
                .wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = need.min(data.len());
            self.buffer[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buffer;
                self.transform(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.transform(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.total_len.wrapping_mul(8);
        let mut pad = [0u8; 128];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        self.update(&pad[..pad_len]);
        self.update(&bit_len.to_le_bytes());
        let mut out = [0u8; 16];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }
}

pub fn md5_hex(data: &[u8]) -> String {
    let mut h = Md5::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn md5_file(path: &Path) -> Result<String> {
    let mut h = Md5::new();
    let mut reader = BufReader::with_capacity(1024 * 1024, File::open(path)?);
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_known_vectors() {
        assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            md5_hex(b"The quick brown fox jumps over the lazy dog"),
            "9e107d9d372bb6826bd81d3542a419d6"
        );
        // > 64 bytes and multi-chunk streaming
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let mut h = Md5::new();
        for chunk in data.chunks(7) {
            h.update(chunk);
        }
        let one_shot = md5_hex(&data);
        let streamed: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(one_shot, streamed);
    }

    fn make_export_project(dry_placeholder: bool) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("project");
        std::fs::create_dir_all(project.join("exports")).unwrap();
        std::fs::create_dir_all(project.join("models").join("sensevoice-small")).unwrap();
        if dry_placeholder {
            std::fs::write(
                project.join("exports").join("model_quant.onnx"),
                b"DRY_RUN_SENSEVOICE_QUANTIZED_ONNX\nplaceholder",
            )
            .unwrap();
        } else {
            std::fs::write(
                project.join("exports").join("model_quant.onnx"),
                b"fake real model bytes for packaging test",
            )
            .unwrap();
            std::fs::write(
                project.join("models").join("sensevoice-small").join("tokens.txt"),
                "a 1\nb 2\n",
            )
            .unwrap();
            std::fs::write(
                project.join("models").join("sensevoice-small").join("am.mvn"),
                "<Nnet> 80 80\n",
            )
            .unwrap();
        }
        (dir, project)
    }

    #[test]
    fn export_package_copies_all_files_and_checks_md5() {
        let (_d, project) = make_export_project(false);
        let out = project.join("deliverable");
        let summary = export_model_package(&project, &out).unwrap();
        assert_eq!(summary.files.len(), 4);
        assert!(!summary.dry_run_placeholder);
        for name in ["model_quant.onnx", "tokens.txt", "am.mvn", "README_DEPLOY.txt"] {
            let p = out.join(name);
            assert!(p.exists(), "missing {name}");
            let f = summary.files.iter().find(|f| f.name == name).unwrap();
            assert_eq!(f.size, p.metadata().unwrap().len());
            assert_eq!(f.md5, md5_file(&p).unwrap());
        }
        let readme = std::fs::read_to_string(out.join("README_DEPLOY.txt")).unwrap();
        assert!(readme.contains("sherpa-onnx"));
        assert!(readme.contains(&summary.files[0].md5));
        let model = summary.files.iter().find(|f| f.name == "model_quant.onnx").unwrap();
        assert_eq!(model.md5, md5_file(&project.join("exports").join("model_quant.onnx")).unwrap());
        assert!(summary.total_size > 0);
        assert!(summary.summary_text().contains("完整性校验通过"));
    }

    #[test]
    fn dry_run_placeholder_creates_aux_placeholders() {
        let (_d, project) = make_export_project(true);
        let out = project.join("deliverable");
        let summary = export_model_package(&project, &out).unwrap();
        assert!(summary.dry_run_placeholder);
        assert!(out.join("tokens.txt").exists());
        assert!(out.join("am.mvn").exists());
        let readme = std::fs::read_to_string(out.join("README_DEPLOY.txt")).unwrap();
        assert!(readme.contains("dry-run"));
    }

    #[test]
    fn missing_exported_model_is_an_error() {
        let (_d, project) = make_export_project(false);
        std::fs::remove_file(project.join("exports").join("model_quant.onnx")).unwrap();
        let err = export_model_package(&project, &project.join("deliverable")).unwrap_err();
        assert!(err.to_string().contains("model_quant.onnx"));
    }

    #[test]
    fn real_model_without_tokens_is_an_error_but_missing_mvn_is_allowed() {
        let (_d, project) = make_export_project(false);
        std::fs::remove_file(project.join("models").join("sensevoice-small").join("tokens.txt"))
            .unwrap();
        let err = export_model_package(&project, &project.join("deliverable")).unwrap_err();
        assert!(err.to_string().contains("tokens.txt"));

        // Official sherpa-onnx bundle has no am.mvn: package still succeeds
        // and README documents it instead of requiring the file.
        let (_d2, project2) = make_export_project(false);
        std::fs::remove_file(project2.join("models").join("sensevoice-small").join("am.mvn"))
            .unwrap();
        let out2 = project2.join("deliverable");
        let summary = export_model_package(&project2, &out2).unwrap();
        assert_eq!(summary.files.len(), 3);
        assert!(!out2.join("am.mvn").exists());
        assert!(out2.join("README_DEPLOY.txt").exists());
        let readme = std::fs::read_to_string(out2.join("README_DEPLOY.txt")).unwrap();
        assert!(readme.contains("不含 am.mvn"));
    }
}
