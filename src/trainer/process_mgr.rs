//! Tokio supervision of the isolated Python training / export subprocess.
//!
//! - resolves the embedded `python_worker/python.exe` runtime (or fallback)
//! - injects CPU thread-limiting environment variables
//! - binds the child to a Windows Job Object with KILL_ON_JOB_CLOSE so no
//!   zombie Python process survives a crash or "safe stop"
//! - parses the worker stdout protocol into typed [`TrainEvent`]s

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{anyhow, Context, Result};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, ChildStdout, Command};

#[cfg(windows)]
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(windows)]
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};

/// Parsed stdout events from `run_finetune.py` / `export_int8_onnx.py`.
#[derive(Debug, Clone, PartialEq)]
pub enum TrainEvent {
    Progress {
        epoch: u32,
        total_epochs: u32,
        step: u32,
        total_steps: u32,
        loss: f32,
    },
    Checkpoint(String),
    Done(String),
    Export {
        path: String,
        size: u64,
        md5: String,
        dry_run: bool,
    },
    ExportSuccess(String),
    Info(String),
    Warn(String),
    Error(String),
    Raw(String),
}

fn field<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=");
    let start = s.find(&needle)? + needle.len();
    let rest = &s[start..];
    let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Parse one protocol line. Returns `None` for plain/blank lines.
pub fn parse_train_line(line: &str) -> Option<TrainEvent> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    if let Some(rest) = line.strip_prefix("[TRAIN]") {
        let epoch = field(rest, "epoch").and_then(|v| v.parse().ok()).unwrap_or(0);
        let total_epochs = field(rest, "total_epochs")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let step = field(rest, "step").and_then(|v| v.parse().ok()).unwrap_or(0);
        let total_steps = field(rest, "total_steps")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let loss = field(rest, "loss").and_then(|v| v.parse().ok()).unwrap_or(0.0);
        return Some(TrainEvent::Progress {
            epoch,
            total_epochs,
            step,
            total_steps,
            loss,
        });
    }
    if let Some(rest) = line.strip_prefix("[CHECKPOINT]") {
        return Some(TrainEvent::Checkpoint(
            field(rest, "dir").unwrap_or("").to_string(),
        ));
    }
    if let Some(rest) = line.strip_prefix("[DONE]") {
        return Some(TrainEvent::Done(
            field(rest, "output_dir").unwrap_or("").to_string(),
        ));
    }
    if let Some(rest) = line.strip_prefix("[EXPORT]") {
        let path = field(rest, "path").unwrap_or("").to_string();
        let size = field(rest, "size").and_then(|v| v.parse().ok()).unwrap_or(0);
        let md5 = field(rest, "md5").unwrap_or("").to_string();
        let dry_run = field(rest, "dry_run")
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        return Some(TrainEvent::Export {
            path,
            size,
            md5,
            dry_run,
        });
    }
    if let Some(rest) = line.strip_prefix("[EXPORT_SUCCESS]") {
        return Some(TrainEvent::ExportSuccess(
            field(rest, "path").unwrap_or("").to_string(),
        ));
    }
    if let Some(rest) = line.strip_prefix("[ERROR]") {
        return Some(TrainEvent::Error(rest.trim().to_string()));
    }
    if let Some(rest) = line.strip_prefix("[WARN]") {
        return Some(TrainEvent::Warn(rest.trim().to_string()));
    }
    if let Some(rest) = line.strip_prefix("[INFO]") {
        return Some(TrainEvent::Info(rest.trim().to_string()));
    }
    if line.starts_with('[') {
        return Some(TrainEvent::Raw(line.to_string()));
    }
    None
}

/// Locate the `python_worker` directory containing the scripts.
pub fn resolve_worker_dir(project_dir: &Path) -> PathBuf {
    if let Ok(dir) = std::env::var("SVAS_WORKER_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            let candidate = exe_dir.join("python_worker");
            if candidate.join("run_finetune.py").exists() {
                return candidate;
            }
            // target/debug/exe -> repo root/python_worker
            if let Some(root) = exe_dir.parent().and_then(|p| p.parent()) {
                let c = root.join("python_worker");
                if c.join("run_finetune.py").exists() {
                    return c;
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let c = cwd.join("python_worker");
        if c.join("run_finetune.py").exists() {
            return c;
        }
    }
    project_dir.join("python_worker")
}

/// Candidate portable Python executables relative to a `python_worker` directory.
pub fn embedded_python_candidates(worker_dir: &Path) -> [PathBuf; 2] {
    [
        worker_dir.join("runtime").join("python.exe"),
        worker_dir.join("python.exe"),
    ]
}

/// Resolve the Python executable: explicit env > embedded portable runtime
/// (`python_worker/runtime/python.exe` or `python_worker/python.exe`) >
/// exe-adjacent embedded runtime > PATH `python`.
pub fn resolve_python(worker_dir: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("SVAS_PYTHON") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    for cand in embedded_python_candidates(worker_dir) {
        if cand.exists() {
            return cand;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let adj_worker = dir.join("python_worker");
            for cand in embedded_python_candidates(&adj_worker) {
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    PathBuf::from("python")
}

/// CPU-safe environment variables injected into every worker process.
pub fn worker_env(threads: u32) -> Vec<(String, String)> {
    let t = threads.max(1).to_string();
    vec![
        ("OMP_NUM_THREADS".into(), t.clone()),
        ("MKL_NUM_THREADS".into(), t.clone()),
        ("OPENBLAS_NUM_THREADS".into(), t.clone()),
        ("NUMEXPR_NUM_THREADS".into(), t),
        ("CUDA_VISIBLE_DEVICES".into(), String::new()),
        ("PYTHONUNBUFFERED".into(), "1".into()),
    ]
}

struct JobGuard {
    #[cfg(windows)]
    handle: HANDLE,
}

#[cfg(windows)]
unsafe impl Send for JobGuard {}
#[cfg(windows)]
unsafe impl Sync for JobGuard {}

impl Drop for JobGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE guarantees the whole process
            // tree is terminated when this handle closes.
            CloseHandle(self.handle);
        }
    }
}

/// A supervised Python worker process (training or export phase).
pub struct TrainingProcess {
    pub child: Child,
    pub stdout: Option<BufReader<ChildStdout>>,
    job: Option<JobGuard>,
    pub pid: u32,
}

impl TrainingProcess {
    fn spawn_with_job(mut cmd: Command) -> Result<Self> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().context("无法启动 Python 子进程")?;
        let pid = child.id().unwrap_or(0);

        // Attach to Job Object first (before any grandchildren spawn).
        let mut job = None;
        #[cfg(windows)]
        {
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if !handle.is_null() {
                    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                    let ok = SetInformationJobObject(
                        handle,
                        JobObjectExtendedLimitInformation,
                        &info as *const _ as *const _,
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    );
                    if ok != 0 {
                        // tokio Child exposes raw_handle() on Windows
                        if let Some(raw) = child.raw_handle() {
                            let proc_handle = raw as HANDLE;
                            let assigned = AssignProcessToJobObject(handle, proc_handle);
                            if assigned != 0 {
                                job = Some(JobGuard { handle });
                            } else {
                                CloseHandle(handle);
                            }
                        } else {
                            CloseHandle(handle);
                        }
                    } else {
                        CloseHandle(handle);
                    }
                }
            }
        }
        let _ = &mut job;

        // Drain stderr in the background so the child never blocks on a full pipe.
        if let Some(stderr) = child.stderr.take() {
            let tag = format!("[python:{pid}]");
            tokio::spawn(async move {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line).await {
                        Ok(0) | Err(_) => break,
                        Ok(_) => eprintln!("{tag} {}", line.trim_end()),
                    }
                }
            });
        }
        let stdout = child.stdout.take().map(BufReader::new);
        Ok(Self {
            child,
            stdout,
            job,
            pid,
        })
    }

    /// Spawn `run_finetune.py` with CPU-safe environment.
    pub fn spawn_finetune(
        project_dir: &Path,
        dataset_dir: &Path,
        output_dir: &Path,
        base_model: &str,
        epochs: u32,
        threads: u32,
        resume: bool,
        dry_run: bool,
        demo_delay_ms: u64,
    ) -> Result<Self> {
        let worker_dir = resolve_worker_dir(project_dir);
        let script = worker_dir.join("run_finetune.py");
        if !script.exists() {
            return Err(anyhow!("找不到训练脚本: {}", script.display()));
        }
        let python = resolve_python(&worker_dir);
        let mut cmd = Command::new(&python);
        cmd.arg(&script)
            .arg("--dataset-dir")
            .arg(dataset_dir)
            .arg("--output-dir")
            .arg(output_dir)
            .arg("--base-model")
            .arg(base_model)
            .arg("--epochs")
            .arg(epochs.to_string());
        if resume {
            cmd.arg("--resume");
        }
        if dry_run {
            cmd.arg("--dry-run");
        }
        if demo_delay_ms > 0 {
            cmd.arg("--demo-delay-ms").arg(demo_delay_ms.to_string());
        }
        for (k, v) in worker_env(threads) {
            cmd.env(k, v);
        }
        cmd.current_dir(project_dir);
        Self::spawn_with_job(cmd)
    }

    /// Spawn `export_int8_onnx.py` to merge LoRA and produce INT8 ONNX.
    pub fn spawn_export(
        project_dir: &Path,
        train_output_dir: &Path,
        export_path: &Path,
        base_model: &str,
        tokens: Option<&Path>,
        mvn: Option<&Path>,
        threads: u32,
        dry_run: bool,
    ) -> Result<Self> {
        let worker_dir = resolve_worker_dir(project_dir);
        let script = worker_dir.join("export_int8_onnx.py");
        if !script.exists() {
            return Err(anyhow!("找不到导出脚本: {}", script.display()));
        }
        let python = resolve_python(&worker_dir);
        let mut cmd = Command::new(&python);
        cmd.arg(&script)
            .arg("--output-dir")
            .arg(train_output_dir)
            .arg("--export-path")
            .arg(export_path)
            .arg("--base-model")
            .arg(base_model);
        if let Some(t) = tokens {
            cmd.arg("--tokens").arg(t);
        }
        if let Some(m) = mvn {
            cmd.arg("--mvn").arg(m);
        }
        if dry_run {
            cmd.arg("--dry-run");
        }
        for (k, v) in worker_env(threads) {
            cmd.env(k, v);
        }
        cmd.current_dir(project_dir);
        Self::spawn_with_job(cmd)
    }

    /// Read the next stdout line; `Ok(None)` on EOF.
    pub async fn next_line(&mut self) -> Result<Option<String>> {
        let Some(reader) = self.stdout.as_mut() else {
            return Ok(None);
        };
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            self.stdout = None;
            Ok(None)
        } else {
            Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()))
        }
    }

    /// Safe terminate: kill the entire Job Object (or direct child fallback)
    /// and wait up to 2 seconds for the process to exit and release memory.
    pub async fn terminate(&mut self) -> Result<()> {
        #[cfg(windows)]
        {
            if let Some(job) = &self.job {
                unsafe {
                    TerminateJobObject(job.handle, 1);
                }
            } else {
                let _ = self.child.start_kill();
            }
        }
        #[cfg(not(windows))]
        {
            let _ = self.child.start_kill();
        }
        let wait_res = tokio::time::timeout(std::time::Duration::from_secs(2), self.child.wait()).await;
        // Drop the job handle regardless to ensure tree kill.
        self.job = None;
        match wait_res {
            Ok(Ok(_status)) => Ok(()),
            Ok(Err(e)) => Err(anyhow!("等待子进程退出失败: {e}")),
            Err(_) => Err(anyhow!("子进程在 2 秒内未退出")),
        }
    }

    /// Poll whether the child has exited.
    pub fn try_wait(&mut self) -> Result<Option<std::process::ExitStatus>> {
        Ok(self.child.try_wait()?)
    }

    /// Await child exit status.
    pub async fn wait(&mut self) -> Result<std::process::ExitStatus> {
        self.child.wait().await.context("等待子进程失败")
    }
}

impl Drop for TrainingProcess {
    fn drop(&mut self) {
        // Last-resort cleanup: try_wait without awaiting; JobGuard Drop kills tree.
        if let Ok(None) = self.child.try_wait() {
            #[cfg(windows)]
            if let Some(job) = self.job.take() {
                unsafe {
                    TerminateJobObject(job.handle, 1);
                }
                // JobGuard closes in its own Drop
                drop(job);
                return;
            }
            let _ = self.child.start_kill();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn parses_protocol_lines() {
        let ev = parse_train_line(
            "[TRAIN] epoch=2 total_epochs=3 step=17 total_steps=60 loss=0.4321",
        )
        .unwrap();
        assert_eq!(
            ev,
            TrainEvent::Progress {
                epoch: 2,
                total_epochs: 3,
                step: 17,
                total_steps: 60,
                loss: 0.4321
            }
        );
        assert_eq!(
            parse_train_line("[DONE] output_dir=C:/x y/out").unwrap(),
            TrainEvent::Done("C:/x".into()) // path with space splits on whitespace by protocol design
        );
        assert_eq!(
            parse_train_line("[EXPORT_SUCCESS] path=C:/p/model_quant.onnx").unwrap(),
            TrainEvent::ExportSuccess("C:/p/model_quant.onnx".into())
        );
        assert!(matches!(
            parse_train_line("[ERROR] boom").unwrap(),
            TrainEvent::Error(m) if m == "boom"
        ));
        assert!(parse_train_line("plain noise").is_none());
    }

    fn python_available() -> bool {
        std::process::Command::new("python")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn make_dataset(root: &Path) -> PathBuf {
        let ds = root.join("dataset");
        std::fs::create_dir_all(&ds).unwrap();
        let wav = root.join("a.wav");
        crate::audio::write_wav_16k(&wav, &vec![0.0f32; 16000]).unwrap();
        let lines: Vec<String> = (1..=9)
            .map(|i| format!("clip_{i:04} {}", wav.display()))
            .collect();
        let texts: Vec<String> = (1..=9).map(|i| format!("clip_{i:04} 文本{i}")).collect();
        std::fs::write(ds.join("train_wav.scp"), lines.join("\n") + "\n").unwrap();
        std::fs::write(ds.join("train_text.txt"), texts.join("\n") + "\n").unwrap();
        std::fs::write(ds.join("val_wav.scp"), format!("clip_0010 {}\n", wav.display())).unwrap();
        std::fs::write(ds.join("val_text.txt"), "clip_0010 验证文本\n").unwrap();
        ds
    }

    #[test]
    fn embedded_python_is_preferred_over_path() {
        let dir = tempfile::tempdir().unwrap();
        let worker = dir.path().join("python_worker");
        std::fs::create_dir_all(worker.join("runtime")).unwrap();
        let embedded = worker.join("runtime").join("python.exe");
        std::fs::write(&embedded, b"stub").unwrap();
        let resolved = resolve_python(&worker);
        assert_eq!(resolved, embedded);

        // Flat layout compatibility (`python_worker/python.exe`).
        let dir2 = tempfile::tempdir().unwrap();
        let worker2 = dir2.path().join("python_worker");
        std::fs::create_dir_all(&worker2).unwrap();
        let flat = worker2.join("python.exe");
        std::fs::write(&flat, b"stub").unwrap();
        assert_eq!(resolve_python(&worker2), flat);

        // No embedded runtime -> falls back to PATH python.
        let dir3 = tempfile::tempdir().unwrap();
        assert_eq!(
            resolve_python(&dir3.path().join("python_worker")),
            PathBuf::from("python")
        );
    }

    #[test]
    fn spawn_env_includes_thread_limits() {
        let env = worker_env(4);
        assert!(env.iter().any(|(k, v)| k == "OMP_NUM_THREADS" && v == "4"));
        assert!(env.iter().any(|(k, v)| k == "CUDA_VISIBLE_DEVICES" && v.is_empty()));
        assert!(env.iter().any(|(k, _)| k == "PYTHONUNBUFFERED"));
    }

    #[tokio::test]
    async fn dry_run_process_streams_progress_and_succeeds() {
        if !python_available() {
            eprintln!("skip: python not on PATH");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let ds = make_dataset(dir.path());
        let out = dir.path().join("out");
        let mut proc = TrainingProcess::spawn_finetune(
            dir.path(),
            &ds,
            &out,
            "iic/SenseVoiceSmall",
            2,
            4,
            false,
            true,
            0,
        )
        .unwrap();
        let mut progress = 0;
        let mut done = false;
        while let Some(line) = proc.next_line().await.unwrap() {
            if let Some(ev) = parse_train_line(&line) {
                match ev {
                    TrainEvent::Progress { .. } => progress += 1,
                    TrainEvent::Done(_) => done = true,
                    TrainEvent::Error(e) => panic!("worker error: {e}"),
                    _ => {}
                }
            }
        }
        let status = proc.wait().await.unwrap();
        assert!(status.success());
        assert!(done);
        assert!(progress >= 2);
        assert!(out.join("train_done.json").exists());
    }

    #[tokio::test]
    async fn terminate_kills_child_within_two_seconds() {
        if !python_available() {
            eprintln!("skip: python not on PATH");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let ds = make_dataset(dir.path());
        let out = dir.path().join("out");
        // 9 samples -> 2 steps/epoch * 3 epochs = 6 steps * 500ms = 3s total
        let mut proc = TrainingProcess::spawn_finetune(
            dir.path(),
            &ds,
            &out,
            "iic/SenseVoiceSmall",
            3,
            4,
            false,
            true,
            500,
        )
        .unwrap();
        let first = proc.next_line().await.unwrap();
        assert!(first.is_some());
        let start = Instant::now();
        proc.terminate().await.unwrap();
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "terminate took {elapsed:?}"
        );
        assert!(proc.try_wait().unwrap().is_some(), "child still running after terminate");
        // job gone -> no further lines
        assert!(proc.stdout.is_none() || proc.next_line().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn export_dry_run_emits_success() {
        if !python_available() {
            eprintln!("skip: python not on PATH");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let export_path = dir.path().join("exports").join("model_quant.onnx");
        let mut proc = TrainingProcess::spawn_export(
            dir.path(),
            &out,
            &export_path,
            "iic/SenseVoiceSmall",
            None,
            None,
            4,
            true,
        )
        .unwrap();
        let mut success = false;
        let mut export_event = None;
        while let Some(line) = proc.next_line().await.unwrap() {
            if let Some(ev) = parse_train_line(&line) {
                match ev {
                    TrainEvent::ExportSuccess(p) => success = p.ends_with("model_quant.onnx"),
                    TrainEvent::Export { path, size, dry_run, .. } => {
                        export_event = Some((path, size, dry_run))
                    }
                    _ => {}
                }
            }
        }
        assert!(proc.wait().await.unwrap().success());
        assert!(success);
        let (path, size, dry_run) = export_event.unwrap();
        assert!(dry_run);
        assert!(size > 0);
        assert!(Path::new(&path).exists());
        assert!(export_path.exists());
    }
}
