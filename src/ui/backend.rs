//! Tokio background worker: audio capture, VAD, ONNX inference, training
//! process supervision and export orchestration.

use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use tokio::runtime::Runtime;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};

use super::model::AppModel;
use super::shell_window::WM_APP_STATE_UPDATED;

#[derive(Debug, Clone)]
pub enum AppCommand {
    Refresh,
    Shutdown,
}

pub struct BackendHandle {
    tx: UnboundedSender<AppCommand>,
    runtime: Option<Runtime>,
    hwnd: Arc<AtomicIsize>,
}

impl BackendHandle {
    pub fn spawn(project_dir: PathBuf, model: Arc<Mutex<AppModel>>) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("sv-studio-worker")
            .enable_all()
            .build()?;
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let hwnd = Arc::new(AtomicIsize::new(0));
        let notify_hwnd = hwnd.clone();
        runtime.spawn(async move {
            let mut worker = Worker {
                project_dir,
                model,
                hwnd: notify_hwnd,
            };
            worker.run(rx).await;
        });
        Ok(Self {
            tx,
            runtime: Some(runtime),
            hwnd,
        })
    }

    pub fn send(&self, cmd: AppCommand) {
        let _ = self.tx.send(cmd);
    }

    pub fn set_hwnd(&self, hwnd: isize) {
        self.hwnd.store(hwnd, Ordering::SeqCst);
    }

    pub fn shutdown(mut self) {
        let _ = self.tx.send(AppCommand::Shutdown);
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_timeout(std::time::Duration::from_millis(1500));
        }
    }
}

pub struct Worker {
    pub project_dir: PathBuf,
    pub model: Arc<Mutex<AppModel>>,
    pub hwnd: Arc<AtomicIsize>,
}

impl Worker {
    /// Notify the UI thread that shared state changed.
    pub fn notify(&self) {
        let hwnd = self.hwnd.load(Ordering::SeqCst);
        if hwnd != 0 {
            unsafe {
                windows_sys::Win32::UI::WindowsAndMessaging::PostMessageW(
                    hwnd as _,
                    WM_APP_STATE_UPDATED,
                    0,
                    0,
                );
            }
        }
    }

    pub fn update(&self, f: impl FnOnce(&mut AppModel)) {
        {
            let mut m = self.model.lock().unwrap();
            f(&mut m);
        }
        self.notify();
    }

    async fn run(&mut self, mut rx: UnboundedReceiver<AppCommand>) {
        while let Some(cmd) = rx.recv().await {
            match cmd {
                AppCommand::Refresh => self.update(|m| m.status = "就绪".into()),
                AppCommand::Shutdown => break,
            }
        }
    }
}
