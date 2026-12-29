//! Small UI-thread-local state.

use std::path::PathBuf;

#[derive(Default)]
pub struct UiLocalState {
    pub last_import_path: Option<PathBuf>,
    pub last_export_path: Option<PathBuf>,
}
