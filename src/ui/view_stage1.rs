//! Stage 1 view: teleprompter reading, free recording and audio import.
use windows_sys::Win32::Graphics::Gdi::HDC;
use super::model::AppModel;
use super::shell_window::{text_rect, AppRuntime, COL_TEXT};

pub unsafe fn draw(_rt: &mut AppRuntime, hdc: HDC, _w: i32, top: i32, _h: i32, model: &AppModel) {
    let _ = hdc;
    text_rect(hdc, &_rt.gdi.font_h2, 32, top + 20, 600, 40, &format!("Stage 1: {}", model.progress_label()), COL_TEXT, 0);
}
