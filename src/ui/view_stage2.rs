//! Stage 2 view: batch draft pipeline and focused keyboard review workbench.
use windows_sys::Win32::Graphics::Gdi::HDC;
use super::model::AppModel;
use super::shell_window::{text_rect, AppRuntime, COL_TEXT};

pub unsafe fn draw(rt: &mut AppRuntime, hdc: HDC, _w: i32, top: i32, _h: i32, model: &AppModel) {
    text_rect(hdc, &rt.gdi.font_h2, 32, top + 20, 600, 40, &format!("Stage 2: clips {}", model.manifest.clips.len()), COL_TEXT, 0);
}
