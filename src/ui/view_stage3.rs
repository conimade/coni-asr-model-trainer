//! Stage 3 view: low-load CPU-safe training monitor.
use windows_sys::Win32::Graphics::Gdi::HDC;
use super::model::AppModel;
use super::shell_window::{text_rect, AppRuntime, COL_TEXT};

pub unsafe fn draw(rt: &mut AppRuntime, hdc: HDC, _w: i32, top: i32, _h: i32, _model: &AppModel) {
    text_rect(hdc, &rt.gdi.font_h2, 32, top + 20, 600, 40, "Stage 3: 低负载 LoRA 微调", COL_TEXT, 0);
}
