//! Stage 4 (AB comparison) and Stage 5 (export delivery) views.
use windows_sys::Win32::Graphics::Gdi::HDC;
use super::model::AppModel;
use super::shell_window::{text_rect, AppRuntime, COL_TEXT};

pub unsafe fn draw_ab(rt: &mut AppRuntime, hdc: HDC, _w: i32, top: i32, _h: i32, _model: &AppModel) {
    text_rect(hdc, &rt.gdi.font_h2, 32, top + 20, 600, 40, "Stage 4: AB 对比验收", COL_TEXT, 0);
}

pub unsafe fn draw_export(rt: &mut AppRuntime, hdc: HDC, _w: i32, top: i32, _h: i32, _model: &AppModel) {
    text_rect(hdc, &rt.gdi.font_h2, 32, top + 20, 600, 40, "Stage 5: 模型打包交付", COL_TEXT, 0);
}
