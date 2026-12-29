//! Stage 2 view: batch draft pipeline and focused keyboard review workbench.

use windows_sys::Win32::Graphics::Gdi::{HDC, DT_END_ELLIPSIS, DT_SINGLELINE, DT_WORDBREAK};

use super::model::AppModel;
use super::shell_window::{
    draw_button, draw_button_secondary, fill, text_rect, AppRuntime, UiAction, COL_BORDER,
    COL_CARD, COL_MUTED, COL_PRIMARY, COL_SUCCESS, COL_TEXT,
};

pub unsafe fn draw(rt: &mut AppRuntime, hdc: HDC, w: i32, top: i32, h: i32, model: &AppModel) {
    let margin = 32;
    let inner_w = w - margin * 2;

    // Summary strip
    let active = model.manifest.active_clip_count();
    let verified = model.manifest.verified_active_clip_count();
    let unverified = active.saturating_sub(verified);
    let speech_ms = model.manifest.retained_speech_ms();
    let summary_h = 74;
    fill(hdc, margin, top, inner_w, summary_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        top + 10,
        360,
        32,
        &format!("剩余未确认：{unverified} / {active}"),
        if unverified == 0 { COL_SUCCESS } else { COL_TEXT },
        DT_SINGLELINE,
    );
    text_rect(
        hdc,
        &rt.gdi.font_body,
        margin + 400,
        top + 16,
        520,
        26,
        &format!(
            "有效总时长 {:.1} 分钟 / 需 ≥40.0 分钟  ·  已确认 {} 个",
            speech_ms as f64 / 60000.0,
            verified
        ),
        if speech_ms >= crate::state::MIN_RETAINED_SPEECH_MS { COL_SUCCESS } else { COL_MUTED },
        DT_SINGLELINE,
    );
    draw_button_secondary(
        rt,
        hdc,
        margin + inner_w - 250,
        top + 16,
        230,
        40,
        if model.only_unverified { "过滤：仅看未确认 ✓" } else { "过滤：显示全部" },
        UiAction::ToggleFilter,
        true,
    );

    let body_top = top + summary_h + 14;
    let body_h = (top + h - body_top).max(120);
    let left_w = ((inner_w as f32) * 0.44) as i32;
    let right_x = margin + left_w + 14;
    let right_w = inner_w - left_w - 14;

    // Left list
    fill(hdc, margin, body_top, left_w, body_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_body,
        margin + 14,
        body_top + 8,
        left_w - 28,
        24,
        &format!(
            "片段列表（{} 条，↑/↓ 切换）",
            model.review_rows().len()
        ),
        COL_MUTED,
        DT_SINGLELINE,
    );
    let rows = model.review_rows();
    let row_h = 54i32;
    let list_y = body_top + 38;
    let max_rows = ((body_h - 46) / row_h).max(0) as usize;
    let selected_idx = model
        .selected_clip
        .as_ref()
        .and_then(|id| rows.iter().position(|r| &r.id == id))
        .unwrap_or(0);
    let start_idx = if rows.is_empty() {
        0
    } else if max_rows == 0 {
        0
    } else if selected_idx >= max_rows {
        selected_idx + 1 - max_rows
    } else {
        0
    };
    for (vis, row) in rows.iter().skip(start_idx).take(max_rows).enumerate() {
        let idx = start_idx + vis;
        let ry = list_y + vis as i32 * row_h;
        let selected = idx == selected_idx;
        if selected {
            fill(hdc, margin + 6, ry, left_w - 12, row_h - 4, 0x00F3E3CFu32);
        }
        let badge = if row.verified { "✓" } else { "●" };
        let color = if row.verified { COL_SUCCESS } else { COL_PRIMARY };
        text_rect(
            hdc,
            &rt.gdi.font_body,
            margin + 14,
            ry + 4,
            24,
            22,
            badge,
            color,
            DT_SINGLELINE,
        );
        text_rect(
            hdc,
            &rt.gdi.font_small,
            margin + 40,
            ry + 4,
            left_w - 58,
            20,
            &format!(
                "{}  {:.1}s  {}  {}",
                row.id,
                row.duration_ms as f64 / 1000.0,
                row.source,
                if row.verified { "已确认" } else { "待确认" }
            ),
            COL_MUTED,
            DT_SINGLELINE | DT_END_ELLIPSIS,
        );
        text_rect(
            hdc,
            &rt.gdi.font_body,
            margin + 40,
            ry + 24,
            left_w - 58,
            24,
            &row.text.replace('\n', " "),
            COL_TEXT,
            DT_SINGLELINE | DT_END_ELLIPSIS,
        );
    }
    if rows.is_empty() {
        text_rect(
            hdc,
            &rt.gdi.font_body,
            margin + 20,
            list_y + 10,
            left_w - 40,
            60,
            "当前过滤条件下没有片段。\n可点击右上角切换为「显示全部」。",
            COL_MUTED,
            DT_WORDBREAK,
        );
    }

    // Right editor panel
    fill(hdc, right_x, body_top, right_w, body_h, COL_CARD);
    let pad = 20;
    let rx = right_x + pad;
    let rw = right_w - pad * 2;
    if let Some(clip) = model
        .selected_clip
        .as_ref()
        .and_then(|id| model.manifest.find_clip(id))
    {
        text_rect(
            hdc,
            &rt.gdi.font_h2,
            rx,
            body_top + 12,
            400,
            32,
            &format!("{}  ({:.2}s)", clip.id, clip.duration_ms as f64 / 1000.0),
            COL_TEXT,
            DT_SINGLELINE,
        );
        let src = match clip.source {
            crate::state::ClipSource::PromptRead => "提词跟读",
            crate::state::ClipSource::FreeRecord => "自由录音",
            crate::state::ClipSource::Imported => "外部导入",
        };
        text_rect(
            hdc,
            &rt.gdi.font_small,
            rx,
            body_top + 44,
            rw,
            20,
            &format!(
                "来源：{src}  ·  路径：{}  ·  {}",
                clip.wav_rel_path,
                if clip.is_verified { "已人工确认" } else { "待人工确认" }
            ),
            COL_MUTED,
            DT_SINGLELINE | DT_END_ELLIPSIS,
        );

        // buttons row
        let by = body_top + 72;
        draw_button_secondary(rt, hdc, rx, by, 170, 38, "▶ 试听当前 (Tab)", UiAction::PlayClip, true);
        draw_button_secondary(rt, hdc, rx + 182, by, 130, 38, "← 上一条", UiAction::SelectPrev, true);
        draw_button_secondary(rt, hdc, rx + 324, by, 130, 38, "下一条 →", UiAction::SelectNext, true);

        // edit box
        let edit_y = by + 52;
        let edit_h = (body_top + body_h - edit_y - 62).max(80);
        text_rect(
            hdc,
            &rt.gdi.font_small,
            rx,
            edit_y - 20,
            rw,
            18,
            "校对文本（直接键入修改，Backspace 删除）：",
            COL_MUTED,
            DT_SINGLELINE,
        );
        fill(hdc, rx, edit_y, rw, edit_h, 0x00FAFAFAu32);
        // border
        fill(hdc, rx, edit_y, rw, 1, COL_BORDER);
        fill(hdc, rx, edit_y + edit_h - 1, rw, 1, COL_BORDER);
        fill(hdc, rx, edit_y, 1, edit_h, COL_BORDER);
        fill(hdc, rx + rw - 1, edit_y, 1, edit_h, COL_BORDER);
        let display = format!("{}|", model.edit_text);
        text_rect(
            hdc,
            &rt.gdi.font_h2,
            rx + 12,
            edit_y + 10,
            rw - 24,
            edit_h - 20,
            &display,
            COL_TEXT,
            DT_WORDBREAK,
        );

        // action buttons at bottom
        let ay = body_top + body_h - 54;
        draw_button(rt, hdc, rx, ay, 230, 40, "✓ 确认并下一条 (Enter)", UiAction::ConfirmClip, true);
        draw_button(rt, hdc, rx + 244, ay, 210, 40, "废弃噪音频段 (Ctrl+Del)", UiAction::DiscardClip, true);
    } else {
        text_rect(
            hdc,
            &rt.gdi.font_h2,
            rx,
            body_top + 40,
            rw,
            80,
            "没有待校对的片段。\n请返回 Stage 1 录制或导入音频。",
            COL_MUTED,
            DT_WORDBREAK,
        );
    }
}
