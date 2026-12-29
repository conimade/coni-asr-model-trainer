//! Stage 1 view: teleprompter reading, free recording and audio import.

use windows_sys::Win32::Graphics::Gdi::{HDC, DT_SINGLELINE, DT_VCENTER};

use super::model::AppModel;
use super::shell_window::{
    draw_button, draw_button_secondary, fill, text_rect, AppRuntime, UiAction, COL_BORDER,
    COL_CARD, COL_DANGER, COL_MUTED, COL_PRIMARY, COL_SUCCESS, COL_TEXT,
};

pub unsafe fn draw(rt: &mut AppRuntime, hdc: HDC, w: i32, top: i32, h: i32, model: &AppModel) {
    let margin = 32;
    let inner_w = w - margin * 2;
    let mut y = top;

    // ---- Progress card ----
    let card_h = 112;
    fill(hdc, margin, y, inner_w, card_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        y + 12,
        520,
        32,
        &format!("有效人声进度  {}", model.progress_label()),
        COL_TEXT,
        0,
    );
    let pct = (model.progress_fraction() * 100.0).round() as i32;
    text_rect(
        hdc,
        &rt.gdi.font_body,
        margin + inner_w - 220,
        y + 16,
        200,
        28,
        &format!("{pct}%  目标 45:00"),
        COL_MUTED,
        DT_SINGLELINE,
    );
    let bar_x = margin + 20;
    let bar_y = y + 58;
    let bar_w = inner_w - 40;
    let bar_h = 28;
    fill(hdc, bar_x, bar_y, bar_w, bar_h, 0x00E6E0DAu32);
    let fill_w = ((bar_w as f32) * model.progress_fraction()).round() as i32;
    if fill_w > 0 {
        let color = if model.manifest.stage.can_proceed() { COL_SUCCESS } else { COL_PRIMARY };
        fill(hdc, bar_x, bar_y, fill_w, bar_h, color);
    }
    text_rect(
        hdc,
        &rt.gdi.font_small,
        bar_x + 10,
        bar_y + 4,
        bar_w - 20,
        bar_h - 8,
        &format!(
            "{:.1} / 2700.0 秒  {}",
            model.valid_speech_ms() as f64 / 1000.0,
            if model.manifest.stage.can_proceed() { "✓ 已满足门禁，可进入下一步" } else { "未满 45 分钟" }
        ),
        0x00FFFFFFu32,
        DT_SINGLELINE,
    );
    y += card_h + 14;

    // ---- Teleprompter / recording card ----
    let prompt_h = if h > 520 { 218 } else { h - 300 };
    let prompt_h = prompt_h.max(150);
    fill(hdc, margin, y, inner_w, prompt_h, COL_CARD);
    let mode = if model.free_record_mode { "自由录音模式" } else { "提词器跟读模式" };
    text_rect(
        hdc,
        &rt.gdi.font_small,
        margin + 20,
        y + 10,
        600,
        20,
        &format!("{mode}  ·  第 {} 条 / 共 {} 条", model.prompt_index + 1, AppModel::corpus().len()),
        COL_PRIMARY,
        DT_SINGLELINE,
    );
    let display_prompt = if model.free_record_mode {
        "请自由口述任意内容，结束后自动按停顿切分为 3~12 秒短句".to_string()
    } else {
        model.prompt_text.clone()
    };
    text_rect(
        hdc,
        &rt.gdi.font_h1,
        margin + 24,
        y + 38,
        inner_w - 48,
        prompt_h - 110,
        &display_prompt,
        0x002A2A2Au32,
        0,
    );

    // controls row inside card
    let cy = y + prompt_h - 58;
    let rec_label = if model.is_recording {
        format!("■ 停止并保存 ({:.1}s)", model.recording_elapsed_ms as f64 / 1000.0)
    } else if model.free_record_mode {
        "● 开始自由录音 (空格)".to_string()
    } else {
        "● 开始跟读录音 (空格)".to_string()
    };
    draw_button(rt, hdc, margin + 20, cy, 270, 40, &rec_label, UiAction::ToggleRecord, !model.import_running);
    draw_button_secondary(
        rt,
        hdc,
        margin + 300,
        cy,
        200,
        40,
        if model.free_record_mode { "切换到提词跟读" } else { "切换到自由录音" },
        UiAction::ToggleRecordMode,
        !model.is_recording,
    );
    draw_button_secondary(rt, hdc, margin + 510, cy, 150, 40, "重录 (←)", UiAction::ReRecord, !model.free_record_mode && !model.is_recording);
    draw_button_secondary(rt, hdc, margin + 670, cy, 190, 40, "下一条提词 (→/Enter)", UiAction::NextPrompt, !model.free_record_mode && !model.is_recording);

    // RMS meter at right side of controls row if room
    let rms_x = margin + 880;
    if rms_x + 260 < margin + inner_w {
        let db = model.rms_db;
        let frac = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
        let mw = 240i32;
        fill(hdc, rms_x, cy + 12, mw, 16, 0x00E6E0DAu32);
        fill(hdc, rms_x, cy + 12, (mw as f32 * frac) as i32, 16, if db > -12.0 { COL_DANGER } else { COL_SUCCESS });
        text_rect(
            hdc,
            &rt.gdi.font_small,
            rms_x,
            cy - 8,
            240,
            18,
            &format!("输入电平 {:.1} dB", if model.is_recording { db } else { -90.0 }),
            COL_MUTED,
            DT_SINGLELINE,
        );
    }
    y += prompt_h + 14;

    // ---- Import card ----
    let import_h = (top + h - y).max(96);
    if import_h >= 80 {
        fill(hdc, margin, y, inner_w, import_h, COL_CARD);
        text_rect(
            hdc,
            &rt.gdi.font_body,
            margin + 20,
            y + 10,
            520,
            26,
            &format!(
                "外部音频导入（WAV / MP3 / FLAC / M4A / OGG）· 已保存片段 {} 个 · 未确认 {} 个",
                model.manifest.clips.iter().filter(|c| !c.is_discarded).count(),
                model.manifest.clips.iter().filter(|c| !c.is_verified && !c.is_discarded).count()
            ),
            COL_TEXT,
            DT_SINGLELINE,
        );
        let iy = y + std::cmp::min(44, import_h - 46);
        if import_h > 60 {
            draw_button_secondary(rt, hdc, margin + 20, iy, 200, 38, "导入音频文件…", UiAction::ImportFile, !model.is_recording && !model.import_running);
            draw_button_secondary(rt, hdc, margin + 232, iy, 220, 38, "导入演示音频 (30s)", UiAction::ImportDemoAudio, !model.is_recording && !model.import_running);
            text_rect(
                hdc,
                &rt.gdi.font_small,
                margin + 466,
                iy + 8,
                inner_w - 486,
                24,
                if model.import_running { "正在后台解码并运行 VAD 切分…" } else { "导入后自动静音剔除并切分为 3~12 秒片段，累加有效人声时长" },
                if model.import_running { COL_PRIMARY } else { COL_MUTED },
                DT_SINGLELINE,
            );
        }
    }
    let _ = COL_BORDER;
}
