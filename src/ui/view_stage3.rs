//! Stage 3 view: low-load CPU-safe training monitor.

use windows_sys::Win32::Graphics::Gdi::{HDC, DT_SINGLELINE};

use super::model::AppModel;
use super::shell_window::{
    draw_button, draw_button_secondary, fill, text_rect, AppRuntime, UiAction, COL_CARD,
    COL_DANGER, COL_MUTED, COL_PRIMARY, COL_SUCCESS, COL_TEXT,
};

pub unsafe fn draw(rt: &mut AppRuntime, hdc: HDC, w: i32, top: i32, h: i32, model: &AppModel) {
    let margin = 32;
    let inner_w = w - margin * 2;
    let cfg = &model.manifest.train_config;
    let tr = &model.training;
    let mut y = top;

    // ---- Preset config card ----
    let card_h = 118;
    fill(hdc, margin, y, inner_w, card_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        y + 10,
        600,
        30,
        "16GB 纯 CPU 安全模式（低内存 LoRA 预设）",
        COL_TEXT,
        DT_SINGLELINE,
    );
    let params = [
        format!("LoRA rank={}  alpha={}  dropout={}", cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout),
        format!("target: q_proj / v_proj"),
        format!(
            "batch={} × grad_accum={}  workers={}",
            cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps, cfg.dataloader_num_workers
        ),
        format!(
            "lr={} cosine  save_steps={}  OMP 线程={}",
            cfg.learning_rate, cfg.save_steps, cfg.max_threads
        ),
        format!("基座模型：{}", cfg.base_model),
    ];
    for (i, line) in params.iter().enumerate() {
        text_rect(
            hdc,
            &rt.gdi.font_small,
            margin + 20 + (i as i32 % 2) * ((inner_w - 40) / 2),
            y + 44 + (i as i32 / 2) * 24,
            (inner_w - 40) / 2 - 10,
            22,
            line,
            COL_MUTED,
            DT_SINGLELINE,
        );
    }
    y += card_h + 12;

    // ---- Epoch selector + controls row ----
    let row_h = 54;
    fill(hdc, margin, y, inner_w, row_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_body,
        margin + 20,
        y + 14,
        160,
        26,
        &format!("训练轮数：{} 轮", cfg.num_train_epochs),
        COL_TEXT,
        DT_SINGLELINE,
    );
    for (idx, n) in [2u32, 3, 4, 5].into_iter().enumerate() {
        let selected = cfg.num_train_epochs == n;
        let bx = margin + 190 + idx as i32 * 72;
        draw_button_secondary(
            rt,
            hdc,
            bx,
            y + 8,
            62,
            38,
            &format!("{n} 轮"),
            UiAction::SetEpochs(n),
            !tr.running,
        );
        if selected {
            fill(hdc, bx, y + 46, 62, 3, COL_PRIMARY);
        }
    }
    let running = tr.running;
    draw_button(
        rt,
        hdc,
        margin + inner_w - 510,
        y + 8,
        190,
        38,
        if running && !tr.export_running { "训练进行中…" } else if tr.export_running { "正在导出 INT8…" } else { "开始训练" },
        UiAction::StartTraining,
        !running,
    );
    draw_button_secondary(
        rt,
        hdc,
        margin + inner_w - 308,
        y + 8,
        150,
        38,
        "安全停止",
        UiAction::StopTraining,
        running,
    );
    let sleep_on = cfg.auto_sleep_after_training;
    draw_button_secondary(
        rt,
        hdc,
        margin + inner_w - 146,
        y + 8,
        126,
        38,
        if sleep_on { "完成后休眠 ✓" } else { "完成后休眠" },
        UiAction::ToggleAutoSleep,
        !running,
    );
    y += row_h + 12;

    // ---- Progress card ----
    let prog_h = 176;
    fill(hdc, margin, y, inner_w, prog_h, COL_CARD);
    let bar_x = margin + 120;
    let bar_w = inner_w - 140;
    let bar_h = 26;

    let total_epochs = tr.total_epochs.max(1);
    let epoch_frac = (tr.epoch as f32 / total_epochs as f32).clamp(0.0, 1.0);
    text_rect(hdc, &rt.gdi.font_body, margin + 20, y + 20, 100, 26, "Epoch", COL_TEXT, DT_SINGLELINE);
    fill(hdc, bar_x, y + 16, bar_w, bar_h, 0x00E6E0DAu32);
    fill(hdc, bar_x, y + 16, (bar_w as f32 * epoch_frac) as i32, bar_h, COL_PRIMARY);
    text_rect(
        hdc,
        &rt.gdi.font_small,
        bar_x + 10,
        y + 20,
        bar_w - 20,
        bar_h - 4,
        &format!("{}/{} 轮", tr.epoch, total_epochs),
        0x00FFFFFFu32,
        DT_SINGLELINE,
    );

    let total_steps = tr.total_steps.max(1);
    let step_frac = (tr.step as f32 / total_steps as f32).clamp(0.0, 1.0);
    text_rect(hdc, &rt.gdi.font_body, margin + 20, y + 70, 100, 26, "Step", COL_TEXT, DT_SINGLELINE);
    fill(hdc, bar_x, y + 66, bar_w, bar_h, 0x00E6E0DAu32);
    fill(hdc, bar_x, y + 66, (bar_w as f32 * step_frac) as i32, bar_h, COL_SUCCESS);
    text_rect(
        hdc,
        &rt.gdi.font_small,
        bar_x + 10,
        y + 70,
        bar_w - 20,
        bar_h - 4,
        &format!("{}/{} 步", tr.step, tr.total_steps),
        0x00FFFFFFu32,
        DT_SINGLELINE,
    );

    let loss_text = match tr.loss {
        Some(l) => format!("Loss：{:.4}", l),
        None => "Loss：--".to_string(),
    };
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        y + 108,
        300,
        32,
        &loss_text,
        if tr.loss.is_some() { COL_TEXT } else { COL_MUTED },
        DT_SINGLELINE,
    );
    let phase = if tr.export_done {
        "训练与 INT8 导出已完成，已解锁下一步（Stage 4 AB 对比验收）".to_string()
    } else if tr.export_running {
        "训练完成，正在合并 LoRA 并量化导出 model_quant.onnx…".to_string()
    } else if tr.running {
        "训练中：Python 独立进程运行，主界面保持流畅".to_string()
    } else if let Some(e) = &tr.error {
        format!("错误：{e}")
    } else if tr.paused {
        "已暂停/停止：再次点击开始训练将从最近 Checkpoint 断点续训".to_string()
    } else if model.manifest.stage.can_proceed() {
        "训练已完成，可点击右下角「下一步」进入 Stage 4 AB 验收".to_string()
    } else {
        "就绪：点击「开始训练」启动 16GB CPU 安全模式微调（自动导出 INT8 ONNX）".to_string()
    };
    text_rect(
        hdc,
        &rt.gdi.font_body,
        margin + 320,
        y + 114,
        inner_w - 340,
        28,
        &phase,
        if tr.error.is_some() { COL_DANGER } else if tr.export_done { COL_SUCCESS } else { COL_MUTED },
        DT_SINGLELINE,
    );
    // Memory hint
    let mem = if model.inference_loaded {
        "推理引擎：已加载（训练前会自动 unload 释放内存）"
    } else {
        "推理引擎：已卸载 / 未加载（模型内存已释放）"
    };
    text_rect(
        hdc,
        &rt.gdi.font_small,
        margin + 20,
        y + 148,
        inner_w - 40,
        20,
        mem,
        COL_MUTED,
        DT_SINGLELINE,
    );
    y += prog_h + 12;

    // ---- Loss log card ----
    let log_h = (top + h - y).max(80);
    fill(hdc, margin, y, inner_w, log_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_small,
        margin + 20,
        y + 8,
        400,
        20,
        &format!("训练日志（最近 {} 条，最新在底部）", tr.log_lines.len()),
        COL_MUTED,
        DT_SINGLELINE,
    );
    let line_h = 20i32;
    let max_lines = ((log_h - 36) / line_h).max(0) as usize;
    let start = tr.log_lines.len().saturating_sub(max_lines);
    let lines: Vec<String> = {
        let mut v: Vec<String> = tr.log_lines[start..].to_vec();
        if v.is_empty() {
            v.push("（暂无日志，开始训练后实时显示 Epoch / Step / Loss）".into());
        }
        v
    };
    for (i, line) in lines.iter().enumerate() {
        let ly = y + 32 + i as i32 * line_h;
        if ly + line_h > y + log_h {
            break;
        }
        text_rect(
            hdc,
            &rt.gdi.font_mono,
            margin + 20,
            ly,
            inner_w - 40,
            line_h,
            line,
            if line.starts_with("[ERROR]") { COL_DANGER } else { COL_TEXT },
            DT_SINGLELINE,
        );
    }
}
