//! Stage 4 (AB comparison) and Stage 5 (export delivery) views.
use windows_sys::Win32::Graphics::Gdi::{HDC, DT_SINGLELINE, DT_WORDBREAK};

use super::model::AppModel;
use super::shell_window::{
    draw_button, draw_button_secondary, fill, text_rect, AppRuntime, UiAction, COL_BORDER,
    COL_CARD, COL_MUTED, COL_PRIMARY, COL_SUCCESS, COL_TEXT,
};

pub unsafe fn draw_ab(
    rt: &mut AppRuntime,
    hdc: HDC,
    w: i32,
    top: i32,
    h: i32,
    model: &AppModel,
) {
    let margin = 32;
    let inner_w = w - margin * 2;
    let ab = &model.ab;

    // ---- Top control card ----
    let head_h = 118;
    fill(hdc, margin, top, inner_w, head_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        top + 10,
        600,
        30,
        "同句双模型 AB 对比验收",
        COL_TEXT,
        DT_SINGLELINE,
    );
    let src = if ab.source_label.is_empty() {
        "尚未抽取对比样本".to_string()
    } else if ab.recording {
        "正在录制实时样本…".to_string()
    } else {
        format!("当前样本：{}", ab.source_label)
    };
    text_rect(
        hdc,
        &rt.gdi.font_small,
        margin + 20,
        top + 44,
        inner_w - 40,
        22,
        &src,
        COL_MUTED,
        DT_SINGLELINE,
    );
    let by = top + 70;
    let can_run = !ab.running && !ab.recording;
    draw_button_secondary(
        rt,
        hdc,
        margin + 20,
        by,
        200,
        38,
        "抽取验证集样本对比",
        UiAction::RunAbOnValidation,
        can_run,
    );
    draw_button_secondary(
        rt,
        hdc,
        margin + 232,
        by,
        210,
        38,
        if ab.recording { "■ 停止录音并对比" } else { "● 录制实时样本对比" },
        UiAction::ToggleAbRecord,
        !ab.running,
    );
    draw_button_secondary(
        rt,
        hdc,
        margin + 454,
        by,
        210,
        38,
        "↩ 返回 Stage 1 补充语料",
        UiAction::BackToStage1,
        !ab.running,
    );
    let has_result = !ab.baseline_text.is_empty() && !ab.finetuned_text.is_empty() && !ab.running;
    draw_button(
        rt,
        hdc,
        margin + inner_w - 220,
        by,
        200,
        38,
        if ab.is_accepted { "✓ 已验收通过" } else { "✓ 验收通过" },
        UiAction::AcceptAb,
        has_result && !ab.is_accepted,
    );
    if ab.is_accepted {
        text_rect(
            hdc,
            &rt.gdi.font_small,
            margin + inner_w - 390,
            by + 10,
            160,
            22,
            "下一步：打包交付 →",
            COL_SUCCESS,
            DT_SINGLELINE,
        );
    }
    let _ = COL_PRIMARY;

    // ---- Two comparison columns ----
    let body_top = top + head_h + 12;
    let body_h = (top + h - body_top).max(120);
    let gap = 16;
    let col_w = (inner_w - gap) / 2;

    let cols = [
        ("原版 SenseVoice ONNX（基线）", &ab.baseline_text, 0x00F0F4F8u32),
        ("个人微调 SenseVoice ONNX（INT8）", &ab.finetuned_text, 0x00F7F2E8u32),
    ];
    for (i, (title, text, bg)) in cols.iter().enumerate() {
        let x = margin + i as i32 * (col_w + gap);
        fill(hdc, x, body_top, col_w, body_h, COL_CARD);
        fill(hdc, x, body_top, col_w, 6, if i == 0 { COL_BORDER } else { COL_SUCCESS });
        text_rect(
            hdc,
            &rt.gdi.font_body,
            x + 16,
            body_top + 16,
            col_w - 32,
            26,
            title,
            COL_TEXT,
            DT_SINGLELINE,
        );
        let box_y = body_top + 52;
        let box_h = body_h - 70;
        fill(hdc, x + 14, box_y, col_w - 28, box_h, *bg);
        let content = if text.is_empty() {
            if ab.running {
                "推理中…"
            } else {
                "点击上方「抽取验证集样本对比」或「录制实时样本对比」开始"
            }
        } else {
            text.as_str()
        };
        text_rect(
            hdc,
            &rt.gdi.font_h2,
            x + 30,
            box_y + 18,
            col_w - 60,
            box_h - 36,
            content,
            COL_TEXT,
            DT_WORDBREAK,
        );
    }
}

pub unsafe fn draw_export(
    rt: &mut AppRuntime,
    hdc: HDC,
    w: i32,
    top: i32,
    h: i32,
    model: &AppModel,
) {
    let margin = 32;
    let inner_w = w - margin * 2;
    let ex = &model.export;

    // ---- Intro / action card ----
    let card_h = 168;
    fill(hdc, margin, top, inner_w, card_h, COL_CARD);
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        top + 12,
        700,
        32,
        "一键导出离线模型包（Stage 5 打包交付）",
        COL_TEXT,
        DT_SINGLELINE,
    );
    let desc = "将微调后的 INT8 ONNX 模型与配套推理文件打包到所选目录，\n\
并自动执行 MD5 与文件大小完整性校验，可直接交付给 sherpa-onnx 或 ONNX Runtime 离线使用。";
    text_rect(
        hdc,
        &rt.gdi.font_body,
        margin + 20,
        top + 48,
        inner_w - 40,
        52,
        desc,
        COL_MUTED,
        DT_WORDBREAK,
    );
    let by = top + 112;
    draw_button(
        rt,
        hdc,
        margin + 20,
        by,
        260,
        42,
        if ex.running { "正在打包并校验…" } else { "选择输出目录并打包交付" },
        UiAction::ExportPackage,
        !ex.running,
    );
    let open_dir = if !ex.last_dir.is_empty() {
        ex.last_dir.clone()
    } else {
        match &model.manifest.stage {
            crate::state::WizardStage::Exported { export_dir } if !export_dir.is_empty() => {
                export_dir.clone()
            }
            _ => model.project_dir.join("deliverable").to_string_lossy().to_string(),
        }
    };
    draw_button_secondary(
        rt,
        hdc,
        margin + 294,
        by,
        200,
        42,
        "打开导出文件夹",
        UiAction::OpenExportDir,
        std::path::Path::new(&open_dir).exists(),
    );
    text_rect(
        hdc,
        &rt.gdi.font_small,
        margin + 510,
        by + 4,
        inner_w - 530,
        36,
        "打包内容：model_quant.onnx · tokens.txt · am.mvn · README_DEPLOY.txt",
        COL_MUTED,
        DT_WORDBREAK,
    );

    // ---- Result card ----
    let res_top = top + card_h + 14;
    let res_h = (top + h - res_top).max(120);
    fill(hdc, margin, res_top, inner_w, res_h, COL_CARD);
    let (badge, badge_color) = if ex.running {
        ("正在导出并校验完整性…", COL_PRIMARY)
    } else if !ex.last_summary.is_empty() {
        ("✓ 导出成功：已通过 MD5 / 大小完整性校验", COL_SUCCESS)
    } else if let crate::state::WizardStage::Exported { export_dir } = &model.manifest.stage {
        if !export_dir.is_empty() {
            ("✓ 已完成导出", COL_SUCCESS)
        } else {
            ("尚未导出模型包", COL_MUTED)
        }
    } else {
        ("尚未导出模型包", COL_MUTED)
    };
    text_rect(
        hdc,
        &rt.gdi.font_h2,
        margin + 20,
        res_top + 14,
        700,
        30,
        badge,
        badge_color,
        DT_SINGLELINE,
    );
    let detail = if !ex.last_summary.is_empty() {
        ex.last_summary.clone()
    } else if !ex.last_dir.is_empty() {
        format!("上次导出目录：{}", ex.last_dir)
    } else {
        "点击「选择输出目录并打包交付」开始。默认目录为项目的 deliverable/ 文件夹。\n导出完成后会自动打开目标文件夹。".to_string()
    };
    text_rect(
        hdc,
        &rt.gdi.font_mono,
        margin + 20,
        res_top + 54,
        inner_w - 40,
        res_h - 70,
        &detail,
        COL_TEXT,
        DT_WORDBREAK,
    );
}
