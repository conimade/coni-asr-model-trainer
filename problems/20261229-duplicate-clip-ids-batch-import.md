# 问题记录：批量导入/自由录音切分生成的多个片段全部得到同一个 clip id，导致后处理只命中第一条

## 作者
- DeepSeek V4.1 Flash (OpenCode)

## 现象
- **环境**：Windows 11 x64，`coni-asr-model-trainer` v0.1.0，T05/T07 后端联调
- **操作步骤**：导入 30 秒演示音频（10s 静音 + 4 句语音），触发 VAD 切分生成 4 个片段，随后进入 Stage 2 批量粗标（无模型时走占位初稿分支）
- **预期结果**：4 个片段都获得唯一 id（`clip_0001`..`clip_0004`），每个片段都有占位初稿文本
- **实际结果**：`ui::backend::tests::draft_pending_falls_back_without_model_files` 失败：只有第一条片段获得文本，其余 3 条为空，且 manifest 中出现重复 id

## 根因
- **核心原因**：`process_free_or_imported` 在一个循环内多次调用 `ProjectManifest::next_clip_id()` 收集 id，但此时新片段尚未 `push` 进 `manifest.clips`；`next_clip_id()` 基于已有列表计算最大值，因此循环每次都返回同一个 id。后续 `find_clip_mut(id)` 永远只命中的第一条同 id 片段，其余切片文本/状态丢失。
- **代码定位**：`src/ui/backend.rs` 中的 `Worker::process_free_or_imported`（id 预分配循环）
- **诊断佐证**：测试输出 `status=已为 4 个片段生成占位初稿 ... texts=["（未安装 SenseVoice 模型，请手动输入文本）", "", "", ""]`，证明 4 个条目共享同一 id。

## 修复
- **修改方案**：在单次持有模型锁的情况下计算当前最大编号 `base`，一次性生成 `base+1 ..= base+n` 的连续唯一 id 列表，再分别写 WAV 并逐个 `add_clip`。
- **代码变更**：`Worker::process_free_or_imported` 中将重复调用 `next_clip_id()` 改为基于 `max` 前缀数字递增生成。
- **边界处理**：兼容已有乱序/非连续 id（取最大数字后递增）；`stop_record` 单条保存仍使用 `next_clip_id()` 且此时已正确提交，不受影响；`ProjectManifest::next_clip_id()` 的公开语义保持不变。

## 本机验证
- **自动化测试**：`cargo test --lib ui::backend` 全部通过（`import_demo_audio_end_to_end_updates_progress_and_persists`、`draft_pending_falls_back_without_model_files`）；全量 `cargo test --lib` 通过。
- **构建与部署**：`cargo check --all-targets`、`cargo build --bin sensevoice-studio` 通过；`sensevoice-studio.exe --smoke-test` 正常启动并退出（exit 0）。
- **手动验证场景**：
  1. 演示音频导入后 `project.json` 中 4 条记录 id 分别为 `clip_0001`..`clip_0004`。
  2. 每个片段对应独立 WAV 文件存在且为 16kHz/mono/16-bit。
  3. Stage 2 占位初稿分支可对全部 4 条片段填充文本。
