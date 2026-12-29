# 问题记录：tokens.txt 中数字 token（如 `0 9690`）被误判为 id-first 格式，导致英文转写结果中出现 9693/9696/9697 等错误数字

## 作者
- DeepSeek V4.1 Flash (OpenCode)

## 现象
- **环境**：Windows 11 x64，`coni-asr-model-trainer` v0.1.0，真实 SenseVoiceSmall ONNX（`project/models/sensevoice-small/model.int8.onnx` + `tokens.txt`）
- **操作步骤**：使用真实模型加载 `tokens.txt`，对官方测试音频 `test_wavs/en.wav` 执行 `SenseVoiceEngine::transcribe`
- **预期结果**：输出 `the tribal chieftain called for the boy and presented him with fifty pieces of code`
- **实际结果**：输出 `the tribal chieftain called for9693 boy9696 presented him with fifty pieces9697 code`；中文 `zh.wav` 正常（`开饭时间早上九点至下午五点`），因此问题只在英文常用 token 上暴露

## 根因
- **核心原因**：`tokens.txt` 采用 sherpa-onnx 的「token id」行格式（如 `▁the 3`、`0 9690`、`1 9691` …）。旧解析逻辑只要每行第一个字段能解析为数字，就按「id token」格式处理。对于文件后部的数字 token 行 `0 9690`…`9 9699`，第一字段 `0..9` 被当作 id，导致真正的 id 0..9（`<unk>`、`<s>`、`</s>`、`▁the`、`s`、`▁to`、`▁and`、`▁of`…）被覆盖成字符串 `"9690".."9699"`。模型输出 id 3/6/7 时因此得到 `"9693"/"9696"/"9697"`。
- **代码定位**：`src/inference/text_clean.rs` 中 `parse_tokens_file`
- **诊断佐证**：检查 `tokens.txt` 第 9691–9700 行确认为 `0 9690`…`9 9699`；解析后 `tokens[3] == "9693"`，而模型对 `en.wav` 的贪婪解码 id 序列中包含 3、6、7。

## 修复
- **修改方案**：按行拆分后先看最后一个字段是否为数字：是则一律按 token-first（`token... id`）解析，把最后一个字段当 id、其余拼接为 token；仅当最后字段非数字且首字段为数字时按 id-first（`id token...`）解析。这样同时兼容两种格式，且数字 token 不再被误认为 id。
- **代码变更**：`src/inference/text_clean.rs`：重写 `parse_tokens_file` 的格式判别分支；新增回归测试 `parses_numeric_tokens_without_confusing_them_for_ids`，断言 `tokens[0]=="<unk>"`、`tokens[3]=="▁the"`、`tokens[9690]=="0"`、`tokens[9693]=="3"`、`tokens[9699]=="9"`。
- **边界处理**：保留原有 id-first 格式支持（`0 <blank>` 行末非数字）；对 `▁` 等 SentencePiece 标记的清理仍由 `clean_transcript` 处理，不受影响。

## 本机验证
- **自动化测试**：
  - `cargo test --lib inference::text_clean`：6 passed。
  - `cargo test --test real_model_acceptance -- --ignored --test-threads=1 --nocapture`：`en.wav` 输出修正为 `the tribal chieftain called for the boy and presented him with fifty pieces of code`；Stage 2 批量草稿英文结果同步修正；全部 4 项真实模型测试通过。
- **构建与部署**：`cargo build --bin sensevoice-studio` 通过；`--smoke-test` 退出码 0。
- **手动验证场景**：
  1. `zh.wav` 仍输出 `开饭时间早上九点至下午五点`，无回归。
  2. 真实后端 Stage 2 草稿两条片段分别输出正确中/英文文本。
  3. 数字 token 解析回归测试覆盖 `0..9` 与 `9690..9699` 双向映射。
