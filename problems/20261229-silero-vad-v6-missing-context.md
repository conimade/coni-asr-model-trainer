# 问题记录：Silero VAD v6 ONNX 仅输入 512 采样且未携带 64 采样上下文，真实模型对所有语音输出近零概率

## 作者
- DeepSeek V4.1 Flash (OpenCode)

## 现象
- **环境**：Windows 11 x64，`coni-asr-model-trainer` v0.1.0，`ort 2.0.0-rc.10` + ONNX Runtime 1.22.0，真实模型 `project/models/silero_vad.onnx`（Silero VAD v6，2.2MB）
- **操作步骤**：运行真实模型验收测试 `cargo test --test real_model_acceptance -- --ignored --test-threads=1`，对 `test_wavs/zh.wav`（5.59 秒清晰中文语音）执行 `VadEngine::new(Some(silero_vad.onnx), ...)` 后调用 `segment()` / `speech_probabilities()`
- **预期结果**：`VadEngine::backend()` 为 `Silero`，语音帧概率 > 0.9，切出至少 1 个 3–12 秒语音片段（约 4.3 秒有效语音）
- **实际结果**：`silero vad: 0 clips, 0 ms speech`；逐帧概率恒定在 0.026–0.037 之间（最大值 0.0374），模型完全未检测到语音

## 根因
- **核心原因**：Silero VAD v5/v6 ONNX 的输入窗口并非 512 采样。官方 C++ / Python 参考实现每步将「上一步末尾 64 采样上下文 + 当前 512 采样」拼接成 576 采样输入（`input [1, 576]`），并把本次窗口最后 64 采样保存为下一步上下文；同时 `sr` 采用 `[1]` 形状的一维 int64 张量。项目代码每帧仅送入 512 采样、没有维护 64 采样上下文，且把 `sr` 送成空形状标量，导致模型内部 STFT 帧对齐错位、概率被压制在 ~0.03。
- **代码定位**：`src/audio/vad.rs` 中 `VadEngine::silero_probabilities`
- **诊断佐证**：用 Python onnxruntime 复现同样输入 512、无上下文时最大概率 0.0374；改为 576（64 上下文 + 512）与 `sr=np.array([16000], dtype=int64)` 后，同一 wav 最大概率 0.9997、平均 0.715。

## 修复
- **修改方案**：在 `silero_probabilities` 中维护长度为 64 的 `context` 缓冲（初始全零）；每帧构造长度 576 的输入窗口 `[context | frame]`，推理后将窗口末尾 64 采样复制回 `context`；`sr` 改为 `[1usize]` 一维张量；状态仍为 `[2, 1, 128]` 并在每次推理后深拷贝 `stateN`。
- **代码变更**：`src/audio/vad.rs`：新增 `CONTEXT_SAMPLES = 64`、`INPUT_SAMPLES = FRAME_SAMPLES + 64`、`context` 缓冲与滑窗更新，输入张量形状改为 `[1, 576]`。
- **边界处理**：末尾不足 512 的帧仍补零，上下文取补齐后的窗口末尾，保证帧数与概率一一对应；能量回退路径与现有单元测试不受影响（无模型时仍走 `EnergyFallback`）；音频采样率仍固定为 16 kHz（调用方已重采样）。

## 本机验证
- **自动化测试**：
  - `cargo test --test real_model_acceptance -- --ignored --test-threads=1`：`real_silero_vad_detects_speech_in_upstream_wavs` 通过（`silero vad: 1 clips, 4320 ms speech`），全部 4 项真实模型验收测试通过。
  - `cargo test --lib`：72 passed / 0 failed / 1 ignored。
- **构建与部署**：`cargo build --bin sensevoice-studio` 与 `cargo build --release --bin sensevoice-studio` 通过；`--smoke-test` 退出码 0。
- **手动验证场景**：
  1. 官方 `zh.wav` 在 Silero v6 下切出 1 段 4.32 秒语音片段，符合语音实际时长（5.59 秒中含静音）。
  2. 同一引擎在 `zh.wav` / `en.wav` 上均能产生高置信度语音概率（Python 侧复核 max 0.9997）。
  3. 未提供 `silero_vad.onnx` 时仍回退能量 VAD，原单元测试全部通过。
