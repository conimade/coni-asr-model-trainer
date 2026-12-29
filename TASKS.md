
---

# 3. 原子化开发任务清单（`TASKS.md`）

以下任务按依赖顺序拆分为 **5 个阶段共 16 个原子任务（`T01`–`T16`）**，每个任务均包含明确的文件范围、实现要求与验收标准，适合你或 AI Coding Agent 逐项闭环推进：

```markdown
# TASKS.md — SenseVoice Personal Studio 原子化开发任务清单

> **执行说明**：按顺序每次推进 1 个 `[ ]` 任务，完成编码并通过本地单元测试或运行验证后标记为 `[x]`。

---

## 阶段一：工程骨架、持久化状态机与原生窗口基座

- [x] **T01：初始化 Rust 工程与核心依赖配置**
  - **目标**：创建 Cargo 项目，配置 `native-shell`、`tokio`、`cpal`、`rubato`、`hound`、`ort`、`serde`、`serde_json` 等依赖，建立 `src/{state,audio,inference,trainer,ui}` 与 `python_worker/` 目录结构。
  - **验收标准**：`cargo check` 在 Windows MSVC 目标下零错误通过。

- [x] **T02：实现五阶段引导状态机与原子持久化（`src/state/`）**
  - **目标**：编写 `WizardStage` 枚举、`ProjectManifest` 结构体及门禁校验方法 `can_proceed()`（实现 45 分钟时长门禁与 100% 校对门禁）；实现 `project.json` 的原子写入（写 `.tmp` 后 `rename` 覆盖）。
  - **验收标准**：编写单元测试验证：时长 `2,699,999 ms` 时门禁锁定，达到 `2,700,000 ms` 时解锁；重启加载 `project.json` 状态完整恢复。

- [x] **T03：搭建 NSH 主窗口与顶部五步门禁导航栏（`src/ui/shell_window.rs`）**
  - **目标**：创建原生窗口主框架，顶部渲染 5 个阶段指示器，底部放置「上一步」与受 `WizardStage::can_proceed()` 控制的「下一步」按钮（附带隐藏调试跳过热键）。
  - **验收标准**：启动程序可正常弹出原生窗口，各阶段视图切换流畅，门禁未满足时「下一步」按钮处于禁用不可点击状态。

---

## 阶段二：纯 Rust 音频采集、Silero VAD 切分与本地粗标引擎

- [x] **T04：实现麦克风采集与 16kHz 单声道实时重采样（`src/audio/capture.rs`）**
  - **目标**：使用 `cpal` 打开默认麦克风输入流，通过 `rubato` 将任意采样率实时转换为 `16000 Hz / Mono / 16-bit PCM`，计算实时音量 RMS 峰值推送给 UI，停止时通过 `hound` 保存为标准 WAV。
  - **验收标准**：录制 5 秒音频保存为 WAV，用音频属性检查采样率严格为 16000Hz、单声道、16-bit，且无杂音爆音。

- [x] **T05：集成 Silero VAD 实现静音剔除与 3~12 秒智能断句（`src/audio/vad.rs`）**
  - **目标**：使用 `ort` 加载 `silero_vad.onnx`，实现长音频（支持录音文件与外部导入音频）人声活动检测，自动过滤纯静音片段，将连续语音按自然停顿切分为 3~12 秒短句，并精确计算累计有效人声毫秒数。
  - **验收标准**：输入一段包含 10 秒静音和 20 秒说话的 30 秒测试音频，输出切分后的短句 WAV 列表，且统计的有效人声时长误差在 ±500ms 以内。

- [x] **T06：实现原版 SenseVoiceSmall ONNX 本地推理与显式内存释放（`src/inference/sensevoice_ort.rs`）**
  - **目标**：封装 `SenseVoiceSmall` INT8 ONNX 模型加载、Fbank 特征提取（或调用配套前端）、贪心解码与 `<|zh|>`/`<|NEUTRAL|>` 控制标签清洗；提供显式的 `unload()` 方法释放 Session 内存。
  - **验收标准**：对测试中文语音推理输出干净带标点文本；调用 `unload()` 后进程内存占用回落至 120MB 以下。

---

## 阶段三：Stage 1 语料积累与 Stage 2 键盘流校对界面

- [x] **T07：实现 Stage 1 提词器跟读与外部音频导入界面（`src/ui/view_stage1.rs`）**
  - **目标**：在 NSH 中构建 Stage 1 视图：顶部大型进度条（`当前分钟数 / 45:00`）、提词器文本展示区（支持加载内置语料库 `corpus.txt`、空格键启停录音并自动标记 `is_verified = true`）、外部 WAV/MP3 导入按钮（后台跑 VAD 累加时长）。
  - **验收标准**：每录完一条提词或导入外部音频，进度条实时增长并自动落盘 `project.json`；满 45 分钟时自动激活「下一步」按钮。

- [x] **T08：实现 Stage 2 批处理粗标流水线与聚焦校对工作台（`src/ui/view_stage2.rs`）**
  - **目标**：进入 Stage 2 时后台自动对自由录音/导入切片跑 `SenseVoiceSmall` 粗标；构建原生列表视图，支持“仅看未确认”过滤、点击/快捷键 `Tab` 调用 Win32 `PlaySound` 试听、`Enter` 确认文本并自动聚焦下一条、`Del` 废弃噪音频段。
  - **验收标准**：修改任意片段文本并按 `Enter` 后自动保存且未确认计数减 1；所有片段确认完毕后自动解锁「进入微调训练」按钮。

---

## 阶段四：Stage 3 低负载 LoRA 微调与 INT8 量化导出闭环

- [x] **T09：实现训练集/验证集清单生成器（`src/trainer/dataset_export.rs`）**
  - **目标**：将所有 `is_verified == true && is_discarded == false` 的片段按 9:1 随机分层划分为训练集与验证集，生成标准 UTF-8 无 BOM 格式的 `train_wav.scp`、`train_text.txt`、`val_wav.scp`、`val_text.txt`。
  - **验收标准**：生成的 `.scp` 与 `.txt` 行数严格一致，路径全部为合法存在的绝对路径。

- [x] **T10：编写 Python 低内存 LoRA 微调与 ONNX 量化导出脚本（`python_worker/`）**
  - **目标**：编写 `run_finetune.py`（调用 `sensevoice2jsonl` 生成 `.jsonl`，配置 `LoRA rank=8`、`batch_size=1`、`gradient_accumulation_steps=8`、`num_workers=0` 进行微调并支持 Checkpoint 断点续训）与 `export_int8_onnx.py`（合并 LoRA 权重并量化输出 `model_quant.onnx`）。
  - **验收标准**：在 16GB 纯 CPU 环境下运行 50 条样本测试集，峰值内存占用 `< 8.5GB`，顺利产出约 240MB 的 `model_quant.onnx`。

- [x] **T11：实现 Tokio 异步训练进程调度与安全控制（`src/trainer/process_mgr.rs`）**
  - **目标**：在启动训练前强制调用 `InferenceEngine::unload()`；通过 `tokio::process::Command` 注入 `OMP_NUM_THREADS=4` 拉起 `run_finetune.py`，异步按行读取输出解析 `Epoch`、`Step`、`Loss` 推送给 UI；支持「安全暂停/终止」强杀子进程回收内存。
  - **验收标准**：点击「安全停止」后 2 秒内 Python 子进程完全退出，任务管理器确认内存立即释放，系统保持流畅不卡顿。

- [x] **T12：构建 Stage 3 低负载训练监控界面（`src/ui/view_stage3.rs`）**
  - **目标**：在 NSH 中展示预设的“16GB 纯 CPU 安全模式”参数卡片、训练轮数选择（默认 3 轮）、实时 Epoch/Step 双进度条、Loss 数值滚动日志，以及「开始训练 / 安全暂停 / 完成后自动休眠」控制项。
  - **验收标准**：训练期间界面实时刷新进度与 Loss，训练完成后自动触发 `export_int8_onnx.py` 并解锁进入 Stage 4。

---

## 阶段五：Stage 4 AB 对比验收、Stage 5 打包交付与绿色分发

- [x] **T13：实现 Stage 4 同句双模型 AB 对比验收台（`src/ui/view_stage4_5.rs`）**
  - **目标**：同时加载「原版 SenseVoice ONNX」与「刚导出的个人微调 ONNX」，支持用户实时按住录音或一键抽取验证集音频，左右双栏同步显示两者的识别文本对比；提供「返回 Stage 1 补充语料」快捷按钮。
  - **验收标准**：同一段录音可同时输出两个模型的转写结果并清晰对比差异。

- [x] **T14：实现 Stage 5 一键导出离线模型包与交付校验（`src/ui/view_stage4_5.rs`）**
  - **目标**：用户选择输出目录后，自动打包复制 `model_quant.onnx`、`tokens.txt`、`am.mvn` 及离线调用说明 `README_DEPLOY.txt`，执行 MD5/大小完整性校验后弹出成功提示并打开文件夹。
  - **验收标准**：导出的目录包含完整推理所需文件，可直接被 `sherpa-onnx` 或原版 ONNX 推理接口正常加载识别。

- [x] **T15：打包绿色免安装 Python 嵌入式训练运行时**
  - **目标**：基于 Windows Embeddable Python 构建精简版 `python_worker/` 目录（仅保留 `funasr`、`ms-swift`、`torch` CPU版、`onnxruntime` 等必要依赖），使 Rust 主程序通过相对路径直接调用，无需用户手动配置环境。
  - **验收标准**：在未安装全局 Python 的纯净测试目录中双击主程序 `.exe`，完整走通从录音到训练导出的全流程。

- [x] **T16：全链路低内存压力与异常恢复回归测试**
  - **目标**：在 16GB 内存 + i5-10310U 环境下模拟 45 分钟语料满载流程，测试中途关闭软件断点续录、校对中途退出恢复、训练中途暂停续训及磁盘空间不足异常处理。
  - **验收标准**：全流程无崩溃、无内存泄漏、无用户数据损坏。

## 阶段六：安装包交付

- [x] **T17：NSIS 安装包打包与一键构建集成**
  - **目标**：将 `scripts\build_release.ps1` 装配好的便携目录（`sensevoice-studio.exe`、`python_worker\` 等）通过 NSIS 打成可交付用户的安装包 `dist\SenseVoiceStudio-Setup-<版本>.exe`；提供 `scripts\installer.nsi` 与 `scripts\build_installer.ps1`，集成到 `tools\build_gui.ps1`（环境检查/自动安装 NSIS、产物校验）并默认随发布构建生成。
  - **验收标准**：运行 `scripts\build_release.ps1` 成功产出安装包；静默安装后程序文件、开始菜单快捷方式与卸载注册项齐全，静默卸载后安装目录、快捷方式与注册项清理干净。