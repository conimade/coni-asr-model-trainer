# 问题记录：模型下载脚本不支持断点续传/进度显示，且与官方 sherpa-onnx bundle 文件布局不兼容；打包在缺少 am.mvn 时失败

## 作者
- DeepSeek V4.1 Flash (OpenCode)

## 现象
- **环境**：Windows 11 x64，`coni-asr-model-trainer` v0.1.0，需通过本机代理 `http://127.0.0.1:7897` 下载官方模型资产
- **操作步骤**：
  1. 运行旧版 `scripts/fetch_models.ps1` 下载 `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2`（约 1.05 GB）
  2. 解压后检查安装结果并对真实模型执行 Stage 5 打包导出
- **预期结果**：下载可见进度、支持中断续传；安装后 `models/sensevoice-small/` 含可用模型与词表；真实模型可成功打包为离线交付包
- **实际结果**：
  1. 旧脚本用 `Invoke-WebRequest` 无进度且不能续传；改用 aria2c 后链路中途因连接限速退出（exit code 5），需手动重试才能续传。
  2. 官方 bundle 内实际文件为 `model.onnx`、`model.int8.onnx`、`tokens.txt`（无 `model_quant.onnx`，无 `am.mvn`），旧脚本因查找 `model_quant.onnx` 抛错 `model_quant.onnx not found inside archive`。
  3. `src/trainer/package.rs` 在真实模型模式强制要求 `am.mvn`，导致官方 bundle 场景 Stage 5 打包失败。

## 根因
- **核心原因**：
  1. 下载函数缺少断点续传/重试与进度展示，也未保存 `.aria2` 控制文件状态。
  2. 脚本按 FunASR 导出的 `model_quant.onnx + am.mvn` 假设硬编码了归档内文件名。
  3. 打包器沿用「必须有 am.mvn」假设；实际上 SenseVoiceSmall 官方 sherpa-onnx ONNX 自带前端归一化，`am.mvn` 仅在部分 FunASR 导出中存在。
- **代码定位**：
  - `scripts/fetch_models.ps1` 的 `Invoke-Download`、bundle 解压与文件拷贝分支
  - `scripts/setup_portable_python.ps1` 的下载逻辑
  - `src/trainer/package.rs` 的 `export_model_package`（am.mvn 拷贝与完整性校验）
- **诊断佐证**：`tar -tjf` 列出归档内容仅含 `model.onnx`、`model.int8.onnx`、`tokens.txt`、`test_wavs/`；真实模型测试 `real_model_package_export_and_md5_verification` 在官方 bundle 下验证 3 文件包（model_quant.onnx、tokens.txt、README_DEPLOY.txt）MD5 一致。

## 修复
- **修改方案**：
  1. `fetch_models.ps1` 新增下载器选择：优先 `aria2c --continue=true`（多连接、进度摘要、`.aria2` 控制文件续传、8 次自动重试），其次 `curl.exe -C -`（续传 + 进度条），最后回退 `Invoke-WebRequest`；支持 `-Proxy` / 环境变量 / 自动探测本机 7897/7890/10809 代理，`-NoProxy` 可禁用；`-Connections` 可调并发数；`-FetchRuntime` 可联动准备便携 Python 运行时。
  2. 归档解压后同时兼容 `model_quant.onnx` / `model.int8.onnx` / `model.onnx` + `tokens.txt`（可选 `am.mvn`），并保留 `test_wavs/` 到 `models/test_wavs/` 供真实模型验收；下载归档持久化在 `project/downloads/`，中断后重跑同一命令即可续传（存在 `.aria2` 控制文件时不会误判为已完成）。
  3. `setup_portable_python.ps1` 同样采用 aria2c/curl 断点续传下载。
  4. `package.rs` 将 `am.mvn` 改为可选：存在则拷贝并校验；不存在且为真实模型时跳过，并在 `README_DEPLOY.txt` 中明确说明；dry-run 占位包仍生成占位 `am.mvn`。缺少 `tokens.txt` 或 `model_quant.onnx` 仍报错。
  5. `find_onnx_model` 保持优先 `model_quant.onnx`，并可直接识别官方 `model.int8.onnx`/`model.onnx`。
- **代码变更**：
  - `scripts/fetch_models.ps1`、`scripts/setup_portable_python.ps1`
  - `src/trainer/package.rs`（可选 am.mvn 分支、README 说明、测试更新 `real_model_without_tokens_is_an_error_but_missing_mvn_is_allowed`）
  - `tests/real_model_acceptance.rs`（真实模型/真实 VAD/Stage2+Stage4/打包 MD5 共 4 项）
- **边界处理**：`-Force` 时清空目标文件与 `.aria2` 控制文件重下；已有完整文件默认跳过；代理下载失败自动重试并保留进度；目标目录残留旧 `am.mvn` 时会清理避免误交付；dry-run 与已有单元测试全部保持通过。

## 本机验证
- **自动化测试**：
  - `cargo test --lib`：72 passed / 0 failed / 1 ignored（含更新后的 package 测试）。
  - `cargo test --test real_model_acceptance -- --ignored --test-threads=1 --nocapture`：4 passed（真实 SenseVoice 中英转写、真实 Silero VAD 分段、真实 Stage 2 草稿 + Stage 4 AB 对比、真实模型打包 MD5 校验）。
  - `pwsh -File scripts/fetch_models.ps1 -Proxy http://127.0.0.1:7897`：通过 aria2c 断点续传完成 1.05GB 下载（中途 exit 5 后自动/手动续传成功），解压并安装 `model.int8.onnx`/`model.onnx`/`tokens.txt`/`test_wavs`/`silero_vad.onnx`。
  - `pwsh -File scripts/setup_portable_python.ps1 -SkipDeps`：下载并生成便携 Python 3.11.9 + pip。
- **构建与部署**：`cargo build --bin sensevoice-studio`、`cargo build --release --bin sensevoice-studio` 通过；`--smoke-test` 退出码 0。
- **手动验证场景**：
  1. 删除 `.aria2` 前实时观察下载进度与速度输出，中断后重跑续传成功。
  2. Stage 5 真实模型打包生成 `deliverable/` 含 `model_quant.onnx`（239MB）、`tokens.txt`、`README_DEPLOY.txt`，MD5 与源文件一致。
