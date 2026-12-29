# SenseVoice Personal Studio

离线个人语音识别模型微调工作台 —— 基于 Rust（原生 Win32 界面）+ Python（LoRA 微调 / INT8 ONNX 导出）的 Windows 桌面应用。

本工具将「录音/导入 → 校对 → 9:1 分层数据集导出 → LoRA 微调 → 同句 AB 验收 → 离线模型包交付」五个阶段串成一条受门禁保护的向导流程，所有个人录音与模型数据均保存在本地，不上传云端。

---

## 功能特性

- **五阶段向导工作流**（`src/state/`）
  - 阶段间门禁严格校验：阶段 1 需 ≥ 45 分钟有效语料；阶段 2 需 100% 文本校对；阶段 4 需人工 AB 验收通过后才解锁阶段 5。
  - `project.json` 原子写入（`.tmp` → `fsync` → `rename`），崩溃/断电后可恢复。
- **Stage 1：语料采集**
  - 提词器朗读、自由录音、外部音频/视频导入；cpal 采集 + rubato 重采样到 16 kHz 单声道 WAV，实时 RMS/时长进度。
  - Silero VAD v5/v6（64 采样上下文 + 512 采样窗口 = 576 输入）自动静音切除与 3–12 秒断句，无模型时自动回退到能量 VAD。
- **Stage 2：校对工作台**
  - SenseVoice ONNX 批量草稿转写（无模型时使用占位文本）。
  - 键盘流校对（空格播放、Tab 确认并下一条、快捷键编辑），100% 确认后解锁训练。
- **Stage 3：训练与导出**
  - 分层 9:1 数据集导出（`train_wav.scp`/`train_text.txt`/`val_*`，绝对路径、UTF-8 无 BOM）。
  - Python 子进程隔离：Windows Job Object（关闭即杀进程树）+ 线程数限制 + 内存/CPU 环境约束；点击停止 2 秒内安全终止。
  - 实时解析 loss/step/epoch 并绘制双进度条与训练日志；完成后自动导出 INT8 ONNX 并显式 `unload()` 释放推理内存。
  - 支持断点续训与 `SVAS_DRY_RUN=1` 离线演示链路。
- **Stage 4：AB 对比验收**
  - 连接同一验证集样本或实时录制新样本，依次加载原版与微调模型（峰值不同时占用两个会话），左右对照输出文本，人工点击「验收通过」后解锁交付。
- **Stage 5：打包交付**
  - 一键导出 `model_quant.onnx`、`tokens.txt`、`README_DEPLOY.txt`（若模型目录提供 `am.mvn` 则一并打包，官方 sherpa-onnx bundle 无该文件时自动省略并在说明中注明），逐文件 MD5 与大小完整性校验，并自动打开输出目录。
- **便携 Python 运行时**
  - 主程序按相对路径优先调用 `python_worker/runtime/python.exe`，无需系统全局 Python；未找到时依次回退 `SVAS_PYTHON` 与 PATH `python`。

---

## 目录结构

```
coni-asr-model-trainer/  (仓库根)
├─ src/
│  ├─ state/        五阶段状态机、manifest 与原子持久化
│  ├─ audio/        采集、重采样、VAD、WAV/多格式解码
│  ├─ inference/    SenseVoice ONNX 推理、Fbank/LFR/CMVN、文本清洗
│  ├─ trainer/      数据集导出、Python 进程监管、交付包打包校验
│  └─ ui/           原生 Win32 窗口、阶段视图、控制器与后台 Worker
├─ python_worker/
│  ├─ run_finetune.py         LoRA 微调（支持断点续训 / --dry-run）
│  ├─ export_int8_onnx.py     合并 LoRA 并导出 INT8 ONNX（支持 --dry-run）
│  ├─ requirements.txt
│  └─ README.md
├─ scripts/
│  ├─ fetch_models.ps1        aria2c/curl 断点续传下载模型 + 可选运行时
│  ├─ setup_portable_python.ps1  构建便携嵌入式 Python 运行时
│  ├─ build_release.ps1       装配便携发布目录并调用 NSIS 打包
│  ├─ build_installer.ps1     调用 makensis 生成安装包 Setup.exe
│  └─ installer.nsi           NSIS 安装/卸载脚本
├─ tests/full_chain_regression.rs  全链路回归测试
├─ docs/PRD.md, docs/TECH_SPEC.md  需求与技术规范
├─ problems/                  问题分析与修复报告
├─ models/                    本地模型资产（不提交 Git）
└─ TASKS.md                   原子化任务清单
```

---

## 快速开始

### 1. 环境要求

- Windows 10/11 x64
- Rust 稳定版（MSVC 工具链）与 Cargo
- PowerShell 7（`pwsh`，脚本兼容 Windows PowerShell 5.1 的主要逻辑）
- 可选：`aria2c`（推荐，支持多连接与断点续传）、`curl.exe`（Windows 自带）

### 2. 准备模型资产

```powershell
# 自动下载 SenseVoiceSmall（model.int8.onnx / model.onnx / tokens.txt）、silero_vad.onnx 与 onnxruntime.dll
# 支持断点续传与进度条；如使用代理可显式指定 -Proxy
pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -Proxy http://127.0.0.1:7897

# 若还需同时准备便携 Python 运行时（含 CPU 版 PyTorch / funasr / ms-swift）
pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -Proxy http://127.0.0.1:7897 -FetchRuntime
```

下载说明：

- `scripts/fetch_models.ps1` 优先使用 `aria2c -c` 多连接断点续传并显示实时进度，在 `project\downloads\` 保留 `.aria2` 控制文件；网络中断或连接过慢（如 aria2 exit code 5）会自动重试续传，手动重跑同一条命令也可继续；
- 仅在实际需要下载且系统缺少 `aria2c` 时自动安装：依次尝试 `winget install aria2.aria2`、`choco install aria2`、`scoop install aria2`，均不可用时自动下载官方便携版到 `project\\tools\\aria2\\aria2c.exe`；仅当自动安装失败才回退到 `curl.exe -C -`；`scripts\\setup_portable_python.ps1` 同样具备此自动安装逻辑；
- 未显式指定 `-Proxy` 时依次读取 `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY`，若均未设置则自动探测本地常用代理端口（7897 / 7890 / 10809）；加 `-NoProxy` 可禁用；`-Connections N` 可调整并发连接数；
- 除模型外还会下载 ONNX Runtime 1.22.0 的 `onnxruntime.dll` 到 `project\models\onnxruntime\`（可用 `-SkipOrt` 跳过）；应用启动时会自动通过 `ORT_DYLIB_PATH` 定位它，无需手动配置 PATH；
- 官方 bundle 内容为 `model.int8.onnx`、`model.onnx`、`tokens.txt` 与 `test_wavs/`（无 `am.mvn`，推理引擎已适配可选 CMVN），Silero VAD 安装到 `project\models\silero_vad.onnx`；模型默认位于 `project\models\sensevoice-small\`，也可设置 `SVAS_MODEL_DIR` 指向自定义目录；
- `-FetchRuntime` 会在下载完成后调用 `scripts\setup_portable_python.ps1` 准备便携 Python 运行时。

### 3. 构建与运行

```powershell
# 调试构建并启动 GUI（默认项目目录为 ./project，可用 --project-dir 指定）
cargo run --bin sensevoice-studio -- --project-dir .\project

# 无界面冒烟自检
cargo run --bin sensevoice-studio -- --smoke-test --project-dir .\smoke_tmp

# 发布构建
cargo build --release --bin sensevoice-studio
```

### 3.1 一键构建（build.cmd）

根目录 `build.cmd` 提供图形化一键构建（PowerShell 5.1 + WinForms）：

- 双击运行：弹出目标选择窗口，可选 `1. 全部（Windows + Android）`、`2. Windows`、`3. Android`
- 构建前自动检查依赖（Rust 工具链与目标、PowerShell 7、MSVC Build Tools、NSIS 3 `makensis`、JDK 17+、Android SDK Command-line Tools / 许可 / SDK 组件），缺失时逐项确认并自动安装
- 命令行/CI：`build.cmd 1|2|3` 直接构建，`build.cmd 2 -CheckOnly` 仅检查环境（不弹窗、不安装）
- Windows 目标调用 `scripts\build_release.ps1`，产物为便携目录 `dist\SenseVoiceStudio\sensevoice-studio.exe` 以及可直接交付用户的安装包 `dist\SenseVoiceStudio-Setup-<版本>.exe`；Android 目标调用 `gradlew.bat assembleDebug`（当前仓库尚未包含 Android/Gradle 工程时会明确报错退出）

### 4. 便携发布包与 NSIS 安装包

```powershell
# 装配 exe + python_worker 脚本，并自动调用 NSIS 生成安装包
pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1

# 如需把嵌入式 Python 运行时一并打入（需先运行 setup_portable_python.ps1）
pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1 -IncludeRuntime

# 仅装配便携目录、不生成安装包
pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1 -SkipInstaller

# 单独把已装配好的目录重新打成安装包（可加 -BuildRelease 先重新装配）
pwsh -ExecutionPolicy Bypass -File scripts\build_installer.ps1
pwsh -ExecutionPolicy Bypass -File scripts\build_installer.ps1 -BuildRelease
```

产物位于 `dist\`：便携目录 `dist\SenseVoiceStudio\` 与可交付用户的安装包 `dist\SenseVoiceStudio-Setup-<版本>.exe`（版本取自 `src/lib.rs` 的 `APP_VERSION`）。安装包基于 NSIS 3（`scripts\installer.nsi`）生成，脚本会自动查找 `NSIS_MAKENSIS` / `NSIS_DIR`、PATH、`tools\nsis`、`windows\build\tools\nsis`、`C:\Program Files (x86)\NSIS`、`D:\soft\NSIS` 等位置的 `makensis.exe`。安装包特性：

- 按当前用户安装（无需管理员权限），默认安装到 `%LOCALAPPDATA%\Programs\SenseVoiceStudio`；
- 创建开始菜单与桌面快捷方式，注册控制面板卸载项（`uninstall.exe`）；
- 快捷方式默认以 `--project-dir "%USERPROFILE%\Documents\SenseVoiceStudio\project"` 启动，个人录音/模型/导出数据保存在“文档\SenseVoiceStudio\project”，卸载时保留用户数据；
- 支持静默安装/卸载：`SenseVoiceStudio-Setup-1.0.0.exe /S`、`uninstall.exe /S`。

便携目录结构：

```
dist/SenseVoiceStudio/
├─ sensevoice-studio.exe
├─ README_DEPLOY.txt
└─ python_worker/
   ├─ run_finetune.py
   ├─ export_int8_onnx.py
   ├─ requirements.txt
   ├─ README.md
   └─ runtime/            # 可选，python.exe 及依赖
```

### 5. 便携 Python 运行时

```powershell
# 下载 Windows Embeddable Python 3.11.9，启用 site-packages，安装 pip 与 CPU 依赖
pwsh -ExecutionPolicy Bypass -File scripts\setup_portable_python.ps1

# 仅创建基础解释器、跳过体积较大的 ML 依赖（用于验证路径/启动逻辑）
pwsh -ExecutionPolicy Bypass -File scripts\setup_portable_python.ps1 -SkipDeps
```

已实测完整运行时（约 1.86 GB，Python 3.11.9）：`torch 2.16.0+cpu`、`onnxruntime 1.32.0`、`funasr 1.5.0`、`ms-swift 4.6.2`、`transformers 5.26.0`、`peft 0.22.0` 均可正常导入；运行时存在时主程序自动优先使用 `python_worker\runtime\python.exe`。

---

## 环境变量

| 变量 | 说明 |
| --- | --- |
| `SVAS_MODEL_DIR` | 覆盖基础模型目录（默认 `<project>/models/sensevoice-small`） |
| `SVAS_PYTHON` | 指定 Python 解释器路径，优先级最高 |
| `SVAS_WORKER_DIR` | 指定 `python_worker` 脚本目录 |
| `SVAS_SPLIT_SEED` | 数据集 9:1 分层切分随机种子 |
| `SVAS_DRY_RUN=1` | 离线演示模式：训练/导出/AB 不依赖 torch、onnxruntime 或真实 ONNX 模型（生成明确标记的占位结果） |
| `SVAS_DEMO_DELAY_MS` | dry-run 时每步模拟延迟（毫秒），用于测试暂停/续训与 UI 进度 |

---

## 开发与测试

```powershell
# 单元测试（库内 72 项 + 1 ignored = 手动麦克风硬件测试）
cargo test --lib

# 全链路回归测试（串行执行，避免共享测试环境变量互相干扰）
cargo test --test full_chain_regression -- --test-threads=1

# 真实模型验收测试（需先执行 scripts\fetch_models.ps1 下载模型与 onnxruntime.dll）
cargo test --test real_model_acceptance -- --ignored --test-threads=1 --nocapture

# Python worker 语法/协议自检（dry-run，无需安装重型依赖）
python python_worker\run_finetune.py --help
python python_worker\export_int8_onnx.py --help
```

回归测试覆盖：

1. 阶段 2 校对中途重启后从 `project.json` 恢复进度；
2. 100 条 × 27 秒（45 分钟）语料从阶段 1 到阶段 5 的完整 dry-run 链路与最终重启恢复；
3. 训练中暂停（2 秒内终止）→ 从 checkpoint 续训至完成（115 steps）；
4. 磁盘/路径写入失败（dataset 被文件占用、导出目录被文件阻挡）时错误上报且不破坏原始状态与已导出模型。

真实模型验收测试（4 项，全部通过）：

1. `SenseVoiceEngine` 加载 `model.int8.onnx` + `tokens.txt`，正确转写官方 `zh.wav` / `en.wav`（含数字 token 解析修复）；
2. `VadEngine` 加载真实 `silero_vad.onnx`（v6），切出 4.32 秒有效语音片段；
3. 后端完整流程：Stage 2 真实模型批量草稿（中/英文本正确）→ Stage 4 真实双模型 AB 对比（基线/微调输出均正确）；
4. Stage 5 真实 239MB 模型打包导出，MD5 与大小和源文件逐字节一致，缺省 `am.mvn` 场景自动适配。

---

## 真实模型验收

`SVAS_DRY_RUN=1` 用于无重型依赖环境下的协议与界面验证。真实模型推理部分已通过上述 `real_model_acceptance` 验收；使用真实 LoRA 训练时，请确保下载模型资产并安装完整便携运行时（`scripts\setup_portable_python.ps1`）后，取消该环境变量运行：

1. Stage 1 录制或导入 ≥ 45 分钟语料并确认；
2. Stage 2 使用 SenseVoice 草稿校对全部片段；
3. Stage 3 启动 LoRA 训练并等待自动导出 `exports/model_quant.onnx`；
4. Stage 4 以验证集样本或实时录音对比原版/微调模型输出并验收；
5. Stage 5 导出交付包并在 `deliverable/` 查看校验清单与 `README_DEPLOY.txt`。

---

## 许可

MIT
