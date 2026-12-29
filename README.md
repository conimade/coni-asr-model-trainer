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
  - Silero VAD 自动静音切除与 3–12 秒断句（无模型时自动回退到能量 VAD）。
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
  - 一键导出 `model_quant.onnx`、`tokens.txt`、`am.mvn`、`README_DEPLOY.txt`，逐文件 MD5 与大小完整性校验，并自动打开输出目录。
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
│  └─ build_release.ps1       装配便携发布目录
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
# 自动下载 SenseVoiceSmall（model_quant.onnx / tokens.txt / am.mvn）与 silero_vad.onnx
# 支持断点续传与进度条；如使用代理可显式指定 -Proxy
pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -Proxy http://127.0.0.1:7897

# 若还需同时准备便携 Python 运行时（含 CPU 版 PyTorch / funasr / ms-swift）
pwsh -ExecutionPolicy Bypass -File scripts\fetch_models.ps1 -Proxy http://127.0.0.1:7897 -FetchRuntime
```

下载说明：

- `scripts/fetch_models.ps1` 优先使用 `aria2c -c` 多线程断点续传，并在 `project\downloads\` 保留 `.aria2` 控制文件，网络中断后重新执行同一条命令即可续传；
- 未安装 `aria2c` 时自动回退到 `curl.exe -C -`（同样支持续传与进度条）；可通过 `winget install aria2.aria2` 安装；
- 未显式指定 `-Proxy` 时依次读取 `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY`，若均未设置则探测本地常用代理端口（7897 / 7890 / 10809）；加 `-NoProxy` 可禁用；
- 模型默认安装到 `project\models\sensevoice-small\` 与 `project\models\silero_vad.onnx`，也可设置环境变量 `SVAS_MODEL_DIR` 指向自定义目录。

### 3. 构建与运行

```powershell
# 调试构建并启动 GUI（默认项目目录为 ./project，可用 --project-dir 指定）
cargo run --bin sensevoice-studio -- --project-dir .\project

# 无界面冒烟自检
cargo run --bin sensevoice-studio -- --smoke-test --project-dir .\smoke_tmp

# 发布构建
cargo build --release --bin sensevoice-studio
```

### 4. 便携发布包

```powershell
# 仅装配 exe + python_worker 脚本
pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1

# 如需把嵌入式 Python 运行时一并打入（需先运行 setup_portable_python.ps1）
pwsh -ExecutionPolicy Bypass -File scripts\build_release.ps1 -IncludeRuntime
```

产物位于 `dist\SenseVoiceStudio\`，目录结构：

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
# 单元测试（库内 71 项 + 1 ignored）
cargo test --lib

# 全链路回归测试（串行执行，避免共享测试环境变量互相干扰）
cargo test --test full_chain_regression -- --test-threads=1

# Python worker 语法/协议自检（dry-run，无需安装重型依赖）
python python_worker\run_finetune.py --help
python python_worker\export_int8_onnx.py --help
```

回归测试覆盖：

1. 阶段 2 校对中途重启后从 `project.json` 恢复进度；
2. 100 条 × 27 秒（45 分钟）语料从阶段 1 到阶段 5 的完整 dry-run 链路与最终重启恢复；
3. 训练中暂停（2 秒内终止）→ 从 checkpoint 续训至完成（115 steps）；
4. 磁盘/路径写入失败（dataset 被文件占用、导出目录被文件阻挡）时错误上报且不破坏原始状态与已导出模型。

---

## 真实模型验收

`SVAS_DRY_RUN=1` 用于无重型依赖环境下的协议与界面验证。使用真实模型/训练时，请确保下载模型资产并安装完整依赖后，取消该环境变量运行：

1. Stage 1 录制或导入 ≥ 45 分钟语料并确认；
2. Stage 2 使用 SenseVoice 草稿校对全部片段；
3. Stage 3 启动 LoRA 训练并等待自动导出 `exports/model_quant.onnx`；
4. Stage 4 以验证集样本或实时录音对比原版/微调模型输出并验收；
5. Stage 5 导出交付包并在 `deliverable/` 查看校验清单与 `README_DEPLOY.txt`。

---

## 许可

MIT
