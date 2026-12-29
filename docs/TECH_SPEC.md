# 技术架构与开发说明书（TECH_SPEC.md）

- **项目名称**：SenseVoice Personal Studio（个人专属离线语音模型训练工坊）
- **文档版本**：V1.0
- **技术栈**：Rust + Native Shell (NSH) + Tokio + ORT (ONNX Runtime) + 独立隔离 Python LoRA 训练子进程
- **基座模型**：QwenAudio / SenseVoiceSmall（FunASR 模型开源协议 v1.1）
- **目标运行环境**：Windows 10/11 x64（基准硬件：Intel Core i5-10310U 4C8T / 16GB RAM / 无独立显卡）

---

## 1. 系统总体架构

为在 16GB 内存无独立显卡的轻薄本上实现流畅的原生交互与安全的模型微调，系统采用**“Rust 原生前端与实时推理引擎 + 独立 Python 训练与量化导出子进程”**的严格进程隔离架构：

```text
+-------------------------------------------------------------------------------+
|  Rust + Native Shell (NSH) 主进程 (常驻内存严格控制 < 120MB)                   |
|  +---------------------------------+   +-----------------------------------+  |
|  | Win32 / NSH 原生 UI 主线程      |   | Tokio 后台异步工作线程池          |  |
|  | - 5 步状态导航栏 & 门禁锁控     |   | - cpal 采集 + rubato 16kHz 重采样 |  |
|  | - 提词器视图 & 实时 RMS 电平表  |<=>| - Silero VAD 静音剔除 & 断句统计  |  |
|  | - 原生校对列表 & PlaySound 试听 |   | - SenseVoice ONNX 粗标 & AB 测试  |  |
|  | - Epoch/Step 进度条 & Loss 面板 |   | - 训练子进程调度与标准输出解析    |  |
|  +---------------------------------+   +-----------------------------------+  |
+-------------------------------------------------------------------------------+
                                           |
                    [ 进入 Stage 3 前显式卸载本地 ONNX Session 释放内存 ]
                    [ 通过 tokio::process::Command 按需拉起 / 结束即强杀 ]
                                           v
+-------------------------------------------------------------------------------+
|  独立 Python 训练与导出子进程 (./python_worker/python.exe 免安装嵌入式环境)    |
|  1. 数据集转换：sensevoice2jsonl 生成 train.jsonl / val.jsonl                 |
|  2. 低负载微调：FunASR + ms-swift (LoRA rank=8, Batch=1, GradAccum=8, W=0)    |
|  3. 权重合并与量化：合并 LoRA 权重 -> 导出 ONNX -> 动态 INT8 量化 (~240MB)    |
+-------------------------------------------------------------------------------+
```

---

## 2. 核心技术栈与 Crate 选型（Cargo.toml）

| 模块职责 | 选型方案 | 关键配置与选型理由 |
|---|---|---|
| 原生 GUI 框架 | native-shell (NSH) | 直接封装 Win32 / DirectComposition 原生控件，零 WebView 开销，冷启动瞬时响应且常驻内存极低 |
| 异步与进程调度 | tokio (rt-multi-thread, process, io-util, sync, time) | 异步管理录音数据流、后台推理任务与 Python 子进程 stdout/stderr 实时管道读取 |
| 音频采集与重采样 | cpal + rubato + hound | 采集系统默认麦克风 PCM 流，通过 rubato 实时重采样为标准 16000Hz / Mono / 16-bit PCM WAV |
| 音频解码（导入） | symphonia | 纯 Rust 解码外部导入的 MP3 / WAV / FLAC / M4A 文件，零外部 FFmpeg 依赖 |
| 本地原生推理 | ort (load-dynamic) | 动态加载 onnxruntime.dll，纯 Rust 运行 silero_vad.onnx（2MB）和 SenseVoiceSmall（240MB） |
| Windows 原生试听 | windows-sys (Win32_Media_Audio) | 调用系统级 PlaySoundW API 播放本地 WAV 切片，零额外音频播放器依赖 |
| 序列化与存储 | serde + serde_json | 持久化项目状态机 project.json 与语料清单 |

---

## 3. 核心数据结构与五阶段状态机契约

### 3.1 项目持久化清单（project.json）

```rust
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectManifest {
    pub version: String,                     // 架构版本号，如 "1.0.0"
    pub project_name: String,                // 项目名称
    pub stage: WizardStage,                  // 当前向导阶段状态机
    pub clips: Vec<AudioClipItem>,           // 所有语音片段记录
    pub train_config: CpuSafeTrainConfig,    // 16GB 纯 CPU 安全训练参数
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioClipItem {
    pub id: String,                          // 唯一标识符，如 "clip_0001"
    pub wav_rel_path: String,                // 相对项目目录路径，如 "wavs/clip_0001.wav"
    pub duration_ms: u64,                    // 经 VAD 校验后的有效人声时长（毫秒）
    pub text: String,                        // 提词器原文 / 粗标初稿 / 人工校对后文本
    pub source: ClipSource,                  // 数据来源类型
    pub is_verified: bool,                   // 是否已人工确认（提词器跟读默认 true）
    pub is_discarded: bool,                  // 是否已被用户废弃剔除
    pub created_at_ts: u64,                  // 创建时间戳
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClipSource {
    PromptRead,   // 阶段1提词器跟读（自带标准文本，免校对）
    FreeRecord,   // 阶段1自由口述录音（需阶段2粗标与校对）
    Imported,     // 外部音频文件导入切分（需阶段2粗标与校对）
}
```

### 3.2 五阶段引导式状态机与门禁规则（WizardStage）

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WizardStage {
    /// 阶段 1：语音语料积累（硬性门槛：累计有效纯人声 >= 45 分钟）
    DataCollection {
        valid_speech_ms: u64,
        target_ms: u64, // 默认 2_700_000 (45 * 60 * 1000)
    },
    /// 阶段 2：智能切分与文本校对（硬性门槛：未确认片段归零，且保留有效总时长 >= 40 分钟）
    SegmentAndReview {
        total_active_clips: usize,
        verified_clips: usize,
        valid_speech_ms: u64,
    },
    /// 阶段 3：低负载本地 LoRA 微调
    FineTuning {
        current_epoch: u32,
        total_epochs: u32,
        current_step: u32,
        total_steps: u32,
        last_loss: Option<f32>,
        is_completed: bool,
    },
    /// 阶段 4：双模型 AB 对比验收
    AbTesting {
        finetuned_onnx_path: String,
        is_accepted: bool,
    },
    /// 阶段 5：离线模型包交付完成
    Exported {
        export_dir: String,
    },
}

impl WizardStage {
    /// 门禁校验：决定 UI 底部「进入下一步」按钮是否解锁
    pub fn can_proceed(&self) -> bool {
        match self {
            WizardStage::DataCollection { valid_speech_ms, target_ms } => {
                valid_speech_ms >= target_ms
            }
            WizardStage::SegmentAndReview {
                total_active_clips,
                verified_clips,
                valid_speech_ms,
            } => {
                *total_active_clips > 0
                    && verified_clips == total_active_clips
                    && *valid_speech_ms >= 2_400_000 // 剔除废片后不少于 40 分钟
            }
            WizardStage::FineTuning { is_completed, .. } => *is_completed,
            WizardStage::AbTesting { is_accepted, .. } => *is_accepted,
            WizardStage::Exported { .. } => false,
        }
    }
}
```

### 3.3 崩溃安全与原子持久化契约（src/state/storage.rs）

- 每次录音保存完成、导入切片完成或校对文本按 Enter 确认时，均触发状态保存。
- 原子写入协议：先将数据序列化写入 `project.json.tmp`，调用 `File::sync_all()` 刷盘后再执行 `std::fs::rename("project.json.tmp", "project.json")`，确保极端断电情况下已攒下的 45 分钟数据索引绝不损坏。

---

## 4. 音频采集、VAD 切分与本地推理规格

### 4.1 音频采集与实时重采样流水线（src/audio/capture.rs）

1. 输入采集：通过 cpal 获取系统默认输入设备，支持常见的 44100Hz / 48000Hz、f32 或 i16 立体声/单声道输入。
2. 前置归一化：多声道取均值混合为单声道（Mono），归一化到 `[-1.0, 1.0]` 浮点区间。
3. 高质量重采样：使用 `rubato::FftFixedInOut` 实时重采样至 16000Hz。
4. 电平表计算：每 50ms 计算一次帧窗口 RMS（均方根音量）转换为分贝值，通过通道通知 NSH UI 绘制音量条。
5. 静音修剪与落盘：停止录音时，通过首尾静音阈值裁剪前后多余空白，保留前后各 200ms 缓冲余量，写入 16kHz / 16-bit PCM / Mono WAV 文件。

### 4.2 Silero VAD 智能切分规范（src/audio/vad.rs）

针对自由口述录音及外部导入的长音频文件，采用滑动窗口推理 `silero_vad.onnx`（每帧 512 采样点 = 32ms）：

- 人声判定阈值：`speech_prob >= 0.5` 判定为有效人声，最小静音切分间隔 `min_silence_duration_ms = 350ms`。
- 切片长度控制：
  - 最小有效片段长度：1500ms（过短的咳嗽、单字叹气直接丢弃，不计入 45 分钟有效时长）。
  - 理想切片长度：3000ms ~ 12000ms（3～12 秒），遇到超过 12 秒的长句，在局部最低能量停顿处强制切分，确保不超过 SenseVoice 编码器的 30 秒上限。
- 有效时长统计：仅累加通过 VAD 校验并落盘的切片 `duration_ms` 总和。

### 4.3 SenseVoiceSmall ONNX 推理与显式内存管理（src/inference/sensevoice_ort.rs）

- 特征提取：纯 Rust 计算 80 维 Log-Mel Fbank 特征 + LFR（Low Frame Rate, m=7, n=6）拼接 + CMVN 归一化（读取 `am.mvn`）。
- 后处理清洗：解码得到的原始 Token 序列包含 `<|zh|>` `<|NEUTRAL|>` `<|Speech|>` `<|withitn|>` 等控制前缀，通过正则或前缀剥离清洗为纯文本。
- 内存腾挪机制：提供 `pub fn unload(&mut self)` 方法将内部 `Option<ort::Session>` 置为 `None`。在进入 Stage 3 训练前强制调用，确保主进程内存占用立即回落至 `< 120MB`。

---

## 5. 16GB 纯 CPU 安全微调与量化导出规范

### 5.1 训练集/验证集清单生成（src/trainer/dataset_export.rs）

进入 Stage 3 时，筛选所有 `is_verified == true && is_discarded == false` 的片段，按 9:1 比例随机分层切分，在 `project_dir/dataset/` 下生成标准 UTF-8（无 BOM）清单文件：

- `train_wav.scp` & `val_wav.scp`：格式为 `<clip_id> <wav_absolute_path>`
- `train_text.txt` & `val_text.txt`：格式为 `<clip_id> <verified_text>`

### 5.2 环境变量与硬件资源隔离（src/trainer/process_mgr.rs）

Rust 通过 `tokio::process::Command` 拉起 `./python_worker/python.exe run_finetune.py` 时，强制注入以下环境变量：

```text
OMP_NUM_THREADS=4
MKL_NUM_THREADS=4
OPENBLAS_NUM_THREADS=4
NUMEXPR_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=""
PYTHONUNBUFFERED=1
```

- CPU 调度保护：在 i5-10310U（4核8线程）上锁定最多使用 4 个计算线程，保留 50% 调度能力给 Windows 系统与 NSH 界面，防止鼠标卡死与热降频崩溃。
- 进程生命周期控制：Windows 下将训练子进程绑定至 Job Object（设置 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`），保证即使主程序异常退出，后台 Python 进程也会被内核立即清理，绝不残留僵尸进程占用内存。

### 5.3 低内存 LoRA 超参锁定（python_worker/run_finetune.py）

- 基座模型：`iic/SenseVoiceSmall`（支持本地离线缓存目录加载）
- 微调策略：LoRA（`lora_rank=8`，`lora_alpha=16`，`lora_dropout=0.05`，`target_modules` 覆盖编码器注意力投影层 `q_proj, v_proj`），可训练参数占比 `< 1.5%`。
- 内存与收敛配置：
  - `per_device_train_batch_size = 1`
  - `gradient_accumulation_steps = 8`（等效 Batch Size = 8，保证梯度平稳）
  - `dataloader_num_workers = 0`（严禁 Windows 多进程复制内存）
  - `learning_rate = 2e-4`（Cosine 余弦退火调度）
  - `num_train_epochs = 3`（默认 3 轮，防止个人小样本过拟合破坏通用识别能力）
  - `save_steps = 50`（每 50 步保存一次 Checkpoint，支持用户随时点击「安全暂停」后断点续训）

### 5.4 权重合并与 INT8 量化导出（python_worker/export_int8_onnx.py）

训练完成后自动执行导出流水线：

1. 加载基座 SenseVoiceSmall 权重与最终 LoRA Adapter，执行 `merge_and_unload()` 融合为完整 PyTorch 模型。
2. 调用 ONNX 导出接口生成 `model.onnx`（Opset 14）。
3. 使用 `onnxruntime.quantization.quantize_dynamic` 对线性层（MatMul / Gemm）执行 INT8 动态量化，输出最终产物 `model_quant.onnx`（体积约 240MB）。
4. 自动校验输出文件非空且可被 ONNX Runtime 正常初始化后，向 stdout 打印 `[EXPORT_SUCCESS]` 信号触发 Rust 切换至 Stage 4。

---

## 6. NSH 线程通信与 UI 交互规范

### 6.1 跨线程通信模型

- UI -> 后台（Command Channel）：使用 `tokio::sync::mpsc::unbounded_channel::<AppCommand>()` 发送用户操作指令（如 `StartRecord`、`StopRecord`、`ImportFile(PathBuf)`、`VerifyClip { id, text }`、`StartTraining`、`StopTraining`）。
- 后台 -> UI（Event + Win32 PostMessage）：后台任务更新状态后写入共享状态锁并发送 `AppEvent` 至事件队列，同时调用 `PostMessageW(hwnd, WM_APP_STATE_UPDATED, 0, 0)` 唤醒主线程消息循环刷新 NSH 控件，严禁在 UI 线程执行任何文件 I/O 或模型推理。

### 6.2 键盘效率快捷键（Stage 1 & Stage 2）

- Stage 1（提词器模式）：
  - `Space`（空格键）：按一次开始录音，再按一次停止保存并自动翻到下一条提词。
  - `R` 键：重录当前句。
- Stage 2（校对工作台）：
  - `Tab` 键：调用 `PlaySoundW` 播放当前选中切片的音频。
  - `Enter` 键：确认当前文本框内容为已校对（`is_verified = true`），自动保存并跳转聚焦至下一条未确认切片。
  - `Ctrl + Delete`：将当前噪声或无效切片标记为废弃（`is_discarded = true`）并重新计算有效总时长。

---

## 7. 标准工程目录结构

```text
sensevoice-personal-studio/
├─ Cargo.toml
├─ TECH_SPEC.md
├─ project.json
├─ src/
│  ├─ main.rs
│  ├─ state/
│  │  ├─ mod.rs
│  │  ├─ machine.rs
│  │  └─ storage.rs
│  ├─ audio/
│  │  ├─ mod.rs
│  │  ├─ capture.rs
│  │  ├─ resample.rs
│  │  └─ vad.rs
│  ├─ inference/
│  │  ├─ mod.rs
│  │  ├─ sensevoice_ort.rs
│  │  └─ text_clean.rs
│  ├─ trainer/
│  │  ├─ mod.rs
│  │  ├─ dataset_export.rs
│  │  └─ process_mgr.rs
│  └─ ui/
│     ├─ mod.rs
│     ├─ wizard.rs
│     └─ shortcuts.rs
├─ python_worker/
│  ├─ python.exe
│  ├─ run_finetune.py
│  ├─ export_int8_onnx.py
│  └─ requirements.txt
├─ models/
│  ├─ silero_vad.onnx
│  └─ sensevoice-small/
├─ dataset/
│  ├─ train_wav.scp
│  ├─ val_wav.scp
│  ├─ train_text.txt
│  └─ val_text.txt
├─ wavs/
│  └─ clip_0001.wav
└─ exports/
   └─ model_quant.onnx
```