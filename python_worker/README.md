# python_worker — isolated training/export runtime

Rust 主程序通过 `tokio::process::Command` 拉起本目录下的独立 Python 进程，
并注入 4 线程 CPU 限制环境变量；训练结束或点击「安全停止」时通过 Job Object
终止整个进程树。Rust 主进程本身不加载 PyTorch。

## 文件

- `run_finetune.py`：读取 `dataset/train_wav.scp` / `train_text.txt`（及 val），
  生成 `train.jsonl` / `val.jsonl`，执行 LoRA（rank=8, alpha=16, dropout=0.05,
  target=q_proj/v_proj, batch=1, grad_accum=8, workers=0, lr=2e-4 cosine,
  epochs=3, save_steps=50）并支持 `--resume` 断点续训。
- `export_int8_onnx.py`：合并 LoRA、导出 Opset14 ONNX、动态 INT8 量化，输出
  `exports/model_quant.onnx`，打印 `[EXPORT_SUCCESS]` 供 Rust 解锁 Stage 4。
- `requirements.txt`：CPU 版依赖清单。

## 运行模式

1. **真实训练**：需要安装 `requirements.txt` 并准备基座模型缓存/本地目录。
   主程序默认调用本目录下的便携运行时 `runtime\python.exe`
   （由 `scripts/setup_portable_python.ps1` 基于 Windows Embeddable Python 生成，
   也兼容平铺的 `python.exe`）；若不存在则回退到环境变量 `SVAS_PYTHON`
   或 PATH 中的 `python`。主程序通过可执行文件相对路径定位
   `python_worker\`，无需用户配置全局 Python 环境。
2. **便携分发**：运行 `scripts/build_release.ps1`（可加 `-IncludeRuntime`）会把
   `sensevoice-studio.exe` 与 `python_worker\` 一起装配到 `dist\SenseVoiceStudio\`。
3. **离线 Dry-run**：设置环境变量 `SVAS_DRY_RUN=1` 后，训练/导出脚本不依赖
   torch/onnxruntime，快速走通 Stage3→Stage4→Stage5 全链路（用于无模型环境
   的自动化测试与界面演示），输出会明确标记 `dry_run=true`。

## stdout 协议

```
[TRAIN] epoch=1 total_epochs=3 step=10 total_steps=120 loss=0.2345
[CHECKPOINT] dir=...
[EXPORT] path=... size=... md5=... [dry_run=true]
[EXPORT_SUCCESS] path=...
[DONE] output_dir=...
[ERROR] message
```
