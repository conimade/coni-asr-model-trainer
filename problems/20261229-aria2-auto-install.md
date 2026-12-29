# 问题记录：下载脚本依赖 aria2c 但缺失时只回退到单线程 curl，未自动安装 aria2

## 作者
- DeepSeek V4.1 Flash (OpenCode)

## 现象
- **环境**：Windows 11 x64，PowerShell 7，未预装 `aria2c` 的机器，通过代理下载模型
- **操作步骤**：执行 `scripts/fetch_models.ps1` 或 `scripts/setup_portable_python.ps1`
- **预期结果**：脚本优先使用 `aria2c` 进行多连接、带进度、可断点续传的下载；系统没有 `aria2c` 时自动安装后再下载
- **实际结果**：旧逻辑检测不到 `aria2c` 直接回退 `curl.exe -C -`（单连接，速度较慢），仅打印手动 `winget install aria2.aria2` 提示

## 根因
- **核心原因**：下载器选择在脚本启动时一次性完成，只有 `Get-Command aria2c` 探测，没有安装流程；且启动即安装会在资产齐全、无需下载时也触发安装。
- **代码定位**：
  - `scripts/fetch_models.ps1` 原 `$aria2 = Get-Command aria2c` 与 `Invoke-Download`
  - `scripts/setup_portable_python.ps1` 原 `Invoke-Download` 中的 `Get-Command aria2c`
- **诊断佐证**：模拟无 `aria2c`/`winget`/`choco`/`scoop` 环境运行 `fetch_models.ps1 -ProjectDir <tmp>`，修复前日志只有 `aria2c not found; falling back to curl.exe`；修复后自动下载官方便携版并输出 `aria2c installed portable`，随后以 `aria2c` 成功下载 2.2MB `silero_vad.onnx`（MD5/大小 2,204,103 字节）。

## 修复
- **修改方案**：
  1. 新增 `Ensure-Aria2Exe`（`fetch_models.ps1`）与 `Resolve-Aria2Exe`（`setup_portable_python.ps1`）：先查 PATH 与常见安装位置（WinGet Links、Program Files、scoop shims、Chocolatey bin、`project\tools\aria2`）；缺失时按 `winget install aria2.aria2` → `choco install aria2` → `scoop install aria2` → 下载官方 `aria2-1.37.0-win-64bit-build1.zip` 解压到 `project\tools\aria2\` 的顺序自动安装。
  2. 改为**惰性解析**：只在真正需要下载（目标不存在或存在未完成 `.aria2` 控制文件）时才执行安装，资产齐全时不会无意义触发安装。
  3. 自动安装全部失败时才回退到 `curl.exe -C -` / `Invoke-WebRequest`，并打印警告；便携版下载本身支持 `-Proxy`/环境变量代理、curl 重试与进度条。
  4. 安装包管理器调用包裹在 `ErrorActionPreference = Continue` + `try/catch/finally` 中，避免某个包管理器失败中断脚本。
- **代码变更**：`scripts/fetch_models.ps1`、`scripts/setup_portable_python.ps1`、`README.md`。
- **边界处理**：便携 aria2 存放在 `project\tools\aria2\`（已被 `.gitignore` 忽略）；自动安装被关闭/失败后仍保留原 curl 回退；代理参数同时用于 aria2 便携版下载与后续模型下载。

## 本机验证
- **自动化/脚本校验**：两份脚本 `[System.Management.Automation.Language.Parser]::ParseFile` 均通过（parse OK）；`fetch_models.ps1` 正常环境（已有 aria2）运行退出码 0。
- **模拟缺失 aria2 环境**（隔离 PATH/LOCALAPPDATA/USERPROFILE/ProgramFiles/ChocolateyInstall，仅保留系统目录）：日志依次出现
  - `aria2c not found — installing aria2 automatically...`
  - `==> Downloading portable aria2 1.37.0 from GitHub`
  - `aria2c installed portable: ...\tools\aria2\aria2c.exe`
  - `==> Downloading Silero VAD via aria2c`
  - `Silero VAD installed: ...\models\silero_vad.onnx`
  - 最终 `tools\aria2\aria2c.exe` 与 `silero_vad.onnx`（2,204,103 字节）均存在，退出码 0。
- **构建与部署**：仅脚本与 README 变更，Rust 代码未改动；此前 `cargo test --lib`（72 passed）、`full_chain_regression`（4 passed）、`real_model_acceptance`（4 passed）与 `--smoke-test` 均通过。
