<div align="center">

<img src="assets/icon.png" width="96" height="96" alt="通话翻译图标" />

# 通话翻译（CallTranslator）

**纯本地 · 免 API · 6G 显存可跑 · 零目录外泄的绿色便携多语种实时通话翻译软件**

[![Release](https://img.shields.io/github/v/release/jmdx-code/CallTranslator?label=最新版本&color=10B981)](https://github.com/jmdx-code/CallTranslator/releases)
[![Models](https://img.shields.io/badge/Hugging%20Face-定制模型与绿色包-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/dagiaelgag/CallTranslator-Models)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6)](#快速开始)
[![License](https://img.shields.io/badge/License-MIT%20(仅限个人非商用)-3B82F6)](LICENSE)

</div>

---

## 核心特性

- **100% 纯本地离线运行，零 API 费用**：语音断句（VAD）、语音识别（ASR）、双向翻译（MT）、语音合成（TTS）全部在本地完成，不调用任何云端翻译 API，对话记录默认仅存内存不落盘。
- **6 GB 显存友好，支持「仅译对方·省显存」按需加载**：
  - **双向通话模式**：我说中文自动翻译并语音播报到虚拟麦克风给对方听，对方说话自动转写并实时显示中文字幕（峰值显存约 **2.8~3.2 GiB**）。
  - **仅译对方·省显存模式**：无需麦克风和虚拟声卡，只加载对方识别+翻译模型（显存仅约 **1.3 GiB**），看外语视频、听外语会议一键开启；支持随时**暂停翻译对方**（耳机仍正常听原声）。
- **已实测覆盖 8 种生产可用语言（按语言彻底隔离，不降精度、不下多余模型）**：
  - **中文 (`zh`) ↔ 缅甸语 (`my`) / 英语 (`en`) / 泰语 (`th`) / 越南语 (`vi`) / 日语 (`ja`) / 韩语 (`ko`) / 印尼语 (`id`) / 俄语 (`ru`)**。
  - 7 个新增语种均经真实多场景口语音频 + 真机 GPU 评测，综合准确率 **87.4% ~ 95.0%**（详见 [多语言扩展与模型托管方案](docs/多语言扩展与模型托管方案.md)）。
- **绝对零目录外泄 + 绿色便携 + 增量热更新**：
  - 解压即用、免安装，所有配置、术语表、模型与缓存严格锁死在软件目录的 `data/`、`models/`、`cache/` 内，**绝不写入 `%APPDATA%` 或 `C:\Users\...\.cache`**，删掉文件夹即彻底卸载。
  - 内置 **「模型管理中心」**：按当前选择的语言对自动计算最小模型集，支持 Hugging Face 断点续传一键下载、离线文件/目录导入校验及一键清理未用模型。
  - 支持 **GitHub Releases 增量热更新**：SHA-256 校验、原子目录切换（绝不覆盖 `data/` 与 `models/`）、启动失败自动回滚。
- **现代无框多行悬浮字幕窗**：
  - 拉高窗口直接显示多行连续对话，支持一键切换「双语 / 仅译文」、字号 `A-/A+`、透明度调节、悬浮窗内直接「开始/停止」与「暂停对方」。
  - **鼠标穿透三重随手解锁**：① 鼠标移到悬浮窗「🔓 解锁」按钮直接点击；② 全局热键 `Ctrl + Alt + L`；③ 系统托盘或主窗口一键解除。

---

## 界面预览

| 主控台（中 ↔ 缅 双向通话 + 回译核对确认） | 主控台（切换 中 ↔ 英 动态联动） |
| :---: | :---: |
| ![主控台中缅](docs/screenshots/01_main_window_zh_my.png) | ![主控台中英](docs/screenshots/02_main_window_zh_en_switched.png) |

| 无嵌套多行悬浮字幕窗 | 按需「模型管理中心」与热更新配置 |
| :---: | :---: |
| ![悬浮字幕窗](docs/screenshots/03_subtitle_overlay_zh_en.png) | ![模型管理中心](docs/screenshots/04_model_manager_zh_en.png) |

| 按语言对独立隔离的专有名词术语表 |
| :---: |
| ![独立术语表](docs/screenshots/05_glossary_dialog_zh_en.png) |

---

## 快速开始（解压即用）

### 1. 下载无模型绿色便携包（v0.2.0）
- 由于绿色便携运行环境包含 CUDA/PySide6 依赖（约 2.37 GB，超过 GitHub Releases 单文件 2 GiB 限制），完整绿色包托管于配套 Hugging Face 仓库（免费不限速、支持断点续传）：
  👉 **[下载 CallTranslator-v0.2.0-portable-nomodel.zip (Hugging Face)](https://huggingface.co/dagiaelgag/CallTranslator-Models/resolve/main/releases/v0.2.0/CallTranslator-v0.2.0-portable-nomodel.zip)**
- 后续版本更新可直接在软件内点击 **「检查更新」** 进行热更新（增量补丁托管于 [GitHub Releases](https://github.com/jmdx-code/CallTranslator/releases)）。

### 2. 解压并下载你需要的语言模型
1. 将压缩包解压到任意英文或中文路径（如 `D:\Tools\CallTranslator\`）。
2. 双击运行根目录的 **`Launch_CallTranslator.bat`**（或 `app\CallTranslator.exe`）。
3. 在主界面选好 **「我方语言 ↔ 对方语言」**，点击右上角 **「📦 模型中心」**：
   - 软件会自动列出**当前语言对所需的最小模型集合**（绝不多下载无用模型）；
   - 点击 **「一键下载缺失模型」**，或提前下好后点 **「本地离线导入」** 即可就绪。
4. 详细声卡与虚拟麦克风配置（微信 / Teams / Zoom）请查看内置图文教程：[新手入门图文教程](docs/新手入门图文教程.md)。

---

## 本地模型与架构说明

| 环节 | 主力本地模型 | 运行设备 / 显存 | 覆盖范围 |
| :--- | :--- | :--- | :--- |
| 语音断句 (VAD) | Silero VAD (纯 ONNX Runtime) | CPU / 0 MiB | 全语种（按 SVO/SOV 语序隔离参数） |
| 语音识别 (ASR) | `Qwen3-ASR-0.6B-Q8_0` (Vulkan GGUF)<br>`freococo/myanmar_asr` (纯 ONNX 0 损导出) | GPU / ~1.1 GiB<br>CPU/GPU ~0.1 GiB | 中/英/泰/越/日/韩/印尼/俄 等 30+ 语种<br>缅甸语专精（`测试2.mp3` 1,086 段 0 精度差） |
| 双向直译 (MT) | `Hy-MT2-1.8B-Q4_K_M` (Vulkan GGUF) | GPU / ~1.1 GiB | 33+ 语种高质量直译 + 术语锁定 + 回译核对 |
| 语音合成 (TTS) | 缅语：`F5-Myanmar-TTS v2` (`steps=16`) / `MMS-TTS`<br>英/越/印尼/俄：`Piper ONNX`（每语种仅 ~65 MB）<br>日/中：`Kokoro-82M ONNX`<br>泰/韩：`MMS-TTS` | GPU / ~1.2 GiB<br>CPU / **0 MiB**<br>CPU / **0 MiB**<br>CPU / **0 MiB** | 按目标发音语种按需拆包；「仅译对方」模式 0 字节无需下载 |

- **定制转换模型仓库**（`myanmar_conformer_onnx`、`kokoro_82m_onnx` 等）：[dagiaelgag/CallTranslator-Models](https://huggingface.co/dagiaelgag/CallTranslator-Models)
- **原版开源模型**：均由软件直接从上游官方 Hugging Face 仓库按需拉取，不重复搬运。

---

## 开发者从源码运行与打包

```powershell
# 1. 创建虚拟环境并安装依赖（官方 PyPI）
python -m venv .venv
.\.venv\Scripts\pip.exe install -e .[dev]

# 2. 环境合规与便携自检
.\.venv\Scripts\python.exe app.py --check

# 3. 启动界面
.\.venv\Scripts\python.exe app.py

# 4. 运行全量测试（130 项自动化测试）
.\.venv\Scripts\python.exe -m pytest -v

# 5. 一键构建无模型绿色便携包 + 热更新补丁 + manifest.json
powershell -ExecutionPolicy Bypass -File packaging\build_dist.ps1 -Version 0.2.0
```

---

## 许可与隐私声明

- 本项目源码基于 [MIT License](LICENSE) 开源，**定位为个人免费、非商用离线学习与交流工具**；所涉及的第三方预训练模型请遵循各自上游开源许可协议（详见 [NOTICE.md](NOTICE.md)）。
- 严格零云端数据上传、零外部目录写入、零国内第三方 Python 生态依赖（详见 `app.py --check` 自检）。
