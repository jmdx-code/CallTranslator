<div align="center">

<img src="assets/icon.png" width="96" height="96" alt="通话翻译图标" />

# 通话翻译（CallTranslator）

**纯本地 · 免 API · ~165 MB 零 PyTorch 轻外壳 · 6G 显存可跑 · 零目录外泄的多语种实时通话翻译软件**

[![Release](https://img.shields.io/github/v/release/jmdx-code/CallTranslator?label=最新版本&color=10B981)](https://github.com/jmdx-code/CallTranslator/releases)
[![Build](https://img.shields.io/github/actions/workflow/status/jmdx-code/CallTranslator/ci.yml?label=CI%20测试)](https://github.com/jmdx-code/CallTranslator/actions/workflows/ci.yml)
[![Models](https://img.shields.io/badge/Hugging%20Face-定制%20ONNX%20模型库-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/dagiaelgag/CallTranslator-Models)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6)](#快速开始)
[![License](https://img.shields.io/badge/License-MIT%20(仅限个人非商用)-3B82F6)](LICENSE)

</div>

---

## 核心特性

- **彻底告别 2.8 GB PyTorch — 约 165 MB 轻外壳，秒开启动**：
  - 全链路引擎统一迁移至 **ONNX Runtime (DirectML GPU) + llama.cpp (Vulkan GPU)**，完整绿色外壳从 2.43 GB 缩减 **93%** 至 **约 165 MB**，直接从 GitHub Releases 高速下载，解压即用，冷启动约 **1 秒内开窗**。
  - 不仅支持 NVIDIA 显卡，也原生支持 AMD / Intel 显卡的 DirectML + Vulkan 硬件加速。
- **100% 纯本地离线运行，零 API 费用**：语音断句（VAD）、语音识别（ASR）、双向翻译（MT）、语音合成（TTS）全部在本地完成，不调用任何云端翻译 API，对话记录默认仅存内存不落盘。
- **6 GB 显存友好，三大固定场景 + 显存感知自动档位规划**：
  - **双向通话模式**：我说中文（`Qwen3-ASR` 纯 CPU 0 显存）自动翻译并语音播报到虚拟麦克风给对方听，对方说话自动转写并实时显示中文字幕；6~8 GB 显卡即可直跑全 GPU 旗舰档（`Hy-MT3-7B-IQ3 ngl=99`）。
  - **仅译对方模式**：无需麦克风和虚拟声卡，只加载对方识别（支持缅语/东南亚双路 ASR 融合）+ 翻译模型，看外语视频、听外语会议一键开启；支持随时**暂停翻译对方**。
  - **仅译我说的话模式**：只听我麦克风说中文→译为外语→发音给对方，不加载对方 ASR、不捕获对方扬声器。
- **已实测覆盖 62 种生产可用外语（63 个严格隔离的独立语言包，互不干扰、不下多余模型）**：
  - **中文 (`zh`) ↔ 缅/英/泰/越/日/韩/印尼/俄 + 法/德/西/葡/意/荷/波/捷/土/阿/印地/波斯/乌/希伯来/孟加拉/乌尔都/泰米尔/马来/菲律宾 + 非洲（斯瓦西里/南非荷兰）/ 欧洲 20 语 / 高加索与中亚 5 语 / 南亚 8 语**。
  - 全部 62 个外语语种均经真实互联网随机播客/新闻音频 + 真机 GPU 评测，严格达到 **≥ 80%** 准入门槛（详见 [多语言扩展与模型托管方案](docs/多语言扩展与模型托管方案.md)）。
- **绝对零目录外泄 + 绿色便携 + GitHub Actions 自动构建与热更新**：
  - 解压即用、免安装，所有配置、术语表、模型与缓存严格锁死在软件目录的 `data/`、`models/`、`cache/` 内，**绝不写入 `%APPDATA%` 或 `C:\Users\...\.cache`**，删掉文件夹即彻底卸载。
  - 内置 **「📦 模型中心」**：按当前选择的语言对自动计算最小模型集，支持 Hugging Face 断点续传一键下载、离线文件/目录导入校验及一键清理未用模型。
  - 支持 **GitHub Releases 一键热更新**：SHA-256 校验、原子目录切换（绝不覆盖 `data/` 与 `models/`）、启动失败自动回滚。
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

### 1. 直接从 GitHub Releases 下载轻外壳绿色便携包（约 165 MB）
- 前往 👉 **[GitHub Releases 最新版本页面](https://github.com/jmdx-code/CallTranslator/releases/latest)**，下载 **`CallTranslator-v0.4.9-portable-nomodel.zip`**。
- 后续版本更新可直接在软件内点击右上角 **「🔄 检查更新」** 自动完成热更新。

### 2. 解压并按需下载你需要的语言模型
1. 将压缩包解压到任意英文或中文路径（如 `D:\Tools\CallTranslator\`）。
2. 双击运行根目录的 **`CallTranslator.exe`**（零黑框图标启动器，自动管理热更新与便携隔离）。
3. 在主界面选好 **「我方语言 ↔ 对方语言」**，点击右上角 **「📦 模型中心」**：
   - 软件会自动列出**当前语言对所需的最小模型集合**（绝不多下载无用模型）；
   - 点击 **「一键下载缺失模型」**，或提前下好后点 **「本地离线导入」** 即可就绪。
4. 详细声卡与虚拟麦克风配置（微信 / Teams / Zoom）请查看内置图文教程：[新手入门图文教程](docs/新手入门图文教程.md)。

---

## 本地模型与架构说明（100% 零 PyTorch）

| 环节 | 主力本地模型 | 推理引擎 / 显存 | 覆盖范围 |
| :--- | :--- | :--- | :--- |
| 语音断句 (VAD) | Silero VAD (纯 ONNX) | ONNX Runtime CPU / 0 MiB | 全语种（按 SVO/SOV 语序隔离参数） |
| 语音识别 (ASR) | `Qwen3-ASR-0.6B-Q8_0` (GGUF)<br>`freococo/myanmar_asr` (纯 ONNX 0 损导出) | llama.cpp Vulkan / ~1.1 GiB<br>ONNX DirectML / ~0.1 GiB | 中/英/泰/越/日/韩/印尼/俄 等 30+ 语种<br>缅甸语专精（`测试2.mp3` 1,086 段 0 精度差） |
| 双向直译 (MT) | `Hy-MT2-1.8B-Q4_K_M` (GGUF) | llama.cpp Vulkan / ~1.1 GiB | 33+ 语种高质量直译 + 术语锁定 + 回译核对 |
| 语音合成 (TTS) | 缅语：`F5-Myanmar-TTS v2 + Vocos` (纯 ONNX FP16)<br>缅语 CPU 兜底：`MMS-TTS-MYA` (纯 ONNX)<br>英/越/印尼/俄：`Piper ONNX`（每语种 ~65 MB）<br>日/中：`Kokoro-82M ONNX`<br>泰/韩：`MMS-TTS` (纯 ONNX) | ONNX DirectML / ~1.2 GiB<br>ONNX CPU / **0 MiB**<br>ONNX CPU / **0 MiB**<br>ONNX CPU / **0 MiB**<br>ONNX CPU / **0 MiB** | 按目标发音语种按需拆包；「仅译对方」模式 0 字节无需下载 |

- **定制转换 ONNX 模型仓库**（`myanmar_conformer_onnx`、`f5_myanmar_onnx`、`mms_tts_{tha,kor,mya}_onnx`、`kokoro_82m_onnx`）：[dagiaelgag/CallTranslator-Models](https://huggingface.co/dagiaelgag/CallTranslator-Models)
- **原版开源模型**：均由软件直接从上游官方 Hugging Face 仓库按需拉取，不重复搬运。

---

## 开发者从源码运行与自动发布

```powershell
# 1. 创建轻量化零 PyTorch 虚拟环境（Python 3.12+）
python -m venv .venv_light
.\.venv_light\Scripts\pip.exe install -e ".[dev,packaging]"
# 确保 DirectML GPU DLL 不被 piper-tts 依赖的 CPU 版 onnxruntime 覆盖
.\.venv_light\Scripts\pip.exe uninstall -y onnxruntime
.\.venv_light\Scripts\pip.exe install --force-reinstall --no-deps onnxruntime-directml

# 2. 环境合规与便携自检
.\.venv_light\Scripts\python.exe app.py --check

# 3. 启动界面（秒开，无 PyTorch）
.\.venv_light\Scripts\python.exe app.py

# 4. 运行自动化测试
.\.venv_light\Scripts\python.exe -m pytest -v

# 5. 本地快速构建轻外壳便携包（增量打包约 1~2 分钟）
powershell -ExecutionPolicy Bypass -File packaging\build_dist.ps1 -Version 0.3.0
```

> **云端全自动构建发布**：推送新版本标签（例如 `git tag v0.3.0 && git push origin v0.3.0`）即可触发 [GitHub Actions 发布工作流](.github/workflows/release.yml)，自动拉取最新官方 `llama.cpp` Vulkan 运行时、构建约 165 MB 绿色便携包并发布到 GitHub Releases（含 `manifest.json` 与 `SHA256SUMS.txt`）。

---

## 许可与隐私声明

- 本项目源码基于 [MIT License](LICENSE) 开源，**定位为个人免费、非商用离线学习与交流工具**；所涉及的第三方预训练模型请遵循各自上游开源许可协议（详见 [NOTICE.md](NOTICE.md)）。
- 严格零云端数据上传、零外部目录写入、零国内第三方 Python 生态依赖（详见 `app.py --check` 自检）。
