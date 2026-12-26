# 中↔缅纯本地免 API 实时通话翻译系统：行业调研与最优方案路线图

> **目标约束**：纯本地免 API、显存预算 ≤ 6GB（安全常驻红线 ≤ 4.8GB）、小语种（缅语）实测识别准确度 ≥ 80%（`1 - CER ≥ 80%`）、端到端翻译可懂可用；**零中国相关依赖与网络服务**（全链路官方 PyPI / Hugging Face / GitHub）；个人免费非商用。

---

## 1. 本机实测硬件基线

| 硬件/环境项 | 本机规格 | 对 6GB 显存目标的意义 |
|---|---|---|
| **GPU** | NVIDIA GeForce RTX 4060 Laptop (8188 MiB, CUDA 13.4) | 当前 Windows 桌面与常驻应用已占 ~2.95 GiB，可用显存 ~5.2 GiB，非常贴近 6GB 显卡的真实可用预算；测试中严格以 **≤ 4.8 GiB 峰值显存** 作为硬红线 |
| **CPU** | Intel Core i9-14900HX (24C / 32T) | CPU 推理冗余大；测试中需额外记录单句 CPU 耗时与核心占用，确保普通 6~8 核笔记本同样可用 |
| **RAM / 磁盘** | 63.71 GB RAM / D 盘剩余 247 GB | 充裕，可并行留存多组候选模型权重做对照实测 |
| **Python / 工具** | Python 3.14.2、FFmpeg、Git | `onnxruntime-gpu`、`ctranslate2`、`faster-whisper`、`pyaudiowpatch`、`transformers 5.27` 均已原生提供 cp314 Windows wheel |
| **音频设备** | Realtek Audio、Voicemod Virtual Audio Device、NVIDIA Virtual Audio | 具备虚拟声卡与 WASAPI 环回测试条件 |

---

## 2. 同行开源项目深度调研（7 款）

以下全部调研项目均为国际开源（Apache-2.0 / MIT），无中国依赖，且仅作架构与工程经验参考（不复制代码）：

| 项目 | 协议 / 热度 | 核心定位 | 可借鉴的关键工程设计 | 无法直接满足我们需求的原因 |
|---|---|---|---|---|
| **[Kevinlabs26/TranscribePro](https://github.com/Kevinlabs26/TranscribePro)**（用户指定） | Apache-2.0 / Windows | Electron + Python FastAPI 双向实时转录翻译桌面端 | 1. **主动废弃本地 NLLB 改用 Ollama**（见 `mt_engine_nllb.py` / `mt_engine_ollama.py`），以支持口语润色、上下文与动态术语注入<br>2. **Windows 关键避坑**（`capture_routing.py`）：明确指出 `PROCESS_LOOPBACK` 会静默丢弃 Teams / WhatsApp 的 `AudioCategory_Communications` 音频流，必须改用 **Endpoint WASAPI Loopback**<br>3. **双层防回声**：数字 FFT 互相关消除（`loopback_aec.py`）+ 文本层跨通道去重（`echo_guard.py`）<br>4. **动态方向性术语表**（`glossary.py`）：按当前句命中注入 ≤12 条术语，防 Prompt 膨胀 | 本地 ASR 仅支持 `faster-whisper`（缅语基本不可用）；无本地缅语 TTS；默认本地 MT（`gemma2:9b`）超出 6GB 显存 |
| **[QuentinFuxa/WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit)** + **[NLLW](https://github.com/QuentinFuxa/NoLanguageLeftWaiting)** | Apache-2.0 / 11.5k★ | 超低延迟本地流式转录与同声传译 | 1. **LocalAgreement 稳定前缀策略**：在连续流式识别中，只有连续两次推理一致的前缀才提交输出，大幅减少字幕闪烁<br>2. **NLLW（NoLanguageLeftWaiting）**：解决 CTranslate2 NLLB 在流式增量输入下的 EOS/标点紊乱与前缀漂移 | 流式 ASR 后端偏重 Whisper / Qwen3-ASR，缺乏针对缅语的轻量高精度本地 ASR 与虚拟麦 TTS 回注 |
| **[KoljaB/RealtimeSTT](https://github.com/KoljaB/RealtimeSTT)** (+ RealtimeTTS) | Apache-2.0 / 10.3k★ | 低延迟本地语音监听与实时转录引擎 | 1. **双阶段 VAD**：极轻量能量/WebRTC 门控 + Silero VAD 神经精判，降低 CPU 空转与误触发<br>2. **Pre-roll 环形缓冲**：触发说话前保留 200~300ms 前置音频，防止吞掉每句话开头第一个字<br>3. **外部 PCM 流解耦（`feed_audio`）**：音频采集与 ASR 彻底解耦 | 默认 STT 面向 Whisper/欧洲语言 Parakeet，不包含缅语与双向通话防回声 |
| **[roirude/LiveLingo](https://github.com/roirude/LiveLingo)** | MIT / Windows | Windows 实时翻译语音注入 VB-Cable 给 Teams/Zoom 听 | 1. **极简三线程队列拓扑**：`Recorder → chunk_queue → Processor → playback_queue → 持久化 OutputStream`，避免每句重复开关音频设备带来爆音与延迟<br>2. 支持 **双路播放（VB-Cable + 本地监听耳机）** | 单向翻译；翻译与 TTS 依赖在线免费接口（Google / Edge-TTS）；仅用 RMS 能量 VAD，嘈杂环境易误切 |
| **[LetovKai/call-translator](https://github.com/LetovKai/call-translator)** | MIT / 52★ | 视频通话双向实时语音翻译 | 1. 清晰的对称双向双管线设计（我方麦→对方虚拟麦；对方来音→我方耳机/字幕）<br>2. 本地神经 TTS（Piper）低延迟输出思路 | 仅支持 macOS（CoreAudio + BlackHole）；STT 与翻译依赖云端 Deepgram / Groq；Piper 无缅语模型 |
| **[Dadangdut33/Speech-Translate](https://github.com/Dadangdut33/Speech-Translate)** | MIT / 668★ | Windows 桌面实时转录翻译与透明悬浮字幕 | 1. 成熟的 Windows **`PyAudioWPatch` WASAPI Loopback** 实战经验<br>2. 简洁的双语置顶透明悬浮字幕窗交互 | 依赖 Whisper 与在线翻译接口，不支持 TTS 送入虚拟麦克风 |
| **[huggingface/speech-to-speech](https://github.com/huggingface/speech-to-speech)** | Apache-2.0 / 14k★ | 全本地模块化语音对话流水线 | 1. 生产级 `Silero VAD → ASR → LLM → TTS` 模块化热插拔架构<br>2. 完善的播放队列打断（Barge-in）与回声抑制设计 | 定位为语音助手，默认组件不含缅语 ASR/TTS |

### 同行调研提炼出的 5 条核心架构共识
1. **Windows 抓对方声音必须用 Endpoint WASAPI Loopback（或独立虚拟声卡），绝不用 `PROCESS_LOOPBACK`**（否则 Teams / WhatsApp 通话流会静音）。
2. **去向（你→对方）只需 1 条虚拟声卡通道**（VB-Cable 或现有 Voicemod 虚拟设备），配合**持久化 `sounddevice.OutputStream`** 防爆音，戴耳机物理隔离 + `echo_guard` 双保险防回声。
3. **VAD 必须带 Pre-roll（前置缓冲 250ms）+ 最短句长保护 + 最长强制切分（8~10s）**，避免吞字头或无限累积延迟。
4. **翻译层若显存允许，指令微调的轻量翻译 LLM（如 `TranslateGemma-4B`）显著优于纯 Seq2Seq NLLB**——能容忍口语和 ASR 错字、支持上下文指代、原生支持术语表注入；但必须实测其在 6GB 显存内的速度与质量，与 `NLLB-200` 同台对比后定夺。
5. **全流程严控零中国依赖**：禁用 `modelscope`、`funasr` 及国内镜像源，中文 ASR 改用国际开源 `faster-whisper`（MIT，CTranslate2）或验证多语种模型一模两用。

---

## 3. 核心模块候选矩阵（全部非中国依赖、Hugging Face / GitHub 直连）

### 3.1 缅语语音识别（对方 → 你，核心攻关点：目标准确度 ≥ 80%）

| 候选模型 | 来源 / 架构 / 协议 | 权重大小 | 实机待验证亮点与风险 |
|---|---|---|---|
| **`freococo/myanmar_asr`**（重点黑马） | HF / 12 层 Conformer CTC+Attention / Apache-2.0 | **90.7 MB** (23.8M) | 在 166 万条含对话/新闻/增强噪声的缅语语料上从零训练，官方报告 9.42% SER；体积小到可常驻 CPU 零显存占用！需在独立公开基准 FLEURS `my_mm` 上盲测真实 CER |
| **`hf-audio/omniasr-ctc-300m-v2`** | HF Transformers 原生 / Meta OmniASR / Apache-2.0 | 1.24 GB (FP32) / ~0.62 GB (FP16) | `transformers 5.27` 原生加载，**彻底绕开 Windows `fairseq2` 地狱**；需实测缅语 FLEURS CER 与速度 |
| **`hf-audio/omniasr-ctc-1b-v2`** | HF Transformers 原生 / Meta OmniASR / Apache-2.0 | 3.72 GB (FP32) / ~1.86 GB (FP16) | 精度上限更高，若 300M 达不到 80% 则作为高精升级档 |
| **`chuuhtetnaing/whisper-small-myanmar`** | HF / OpenSLR-80 微调 Whisper-small / MIT | 922 MB (~250MB CT2 INT8) | Whisper 架构带强语言解码器，转成 CTranslate2 INT8 后极省显存，需验证在 FLEURS 泛化 CER |
| **`hf-audio/omniasr-llm-300m-v2`** | HF Transformers 原生 / Meta OmniASR-LLM / Apache-2.0 | 6.25 GB (FP32) / ~3.1 GB (FP16) | 支持显式语言提示 `mya_Mymr` + 自回归语言纠错，但显存占用偏大（~3.5~4GB），仅在轻量模型全部不达标时考虑 |

### 3.2 中文语音识别（你 → 对方，零中国依赖）

| 候选模型 | 来源 / 协议 | 设备与显存 | 预期表现 |
|---|---|---|---|
| **`Systran/faster-whisper-small`** (INT8) | HF / CTranslate2 / MIT | CPU（0 VRAM）或 GPU（~0.5GB） | 零中国依赖、自带标点、支持中英混说、CPU 延迟 ~150~300ms |
| **`Systran/faster-whisper-large-v3-turbo`** (INT8) | HF / CTranslate2 / MIT | GPU（~1.0GB） | 若显存富余，精度接近旗舰 |

### 3.3 中 ↔ 缅 双向本地翻译（免 API）

| 候选模型 | 来源 / 协议 | 权重与显存 | 优势与局限 |
|---|---|---|---|
| **`OpenNMT/nllb-200-distilled-1.3B-ct2-int8`** | HF / CTranslate2 / CC-BY-NC-4.0 | 1.31 GB（~1.5GB VRAM 或 CPU） | 延迟极低（~50~150ms），显存友好；但怕无标点/错字，不支持术语 Prompt |
| **`OpenNMT/nllb-200-3.3B-ct2-int8`** | HF / CTranslate2 / CC-BY-NC-4.0 | 3.20 GB（~3.5GB VRAM） | 翻译准确度较 1.3B 明显提升，需配合 CPU 侧轻量 ASR 共存 |
| **`mradermacher/translategemma-4b-it-GGUF` (Q4_K_M)** | HF / Google Gemma 3 翻译微调 / Gemma License | 2.37 GB（~3.0~3.6GB VRAM via `llama.cpp`） | 原生支持缅语 `my` + 中文 `zh`；**支持口语纠错、对话上下文、Prompt 术语表**；需实测单句生成延迟与真实中缅互译质量 |

### 3.4 缅语本地语音合成（你 → 对方，免 API）

| 候选模型 | 来源 / 协议 | 权重与设备 | 优势与局限 |
|---|---|---|---|
| **`facebook/mms-tts-mya`** | HF Transformers VITS / CC-BY-NC-4.0 | 138.5 MB / **纯 CPU（0 VRAM）** | 生成极快（~100~250ms），零显存占用；必须配套严格 57 字符白名单 + 数字转缅词清洗脚本；音质偏机械但清晰 |
| **`freococo/F5-Myanmar-TTS`** | HF Flow-Matching / CC-BY-NC-4.0 | 643 MB (FP16) / GPU | 794 小时缅语训练，自然度远超 VITS；需实测首包/单句生成耗时是否满足实时通话（目标 < 800ms） |

---

## 4. 最优架构方案路线（待第二步实机数据最终定型）

```text
[方向 A：你说中文 -> 对方听缅文]
物理麦克风 (16kHz)
  └─> Silero VAD (CPU, 250ms Pre-roll, 动态停顿切句)
        └─> 中文 ASR: faster-whisper-small (INT8, CPU, 0 VRAM)
              └─> 动态术语命中 + 翻译引擎 (实测选优: TranslateGemma-4B Q4 vs NLLB-3.3B/1.3B INT8)
                    └─> 缅文清洗器 (数字转缅词 / 57字符白名单规范化)
                          └─> 缅语 TTS: mms-tts-mya (CPU, 0 VRAM) 或 F5-Myanmar-TTS
                                └─> 持久化 OutputStream -> 虚拟声卡 (VB-Cable / Voicemod) -> 通话软件麦克风

[方向 B：对方说缅文 -> 你看中文字幕]
通话软件扬声器输出 -> 耳机（你听原声）
  └─> Windows Endpoint WASAPI Loopback (PyAudioWPatch)
        └─> Silero VAD (CPU, 独立实例)
              └─> 缅语 ASR (实测选优: freococo/myanmar_asr vs omniASR-CTC-300M/1B-v2 vs whisper-small-myanmar)
                    └─> 翻译引擎 (与方向 A 共用同一常驻 GPU 实例)
                          └─> Echo Guard (跨通道去重) + 术语表校对
                                └─> 置顶双语透明字幕窗 (缅文原文 + 中文译文 + 延迟/显存状态)
```

### 6GB 显存目标预算规划（两套备选组合）
* **首选目标组合（高质口语型，待实机验证）**：
  * CPU 常驻：Silero VAD + `faster-whisper-small` (中文 INT8) + `freococo/myanmar_asr` (91MB) + `mms-tts-mya` (138MB) → **0 GB VRAM**
  * GPU 常驻：`TranslateGemma-4B-it (Q4_K_M)`（或 `NLLB-200-3.3B INT8`）→ **~3.2 ~ 3.8 GB VRAM**
  * **总计常驻显存 ≤ 3.8 GB**（6GB 显卡安全富余 > 2GB！）
* **高精回退组合（若 `freococo/myanmar_asr` 在 FLEURS 上未达 80%）**：
  * CPU 常驻：Silero VAD + `faster-whisper-small` (中文 INT8) + `mms-tts-mya` → **0 GB VRAM**
  * GPU 常驻：`hf-audio/omniasr-ctc-300m-v2` (FP16, ~1.2GB) 或 `omniasr-ctc-1b-v2` (FP16, ~2.3GB) + `NLLB-200-distilled-1.3B-ct2-int8` (~1.6GB) → **~2.8 ~ 3.9 GB VRAM**

---

## 5. 第二步：实机研究测试计划（目标：≤ 6GB 显存 + 缅语 ≥ 80% 准确度）

不以“跑通流程”交差，全部用**真实人类语音数据 + 客观指标 + 实机压力测试**说话：

1. **真实公开测试集准备**：从 Hugging Face 下载 Google **FLEURS 缅语测试集（`my_mm`）**与**中文测试集（`cmn_hans_cn`）**，抽取真实多说话人语音样本（涵盖短句、长句、口语表达，并额外叠加模拟电话窄带 8kHz/低码率压缩退化测试）。
2. **缅语 ASR 横评（核心关）**：同机同测试集盲测 `freococo/myanmar_asr`、`hf-audio/omniasr-ctc-300m-v2`、`hf-audio/omniasr-ctc-1b-v2`、`chuuhtetnaing/whisper-small-myanmar`（按严格缅甸文 Unicode NFC 归一化计算 **CER / 字符准确率 `1 - CER`**、单句延迟 RTF、峰值 VRAM/CPU）。未达 80% 立即切换或调优模型！
3. **中↔缅双向翻译横评**：使用**真实 ASR 输出的带错字/无标点缅语** + 标准中文通话高频句（含数字、金额、专有名词）实测 `NLLB-200-1.3B INT8`、`NLLB-200-3.3B INT8`、`TranslateGemma-4B Q4` 的翻译质量、单句延迟与峰值 VRAM。
4. **缅语 TTS 与数字/符号清洗实测**：实测 `mms-tts-mya` 的音频波形质量（用 FFmpeg 检测无静音丢字、无削波失真、实际语速与延迟），并测试数字/标点边界场景。
5. **6GB 显存全链路并发常驻压测**：模拟真实通话中**双向并发同时推理**，实时监控 `nvidia-smi` 峰值显存（确保严格控制在 6GB 目标机可用红线内）与端到端延迟。
