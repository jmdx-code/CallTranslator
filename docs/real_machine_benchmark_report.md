# 中↔缅纯本地免 API 实时通话翻译：实机研究测试与最终定型方案报告

> **实测日期**：2026-12-26  
> **测试硬件**：RTX 4060 Laptop (8 GiB, CUDA 13.4) + i9-14900HX + 64 GiB RAM + Windows 11  
> **验收目标**：显存硬红线 **≤ 6 GiB（实际可用 ≤ 4.8 GiB）**、小语种（缅语）准确度 **≥ 80%**、免 API 全本地、**零中国依赖/网络服务**、个人免费非商用。  
> **真实测试数据**：Google FLEURS 公开真实人类语音集（缅语 `my_mm` 30 条干净语音 + 30 条模拟 VoIP 300–3400Hz 12kbps Opus 电话压缩语音；中文 `cmn_hans_cn` 20 条真实人声）+ 10 条真实中→缅通话高频口语句。

---

## 1. 最终定型方案（全链路实机验证通过）

经过多轮真机盲测与踩坑迭代，**原对话方案（`omniASR-CTC-300M + NLLB 直译 + mms-tts-mya`）已被全面推翻并升级**为以下实测最优架构：

| 流水线环节 | 最终选定模型（全本地、零中国依赖） | 运行设备 | 静态显存增量 | 实测核心指标 | 替代原方案的原因 |
|---|---|---|---|---|---|
| **1. 语音断句 (VAD)** | **Silero VAD (`onnx=True`)** | CPU | 0 MiB | ~1 ms/帧 | 规避 Windows 中文路径下 `torch.jit.load` 崩溃 Bug |
| **2. 缅语 ASR（对方→你）** | **`freococo/myanmar_asr`**（Apache-2.0, 91MB） | CUDA（或 CPU 0 显存） | **178 MiB** | Clean **91.20%** / VoIP **91.86%** / P10 **85.93%** / **28.9 ms** | 准确率比 `omniASR-CTC-300M` 高 **+7.23%**、甚至超过 1B 模型 **+3.35%**，显存省 **1.4~2.6 GiB** |
| **3. 中文 ASR（你→对方）** | **`faster-whisper-large-v3-turbo`**（MIT, `int8_float16`）<br>*（极省显存备选：`faster-whisper-small`）* | CUDA | **808 MiB**<br>*（small 仅 256 MiB）* | **91.75%** 准确率 / **364~454 ms**<br>*（必须加简体中文 `initial_prompt`）* | 零中国依赖（替代 FunASR/ModelScope），消除默认输出繁体字导致的 28% 假错率 |
| **4. 双向翻译（中↔缅）** | **`OpenNMT/nllb-200-distilled-1.3B-ct2-int8`**（非对称路由） | CUDA | **1,331 MiB** | **中→缅走英语桥接（`zh→en→my`, `beam=2`）：620 ms，10/10 零幻觉**<br>**缅→中走去空格直译（`my→zh`, `beam=2`）：239~697 ms** | 彻底解决 NLLB 直译幻觉、TranslateGemma 串语种（输出印地/泰语）、Qwen3-4B 复读与 MADLAD 改写问题 |
| **5. 缅语 TTS（你→对方）** | **`freococo/F5-Myanmar-TTS` v2**（CC-BY-NC-4.0, 643MB FP16, `steps=16`） | CUDA | **716 MiB** | 24 kHz 自然人声 / **1,108 ms**（`steps=12` 仅 831 ms）/ **ASR 反听清晰度 92.07%** | 反听清晰度比 `mms-tts-mya`（73.78%）暴涨 **+18.3%**，且已通过纯国际依赖补丁零中国库运行 |
| **6. 音频路由与防回声** | **1 张虚拟声卡（VB-Cable / Voicemod，去向）+ Windows Endpoint WASAPI Loopback（回向）** | CPU | 0 MiB | 戴耳机物理隔离 + `echo_guard` 文本去重 + 尾静音裁切 | 吸收 `TranscribePro` 实战教训：禁用会静默丢弃 Teams/WhatsApp 通话流的 `PROCESS_LOOPBACK` |

---

## 2. 实机分模块横评数据总表

### 2.1 缅语 ASR 真机盲测（Google FLEURS `my_mm`，30 条 Clean + 30 条 VoIP 12kbps Opus）

| 排名 | 模型 | Clean 准确率 (`1-CER`) | **VoIP 压缩后准确率** | P10 最差 10% | 单句耗时 | `nvidia-smi` 显存增量 |
|---|---|---|---|---|---|---|
| **#1 👑** | **`freococo/myanmar_asr` (CUDA)** | **91.20%** (CER 8.80%) | **91.86%** (CER 8.14%) | **85.93%** | **28.9 ms** (RTF 0.0032) | **243 MiB**（alloc 104 MiB） |
| **#1 (0显存)** | **`freococo/myanmar_asr` (CPU)** | **91.20%** (CER 8.80%) | **91.86%** (CER 8.14%) | **85.93%** | 674.7 ms (RTF 0.0757) | **0 MiB** |
| #2 | `hf-audio/omniasr-ctc-1b-v2` (CUDA FP16) | 90.57% (CER 9.43%) | 88.51% (CER 11.49%) | 81.11% | 81.5 ms (RTF 0.0091) | 2,840 MiB |
| #3 | `hf-audio/omniasr-ctc-300m-v2` (CUDA FP16) | 84.39% (CER 15.61%) | 84.63% (CER 15.37%) | 75.79% | 28.3 ms (RTF 0.0032) | 1,613 MiB |
| #4 ❌ | `chuuhtetnaing/whisper-small-myanmar` | 50.93% (CER 49.07%) | 49.35% (CER 50.65%) | 35.48% | 5,080.1 ms | 658 MiB |

* **实测发现的隐藏工程坑**：
  1. `hf-audio/omniasr-ctc-*` 在 `transformers` 的 `AutoProcessor.batch_decode` 中默认不会去除 `<s>` 占位符，必须显式正则剔除 `</?s>|<pad>`。
  2. `freococo/myanmar_asr` 输出带音节间空格的缅文，**送入翻译模型前必须去掉音节间空格合并**，否则 NLLB 译文会出现明显断句错乱。

---

### 2.2 中文 ASR 真机盲测（Google FLEURS `cmn_hans_cn`，20 条，零中国依赖）

| 模型与配置 | 简体提示词 | 准确率 (`1-CER`) | 单句耗时 | RTF | 备注 |
|---|---|---|---|---|---|
| **`faster-whisper-large-v3-turbo` (CUDA `int8_float16`)** 👑 | 有 | **91.75%** (CER 8.25%) | **454.4 ms** | 0.0613 | 精度最高、零中国依赖、并发常驻仅占 +808 MiB |
| `faster-whisper-small` (CUDA `int8_float16`) | 有 | 86.92% (CER 13.08%) | **251.9 ms** | 0.0340 | 超省显存备选（+256 MiB） |
| `faster-whisper-small` (CPU INT8) | 有 | 86.72% (CER 13.28%) | 1,772.6 ms | 0.2390 | CPU 耗时偏长 |
| `faster-whisper-small` (CPU INT8) | 无 | 71.63% (CER 28.37%) | 1,729.9 ms | 0.2333 | ❌ 默认输出繁体中文，拉低准确率 |
| `faster-whisper-base` (CPU INT8) | 无 | 63.78% (CER 36.22%) | 600.8 ms | 0.0810 | ❌ 错字过多，不建议 |

* **实测踩坑修复**：Python 3.14 环境下 `PyAV 19.1` 移除了 `av.open(..., metadata_errors="ignore")`，直接传文件路径给 `faster-whisper` 会报错；改为传 `float32 numpy` 音频数组（与实时麦克风流完全一致）即可彻底绕开。

---

### 2.3 中↔缅双向翻译 7 方案实机横评（逐句人工审读回译结果）

| 翻译方案 | 显存增量 | 中→缅耗时 | 缅→中耗时 | 缅文纯度 | 实机逐句质检结论 |
|---|---|---|---|---|---|
| **`NLLB-200-distilled-1.3B` 英语桥接 (`beam=2`)** 👑 | **1,923 MiB** | **663.2 ms** | 634.0 ms | 96.2% | **10/10 通话口语准确达意、0 幻觉**；金额、时间、型号 `A200` 全部保真 |
| `NLLB-200-3.3B` 英语桥接 (`beam=2`) | 4,342 MiB | 696.6 ms | 592.2 ms | 98.0% | 质量同样优秀，但单模型就吃掉 4.34 GiB，无法与 TTS/ASR 在 6GB 显卡共存 |
| `NLLB-200-distilled-1.3B` 直译 | 1,846 MiB | 382.1 ms | **238.5 ms** | — | **缅→中（去空格）又快又稳**；但**中→缅直译严重幻觉**（把“信号有点卡”翻成“约翰·布鲁尼先生”） |
| `NLLB-200-3.3B` 直译 | 4,364 MiB | 380.2 ms | 287.3 ms | — | 中→缅直译同样出现严重新闻体幻觉 |
| `Google MADLAD-400-3B` (CT2 INT8 直译) | 2,917 MiB | 513.1 ms | 442.5 ms | 94.5% | ❌ 中→缅严重漏译改写（把“3500美元明天两点付款”改成“降低销售成本”） |
| `TranslateGemma-4B-it` (GGUF Q4_K_M, Vulkan) | 2,931 MiB | 809.3 ms | 602.2 ms | ❌ 串语 | ❌ 中→缅直接串出印地语、泰语、希腊文、泰卢固文与日文混合乱码 |
| `Qwen3-4B-Instruct-2507` (GGUF Q4_K_M, Vulkan) | 3,107 MiB | 1,975.9 ms | 483.4 ms | 99.6% | ❌ 延迟太慢（近 2 秒），长句出现缅文复读，缅→中频繁臆造语义 |

* **最终翻译策略（非对称最优路由，复用同一 1.3B 实例，0 额外显存）**：
  * **你 → 对方（中 → 缅）**：`zho_Hans → eng_Latn → mya_Mymr`（`beam=2`）+ 轻量地名/符号后处理（如 `Yangon → ရန်ကုန်`、`US$ → ဒေါ်လာ`）+ 术语表英文/缅文边界映射。
  * **对方 → 你（缅 → 中）**：`freococo` 音节去空格合并 → `mya_Mymr → zho_Hans`（`beam=2` 直译，兼顾速度与抗 ASR 错字鲁棒性）。

---

### 2.4 缅语本地 TTS 对比（含 91.86% ASR 反听清晰度 + FFmpeg 波形质检）

| TTS 模型 | 采样率 / 设备 | 单句合成耗时 / RTF | 显存增量 | **缅语 ASR 反听清晰度** | FFmpeg 声学检查 |
|---|---|---|---|---|---|
| **`freococo/F5-Myanmar-TTS` v2 (`steps=16`)** 👑 | **24 kHz / CUDA** | **1,193 ms** (RTF 0.190) | ~1,173 MiB（并发增量 716 MiB） | **92.07%** 🔥 | 音量 `-19.5 dB`、峰值 `-1.9 dB` 无削波；需裁切末尾 ~0.7–1.0s 尾静音 |
| `freococo/F5-Myanmar-TTS` v2 (`steps=32`) | 24 kHz / CUDA | 2,042 ms (RTF 0.321) | ~1,173 MiB | **93.29%** | 延迟偏高，`steps=16` 性价比显著更优 |
| `freococo/F5-Myanmar-TTS` v2 (`steps=12`) | 24 kHz / CUDA | **831 ms** | 同上 | 端到端均值 78.6%（正常长句 87~92%，极短残句易偏弱） | 若极度追求低延迟可用，推荐默认 `steps=16` |
| `facebook/mms-tts-mya` | 16 kHz / CPU | 1,139 ms (RTF 0.184) | **0 MiB** | **73.78%** ⚠️ | 机械感明显，仅建议作为无 GPU 兜底选项 |

* **零中国依赖运行补丁**：实测验证 `f5-myanmar-tts` 仅需纯国际 PyTorch 基础库（`vocos`、`x-transformers`、`torchdiffeq`、`einops`、`ema-pytorch`）+ 8 行内存模块桩跳过未使用的 `f5_tts.model.trainer` / `pypinyin` / `rjieba` / `pydub` 导入，**零中国库、零训练冗余依赖**；并用 `soundfile` 替代 `torchaudio.load` 绕开 Python 3.14 下 `torchcodec` 缺失问题。

---

## 3. 全链路 5 模型同时常驻 + 双工并发 6GB 显存压测结果

在单进程中**同时常驻加载全部 5 个模型**，双线程并发跑真实 FLEURS 中文语音（方向 A：中文语音 → 缅语 24kHz 语音）和真实 VoIP 压缩缅语语音（方向 B：缅语通话 → 中文字幕），通过 `nvidia-smi` 每 150ms 连续采样峰值显存：

| 指标 | **推荐旗舰档 (`turbo` + `F5 steps=16`)** | 极速省显存档 (`small` + `F5 steps=12`) | 6GB 显卡验收判定 |
|---|---|---|---|
| **5 模型静态常驻显存增量** | **3,015 MiB (2.94 GiB)** | **2,465 MiB (2.41 GiB)** | ✅ 远低于 6GB |
| **双工并发动态峰值显存增量** | **3,923 MiB (3.83 GiB)** | **3,301 MiB (3.22 GiB)** | ✅ **6GB 显卡留出 > 2.1 GiB 系统余量！** |
| **PyTorch 自身峰值显存 (`alloc/res`)** | 1,395 / 1,422 MiB | 1,395 / 1,422 MiB | ✅ 极其稳定，0 泄漏、0 OOM |
| **方向 B（对方缅语 → 你看中文字幕）端到端耗时** | **821.9 ms（0.82 秒）** | **728.8 ms（0.73 秒）** | ✅ 实时字幕级体验 |
| **方向 A（你说中文 → 对方听 24kHz 缅语）端到端耗时** | **2,092.5 ms（2.09 秒）** | **1,726.8 ms（1.73 秒）** | ✅ 实测自然可用 |
| **并发运行异常 / 报错数** | **0** | **0** | ✅ 稳定通过 |

---

## 4. 下一步工程开发建议（实机验证后的 4 条必做细节）

进入正式应用开发（双声卡采集播放 + 悬浮字幕 UI）时，必须把本次实机踩出的 4 个优化直接固化进生产代码：
1. **F5-TTS 尾静音自动裁切 + 参考音频张量预缓存**：用能量阈值裁除 `F5-Myanmar-TTS` 尾部 0.7~1.0s 冗余静音，并将默认参考音频的特征提前缓存在内存中，预计可再降 **150~300 ms** 延迟并消除对话空档感。
2. **强制 `silero-vad(onnx=True)` 与 `numpy float32` 音频直传**：彻底规避 Windows 中文路径 `torch.jit.load` 报错与 `PyAV 19.1` 兼容问题。
3. **非对称翻译 + 英语桥接层术语锁死**：在 `zh → en → my` 链路中，支持用户自定义术语表（先在中文→英文或英文→缅文边界精准替换），同时对常见专名（如 `Yangon`、`Mandalay`、货币符号）做缅文转写，保证 `F5-Myanmar-TTS` 读音纯正。
4. **“你 → 对方”提供双模式开关**：日常闲聊用全自动 VAD 触发；涉及金额、地址、关键确认时支持**按键说话 / 先看译文与回译再一键播报**，并配合 Endpoint WASAPI Loopback + 耳机隔离 + `echo_guard` 防止回声死循环。
