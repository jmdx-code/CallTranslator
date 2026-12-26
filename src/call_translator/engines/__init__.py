"""Local ML inference engines (PEP 562 lazy exports so ONNX-only imports avoid torch)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .chinese_asr import (
        DEFAULT_CHINESE_INITIAL_PROMPT,
        ChineseASREngine,
        ChineseASRResult,
        Qwen3ASREngine,
        can_use_qwen3_asr,
        clean_qwen3_asr_output,
    )
    from .multilingual_tts import (
        KokoroOnnxTtsEngine,
        MmsVitsTtsEngine,
        MultilingualTTSEngine,
        PiperOnnxTtsEngine,
        create_tts_engine,
    )
    from .myanmar_asr import ConformerASR, MyanmarASREngine, MyanmarASRResult
    from .translator import (
        AsymmetricTranslator,
        HyMT2Translator,
        MyToZhResult,
        TranslationResult,
        ZhToMyResult,
        can_use_hy_mt2,
    )
    from .tts import (
        DEFAULT_F5_REF_TEXT,
        F5MyanmarTtsEngine,
        MmsCpuTtsEngine,
        MyanmarTTSEngine,
        TTSResult,
        clean_burmese_text,
    )

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ChineseASREngine": (".chinese_asr", "ChineseASREngine"),
    "ChineseASRResult": (".chinese_asr", "ChineseASRResult"),
    "DEFAULT_CHINESE_INITIAL_PROMPT": (".chinese_asr", "DEFAULT_CHINESE_INITIAL_PROMPT"),
    "Qwen3ASREngine": (".chinese_asr", "Qwen3ASREngine"),
    "can_use_qwen3_asr": (".chinese_asr", "can_use_qwen3_asr"),
    "clean_qwen3_asr_output": (".chinese_asr", "clean_qwen3_asr_output"),
    "KokoroOnnxTtsEngine": (".multilingual_tts", "KokoroOnnxTtsEngine"),
    "MmsVitsTtsEngine": (".multilingual_tts", "MmsVitsTtsEngine"),
    "MultilingualTTSEngine": (".multilingual_tts", "MultilingualTTSEngine"),
    "PiperOnnxTtsEngine": (".multilingual_tts", "PiperOnnxTtsEngine"),
    "create_tts_engine": (".multilingual_tts", "create_tts_engine"),
    "ConformerASR": (".myanmar_asr", "ConformerASR"),
    "MyanmarASREngine": (".myanmar_asr", "MyanmarASREngine"),
    "MyanmarASRResult": (".myanmar_asr", "MyanmarASRResult"),
    "AsymmetricTranslator": (".translator", "AsymmetricTranslator"),
    "HyMT2Translator": (".translator", "HyMT2Translator"),
    "MyToZhResult": (".translator", "MyToZhResult"),
    "TranslationResult": (".translator", "TranslationResult"),
    "ZhToMyResult": (".translator", "ZhToMyResult"),
    "can_use_hy_mt2": (".translator", "can_use_hy_mt2"),
    "DEFAULT_F5_REF_TEXT": (".tts", "DEFAULT_F5_REF_TEXT"),
    "F5MyanmarTtsEngine": (".tts", "F5MyanmarTtsEngine"),
    "MmsCpuTtsEngine": (".tts", "MmsCpuTtsEngine"),
    "MyanmarTTSEngine": (".tts", "MyanmarTTSEngine"),
    "TTSResult": (".tts", "TTSResult"),
    "clean_burmese_text": (".tts", "clean_burmese_text"),
}

__all__ = [
    "AsymmetricTranslator",
    "ChineseASREngine",
    "ChineseASRResult",
    "ConformerASR",
    "DEFAULT_CHINESE_INITIAL_PROMPT",
    "DEFAULT_F5_REF_TEXT",
    "F5MyanmarTtsEngine",
    "HyMT2Translator",
    "KokoroOnnxTtsEngine",
    "MmsCpuTtsEngine",
    "MmsVitsTtsEngine",
    "MultilingualTTSEngine",
    "MyToZhResult",
    "MyanmarASREngine",
    "MyanmarASRResult",
    "MyanmarTTSEngine",
    "PiperOnnxTtsEngine",
    "Qwen3ASREngine",
    "TTSResult",
    "TranslationResult",
    "ZhToMyResult",
    "can_use_hy_mt2",
    "can_use_qwen3_asr",
    "clean_burmese_text",
    "clean_qwen3_asr_output",
    "create_tts_engine",
]


def __getattr__(name: str) -> Any:
    spec = _LAZY_ATTRS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)
