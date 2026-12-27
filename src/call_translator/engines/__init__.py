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
    from .crisp_asr import (
        OMNIASR_FLORES_LANG_IDS,
        CrispASRResult,
        CrispOmniASREngine,
        can_use_crisp_asr,
        resolve_crisp_lang_arg,
        resolve_crispasr_exe,
        resolve_omniasr_model_path,
    )
    from .multilingual_tts import (
        KokoroOnnxTtsEngine,
        MmsVitsTtsEngine,
        MultilingualTTSEngine,
        PiperOnnxTtsEngine,
        create_tts_engine,
    )
    from .myanmar_asr import ConformerASR, MyanmarASREngine, MyanmarASRResult
    from .myanmar_asr_onnx import MyanmarASROnnxEngine
    from .translator import (
        AsymmetricTranslator,
        HyMT2Translator,
        MyToZhResult,
        TranslationResult,
        ZhToMyResult,
        can_use_hy_mt2,
        check_refinement_completeness,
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
    "CrispASRResult": (".crisp_asr", "CrispASRResult"),
    "CrispOmniASREngine": (".crisp_asr", "CrispOmniASREngine"),
    "OMNIASR_FLORES_LANG_IDS": (".crisp_asr", "OMNIASR_FLORES_LANG_IDS"),
    "can_use_crisp_asr": (".crisp_asr", "can_use_crisp_asr"),
    "resolve_crisp_lang_arg": (".crisp_asr", "resolve_crisp_lang_arg"),
    "resolve_crispasr_exe": (".crisp_asr", "resolve_crispasr_exe"),
    "resolve_omniasr_model_path": (".crisp_asr", "resolve_omniasr_model_path"),
    "KokoroOnnxTtsEngine": (".multilingual_tts", "KokoroOnnxTtsEngine"),
    "MmsVitsTtsEngine": (".multilingual_tts", "MmsVitsTtsEngine"),
    "MultilingualTTSEngine": (".multilingual_tts", "MultilingualTTSEngine"),
    "PiperOnnxTtsEngine": (".multilingual_tts", "PiperOnnxTtsEngine"),
    "create_tts_engine": (".multilingual_tts", "create_tts_engine"),
    "ConformerASR": (".myanmar_asr", "ConformerASR"),
    "MyanmarASREngine": (".myanmar_asr", "MyanmarASREngine"),
    "MyanmarASROnnxEngine": (".myanmar_asr_onnx", "MyanmarASROnnxEngine"),
    "MyanmarASRResult": (".myanmar_asr", "MyanmarASRResult"),
    "AsymmetricTranslator": (".translator", "AsymmetricTranslator"),
    "HyMT2Translator": (".translator", "HyMT2Translator"),
    "MyToZhResult": (".translator", "MyToZhResult"),
    "TranslationResult": (".translator", "TranslationResult"),
    "ZhToMyResult": (".translator", "ZhToMyResult"),
    "can_use_hy_mt2": (".translator", "can_use_hy_mt2"),
    "check_refinement_completeness": (".translator", "check_refinement_completeness"),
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
    "CrispASRResult",
    "CrispOmniASREngine",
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
    "MyanmarASROnnxEngine",
    "MyanmarASRResult",
    "MyanmarTTSEngine",
    "OMNIASR_FLORES_LANG_IDS",
    "PiperOnnxTtsEngine",
    "Qwen3ASREngine",
    "TTSResult",
    "TranslationResult",
    "ZhToMyResult",
    "can_use_crisp_asr",
    "can_use_hy_mt2",
    "can_use_qwen3_asr",
    "check_refinement_completeness",
    "clean_burmese_text",
    "clean_qwen3_asr_output",
    "create_tts_engine",
    "resolve_crisp_lang_arg",
    "resolve_crispasr_exe",
    "resolve_omniasr_model_path",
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
