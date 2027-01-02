"""Auto-discovering isolated per-language pack registry with full backward compatibility."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Iterable

from ..core.types import UsageScenario, normalize_usage_scenario
from . import packs as _packs_pkg
from .base import (
    LanguagePack,
    LanguageProfile,
    LanguageRulePack,
    ModelDownloadPlan,
)
from .packs.en import EnglishRulePack
from .packs.id import IndonesianRulePack
from .packs.ja import JapaneseRulePack
from .packs.ko import KoreanRulePack
from .packs.my import BurmeseRulePack
from .packs.ru import RussianRulePack
from .packs.th import ThaiRulePack
from .packs.vi import VietnameseRulePack
from .packs.zh import ChineseRulePack


class DefaultRulePack(LanguageRulePack):
    """Safe, non-interfering rule pack for any generic / unspecialized language."""

    def __init__(self, lang_code: str):
        self.lang_code = lang_code


# Preferred display order for UI dropdowns; any newly added packs appear after these alphabetically.
_PREFERRED_LANG_ORDER: tuple[str, ...] = (
    "zh",
    "my",
    "en",
    "th",
    "vi",
    "ja",
    "ko",
    "id",
    "ru",
    # Phase 2 Batch 2A (Qwen3-ASR + Hy-MT2 + Piper CPU)
    "fr",
    "de",
    "es",
    "pt",
    "it",
    "nl",
    "pl",
    "cs",
    "tr",
    "ar",
    "hi",
    "fa",
    # Phase 2 Batch 2B (OmniASR-1B + Hy-MT2 + Piper CPU)
    "uk",
    "he",
    "bn",
    "ur",
    "ta",
    # Phase 2 Batch 2C (SEA Qwen3-ASR + OmniASR-1B + Hy-MT2 + MMS-ONNX CPU)
    "ms",
    "tl",
    # Phase 3 Low-Cost Expansion (35 verified languages: OmniASR-CTC-1B + Hy-MT3 + Piper CPU)
    "sw",
    "af",
    "sv",
    "da",
    "no",
    "fi",
    "is",
    "el",
    "hu",
    "ro",
    "ca",
    "eu",
    "cy",
    "lb",
    "sk",
    "bg",
    "sr",
    "sl",
    "sq",
    "lt",
    "lv",
    "et",
    "kk",
    "ka",
    "hy",
    "ku",
    "tt",
    "gu",
    "te",
    "mr",
    "kn",
    "ml",
    "ne",
    "as",
    "or",
)

LANGUAGE_PACKS: dict[str, LanguagePack] = {}
LANGUAGE_PROFILES: dict[str, LanguageProfile] = {}
_RULE_PACKS: dict[str, LanguageRulePack] = {}


def register_language_pack(pack: LanguagePack) -> None:
    """Register (or replace) a standalone LanguagePack without affecting other languages."""
    code = (pack.code or "").strip().lower()
    if not code:
        raise ValueError("LanguagePack.code cannot be empty")
    LANGUAGE_PACKS[code] = pack
    LANGUAGE_PROFILES[code] = pack.profile
    _RULE_PACKS[code] = pack.rule_pack


def _discover_builtin_packs() -> dict[str, LanguagePack]:
    """Discover all built-in packs safely in both source checkouts and frozen PyInstaller PYZ."""
    discovered: dict[str, LanguagePack] = {}
    mod_names: list[str] = list(_PREFERRED_LANG_ORDER)

    pkg_path = getattr(_packs_pkg, "__path__", None)
    if pkg_path is not None:
        for mod_info in pkgutil.iter_modules(pkg_path):
            name = mod_info.name
            if not name.startswith("_") and name not in mod_names:
                mod_names.append(name)

    for name in mod_names:
        try:
            module = importlib.import_module(f"{_packs_pkg.__name__}.{name}")
        except ModuleNotFoundError:
            continue
        pack = getattr(module, "LANGUAGE_PACK", None)
        if isinstance(pack, LanguagePack):
            discovered[pack.code.strip().lower()] = pack
    return discovered


def reload_language_packs() -> dict[str, LanguagePack]:
    """Re-scan ``languages/packs/*.py`` and rebuild the isolated registries deterministically."""
    discovered = _discover_builtin_packs()
    LANGUAGE_PACKS.clear()
    LANGUAGE_PROFILES.clear()
    _RULE_PACKS.clear()

    ordered_codes: list[str] = [c for c in _PREFERRED_LANG_ORDER if c in discovered]
    for c in sorted(discovered):
        if c not in ordered_codes:
            ordered_codes.append(c)

    for code in ordered_codes:
        register_language_pack(discovered[code])
    return dict(LANGUAGE_PACKS)


# Auto-discover all isolated language packs at module import time.
reload_language_packs()


def get_language_pack(code: str) -> LanguagePack:
    key = (code or "").strip().lower()
    if key not in LANGUAGE_PACKS:
        raise KeyError(f"Unsupported language code: {code!r}")
    return LANGUAGE_PACKS[key]


def list_language_packs(
    *,
    include_tier1: bool = True,
    exclude_codes: Iterable[str] = (),
) -> list[LanguagePack]:
    excluded = {(c or "").strip().lower() for c in exclude_codes}
    packs = [p for p in LANGUAGE_PACKS.values() if p.code not in excluded]
    if include_tier1:
        return packs
    return [p for p in packs if p.profile.status == "production"]


def get_language_profile(code: str) -> LanguageProfile:
    key = (code or "").strip().lower()
    if key not in LANGUAGE_PROFILES:
        raise KeyError(f"Unsupported language code: {code!r}")
    return LANGUAGE_PROFILES[key]


def get_rule_pack(code: str) -> LanguageRulePack:
    key = (code or "").strip().lower()
    if key in _RULE_PACKS:
        return _RULE_PACKS[key]
    return DefaultRulePack(key or "generic")


def list_languages(*, include_tier1: bool = True) -> list[LanguageProfile]:
    if include_tier1:
        return list(LANGUAGE_PROFILES.values())
    return [p for p in LANGUAGE_PROFILES.values() if p.status == "production"]


def compute_required_models(
    local_lang: str,
    remote_lang: str,
    *,
    listen_only: bool = False,
    scenario: UsageScenario | str | None = None,
) -> ModelDownloadPlan:
    """Compute the exact minimal deduplicated models needed for a language pair & scenario.

    - ``listen_only``: ONLY remote ASR + shared MT (zero local ASR, zero TTS).
    - ``speak_only``: ONLY local ASR + shared MT + remote TTS (zero remote ASR).
    - ``bidirectional``: local ASR + remote ASR + shared MT + remote TTS.
    """
    loc = get_language_profile(local_lang)
    rem = get_language_profile(remote_lang)

    if scenario is not None:
        eff_scenario = normalize_usage_scenario(scenario)
    else:
        eff_scenario = UsageScenario.LISTEN_ONLY if listen_only else UsageScenario.BIDIRECTIONAL

    ordered: list[str] = []

    def _add(keys: tuple[str, ...]) -> None:
        for k in keys:
            if k not in ordered:
                ordered.append(k)

    if eff_scenario == UsageScenario.LISTEN_ONLY:
        _add(rem.asr_model_keys)
        _add(rem.mt_model_keys)
    elif eff_scenario == UsageScenario.SPEAK_ONLY:
        _add(loc.asr_model_keys)
        _add(rem.mt_model_keys)
        _add(rem.tts_model_keys)
    else:
        _add(rem.asr_model_keys)
        _add(rem.mt_model_keys)
        _add(loc.asr_model_keys)
        _add(loc.mt_model_keys)
        _add(rem.tts_model_keys)

    return ModelDownloadPlan(
        src_lang=loc.code,
        tgt_lang=rem.code,
        listen_only=(eff_scenario == UsageScenario.LISTEN_ONLY),
        required_model_keys=tuple(ordered),
    )


__all__ = [
    "BurmeseRulePack",
    "ChineseRulePack",
    "DefaultRulePack",
    "EnglishRulePack",
    "IndonesianRulePack",
    "JapaneseRulePack",
    "KoreanRulePack",
    "LANGUAGE_PACKS",
    "LANGUAGE_PROFILES",
    "RussianRulePack",
    "ThaiRulePack",
    "VietnameseRulePack",
    "compute_required_models",
    "get_language_pack",
    "get_language_profile",
    "get_rule_pack",
    "list_language_packs",
    "list_languages",
    "register_language_pack",
    "reload_language_packs",
]
