"""CrispASR Vulkan + OmniASR-LLM GGUF ASR engine (zero PyTorch, zero fireredpunc, strictly portable).

Uses persistent HTTP `--server` mode (`POST /inference`, ~0.5-0.8s latency with zero disk temp files)
with automatic CLI subprocess fallback, verified FLORES-200 `lang_<idx>` ID mapping (CrispASR adds +1
internally so `mya_mymr` id 1020 maps to `-l lang_1019`), and unconditionally passes `--no-punctuation`
+ portable cache redirection so `fireredpunc` is NEVER downloaded or executed.
"""

from __future__ import annotations

import atexit
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.config import get_app_root
from ..core.model_paths import resolve_model_path
from ..core.portable import get_cache_dir, get_models_dir, is_strict_portable_mode
from ..text.burmese_numbers import merge_burmese_syllables
from .llama_runtime import assign_process_to_kill_job

_ACTIVE_CRISP_SERVERS_LOCK = threading.Lock()
_ACTIVE_CRISP_SERVERS: set["CrispOmniASREngine"] = set()


def _cleanup_all_crisp_servers() -> None:
    with _ACTIVE_CRISP_SERVERS_LOCK:
        servers = list(_ACTIVE_CRISP_SERVERS)
    for srv in servers:
        try:
            srv.close()
        except Exception:
            pass


atexit.register(_cleanup_all_crisp_servers)

# Verified FLORES-200 -> CrispASR `-l lang_<idx>` table.
# Source: EmreAkgul/omniASR-LLM-300M-v2-ONNX/languages.json (1-based token id).
# CrispASR's omniasr-llm GGUF loader maps `lang_<idx>` -> `lang_id = idx + 1`
# (and silently defaults to 417=English if unmatched!), so every language MUST pass `lang_{id - 1}`.
OMNIASR_FLORES_LANG_IDS: dict[str, str] = {
    # Primary & Tier-1 languages
    "my": "lang_1019",       # mya_mymr = 1020
    "mya": "lang_1019",
    "mya_mymr": "lang_1019",
    "en": "lang_416",        # eng_latn = 417
    "eng": "lang_416",
    "eng_latn": "lang_416",
    "zh": "lang_305",        # cmn_hans = 306
    "cmn": "lang_305",
    "cmn_hans": "lang_305",
    "zh-cn": "lang_305",
    "zh-tw": "lang_306",     # cmn_hant = 307
    "cmn_hant": "lang_306",
    "yue": "lang_1643",      # yue_hant = 1644
    "yue_hant": "lang_1643",
    "ja": "lang_631",        # jpn_jpan = 632
    "jpn": "lang_631",
    "jpn_jpan": "lang_631",
    "ko": "lang_733",        # kor_hang = 734
    "kor": "lang_733",
    "kor_hang": "lang_733",
    "th": "lang_1432",       # tha_thai = 1433
    "tha": "lang_1432",
    "tha_thai": "lang_1432",
    "vi": "lang_1552",       # vie_latn = 1553
    "vie": "lang_1552",
    "vie_latn": "lang_1552",
    "id": "lang_600",        # ind_latn = 601
    "ind": "lang_600",
    "ind_latn": "lang_600",
    "ru": "lang_1287",       # rus_cyrl = 1288
    "rus": "lang_1287",
    "rus_cyrl": "lang_1287",
    # Phase-2 expansion languages (all verified against languages.json)
    "fr": "lang_447",        # fra_latn = 448
    "fra_latn": "lang_447",
    "de": "lang_366",        # deu_latn = 367
    "deu_latn": "lang_366",
    "es": "lang_1354",       # spa_latn = 1355
    "spa_latn": "lang_1354",
    "pt": "lang_1187",       # por_latn = 1188
    "por_latn": "lang_1187",
    "it": "lang_610",        # ita_latn = 611
    "ita_latn": "lang_610",
    "ar": "lang_72",         # arb_arab = 73
    "arb_arab": "lang_72",
    "tr": "lang_1500",       # tur_latn = 1501
    "tur_latn": "lang_1500",
    "hi": "lang_548",        # hin_deva = 549
    "hin_deva": "lang_548",
    "ms": "lang_1681",       # zsm_latn = 1682
    "zsm_latn": "lang_1681",
    "tl": "lang_1429",       # tgl_latn = 1430
    "tgl_latn": "lang_1429",
    "fil": "lang_439",       # fil_latn = 440
    "fil_latn": "lang_439",
    "pl": "lang_1186",       # pol_latn = 1187
    "pol_latn": "lang_1186",
    "nl": "lang_1083",       # nld_latn = 1084
    "nld_latn": "lang_1083",
    "uk": "lang_1527",       # ukr_cyrl = 1528
    "ukr_cyrl": "lang_1527",
    "cs": "lang_281",        # ces_latn = 282
    "ces_latn": "lang_281",
    "km": "lang_690",        # khm_khmr = 691
    "khm_khmr": "lang_690",
    "lo": "lang_796",        # lao_laoo = 797
    "lao_laoo": "lang_796",
    "bn": "lang_140",        # ben_beng = 141
    "ben_beng": "lang_140",
    "ta": "lang_1391",       # tam_taml = 1392
    "tam_taml": "lang_1391",
    "ur": "lang_1534",       # urd_arab = 1535
    "urd_arab": "lang_1534",
    "fa": "lang_435",        # fas_arab = 436
    "fas_arab": "lang_435",
    "el": "lang_411",        # ell_grek = 412
    "ell_grek": "lang_411",
    "he": "lang_541",        # heb_hebr = 542
    "heb_hebr": "lang_541",
    "hu": "lang_566",        # hun_latn = 567
    "hun_latn": "lang_566",
    "ro": "lang_1277",       # ron_latn = 1278
    "ron_latn": "lang_1277",
    "sv": "lang_1380",       # swe_latn = 1381
    "swe_latn": "lang_1380",
    "fi": "lang_440",        # fin_latn = 441
    "fin_latn": "lang_440",
    "da": "lang_355",        # dan_latn = 356
    "dan_latn": "lang_355",
    "nb": "lang_1095",       # nob_latn = 1096
    "no": "lang_1095",
    "nob_latn": "lang_1095",
    "sk": "lang_1337",       # slk_latn = 1338
    "slk_latn": "lang_1337",
    "bg": "lang_234",        # bul_cyrl = 235
    "bul_cyrl": "lang_234",
    "hr": "lang_559",        # hrv_latn = 560
    "hrv_latn": "lang_559",
    "sr": "lang_1364",       # srp_cyrl = 1365
    "srp_cyrl": "lang_1364",
    "ca": "lang_263",        # cat_latn = 264
    "cat_latn": "lang_263",
    "ne": "lang_1100",       # npi_deva = 1101
    "npi_deva": "lang_1100",
    "sw": "lang_1381",       # swh_latn = 1382
    "swh_latn": "lang_1381",
    "mr": "lang_872",        # mar_deva = 873
    "mar_deva": "lang_872",
    "te": "lang_1418",       # tel_telu = 1419
    "tel_telu": "lang_1418",
    "gu": "lang_510",        # guj_gujr = 511
    "guj_gujr": "lang_510",
    "kn": "lang_645",        # kan_knda = 646
    "kan_knda": "lang_645",
    "kk": "lang_651",        # kaz_cyrl = 652
    "kaz_cyrl": "lang_651",
    "mn": "lang_689",        # khk_cyrl = 690
    "khk_cyrl": "lang_689",
    "ml": "lang_869",        # mal_mlym = 870
    "mal_mlym": "lang_869",
    "pa": "lang_1145",       # pan_guru = 1146
    "pan_guru": "lang_1145",
    # Phase-3 low-cost 35-language expansion (verified against languages.json)
    "af": "lang_29",         # afr_latn = 30
    "afr_latn": "lang_29",
    "is": "lang_608",        # isl_latn = 609
    "isl_latn": "lang_608",
    "eu": "lang_425",        # eus_latn = 426
    "eus_latn": "lang_425",
    "cy": "lang_351",        # cym_latn = 352
    "cym_latn": "lang_351",
    "lb": "lang_850",        # ltz_latn = 851
    "ltz_latn": "lang_850",
    "sl": "lang_1339",       # slv_latn = 1340
    "slv_latn": "lang_1339",
    "sq": "lang_51",         # als_latn = 52
    "als_latn": "lang_51",
    "lt": "lang_823",        # lit_latn = 824
    "lit_latn": "lang_823",
    "lv": "lang_799",        # lav_latn = 800
    "lav_latn": "lang_799",
    "et": "lang_408",        # ekk_latn = 409
    "ekk_latn": "lang_408",
    "ka": "lang_649",        # kat_geor = 650
    "kat_geor": "lang_649",
    "hy": "lang_574",        # hye_armn = 575
    "hye_armn": "lang_574",
    "ku": "lang_718",        # kmr_latn = 719
    "kmr_latn": "lang_718",
    "tt": "lang_1397",       # tat_cyrl = 1398
    "tat_cyrl": "lang_1397",
    "si": "lang_1327",       # sin_sinh = 1328
    "sin_sinh": "lang_1327",
    "as": "lang_81",         # asm_beng = 82
    "asm_beng": "lang_81",
    "or": "lang_1136",       # ory_orya = 1137
    "ory_orya": "lang_1136",
}

_LANG_IDX_RE = re.compile(r"^lang_\d+$")

_OMNIASR_MODEL_FILES: dict[str, tuple[str, str]] = {
    "ctc_1b": ("omniasr_ctc_1b_v2_gguf", "omniasr-ctc-1b-v2-q4_k.gguf"),
    "omniasr_ctc_1b_v2_gguf": ("omniasr_ctc_1b_v2_gguf", "omniasr-ctc-1b-v2-q4_k.gguf"),
    "ctc_300m": ("omniasr_ctc_300m_v2_gguf", "omniasr-ctc-300m-v2-q4_k.gguf"),
    "omniasr_ctc_300m_v2_gguf": ("omniasr_ctc_300m_v2_gguf", "omniasr-ctc-300m-v2-q4_k.gguf"),
    "1b": ("omniasr_llm_1b_gguf", "omniasr-llm-1b-q4_k.gguf"),
    "omniasr_llm_1b_gguf": ("omniasr_llm_1b_gguf", "omniasr-llm-1b-q4_k.gguf"),
    "300m": ("omniasr_llm_300m_gguf", "omniasr-llm-300m-v2-q4_k.gguf"),
    "omniasr_llm_300m_gguf": ("omniasr_llm_300m_gguf", "omniasr-llm-300m-v2-q4_k.gguf"),
    "omniasr_llm_300m_v2_gguf": ("omniasr_llm_300m_gguf", "omniasr-llm-300m-v2-q4_k.gguf"),
}


def _detect_crisp_backend(model_path: Path, model_key: str = "") -> tuple[str, bool]:
    """Return (crispasr --backend name, is_ctc) inferred from GGUF filename / model key."""
    hint = f"{model_path.name} {model_key}".lower()
    if "ctc" in hint:
        if "300m" in hint:
            return "omniasr-300m", True
        return "omniasr", True
    return "omniasr-llm", False


@dataclass(slots=True)
class CrispASRResult:
    """Structured CrispASR OmniASR-LLM inference result."""

    text: str
    raw_text: str
    language: str
    lang_arg: str
    latency_ms: float
    audio_duration_s: float = 0.0
    hallucination_filtered: bool = False

    @property
    def merged_text(self) -> str:
        return self.text


def resolve_crisp_lang_arg(language: str) -> str:
    """Resolve an ISO/FLORES language code or explicit `lang_<idx>` into CrispASR's `-l` value."""
    raw = (language or "").strip().lower()
    if not raw:
        raise ValueError("Empty language code passed to CrispOmniASREngine.")
    if _LANG_IDX_RE.match(raw):
        return raw
    mapped = OMNIASR_FLORES_LANG_IDS.get(raw)
    if mapped is not None:
        return mapped
    # Also try base language pack metadata if registered dynamically
    try:
        from ..languages.registry import get_language_pack

        pack = get_language_pack(raw)
        cand = getattr(pack, "crisp_lang_arg", None)
        if cand and _LANG_IDX_RE.match(str(cand).strip().lower()):
            return str(cand).strip().lower()
    except Exception:
        pass
    raise ValueError(
        f"Unsupported CrispASR OmniASR language: {language!r}. "
        "Pass a verified ISO/FLORES code or explicit 'lang_<idx>'."
    )


def resolve_crispasr_exe(app_root: Path | None = None) -> Path | None:
    """Locate crispASR Vulkan binary (`crispasr.exe`) strictly preferring portable paths."""
    root = Path(app_root) if app_root is not None else get_app_root()
    candidates: list[Path] = [
        root / "tools" / "crispasr" / "crispasr.exe",
        root / "tools" / "crispasr_vulkan" / "crispasr.exe",
        root / "models" / "crispasr_runtime" / "crispasr.exe",
        root / "bench" / "tools" / "crispasr" / "crispasr.exe",
    ]
    try:
        rt_dir = resolve_model_path("crispasr_runtime", app_root=app_root)
        candidates.insert(0, rt_dir / "crispasr.exe")
    except Exception:
        pass

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_omniasr_model_path(
    model_key: str = "omniasr_ctc_1b_v2_gguf",
    model_path: Path | str | None = None,
    app_root: Path | None = None,
) -> Path:
    """Resolve local OmniASR GGUF file path (default: OmniASR-CTC-1B-v2 Q4_K; legacy LLM supported)."""
    if model_path is not None:
        p = Path(model_path)
        if p.is_file():
            return p
        if p.is_dir():
            ggufs = sorted(p.glob("*.gguf"))
            if ggufs:
                return ggufs[0]
        raise FileNotFoundError(f"OmniASR GGUF model not found at {p}")

    norm = (model_key or "omniasr_ctc_1b_v2_gguf").strip().lower()
    canonical_key, fname = _OMNIASR_MODEL_FILES.get(norm, (norm, "omniasr-ctc-1b-v2-q4_k.gguf"))

    try:
        resolved_dir = resolve_model_path(canonical_key, app_root=app_root)
        if resolved_dir.is_file():
            return resolved_dir
        cand = resolved_dir / fname
        if cand.is_file():
            return cand
        ggufs = sorted(resolved_dir.glob("*.gguf"))
        if ggufs:
            return ggufs[0]
    except Exception:
        pass

    root = Path(app_root) if app_root is not None else get_app_root()
    models_root = (root / "models") if app_root is not None else get_models_dir()
    candidates: list[Path] = [
        models_root / canonical_key / fname,
        models_root / "omniasr_gguf" / fname,
    ]
    if not getattr(sys, "frozen", False) and not is_strict_portable_mode():
        candidates.append(root / "cache" / "v042_lab_models" / fname)
    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"OmniASR GGUF model '{fname}' ({canonical_key}) not found in local models or cache."
    )


def can_use_crisp_asr(model_key: str = "omniasr_ctc_1b_v2_gguf", app_root: Path | None = None) -> bool:
    """Return True when both crispasr.exe and the requested OmniASR GGUF model are locally available."""
    try:
        if resolve_crispasr_exe(app_root=app_root) is None:
            return False
        resolve_omniasr_model_path(model_key=model_key, app_root=app_root)
        return True
    except Exception:
        return False


def _prepare_pcm_16k(pcm_16k: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm_16k, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    arr = np.reshape(arr, (-1,))
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _pcm_to_wav_bytes(pcm_16k: np.ndarray, sample_rate: int = 16000) -> bytes:
    clipped = np.clip(pcm_16k, -1.0, 1.0)
    pcm_i16 = (clipped * 32767.0).astype("<i2", copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())
    return buf.getvalue()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _portable_crisp_cache_dir() -> Path:
    cache_dir = get_cache_dir() / "crispasr"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _build_crisp_env(cache_dir: Path, *, is_ctc: bool = True) -> dict[str, str]:
    env = os.environ.copy()
    cache_str = str(cache_dir)
    env["CRISPASR_CACHE_DIR"] = cache_str
    env["XDG_CACHE_HOME"] = cache_str
    # Scope Vulkan FP16 disable strictly to 48-layer OmniASR-CTC models (avoids FP16 overflow to 0
    # tokens while preserving full FP16 speed for OmniASR-LLM models, avoiding 5.6s spikes).
    if is_ctc:
        env["GGML_VK_DISABLE_F16"] = "1"
    else:
        env.pop("GGML_VK_DISABLE_F16", None)
    # Explicitly prevent any implicit network/punctuation downloads
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return env


def _collapse_repetitions(text: str) -> str:
    """Collapse autoregressive LLM-ASR token or syllable repetition loops generically."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""

    # 1. Collapse consecutive whitespace-separated n-gram loops (n=1..4 repeated >=3 times -> 1)
    tokens = s.split(" ")
    if len(tokens) >= 3:
        changed = True
        while changed:
            changed = False
            for n in (1, 2, 3, 4):
                out: list[str] = []
                i = 0
                L = len(tokens)
                while i < L:
                    if i + 3 * n <= L:
                        gram = tokens[i : i + n]
                        reps = 1
                        while i + (reps + 1) * n <= L and tokens[i + reps * n : i + (reps + 1) * n] == gram:
                            reps += 1
                        if reps >= 3:
                            out.extend(gram)
                            i += reps * n
                            changed = True
                            continue
                    out.append(tokens[i])
                    i += 1
                tokens = out
        s = " ".join(tokens)

    # 2. Collapse unspaced substring repetition loops (2..8 chars repeated >=4 times -> 1)
    s = re.sub(r"(.{2,8}?)\1{3,}", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


# Expected Unicode script ranges for generic wrong-script hallucination rejection on noisy short clips.
_EXPECTED_SCRIPT_RE: dict[str, re.Pattern[str]] = {
    "my": re.compile(r"[\u1000-\u109F]"),
    "th": re.compile(r"[\u0E00-\u0E7F]"),
    "km": re.compile(r"[\u1780-\u17FF]"),
    "lo": re.compile(r"[\u0E80-\u0EFF]"),
    "ko": re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"),
    "ja": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
    "zh": re.compile(r"[\u4E00-\u9FFF]"),
    "zh-cn": re.compile(r"[\u4E00-\u9FFF]"),
    "zh-tw": re.compile(r"[\u4E00-\u9FFF]"),
    "yue": re.compile(r"[\u4E00-\u9FFF]"),
    "ru": re.compile(r"[\u0400-\u04FF]"),
    "uk": re.compile(r"[\u0400-\u04FF]"),
    "bg": re.compile(r"[\u0400-\u04FF]"),
    # Serbian is officially digraphic (Cyrillic + Latin); OmniASR-CTC emits both scripts
    "sr": re.compile(r"[\u0400-\u04FFA-Za-z\u00C0-\u024F]"),
    "kk": re.compile(r"[\u0400-\u04FF]"),
    "tt": re.compile(r"[\u0400-\u04FF]"),
    "mn": re.compile(r"[\u0400-\u04FF]"),
    "ar": re.compile(r"[\u0600-\u06FF]"),
    "fa": re.compile(r"[\u0600-\u06FF]"),
    "ur": re.compile(r"[\u0600-\u06FF]"),
    "hi": re.compile(r"[\u0900-\u097F]"),
    "mr": re.compile(r"[\u0900-\u097F]"),
    "ne": re.compile(r"[\u0900-\u097F]"),
    "bn": re.compile(r"[\u0980-\u09FF]"),
    "as": re.compile(r"[\u0980-\u09FF]"),
    "or": re.compile(r"[\u0B00-\u0B7F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
    "gu": re.compile(r"[\u0A80-\u0AFF\u0900-\u097F]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "ml": re.compile(r"[\u0D00-\u0D7F]"),
    "si": re.compile(r"[\u0D80-\u0DFF]"),
    "pa": re.compile(r"[\u0A00-\u0A7F]"),
    "el": re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]"),
    "he": re.compile(r"[\u0590-\u05FF]"),
    "hy": re.compile(r"[\u0530-\u058F]"),
    "ka": re.compile(r"[\u10A0-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F]"),
}
_LATIN_SCRIPT_LANGS: frozenset[str] = frozenset(
    {
        "en", "vi", "id", "fr", "de", "es", "pt", "it", "nl", "pl", "cs", "tr",
        "ms", "tl", "fil", "ro", "hu", "sv", "fi", "da", "nb", "no", "sk", "hr", "ca", "sw",
        "af", "is", "eu", "cy", "lb", "sl", "sq", "lt", "lv", "et", "ku",
    }
)
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
_NON_LATIN_LETTER_RE = re.compile(
    r"[\u0370-\u03FF\u1F00-\u1FFF\u0400-\u04FF\u0530-\u05FF\u0600-\u06FF\u0900-\u0DFF"
    r"\u0E00-\u0EFF\u1000-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F\u1100-\u11FF\u1780-\u17FF\u3040-\u318F\u4E00-\u9FFF\uAC00-\uD7AF]"
)


def _filter_wrong_script_hallucination(text: str, lang_code: str) -> str:
    """Reject noisy-clip hallucinations emitted in an unrelated script.

    For non-Latin target languages (e.g. my, th, ja, ko, ru, uk, ar, fa, he, hi, bn, ur, ta):
    - Sentences containing at least one expected-script character are preserved (including mixed
      English loanwords, brand names, and numbers such as 'Facebook ကို...' or 'OK ပါ').
    - Outputs with ZERO expected-script characters containing either another non-Latin script
      (Lao/Devanagari/CJK) OR pure Latin/Latin-extended diacritics (e.g. Wolof phone-call
      hallucinations like 'senegal ñi esate sutaasjla') are rejected.
    """
    if not text:
        return ""
    code = (lang_code or "").strip().lower()
    exp_re = _EXPECTED_SCRIPT_RE.get(code)
    if exp_re is not None:
        if exp_re.search(text):
            return text
        # Zero expected-script chars: reject both unrelated non-Latin scripts AND pure-Latin hallucinations
        if _NON_LATIN_LETTER_RE.search(text) or _LATIN_LETTER_RE.search(text):
            return ""
        return text
    if code in _LATIN_SCRIPT_LANGS:
        if not _LATIN_LETTER_RE.search(text) and _NON_LATIN_LETTER_RE.search(text):
            return ""
    return text


def _clean_crisp_text(raw_text: str, lang_code: str) -> str:
    txt = _collapse_repetitions(raw_text)
    if not txt:
        return ""
    txt = _filter_wrong_script_hallucination(txt, lang_code)
    if not txt:
        return ""
    if lang_code == "my":
        merged = merge_burmese_syllables(txt)
        return _collapse_repetitions(merged)
    return txt


class CrispOmniASREngine:
    """CrispASR Vulkan + OmniASR-LLM GGUF ASR engine (persistent HTTP server + CLI fallback)."""

    SAMPLE_RATE = 16000
    MIN_VALID_SAMPLES = 1600
    SILENCE_RMS_FLOOR = 1e-5

    def __init__(
        self,
        *,
        model_key: str = "omniasr_ctc_1b_v2_gguf",
        model_path: Path | str | None = None,
        crisp_exe: Path | str | None = None,
        device: str = "cuda",
        default_lang: str = "my",
        crisp_lang_arg: str | None = None,
        threads: int = 4,
        use_server: bool = True,
        startup_timeout_s: float = 45.0,
        timeout_s: float = 30.0,
    ):
        exe = Path(crisp_exe) if crisp_exe is not None else resolve_crispasr_exe()
        if exe is None or not exe.is_file():
            raise FileNotFoundError("crispasr.exe not found in portable tools/crispasr or model runtime.")
        self.crisp_exe = exe
        self.model_key = str(model_key)
        self.model_path = resolve_omniasr_model_path(model_key=model_key, model_path=model_path)
        self.backend, self._is_ctc = _detect_crisp_backend(self.model_path, self.model_key)
        self.device = "cpu" if str(device).strip().lower() == "cpu" else "vulkan"
        self.default_lang = (default_lang or "my").strip().lower()
        self.default_lang_arg = (
            resolve_crisp_lang_arg(crisp_lang_arg)
            if crisp_lang_arg
            else resolve_crisp_lang_arg(self.default_lang)
        )
        self.threads = max(1, int(threads))
        self.timeout_s = max(5.0, float(timeout_s))
        self.cache_dir = _portable_crisp_cache_dir()
        self._env = _build_crisp_env(self.cache_dir, is_ctc=self._is_ctc)
        self.last_hallucination_filtered: bool = False

        self._lock = threading.Lock()
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._base_url: str = ""
        self._server_lang_arg: str = ""
        self._startup_timeout_s = max(5.0, float(startup_timeout_s))
        self._stderr_tail: deque[str] = deque(maxlen=40)
        # Strictly bypass OS/VPN proxies for local 127.0.0.1 HTTP server
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._use_server = bool(use_server)

        with _ACTIVE_CRISP_SERVERS_LOCK:
            _ACTIVE_CRISP_SERVERS.add(self)

        if self._use_server:
            try:
                self._start_server(lang_arg=self.default_lang_arg, startup_timeout_s=self._startup_timeout_s)
            except Exception:
                self._stop_server()
                self._use_server = False

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw_line in iter(pipe.readline, b""):
                if not raw_line:
                    break
                self._stderr_tail.append(raw_line.decode("utf-8", errors="replace").rstrip())
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _build_base_flags(self, lang_arg: str) -> list[str]:
        # Pass basename `-m <filename>` with `cwd=model_path.parent` so Windows non-ASCII parent dirs
        # never fail C `fopen()` inside crispasr.exe.
        flags = [
            "--backend",
            self.backend,
            "-m",
            self.model_path.name,
        ]
        if self._is_ctc:
            # Multilingual CTC uses a shared 10,288-token vocab; disable Whisper LID lookup completely.
            flags.extend(["-l", "auto", "--lid-backend", "off"])
        else:
            flags.extend(["-l", lang_arg, "-n", "160", "-ck", "12", "-mc", "0"])
        flags.extend(
            [
                "--no-punctuation",  # HARD COMPLIANCE: NEVER run or download fireredpunc!
                "--cache-dir",
                str(self.cache_dir),
                "-t",
                str(self.threads),
            ]
        )
        if self.device == "cpu":
            flags.append("-ng")
        else:
            flags.extend(["--gpu-backend", "vulkan"])
        return flags

    def _start_server(self, *, lang_arg: str | None = None, startup_timeout_s: float = 45.0) -> None:
        eff_lang_arg = lang_arg or self.default_lang_arg
        port = _pick_free_port()
        cmd = [
            str(self.crisp_exe),
            "--server",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-warmup",
            *self._build_base_flags(eff_lang_arg),
        ]
        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

        self._stderr_tail.clear()
        proc = subprocess.Popen(
            cmd,
            cwd=str(self.model_path.parent),
            env=self._env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )
        assign_process_to_kill_job(proc)
        if proc.stderr is not None:
            threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True).start()

        self._proc = proc
        self._port = port
        self._base_url = f"http://127.0.0.1:{port}"
        self._server_lang_arg = eff_lang_arg

        deadline = time.monotonic() + max(5.0, float(startup_timeout_s))
        health_url = f"{self._base_url}/health"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                tail = " | ".join(list(self._stderr_tail)[-4:])
                raise RuntimeError(f"crispasr --server exited early (code={proc.returncode}): {tail}")
            try:
                with self._opener.open(health_url, timeout=1.5) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.20)
        raise TimeoutError(f"crispasr --server did not become healthy within {startup_timeout_s:.0f}s.")

    def _stop_server(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        self._base_url = ""
        self._server_lang_arg = ""
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass

    def _ensure_server_lang_locked(self, lang_arg: str) -> None:
        """Ensure persistent crispasr --server is running (and bound to `lang_arg` for LLM models).

        Multilingual CTC (`--backend omniasr` / `omniasr-300m`) is language-agnostic across all
        1,600+ languages so no restart is needed on language switch; legacy `omniasr-llm` locks
        its FLORES lang token at startup so switching languages cleanly restarts the server.
        """
        if self._proc is not None and self._proc.poll() is None:
            if self._is_ctc or self._server_lang_arg == lang_arg:
                return
        self._stop_server()
        self._start_server(lang_arg=lang_arg, startup_timeout_s=self._startup_timeout_s)

    def _transcribe_via_server_locked(self, wav_bytes: bytes, lang_arg: str) -> str:
        self._ensure_server_lang_locked(lang_arg)
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("crispasr server is not running")

        boundary = uuid.uuid4().hex
        parts: list[bytes] = []
        for field_name, field_val in (
            ("language", lang_arg),
            ("response_format", "json"),
            ("no_punctuation", "true"),
        ):
            parts.append(
                (
                    f'--{boundary}\r\n'
                    f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                    f"{field_val}\r\n"
                ).encode("utf-8")
            )
        parts.append(
            (
                f'--{boundary}\r\n'
                'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
                'Content-Type: audio/wav\r\n\r\n'
            ).encode("utf-8")
            + wav_bytes
            + b"\r\n"
            + f"--{boundary}--\r\n".encode("utf-8")
        )
        body = b"".join(parts)
        req = urllib.request.Request(
            f"{self._base_url}/inference",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace").strip()

        if not raw_body:
            return ""
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError:
            return raw_body

        if isinstance(payload, dict):
            segs = payload.get("segments")
            if isinstance(segs, list) and segs:
                texts = [str(s.get("text") or "").strip() for s in segs if isinstance(s, dict)]
                joined = " ".join(t for t in texts if t).strip()
                if joined:
                    return joined
            return str(payload.get("text") or "").strip()
        return ""

    def _transcribe_via_cli_locked(self, wav_bytes: bytes, lang_arg: str) -> str:
        tmp_dir = self.cache_dir / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_wav: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=str(tmp_dir), suffix=".wav", delete=False) as tf:
                tf.write(wav_bytes)
                tmp_wav = Path(tf.name)

            cmd = [
                str(self.crisp_exe),
                *self._build_base_flags(lang_arg),
                "-nt",
                "-np",
                str(tmp_wav),
            ]
            creationflags = 0
            if sys.platform == "win32":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            res = subprocess.run(
                cmd,
                cwd=str(self.model_path.parent),
                env=self._env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
                creationflags=creationflags,
            )
            if res.returncode != 0:
                err_tail = (res.stderr or "").strip()[-400:]
                raise RuntimeError(f"crispasr CLI failed (code={res.returncode}): {err_tail}")
            lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
            return " ".join(lines).strip()
        finally:
            if tmp_wav is not None:
                tmp_wav.unlink(missing_ok=True)

    @property
    def is_server_running(self) -> bool:
        with self._lock:
            return bool(self._use_server and self._proc is not None and self._proc.poll() is None)

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        *,
        language: str | None = None,
        crisp_lang_arg: str | None = None,
    ) -> CrispASRResult:
        """Transcribe 16 kHz mono float32 audio via CrispASR OmniASR-LLM."""
        t0 = time.perf_counter()
        lang_code = (language or self.default_lang).strip().lower()
        lang_arg = (
            resolve_crisp_lang_arg(crisp_lang_arg)
            if crisp_lang_arg
            else (resolve_crisp_lang_arg(language) if language else self.default_lang_arg)
        )

        wav = _prepare_pcm_16k(pcm_16k)
        audio_dur_s = len(wav) / float(self.SAMPLE_RATE)

        if len(wav) < self.MIN_VALID_SAMPLES:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CrispOmniASREngine is closed.")
            return CrispASRResult(
                text="",
                raw_text="",
                language=lang_code,
                lang_arg=lang_arg,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        rms = float(np.sqrt(np.mean(wav * wav)))
        if rms < self.SILENCE_RMS_FLOOR:
            with self._lock:
                if self._closed:
                    raise RuntimeError("CrispOmniASREngine is closed.")
            return CrispASRResult(
                text="",
                raw_text="",
                language=lang_code,
                lang_arg=lang_arg,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        wav_bytes = _pcm_to_wav_bytes(wav, sample_rate=self.SAMPLE_RATE)
        with self._lock:
            if self._closed:
                raise RuntimeError("CrispOmniASREngine is closed.")
            raw_txt = ""
            if self._use_server:
                try:
                    raw_txt = self._transcribe_via_server_locked(wav_bytes, lang_arg)
                except Exception:
                    raw_txt = self._transcribe_via_cli_locked(wav_bytes, lang_arg)
            else:
                raw_txt = self._transcribe_via_cli_locked(wav_bytes, lang_arg)

        collapsed = _collapse_repetitions(raw_txt)
        filtered = _filter_wrong_script_hallucination(collapsed, lang_code) if collapsed else ""
        was_hallucination_filtered = bool(collapsed) and not bool(filtered)
        with self._lock:
            self.last_hallucination_filtered = was_hallucination_filtered
        if not filtered:
            cleaned = ""
        elif lang_code == "my":
            cleaned = _collapse_repetitions(merge_burmese_syllables(filtered))
        else:
            cleaned = filtered
        return CrispASRResult(
            text=cleaned,
            raw_text=raw_txt.strip(),
            language=lang_code,
            lang_arg=lang_arg,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            audio_duration_s=audio_dur_s,
            hallucination_filtered=was_hallucination_filtered,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop_server()
        with _ACTIVE_CRISP_SERVERS_LOCK:
            _ACTIVE_CRISP_SERVERS.discard(self)

    def __enter__(self) -> "CrispOmniASREngine":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
