"""CPU 0-VRAM multilingual TTS engines: Piper ONNX, Kokoro-82M ONNX, and MMS VITS fallback."""

from __future__ import annotations

import gc
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soxr

from ..audio.postprocess import apply_soft_limiter, trim_trailing_silence
from ..core.model_paths import resolve_model_path
from ..core.portable import get_cache_dir, get_models_dir, is_strict_portable_mode
from ..core.types import ModelTier
from ..text.burmese_numbers import normalize_for_mms_tts
from .mms_onnx_tts import MmsOnnxTtsEngine, can_use_mms_onnx
from .tts_types import TTSResult


def _prepare_tts_text(lang_code: str, text: str) -> str:
    from ..languages.registry import get_rule_pack

    return get_rule_pack(lang_code).prepare_for_tts(text)

TARGET_SAMPLE_RATE = 24000

PIPER_LANGUAGE_MODELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "en": (
        "piper_en_us_onnx",
        "rhasspy/piper-voices",
        ("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"),
    ),
    "vi": (
        "piper_vi_vn_onnx",
        "rhasspy/piper-voices",
        ("vi_VN-vais1000-medium.onnx", "vi_VN-vais1000-medium.onnx.json"),
    ),
    "id": (
        "piper_id_id_onnx",
        "rhasspy/piper-voices",
        ("id_ID-news_tts-medium.onnx", "id_ID-news_tts-medium.onnx.json"),
    ),
    "ru": (
        "piper_ru_ru_onnx",
        "rhasspy/piper-voices",
        ("ru_RU-irina-medium.onnx", "ru_RU-irina-medium.onnx.json"),
    ),
}

KOKORO_LANGUAGE_DEFAULTS: dict[str, tuple[str, str]] = {
    "ja": ("ja", "jf_alpha"),
    "zh": ("cmn", "zf_xiaobei"),
    "en": ("en-us", "af_heart"),
}

MMS_VITS_LANGUAGE_MODELS: dict[str, tuple[str, str]] = {
    "th": ("mms_tts_tha", "facebook/mms-tts-tha"),
    "ko": ("mms_tts_kor", "facebook/mms-tts-kor"),
    "en": ("mms_tts_eng", "facebook/mms-tts-eng"),
    "vi": ("mms_tts_vie", "facebook/mms-tts-vie"),
    "id": ("mms_tts_ind", "facebook/mms-tts-ind"),
    "ru": ("mms_tts_rus", "facebook/mms-tts-rus"),
    "my": ("mms_tts_mya", "facebook/mms-tts-mya"),
}

_PRONOUNCEABLE_ANY_RE = re.compile(r"[\w\u00C0-\uFFFF]", re.UNICODE)
_ASCII_ALPHA_RUN_RE = re.compile(r"[A-Za-z]+")

# Hangul syllable (0xAC00..0xD7A3) -> MMS uroman / Revised Romanization tables
_KO_INITIALS: tuple[str, ...] = (
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"
)
_KO_MEDIALS: tuple[str, ...] = (
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo",
    "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
)
_KO_FINALS: tuple[str, ...] = (
    "", "g", "kk", "g", "n", "n", "nh", "d", "l", "lg", "lm", "lb", "ls", "lt", "lp", "lh",
    "m", "b", "bs", "s", "ss", "ng", "j", "ch", "k", "t", "p", "h",
)
_KO_COMPAT_JAMO: dict[str, str] = {
    "ㄱ": "g", "ㄲ": "kk", "ㄴ": "n", "ㄷ": "d", "ㄸ": "tt", "ㄹ": "r", "ㅁ": "m",
    "ㅂ": "b", "ㅃ": "pp", "ㅅ": "s", "ㅆ": "ss", "ㅇ": "", "ㅈ": "j", "ㅉ": "jj",
    "ㅊ": "ch", "ㅋ": "k", "ㅌ": "t", "ㅍ": "p", "ㅎ": "h",
    "ㅏ": "a", "ㅐ": "ae", "ㅑ": "ya", "ㅒ": "yae", "ㅓ": "eo", "ㅔ": "e", "ㅕ": "yeo", "ㅖ": "ye",
    "ㅗ": "o", "ㅘ": "wa", "ㅙ": "wae", "ㅚ": "oe", "ㅛ": "yo", "ㅜ": "u", "ㅝ": "wo", "ㅞ": "we",
    "ㅟ": "wi", "ㅠ": "yu", "ㅡ": "eu", "ㅢ": "ui", "ㅣ": "i",
}


def hangul_to_uroman(text: str) -> str:
    """Convert Hangul syllables & compatibility Jamo to ASCII uroman form for facebook/mms-tts-kor."""
    norm = unicodedata.normalize("NFC", text or "")
    out: list[str] = []
    for ch in norm:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            l_idx = idx // 588
            v_idx = (idx % 588) // 28
            t_idx = idx % 28
            out.append(_KO_INITIALS[l_idx] + _KO_MEDIALS[v_idx] + _KO_FINALS[t_idx])
        elif ch in _KO_COMPAT_JAMO:
            out.append(_KO_COMPAT_JAMO[ch])
        else:
            out.append(ch)
    return "".join(out)


_JA_DIGRAPHS: dict[str, str] = {
    "きゃ": "kʲa", "きゅ": "kʲɯ", "きょ": "kʲo",
    "ぎゃ": "ɡʲa", "ぎゅ": "ɡʲɯ", "ぎょ": "ɡʲo",
    "しゃ": "ɕa", "しゅ": "ɕɯ", "しょ": "ɕo", "しぇ": "ɕe",
    "じゃ": "ʥa", "じゅ": "ʥɯ", "じょ": "ʥo", "じぇ": "ʥe",
    "ちゃ": "ʨa", "ちゅ": "ʨɯ", "ちょ": "ʨo", "ちぇ": "ʨe",
    "にゃ": "ɲa", "にゅ": "ɲɯ", "にょ": "ɲo",
    "ひゃ": "ça", "ひゅ": "çɯ", "ひょ": "ço",
    "びゃ": "bʲa", "びゅ": "bʲɯ", "びょ": "bʲo",
    "ぴゃ": "pʲa", "ぴゅ": "pʲɯ", "ぴょ": "pʲo",
    "みゃ": "mʲa", "みゅ": "mʲɯ", "みょ": "mʲo",
    "りゃ": "ɾʲa", "りゅ": "ɾʲɯ", "りょ": "ɾʲo",
    "ふぁ": "ɸa", "ふぃ": "ɸi", "ふぇ": "ɸe", "ふぉ": "ɸo",
    "てぃ": "ti", "でぃ": "di", "とぅ": "tɯ", "どぅ": "dɯ",
    "うぃ": "wi", "うぇ": "we", "うぉ": "wo",
    "つぁ": "ʦa", "つぃ": "ʦi", "つぇ": "ʦe", "つぉ": "ʦo",
    "ゔぁ": "ba", "ゔぃ": "bi", "ゔぇ": "be", "ゔぉ": "bo",
}

_JA_MONOS: dict[str, str] = {
    "あ": "a", "い": "i", "う": "ɯ", "え": "e", "お": "o",
    "ぁ": "a", "ぃ": "i", "ぅ": "ɯ", "ぇ": "e", "ぉ": "o",
    "か": "ka", "き": "kʲi", "く": "kɯ", "け": "ke", "こ": "ko",
    "が": "ɡa", "ぎ": "ɡʲi", "ぐ": "ɡɯ", "げ": "ɡe", "ご": "ɡo",
    "さ": "sa", "し": "ɕi", "す": "sɯ", "せ": "se", "そ": "so",
    "ざ": "za", "じ": "ʥi", "ず": "zɯ", "ぜ": "ze", "ぞ": "zo",
    "た": "ta", "ち": "ʨi", "つ": "ʦɯ", "て": "te", "と": "to",
    "だ": "da", "ぢ": "ʥi", "づ": "zɯ", "で": "de", "ど": "do",
    "な": "na", "に": "ɲi", "ぬ": "nɯ", "ね": "ne", "の": "no",
    "は": "ha", "ひ": "çi", "ふ": "ɸɯ", "へ": "he", "ほ": "ho",
    "ば": "ba", "び": "bʲi", "ぶ": "bɯ", "べ": "be", "ぼ": "bo",
    "ぱ": "pa", "ぴ": "pʲi", "ぷ": "pɯ", "ぺ": "pe", "ぽ": "po",
    "ま": "ma", "み": "mʲi", "む": "mɯ", "め": "me", "も": "mo",
    "や": "ja", "ゆ": "jɯ", "よ": "jo",
    "ゃ": "ʲa", "ゅ": "ʲɯ", "ょ": "ʲo",
    "ら": "ɾa", "り": "ɾʲi", "る": "ɾɯ", "れ": "ɾe", "ろ": "ɾo",
    "わ": "wa", "を": "o", "ん": "ɴ", "ゔ": "bɯ", "ー": "ː",
    "。": ". ", "、": ", ", "？": "? ", "！": "! ", "　": " ",
}


def _kata_to_hira(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _kana_token_to_ipa(kana_token: str) -> str:
    hira = _kata_to_hira(kana_token)
    res: list[str] = []
    i = 0
    while i < len(hira):
        if hira[i] == "っ":
            res.append("ʔ")
            i += 1
            continue
        if i + 1 < len(hira) and hira[i : i + 2] in _JA_DIGRAPHS:
            res.append(_JA_DIGRAPHS[hira[i : i + 2]])
            i += 2
        elif hira[i] in _JA_MONOS:
            res.append(_JA_MONOS[hira[i]])
            i += 1
        else:
            res.append(hira[i])
            i += 1
    ipa = "".join(res)
    for src, dst in (
        ("oɯ", "oː"),
        ("ei", "eː"),
        ("aa", "aː"),
        ("ii", "iː"),
        ("ɯɯ", "ɯː"),
        ("ee", "eː"),
        ("oo", "oː"),
    ):
        ipa = ipa.replace(src, dst)
    return ipa


def japanese_to_kokoro_ipa(text: str, ascii_phonemizer: Any = None) -> str:
    """Convert Japanese Kanji/Kana (via pykakasi) to Kokoro-82M IPA without espeakng_loader."""
    import pykakasi

    kks = pykakasi.kakasi()
    items = kks.convert(unicodedata.normalize("NFC", text or ""))
    out_parts: list[str] = []
    for item in items:
        orig = item.get("orig", "")
        hira = item.get("hira", "") or orig
        if orig and orig.isascii() and _ASCII_ALPHA_RUN_RE.search(orig) and ascii_phonemizer is not None:
            try:
                ph_sents = ascii_phonemizer.phonemize("en-us", orig)
                ph_str = " ".join("".join(s) for s in ph_sents if s).strip()
                if ph_str:
                    out_parts.append(ph_str)
                    continue
            except Exception:
                pass
        out_parts.append(_kana_token_to_ipa(hira))
    return re.sub(r"\s+", " ", "".join(out_parts)).strip()


def _resolve_multilang_model_dir(
    model_key: str,
    repo_id: str,
    expected_files: tuple[str, ...],
) -> Path:
    """Resolve model directory via core.model_paths, with portable-safe fallback before M4 merge."""
    try:
        return resolve_model_path(model_key)
    except KeyError:
        pass

    cand_dirs: list[Path] = [get_models_dir() / model_key]
    hub_dirs = [get_cache_dir() / "huggingface" / "hub"]
    if not is_strict_portable_mode():
        hub_dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    for d in cand_dirs:
        if d.is_dir() and all((d / fname).is_file() for fname in expected_files):
            return d

    repo_slug = f"models--{repo_id.replace('/', '--')}"
    for hub in hub_dirs:
        snaps = hub / repo_slug / "snapshots"
        if snaps.is_dir():
            for snap in sorted((p for p in snaps.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
                if all((snap / fname).is_file() for fname in expected_files):
                    return snap

    raise FileNotFoundError(
        f"Required multilingual TTS model '{repo_id}' ({model_key}) is missing. Expected files: {list(expected_files)}"
    )


def _postprocess_to_24k(pcm: np.ndarray, native_sr: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if int(native_sr) != TARGET_SAMPLE_RATE:
        arr = soxr.resample(arr, int(native_sr), TARGET_SAMPLE_RATE).astype(np.float32)
    arr = trim_trailing_silence(arr, TARGET_SAMPLE_RATE)
    arr = apply_soft_limiter(arr)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _find_onnx_and_config(model_dir: Path, preferred_files: tuple[str, ...] = ()) -> tuple[Path, Path]:
    for fname in preferred_files:
        if fname.endswith(".onnx") and (model_dir / fname).is_file():
            onnx_p = model_dir / fname
            cfg_p = model_dir / f"{fname}.json"
            if cfg_p.is_file():
                return onnx_p, cfg_p
    onnx_candidates = sorted(model_dir.glob("*.onnx"))
    for onnx_p in onnx_candidates:
        cfg_p = Path(f"{onnx_p}.json")
        if cfg_p.is_file():
            return onnx_p, cfg_p
    raise FileNotFoundError(f"Piper ONNX model & .onnx.json config not found in {model_dir}")


class PiperOnnxTtsEngine:
    """Zero-VRAM CPU Piper ONNX TTS engine supporting en, vi, id, and ru."""

    SAMPLE_RATE = TARGET_SAMPLE_RATE

    def __init__(
        self,
        lang_code: str,
        *,
        model_dir: Path | str | None = None,
        speed: float = 1.0,
    ):
        from piper_tts import PiperVoice

        code = (lang_code or "").strip().lower()
        if code not in PIPER_LANGUAGE_MODELS:
            raise ValueError(f"Unsupported Piper TTS language: {lang_code!r}")
        self.lang_code = code
        self.speed = max(0.25, float(speed))
        self._lock = threading.Lock()
        self._closed = False

        model_key, repo_id, expected_files = PIPER_LANGUAGE_MODELS[code]
        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else _resolve_multilang_model_dir(model_key, repo_id, expected_files)
        )
        onnx_path, cfg_path = _find_onnx_and_config(self.model_dir, expected_files)
        self.voice: PiperVoice | None = PiperVoice.load(
            model_path=onnx_path,
            config_path=cfg_path,
            use_cuda=False,
        )
        self.native_sr = int(self.voice.config.sample_rate)

    def synthesize(self, text: str, steps: int | None = None) -> TTSResult:
        del steps
        from piper_tts.config import SynthesisConfig

        t0 = time.perf_counter()
        prepared = _prepare_tts_text(self.lang_code, text)
        if not prepared or not _PRONOUNCEABLE_ANY_RE.search(prepared):
            with self._lock:
                if self._closed or self.voice is None:
                    raise RuntimeError("PiperOnnxTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros(0, dtype=np.float32),
                sample_rate=self.SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="piper_onnx",
            )

        syn_cfg = SynthesisConfig(length_scale=1.0 / self.speed)
        chunks: list[np.ndarray] = []
        with self._lock:
            if self._closed or self.voice is None:
                raise RuntimeError("PiperOnnxTtsEngine is closed.")
            for chunk in self.voice.synthesize(prepared, syn_config=syn_cfg):
                if chunk.audio_float_array.size > 0:
                    chunks.append(np.asarray(chunk.audio_float_array, dtype=np.float32))

        raw_pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        pcm_24k = _postprocess_to_24k(raw_pcm, self.native_sr)
        duration_s = float(len(pcm_24k)) / float(self.SAMPLE_RATE)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TTSResult(
            pcm_24k=pcm_24k,
            sample_rate=self.SAMPLE_RATE,
            tts_input_text=prepared,
            duration_s=duration_s,
            latency_ms=latency_ms,
            backend="piper_onnx",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.voice = None
        gc.collect()

    def __enter__(self) -> "PiperOnnxTtsEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class KokoroOnnxTtsEngine:
    """Zero-VRAM CPU Kokoro-82M ONNX TTS engine supporting ja and zh."""

    SAMPLE_RATE = TARGET_SAMPLE_RATE

    def __init__(
        self,
        lang_code: str,
        *,
        model_dir: Path | str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
    ):
        import espeakng_loader
        from kokoro_onnx import Kokoro
        from kokoro_onnx.config import EspeakConfig

        code = (lang_code or "").strip().lower()
        if code not in KOKORO_LANGUAGE_DEFAULTS:
            raise ValueError(f"Unsupported Kokoro TTS language: {lang_code!r}")
        self.lang_code = code
        self.espeak_lang, default_voice = KOKORO_LANGUAGE_DEFAULTS[code]
        self.voice_name = voice or default_voice
        self.speed = max(0.5, min(2.0, float(speed)))
        self._lock = threading.Lock()
        self._closed = False
        self._piper_phonemizer: Any = None

        expected = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else _resolve_multilang_model_dir("kokoro_82m_onnx", "hexgrad/Kokoro-82M", expected)
        )
        onnx_path = self.model_dir / "kokoro-v1.0.onnx"
        voices_path = self.model_dir / "voices-v1.0.bin"
        if not onnx_path.is_file():
            cands = sorted(self.model_dir.glob("*.onnx"))
            if not cands:
                raise FileNotFoundError(f"Kokoro ONNX model not found in {self.model_dir}")
            onnx_path = cands[0]
        if not voices_path.is_file():
            cands_v = sorted(self.model_dir.glob("voices*.bin"))
            if not cands_v:
                raise FileNotFoundError(f"Kokoro voices binary not found in {self.model_dir}")
            voices_path = cands_v[0]

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 4
        ort_sess = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        espeak_cfg = EspeakConfig(
            lib_path=espeakng_loader.get_library_path(),
            data_path=espeakng_loader.get_data_path(),
        )
        self.kokoro: Kokoro | None = Kokoro.from_session(
            ort_sess,
            str(voices_path),
            espeak_config=espeak_cfg,
        )
        available = self.kokoro.get_voices()
        if self.voice_name not in available and available:
            prefix = f"{code[0]}f_"
            match = next((v for v in available if v.startswith(prefix)), None)
            self.voice_name = match or available[0]

    def _get_piper_phonemizer(self) -> Any:
        from piper_tts.phonemize_espeak import ESPEAK_DATA_DIR, EspeakPhonemizer

        if self._piper_phonemizer is None:
            self._piper_phonemizer = EspeakPhonemizer(ESPEAK_DATA_DIR)
        return self._piper_phonemizer

    def _phonemize_for_kokoro(self, text: str) -> str:
        """Convert text to Kokoro IPA using pykakasi (ja) or piper EspeakPhonemizer (zh/en).

        Never invokes kokoro_onnx's espeakng_loader DLL path, avoiding ANSI fopen exit(1)
        crashes when the repo or portable folder path contains non-ASCII characters.
        """
        assert self.kokoro is not None
        vocab = self.kokoro.tokenizer.vocab
        if self.lang_code == "ja":
            try:
                phonemizer_obj = self._get_piper_phonemizer()
            except Exception:
                phonemizer_obj = None
            ipa = japanese_to_kokoro_ipa(text, ascii_phonemizer=phonemizer_obj)
            return "".join(ch for ch in ipa if ch in vocab).strip()

        phonemizer_obj = self._get_piper_phonemizer()
        sentences = phonemizer_obj.phonemize(self.espeak_lang, text)
        joined = " ".join("".join(ph_list) for ph_list in sentences if ph_list)
        return "".join(ch for ch in joined if ch in vocab).strip()

    def synthesize(self, text: str, steps: int | None = None) -> TTSResult:
        del steps
        t0 = time.perf_counter()
        prepared = _prepare_tts_text(self.lang_code, text)
        if not prepared or not _PRONOUNCEABLE_ANY_RE.search(prepared):
            with self._lock:
                if self._closed or self.kokoro is None:
                    raise RuntimeError("KokoroOnnxTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros(0, dtype=np.float32),
                sample_rate=self.SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="kokoro_onnx",
            )

        with self._lock:
            if self._closed or self.kokoro is None:
                raise RuntimeError("KokoroOnnxTtsEngine is closed.")
            phonemes = self._phonemize_for_kokoro(prepared)
            if not phonemes:
                audio = np.zeros(0, dtype=np.float32)
                sr = self.SAMPLE_RATE
            else:
                audio, sr = self.kokoro.create(
                    phonemes,
                    voice=self.voice_name,
                    speed=self.speed,
                    lang=self.espeak_lang,
                    is_phonemes=True,
                )

        pcm_24k = _postprocess_to_24k(audio, int(sr))
        duration_s = float(len(pcm_24k)) / float(self.SAMPLE_RATE)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TTSResult(
            pcm_24k=pcm_24k,
            sample_rate=self.SAMPLE_RATE,
            tts_input_text=prepared,
            duration_s=duration_s,
            latency_ms=latency_ms,
            backend="kokoro_onnx",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.kokoro = None
            self._piper_phonemizer = None
        gc.collect()

    def __enter__(self) -> "KokoroOnnxTtsEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class MmsVitsTtsEngine:
    """Zero-VRAM CPU MMS VITS TTS engine for th, ko, and automatic fallback for en/vi/id/ru/my."""

    TARGET_SAMPLE_RATE = TARGET_SAMPLE_RATE

    def __init__(
        self,
        lang_code: str,
        *,
        model_dir: Path | str | None = None,
    ):
        from transformers import AutoTokenizer, VitsModel

        code = (lang_code or "").strip().lower()
        if code not in MMS_VITS_LANGUAGE_MODELS:
            raise ValueError(f"Unsupported MMS VITS language: {lang_code!r}")
        self.lang_code = code
        model_key, repo_id = MMS_VITS_LANGUAGE_MODELS[code]
        expected = ("config.json", "model.safetensors", "vocab.json")
        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else _resolve_multilang_model_dir(model_key, repo_id, expected)
        )
        self._lock = threading.Lock()
        self._closed = False

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
                phonemize=False,
            )
        except TypeError:
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        if getattr(self.tokenizer, "phonemize", False):
            self.tokenizer.phonemize = False
        # Strictly CPU (0 VRAM allocated)
        self.model: VitsModel | None = (
            VitsModel.from_pretrained(str(self.model_dir), local_files_only=True).to("cpu").eval()
        )
        self.valid_chars: set[str] = set(self.tokenizer.get_vocab().keys())
        self.native_sr = int(getattr(self.model.config, "sampling_rate", 16000))

    def _prepare_text(self, text: str) -> str:
        if self.lang_code == "my":
            return normalize_for_mms_tts(text, self.valid_chars)
        prepared = _prepare_tts_text(self.lang_code, text)
        if not prepared:
            return ""
        if self.lang_code == "ko":
            prepared = hangul_to_uroman(prepared)
        # Normalize to NFD when vocab contains decomposed characters, else NFC
        sample_keys = "".join(self.valid_chars)
        has_jamo = any("\u1100" <= ch <= "\u11ff" for ch in sample_keys)
        norm = unicodedata.normalize("NFD", prepared) if has_jamo else unicodedata.normalize("NFC", prepared)
        if not self.valid_chars:
            return norm.strip()
        filtered = "".join(
            ch if (ch in self.valid_chars or ch == " ") else (" " if ch in ",.;:!?\n\t" else "")
            for ch in norm.lower()
        )
        return re.sub(r"\s+", " ", filtered).strip()

    def synthesize(self, text: str, steps: int | None = None) -> TTSResult:
        del steps
        import torch

        t0 = time.perf_counter()
        cleaned = self._prepare_text(text)
        if not cleaned:
            with self._lock:
                if self._closed or self.model is None or self.tokenizer is None:
                    raise RuntimeError("MmsVitsTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros(0, dtype=np.float32),
                sample_rate=self.TARGET_SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="mms",
            )

        with self._lock, torch.inference_mode():
            if self._closed or self.model is None or self.tokenizer is None:
                raise RuntimeError("MmsVitsTtsEngine is closed.")
            inputs = self.tokenizer(cleaned, return_tensors="pt")
            if inputs["input_ids"].numel() == 0:
                wav_native = np.zeros(0, dtype=np.float32)
            else:
                wav_native = self.model(**inputs).waveform[0].detach().cpu().numpy().astype(np.float32)

        pcm_24k = _postprocess_to_24k(wav_native, self.native_sr)
        duration_s = float(len(pcm_24k)) / float(self.TARGET_SAMPLE_RATE)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TTSResult(
            pcm_24k=pcm_24k,
            sample_rate=self.TARGET_SAMPLE_RATE,
            tts_input_text=cleaned,
            duration_s=duration_s,
            latency_ms=latency_ms,
            backend="mms",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.model is not None:
                del self.model
                self.model = None
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
        gc.collect()

    def __enter__(self) -> "MmsVitsTtsEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def create_tts_engine(
    lang_code: str,
    *,
    tier: ModelTier = ModelTier.FLAGSHIP,
    device: str = "cuda",
    steps: int = 16,
    cfg_strength: float = 2.0,
    speed: float = 1.0,
) -> Any:
    """Create the optimal TTS engine for `lang_code` with automatic CPU VITS fallback."""
    code = (lang_code or "").strip().lower()
    if code == "my":
        from .tts import MyanmarTTSEngine

        backend = "f5" if tier != ModelTier.CPU_FALLBACK else "mms"
        return MyanmarTTSEngine(
            backend=backend,
            device=device,
            steps=steps,
            cfg_strength=cfg_strength,
            speed=speed,
        )
    if code in PIPER_LANGUAGE_MODELS:
        try:
            return PiperOnnxTtsEngine(code, speed=speed)
        except Exception:
            if can_use_mms_onnx(code):
                return MmsOnnxTtsEngine(code)
            return MmsVitsTtsEngine(code)
    if code in ("ja", "zh"):
        return KokoroOnnxTtsEngine(code, speed=speed)
    if can_use_mms_onnx(code):
        return MmsOnnxTtsEngine(code)
    if code in MMS_VITS_LANGUAGE_MODELS:
        return MmsVitsTtsEngine(code)
    raise ValueError(f"No TTS backend configured for language: {lang_code!r}")


class MultilingualTTSEngine:
    """Unified multilingual TTS wrapper delegating to Piper/Kokoro/MMS/F5 by language code."""

    SAMPLE_RATE = TARGET_SAMPLE_RATE

    def __init__(
        self,
        lang_code: str,
        *,
        tier: ModelTier = ModelTier.FLAGSHIP,
        device: str = "cuda",
        steps: int = 16,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        impl: Any | None = None,
    ):
        self.lang_code = (lang_code or "").strip().lower()
        self._impl = (
            impl
            if impl is not None
            else create_tts_engine(
                self.lang_code,
                tier=tier,
                device=device,
                steps=steps,
                cfg_strength=cfg_strength,
                speed=speed,
            )
        )
        self.backend = getattr(self._impl, "backend", type(self._impl).__name__)

    def synthesize(self, text: str, steps: int | None = None) -> TTSResult:
        return self._impl.synthesize(text, steps=steps)

    def close(self) -> None:
        if self._impl is not None:
            self._impl.close()

    def __enter__(self) -> "MultilingualTTSEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
