"""Asymmetric bidirectional Chinese <-> Myanmar translator using NLLB-200-1.3B CT2 INT8."""

from __future__ import annotations

import gc
import re
import threading
import time
import unicodedata
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..audio.devices import clear_torch_cache_if_loaded, has_gpu_accelerator
from ..core.config import get_app_root
from ..core.model_paths import resolve_model_path
from ..core.portable import get_models_dir, is_strict_portable_mode
from ..core.types import GlossaryDirection, make_glossary_direction
from ..text.burmese_numbers import merge_burmese_syllables, split_burmese_clauses
from ..text.glossary import GlossaryEntry, GlossaryStore, strip_residual_anchors
from .llama_runtime import ManagedLlamaServer, resolve_llama_server_path

# Language mappings for Hy-MT2 (33+ languages) and NLLB-200 (Flores-200 codes)
_HY_MT2_LANG_NAMES: dict[str, tuple[str, str]] = {
    "zh": ("中文", "Chinese"),
    "zh-tw": ("繁体中文", "Traditional Chinese"),
    "yue": ("粤语", "Cantonese"),
    "my": ("缅甸语", "Burmese"),
    "en": ("英语", "English"),
    "th": ("泰语", "Thai"),
    "vi": ("越南语", "Vietnamese"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
    "id": ("印尼语", "Indonesian"),
    "ru": ("俄语", "Russian"),
    "fr": ("法语", "French"),
    "de": ("德语", "German"),
    "es": ("西班牙语", "Spanish"),
    "pt": ("葡萄牙语", "Portuguese"),
    "it": ("意大利语", "Italian"),
    "ar": ("阿拉伯语", "Arabic"),
    "tr": ("土耳其语", "Turkish"),
    "hi": ("印地语", "Hindi"),
    "ms": ("马来语", "Malay"),
    "tl": ("菲律宾语", "Filipino"),
    "fil": ("菲律宾语", "Filipino"),
    "pl": ("波兰语", "Polish"),
    "nl": ("荷兰语", "Dutch"),
    "uk": ("乌克兰语", "Ukrainian"),
    "cs": ("捷克语", "Czech"),
    "km": ("高棉语", "Khmer"),
    "lo": ("老挝语", "Lao"),
    "bn": ("孟加拉语", "Bengali"),
    "ta": ("泰米尔语", "Tamil"),
    "ur": ("乌尔都语", "Urdu"),
    "fa": ("波斯语", "Persian"),
    "el": ("希腊语", "Greek"),
    "he": ("希伯来语", "Hebrew"),
    "hu": ("匈牙利语", "Hungarian"),
    "ro": ("罗马尼亚语", "Romanian"),
    "sv": ("瑞典语", "Swedish"),
    "fi": ("芬兰语", "Finnish"),
    "da": ("丹麦语", "Danish"),
    "nb": ("挪威语", "Norwegian"),
    "no": ("挪威语", "Norwegian"),
    "sk": ("斯洛伐克语", "Slovak"),
    "bg": ("保加利亚语", "Bulgarian"),
    "hr": ("克罗地亚语", "Croatian"),
    "sr": ("塞尔维亚语", "Serbian"),
    "ca": ("加泰罗尼亚语", "Catalan"),
    "ne": ("尼泊尔语", "Nepali"),
    "sw": ("斯瓦西里语", "Swahili"),
    "mr": ("马拉地语", "Marathi"),
    "te": ("泰卢固语", "Telugu"),
    "gu": ("古吉拉特语", "Gujarati"),
    "kn": ("卡纳达语", "Kannada"),
    "kk": ("西里尔哈萨克语", "Cyrillic Kazakh"),
    "mn": ("蒙古语", "Mongolian"),
    "ml": ("马拉雅拉姆语", "Malayalam"),
    "pa": ("旁遮普语", "Punjabi"),
    "af": ("南非荷兰语", "Afrikaans"),
    "is": ("冰岛语", "Icelandic"),
    "eu": ("巴斯克语", "Basque"),
    "cy": ("威尔士语", "Welsh"),
    "lb": ("卢森堡语", "Luxembourgish"),
    "sl": ("斯洛文尼亚语", "Slovenian"),
    "sq": ("阿尔巴尼亚语", "Albanian"),
    "lt": ("立陶宛语", "Lithuanian"),
    "lv": ("拉脱维亚语", "Latvian"),
    "et": ("爱沙尼亚语", "Estonian"),
    "ka": ("格鲁吉亚语", "Georgian"),
    "hy": ("亚美尼亚语", "Armenian"),
    "ku": ("库尔德语", "Kurmanji Kurdish"),
    "tt": ("鞑靼语", "Tatar"),
    "si": ("僧伽罗语", "Sinhala"),
    "as": ("阿萨姆语", "Assamese"),
    "or": ("奥里亚语", "Odia"),
}

_NLLB_LANG_CODES: dict[str, str] = {
    "zh": "zho_Hans",
    "zh-tw": "zho_Hant",
    "yue": "yue_Hant",
    "my": "mya_Mymr",
    "en": "eng_Latn",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "id": "ind_Latn",
    "ru": "rus_Cyrl",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "pt": "por_Latn",
    "it": "ita_Latn",
    "ar": "arb_Arab",
    "tr": "tur_Latn",
    "hi": "hin_Deva",
    "ms": "zsm_Latn",
    "tl": "tgl_Latn",
    "fil": "tgl_Latn",
    "pl": "pol_Latn",
    "nl": "nld_Latn",
    "uk": "ukr_Cyrl",
    "cs": "ces_Latn",
    "km": "khm_Khmr",
    "lo": "lao_Laoo",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "ur": "urd_Arab",
    "fa": "pes_Arab",
    "el": "ell_Grek",
    "he": "heb_Hebr",
    "hu": "hun_Latn",
    "ro": "ron_Latn",
    "sv": "swe_Latn",
    "fi": "fin_Latn",
    "da": "dan_Latn",
    "nb": "nob_Latn",
    "no": "nob_Latn",
    "sk": "slk_Latn",
    "bg": "bul_Cyrl",
    "hr": "hrv_Latn",
    "sr": "srp_Cyrl",
    "ca": "cat_Latn",
    "ne": "npi_Deva",
    "sw": "swh_Latn",
    "af": "afr_Latn",
    "is": "isl_Latn",
    "eu": "eus_Latn",
    "cy": "cym_Latn",
    "lb": "ltz_Latn",
    "sl": "slv_Latn",
    "sq": "als_Latn",
    "lt": "lit_Latn",
    "lv": "lvs_Latn",
    "et": "est_Latn",
    "kk": "kaz_Cyrl",
    "ka": "kat_Geor",
    "hy": "hye_Armn",
    "ku": "kmr_Latn",
    "tt": "tat_Cyrl",
    "gu": "guj_Gujr",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "si": "sin_Sinh",
    "as": "asm_Beng",
    "or": "ory_Orya",
}

_HY_MT2_MODEL_FILENAMES: dict[str, str] = {
    "hy_mt3_7b_iq3_gguf": "Hy-MT3-7B-IQ3_XXS.gguf",
    "hy_mt3_1_8b_gguf": "Hy-MT3-1.8B-Q8_0.gguf",
    "hy_mt2_7b_iq3_gguf": "Hy-MT2-7B-UD-IQ3_XXS.gguf",
    "hy_mt2_1_8b_gguf": "Hy-MT2-1.8B-Q4_K_M.gguf",
}


def _resolve_hy_mt2_lang_names(lang_code: str, mt_rules: Any = None) -> tuple[str, str]:
    """Resolve (Chinese name, English name) for Hy-MT3 prompts strictly for `lang_code` (never bleeding another language's rules)."""
    code = (lang_code or "").strip().lower()
    if code in _HY_MT2_LANG_NAMES:
        tbl_zh, tbl_en = _HY_MT2_LANG_NAMES[code]
        if mt_rules is not None:
            zh_n = getattr(mt_rules, "hy_mt2_lang_zh", None)
            en_n = getattr(mt_rules, "hy_mt2_lang_name", None)
            # Only accept mt_rules override when it actually belongs to `code` (prevents src_pack rules overriding tgt_lang!)
            if zh_n and en_n and (
                str(en_n).strip().lower() == tbl_en.lower()
                or str(zh_n).strip() == tbl_zh
                or (code == "kk" and "kazakh" in str(en_n).lower())
            ):
                return str(zh_n), str(en_n)
        return tbl_zh, tbl_en
    try:
        from ..languages.registry import get_language_profile

        prof = get_language_profile(code)
        return prof.name_zh, prof.hy_mt2_name
    except Exception:
        pass
    if mt_rules is not None:
        zh_n = getattr(mt_rules, "hy_mt2_lang_zh", None)
        en_n = getattr(mt_rules, "hy_mt2_lang_name", None)
        if zh_n and en_n:
            return str(zh_n), str(en_n)
    raise ValueError(f"Unsupported Hy-MT2 language: {lang_code!r}")


def _resolve_hymt2_gguf_path(
    *,
    model_path: Path | str | None = None,
    model_dir: Path | str | None = None,
    model_key: str | None = None,
) -> tuple[Path, Path]:
    """Resolve (model_dir, gguf_file) for Hy-MT3 (7B-IQ3_XXS / 1.8B-Q8_0) or legacy Hy-MT2 GGUF."""
    if model_path is not None:
        p = Path(model_path)
        if p.is_file():
            return p.parent, p
        if p.is_dir():
            model_dir = p
        else:
            raise FileNotFoundError(f"Hy-MT GGUF model file not found: {p}")

    default_order = (
        "Hy-MT3-7B-IQ3_XXS.gguf",
        "Hy-MT3-1.8B-Q8_0.gguf",
        "Hy-MT2-7B-UD-IQ3_XXS.gguf",
        "Hy-MT2-1.8B-Q4_K_M.gguf",
    )
    preferred_names = default_order
    if model_key and model_key in _HY_MT2_MODEL_FILENAMES:
        preferred_names = (_HY_MT2_MODEL_FILENAMES[model_key], *default_order)

    if model_dir is not None:
        d = Path(model_dir)
        if d.is_file():
            return d.parent, d
        for fname in preferred_names:
            cand = d / fname
            if cand.is_file():
                return d, cand
        ggufs = sorted(d.glob("*.gguf"))
        if ggufs:
            return d, ggufs[0]
        return d, d / preferred_names[0]

    key = (model_key or "hy_mt3_7b_iq3_gguf").strip()
    try:
        resolved_dir = resolve_model_path(key)
        if resolved_dir.is_file():
            return resolved_dir.parent, resolved_dir
        for fname in preferred_names:
            cand = resolved_dir / fname
            if cand.is_file():
                return resolved_dir, cand
        ggufs = sorted(resolved_dir.glob("*.gguf"))
        if ggufs:
            return resolved_dir, ggufs[0]
        return resolved_dir, resolved_dir / preferred_names[0]
    except Exception:
        expected_fname = _HY_MT2_MODEL_FILENAMES.get(key)
        if expected_fname:
            port_cand = get_models_dir() / key / expected_fname
            if port_cand.is_file():
                return port_cand.parent, port_cand
            if not is_strict_portable_mode():
                dev_candidates: list[Path] = [
                    get_app_root() / "cache" / "v041_lab_models" / expected_fname,
                ]
                if key == "hy_mt3_7b_iq3_gguf":
                    dev_candidates.append(get_models_dir() / "hy_mt3_7b" / expected_fname)
                elif key == "hy_mt3_1_8b_gguf":
                    dev_candidates.append(get_models_dir() / "hy_mt3_1_8b" / expected_fname)
                for cand in dev_candidates:
                    if cand.is_file():
                        return cand.parent, cand
        raise

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PREAMBLE_THEN_LABEL_RE = re.compile(
    r"^[^\n]{0,120}(?:综合两个候选|纠正语音识别错误|翻译成简体中文|翻译为简体中文)[^\n]*\r?\n\s*",
    re.IGNORECASE,
)
_LABEL_LEAK_RE = re.compile(
    r"^(?:"
    r"(?:综合两个候选[^：\n]{0,40})?"
    r"(?:(?:最终|正确|准确|自然|准确[、,，]?自然|原话准确[、,，]?自然|参考|翻译后)(?:的)?)?"
    r"(?:简体中文|繁体中文|中文|缅甸语|缅语|英语|英文)?"
    r"(?:译文|翻译结果|翻译)(?:为|如下)?"
    r"|识别\s*[AB12]"
    r"|候选\s*[AB12]"
    r"|语境识别|声学识别"
    r"|(?:Final|Corrected|Accurate|Natural)?\s*(?:Simplified\s+Chinese\s+)?Translation"
    r"|Transcript\s*[AB12]"
    r")\s*[：:]\s*",
    re.IGNORECASE,
)
_SECOND_CANDIDATE_LINE_RE = re.compile(
    r"\r?\n\s*(?:识别\s*[AB12]|候选\s*[AB12]|语境识别|声学识别|Transcript\s*[AB12])\s*[：:].*$",
    re.DOTALL | re.IGNORECASE,
)

_MUTATED_ANCHOR_RE = re.compile(r"\s*XTER[\s_-]*M[\s_-]*\d*X?\s*", re.IGNORECASE)
_ZH_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])")
_ZH_FILLER_DEHUA_RE = re.compile(r"(这个|那个|这样|这里|这方面|这边|那边)的话[，,\s]*")
_ZH_COLLOQUIAL_XING_RE = re.compile(r"(^|[。！？!?\s])行([，,。！？!?]|$)")
_ZH_SHORT_MEITINGQING_RE = re.compile(r"^没听清([？?]?)$")


def normalize_colloquial_zh(text: str, protected_terms: set[str] | None = None) -> str:
    """Normalize high-frequency colloquial Chinese traps before NLLB zho_Hans -> eng_Latn pivot.

    Avoids well-known NLLB literal misreadings such as:
      - '这个的话' -> 'The word'
      - '行，那先这样了' -> 'The line, that's it'
      - '没听清？' -> accusatory 'Don't you understand me?'
      - '纯本地' -> 'purely regional'
      - '缅文' -> 'Myanmar (country)' instead of 'Burmese text'
    """
    s = (text or "").strip()
    if not s:
        return ""
    protected = protected_terms or set()
    s = _ZH_FILLER_DEHUA_RE.sub(r"\1", s)
    s = _ZH_COLLOQUIAL_XING_RE.sub(r"\1好的\2", s)
    s = _ZH_SHORT_MEITINGQING_RE.sub("你没有听清楚吗？", s)
    if "纯本地" not in protected:
        s = s.replace("纯本地", "完全本地运行")
    if "缅文" not in protected:
        s = s.replace("缅文", "缅甸语文字")
    return s


def split_zh_sentences(text: str) -> list[str]:
    """Split multi-sentence Chinese utterances on terminal punctuation to prevent NLLB truncation."""
    s = (text or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in _ZH_SENTENCE_SPLIT_RE.split(s) if p.strip()]
    return parts or [s]


def _sanitize_anchors(text: str) -> str:
    cleaned = strip_residual_anchors(text)
    if _MUTATED_ANCHOR_RE.search(cleaned):
        cleaned = _MUTATED_ANCHOR_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\s+([၊။,.!?])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _anchors_intact(text: str, anchor_map: dict[str, GlossaryEntry], glossary: GlossaryStore) -> bool:
    if not glossary.verify_anchors(text, anchor_map):
        return False
    # Also ensure no mutated partial anchor like "XTER M1X" or "XTER-M4X" appeared
    stripped_valid = text
    for token in anchor_map:
        stripped_valid = stripped_valid.replace(token, "")
    return not bool(_MUTATED_ANCHOR_RE.search(stripped_valid))


def _restore_en_pivot_display(en_text: str, anchor_map: dict[str, GlossaryEntry]) -> str:
    out = en_text
    for token, entry in anchor_map.items():
        label = entry.note.strip() or entry.src_term
        out = out.replace(token, f" {label} ")
    return _sanitize_anchors(out)


@dataclass(slots=True)
class ZhToMyResult:
    """Result of Direction A asymmetric translation (zho_Hans -> eng_Latn -> mya_Mymr)."""

    src_zh: str
    en_pivot: str
    tgt_my: str
    glossary_hits: list[str] = field(default_factory=list)
    used_anchor_fallback: bool = False
    latency_ms: float = 0.0


@dataclass(slots=True)
class MyToZhResult:
    """Result of Direction B direct translation (mya_Mymr -> zho_Hans)."""

    src_my_raw: str
    src_my_merged: str
    tgt_zh: str
    glossary_hits: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass(slots=True)
class TranslationResult:
    """Generic multilingual translation result for any (src_lang -> tgt_lang) pair."""

    src_lang: str
    tgt_lang: str
    src_text: str
    tgt_text: str
    en_pivot: str = ""
    glossary_hits: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


class AsymmetricTranslator:
    """Thread-safe bidirectional NLLB-200-1.3B CT2 INT8 translator with glossary protection."""

    def __init__(
        self,
        device: str = "cuda",
        model_dir: Path | str | None = None,
        tokenizer_dir: Path | str | None = None,
    ):
        import ctranslate2
        from transformers import AutoTokenizer

        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and has_gpu_accelerator()) else "cpu"
        self.compute_type = "int8_float16" if self.device == "cuda" else "int8"

        self.model_dir = (
            Path(model_dir) if model_dir is not None else resolve_model_path("nllb_200_1_3b_ct2_int8")
        )
        self.tokenizer_dir = (
            Path(tokenizer_dir) if tokenizer_dir is not None else resolve_model_path("nllb_200_tokenizer")
        )

        self._tok_lock = threading.Lock()
        self._closed = False

        self.translator: ctranslate2.Translator | None = ctranslate2.Translator(
            str(self.model_dir),
            device=self.device,
            compute_type=self.compute_type,
            inter_threads=2,
            intra_threads=8 if self.device == "cpu" else 4,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.tokenizer_dir),
            local_files_only=True,
        )

    def _hop(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        beam_size: int = 2,
        no_repeat_ngram_size: int = 3,
        max_decoding_length: int = 256,
    ) -> str:
        clean = (text or "").strip()
        with self._tok_lock:
            if self._closed or self.translator is None or self.tokenizer is None:
                raise RuntimeError("AsymmetricTranslator is closed.")
            if not clean:
                return ""
            translator = self.translator
            self.tokenizer.src_lang = src_lang
            enc_tokens = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(clean))

        results = translator.translate_batch(
            [enc_tokens],
            target_prefix=[[tgt_lang]],
            beam_size=max(1, int(beam_size)),
            max_decoding_length=max_decoding_length,
            no_repeat_ngram_size=max(0, int(no_repeat_ngram_size)),
        )
        out_tokens = results[0].hypotheses[0]
        if out_tokens and out_tokens[0] == tgt_lang:
            out_tokens = out_tokens[1:]

        with self._tok_lock:
            if self._closed or self.tokenizer is None:
                raise RuntimeError("AsymmetricTranslator is closed.")
            decoded = self.tokenizer.decode(
                self.tokenizer.convert_tokens_to_ids(out_tokens),
                skip_special_tokens=True,
            )
        return decoded.strip()

    def _protect_en_pivot_terms(
        self,
        en_text: str,
        glossary: GlossaryStore,
    ) -> tuple[str, dict[str, GlossaryEntry]]:
        """Protect enabled en->my terms inside en_pivot using boundary-safe longest-first matching."""
        if not en_text:
            return "", {}
        rules = sorted(
            glossary.list_entries(GlossaryDirection.EN_TO_MY, enabled_only=True),
            key=lambda e: len(e.src_term),
            reverse=True,
        )
        if not rules:
            return en_text, {}

        matches: list[tuple[int, int, GlossaryEntry]] = []
        occupied = [False] * len(en_text)
        for rule in rules:
            src = rule.src_term
            is_ascii = all(ord(c) < 128 for c in src)
            if is_ascii:
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(src)}(?![A-Za-z0-9_])", re.IGNORECASE)
            else:
                pat = re.compile(re.escape(src))
            for m in pat.finditer(en_text):
                start, end = m.span()
                if not any(occupied[start:end]):
                    for pos in range(start, end):
                        occupied[pos] = True
                    matches.append((start, end, rule))

        if not matches:
            return en_text, {}

        matches.sort(key=lambda item: item[0])
        out_parts: list[str] = []
        anchor_map: dict[str, GlossaryEntry] = {}
        cursor = 0
        for idx, (start, end, rule) in enumerate(matches):
            if start > cursor:
                out_parts.append(en_text[cursor:start])
            token = f"XTERM{idx}X"
            anchor_map[token] = rule
            out_parts.append(f" {token} ")
            cursor = end
        if cursor < len(en_text):
            out_parts.append(en_text[cursor:])

        masked = re.sub(r"\s+", " ", "".join(out_parts)).strip()
        return masked, anchor_map

    def _translate_single_zh_to_my(
        self,
        zh_src: str,
        glossary: GlossaryStore | None,
        zh_en_beam: int,
        en_my_beam: int,
    ) -> tuple[str, str, list[str], bool]:
        """Translate a single Chinese sentence via zh -> en (high beam) -> my with glossary protection."""
        if glossary is None:
            en_pivot = self._hop(zh_src, "zho_Hans", "eng_Latn", beam_size=zh_en_beam, no_repeat_ngram_size=3)
            my_out = self._hop(en_pivot, "eng_Latn", "mya_Mymr", beam_size=en_my_beam, no_repeat_ngram_size=3)
            return _sanitize_anchors(en_pivot), _sanitize_anchors(my_out), [], False

        masked_zh, zh_anchor_map = glossary.protect_zh_terms(zh_src)
        used_fallback = False

        if zh_anchor_map:
            # XTERM{i}X splits into 5 SentencePiece tokens sharing ['▁X', 'TER', 'M'].
            # Using n-gram block >= 6 prevents NLLB from mutating the 2nd+ anchor in multi-term inputs.
            nr = 6 if len(zh_anchor_map) > 1 else 4
            en_masked = self._hop(masked_zh, "zho_Hans", "eng_Latn", beam_size=zh_en_beam, no_repeat_ngram_size=nr)
            if _anchors_intact(en_masked, zh_anchor_map, glossary):
                my_masked = self._hop(
                    en_masked,
                    "eng_Latn",
                    "mya_Mymr",
                    beam_size=en_my_beam,
                    no_repeat_ngram_size=nr,
                )
                if _anchors_intact(my_masked, zh_anchor_map, glossary):
                    my_restored, zh_hits, ok = glossary.apply_protected_terms(my_masked, zh_anchor_map)
                    if ok:
                        my_final, en_hits = glossary.apply_boundary_replacements(
                            my_restored, GlossaryDirection.EN_TO_MY
                        )
                        combined_hits = list(dict.fromkeys([*zh_hits, *en_hits]))
                        en_display = _restore_en_pivot_display(en_masked, zh_anchor_map)
                        return en_display, _sanitize_anchors(my_final), combined_hits, False
            used_fallback = True

        # Unmasked zh -> en -> my path (primary when no zh->my term matched, or automatic fallback)
        en_pivot = self._hop(zh_src, "zho_Hans", "eng_Latn", beam_size=zh_en_beam, no_repeat_ngram_size=3)

        # If en_pivot contains en->my glossary terms (e.g. customs clearance / Yangon),
        # protect them across eng_Latn -> mya_Mymr and also apply boundary replacement fallback.
        en_masked2, en_anchor_map = self._protect_en_pivot_terms(en_pivot, glossary)
        if en_anchor_map:
            nr2 = 6 if len(en_anchor_map) > 1 else 4
            my_masked2 = self._hop(en_masked2, "eng_Latn", "mya_Mymr", beam_size=en_my_beam, no_repeat_ngram_size=nr2)
            if _anchors_intact(my_masked2, en_anchor_map, glossary):
                my_restored2, en_anchor_hits, ok2 = glossary.apply_protected_terms(my_masked2, en_anchor_map)
                if ok2:
                    my_final2, en_boundary_hits = glossary.apply_boundary_replacements(
                        my_restored2, GlossaryDirection.EN_TO_MY
                    )
                    combined_hits2 = list(dict.fromkeys([*en_anchor_hits, *en_boundary_hits]))
                    return _sanitize_anchors(en_pivot), _sanitize_anchors(my_final2), combined_hits2, used_fallback

        my_raw = self._hop(en_pivot, "eng_Latn", "mya_Mymr", beam_size=en_my_beam, no_repeat_ngram_size=3)
        my_final, en_hits = glossary.apply_boundary_replacements(my_raw, GlossaryDirection.EN_TO_MY)
        return _sanitize_anchors(en_pivot), _sanitize_anchors(my_final), en_hits, used_fallback

    def translate_zh_to_my(
        self,
        zh_text: str,
        glossary: GlossaryStore | None = None,
        beam_size: int = 2,
    ) -> ZhToMyResult:
        """Translate Simplified Chinese -> English pivot -> Myanmar with sentence splitting & glossary."""
        t0 = time.perf_counter()
        zh_src = (zh_text or "").strip()
        if not zh_src:
            return ZhToMyResult(src_zh="", en_pivot="", tgt_my="", latency_ms=0.0)

        protected_terms: set[str] = set()
        if glossary is not None:
            protected_terms = {
                e.src_term for e in glossary.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True)
            }

        zh_norm = normalize_colloquial_zh(zh_src, protected_terms=protected_terms)
        sentences = split_zh_sentences(zh_norm)

        # Hop 1 (zho_Hans -> eng_Latn) uses beam >= 4 to suppress colloquial Chinese hallucinations.
        zh_en_beam = max(4, int(beam_size))
        en_my_beam = max(1, int(beam_size))

        en_parts: list[str] = []
        my_parts: list[str] = []
        all_hits: list[str] = []
        any_fallback = False

        for sent in sentences:
            en_p, my_p, hits, fb = self._translate_single_zh_to_my(
                sent, glossary=glossary, zh_en_beam=zh_en_beam, en_my_beam=en_my_beam
            )
            if en_p:
                en_parts.append(en_p)
            if my_p:
                my_parts.append(my_p)
            all_hits.extend(hits)
            any_fallback = any_fallback or fb

        return ZhToMyResult(
            src_zh=zh_src,
            en_pivot=" ".join(en_parts).strip(),
            tgt_my=" ".join(my_parts).strip(),
            glossary_hits=list(dict.fromkeys(all_hits)),
            used_anchor_fallback=any_fallback,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def translate_my_to_zh(
        self,
        my_text: str,
        glossary: GlossaryStore | None = None,
        beam_size: int = 2,
    ) -> MyToZhResult:
        """Translate Myanmar speech/text to Simplified Chinese with ASR-fix & SOV-safe clause splitting."""
        t0 = time.perf_counter()
        raw = (my_text or "").strip()
        if not raw:
            return MyToZhResult(src_my_raw="", src_my_merged="", tgt_zh="", latency_ms=0.0)

        asr_fix_hits: list[str] = []
        working_my = raw
        if glossary is not None:
            working_my, asr_fix_hits = glossary.apply_myanmar_asr_corrections(working_my)

        merged = merge_burmese_syllables(working_my)
        if not merged:
            return MyToZhResult(src_my_raw=raw, src_my_merged="", tgt_zh="", latency_ms=0.0)

        clauses = split_burmese_clauses(working_my)
        if not clauses:
            clauses = [merged]

        zh_parts: list[str] = []
        for clause in clauses:
            part = self._hop(clause, "mya_Mymr", "zho_Hans", beam_size=beam_size, no_repeat_ngram_size=3)
            if part:
                zh_parts.append(part)
        zh_out = " ".join(zh_parts).strip()

        my_zh_hits: list[str] = []
        if glossary is not None:
            zh_out, my_zh_hits = glossary.apply_boundary_replacements(zh_out, GlossaryDirection.MY_TO_ZH)

        combined_hits = list(dict.fromkeys([*asr_fix_hits, *my_zh_hits]))
        return MyToZhResult(
            src_my_raw=raw,
            src_my_merged=merged,
            tgt_zh=zh_out,
            glossary_hits=combined_hits,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def back_translate_my_to_zh(
        self,
        my_text: str,
        beam_size: int = 2,
        glossary: GlossaryStore | None = None,
    ) -> str:
        """Accurate Myanmar -> Chinese back-translation preview for Direction A verification."""
        del glossary
        clean = _sanitize_anchors(my_text)
        merged = merge_burmese_syllables(clean)
        if not merged:
            return ""
        clauses = split_burmese_clauses(merged) or [merged]
        eff_beam = max(2, int(beam_size))
        parts: list[str] = []
        for clause in clauses:
            zh_part = self._hop(clause, "mya_Mymr", "zho_Hans", beam_size=eff_beam, no_repeat_ngram_size=3)
            if zh_part:
                parts.append(zh_part)
        return " ".join(parts).strip()

    def translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        glossary: GlossaryStore | None = None,
        beam_size: int = 2,
    ) -> TranslationResult:
        """Generic multilingual translation via NLLB-200 CT2 INT8."""
        t0 = time.perf_counter()
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        clean = (text or "").strip()
        if not clean:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text="", tgt_text="", latency_ms=0.0)

        if src == "zh" and tgt == "my":
            res = self.translate_zh_to_my(clean, glossary=glossary, beam_size=beam_size)
            return TranslationResult(
                src_lang="zh",
                tgt_lang="my",
                src_text=res.src_zh,
                tgt_text=res.tgt_my,
                en_pivot=res.en_pivot,
                glossary_hits=list(res.glossary_hits),
                latency_ms=res.latency_ms,
            )
        if src == "my" and tgt == "zh":
            res_b = self.translate_my_to_zh(clean, glossary=glossary, beam_size=beam_size)
            return TranslationResult(
                src_lang="my",
                tgt_lang="zh",
                src_text=res_b.src_my_merged,
                tgt_text=res_b.tgt_zh,
                glossary_hits=list(res_b.glossary_hits),
                latency_ms=res_b.latency_ms,
            )
        if src == tgt:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text=clean, tgt_text=clean, latency_ms=0.0)

        src_nllb = _NLLB_LANG_CODES.get(src)
        tgt_nllb = _NLLB_LANG_CODES.get(tgt)
        if not src_nllb or not tgt_nllb:
            raise ValueError(f"Unsupported NLLB language pair: {src!r} -> {tgt!r}")

        working = clean
        hits: list[str] = []
        if src == "my":
            if glossary is not None:
                working, asr_hits = glossary.apply_myanmar_asr_corrections(working)
                hits.extend(asr_hits)
            working = merge_burmese_syllables(working)
        elif src == "zh":
            protected = (
                {e.src_term for e in glossary.list_entries(make_glossary_direction(src, tgt), enabled_only=True)}
                if glossary is not None
                else set()
            )
            working = normalize_colloquial_zh(working, protected_terms=protected)

        direction = make_glossary_direction(src, tgt)
        out_text = ""
        if glossary is not None:
            masked, anchor_map = glossary.protect_terms(working, direction)
            if anchor_map:
                nr = 6 if len(anchor_map) > 1 else 4
                masked_out = self._hop(masked, src_nllb, tgt_nllb, beam_size=beam_size, no_repeat_ngram_size=nr)
                if _anchors_intact(masked_out, anchor_map, glossary):
                    restored, anchor_hits, ok = glossary.apply_protected_terms(masked_out, anchor_map)
                    if ok:
                        out_text = _sanitize_anchors(restored)
                        hits.extend(anchor_hits)

        if not out_text:
            raw_out = self._hop(working, src_nllb, tgt_nllb, beam_size=beam_size, no_repeat_ngram_size=3)
            out_text = _sanitize_anchors(raw_out)
            if glossary is not None:
                out_text, b_hits = glossary.apply_boundary_replacements(out_text, direction)
                hits.extend(b_hits)

        return TranslationResult(
            src_lang=src,
            tgt_lang=tgt,
            src_text=working,
            tgt_text=out_text,
            glossary_hits=list(dict.fromkeys(hits)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def back_translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        beam_size: int = 2,
        glossary: GlossaryStore | None = None,
    ) -> str:
        """Back-translate remote output text into target language (always caller's local_lang)."""
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        if src == "my" and tgt == "zh":
            return self.back_translate_my_to_zh(text, beam_size=beam_size, glossary=glossary)
        clean = _sanitize_anchors(text)
        if not clean:
            return ""
        res = self.translate(clean, src_lang=src, tgt_lang=tgt, glossary=glossary, beam_size=max(2, int(beam_size)))
        return res.tgt_text

    def close(self) -> None:
        with self._tok_lock:
            if self._closed:
                return
            self._closed = True
            if self.translator is not None:
                del self.translator
                self.translator = None
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
        gc.collect()
        clear_torch_cache_if_loaded()

    def __enter__(self) -> "AsymmetricTranslator":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def _clean_hymt_general(text: str, tgt_lang: str) -> str:
    """Clean thinking tags, label/preamble leaks, wrapping quotes, and script-specific artifacts from Hy-MT output."""
    s = _THINK_TAG_RE.sub("", text or "").strip()
    s = _SECOND_CANDIDATE_LINE_RE.sub("", s).strip()
    s = _PREAMBLE_THEN_LABEL_RE.sub("", s).strip()
    for _ in range(2):
        stripped = _LABEL_LEAK_RE.sub("", s).strip()
        if stripped == s:
            break
        s = stripped
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "“" and s[-1] == "”")):
        s = s[1:-1].strip()
    if tgt_lang == "my":
        return _clean_hymt_burmese(s)
    return re.sub(r"[ \t]+", " ", s).strip()


def _clean_hymt_burmese(text: str) -> str:
    """Clean stray full-width CJK punctuation or wrapping quotes from LLM Burmese output."""
    s = (text or "").strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "“" and s[-1] == "”")):
        s = s[1:-1].strip()
    # Replace full-width Chinese punctuation with clean Burmese equivalents for smooth TTS
    s = s.replace("？", "?").replace("！", "။").replace("。", "။").replace("，", "၊ ")
    return re.sub(r"\s+", " ", s).strip()


def _normalize_digits_ascii(text: str) -> str:
    """Convert Unicode decimal digits (e.g. Burmese/Arabic-Indic/fullwidth) to ASCII 0-9 for comparison."""
    out: list[str] = []
    for ch in text or "":
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except Exception:
                pass
        out.append(ch)
    return "".join(out)


def check_refinement_completeness(
    pass1_texts: list[str],
    refined_text: str,
    glossary_terms: list[str] | None = None,
) -> tuple[bool, str]:
    """Zero-VRAM completeness guard for Pass-2 context refinement.

    Rejects refined output if:
      1. Empty/whitespace;
      2. Total character ratio < 65% of concatenated Pass-1 (when sum_len >= 16);
      3. Any digit sequence present across Pass-1 is dropped;
      4. Any matched glossary target term is dropped.
    """
    refined = (refined_text or "").strip()
    if not refined:
        return False, "empty_output"

    p1_parts = [(t or "").strip() for t in (pass1_texts or []) if (t or "").strip()]
    p1_joined = "".join(p1_parts)
    if len(p1_joined) >= 16:
        ratio = len(refined) / float(len(p1_joined))
        if ratio < 0.65:
            return False, f"length_ratio_too_low:{ratio:.2f}"

    # Digit preservation check across normalized ASCII digits
    p1_digits = set(re.findall(r"\d+", _normalize_digits_ascii(p1_joined)))
    if p1_digits:
        ref_digits = set(re.findall(r"\d+", _normalize_digits_ascii(refined)))
        missing_digits = sorted(p1_digits - ref_digits)
        if missing_digits:
            return False, f"dropped_digits:{','.join(missing_digits)}"

    # Glossary target-term preservation check
    if glossary_terms:
        ref_lower = refined.lower()
        for term in glossary_terms:
            clean_term = (term or "").strip()
            if not clean_term:
                continue
            if all(ord(c) < 128 for c in clean_term):
                if clean_term.lower() not in ref_lower:
                    return False, f"dropped_glossary_term:{clean_term}"
            else:
                if clean_term not in refined:
                    return False, f"dropped_glossary_term:{clean_term}"

    return True, "ok"


def _is_context_overflow_error(exc: Exception) -> bool:
    """Return True when llama-server rejects an oversized prompt with HTTP 400 / context overflow."""
    if isinstance(exc, urllib.error.HTTPError) and int(getattr(exc, "code", 0) or 0) == 400:
        return True
    msg = str(exc).lower()
    if "http error 400" in msg or "400 bad request" in msg:
        return True
    return any(
        tok in msg
        for tok in ("exceeds the available context", "context size", "n_ctx", "prompt is too long")
    )


_MIDPOINT_PUNCT = frozenset("。！？!?.\n;；，,、၊။\u0589\u0964\u0965\u037e")
_UNSPACED_LANGS = frozenset({"my", "ja", "zh", "zh-cn", "zh-tw", "yue", "th", "km", "lo"})


def _split_text_midpoint_safe(text: str, lang: str) -> tuple[str, str]:
    """Split an overly long text near its midpoint on a natural punctuation/space boundary."""
    s = (text or "").strip()
    n = len(s)
    if n < 2:
        return s, ""
    mid = n // 2
    lo = max(1, int(n * 0.30))
    hi = min(n - 1, int(n * 0.70))

    # 1. Nearest punctuation boundary within [30%, 70%]
    best_idx = -1
    best_dist = n
    for idx in range(lo, hi):
        if s[idx] in _MIDPOINT_PUNCT:
            dist = abs(idx - mid)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx + 1
    if best_idx > 0 and best_idx < n:
        left, right = s[:best_idx].strip(), s[best_idx:].strip()
        if left and right:
            return left, right

    # 2. Nearest whitespace boundary within [30%, 70%]
    if (lang or "").strip().lower() not in _UNSPACED_LANGS:
        best_ws = -1
        best_ws_dist = n
        for idx in range(lo, hi):
            if s[idx].isspace():
                dist = abs(idx - mid)
                if dist < best_ws_dist:
                    best_ws_dist = dist
                    best_ws = idx
        if best_ws > 0 and best_ws < n:
            left, right = s[:best_ws].strip(), s[best_ws:].strip()
            if left and right:
                return left, right

    # 3. Hard midpoint fallback
    return s[:mid].strip(), s[mid:].strip()


def _repair_near_miss_glossary_term(output: str, target_term: str) -> str:
    """If an injected long Burmese glossary term had a 1-2 char typo in LLM output, snap it exact."""
    if not output or not target_term or target_term in output or len(target_term) < 6:
        return output
    try:
        from rapidfuzz import fuzz
    except Exception:
        return output
    # Scan space-separated Burmese tokens for a high-similarity near-miss
    tokens = output.split(" ")
    best_idx = -1
    best_score = 0.0
    for idx, tok in enumerate(tokens):
        if len(tok) < max(4, len(target_term) - 5):
            continue
        score = float(fuzz.partial_ratio(target_term, tok))
        if score > best_score:
            best_score = score
            best_idx = idx
    if best_idx >= 0 and best_score >= 82.0:
        tok = tokens[best_idx]
        # Preserve any trailing Burmese suffix/punctuation attached to the token (e.g. ကို / နှင့် / ။)
        suffix = ""
        for cand_suf in ("ကို", "နှင့်", "နဲ့", "မှာ", "၏", "ရဲ့", "ပါ", "။", "၊"):
            if tok.endswith(cand_suf) and not target_term.endswith(cand_suf):
                suffix = cand_suf
                break
        tokens[best_idx] = target_term + suffix
        return " ".join(tokens)
    return output


class HyMT2Translator:
    """Direct bidirectional multilingual translator backed by Hy-MT3 (7B-IQ3_XXS / 1.8B-Q8_0) or legacy Hy-MT2 GGUF.

    Supports dynamic `-ngl` layer offloading, KV Q8_0 cache compression (`-np 1 -c 1024 -ctk q8_0 -ctv q8_0`),
    Flash Attention, disabled thinking/reasoning budget, single-turn Dual-ASR complementary fusion using the
    official Hy-MT3 Personalization template (`【待翻译文本】` + `【翻译任务】`), and per-language prompt/post-rules.
    """

    def __init__(
        self,
        device: str = "cuda",
        model_dir: Path | str | None = None,
        *,
        model_path: Path | str | None = None,
        model_key: str | None = None,
        n_gpu_layers: int | None = None,
        ctx_size: int = 2048,
        threads: int = 4,
        kv_cache_type: str = "q8_0",
        flash_attn: bool = True,
        disable_thinking: bool = True,
        warmup: bool = True,
    ):
        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and has_gpu_accelerator()) else "cpu"
        self.model_key = (model_key or "hy_mt3_7b_iq3_gguf").strip()
        self.model_dir, self.model_path = _resolve_hymt2_gguf_path(
            model_path=model_path,
            model_dir=model_dir,
            model_key=self.model_key,
        )
        self._disable_thinking = bool(disable_thinking)
        self._lock = threading.Lock()
        self._closed = False

        self._server: ManagedLlamaServer | None = ManagedLlamaServer(
            model_path=self.model_path,
            device=self.device,
            n_gpu_layers=n_gpu_layers,
            ctx_size=ctx_size,
            threads=threads,
            parallel=1,
            cache_type_k=kv_cache_type or None,
            cache_type_v=kv_cache_type or None,
            flash_attn="on" if flash_attn else "off",
            reasoning_budget=0 if self._disable_thinking else None,
        )
        self.n_gpu_layers = self._server.n_gpu_layers
        if warmup:
            try:
                self._server.chat_completion(
                    [{"role": "user", "content": "将以下文本翻译为缅甸语，注意只需要输出翻译后的结果，不要额外解释：\n\n你好"}],
                    max_tokens=32,
                    temperature=0.0,
                    timeout_s=30.0,
                    enable_thinking=False if self._disable_thinking else None,
                )
            except Exception:
                pass

    @staticmethod
    def _estimate_max_tokens(src_text: str, tgt_lang: str, src_lang: str = "") -> int:
        """Cap output tokens proportionally to source density and target script BPE expansion."""
        n = len((src_text or "").strip())
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        dense_cjk = ("zh", "zh-tw", "yue", "ja", "ko")
        high_bpe_targets = (
            "my", "th", "km", "lo",
            "hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "ne",
            "as", "or", "si", "ka", "hy",
            "el", "kk", "tt", "bg", "sr",
            "ur", "ar", "fa", "he",
        )
        if tgt in high_bpe_targets:
            if src in dense_cjk:
                if tgt == "my":
                    return max(192, min(480, int(n * 8.5) + 128))
                return max(160, min(480, int(n * 7.5) + 112))
            return max(128, min(480, int(n * 4.5) + 96))
        if tgt in dense_cjk:
            return max(64, min(256, int(n * 2.2) + 56))
        if src in dense_cjk:
            return max(96, min(320, int(n * 4.0) + 64))
        return max(64, min(320, int(n * 2.8) + 64))

    def _call(
        self,
        prompt: str,
        max_tokens: int = 256,
        *,
        system_prompt: str | None = None,
        repeat_penalty: float = 1.05,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})
        disable_think = getattr(self, "_disable_thinking", True)
        with self._lock:
            if self._closed or self._server is None:
                raise RuntimeError("HyMT2Translator is closed.")
            return self._server.chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=0.6,
                repeat_penalty=repeat_penalty,
                timeout_s=30.0,
                enable_thinking=False if disable_think else None,
            )

    def _invoke_call(self, prompt: str, max_tokens: int = 256, *, system_prompt: str | None = None) -> str:
        if system_prompt and system_prompt.strip():
            try:
                return self._call(prompt, max_tokens=max_tokens, system_prompt=system_prompt)
            except TypeError:
                return self._call(prompt, max_tokens=max_tokens)
        return self._call(prompt, max_tokens=max_tokens)

    @staticmethod
    def _extract_prompt_hints(
        mt_rules: Any | None,
        mt_prompt_hint: str | None,
        *,
        src_lang: str = "",
        tgt_lang: str = "",
        tgt_mt_rules: Any | None = None,
    ) -> tuple[str | None, str | None]:
        src_clean = (src_lang or "").strip().lower()
        tgt_clean = (tgt_lang or "").strip().lower()
        is_non_zh_pair = bool(src_clean and tgt_clean and src_clean != "zh" and tgt_clean != "zh")
        sys_hint = (
            ((getattr(mt_rules, "system_hint", None) or "").strip() or None)
            if (mt_rules is not None and not is_non_zh_pair)
            else None
        )
        user_hint = (mt_prompt_hint or "").strip()
        # Avoid injecting Chinese zh<->X pack user_prompt_hint into non-Chinese English prompts
        if not user_hint and mt_rules is not None and not is_non_zh_pair:
            user_hint = (getattr(mt_rules, "user_prompt_hint", None) or "").strip()
        if tgt_clean and tgt_clean != "zh":
            # Pull target-script enforcement ONLY from target language's own pack/rules (never from src_pack!)
            eff_tgt_rules = tgt_mt_rules
            if eff_tgt_rules is None:
                try:
                    from ..languages.registry import get_language_pack

                    eff_tgt_rules = get_language_pack(tgt_clean).mt_rules
                except Exception:
                    eff_tgt_rules = None
            if eff_tgt_rules is not None:
                if is_non_zh_pair:
                    tgt_only = (getattr(eff_tgt_rules, "target_only_prompt_hint_en", None) or "").strip()
                else:
                    tgt_only = (getattr(eff_tgt_rules, "target_only_prompt_hint", None) or "").strip()
            else:
                tgt_only = ""
            if tgt_only and tgt_only not in user_hint:
                user_hint = f"{user_hint} {tgt_only}".strip() if user_hint else tgt_only
        return sys_hint, (user_hint or None)

    @staticmethod
    def _normalize_src_text(
        text: str,
        src: str,
        glossary: GlossaryStore | None,
    ) -> tuple[str, list[str]]:
        hits: list[str] = []
        working = (text or "").strip()
        if not working:
            return "", hits
        if src == "my":
            if glossary is not None:
                working, asr_hits = glossary.apply_myanmar_asr_corrections(working)
                hits.extend(asr_hits)
            working = merge_burmese_syllables(working)
        else:
            if glossary is not None and hasattr(glossary, "apply_asr_corrections"):
                try:
                    working, asr_hits = glossary.apply_asr_corrections(working, src)
                    hits.extend(asr_hits)
                except Exception:
                    pass
        return working, hits

    def translate_zh_to_my(
        self,
        zh_text: str,
        glossary: GlossaryStore | None = None,
        beam_size: int = 2,
    ) -> ZhToMyResult:
        """Direct single-hop Chinese -> Myanmar translation with native terminology intervention."""
        del beam_size
        t0 = time.perf_counter()
        zh_src = (zh_text or "").strip()
        if not zh_src:
            return ZhToMyResult(src_zh="", en_pivot="", tgt_my="", latency_ms=0.0)

        matched_rules: list[GlossaryEntry] = []
        protected_terms: set[str] = set()
        if glossary is not None:
            for entry in sorted(
                glossary.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True),
                key=lambda e: len(e.src_term),
                reverse=True,
            ):
                protected_terms.add(entry.src_term)
                if entry.src_term in zh_src:
                    matched_rules.append(entry)

        # Gently clarify software '纯本地' (on-device local) so it isn't read as 'local residents'
        zh_in = zh_src
        if "纯本地" in zh_in and "纯本地" not in protected_terms:
            zh_in = zh_in.replace("纯本地", "完全在本机电脑运行")

        if matched_rules:
            term_lines = "\n".join(f"{e.src_term} 翻译成 {e.tgt_term}" for e in matched_rules)
            prompt = (
                f"参考下面的翻译：\n{term_lines}\n"
                f"将以下文本翻译为缅甸语，注意只需要输出翻译后的结果，不要额外解释：\n\n{zh_in}"
            )
        else:
            prompt = f"将以下文本翻译为缅甸语，注意只需要输出翻译后的结果，不要额外解释：\n\n{zh_in}"

        raw_my = self._call(prompt, max_tokens=self._estimate_max_tokens(zh_in, "my", "zh"))
        my_out = _clean_hymt_general(raw_my, tgt_lang="my")

        hits: list[str] = []
        for entry in matched_rules:
            my_out = _repair_near_miss_glossary_term(my_out, entry.tgt_term)
            if entry.tgt_term in my_out:
                hits.append(f"{entry.src_term}->{entry.tgt_term}")

        if glossary is not None:
            my_out, en_hits = glossary.apply_boundary_replacements(my_out, GlossaryDirection.EN_TO_MY)
            hits = list(dict.fromkeys([*hits, *en_hits]))

        return ZhToMyResult(
            src_zh=zh_src,
            en_pivot="",
            tgt_my=_sanitize_anchors(my_out),
            glossary_hits=hits,
            used_anchor_fallback=False,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def translate_my_to_zh(
        self,
        my_text: str,
        glossary: GlossaryStore | None = None,
        beam_size: int = 2,
    ) -> MyToZhResult:
        """Direct Myanmar -> Simplified Chinese translation with my->my ASR fix & terminology hints."""
        del beam_size
        t0 = time.perf_counter()
        raw = (my_text or "").strip()
        if not raw:
            return MyToZhResult(src_my_raw="", src_my_merged="", tgt_zh="", latency_ms=0.0)

        asr_fix_hits: list[str] = []
        working_my = raw
        if glossary is not None:
            working_my, asr_fix_hits = glossary.apply_myanmar_asr_corrections(working_my)

        merged = merge_burmese_syllables(working_my)
        if not merged:
            return MyToZhResult(src_my_raw=raw, src_my_merged="", tgt_zh="", latency_ms=0.0)

        hint_pairs: list[tuple[str, str]] = []
        if glossary is not None:
            for e in glossary.list_entries(GlossaryDirection.MY_TO_ZH, enabled_only=True):
                if e.src_term in merged:
                    hint_pairs.append((e.src_term, e.tgt_term))
            # Also reuse reversed zh->my terms (e.g. ရန်ကုန် -> 仰光) so place/product names stay consistent
            seen_src = {s for s, _ in hint_pairs}
            for e in glossary.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True):
                if e.tgt_term in merged and e.tgt_term not in seen_src:
                    hint_pairs.append((e.tgt_term, e.src_term))
                    seen_src.add(e.tgt_term)

        if hint_pairs:
            term_lines = "\n".join(f"{s} 翻译成 {t}" for s, t in hint_pairs[:12])
            prompt = (
                f"参考下面的翻译：\n{term_lines}\n"
                f"将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n{merged}"
            )
        else:
            prompt = f"将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n{merged}"

        raw_zh = self._call(prompt, max_tokens=self._estimate_max_tokens(merged, "zh", "my"))
        zh_out = _clean_hymt_general(raw_zh, tgt_lang="zh")
        my_zh_hits: list[str] = []
        if glossary is not None:
            zh_out, my_zh_hits = glossary.apply_boundary_replacements(zh_out, GlossaryDirection.MY_TO_ZH)

        combined_hits = list(dict.fromkeys([*asr_fix_hits, *my_zh_hits]))
        return MyToZhResult(
            src_my_raw=raw,
            src_my_merged=merged,
            tgt_zh=zh_out,
            glossary_hits=combined_hits,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def back_translate_my_to_zh(
        self,
        my_text: str,
        beam_size: int = 2,
        glossary: GlossaryStore | None = None,
    ) -> str:
        """Fast Myanmar -> Chinese back-translation with glossary consistency for Direction A check."""
        del beam_size
        clean = _sanitize_anchors(my_text)
        merged = merge_burmese_syllables(clean)
        if not merged:
            return ""
        res = self.translate_my_to_zh(merged, glossary=glossary)
        return res.tgt_zh

    def translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        glossary: GlossaryStore | None = None,
        beam_size: int = 2,
        *,
        mt_rules: Any | None = None,
        mt_prompt_hint: str | None = None,
        post_rule_fn: Callable[[str], str] | None = None,
        noisy_asr_repair: bool = False,
        _split_depth: int = 0,
    ) -> TranslationResult:
        """Direct single-hop multilingual translation across all Hy-MT2 languages."""
        t0 = time.perf_counter()
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        clean = (text or "").strip()
        if not clean:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text="", tgt_text="", latency_ms=0.0)

        sys_hint, user_hint = self._extract_prompt_hints(mt_rules, mt_prompt_hint, src_lang=src, tgt_lang=tgt)

        if src == "zh" and tgt == "my" and not sys_hint and not user_hint and _split_depth == 0:
            try:
                res_a = self.translate_zh_to_my(clean, glossary=glossary, beam_size=beam_size)
                tgt_text = post_rule_fn(res_a.tgt_my) if post_rule_fn is not None else res_a.tgt_my
                return TranslationResult(
                    src_lang="zh",
                    tgt_lang="my",
                    src_text=res_a.src_zh,
                    tgt_text=tgt_text,
                    en_pivot=res_a.en_pivot,
                    glossary_hits=list(res_a.glossary_hits),
                    latency_ms=res_a.latency_ms,
                )
            except Exception as exc:
                if not _is_context_overflow_error(exc) or len(clean) < 24:
                    raise
                left, right = _split_text_midpoint_safe(clean, src)
                if not left or not right:
                    raise
                r1 = self.translate(left, src, tgt, glossary=glossary, beam_size=beam_size, mt_rules=mt_rules, mt_prompt_hint=mt_prompt_hint, post_rule_fn=post_rule_fn, _split_depth=1)
                r2 = self.translate(right, src, tgt, glossary=glossary, beam_size=beam_size, mt_rules=mt_rules, mt_prompt_hint=mt_prompt_hint, post_rule_fn=post_rule_fn, _split_depth=1)
                return TranslationResult(
                    src_lang="zh",
                    tgt_lang="my",
                    src_text=clean,
                    tgt_text=" ".join(p for p in (r1.tgt_text, r2.tgt_text) if p).strip(),
                    glossary_hits=list(dict.fromkeys([*r1.glossary_hits, *r2.glossary_hits])),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        if src == "my" and tgt == "zh" and not sys_hint and not user_hint and not noisy_asr_repair and _split_depth == 0:
            try:
                res_b = self.translate_my_to_zh(clean, glossary=glossary, beam_size=beam_size)
                tgt_text = post_rule_fn(res_b.tgt_zh) if post_rule_fn is not None else res_b.tgt_zh
                return TranslationResult(
                    src_lang="my",
                    tgt_lang="zh",
                    src_text=res_b.src_my_merged,
                    tgt_text=tgt_text,
                    glossary_hits=list(res_b.glossary_hits),
                    latency_ms=res_b.latency_ms,
                )
            except Exception as exc:
                if not _is_context_overflow_error(exc) or len(clean) < 24:
                    raise
                left, right = _split_text_midpoint_safe(clean, src)
                if not left or not right:
                    raise
                r1 = self.translate(left, src, tgt, glossary=glossary, beam_size=beam_size, mt_rules=mt_rules, mt_prompt_hint=mt_prompt_hint, post_rule_fn=post_rule_fn, _split_depth=1)
                r2 = self.translate(right, src, tgt, glossary=glossary, beam_size=beam_size, mt_rules=mt_rules, mt_prompt_hint=mt_prompt_hint, post_rule_fn=post_rule_fn, _split_depth=1)
                return TranslationResult(
                    src_lang="my",
                    tgt_lang="zh",
                    src_text=clean,
                    tgt_text="".join(p for p in (r1.tgt_text, r2.tgt_text) if p).strip(),
                    glossary_hits=list(dict.fromkeys([*r1.glossary_hits, *r2.glossary_hits])),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        if src == tgt:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text=clean, tgt_text=clean, latency_ms=0.0)

        del beam_size
        tgt_zh_name, tgt_en_name = _resolve_hy_mt2_lang_names(tgt, mt_rules=mt_rules if tgt != "zh" else None)

        direction = make_glossary_direction(src, tgt)
        working_src, hits = self._normalize_src_text(clean, src, glossary)
        if not working_src:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text="", tgt_text="", latency_ms=0.0)

        matched_rules: list[GlossaryEntry] = []
        protected_terms: set[str] = set()
        if glossary is not None:
            for entry in sorted(
                glossary.list_entries(direction, enabled_only=True),
                key=lambda e: len(e.src_term),
                reverse=True,
            ):
                protected_terms.add(entry.src_term)
                if entry.src_term in working_src or entry.src_term.lower() in working_src.lower():
                    matched_rules.append(entry)

        if src == "zh" and "纯本地" in working_src and "纯本地" not in protected_terms:
            working_src = working_src.replace("纯本地", "完全在本机电脑运行")

        use_zh_prompt = (src == "zh") or (tgt == "zh")
        hint_prefix = f"{user_hint}\n" if user_hint else ""
        if noisy_asr_repair:
            src_zh_name, src_en_name = _resolve_hy_mt2_lang_names(src, mt_rules=mt_rules)
            repair_hint_pairs: list[tuple[str, str]] = [(e.src_term, e.tgt_term) for e in matched_rules[:12]]
            if glossary is not None and src == "my" and tgt == "zh":
                seen_src_terms = {s for s, _ in repair_hint_pairs}
                for entry in glossary.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True):
                    if entry.tgt_term in working_src and entry.tgt_term not in seen_src_terms:
                        repair_hint_pairs.append((entry.tgt_term, entry.src_term))
                        seen_src_terms.add(entry.tgt_term)
            if tgt == "zh":
                task_lines: list[str] = [
                    f"1、以上为一句{src_zh_name}口语的自动语音识别文本，可能存在同音错字、漏字或误听。",
                    "2、请根据整句语义和口语逻辑隐式纠正语音识别错误，避免对明显错词生硬直译或音译成不存在的人名地名。",
                    "3、译文须自然流畅、忠实说话人本意，不要遗漏或无故反转肯定/否定语义。",
                ]
                next_idx = 4
                if user_hint:
                    task_lines.append(f"{next_idx}、{user_hint}")
                    next_idx += 1
                if repair_hint_pairs:
                    term_str = "；".join(f"{s} 翻译成 {t}" for s, t in repair_hint_pairs[:12])
                    task_lines.append(f"{next_idx}、参考术语对照：{term_str}。")
                    next_idx += 1
                task_lines.append(
                    f"{next_idx}、将【待翻译文本】翻译为简体中文，只需要输出最终翻译后的结果，不要任何额外解释。"
                )
                tasks_block = "\n".join(task_lines)
                prompt = (
                    "【待翻译文本】\n"
                    f"{working_src}\n\n"
                    "【翻译任务】\n"
                    f"{tasks_block}"
                )
            else:
                task_lines = [
                    f"1. The above is an automatic speech recognition transcript of a spoken {src_en_name} utterance, which may contain homophone errors, omissions, or misheard words.",
                    "2. Implicitly repair ASR errors using sentence context and spoken logic; avoid translating corrupted words literally or fabricating nonexistent proper names.",
                    f"3. Produce a natural, fluent {tgt_en_name} translation faithful to the speaker's intent without dropping or flipping negation.",
                ]
                next_idx = 4
                if user_hint:
                    task_lines.append(f"{next_idx}. {user_hint}")
                    next_idx += 1
                if repair_hint_pairs:
                    term_str = "; ".join(f"{s} -> {t}" for s, t in repair_hint_pairs[:12])
                    task_lines.append(f"{next_idx}. Reference terminology: {term_str}.")
                    next_idx += 1
                task_lines.append(
                    f"{next_idx}. Translate the [Source Text] into {tgt_en_name}. Output ONLY the final translation without extra explanation."
                )
                tasks_block = "\n".join(task_lines)
                prompt = (
                    "[Source Text]\n"
                    f"{working_src}\n\n"
                    "[Translation Task]\n"
                    f"{tasks_block}"
                )
        elif use_zh_prompt:
            if matched_rules:
                term_lines = "\n".join(f"{e.src_term} 翻译成 {e.tgt_term}" for e in matched_rules[:12])
                prompt = (
                    f"{hint_prefix}参考下面的翻译：\n{term_lines}\n"
                    f"将以下文本翻译为{tgt_zh_name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{working_src}"
                )
            else:
                prompt = (
                    f"{hint_prefix}将以下文本翻译为{tgt_zh_name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{working_src}"
                )
        else:
            if matched_rules:
                term_lines = "\n".join(f"{e.src_term} -> {e.tgt_term}" for e in matched_rules[:12])
                prompt = (
                    f"{hint_prefix}Refer to the following terminology:\n{term_lines}\n"
                    f"Translate the following segment into {tgt_en_name}, without additional explanation.\n\n{working_src}"
                )
            else:
                prompt = (
                    f"{hint_prefix}Translate the following segment into {tgt_en_name}, without additional explanation.\n\n{working_src}"
                )

        try:
            raw_out = self._invoke_call(
                prompt,
                max_tokens=self._estimate_max_tokens(working_src, tgt, src),
                system_prompt=sys_hint,
            )
        except Exception as exc:
            if _is_context_overflow_error(exc) and _split_depth < 2 and len(working_src) >= 24:
                left, right = _split_text_midpoint_safe(working_src, src)
                if left and right:
                    r1 = self.translate(
                        left,
                        src_lang=src,
                        tgt_lang=tgt,
                        glossary=glossary,
                        mt_rules=mt_rules,
                        mt_prompt_hint=mt_prompt_hint,
                        post_rule_fn=post_rule_fn,
                        noisy_asr_repair=noisy_asr_repair,
                        _split_depth=_split_depth + 1,
                    )
                    r2 = self.translate(
                        right,
                        src_lang=src,
                        tgt_lang=tgt,
                        glossary=glossary,
                        mt_rules=mt_rules,
                        mt_prompt_hint=mt_prompt_hint,
                        post_rule_fn=post_rule_fn,
                        noisy_asr_repair=noisy_asr_repair,
                        _split_depth=_split_depth + 1,
                    )
                    joiner = "" if tgt in _UNSPACED_LANGS else " "
                    merged_tgt = joiner.join(p for p in (r1.tgt_text, r2.tgt_text) if p).strip()
                    return TranslationResult(
                        src_lang=src,
                        tgt_lang=tgt,
                        src_text=working_src,
                        tgt_text=merged_tgt,
                        glossary_hits=list(dict.fromkeys([*hits, *r1.glossary_hits, *r2.glossary_hits])),
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
            raise
        out_text = _clean_hymt_general(raw_out, tgt_lang=tgt)

        for entry in matched_rules:
            if tgt == "my":
                out_text = _repair_near_miss_glossary_term(out_text, entry.tgt_term)
            if entry.tgt_term in out_text:
                hits.append(f"{entry.src_term}->{entry.tgt_term}")

        if glossary is not None:
            out_text, boundary_hits = glossary.apply_boundary_replacements(out_text, direction)
            hits.extend(boundary_hits)

        final_text = _sanitize_anchors(out_text)
        if post_rule_fn is not None:
            final_text = post_rule_fn(final_text)

        return TranslationResult(
            src_lang=src,
            tgt_lang=tgt,
            src_text=working_src,
            tgt_text=final_text,
            glossary_hits=list(dict.fromkeys(hits)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def translate_dual_asr(
        self,
        asr_a: str,
        asr_b: str,
        src_lang: str,
        tgt_lang: str,
        glossary: GlossaryStore | None = None,
        *,
        mt_rules: Any | None = None,
        mt_prompt_hint: str | None = None,
        post_rule_fn: Callable[[str], str] | None = None,
    ) -> TranslationResult:
        """Single-turn complementary Dual-ASR fusion translation (strictly no rolling prev_zh history).

        Gracefully falls back to single-ASR `translate()` when one candidate is empty or both match.
        """
        t0 = time.perf_counter()
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()

        cand_a, hits_a = self._normalize_src_text(asr_a, src, glossary)
        cand_b, hits_b = self._normalize_src_text(asr_b, src, glossary)

        if not cand_a and not cand_b:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text="", tgt_text="", latency_ms=0.0)

        norm_a = re.sub(r"\s+", "", cand_a)
        norm_b = re.sub(r"\s+", "", cand_b)
        if not cand_b or norm_a == norm_b:
            return self.translate(
                cand_a,
                src_lang=src,
                tgt_lang=tgt,
                glossary=glossary,
                mt_rules=mt_rules,
                mt_prompt_hint=mt_prompt_hint,
                post_rule_fn=post_rule_fn,
            )
        if not cand_a:
            return self.translate(
                cand_b,
                src_lang=src,
                tgt_lang=tgt,
                glossary=glossary,
                mt_rules=mt_rules,
                mt_prompt_hint=mt_prompt_hint,
                post_rule_fn=post_rule_fn,
            )
        if src == tgt:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text=cand_a, tgt_text=cand_a, latency_ms=0.0)

        src_zh_name, src_en_name = _resolve_hy_mt2_lang_names(src, mt_rules=mt_rules)
        tgt_zh_name, tgt_en_name = _resolve_hy_mt2_lang_names(tgt, mt_rules=None if tgt == "zh" else mt_rules)
        sys_hint, user_hint = self._extract_prompt_hints(mt_rules, mt_prompt_hint, src_lang=src, tgt_lang=tgt)

        direction = make_glossary_direction(src, tgt)
        hits: list[str] = [*hits_a, *hits_b]
        combined_src_scan = f"{cand_a}\n{cand_b}"
        hint_pairs: list[tuple[str, str]] = []
        seen_src_terms: set[str] = set()
        if glossary is not None:
            for entry in sorted(
                glossary.list_entries(direction, enabled_only=True),
                key=lambda e: len(e.src_term),
                reverse=True,
            ):
                if entry.src_term in combined_src_scan or entry.src_term.lower() in combined_src_scan.lower():
                    if entry.src_term not in seen_src_terms:
                        hint_pairs.append((entry.src_term, entry.tgt_term))
                        seen_src_terms.add(entry.src_term)
            if src == "my" and tgt == "zh":
                for entry in glossary.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True):
                    if entry.tgt_term in combined_src_scan and entry.tgt_term not in seen_src_terms:
                        hint_pairs.append((entry.tgt_term, entry.src_term))
                        seen_src_terms.add(entry.tgt_term)

        if tgt == "zh":
            task_lines: list[str] = [
                f"1、以上为同一句{src_zh_name}口语的两份自动语音识别候选，可能存在同音错字、漏字或误听。",
                "2、请互相校对两份候选，根据整句语义和口语逻辑隐式纠正语音识别错误，避免对明显错词生硬直译。",
                "3、译文须自然流畅、忠实说话人本意，不要遗漏或无故反转肯定/否定语义。",
            ]
            next_idx = 4
            if user_hint:
                task_lines.append(f"{next_idx}、{user_hint}")
                next_idx += 1
            if hint_pairs:
                term_str = "；".join(f"{s} 翻译成 {t}" for s, t in hint_pairs[:12])
                task_lines.append(f"{next_idx}、参考术语对照：{term_str}。")
                next_idx += 1
            task_lines.append(
                f"{next_idx}、将【待翻译文本】合并翻译为简体中文，只需要输出最终翻译后的结果，不要输出识别A、识别B或任何额外解释。"
            )
            tasks_block = "\n".join(task_lines)
            prompt = (
                "【待翻译文本】\n"
                f"识别A：{cand_a}\n"
                f"识别B：{cand_b}\n\n"
                "【翻译任务】\n"
                f"{tasks_block}"
            )
        else:
            task_lines = [
                f"1. The above are two ASR transcripts of the same spoken {src_en_name} utterance, which may contain homophone errors, omissions, or misheard words.",
                "2. Cross-check both transcripts and implicitly repair ASR errors using sentence context and spoken logic; avoid translating corrupted words literally.",
                f"3. Produce a natural, fluent {tgt_en_name} translation faithful to the speaker's intent without dropping or flipping negation.",
            ]
            next_idx = 4
            if user_hint:
                task_lines.append(f"{next_idx}. {user_hint}")
                next_idx += 1
            if hint_pairs:
                term_str = "; ".join(f"{s} -> {t}" for s, t in hint_pairs[:12])
                task_lines.append(f"{next_idx}. Reference terminology: {term_str}.")
                next_idx += 1
            task_lines.append(
                f"{next_idx}. Merge and translate the [Source Text] into {tgt_en_name}. Output ONLY the final translation without Transcript A/B labels or extra explanation."
            )
            tasks_block = "\n".join(task_lines)
            prompt = (
                "[Source Text]\n"
                f"Transcript A: {cand_a}\n"
                f"Transcript B: {cand_b}\n\n"
                "[Translation Tasks]\n"
                f"{tasks_block}"
            )

        ref_src = cand_a if len(cand_a) >= len(cand_b) else cand_b
        try:
            raw_out = self._invoke_call(
                prompt,
                max_tokens=self._estimate_max_tokens(ref_src, tgt, src),
                system_prompt=sys_hint,
            )
        except Exception as exc:
            if _is_context_overflow_error(exc):
                # Safe context-overflow fallback: halve prompt size via single-ASR (which also midpoint-splits if needed)
                primary_cand = cand_a if len(cand_a) >= len(cand_b) else cand_b
                return self.translate(
                    primary_cand,
                    src_lang=src,
                    tgt_lang=tgt,
                    glossary=glossary,
                    mt_rules=mt_rules,
                    mt_prompt_hint=mt_prompt_hint,
                    post_rule_fn=post_rule_fn,
                )
            raise
        out_text = _clean_hymt_general(raw_out, tgt_lang=tgt)

        for src_term, tgt_term in hint_pairs:
            if tgt == "my":
                out_text = _repair_near_miss_glossary_term(out_text, tgt_term)
            if tgt_term in out_text:
                hits.append(f"{src_term}->{tgt_term}")

        if glossary is not None:
            out_text, boundary_hits = glossary.apply_boundary_replacements(out_text, direction)
            hits.extend(boundary_hits)

        final_text = _sanitize_anchors(out_text)
        if post_rule_fn is not None:
            final_text = post_rule_fn(final_text)

        return TranslationResult(
            src_lang=src,
            tgt_lang=tgt,
            src_text=cand_a,
            tgt_text=final_text,
            glossary_hits=list(dict.fromkeys(hits)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def translate_context_refine(
        self,
        group_a: list[str],
        group_b: list[str],
        pass1_outputs: list[str],
        src_lang: str,
        tgt_lang: str,
        glossary: GlossaryStore | None = None,
        *,
        mt_rules: Any | None = None,
        post_rule_fn: Callable[[str], str] | None = None,
        noisy_asr_repair: bool = False,
        locked_prev_context: str = "",
    ) -> tuple[TranslationResult | None, bool, str]:
        """Pass-2 opportunistic cross-turn context refinement with strict completeness guard.

        Uses Hy-MT3's official P2a Personalization template with an explicit zero-omission rule,
        dynamic max_tokens proportional to Pass-1 outputs, and `check_refinement_completeness(...)`.
        Returns `(result_or_none, accepted, reason)` — never raises on overflow/timeout.
        """
        t0 = time.perf_counter()
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        if src == tgt:
            return None, False, "same_language"

        sep = "" if src in _UNSPACED_LANGS else " "
        norm_a_parts: list[str] = []
        norm_b_parts: list[str] = []
        hits: list[str] = []
        for a in group_a or []:
            na, ha = self._normalize_src_text(a, src, glossary)
            if na:
                norm_a_parts.append(na)
                hits.extend(ha)
        for b in group_b or []:
            nb, hb = self._normalize_src_text(b, src, glossary)
            if nb:
                norm_b_parts.append(nb)
                hits.extend(hb)

        joined_a = sep.join(norm_a_parts).strip()
        joined_b = sep.join(norm_b_parts).strip()
        if not joined_a and not joined_b:
            return None, False, "empty_source"

        n_turns = max(len([x for x in (group_a or []) if (x or "").strip()]), len([x for x in (pass1_outputs or []) if (x or "").strip()]), 1)
        src_zh_name, src_en_name = _resolve_hy_mt2_lang_names(src, mt_rules=mt_rules)
        tgt_zh_name, tgt_en_name = _resolve_hy_mt2_lang_names(tgt, mt_rules=None if tgt == "zh" else mt_rules)
        sys_hint, user_hint = self._extract_prompt_hints(mt_rules, None, src_lang=src, tgt_lang=tgt)

        direction = make_glossary_direction(src, tgt)
        combined_scan = f"{joined_a}\n{joined_b}"
        p1_joined = "".join((x or "").strip() for x in (pass1_outputs or []))
        hint_pairs: list[tuple[str, str]] = []
        seen_src_terms: set[str] = set()
        required_glossary_terms: list[str] = []
        if glossary is not None:
            for entry in sorted(
                glossary.list_entries(direction, enabled_only=True),
                key=lambda e: len(e.src_term),
                reverse=True,
            ):
                if entry.src_term in combined_scan or entry.src_term.lower() in combined_scan.lower():
                    if entry.src_term not in seen_src_terms:
                        hint_pairs.append((entry.src_term, entry.tgt_term))
                        seen_src_terms.add(entry.src_term)
                    if entry.tgt_term and (entry.tgt_term in p1_joined or entry.tgt_term.lower() in p1_joined.lower()):
                        required_glossary_terms.append(entry.tgt_term)
            if src == "my" and tgt == "zh":
                for entry in glossary.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True):
                    if entry.tgt_term in combined_scan and entry.tgt_term not in seen_src_terms:
                        hint_pairs.append((entry.tgt_term, entry.src_term))
                        seen_src_terms.add(entry.tgt_term)
                        if entry.src_term and entry.src_term in p1_joined:
                            required_glossary_terms.append(entry.src_term)

        has_dual = bool(joined_a and joined_b and re.sub(r"\s+", "", joined_a) != re.sub(r"\s+", "", joined_b))
        locked_ctx = (locked_prev_context or "").strip()
        if tgt == "zh":
            locked_prefix_block = (
                f"【已输出前文（仅供语义衔接参考，严禁重复翻译或输出）】\n{locked_ctx}\n\n"
                if locked_ctx
                else ""
            )
            if has_dual:
                task_lines = [
                    f"1、以上为同一位说话人连续说出的{n_turns}句{src_zh_name}口语的两份自动语音识别候选，可能存在同音错字、漏字或误听。",
                    "2、请结合前后句完整语境互相校对两份候选，统一称谓与术语并隐式纠正语音识别错误，避免对明显错词生硬直译。",
                    "3、请完整翻译全部内容，绝不可遗漏、省略或跳过任何一句或细节，译文须自然流畅、忠实原意。",
                ]
                src_block = f"{locked_prefix_block}【待翻译文本】\n识别A：{joined_a}\n识别B：{joined_b}"
                tail_instr = "将【待翻译文本】合并翻译为简体中文，只需要输出最终翻译后的结果，不要输出识别A、识别B或任何额外解释。"
            elif noisy_asr_repair:
                single_src = joined_a or joined_b
                task_lines = [
                    f"1、以上为同一位说话人连续说出的{n_turns}句{src_zh_name}口语自动语音识别文本，可能存在同音错字、漏字或误听。",
                    "2、请结合前后句完整语境隐式纠正语音识别错误，避免对明显错词生硬直译或音译成不存在的人名地名，并统一称谓与术语。",
                    "3、请完整翻译全部内容，绝不可遗漏、省略或跳过任何一句或细节，译文须自然流畅、忠实原意，不要无故反转肯定/否定语义。",
                ]
                src_block = f"{locked_prefix_block}【待翻译文本】\n{single_src}"
                tail_instr = "将【待翻译文本】翻译为简体中文，只需要输出最终翻译后的结果，不要额外解释。"
            else:
                single_src = joined_a or joined_b
                task_lines = [
                    f"1、以上为同一位说话人连续说出的{n_turns}句{src_zh_name}口语语音识别文本。",
                    "2、请结合前后句完整语境统一指代与术语，完整翻译全部内容，绝不可遗漏、省略或跳过任何一句或细节。",
                ]
                src_block = f"{locked_prefix_block}【待翻译文本】\n{single_src}"
                tail_instr = "将【待翻译文本】翻译为简体中文，只需要输出最终翻译后的结果，不要额外解释。"
            next_idx = len(task_lines) + 1
            if locked_ctx:
                task_lines.append(f"{next_idx}、绝对不要重复输出【已输出前文】中的任何内容，只翻译【待翻译文本】。")
                next_idx += 1
            if user_hint:
                task_lines.append(f"{next_idx}、{user_hint}")
                next_idx += 1
            if hint_pairs:
                term_str = "；".join(f"{s} 翻译成 {t}" for s, t in hint_pairs[:12])
                task_lines.append(f"{next_idx}、参考术语对照：{term_str}。")
                next_idx += 1
            task_lines.append(f"{next_idx}、{tail_instr}")
            prompt = f"{src_block}\n\n【翻译任务】\n" + "\n".join(task_lines)
        else:
            locked_prefix_block = (
                f"[Previously Locked Output (reference context ONLY — DO NOT repeat or re-translate)]\n{locked_ctx}\n\n"
                if locked_ctx
                else ""
            )
            if has_dual:
                task_lines = [
                    f"1. The above are two ASR transcripts of {n_turns} consecutive spoken {src_en_name} sentences from the same speaker, which may contain homophone errors or omissions.",
                    "2. Cross-check both transcripts using full surrounding context, unify names/terminology, and implicitly repair ASR errors without literal mistranslation.",
                    f"3. Translate ALL clauses completely into natural {tgt_en_name} without summarizing, omitting, or skipping any sentence or detail.",
                ]
                src_block = f"{locked_prefix_block}[Source Text]\nTranscript A: {joined_a}\nTranscript B: {joined_b}"
                tail_instr = f"Merge and translate the [Source Text] into {tgt_en_name}. Output ONLY the final translation without Transcript A/B labels or extra explanation."
            elif noisy_asr_repair:
                single_src = joined_a or joined_b
                task_lines = [
                    f"1. The above are ASR transcripts of {n_turns} consecutive spoken {src_en_name} sentences from the same speaker, which may contain homophone errors, omissions, or misheard words.",
                    "2. Use full cross-sentence context to implicitly repair ASR errors without translating corrupted words literally or fabricating nonexistent proper names, and unify terminology.",
                    f"3. Translate ALL clauses completely into natural {tgt_en_name} without omitting details or flipping negation.",
                ]
                src_block = f"{locked_prefix_block}[Source Text]\n{single_src}"
                tail_instr = f"Translate the [Source Text] into {tgt_en_name}. Output ONLY the final translation without extra explanation."
            else:
                single_src = joined_a or joined_b
                task_lines = [
                    f"1. The above are {n_turns} consecutive spoken {src_en_name} sentences from the same speaker.",
                    f"2. Use full cross-sentence context to unify references and terminology, and translate ALL clauses completely into natural {tgt_en_name} without omitting any sentence or detail.",
                ]
                src_block = f"{locked_prefix_block}[Source Text]\n{single_src}"
                tail_instr = f"Translate the [Source Text] into {tgt_en_name}. Output ONLY the final translation without extra explanation."
            next_idx = len(task_lines) + 1
            if locked_ctx:
                task_lines.append(
                    f"{next_idx}. NEVER repeat anything from [Previously Locked Output]; translate ONLY [Source Text]."
                )
                next_idx += 1
            if user_hint:
                task_lines.append(f"{next_idx}. {user_hint}")
                next_idx += 1
            if hint_pairs:
                term_str = "; ".join(f"{s} -> {t}" for s, t in hint_pairs[:12])
                task_lines.append(f"{next_idx}. Reference terminology: {term_str}.")
                next_idx += 1
            task_lines.append(f"{next_idx}. {tail_instr}")
            prompt = f"{src_block}\n\n[Translation Tasks]\n" + "\n".join(task_lines)

        p1_len_sum = sum(len((x or "").strip()) for x in (pass1_outputs or []))
        max_tok = min(512, max(160, int(p1_len_sum * 1.6) + 64))
        if tgt != "zh":
            ref_src = joined_a if len(joined_a) >= len(joined_b) else joined_b
            max_tok = min(512, max(max_tok, self._estimate_max_tokens(ref_src, tgt, src)))

        try:
            raw_out = self._invoke_call(prompt, max_tokens=max_tok, system_prompt=sys_hint)
        except Exception as exc:
            return None, False, f"error:{type(exc).__name__}"

        out_text = _clean_hymt_general(raw_out, tgt_lang=tgt)
        for src_term, tgt_term in hint_pairs:
            if tgt == "my":
                out_text = _repair_near_miss_glossary_term(out_text, tgt_term)
            if tgt_term in out_text:
                hits.append(f"{src_term}->{tgt_term}")

        if glossary is not None:
            out_text, boundary_hits = glossary.apply_boundary_replacements(out_text, direction)
            hits.extend(boundary_hits)

        final_text = _sanitize_anchors(out_text)
        if post_rule_fn is not None:
            final_text = post_rule_fn(final_text)

        if locked_ctx:
            from ..pipeline.smart_segment import strip_locked_prefix_duplication

            final_text, _ = strip_locked_prefix_duplication(final_text, locked_ctx, lang=tgt)

        accepted, reason = check_refinement_completeness(
            pass1_outputs,
            final_text,
            glossary_terms=list(dict.fromkeys(required_glossary_terms)),
        )
        if not accepted:
            return None, False, reason

        res = TranslationResult(
            src_lang=src,
            tgt_lang=tgt,
            src_text=joined_a or joined_b,
            tgt_text=final_text,
            glossary_hits=list(dict.fromkeys(hits)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        return res, True, "ok"

    def back_translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        beam_size: int = 2,
        glossary: GlossaryStore | None = None,
    ) -> str:
        """Back-translate remote utterance into target language (always caller's local_lang)."""
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        if src == "my" and tgt == "zh":
            return self.back_translate_my_to_zh(text, beam_size=beam_size, glossary=glossary)
        clean = _sanitize_anchors(text)
        if not clean:
            return ""
        res = self.translate(clean, src_lang=src, tgt_lang=tgt, glossary=glossary, beam_size=beam_size)
        return res.tgt_text

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            srv = self._server
            self._server = None
        if srv is not None:
            srv.close()

    def __enter__(self) -> "HyMT2Translator":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def can_use_hy_mt2(model_key: str = "hy_mt3_7b_iq3_gguf") -> bool:
    """Return True when both llama-server.exe and the requested Hy-MT3/Hy-MT2 GGUF are locally ready."""
    try:
        if resolve_llama_server_path() is None:
            return False
        _, gguf = _resolve_hymt2_gguf_path(model_key=model_key)
        return gguf.is_file()
    except Exception:
        return False
