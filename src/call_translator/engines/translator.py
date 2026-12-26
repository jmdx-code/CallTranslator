"""Asymmetric bidirectional Chinese <-> Myanmar translator using NLLB-200-1.3B CT2 INT8."""

from __future__ import annotations

import gc
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..audio.devices import clear_torch_cache_if_loaded, has_gpu_accelerator
from ..core.model_paths import resolve_model_path
from ..core.types import GlossaryDirection, make_glossary_direction
from ..text.burmese_numbers import merge_burmese_syllables, split_burmese_clauses
from ..text.glossary import GlossaryEntry, GlossaryStore, strip_residual_anchors
from .llama_runtime import ManagedLlamaServer, resolve_llama_server_path

# Language mappings for Hy-MT2 (33 languages) and NLLB-200 (Flores-200 codes)
_HY_MT2_LANG_NAMES: dict[str, tuple[str, str]] = {
    "zh": ("中文", "Chinese"),
    "my": ("缅甸语", "Burmese"),
    "en": ("英语", "English"),
    "th": ("泰语", "Thai"),
    "vi": ("越南语", "Vietnamese"),
    "ja": ("日语", "Japanese"),
    "ko": ("韩语", "Korean"),
    "id": ("印尼语", "Indonesian"),
    "ru": ("俄语", "Russian"),
}

_NLLB_LANG_CODES: dict[str, str] = {
    "zh": "zho_Hans",
    "my": "mya_Mymr",
    "en": "eng_Latn",
    "th": "tha_Thai",
    "vi": "vie_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "id": "ind_Latn",
    "ru": "rus_Cyrl",
}

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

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
    """Clean thinking tags, wrapping quotes, and script-specific artifacts from Hy-MT2 output."""
    s = _THINK_TAG_RE.sub("", text or "").strip()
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
    """Direct bidirectional Chinese <-> Myanmar translator backed by Hy-MT2-1.8B-Q4_K_M GGUF.

    Uses ~1.15 GiB Vulkan VRAM (less than NLLB-1.3B), native single-hop ZH<->MY translation,
    built-in terminology intervention, and natural colloquial understanding.
    """

    def __init__(
        self,
        device: str = "cuda",
        model_dir: Path | str | None = None,
        warmup: bool = True,
    ):
        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and has_gpu_accelerator()) else "cpu"
        self.model_dir = Path(model_dir) if model_dir is not None else resolve_model_path("hy_mt2_1_8b_gguf")
        gguf = self.model_dir / "Hy-MT2-1.8B-Q4_K_M.gguf"
        self._lock = threading.Lock()
        self._closed = False

        self._server: ManagedLlamaServer | None = ManagedLlamaServer(
            model_path=gguf,
            device=self.device,
            ctx_size=1024,
            threads=4,
        )
        if warmup:
            try:
                self._server.chat_completion(
                    [{"role": "user", "content": "将以下文本翻译为缅甸语，注意只需要输出翻译后的结果，不要额外解释：\n\n你好"}],
                    max_tokens=32,
                    temperature=0.0,
                    timeout_s=30.0,
                )
            except Exception:
                pass

    def _call(self, prompt: str, max_tokens: int = 256) -> str:
        with self._lock:
            if self._closed or self._server is None:
                raise RuntimeError("HyMT2Translator is closed.")
            return self._server.chat_completion(
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.1,
                top_p=0.6,
                timeout_s=30.0,
            )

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

        raw_my = self._call(prompt, max_tokens=256)
        my_out = _clean_hymt_burmese(raw_my)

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

        zh_out = self._call(prompt, max_tokens=256).strip()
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
    ) -> TranslationResult:
        """Direct single-hop multilingual translation across all Hy-MT2 languages."""
        t0 = time.perf_counter()
        src = (src_lang or "").strip().lower()
        tgt = (tgt_lang or "").strip().lower()
        clean = (text or "").strip()
        if not clean:
            return TranslationResult(src_lang=src, tgt_lang=tgt, src_text="", tgt_text="", latency_ms=0.0)

        if src == "zh" and tgt == "my":
            res_a = self.translate_zh_to_my(clean, glossary=glossary, beam_size=beam_size)
            return TranslationResult(
                src_lang="zh",
                tgt_lang="my",
                src_text=res_a.src_zh,
                tgt_text=res_a.tgt_my,
                en_pivot=res_a.en_pivot,
                glossary_hits=list(res_a.glossary_hits),
                latency_ms=res_a.latency_ms,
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

        del beam_size
        if tgt not in _HY_MT2_LANG_NAMES:
            raise ValueError(f"Unsupported Hy-MT2 target language: {tgt_lang!r}")

        direction = make_glossary_direction(src, tgt)
        hits: list[str] = []
        working_src = clean
        if src == "my":
            if glossary is not None:
                working_src, asr_hits = glossary.apply_myanmar_asr_corrections(working_src)
                hits.extend(asr_hits)
            working_src = merge_burmese_syllables(working_src)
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

        tgt_zh_name, tgt_en_name = _HY_MT2_LANG_NAMES[tgt]
        use_zh_prompt = (src == "zh") or (tgt == "zh")
        if use_zh_prompt:
            if matched_rules:
                term_lines = "\n".join(f"{e.src_term} 翻译成 {e.tgt_term}" for e in matched_rules[:12])
                prompt = (
                    f"参考下面的翻译：\n{term_lines}\n"
                    f"将以下文本翻译为{tgt_zh_name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{working_src}"
                )
            else:
                prompt = f"将以下文本翻译为{tgt_zh_name}，注意只需要输出翻译后的结果，不要额外解释：\n\n{working_src}"
        else:
            if matched_rules:
                term_lines = "\n".join(f"{e.src_term} -> {e.tgt_term}" for e in matched_rules[:12])
                prompt = (
                    f"Refer to the following terminology:\n{term_lines}\n"
                    f"Translate the following segment into {tgt_en_name}, without additional explanation.\n\n{working_src}"
                )
            else:
                prompt = (
                    f"Translate the following segment into {tgt_en_name}, without additional explanation.\n\n{working_src}"
                )

        raw_out = self._call(prompt, max_tokens=256)
        out_text = _clean_hymt_general(raw_out, tgt_lang=tgt)

        for entry in matched_rules:
            if tgt == "my":
                out_text = _repair_near_miss_glossary_term(out_text, entry.tgt_term)
            if entry.tgt_term in out_text:
                hits.append(f"{entry.src_term}->{entry.tgt_term}")

        if glossary is not None:
            out_text, boundary_hits = glossary.apply_boundary_replacements(out_text, direction)
            hits.extend(boundary_hits)

        return TranslationResult(
            src_lang=src,
            tgt_lang=tgt,
            src_text=working_src,
            tgt_text=_sanitize_anchors(out_text),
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


def can_use_hy_mt2() -> bool:
    """Return True when both llama-server.exe and Hy-MT2-1.8B-Q4_K_M GGUF are locally ready."""
    try:
        if resolve_llama_server_path() is None:
            return False
        resolve_model_path("hy_mt2_1_8b_gguf")
        return True
    except Exception:
        return False
