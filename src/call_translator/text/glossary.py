"""Dynamic directional glossary with anchor/span protection and strict sanitization."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

from ..core.config import get_user_data_dir
from ..core.types import GlossaryDirection, normalize_glossary_direction


@dataclass(slots=True)
class GlossaryEntry:
    """Single directional terminology rule."""

    src_term: str
    tgt_term: str
    direction: GlossaryDirection | str = GlossaryDirection.ZH_TO_MY.value
    enabled: bool = True
    note: str = ""

    def normalized_direction(self) -> str:
        return normalize_glossary_direction(self.direction)


DEFAULT_GLOSSARY_ENTRIES: tuple[GlossaryEntry, ...] = (
    GlossaryEntry("清关费", "အကောက်ခွန်ရှင်းလင်းခ", GlossaryDirection.ZH_TO_MY.value, True, "Customs clearance fee"),
    GlossaryEntry("确认单", "အတည်ပြုစာရွက်", GlossaryDirection.ZH_TO_MY.value, True, "Confirmation sheet"),
    GlossaryEntry("型号A200", "မော်ဒယ် A200", GlossaryDirection.ZH_TO_MY.value, True, "Model tag A200"),
    GlossaryEntry("仰光", "ရန်ကုန်", GlossaryDirection.ZH_TO_MY.value, True, "Yangon"),
    GlossaryEntry("曼德勒", "မန္တလေး", GlossaryDirection.ZH_TO_MY.value, True, "Mandalay"),
    GlossaryEntry("Yangon", "ရန်ကုန်", GlossaryDirection.EN_TO_MY.value, True, "Yangon"),
    GlossaryEntry("Mandalay", "မန္တလေး", GlossaryDirection.EN_TO_MY.value, True, "Mandalay"),
    GlossaryEntry("Myanmar", "မြန်မာ", GlossaryDirection.EN_TO_MY.value, True, "Myanmar"),
    GlossaryEntry("China", "တရုတ်", GlossaryDirection.EN_TO_MY.value, True, "China"),
    GlossaryEntry("customs clearance", "အကောက်ခွန်ရှင်းလင်းခ", GlossaryDirection.EN_TO_MY.value, True, "Customs clearance"),
)

_RESIDUAL_ANCHOR_RE = re.compile(r"\s*XTERM\d*X?\s*", re.IGNORECASE)
_WORD_CHAR_CLASS = (
    r"A-Za-z0-9_"
    r"\u00C0-\u024F\u1E00-\u1EFF"
    r"\u0370-\u03FF\u1F00-\u1FFF"
    r"\u0400-\u04FF"
    r"\u0530-\u058F"
    r"\u0900-\u0D7F"
    r"\u10A0-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F"
)
_ALPHABETIC_WORD_RE = re.compile(rf"^[{_WORD_CHAR_CLASS}\s\-\.\+/]+$")


def _sanitize_lang_slug(lang_code: str, default: str = "my") -> str:
    """Restrict language code used in glossary filenames to safe slug characters (prevent traversal)."""
    cleaned = re.sub(r"[^a-z0-9_-]", "", (lang_code or "").strip().lower())
    return cleaned or default


def get_glossary_path_for_lang(
    lang_code: str,
    data_dir: Path | None = None,
) -> Path:
    """Return strictly per-language isolated glossary JSON path: ``<data_dir>/glossaries/<lang>.json``."""
    code = _sanitize_lang_slug(lang_code, default="my")
    base_dir = Path(data_dir) if data_dir is not None else get_user_data_dir()
    return base_dir / "glossaries" / f"{code}.json"


def get_glossary_path_for_pair(
    local_lang: str,
    remote_lang: str,
    data_dir: Path | None = None,
) -> Path:
    """Return pair-isolated glossary JSON path (`glossary.json` for zh<->my; sorted pair otherwise)."""
    loc = _sanitize_lang_slug(local_lang, default="zh")
    rem = _sanitize_lang_slug(remote_lang, default="my")
    base_dir = Path(data_dir) if data_dir is not None else get_user_data_dir()
    if {loc, rem} == {"zh", "my"}:
        return base_dir / "glossary.json"
    pair_key = "_".join(sorted((loc, rem)))
    return base_dir / "glossaries" / f"glossary_{pair_key}.json"


def _default_entries_for_lang(lang_code: str) -> list[GlossaryEntry]:
    """Load isolated default glossary entries strictly from the target LanguagePack."""
    code = (lang_code or "").strip().lower()
    if not code:
        return []
    try:
        from ..languages.registry import get_language_pack

        pack = get_language_pack(code)
        return [
            GlossaryEntry(src, tgt, direction, enabled, note)
            for src, tgt, direction, enabled, note in pack.default_glossary_entries
        ]
    except KeyError:
        return []


def _is_boundary_word_term(term: str) -> bool:
    """Return True when term consists of Latin/Cyrillic/ASCII word characters needing word boundaries."""
    return bool(term) and bool(_ALPHABETIC_WORD_RE.match(term)) and any(ch.isalnum() for ch in term)


def strip_residual_anchors(text: str) -> str:
    """Strict sanitization invariant: remove any leaked or partial XTERM anchor tokens."""
    if not text:
        return ""
    cleaned = _RESIDUAL_ANCHOR_RE.sub(" ", text)
    cleaned = re.sub(r"\s+([၊။,.!?])", r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class GlossaryStore:
    """Thread-safe directional glossary store with JSON persistence and pivot-safe anchor helpers."""

    def __init__(self, entries: Iterable[GlossaryEntry] | None = None):
        self._lock = threading.RLock()
        if entries is None:
            self._entries: list[GlossaryEntry] = [
                GlossaryEntry(e.src_term, e.tgt_term, e.direction, e.enabled, e.note)
                for e in DEFAULT_GLOSSARY_ENTRIES
            ]
        else:
            self._entries = list(entries)

    @classmethod
    def for_language(
        cls,
        lang_code: str,
        *,
        local_lang: str = "zh",
        data_dir: Path | None = None,
    ) -> "GlossaryStore":
        """Load the strictly per-language isolated glossary ``data/glossaries/<lang>.json``.

        - Never leaks another language's entries or Burmese defaults into non-Burmese languages.
        - For Burmese (``my``) only, falls back to legacy ``data/glossary.json`` if ``glossaries/my.json``
          does not yet exist so existing user terms migrate seamlessly.
        """
        code = (lang_code or "my").strip().lower() or "my"
        loc = (local_lang or "zh").strip().lower() or "zh"
        lang_path = get_glossary_path_for_lang(code, data_dir=data_dir)
        if lang_path.exists():
            return cls.load_json(lang_path, default_if_missing_or_corrupt=False)

        # Clean one-way legacy fallback (read-only) for pre-v0.4.0 pair files
        legacy_pair_path = get_glossary_path_for_pair(loc, code, data_dir=data_dir)
        if legacy_pair_path.exists():
            return cls.load_json(legacy_pair_path, default_if_missing_or_corrupt=False)

        defaults = _default_entries_for_lang(code)
        return cls(entries=defaults)

    @classmethod
    def for_pair(
        cls,
        local_lang: str,
        remote_lang: str,
        data_dir: Path | None = None,
    ) -> "GlossaryStore":
        """Load the isolated glossary for a language pair.

        Checks the per-language file ``data/glossaries/<remote>.json`` first, then legacy
        pair file (`glossary.json` for zh<->my or `glossaries/glossary_<a>_<b>.json`), and
        finally defaults from the remote LanguagePack (so non-Burmese languages never inherit
        Burmese defaults).
        """
        loc = (local_lang or "zh").strip().lower() or "zh"
        rem = (remote_lang or "my").strip().lower() or "my"
        is_zh_my = {loc, rem} == {"zh", "my"}

        lang_path = get_glossary_path_for_lang(rem, data_dir=data_dir)
        if lang_path.exists():
            return cls.load_json(lang_path, default_if_missing_or_corrupt=False)

        path = get_glossary_path_for_pair(loc, rem, data_dir=data_dir)
        if path.exists():
            return cls.load_json(path, default_if_missing_or_corrupt=is_zh_my)
        if is_zh_my:
            return cls(entries=_default_entries_for_lang("my") or list(DEFAULT_GLOSSARY_ENTRIES))
        return cls(entries=_default_entries_for_lang(rem))

    def list_entries(self, direction: GlossaryDirection | str | None = None, enabled_only: bool = False) -> list[GlossaryEntry]:
        dir_val = normalize_glossary_direction(direction) if direction else None
        with self._lock:
            out: list[GlossaryEntry] = []
            for e in self._entries:
                if dir_val and e.normalized_direction() != dir_val:
                    continue
                if enabled_only and not e.enabled:
                    continue
                out.append(GlossaryEntry(e.src_term, e.tgt_term, e.normalized_direction(), e.enabled, e.note))
            return out

    def set_entries(self, entries: Iterable[GlossaryEntry]) -> None:
        with self._lock:
            self._entries = [
                GlossaryEntry(
                    src_term=e.src_term.strip(),
                    tgt_term=e.tgt_term.strip(),
                    direction=e.normalized_direction(),
                    enabled=bool(e.enabled),
                    note=e.note.strip(),
                )
                for e in entries
                if e.src_term.strip() and e.tgt_term.strip()
            ]

    def add_entry(self, entry: GlossaryEntry) -> None:
        with self._lock:
            self._entries.append(
                GlossaryEntry(
                    src_term=entry.src_term.strip(),
                    tgt_term=entry.tgt_term.strip(),
                    direction=entry.normalized_direction(),
                    enabled=bool(entry.enabled),
                    note=entry.note.strip(),
                )
            )

    def reset_defaults(self, lang_code: str | None = None) -> None:
        with self._lock:
            if lang_code is not None:
                self._entries = _default_entries_for_lang(lang_code)
            else:
                self._entries = [
                    GlossaryEntry(e.src_term, e.tgt_term, e.direction, e.enabled, e.note)
                    for e in DEFAULT_GLOSSARY_ENTRIES
                ]

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = [
                {
                    "src_term": e.src_term,
                    "tgt_term": e.tgt_term,
                    "direction": e.normalized_direction(),
                    "enabled": bool(e.enabled),
                    "note": e.note,
                }
                for e in self._entries
            ]
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_json(
        cls,
        path: Path,
        *,
        default_if_missing_or_corrupt: bool = True,
    ) -> "GlossaryStore":
        if not path.exists():
            return cls() if default_if_missing_or_corrupt else cls(entries=[])
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                loaded = [
                    GlossaryEntry(
                        src_term=str(item["src_term"]),
                        tgt_term=str(item["tgt_term"]),
                        direction=str(item.get("direction", "zh->my")),
                        enabled=bool(item.get("enabled", True)),
                        note=str(item.get("note", "")),
                    )
                    for item in raw
                    if isinstance(item, dict) and item.get("src_term") and item.get("tgt_term")
                ]
                return cls(loaded)
        except Exception:
            pass
        return cls() if default_if_missing_or_corrupt else cls(entries=[])

    def protect_terms(
        self,
        text: str,
        direction: GlossaryDirection | str = GlossaryDirection.ZH_TO_MY,
    ) -> tuple[str, dict[str, GlossaryEntry]]:
        """Replace enabled directional glossary spans with XTERM{i}X anchors before MT."""
        if not text:
            return "", {}
        rules = sorted(
            self.list_entries(direction, enabled_only=True),
            key=lambda e: len(e.src_term),
            reverse=True,
        )
        if not rules:
            return text, {}

        # Find all non-overlapping matches longest-first
        matches: list[tuple[int, int, GlossaryEntry]] = []
        occupied = [False] * len(text)
        for rule in rules:
            term = rule.src_term
            if _is_boundary_word_term(term):
                pat = re.compile(
                    rf"(?<![{_WORD_CHAR_CLASS}]){re.escape(term)}(?![{_WORD_CHAR_CLASS}])",
                    re.IGNORECASE,
                )
                for m in pat.finditer(text):
                    idx, end = m.span()
                    if not any(occupied[idx:end]):
                        for pos in range(idx, end):
                            occupied[pos] = True
                        matches.append((idx, end, rule))
            else:
                start = 0
                while True:
                    idx = text.find(term, start)
                    if idx < 0:
                        break
                    end = idx + len(term)
                    if not any(occupied[idx:end]):
                        for pos in range(idx, end):
                            occupied[pos] = True
                        matches.append((idx, end, rule))
                    start = end

        if not matches:
            return text, {}

        matches.sort(key=lambda item: item[0])
        out_parts: list[str] = []
        anchor_map: dict[str, GlossaryEntry] = {}
        cursor = 0
        for idx_num, (start, end, rule) in enumerate(matches):
            if start > cursor:
                out_parts.append(text[cursor:start])
            token = f"XTERM{idx_num}X"
            anchor_map[token] = rule
            out_parts.append(f" {token} ")
            cursor = end
        if cursor < len(text):
            out_parts.append(text[cursor:])

        masked = re.sub(r"\s+", " ", "".join(out_parts)).strip()
        return masked, anchor_map

    def protect_zh_terms(self, zh_text: str) -> tuple[str, dict[str, GlossaryEntry]]:
        """Replace enabled zh->my glossary spans with XTERM{i}X anchors before NLLB two-hop MT."""
        return self.protect_terms(zh_text, GlossaryDirection.ZH_TO_MY)

    @staticmethod
    def verify_anchors(text: str, anchor_map: dict[str, GlossaryEntry]) -> bool:
        """Verify every inserted anchor token survived NLLB hops cleanly (exact 1:1 count)."""
        if not anchor_map:
            return True
        for token in anchor_map:
            if text.count(token) != 1:
                return False
        found_any = re.findall(r"XTERM\d*X?", text, flags=re.IGNORECASE)
        return len(found_any) == len(anchor_map)

    def apply_protected_terms(
        self,
        translated_text: str,
        anchor_map: dict[str, GlossaryEntry],
    ) -> tuple[str, list[str], bool]:
        """Restore protected glossary terms if anchors survived cleanly; otherwise signal fallback."""
        if not anchor_map:
            return strip_residual_anchors(translated_text), [], True
        if not self.verify_anchors(translated_text, anchor_map):
            return strip_residual_anchors(translated_text), [], False

        result = translated_text
        hits: list[str] = []
        for token, entry in anchor_map.items():
            result = result.replace(token, f" {entry.tgt_term} ")
            hits.append(f"{entry.src_term}->{entry.tgt_term}")
        return strip_residual_anchors(result), hits, True

    def apply_boundary_replacements(
        self,
        text: str,
        direction: GlossaryDirection | str,
    ) -> tuple[str, list[str]]:
        """Apply boundary-safe directional replacements (e.g., en->my or my->zh)."""
        if not text:
            return "", []
        rules = sorted(
            self.list_entries(direction, enabled_only=True),
            key=lambda e: len(e.src_term),
            reverse=True,
        )
        out = text
        hits: list[str] = []
        for rule in rules:
            src = rule.src_term
            if _is_boundary_word_term(src):
                pat = re.compile(
                    rf"(?<![{_WORD_CHAR_CLASS}]){re.escape(src)}(?![{_WORD_CHAR_CLASS}])",
                    re.IGNORECASE,
                )
            else:
                pat = re.compile(re.escape(src))
            new_out, count = pat.subn(lambda _m, r=rule.tgt_term: r, out)
            if count > 0:
                out = new_out
                hits.append(f"{rule.src_term}->{rule.tgt_term}")
        out = strip_residual_anchors(out)
        return out, hits

    def apply_asr_corrections(self, text: str, lang_code: str) -> tuple[str, list[str]]:
        """Apply strictly per-language ``<lang>-><lang>`` ASR phonetic correction rules."""
        code = (lang_code or "").strip().lower()
        if not text or not code:
            return text or "", []
        if code == "my":
            return self.apply_myanmar_asr_corrections(text)
        direction_key = f"{code}->{code}"
        return self.apply_boundary_replacements(text, direction_key)

    def apply_myanmar_asr_corrections(self, text: str) -> tuple[str, list[str]]:
        """Apply enabled my->my ASR phonetic correction rules across syllable-spaced or merged Burmese.

        Because Myanmar ASR outputs space-separated syllables (e.g. 'တင်း နော်'), rules written in
        either merged form ('တင်းနော်') or spaced form ('တင်း နော်') match flexibly while preserving
        surrounding syllable spacing for downstream clause splitting.
        """
        if not text:
            return "", []
        rules = sorted(
            self.list_entries(GlossaryDirection.MY_ASR_FIX, enabled_only=True),
            key=lambda e: len(e.src_term.replace(" ", "")),
            reverse=True,
        )
        if not rules:
            return text, []

        out = text
        hits: list[str] = []
        for rule in rules:
            compact_src = re.sub(r"\s+", "", rule.src_term)
            if not compact_src:
                continue
            # Allow optional whitespace between Burmese codepoints so 'တင်းနော်' matches 'တင်း နော်'
            pat_str = r"\s*".join(re.escape(ch) for ch in compact_src)
            pat = re.compile(pat_str)
            # Pad replacement slightly when input is syllable-spaced so adjacent syllables stay separated
            is_spaced = " " in out
            repl = f" {rule.tgt_term} " if is_spaced else rule.tgt_term
            new_out, count = pat.subn(lambda _m, r=repl: r, out)
            if count > 0:
                out = re.sub(r"\s+", " ", new_out).strip() if is_spaced else new_out
                hits.append(f"{rule.src_term}->{rule.tgt_term}")
        return out, hits
