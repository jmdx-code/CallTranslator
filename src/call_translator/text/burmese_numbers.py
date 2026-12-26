"""Spoken-Myanmar number, currency, time, tag expansion, and ASR syllable merger."""

from __future__ import annotations

import re
import unicodedata

_MY_DIGITS: dict[int, str] = {
    0: "သုည",
    1: "တစ်",
    2: "နှစ်",
    3: "သုံး",
    4: "လေး",
    5: "ငါး",
    6: "ခြောက်",
    7: "ခုနစ်",
    8: "ရှစ်",
    9: "ကိုး",
}

_MY_TO_ASCII_DIGIT = str.maketrans("၀၁၂၃၄၅၆၇၈၉", "0123456789")

_LATIN_LETTER_TO_MY: dict[str, str] = {
    "A": "အေ",
    "B": "ဘီ",
    "C": "စီ",
    "D": "ဒီ",
    "E": "အီး",
    "F": "အက်ဖ်",
    "G": "ဂျီ",
    "H": "အိတ်ချ်",
    "I": "အိုင်",
    "J": "ဂျေ",
    "K": "ကေ",
    "L": "အယ်လ်",
    "M": "အမ်",
    "N": "အန်",
    "O": "အို",
    "P": "ပီ",
    "Q": "ကျူ",
    "R": "အာ",
    "S": "အက်စ်",
    "T": "တီ",
    "U": "ယူ",
    "V": "ဗီ",
    "W": "ဒဗလျူ",
    "X": "အက်စ်",
    "Y": "ဝိုင်",
    "Z": "ဇက်",
}

_NUM_CORE = r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?"

_CURRENCY_PREFIX_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"(?<!\d)([+-])?(?:US\$|\$|USD|美元|အမေရိကန်ဒေါ်လာ|ဒေါ်လာ)\s*({_NUM_CORE})", re.IGNORECASE), "ဒေါ်လာ"),
    (re.compile(rf"(?<!\d)([+-])?(?:¥|￥|RMB|CNY|元|ယွမ်)\s*({_NUM_CORE})", re.IGNORECASE), "ယွမ်"),
    (re.compile(rf"(?<!\d)([+-])?(?:MMK|Ks\.?|ကျပ်)\s*({_NUM_CORE})", re.IGNORECASE), "ကျပ်"),
)

_CURRENCY_SUFFIX_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"({_NUM_CORE})\s*(?:US\$|\$|USD|美元|အမေရိကန်ဒေါ်လာ|ဒေါ်လာ)", re.IGNORECASE), "ဒေါ်လာ"),
    (re.compile(rf"({_NUM_CORE})\s*(?:¥|￥|RMB|CNY|元|ယွမ်)", re.IGNORECASE), "ယွမ်"),
    (re.compile(rf"({_NUM_CORE})\s*(?:MMK|Ks\.?|ကျပ်)", re.IGNORECASE), "ကျပ်"),
)

_PERCENT_RE = re.compile(rf"({_NUM_CORE})\s*%")
_TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_HYPHEN_PHONE_ID_RE = re.compile(r"(?<![A-Za-z\d.])(\d{1,5}(?:-\d{1,8}){2,}|0\d{1,4}(?:-\d{2,8})+)(?![A-Za-z\d.])")
_ALNUM_TAG_RE = re.compile(r"(?<![A-Za-z])([A-Za-z]{1,6})[-_]?(\d+[A-Za-z\d]*)(?![A-Za-z\d])")
_STANDALONE_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])")
_NUMBER_RE = re.compile(rf"(?<![A-Za-z\d])({_NUM_CORE})(?![A-Za-z\d])")

_MERGE_MY_SPACE_RE = re.compile(r"(?<=[\u1000-\u109F])\s+(?=[\u1000-\u109F])")
_PUNCT_BEFORE_SPACE_RE = re.compile(r"\s+([၊။])")
_PUNCT_AFTER_SPACE_RE = re.compile(r"([၊။])(?=[^\s])")

# SOV-safe spoken Burmese clause-boundary tables (tuned on real multi-speaker call recordings).
_MY_FINAL_VERBAL_OR_Q = frozenset({"လဲ", "လား", "တယ်", "မယ်", "ဘူး", "ပြီ", "နဲ့"})
_MY_CONTINUATION_NEXT = frozenset({
    "တဲ့", "သော", "မှ", "ကို", "က", "မှာ", "ရဲ့", "၏", "ဆို", "လို့", "တာ",
    "မ", "ဘူး", "လား", "နော်", "ပေါ့", "ပါ", "ဗျ", "ဗျာ", "ရှင်", "လဲ", "လေ",
    "ပြီး", "ရင်", "တော့", "နဲ့", "တွေ", "များ",
})
_MY_MERGED_CLAUSE_END_RE = re.compile(
    r"(ပေါ့နော်|ပေါ့လား|မဟုတ်ဘူး|ဟုတ်တယ်မလား|ဘယ်ကလာလဲ|စောင့်နေတယ်|ဖြစ်တယ်|နေတယ်|ပါတယ်|ရှိလား|မလဲ)"
    r"(?![လားနော်ပေါ့ပါဗျရှင်တဲ့သောမှကိုကမှာရဲ့ဆိုလို့တာပြီးရင်တော့])"
)


def normalize_myanmar_digits(text: str) -> str:
    """Normalize NFC Unicode and convert Burmese digits (၀-၉) to ASCII (0-9)."""
    return unicodedata.normalize("NFC", text or "").translate(_MY_TO_ASCII_DIGIT)


def merge_burmese_syllables(text: str) -> str:
    """Join syllable-spaced Myanmar ASR output into cohesive words for MT/display."""
    s = unicodedata.normalize("NFC", text or "").strip()
    if not s:
        return ""
    s = _MERGE_MY_SPACE_RE.sub("", s)
    s = _PUNCT_BEFORE_SPACE_RE.sub(r"\1", s)
    s = _PUNCT_AFTER_SPACE_RE.sub(r"\1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_burmese_clauses(
    raw_text: str,
    *,
    min_total_syllables: int = 14,
    min_clause_syllables: int = 6,
) -> list[str]:
    """Split long colloquial Burmese (raw ASR syllables or merged text) into SOV-safe clauses.

    Prevents NLLB-200 from emitting early EOS and truncating the second half of long
    unpunctuated spoken Burmese utterances, while keeping short/medium utterances whole
    so clause-final verbs and negations remain intact.
    """
    raw = unicodedata.normalize("NFC", raw_text or "").strip()
    if not raw:
        return []

    if "။" in raw:
        parts = [p.strip() for p in raw.split("။") if p.strip()]
        out: list[str] = []
        for part in parts:
            out.extend(
                split_burmese_clauses(
                    part,
                    min_total_syllables=min_total_syllables,
                    min_clause_syllables=min_clause_syllables,
                )
            )
        return out

    tokens = raw.split()
    is_syllable_spaced = len(tokens) >= 4 and (sum(len(t) for t in tokens) / len(tokens)) <= 6.5

    if is_syllable_spaced:
        if len(tokens) < min_total_syllables:
            return [merge_burmese_syllables(raw)]

        clauses: list[str] = []
        buf: list[str] = []
        n = len(tokens)
        for i, tok in enumerate(tokens):
            buf.append(tok)
            nxt = tokens[i + 1] if i + 1 < n else ""
            nxt2 = tokens[i + 2] if i + 2 < n else ""
            prev = tokens[i - 1] if i > 0 else ""

            rem = n - (i + 1)
            if rem < 4 or len(buf) < min_clause_syllables:
                continue

            is_compound_end = (
                (tok in {"နော်", "လား", "ပေါ့", "ဗျာ", "ရှင်"} and prev in (_MY_FINAL_VERBAL_OR_Q | {"ပေါ့", "မ", "ပါ"}))
                or (tok == "ဘူး" and prev in {"ဟုတ်", "နိုင်", "ရ", "ရှိ", "သိ", "မ"})
            )
            is_strong_end = (
                tok in {"လဲ", "လား", "တယ်", "မယ်", "ဘူး", "ပြီ"}
                and nxt not in _MY_CONTINUATION_NEXT
            )
            starts_new_clause = (
                (nxt + nxt2) in {"ဒါကြောင့်", "ဒါပေ", "အဲ့ဒါ", "အဲဒါ"}
                and tok not in {"မ", "အ", "တစ်"}
            )

            if (is_compound_end and nxt not in _MY_CONTINUATION_NEXT) or is_strong_end or starts_new_clause:
                clauses.append(merge_burmese_syllables(" ".join(buf)))
                buf = []

        if buf:
            tail = merge_burmese_syllables(" ".join(buf))
            if clauses and len(buf) <= 3:
                clauses[-1] = clauses[-1] + tail
            else:
                clauses.append(tail)
        return [c for c in clauses if c]

    merged = merge_burmese_syllables(raw)
    if len(merged) < 55:
        return [merged]

    parts_merged: list[str] = []
    start = 0
    for m in _MY_MERGED_CLAUSE_END_RE.finditer(merged):
        end = m.end()
        if end - start >= 20 and len(merged) - end >= 12:
            parts_merged.append(merged[start:end].strip())
            start = end
    if start < len(merged):
        rem_text = merged[start:].strip()
        if parts_merged and len(rem_text) < 10:
            parts_merged[-1] += rem_text
        elif rem_text:
            parts_merged.append(rem_text)
    return parts_merged or [merged]


def int_to_burmese_words(n: int) -> str:
    """Convert an integer (including negative, 0-99,999,999) into spoken Burmese words."""
    if n < 0:
        return "အနှုတ် " + int_to_burmese_words(-n)
    if n < 10:
        return _MY_DIGITS[n]
    if n >= 100_000_000:
        return " ".join(_MY_DIGITS[int(ch)] for ch in str(n))

    parts: list[str] = []
    units = (
        (100_000, "သိန်း"),
        (10_000, "သောင်း"),
        (1_000, "ထောင်"),
        (100, "ရာ"),
        (10, "ဆယ်"),
    )
    rem = n
    for val, label in units:
        q, rem = divmod(rem, val)
        if q > 0:
            if val == 100_000 and q >= 10:
                parts.append(int_to_burmese_words(q) + label)
            else:
                parts.append(_MY_DIGITS[q] + label)
    if rem > 0:
        parts.append(_MY_DIGITS[rem])
    return "".join(parts)


def _spell_digits(digit_str: str) -> str:
    return " ".join(_MY_DIGITS[int(ch)] for ch in digit_str if ch.isdigit())


def _number_token_to_burmese(raw_token: str, *, allow_large_currency: bool = False) -> str:
    cleaned = raw_token.replace(",", "").strip()
    if not cleaned:
        return ""

    neg_prefix = ""
    if cleaned.startswith("-"):
        neg_prefix = "အနှုတ် "
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:]

    if "." in cleaned:
        left, right = cleaned.split(".", 1)
        left_words = int_to_burmese_words(int(left)) if left else _MY_DIGITS[0]
        right_words = _spell_digits(right)
        if right_words:
            return f"{neg_prefix}{left_words} ဒသမ {right_words}"
        return f"{neg_prefix}{left_words}"

    digits = re.sub(r"\D", "", cleaned)
    if not digits:
        return ""

    if len(digits) > 1 and digits.startswith("0"):
        return f"{neg_prefix}{_spell_digits(digits)}"

    if not allow_large_currency and len(digits) >= 7:
        return f"{neg_prefix}{_spell_digits(digits)}"

    return f"{neg_prefix}{int_to_burmese_words(int(digits))}"


def _spell_latin_and_digits(token: str) -> str:
    out: list[str] = []
    for ch in token:
        if ch.isalpha():
            up = ch.upper()
            out.append(_LATIN_LETTER_TO_MY.get(up, up))
        elif ch.isdigit():
            out.append(_MY_DIGITS[int(ch)])
    return " ".join(out)


def expand_burmese_numbers_and_tags(text: str) -> str:
    """Convert currencies, times, percentages, numbers, and ASCII tags into spoken Myanmar."""
    s = normalize_myanmar_digits(text)
    if not s.strip():
        return ""

    # 1. Currency prefix & suffix (including negative prefix e.g. '-$12.50' and Burmese-prefix e.g. 'ဒေါ်လာ 3500')
    def _repl_prefix_curr(m: re.Match[str], uw: str) -> str:
        sign = m.group(1) or ""
        num_str = m.group(2)
        if sign == "-" and not num_str.startswith(("-", "+")):
            num_str = "-" + num_str
        return f" {_number_token_to_burmese(num_str, allow_large_currency=True)} {uw} "

    for pattern, unit_word in _CURRENCY_PREFIX_PATTERNS:
        s = pattern.sub(lambda m, uw=unit_word: _repl_prefix_curr(m, uw), s)
    for pattern, unit_word in _CURRENCY_SUFFIX_PATTERNS:
        s = pattern.sub(
            lambda m, uw=unit_word: f" {_number_token_to_burmese(m.group(1), allow_large_currency=True)} {uw} ",
            s,
        )

    # 2. Clock times (e.g. 8:30 -> ရှစ် နာရီ သုံးဆယ် မိနစ်, 14:00 -> တစ်ဆယ်လေး နာရီ)
    def _repl_time(m: re.Match[str]) -> str:
        hh = int(m.group(1))
        mm = int(m.group(2))
        if mm == 0:
            return f" {int_to_burmese_words(hh)} နာရီ "
        return f" {int_to_burmese_words(hh)} နာရီ {int_to_burmese_words(mm)} မိနစ် "

    s = _TIME_RE.sub(_repl_time, s)

    # 2.5. Hyphenated phone/ID strings (e.g. 09-123-456789) digit-by-digit before negative-number regex
    s = _HYPHEN_PHONE_ID_RE.sub(
        lambda m: f" {_spell_digits(re.sub(r'\D', '', m.group(1)))} ",
        s,
    )

    # 3. Percentages (15% -> တစ်ဆယ်ငါး ရာခိုင်နှုန်း)
    s = _PERCENT_RE.sub(
        lambda m: f" {_number_token_to_burmese(m.group(1))} ရာခိုင်နှုန်း ",
        s,
    )

    # 4. Alphanumeric tags (e.g. A200 -> အေ နှစ် သုည သုည)
    s = _ALNUM_TAG_RE.sub(
        lambda m: f" {_spell_latin_and_digits(m.group(1) + m.group(2))} ",
        s,
    )

    # 5. Standalone Latin letters (e.g. 'A' -> 'အေ')
    s = _STANDALONE_LETTER_RE.sub(
        lambda m: f" {_LATIN_LETTER_TO_MY.get(m.group(1).upper(), m.group(1))} ",
        s,
    )

    # 6. Remaining numbers (negatives, decimals, long IDs/phones, integers)
    s = _NUMBER_RE.sub(
        lambda m: f" {_number_token_to_burmese(m.group(1))} ",
        s,
    )

    # Clean whitespace while preserving Myanmar punctuation spacing
    s = _PUNCT_BEFORE_SPACE_RE.sub(r"\1", s)
    s = _PUNCT_AFTER_SPACE_RE.sub(r"\1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_for_mms_tts(text: str, valid_chars: set[str]) -> str:
    """Normalize text into spoken Burmese filtered strictly to mms-tts-mya vocabulary."""
    expanded = expand_burmese_numbers_and_tags(text)
    expanded = expanded.replace("၊", " ").replace("။", " ")
    cleaned = "".join(ch if (ch in valid_chars or ch == " ") else " " for ch in expanded)
    return re.sub(r"\s+", " ", cleaned).strip()
