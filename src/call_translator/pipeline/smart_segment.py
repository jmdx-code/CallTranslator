"""Zero-latency (0ms) pure-Python smart sentence segmentation, Commit-and-Tail planning,
proportional source alignment, and locked-prefix deduplication for CallTranslator v0.4.7.

Zero PyTorch imports, zero external dependencies.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

# Sentence-ending punctuation characters (CJK, Latin, Myanmar, Armenian, Indic danda, Greek)
# Note: ellipsis (… / ...) is NON-terminal; ASCII ';' is only terminal when lang=='el'.
_TERMINAL_PUNCT = frozenset("。？！.?!။\u0589\u0964\u0965\u037e")
# Closing quotes / brackets that legally trail terminal punctuation
_CLOSING_WRAP = frozenset("”」』’\"）)】》〉]»«“")
# Opening -> allowed closing quote/bracket characters for quote-aware splitting
# Note: „ closes with “ (German) OR ” (HU/RO/PL/CS/SK/SL/HR); »...« handles SV/DA/DE reverse guillemets.
_OPEN_TO_CLOSE_SET: dict[str, frozenset[str]] = {
    "“": frozenset("”"),
    "„": frozenset("“”"),
    "«": frozenset("»"),
    "»": frozenset("«"),
    "「": frozenset("」"),
    "『": frozenset("』"),
    "‘": frozenset("’"),
    "（": frozenset("）"),
    "(": frozenset(")"),
    "【": frozenset("】"),
    "《": frozenset("》"),
    "[": frozenset("]"),
}
_CLOSE_CHARS = frozenset().union(*_OPEN_TO_CLOSE_SET.values())

# Common Latin abbreviations that end with '.' without terminating a sentence
_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[\"“„«])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|e\.g|i\.e|No|Fig|Eq|Vol|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|U\.S|U\.K|a\.m|p\.m)\.$",
    re.IGNORECASE,
)

# Languages whose orthography does not separate words with ASCII spaces
_UNSPACED_LANGS = frozenset({"my", "ja", "zh", "zh-cn", "zh-tw", "yue", "th", "km", "lo"})

# Punctuation preferred when snapping proportional source splits
_SRC_SNAP_PUNCT = frozenset("။၊。！？.?!;；，,、 \t")

# Punctuation/spaces to strip when normalizing for overlap checks
_NORM_STRIP_RE = re.compile(r"[\s，,。\.！!？\?；;：:、…\"'“”„«»‘’「」『』（）()【】《》\[\]—\-·\u0589\u0964\u0965\u037e]+")
_LEADING_ORPHAN_PUNCT_RE = re.compile(r"^[\s，,。\.！!？\?；;：:、…—\-·\u0589\u0964\u0965\u037e]+")


def _is_cjk_or_unspaced_text(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if (0x4E00 <= o <= 0x9FFF) or (0x3040 <= o <= 0x30FF) or (0x1000 <= o <= 0x109F) or (0x0E00 <= o <= 0x0E7F):
            return True
    return False


def _join_pieces(left: str, right: str) -> str:
    l = (left or "").strip()
    r = (right or "").strip()
    if not l:
        return r
    if not r:
        return l
    if _is_cjk_or_unspaced_text(l) or _is_cjk_or_unspaced_text(r):
        return f"{l}{r}"
    return f"{l} {r}"


def _terminal_set_for_lang(lang: str = "") -> frozenset[str]:
    if (lang or "").strip().lower() == "el":
        return _TERMINAL_PUNCT | frozenset(";")
    return _TERMINAL_PUNCT


def has_terminal_punctuation(text: str, *, lang: str = "") -> bool:
    """Return True when `text` ends with terminal sentence punctuation (allowing trailing quotes/brackets)."""
    s = (text or "").strip()
    if not s:
        return False
    i = len(s) - 1
    while i >= 0 and s[i] in _CLOSING_WRAP:
        i -= 1
    if i < 0:
        return False
    ch = s[i]
    term_set = _terminal_set_for_lang(lang)
    if ch not in term_set:
        return False
    if ch == ".":
        # Trailing ASCII ellipsis ('..' / '...') indicates an unfinished/trailing thought -> non-terminal
        if i >= 1 and s[i - 1] == ".":
            return False
        prefix = s[: i + 1]
        if _ABBREV_RE.search(prefix):
            return False
        # Single "." right after a digit like "1." is guarded
        if i >= 1 and s[i - 1].isdigit():
            return False
    return True


def _is_decimal_dot(s: str, idx: int) -> bool:
    if idx <= 0 or idx >= len(s) - 1:
        return False
    return s[idx - 1].isdigit() and s[idx + 1].isdigit()


def _is_abbreviation_dot(s: str, idx: int) -> bool:
    if s[idx] != ".":
        return False
    window = s[max(0, idx - 12) : idx + 1]
    return bool(_ABBREV_RE.search(window))


def split_into_sentences_and_tail(
    text: str,
    *,
    min_sentence_chars: int = 10,
    lang: str = "",
) -> tuple[list[str], str]:
    """Split text into `(complete_sentences, trailing_unfinished_tail)` respecting quotes, decimals & abbrevs.

    Tiny complete shards (< `min_sentence_chars`) are merged with adjacent complete sentences so
    short interjections like '嗯。' or '好！' never become awkward standalone subtitle cards.
    Complete sentences are NEVER demoted into `tail`.
    """
    s = (text or "").strip()
    if not s:
        return [], ""

    term_set = _terminal_set_for_lang(lang)
    raw_sentences: list[str] = []
    n = len(s)
    start = 0
    stack: list[frozenset[str]] = []
    in_ascii_dquote = False
    i = 0

    while i < n:
        ch = s[i]
        # Track paired quotes & brackets so we don't split inside quoted speech
        if ch == '"':
            was_open = in_ascii_dquote
            in_ascii_dquote = not in_ascii_dquote
            if (
                was_open
                and not stack
                and not in_ascii_dquote
                and i > start
                and s[i - 1] in term_set
                and not (s[i - 1] == "." and i >= 2 and s[i - 2] == ".")
            ):
                j = i + 1
                while j < n and s[j] in term_set:
                    if s[j] == "." and ((j + 1 < n and s[j + 1] == ".") or (j > 0 and s[j - 1] == ".")):
                        break
                    j += 1
                seg = s[start:j].strip()
                if seg:
                    raw_sentences.append(seg)
                start = j
                while start < n and s[start].isspace():
                    start += 1
                i = start
                continue
            i += 1
            continue
        # Check active closing quote BEFORE _OPEN_TO_CLOSE_SET so ambiguous/reverse quotes („...“, „...”, »...«) pop cleanly
        if stack and ch in stack[-1]:
            stack.pop()
            closed_outer = not stack and not in_ascii_dquote
            if (
                closed_outer
                and i > start
                and s[i - 1] in term_set
                and not (s[i - 1] == "." and i >= 2 and s[i - 2] == ".")
            ):
                j = i + 1
                while j < n and s[j] in term_set:
                    if s[j] == "." and ((j + 1 < n and s[j + 1] == ".") or (j > 0 and s[j - 1] == ".")):
                        break
                    j += 1
                seg = s[start:j].strip()
                if seg:
                    raw_sentences.append(seg)
                start = j
                while start < n and s[start].isspace():
                    start += 1
                i = start
                continue
            i += 1
            continue
        if ch in _OPEN_TO_CLOSE_SET:
            stack.append(_OPEN_TO_CLOSE_SET[ch])
            i += 1
            continue
        if ch in _CLOSE_CHARS:
            i += 1
            continue

        if ch in term_set and not stack and not in_ascii_dquote:
            if ch == ".":
                # ASCII ellipsis ('..' / '...') is NON-terminal: skip the entire dot run
                if (i + 1 < n and s[i + 1] == ".") or (i > 0 and s[i - 1] == "."):
                    while i < n and s[i] == ".":
                        i += 1
                    continue
                if _is_decimal_dot(s, i) or _is_abbreviation_dot(s, i):
                    i += 1
                    continue
            # Consume consecutive terminal punctuation (e.g. '?!', '？！')
            j = i + 1
            while j < n and s[j] in term_set:
                j += 1
            # Consume immediate closing quotes/brackets attached to this sentence ending
            while j < n and s[j] in _CLOSING_WRAP:
                if s[j] == '"' and in_ascii_dquote:
                    in_ascii_dquote = False
                elif stack and s[j] in stack[-1]:
                    stack.pop()
                j += 1
            seg = s[start:j].strip()
            if seg:
                raw_sentences.append(seg)
            start = j
            while start < n and s[start].isspace():
                start += 1
            i = start
            continue

        i += 1

    tail = s[start:].strip()
    if not raw_sentences:
        return [], tail

    # Merge tiny complete shards (< min_sentence_chars) into neighboring complete sentences
    min_len = max(1, int(min_sentence_chars))
    if len(raw_sentences) <= 1:
        return raw_sentences, tail

    merged: list[str] = []
    pending_lead = ""
    for sent in raw_sentences:
        cur = _join_pieces(pending_lead, sent) if pending_lead else sent
        pending_lead = ""
        if len(cur) < min_len:
            if merged:
                merged[-1] = _join_pieces(merged[-1], cur)
            else:
                pending_lead = cur
        else:
            merged.append(cur)
    if pending_lead:
        if merged:
            merged[-1] = _join_pieces(merged[-1], pending_lead)
        else:
            merged.append(pending_lead)

    return merged, tail


def _group_sentences(sentences: list[str], max_chars: int) -> list[str]:
    """Pack consecutive complete sentences into crisp balanced cards (<= max_chars when possible)."""
    if not sentences:
        return []
    limit = max(1, int(max_chars))
    cards: list[str] = []
    for sent in sentences:
        if not cards:
            cards.append(sent)
            continue
        cand = _join_pieces(cards[-1], sent)
        if len(cand) <= limit:
            cards[-1] = cand
        else:
            cards.append(sent)
    return cards


def plan_smart_resplit(
    text: str,
    *,
    single_card_max_chars: int = 38,
    min_sentence_chars: int = 10,
    lang: str = "",
) -> tuple[list[str], str]:
    """Plan Commit-and-Tail card partitioning for a refined Pass-2 output.

    Returns `(committed_cards, sliding_tail)`:
      - 1 complete sentence OR compact (<= `single_card_max_chars`) with NO unfinished tail:
        returns `([text], "")` (single clean merged card, locked).
      - Complete sentence(s) + non-empty unfinished tail (`len(tail) >= 3`):
        returns `(grouped_complete_cards, tail)` so complete sentences commit & lock and ONLY `tail`
        becomes the sliding tail for the next turn.
      - 2+ complete sentences, NO tail, and `len(text) > single_card_max_chars`:
        groups into crisp balanced committed cards with `tail = ""`.
      - Zero complete sentences (entire output is unfinished): returns `([], text)`.
    """
    s = (text or "").strip()
    if not s:
        return [], ""

    sentences, tail = split_into_sentences_and_tail(s, min_sentence_chars=min_sentence_chars, lang=lang)
    if not sentences:
        return [], tail or s

    # Fold tiny 1-2 char leftover tail onto last complete sentence to avoid 1-char sliding shards
    if tail and len(tail) < 3:
        sentences[-1] = _join_pieces(sentences[-1], tail)
        tail = ""

    if tail:
        return _group_sentences(sentences, single_card_max_chars), tail

    if len(sentences) == 1 or len(s) <= single_card_max_chars:
        return [s], ""

    return _group_sentences(sentences, single_card_max_chars), ""


def split_overlong_pass1(
    text: str,
    *,
    max_chars: int = 48,
    min_sentence_chars: int = 12,
    lang: str = "",
) -> tuple[list[str], str]:
    """Auto-split an overlong Pass-1 translation (> `max_chars`) at clean sentence boundaries (0ms).

    Returns `(committed_cards, tail)`:
      - Returns `([text], "")` if short (`<= max_chars`) or a single sentence with no real tail.
      - Otherwise splits cleanly into readable cards (<= `max_chars` when possible) plus optional
        trailing unfinished fragment `tail`.
    """
    s = (text or "").strip()
    if not s or len(s) <= max_chars:
        return ([s] if s else []), ""

    sentences, tail = split_into_sentences_and_tail(s, min_sentence_chars=min_sentence_chars, lang=lang)
    if not sentences:
        return [s], ""

    if tail and len(tail) < 3:
        sentences[-1] = _join_pieces(sentences[-1], tail)
        tail = ""

    if len(sentences) == 1 and not tail:
        return [s], ""

    grouped = _group_sentences(sentences, max_chars)
    if not tail and len(grouped) <= 1:
        return [s], ""
    return grouped, tail


def _is_non_breaking_cluster_char(ch: str) -> bool:
    """Return True if `ch` must NOT start a new split chunk (combining mark / Myanmar vowel / virama)."""
    o = ord(ch)
    # Myanmar dependent vowels, medials, asat, virama, tone marks, extensions
    if (
        (0x102B <= o <= 0x103F)
        or (0x1056 <= o <= 0x1059)
        or (0x105E <= o <= 0x1060)
        or (0x1062 <= o <= 0x1064)
        or (0x1067 <= o <= 0x106D)
        or (0x1071 <= o <= 0x1074)
        or (0x1082 <= o <= 0x108D)
        or o == 0x108F
        or (0x109A <= o <= 0x109D)
        or (0xAA7B <= o <= 0xAA7D)
    ):
        return True
    cat = unicodedata.category(ch)
    return cat in ("Mn", "Mc", "Me")


def _valid_grapheme_boundaries(text: str) -> list[int]:
    """Return all character indices `i` in `1..len(text)-1` where splitting preserves grapheme/Myanmar clusters."""
    n = len(text)
    bounds: list[int] = []
    for i in range(1, n):
        ch = text[i]
        prev = text[i - 1]
        # Never split before a combining mark / Myanmar vowel / virama, or right after virama (\u1039)
        if prev == "\u1039" or prev == "\u200d" or ch == "\u200d" or _is_non_breaking_cluster_char(ch):
            continue
        bounds.append(i)
    return bounds


def split_source_proportionally(
    src_text: str,
    tgt_parts: list[str],
    src_lang: str,
) -> list[str]:
    """Proportionally partition `src_text` across `tgt_parts` snapping to word or grapheme/Burmese cluster boundaries."""
    k = len(tgt_parts)
    if k == 0:
        return []
    s = (src_text or "").strip()
    if k == 1:
        return [s]
    if not s:
        return [""] * k

    lang = (src_lang or "").strip().lower()
    use_word_bounds = (lang not in _UNSPACED_LANGS) and (" " in s)
    n = len(s)

    if use_word_bounds:
        # Candidate split indices right after whitespace
        candidates = [m.end() for m in re.finditer(r"\s+", s) if 0 < m.end() < n]
        if not candidates:
            candidates = _valid_grapheme_boundaries(s)
    else:
        candidates = _valid_grapheme_boundaries(s)

    if not candidates:
        return [s, *([""] * (k - 1))]

    punct_candidates = [i for i in candidates if s[i - 1] in _SRC_SNAP_PUNCT]
    weights = [max(1, len((p or "").strip())) for p in tgt_parts]
    total_w = float(sum(weights))

    out: list[str] = []
    prev_cut = 0
    cum_w = 0.0
    for idx in range(k - 1):
        cum_w += weights[idx]
        target_pos = int(round((cum_w / total_w) * n))
        # Ensure strictly increasing split positions when possible
        avail = [c for c in candidates if c > prev_cut]
        if not avail:
            out.append("")
            continue
        # Prefer punctuation boundary if within +-12% of total length
        snap_window = max(4, int(n * 0.12))
        near_punct = [c for c in punct_candidates if c > prev_cut and abs(c - target_pos) <= snap_window]
        pool = near_punct if near_punct else avail
        cut = min(pool, key=lambda c: abs(c - target_pos))
        out.append(s[prev_cut:cut].strip())
        prev_cut = cut

    out.append(s[prev_cut:].strip())
    return out


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    """Return `(normalized_text, orig_index_per_norm_char)` stripping punctuation/spaces."""
    chars: list[str] = []
    idx_map: list[int] = []
    for i, ch in enumerate(text):
        if _NORM_STRIP_RE.match(ch):
            continue
        chars.append(ch.lower())
        idx_map.append(i)
    return "".join(chars), idx_map


def strip_locked_prefix_duplication(
    refined_text: str,
    locked_prev_text: str,
    *,
    min_overlap_chars: int = 6,
    lang: str = "",
) -> tuple[str, bool]:
    """Strip accidental prefix echo of `locked_prev_text` from the start of `refined_text`.

    Detects:
      1. Full or near-exact repeat of `locked_prev_text` at the start of `refined_text`;
      2. Suffix-overlap echo (>= `min_overlap_chars` normalized chars at the end of `locked_prev_text`
         re-emitted at the beginning of `refined_text`);
      3. High-similarity (>= 0.85) leading clause echo matching `locked_prev_text`.
    Returns `(cleaned_text, was_stripped)`.
    """
    ref = (refined_text or "").strip()
    locked = (locked_prev_text or "").strip()
    if not ref or not locked:
        return ref, False

    ref_norm, ref_map = _norm_with_map(ref)
    locked_norm, _ = _norm_with_map(locked)
    if not ref_norm or not locked_norm:
        return ref, False

    min_ov = max(4, int(min_overlap_chars))
    cut_norm_len = 0

    # 1. Exact full-prefix repeat of locked_prev_text (or exact duplicate of entire output)
    if ref_norm.startswith(locked_norm):
        cut_norm_len = len(locked_norm)
    else:
        # 2. Longest suffix of locked_norm that matches a prefix of ref_norm (>= min_ov chars)
        max_k = min(len(locked_norm), len(ref_norm))
        for k in range(max_k, min_ov - 1, -1):
            if ref_norm[:k] == locked_norm[-k:]:
                cut_norm_len = k
                break

    # 3. High-similarity leading sentence/clause echo (>= 0.85 ratio vs locked_prev_text)
    if cut_norm_len == 0 and len(locked_norm) >= min_ov:
        sents, _tail = split_into_sentences_and_tail(ref, min_sentence_chars=4, lang=lang)
        if sents:
            first_sent = sents[0]
            first_norm, _ = _norm_with_map(first_sent)
            if len(first_norm) >= min_ov:
                sim_full = difflib.SequenceMatcher(None, first_norm, locked_norm).ratio()
                tail_slice = locked_norm[-len(first_norm) :] if len(locked_norm) >= len(first_norm) else locked_norm
                sim_tail = difflib.SequenceMatcher(None, first_norm, tail_slice).ratio()
                if max(sim_full, sim_tail) >= 0.85:
                    cut_norm_len = len(first_norm)

    if cut_norm_len <= 0:
        return ref, False

    if cut_norm_len >= len(ref_norm):
        return "", True

    # Cut right after the last matched normalized character, then strip trailing closing punct & leading orphan punct
    term_set = _terminal_set_for_lang(lang)
    raw_end = ref_map[cut_norm_len - 1] + 1
    while raw_end < len(ref) and (ref[raw_end] in term_set or ref[raw_end] in _CLOSING_WRAP):
        raw_end += 1
    remainder = _LEADING_ORPHAN_PUNCT_RE.sub("", ref[raw_end:]).strip()
    return remainder, True
