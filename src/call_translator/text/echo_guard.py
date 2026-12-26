"""Cross-channel acoustic echo deduplication using post-expansion TTS text."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass

from rapidfuzz import fuzz

_ECHO_STRIP_RE = re.compile(r"[\s\u200b\u200c\u200d\ufeff၊။,.;:!?\"'()\[\]{}\-—–…]+")


def normalize_for_echo_compare(text: str) -> str:
    """Normalize Burmese text (NFC, strip whitespace/punctuation) for fuzzy echo matching."""
    s = unicodedata.normalize("NFC", text or "")
    return _ECHO_STRIP_RE.sub("", s).strip()


@dataclass(slots=True)
class _OutboundRecord:
    raw_text: str
    norm_text: str
    started_at: float
    window_end: float


class EchoGuard:
    """Thread-safe playback-anchored text echo guard."""

    def __init__(
        self,
        tail_s: float = 2.0,
        ratio_threshold: float = 78.0,
        partial_threshold: float = 85.0,
        min_partial_chars: int = 6,
        max_records: int = 32,
    ):
        self._lock = threading.Lock()
        self.tail_s = float(tail_s)
        self.ratio_threshold = float(ratio_threshold)
        self.partial_threshold = float(partial_threshold)
        self.min_partial_chars = int(min_partial_chars)
        self._records: deque[_OutboundRecord] = deque(maxlen=max_records)

    def record_outbound(
        self,
        tts_in: str,
        duration_s: float,
        started_at: float | None = None,
    ) -> None:
        """Record outbound TTS text anchored to actual playback start timestamp."""
        norm = normalize_for_echo_compare(tts_in)
        if not norm:
            return
        start = time.monotonic() if started_at is None else float(started_at)
        win_end = start + max(0.0, float(duration_s)) + self.tail_s
        with self._lock:
            self._prune_locked(start)
            self._records.append(
                _OutboundRecord(
                    raw_text=tts_in,
                    norm_text=norm,
                    started_at=start,
                    window_end=win_end,
                )
            )

    def truncate_active(self, grace_s: float = 0.5, now: float | None = None) -> None:
        """Shorten active echo windows after barge-in/stop_all so new caller speech is not dropped."""
        ts = time.monotonic() if now is None else float(now)
        cap = ts + max(0.0, float(grace_s))
        with self._lock:
            for rec in self._records:
                if rec.window_end > cap:
                    rec.window_end = cap

    def clear(self) -> None:
        with self._lock:
            self._records.clear()

    def _prune_locked(self, now_ts: float) -> None:
        while self._records and self._records[0].window_end < now_ts:
            self._records.popleft()

    def is_echo(
        self,
        incoming_my_text: str,
        now: float | None = None,
    ) -> tuple[bool, float, str]:
        """Return (is_echo, match_score, matched_outbound_raw) for Direction B Myanmar ASR text."""
        inc_norm = normalize_for_echo_compare(incoming_my_text)
        if not inc_norm:
            return False, 0.0, ""
        ts = time.monotonic() if now is None else float(now)

        best_score = 0.0
        best_raw = ""
        with self._lock:
            self._prune_locked(ts)
            for rec in self._records:
                if ts > rec.window_end:
                    continue
                r_score = float(fuzz.ratio(inc_norm, rec.norm_text))
                p_score = (
                    float(fuzz.partial_ratio(inc_norm, rec.norm_text))
                    if len(inc_norm) >= self.min_partial_chars
                    else 0.0
                )
                score = max(r_score, p_score)
                if score > best_score:
                    best_score = score
                    best_raw = rec.raw_text
                if r_score >= self.ratio_threshold or (
                    len(inc_norm) >= self.min_partial_chars and p_score >= self.partial_threshold
                ):
                    return True, score, rec.raw_text

        return False, best_score, best_raw
