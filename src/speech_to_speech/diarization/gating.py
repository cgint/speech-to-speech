"""Utterance-level loudness gating and attribution from nearby speakers."""

from collections import deque

import numpy as np

_Segment = tuple[float, float, int, bool]


def segment_db(audio: np.ndarray, sr: int, start_s: float, end_s: float, pad_s: float = 0.1) -> float:
    start = max(0, int((start_s - pad_s) * sr))
    end = max(start + 1, int((end_s + pad_s) * sr))
    segment = audio[start:end].astype(np.float64)
    if not len(segment):
        return -120.0
    return float(20.0 * np.log10(np.sqrt(np.mean(segment**2)) + 1e-9))


class LevelGate:
    def __init__(self, gap_db: float = 35.0, min_history: int = 8, default_ref_db: float = -20.0):
        self._default_gap_db = self.set_gap_db(gap_db)
        self.min_history = min_history
        self.default_ref_db = default_ref_db
        self.history: list[float] = []

    @property
    def threshold(self) -> float:
        ref = self.default_ref_db
        if self.history and len(self.history) >= self.min_history:
            ref = float(np.percentile(self.history, 90))
        return ref - self.gap_db

    def is_foreground(self, db: float) -> bool:
        return db >= self.threshold

    def record_reference(self, db: float) -> None:
        self.history.append(db)

    @property
    def gap_db(self) -> float:
        return self._gap_db

    def set_gap_db(self, gap_db: float) -> float:
        self._gap_db = min(max(0.0, float(gap_db)), 80.0)
        return self._gap_db

    def reset(self) -> None:
        self._gap_db = self._default_gap_db
        self.history.clear()


class NeighbourAttributor:
    def __init__(self, max_gap_s: float = 1.0):
        self.max_gap_s = max_gap_s
        self._recent: deque[_Segment] = deque()

    def clear(self) -> None:
        self._recent.clear()

    def record(self, start_s: float, end_s: float, slot: int, direct: bool = True) -> None:
        """Record foreground audio in commit order for subsequent lookups."""
        while self._recent and start_s - self._recent[0][1] > self.max_gap_s:
            self._recent.popleft()
        self._recent.append((start_s, end_s, slot, direct))

    def resolve(
        self,
        start_s: float,
        end_s: float,
        prev_seg: _Segment | None = None,
        next_seg: _Segment | None = None,
    ) -> int | None:
        candidates = []
        if prev_seg is not None and prev_seg[3]:
            candidates.append((start_s - prev_seg[1], prev_seg[2]))
        if next_seg is not None and next_seg[3]:
            candidates.append((next_seg[0] - end_s, next_seg[2]))
        if prev_seg is None and next_seg is None:
            candidates.extend(
                (start_s - end, slot) if start <= start_s else (start - end_s, slot)
                for start, end, slot, direct in self._recent
                if direct
            )
        best = min(
            (candidate for candidate in candidates if candidate[0] <= self.max_gap_s and candidate[1] >= 0),
            default=None,
        )
        return best[1] if best is not None else None
