"""Incremental, fail-closed text analysis.

Invariant: a line verdict is only ever reused for pixels that are bit-identical to the
pixels it was computed on. Any changed pixel row (plus padding, plus every cached line
touching it) is re-OCR'd before the frame can be emitted.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .ocr import ARABIC_SCRIPT, Line
from .pii import PIIMatcher

Rect = tuple[int, int, int, int]


@dataclass
class CachedLine:
    box: Rect
    text: str
    score: float
    reasons: list[str]


@dataclass
class Analysis:
    lines: list[CachedLine]
    bands: list[tuple[int, int]]
    ocr_ms: float
    total_ms: float


def _row_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) runs of True in a 1-D bool array."""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _changed_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact per-row change mask (any bit of any pixel), compared 8 bytes at a time."""
    h = a.shape[0]
    ra, rb = a.reshape(h, -1), b.reshape(h, -1)
    if ra.shape[1] % 8 == 0 and ra.flags.c_contiguous and rb.flags.c_contiguous:
        ra, rb = ra.view(np.uint64), rb.view(np.uint64)
    return (ra != rb).any(axis=1)


def _merge(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(runs):
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


@dataclass
class Analyzer:
    ocr: object                      # callable(img) -> list[Line]
    matcher: PIIMatcher
    band_pad: int = 24
    merge_gap: int = 48
    full_frame_ratio: float = 0.6
    sep: int = 16                    # blank rows between stacked bands
    unreadable_below: float = 0.6    # main-OCR confidence under which a 2nd (Arabic) read runs
    prev: np.ndarray | None = None
    cache: list[CachedLine] = field(default_factory=list)

    def reset(self):
        self.prev, self.cache = None, []

    def dirty_bands(self, frame: np.ndarray) -> list[tuple[int, int]]:
        h = frame.shape[0]
        if self.prev is None or self.prev.shape != frame.shape:
            return [(0, h)]
        rows = _changed_rows(frame, self.prev)
        runs = [(max(a - self.band_pad, 0), min(b + self.band_pad, h)) for a, b in _row_runs(rows)]
        bands = _merge(runs, self.merge_gap)
        # grow bands until no cached line straddles a band edge
        changed = True
        while changed and bands:
            changed = False
            for ln in self.cache:
                y0, y1 = ln.box[1], ln.box[3]
                for i, (a, b) in enumerate(bands):
                    if y0 < b and y1 > a and (y0 < a or y1 > b):
                        bands[i] = (max(min(a, y0 - self.band_pad), 0), min(max(b, y1 + self.band_pad), h))
                        changed = True
            if changed:
                bands = _merge(bands, self.merge_gap)
        if sum(b - a for a, b in bands) > self.full_frame_ratio * h:
            return [(0, h)]
        return bands

    def _ocr_bands(self, frame: np.ndarray, bands: list[tuple[int, int]]) -> list[Line]:
        if len(bands) == 1:
            a, _ = bands[0]
            return [Line((x0, y0 + a, x1, y1 + a), t, s)
                    for (x0, y0, x1, y1), t, s in ((l.box, l.text, l.score) for l in self.ocr(frame[a:bands[0][1]]))]
        # stack bands vertically so the GPU sees one image (one det pass)
        w = frame.shape[1]
        parts, offs, y = [], [], 0
        blank = np.full((self.sep, w, 3), 255, np.uint8)
        for a, b in bands:
            offs.append((y, y + b - a, a))
            parts += [frame[a:b], blank]
            y += b - a + self.sep
        stacked = np.ascontiguousarray(np.concatenate(parts[:-1]))
        out = []
        for l in self.ocr(stacked):
            cy = (l.box[1] + l.box[3]) / 2
            for s0, s1, a in offs:
                if s0 - self.sep <= cy < s1 + self.sep:
                    x0, y0, x1, y1 = l.box
                    out.append(Line((x0, max(y0 - s0, 0) + a, x1, min(y1 - s0, s1 - s0) + a), l.text, l.score))
                    break
        return out

    def _unreadable(self, l) -> bool:
        if not self.unreadable_below:
            return False
        bw, bh = l.box[2] - l.box[0], l.box[3] - l.box[1]
        sparse = bw > 1.5 * bh and len(l.text.strip()) < 0.25 * bw / (0.6 * max(bh, 1))
        return l.score < self.unreadable_below or sparse

    def _second_script(self, frame, out: list[CachedLine]) -> None:
        """Lines the main OCR can't read get a second read with the Arabic-script model.
        Urdu/Arabic text is covered (and checked against the denylist); icons, which read as
        no Arabic letters at all, are left alone."""
        read = getattr(self.ocr, "read_arabic", None)
        if read is None or frame is None:
            return
        cand = [ln for ln in out if not ln.reasons and self._unreadable(ln)]
        if not cand:
            return
        for ln, (txt, sc) in zip(cand, read(frame, [ln.box for ln in cand])):
            if len(ARABIC_SCRIPT.findall(txt)) >= 2 and sc >= 0.5:
                # the model emits visual (left-to-right) order; logical order is reversed
                deny = self.matcher.reasons(txt) or self.matcher.reasons(txt[::-1])
                ln.reasons = ["urdu"] + deny
                ln.text = txt[::-1]

    def _classify(self, lines: list[Line], frame: np.ndarray | None = None) -> list[CachedLine]:
        """Per-box verdicts, plus row verdicts: the detector may split one line into several
        boxes ("+92 300" | "7654321"), so boxes on the same text row are also checked joined."""
        out = [CachedLine(l.box, l.text, l.score, self.matcher.reasons(l.text)) for l in lines]
        self._second_script(frame, out)
        rows: list[list[int]] = []
        for i in sorted(range(len(out)), key=lambda i: (out[i].box[1], out[i].box[0])):
            b = out[i].box
            for row in rows:
                r = out[row[-1]].box
                ov = min(b[3], r[3]) - max(b[1], r[1])
                if ov > 0.5 * min(b[3] - b[1], r[3] - r[1]):
                    row.append(i)
                    break
            else:
                rows.append([i])
        for row in rows:
            if len(row) < 2:
                continue
            row.sort(key=lambda i: out[i].box[0])
            # join neighbours, in runs separated by gaps < 4x line height
            run = [row[0]]
            for i in row[1:] + [None]:
                if i is not None:
                    prev, cur = out[run[-1]].box, out[i].box
                    if cur[0] - prev[2] < 4 * max(cur[3] - cur[1], prev[3] - prev[1]):
                        run.append(i)
                        continue
                if len(run) > 1:
                    memo: dict[tuple[int, int], list[str]] = {}

                    def span(a, b):  # reasons of boxes run[a..b] joined
                        if (a, b) not in memo:
                            memo[(a, b)] = (out[run[a]].reasons if a == b else
                                            self.matcher.reasons(" ".join(out[k].text for k in run[a:b + 1])))
                        return memo[(a, b)]
                    for a in range(len(run)):
                        for b in range(a + 1, len(run)):
                            r = span(a, b)
                            # only minimal spans: dropping either end box must lose the match,
                            # so an icon or word next to a sensitive one isn't covered with it
                            if r and not span(a + 1, b) and not span(a, b - 1):
                                for k in run[a:b + 1]:
                                    if not out[k].reasons:
                                        out[k].reasons = ["row:" + r[0]]
                if i is not None:
                    run = [i]
        return out

    def analyze(self, frame: np.ndarray) -> Analysis:
        t0 = time.perf_counter()
        bands = self.dirty_bands(frame)
        ocr_ms = 0.0
        if bands:
            keep = [ln for ln in self.cache
                    if not any(ln.box[1] < b and ln.box[3] > a for a, b in bands)]
            t1 = time.perf_counter()
            new = self._ocr_bands(frame, bands)
            ocr_ms = (time.perf_counter() - t1) * 1000
            keep += self._classify(new, frame)
            self.cache = keep
            self.prev = frame.copy()
        return Analysis(list(self.cache), bands, ocr_ms, (time.perf_counter() - t0) * 1000)
