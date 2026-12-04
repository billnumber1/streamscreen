"""Capture -> analyze -> cover -> output.

Fail-closed by construction: the output thread can only ever read `self._safe`, which is
written exclusively by `_process()` after the frame was analyzed and covered. There is no
code path from a captured frame to a sink that skips analysis. Until the first frame is
analyzed, on error, and in panic mode, a status card is sent instead.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from .analyzer import Analyzer
from .compose import card, cover, draw_cursor

log = logging.getLogger(__name__)


class ScreenSource:
    """mss grab of one monitor. mss handles are per-thread, so open lazily in the worker."""

    def __init__(self, monitor_index: int):
        import mss
        with mss.MSS() as s:
            mons = s.monitors
        if not 1 <= monitor_index < len(mons):
            raise SystemExit(f"monitor {monitor_index} not found; have 1..{len(mons) - 1}")
        self.mon = mons[monitor_index]
        self.size = (self.mon["width"], self.mon["height"])
        self._tls = threading.local()

    def grab(self) -> np.ndarray:
        import mss
        if not hasattr(self._tls, "s"):
            self._tls.s = mss.MSS()
        raw = np.asarray(self._tls.s.grab(self.mon))
        return np.ascontiguousarray(raw[:, :, :3])


@dataclass
class SafeFrame:
    img: np.ndarray
    captured_at: float
    seq: int


class Pipeline:
    def __init__(self, source, analyzer: Analyzer, sinks: list, cfg: dict, windows=None,
                 lockstep: bool = False):
        """lockstep=True: grab inside the analysis thread (every grab is analyzed; tests).
        Otherwise a capture thread grabs while the previous frame is being analyzed."""
        self.src, self.an, self.sinks, self.cfg, self.win = source, analyzer, sinks, cfg, windows
        self.lockstep = lockstep
        self._cap_cond = threading.Condition()
        self._cap = None          # (grab_index, frame, t_capture, window_rects)
        self._grabs = 0
        s = cfg["safety"]
        self.style, self.pad = s["style"], s["pad"]
        self.unreadable = float(s.get("cover_unreadable_below") or 0)
        self.cover_all_text = bool(s.get("cover_all_text"))
        self.edge_clipped = bool(s.get("cover_edge_clipped", True))
        self.static = [tuple(r) for r in (cfg.get("static_regions") or [])]
        self.draw_cursor = cfg["capture"].get("draw_cursor", True) and windows is not None
        self.fps = cfg["output"]["fps"]
        self.panic = False
        self.error: str | None = None
        self._safe: SafeFrame | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.stats = {"analyses": 0, "ocr_ms": [], "total_ms": [], "sent": 0, "covers": 0}
        w, h = source.size
        self._cards = {k: card(w, h, t) for k, t in
                       (("start", "Starting..."), ("panic", "Be right back"), ("error", "Be right back"))}
        self.on_safe_frame = None   # test hook: called with every SafeFrame

    # ---------- analysis thread ----------
    def _rects_for(self, lines, w: int, h: int) -> list:
        def clipped(b):  # text running off the screen edge: its hidden part is unknown
            return b[0] <= 2 or b[2] >= w - 2
        def unreadable(l):
            # text the OCR can't read (non-Latin scripts such as Urdu, odd fonts): low
            # confidence, or far fewer characters than a box that wide should hold
            if not self.unreadable:
                return False
            bw, bh = l.box[2] - l.box[0], l.box[3] - l.box[1]
            sparse = bw > 1.5 * bh and len(l.text.strip()) < 0.25 * bw / (0.6 * max(bh, 1))
            return l.score < self.unreadable or sparse
        return [l.box for l in lines
                if l.reasons or self.cover_all_text or unreadable(l)
                or (self.edge_clipped and clipped(l.box))]

    def _capture(self):
        # window rects queried before AND after the grab: a window moving during the grab is
        # covered at both positions
        wins0 = self.win.covered_rects() if self.win else []
        t_cap = time.time()
        frame = self.src.grab()
        wins1 = self.win.covered_rects() if self.win else []
        self._grabs += 1
        return self._grabs - 1, frame, t_cap, wins0 + wins1

    def _capture_loop(self):
        period = 1.0 / self.fps
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                cap = self._capture()
                with self._cap_cond:
                    self._cap = cap
                    self._cap_cond.notify_all()
                if (self.error or "").startswith("capture"):
                    with self._lock:
                        self.error = None
            except Exception as e:
                log.exception("capture failed")
                with self._lock:
                    self.error = f"capture: {e}"
                time.sleep(0.5)
            dt = time.perf_counter() - t0
            if dt < period:
                time.sleep(period - dt)

    def _next_capture(self, last_index: int):
        if self.lockstep:
            return self._capture()
        with self._cap_cond:
            self._cap_cond.wait_for(lambda: self._stop.is_set() or
                                    (self._cap is not None and self._cap[0] != last_index), timeout=1)
            return self._cap if self._cap is not None and self._cap[0] != last_index else None

    def _process(self, cap) -> SafeFrame:
        idx, frame, t_cap, win_rects = cap
        res = self.an.analyze(frame)
        out = frame.copy()
        text_rects = self._rects_for(res.lines, frame.shape[1], frame.shape[0])
        cover(out, text_rects, self.style, self.pad)
        cover(out, win_rects + self.static, self.style, 0)
        if self.draw_cursor:
            draw_cursor(out, *self.win.pointer())
        st = self.stats
        st["analyses"] += 1
        st["covers"] = len(text_rects)
        if res.bands:
            st["ocr_ms"].append(res.ocr_ms)
            st["total_ms"].append(res.total_ms)
        return SafeFrame(out, t_cap, idx)

    def _analysis_loop(self):
        last = -1
        while not self._stop.is_set():
            try:
                cap = self._next_capture(last)
                if cap is None:
                    continue
                last = cap[0]
                sf = self._process(cap)
                with self._lock:
                    self._safe = sf
                    if not (self.error or "").startswith("capture"):
                        self.error = None
                if self.on_safe_frame:
                    self.on_safe_frame(sf)
            except Exception as e:  # never let a failure expose raw frames
                log.exception("analysis failed")
                with self._lock:
                    self.error = str(e)
                    self._safe = None
                self.an.reset()
                time.sleep(0.5)

    # ---------- output thread ----------
    def current_output(self) -> np.ndarray:
        with self._lock:
            if self.panic:
                return self._cards["panic"]
            if self.error:
                return self._cards["error"]
            if self._safe is None:
                return self._cards["start"]
            return self._safe.img

    def _output_loop(self):
        period, nxt = 1.0 / self.fps, time.perf_counter()
        while not self._stop.is_set():
            img = self.current_output()
            for s in self.sinks:
                try:
                    s.send(img)
                except Exception:
                    log.exception("sink send failed")
            self.stats["sent"] += 1
            nxt += period
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.perf_counter()

    def _stats_loop(self, every: float = 5.0):
        while not self._stop.wait(every):
            st = self.stats
            o, t = st["ocr_ms"], st["total_ms"]
            st["ocr_ms"], st["total_ms"] = [], []
            with self._lock:
                safe = self._safe
            lag = (time.time() - safe.captured_at) * 1000 if safe else float("nan")
            log.info("analyzed %.1f fps | OCR runs %d (avg %.0f ms, max %.0f ms) | covers %d | "
                     "output lag %.0f ms%s%s",
                     st["analyses"] / every, len(o), np.mean(o) if o else 0, max(o) if o else 0,
                     st["covers"], lag, " | PANIC" if self.panic else "",
                     f" | ERROR {self.error}" if self.error else "")
            st["analyses"] = 0

    def start(self):
        loops = [self._analysis_loop, self._output_loop, self._stats_loop]
        if not self.lockstep:
            loops.append(self._capture_loop)
        self._threads = [threading.Thread(target=f, daemon=True, name=f.__name__) for f in loops]
        for t in self._threads:
            t.start()

    def stop(self):
        self._stop.set()
        # let in-flight GPU work finish; exiting under it aborts the process
        for t in getattr(self, "_threads", []):
            t.join(timeout=3)
        for s in self.sinks:
            try:
                s.close()
            except Exception:
                pass

    def toggle_panic(self):
        self.panic = not self.panic
        log.warning("PANIC %s", "ON - whole screen covered" if self.panic else "off")

    def toggle_cover_all_text(self):
        self.cover_all_text = not self.cover_all_text
        log.warning("cover all text %s", "ON" if self.cover_all_text else "off")
