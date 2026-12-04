"""X11 window rules: cover whole windows by WM_CLASS / title, wherever they are."""
from __future__ import annotations

import re
import threading

from Xlib import X, display, error


class WindowWatcher:
    def __init__(self, rules: list[dict], monitor: dict):
        self.rules = [(re.compile(r["class"], re.I) if r.get("class") else None,
                       re.compile(r["title"], re.I) if r.get("title") else None) for r in rules]
        self.mon = monitor
        self._lock = threading.Lock()
        self.d = display.Display()
        self.root = self.d.screen().root
        a = self.d.intern_atom
        self.A = {n: a(n) for n in ("_NET_CLIENT_LIST_STACKING", "_NET_WM_NAME", "UTF8_STRING",
                                    "_NET_WM_STATE", "_NET_WM_STATE_HIDDEN", "_NET_WM_DESKTOP",
                                    "_NET_CURRENT_DESKTOP", "_NET_FRAME_EXTENTS")}

    def _prop(self, w, name, typ=X.AnyPropertyType):
        try:
            p = w.get_full_property(self.A[name], typ)
            return p.value if p else None
        except error.XError:
            return None

    def list_windows(self) -> list[dict]:
        """Visible top-level windows: class, title, rect in root coords (incl. frame)."""
        with self._lock:
            ids = self._prop(self.root, "_NET_CLIENT_LIST_STACKING")
            cur = self._prop(self.root, "_NET_CURRENT_DESKTOP")
            cur = int(cur[0]) if cur is not None and len(cur) else None
            out = []
            for wid in (ids if ids is not None else []):
                w = self.d.create_resource_object("window", int(wid))
                try:
                    attrs = w.get_attributes()
                    if attrs.map_state != X.IsViewable:
                        continue
                    state = self._prop(w, "_NET_WM_STATE")
                    if state is not None and self.A["_NET_WM_STATE_HIDDEN"] in list(state):
                        continue
                    desk = self._prop(w, "_NET_WM_DESKTOP")
                    if cur is not None and desk is not None and len(desk):
                        dv = int(desk[0])
                        if dv not in (cur, 0xFFFFFFFF):
                            continue
                    g = w.get_geometry()
                    t = w.translate_coords(self.root, 0, 0)
                    x, y = -t.x, -t.y
                    fe = self._prop(w, "_NET_FRAME_EXTENTS")
                    l, r, tp, b = (list(fe) + [0] * 4)[:4] if fe is not None else (0, 0, 0, 0)
                    cls = w.get_wm_class() or ("", "")
                    title = self._prop(w, "_NET_WM_NAME", self.A["UTF8_STRING"])
                    if title is None:
                        title = w.get_wm_name() or ""
                    if isinstance(title, bytes):
                        title = title.decode("utf-8", "replace")
                    out.append({"class": " ".join(c for c in cls if c), "title": str(title),
                                "rect": (x - l, y - tp, x + g.width + r, y + g.height + b)})
                except error.XError:
                    continue
            return out

    def covered_rects(self) -> list[tuple[int, int, int, int]]:
        """Rects (monitor coords) of rule-matched windows overlapping the monitor."""
        if not self.rules:
            return []
        mx, my, mw, mh = self.mon["left"], self.mon["top"], self.mon["width"], self.mon["height"]
        out = []
        for w in self.list_windows():
            if not any((c is None or c.search(w["class"])) and (t is None or t.search(w["title"]))
                       for c, t in self.rules):
                continue
            x0, y0, x1, y1 = w["rect"]
            x0, y0, x1, y1 = max(x0 - mx, 0), max(y0 - my, 0), min(x1 - mx, mw), min(y1 - my, mh)
            if x1 > x0 and y1 > y0:
                out.append((x0, y0, x1, y1))
        return out

    def pointer(self) -> tuple[int, int]:
        with self._lock:
            p = self.root.query_pointer()
        return p.root_x - self.mon["left"], p.root_y - self.mon["top"]
