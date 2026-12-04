"""Draw covers over sensitive regions (and the cursor, and status cards)."""
from __future__ import annotations

import cv2
import numpy as np

Rect = tuple[int, int, int, int]


def _clip(r: Rect, w: int, h: int, pad: int = 0) -> Rect | None:
    x0, y0, x1, y1 = r
    x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w), min(y1 + pad, h)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def cover(img: np.ndarray, rects: list[Rect], style: str = "blur", pad: int = 0) -> np.ndarray:
    """Cover rects in-place. Both styles destroy the underlying text irreversibly:
    "blur" squashes a region to ~1px per 24px before blurring, so no glyph shapes survive."""
    h, w = img.shape[:2]
    for r in rects:
        c = _clip(r, w, h, pad)
        if c is None:
            continue
        x0, y0, x1, y1 = c
        roi = img[y0:y1, x0:x1]
        if style == "solid":
            roi[:] = roi.reshape(-1, 3).mean(0).astype(np.uint8)
        else:
            sw, sh = max((x1 - x0) // 24, 1), max((y1 - y0) // 24, 1)
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            if min(sw, sh) >= 3:
                small = cv2.GaussianBlur(small, (3, 3), 0)
            roi[:] = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return img


_CURSOR = np.array([[0, 0], [0, 17], [4, 13], [7, 20], [10, 19], [7, 12], [12, 12]], np.int32)


def draw_cursor(img: np.ndarray, x: int, y: int) -> None:
    h, w = img.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        pts = _CURSOR + (x, y)
        cv2.fillPoly(img, [pts], (255, 255, 255), cv2.LINE_AA)
        cv2.polylines(img, [pts], True, (0, 0, 0), 1, cv2.LINE_AA)


def card(w: int, h: int, text: str) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (40, 30, 30)
    scale = w / 1280
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.6 * scale, 2)
    cv2.putText(img, text, ((w - tw) // 2, (h + th) // 2), cv2.FONT_HERSHEY_DUPLEX,
                1.6 * scale, (230, 230, 230), 2, cv2.LINE_AA)
    return img
