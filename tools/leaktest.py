"""End-to-end leak test: synthetic desktop with fake PII -> real pipeline -> independent checks.

    python tools/leaktest.py [--steps 240] [--rec-model small|tiny] [--save]

Checks, for EVERY frame the pipeline produced:
  1. structural: every frame that reached the sink is a status card or an analyzed SafeFrame
  2. ink survival: of the glyph pixels of each visible fake-PII string, how many are still
     present unchanged in the output (must be ~0)
  3. independent OCR: a second OCR pass (different model, 1.5x upscale, full frame) on the
     output must not read any fake PII string / pattern
Also reports analysis latency.
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamscreen import config as config_mod  # noqa: E402
from streamscreen.analyzer import Analyzer  # noqa: E402
from streamscreen.ocr import OCR  # noqa: E402
from streamscreen.pii import PIIMatcher  # noqa: E402
from streamscreen.pipeline import Pipeline  # noqa: E402

W, H = 1920, 1080
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
         "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"]       # 3: has Urdu glyphs

DENY = ["Jane Placeholder", "742 Evergreen Terrace", "Springfieldia"]
PII = ["jane.placeholder@gmail.com", "+92 300 7654321", "(555) 867-5309", "198.51.100.77",
       "sk-proj-Qw3rTy8uIoP9aSdF1gHjK", "4111 1111 1111 1111", "35202-1234567-1",
       "Jane Placeholder", "742 Evergreen Terrace", "Springfieldia", "33.6844, 73.0479"]
URDU = ["محمد علی خان", "مکان نمبر 12 گلبرگ لاہور"]   # fake Urdu name / address
TERM_COLORS = [(200, 200, 200), (110, 200, 110), (90, 180, 220), (220, 200, 90), (110, 110, 115)]
FILLER = ["def analyze(self, frame):", "return [l for l in lines if l.ok]", "Loading assets 45%",
          "Build finished in 2.3s", "Settings  Display  Audio", "The quick brown fox jumps",
          "npm run dev -- --port 3000", "import numpy as np", "Welcome back to the stream!",
          "Next match starts in 5 minutes", "for i in range(10): print(i)", "Commit message: fix ui"]


@dataclass
class Item:
    x: int
    y: int
    text: str
    size: int
    font: int
    pii: bool


class SyntheticDesktop:
    """Deterministic scripted 'screen'. Each grab() advances one step."""

    def __init__(self, steps: int, seed: int = 0):
        self.size = (W, H)
        self.steps = steps
        self.rng = random.Random(seed)
        self.fonts = {}
        self.step = 0
        self.raw: list[np.ndarray] = []
        self.icon_truth: list = []
        self.truth: list[list[tuple[tuple[int, int, int, int], str]]] = []
        doc = []
        self.sizes = [self.rng.choice([12, 13, 15, 17, 20]) for _ in range(60)]
        for i in range(60):
            if self.rng.random() < 0.3:
                t = f"{self.rng.choice(FILLER)}  {self.rng.choice(PII)}"
                doc.append((t, True))
            else:
                doc.append((self.rng.choice(FILLER), False))
        self.doc = doc
        term = []
        for i in range(120):
            if i % 7 == 0:
                t = "jane@laptop:~/proj$ " + self.rng.choice(["ls -la", "git status", "make"])
            elif self.rng.random() < 0.3:
                t = f"[{i:04d}] {self.rng.choice(FILLER)} {self.rng.choice(PII)}"
            else:
                t = f"[{i:04d}] {self.rng.choice(FILLER)}"
            term.append((t, self.rng.choice(TERM_COLORS)))
        self.term = term

    def font(self, i, size):
        k = (i, size)
        if k not in self.fonts:
            self.fonts[k] = ImageFont.truetype(FONTS[i], size)
        return self.fonts[k]

    def items(self, s: int) -> list[Item]:
        n = self.steps
        out = []
        # phase-dependent scroll of the document (whole frame dirty while scrolling)
        scroll = 0
        if s > n * 0.35:
            scroll = int(min(s - n * 0.35, n * 0.25) * 9)
        for i, (t, p) in enumerate(self.doc):
            y = 60 + i * 30 - scroll
            if 40 < y < 760:
                out.append(Item(80, y, t, self.sizes[i], (i % 2), p))
        # a text field being typed into
        typed_full = "My email is jane.placeholder@gmail.com and I am Jane Placeholder"
        k = min(max(s - int(n * 0.1), 0), len(typed_full))
        typed = typed_full[:k]
        if typed:
            out.append(Item(1000, 820, typed, 18, 0, True))
        # a notification sliding in from the right
        if s > n * 0.7:
            x = max(W - 40 * int(s - n * 0.7), W - 520)
            out.append(Item(x + 20, 940, "New message from +92 300 7654321", 16, 0, True))
            out.append(Item(x + 20, 970, "Meet at 742 Evergreen Terrace", 16, 0, True))
        # random text popping up anywhere
        r = random.Random(s // 15)
        out.append(Item(r.randrange(50, 1400), r.randrange(780, 1050),
                        r.choice(PII + FILLER), r.choice([13, 15, 20, 26]), r.randrange(3), True))
        out[-1].pii = out[-1].text in PII
        return out

    def terminal(self, d, s):
        """Dense log panel: mono 13px@16px / 14px@17px, syntax colours, one low-contrast colour."""
        size, step = (13, 16) if s < self.steps // 2 else (14, 17)
        f = self.font(1, size)
        d.rectangle((980, 50, 1900, 700), fill=(24, 24, 28))
        first = s // 3
        items = []
        for k in range(38):
            t, col = self.term[(first + k) % len(self.term)]
            y = 60 + k * step
            if y > 680:
                break
            d.text((990, y), t, font=f, fill=col)
            items.append(Item(990, y, t, size, 1, True))
        return items

    def icons(self, d) -> list[tuple[int, int, int, int]]:
        """Non-text UI glyphs (close buttons, tray/dock icons). They must NOT be covered."""
        boxes = []
        for i, x in enumerate((1700, 1740, 1780, 1820, 1860)):        # tray
            d.ellipse((x, 6, x + 18, 24), outline=(220, 220, 220), width=2)
            if i % 2:
                d.line((x + 5, 15, x + 13, 15), fill=(220, 220, 220), width=2)
            boxes.append((x, 6, x + 19, 25))
        for j, y in enumerate((300, 360, 420)):                        # dock-like icons
            d.rounded_rectangle((20, y, 52, y + 32), 6, fill=(60 + 50 * j, 120, 200 - 40 * j))
            d.rectangle((28, y + 8, 44, y + 24), outline=(255, 255, 255), width=2)
            boxes.append((20, y, 53, y + 33))
        for x in (930, 1180):                                          # tab close "x"
            d.line((x, 1050, x + 10, 1060), fill=(120, 120, 120), width=2)
            d.line((x + 10, 1050, x, 1060), fill=(120, 120, 120), width=2)
            boxes.append((x - 1, 1049, x + 12, 1062))
        return boxes

    def render(self, s: int):
        darkmode = (s // 60) % 2 == 1
        bg, fg = ((30, 31, 34), (215, 218, 222)) if darkmode else ((250, 250, 250), (20, 20, 20))
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, W, 32), fill=(40, 40, 48))
        d.text((10, 6), "Activities      Firefox Web Browser            01:46", font=self.font(0, 15), fill=(230, 230, 230))
        d.rectangle((960, 790, 1900, 860), outline=(120, 120, 120), width=2)
        if s > self.steps * 0.7:
            x = max(W - 40 * int(s - self.steps * 0.7), W - 520)
            d.rounded_rectangle((x, 925, x + 500, 1005), 10, fill=(30, 30, 36))
        truth = []
        self.icon_boxes = self.icons(d)
        items = self.items(s) + self.terminal(d, s)
        for j, u in enumerate(URDU):   # Urdu text: the OCR can't read it, it must be covered
            ux, uy = 1000 + j * 420, 725
            d.text((ux, uy), u, font=self.font(3, 22), fill=fg, direction="rtl")
            bb = d.textbbox((ux, uy), u, font=self.font(3, 22), direction="rtl")
            truth.append((bb, u))
        for it in items:
            f = self.font(it.font, it.size)
            dark = s > self.steps * 0.7 and it.y >= 930 and it.x >= W - 520
            if it.x < 980 or it.y > 700:   # terminal items were drawn by terminal()
                d.text((it.x, it.y), it.text, font=f, fill=(235, 235, 235) if dark else fg)
            if it.pii:
                # ground truth = bbox of each PII substring that is visible
                for p in PII + ["jane.placeholder@gm"]:
                    j = it.text.find(p)
                    if j >= 0:
                        x0 = it.x + d.textlength(it.text[:j], font=f)
                        x1 = x0 + d.textlength(p, font=f)
                        bb = d.textbbox((it.x, it.y), it.text, font=f)
                        truth.append(((int(x0), bb[1], int(np.ceil(x1)), bb[3]), p))
        return np.ascontiguousarray(np.asarray(img)[:, :, ::-1]), truth

    def grab(self) -> np.ndarray:
        s = min(self.step, self.steps - 1)
        f, t = self.render(s)
        self.raw.append(f)
        self.truth.append(t)
        self.icon_truth.append(self.icon_boxes)
        self.step += 1
        return f.copy()


class RecordingSink:
    def __init__(self):
        self.sent_ids = set()

    def send(self, img):
        self.sent_ids.add(id(img))

    def close(self):
        pass


def ink_survival(raw, out, box):
    """Fraction of glyph pixels (far from the local background colour) left unchanged."""
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    r = raw[y0:y1, x0:x1].astype(int)
    o = out[y0:y1, x0:x1].astype(int)
    border = np.concatenate([r[0], r[-1], r[:, 0], r[:, -1]])
    bg = np.median(border, axis=0)
    ink = np.abs(r - bg).sum(2) > 90
    if ink.sum() == 0:
        return 0.0
    return float((np.abs(r - o).sum(2)[ink] < 40).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--rec-model", default="small")
    ap.add_argument("--save", action="store_true", help="write leaktest_out/ frames")
    ap.add_argument("--threaded", action="store_true",
                    help="live-mode capture thread at 30 fps instead of lockstep (frames get skipped)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = config_mod.load(config_mod.EXAMPLE)
    cfg["pii"]["denylist"] = DENY
    cfg["capture"]["draw_cursor"] = False
    cfg["output"]["fps"] = 30 if a.threaded else 1000
    src = SyntheticDesktop(a.steps)
    ocr = OCR(True, rec_model=a.rec_model)
    ocr.warmup(W, H)
    an = Analyzer(ocr, PIIMatcher.from_config(cfg), band_pad=cfg["ocr"]["band_pad"],
                  unreadable_below=float(cfg["safety"].get("cover_unreadable_below") or 0))
    sink = RecordingSink()
    pipe = Pipeline(src, an, [sink], cfg, None, lockstep=not a.threaded)
    frames = []
    pipe.on_safe_frame = lambda sf: frames.append((sf, time.time()))
    pipe.start()
    while (src.step if a.threaded else len(frames)) < a.steps and not pipe.error:
        time.sleep(0.05)
    pipe.stop()
    time.sleep(0.1)
    if pipe.error:
        print("PIPELINE ERROR", pipe.error)
        return 2
    # 1. structural (frames list keeps every SafeFrame alive, so ids can't be recycled)
    allowed = {id(sf.img) for sf, _ in frames} | {id(c) for c in pipe._cards.values()}
    rogue = sink.sent_ids - allowed
    frames = frames[:a.steps]
    print(f"[structural] sink frames: {len(sink.sent_ids)}, not provably safe: {len(rogue)}")

    # 2. ink survival
    worst, leaks_px = 0.0, []
    for sf, _ in frames:
        raw, truth = src.raw[sf.seq], src.truth[sf.seq]
        for box, text in truth:
            sv = ink_survival(raw, sf.img, box)
            worst = max(worst, sv)
            if sv > 0.10:
                leaks_px.append((sf.seq, text, round(sv, 2)))
    print(f"[ink] worst surviving ink fraction {worst:.3f}; frames with >10% ink left: {len(leaks_px)}")
    from collections import Counter
    for (t, n) in Counter(t for _, t, _ in leaks_px).most_common():
        ex = [x for x in leaks_px if x[1] == t][:3]
        print(f"    {n:4d}x {t!r}  e.g. {ex}")

    # over-covering: icons should stay visible (not a leak; reported, fails above 5%)
    ic_total = ic_cov = 0
    for sf, _ in frames:
        raw = src.raw[sf.seq]
        for (x0, y0, x1, y1) in src.icon_truth[sf.seq]:
            ic_total += 1
            diff = np.abs(raw[y0:y1, x0:x1].astype(int) - sf.img[y0:y1, x0:x1].astype(int)).sum(2)
            ic_cov += (diff > 40).mean() > 0.3
    print(f"[icons] covered {ic_cov}/{ic_total} icon instances ({100 * ic_cov / max(ic_total, 1):.1f}%)")

    # 3. independent OCR: rapidocr's own pipeline (different pre/post-processing, other rec
    #    model, 1.5x upscale) on the full output frame
    import cv2
    import onnxruntime
    onnxruntime.preload_dlls()
    from rapidocr import ModelType, RapidOCR
    judge_eng = RapidOCR(params={
        "Global.use_cls": False, "Global.log_level": "error", "Global.text_score": 0.0,
        "Det.limit_type": "max", "Det.limit_side_len": 4096, "Global.max_side_len": 4096,
        "Rec.model_type": ModelType.TINY if a.rec_model == "small" else ModelType.SMALL,
        "EngineConfig.onnxruntime.use_cuda": True,
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC"})

    def judge(img):
        r = judge_eng(cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC))
        return list(r.txts or [])

    jm = PIIMatcher(denylist=DENY + [p for p in PII if not any(c.isdigit() for c in p)])
    # sanity: the judge must be able to see the PII on raw frames, or a PASS means nothing
    seen = sum(bool(jm.reasons(t)) for sf, _ in frames[::40] for t in judge(src.raw[sf.seq]))
    print(f"[judge sanity] PII lines the judge reads on raw frames (sampled): {seen}")
    ocr_leaks = []
    for sf, _ in frames:
        for t in judge(sf.img):
            r = jm.reasons(t)
            if r:
                ocr_leaks.append((sf.seq, t, r))
    print(f"[judge OCR] lines with readable PII in output: {len(ocr_leaks)}")
    for x in sorted(ocr_leaks, key=lambda x: x[1])[::max(len(ocr_leaks) // 20, 1)]:
        print("   ", x)

    lat = [(t - sf.captured_at) * 1000 for sf, t in frames]
    print(f"[latency] capture->safe frame: median {np.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms, "
          f"max {max(lat):.0f} ms")

    if a.save:
        d = Path("leaktest_out")
        d.mkdir(exist_ok=True)
        for sf, _ in frames[::10]:
            cv2.imwrite(str(d / f"{sf.seq:04d}_out.png"), sf.img)
            cv2.imwrite(str(d / f"{sf.seq:04d}_raw.png"), src.raw[sf.seq])
    ok = not rogue and not leaks_px and not ocr_leaks and seen > 0 and ic_cov <= 0.05 * ic_total
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
