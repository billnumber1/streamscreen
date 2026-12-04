"""Analyzer invariants, with a fake OCR that 'reads' known text boxes from the frame."""
import numpy as np

from streamscreen.analyzer import Analyzer
from streamscreen.ocr import Line
from streamscreen.pii import PIIMatcher


class FakeOCR:
    """Text lives in `self.world` as (y0, y1, text); a line is 'seen' if fully inside the crop."""

    def __init__(self):
        self.world: list[tuple[int, int, str]] = []
        self.calls: list[int] = []
        self.offset = 0  # y of crop top; set by the test wrapper

    def __call__(self, img):
        self.calls.append(img.shape[0])
        # analyzer passes single-band crops; find band by matching rows of marker values
        out = []
        for y0, y1, t in self.world:
            ys = np.flatnonzero((img[:, 0, 0] == (hash(t) % 200) + 1))
            if len(ys) == y1 - y0:
                out.append(Line((10, int(ys[0]), 500, int(ys[-1]) + 1), t, 0.99))
        return out


def frame_for(world):
    f = np.zeros((400, 600, 3), np.uint8)
    for y0, y1, t in world:
        f[y0:y1, :, :] = (hash(t) % 200) + 1
    return f


def make():
    ocr = FakeOCR()
    return ocr, Analyzer(ocr, PIIMatcher(denylist=["secret name"]), band_pad=8, merge_gap=8)


def test_first_frame_full_and_static_reuse():
    ocr, an = make()
    ocr.world = [(50, 70, "hello world"), (100, 120, "my name is secret name")]
    r = an.analyze(frame_for(ocr.world))
    assert r.bands == [(0, 400)]
    assert [l.reasons != [] for l in r.lines] == [False, True]
    n = len(ocr.calls)
    r2 = an.analyze(frame_for(ocr.world))  # identical frame: no OCR, same verdicts
    assert r2.bands == [] and len(ocr.calls) == n
    assert sum(bool(l.reasons) for l in r2.lines) == 1


def test_changed_line_is_reanalyzed_before_emit():
    ocr, an = make()
    ocr.world = [(50, 70, "hello world"), (200, 220, "nothing here")]
    an.analyze(frame_for(ocr.world))
    ocr.world = [(50, 70, "hello world"), (200, 220, "secret name typed")]
    r = an.analyze(frame_for(ocr.world))
    assert any(a <= 200 and b >= 220 for a, b in r.bands)
    flagged = [l for l in r.lines if l.reasons]
    assert len(flagged) == 1 and flagged[0].box[1] == 200
    # the untouched line was not re-read
    assert any(l.text == "hello world" for l in r.lines)


def test_band_grows_to_cover_straddling_cached_line():
    ocr, an = make()
    ocr.world = [(100, 160, "tall line")]
    an.analyze(frame_for(ocr.world))
    f = frame_for(ocr.world)
    f[158, 300] = 255  # a single changed pixel near the bottom of the cached line
    bands = an.dirty_bands(f)
    assert len(bands) == 1 and bands[0][0] <= 100 and bands[0][1] >= 160


def test_any_pixel_change_marks_dirty():
    ocr, an = make()
    f = frame_for([])
    an.analyze(f)
    g = f.copy()
    g[399, 599, 2] ^= 1  # least-significant bit of one channel of one pixel
    assert an.dirty_bands(g) != []


def test_split_line_is_joined_for_pii():
    an = Analyzer(lambda img: [], PIIMatcher())
    lines = [Line((100, 10, 180, 30), "call +92 300", 0.9), Line((200, 10, 280, 30), "7654321", 0.9),
             Line((100, 60, 300, 80), "unrelated line", 0.9)]
    out = an._classify(lines)
    assert out[0].reasons and out[1].reasons and not out[2].reasons


class ArabicOCR:
    """Main OCR returns nothing useful; read_arabic answers per box from a lookup."""

    def __init__(self, answers):
        self.answers = answers

    def __call__(self, img):
        return []

    def read_arabic(self, img, boxes):
        return [self.answers[b] for b in boxes]


def test_unreadable_icon_left_alone_but_urdu_covered():
    icon, urdu, named = (10, 10, 30, 30), (100, 10, 220, 34), (300, 10, 400, 34)
    ocr = ArabicOCR({icon: ("", 0.0), urdu: ("ناخ ىلع دمحم", 0.95), named: ("ىلع", 0.9)})
    an = Analyzer(ocr, PIIMatcher(denylist=["علی"]), unreadable_below=0.6)
    lines = [Line(icon, "⑤", 0.4), Line(urdu, "", 0.0), Line(named, "", 0.0)]
    out = an._classify(lines, np.zeros((50, 500, 3), np.uint8))
    assert out[0].reasons == []
    assert "urdu" in out[1].reasons
    assert "denylist" in out[2].reasons          # reversed visual order still matches


def test_readable_latin_not_sent_to_second_reader():
    box = (0, 0, 200, 20)
    ocr = ArabicOCR({})  # would KeyError if asked
    an = Analyzer(ocr, PIIMatcher(), unreadable_below=0.6)
    out = an._classify([Line(box, "Settings Display Audio", 0.99)], np.zeros((50, 500, 3), np.uint8))
    assert out[0].reasons == []
