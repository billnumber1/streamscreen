"""Panic hotkey end-to-end through pynput's real-key path (synthetic XTest keys are ignored
by pynput's GlobalHotKeys, so events are fed to the listener's own handlers)."""
import os
import time

import numpy as np
import pytest

pytest.importorskip("pynput")
if not os.environ.get("DISPLAY"):
    pytest.skip("needs an X display", allow_module_level=True)

from pynput.keyboard import Key, KeyCode  # noqa: E402

from streamscreen import config as C  # noqa: E402
from streamscreen.__main__ import start_hotkeys  # noqa: E402
from streamscreen.analyzer import Analysis  # noqa: E402
from streamscreen.pipeline import Pipeline  # noqa: E402


class Src:
    size = (320, 240)

    def grab(self):
        return np.full((240, 320, 3), 200, np.uint8)


class An:
    def analyze(self, f):
        return Analysis([], [], 0, 0)

    def reset(self):
        pass


def test_panic_hotkey_switches_output_to_card():
    cfg = C.load(C.EXAMPLE)
    pipe = Pipeline(Src(), An(), [], cfg, None)
    pipe.start()
    lst = start_hotkeys(cfg, pipe)
    assert lst is not None
    lst.wait()

    def chord(*keys):
        for k in keys:
            lst._on_press(k, False)
        for k in reversed(keys):
            lst._on_release(k, False)

    try:
        time.sleep(0.2)
        assert pipe.current_output() is not pipe._cards["panic"]
        chord(Key.ctrl, Key.alt, KeyCode.from_char("b"))
        assert pipe.panic and pipe.current_output() is pipe._cards["panic"]
        chord(Key.ctrl, Key.alt, KeyCode.from_char("b"))
        assert not pipe.panic
        chord(Key.ctrl, Key.alt, KeyCode.from_char("y"))
        assert pipe.cover_all_text
    finally:
        lst.stop()
        pipe.stop()
