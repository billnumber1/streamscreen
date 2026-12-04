"""python -m streamscreen [run|monitors|windows|check] [-c config.yaml]"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading

from . import config as config_mod

log = logging.getLogger("streamscreen")


def system_identity() -> list[str]:
    """Login name, hostname and the account's full name: they show up in shell prompts and
    /home/<user>/ paths. Read at runtime only, never written anywhere."""
    import getpass
    import os
    import pwd
    import socket
    out = [getpass.getuser(), socket.gethostname()]
    try:
        gecos = pwd.getpwuid(os.getuid()).pw_gecos.split(",")[0].strip()
        if gecos:
            out.append(gecos)
    except KeyError:
        pass
    return [t for t in dict.fromkeys(out) if t and len(t) >= 3]


def build(cfg: dict, source=None, with_windows: bool = True):
    from .analyzer import Analyzer
    from .ocr import OCR
    from .pii import PIIMatcher
    from .pipeline import ScreenSource

    src = source or ScreenSource(cfg["capture"]["monitor"])
    ocr = OCR(cfg["ocr"]["use_cuda"], cfg["ocr"].get("upscale", 1.0), cfg["ocr"].get("rec_model", "small"))
    log.info("OCR on %s; warming up...", "GPU" if ocr.on_gpu else "CPU")
    ocr.warmup(*src.size)
    if cfg["pii"].get("include_system_identity", True):
        ids = system_identity()
        cfg["pii"]["denylist"] = list(cfg["pii"].get("denylist") or []) + ids
        log.info("denylist: +%d terms from this account (username/hostname/full name)", len(ids))
    an = Analyzer(ocr, PIIMatcher.from_config(cfg), band_pad=cfg["ocr"]["band_pad"],
                  unreadable_below=float(cfg["safety"].get("cover_unreadable_below") or 0))
    win = None
    if with_windows and hasattr(src, "mon"):
        from .windows import WindowWatcher
        win = WindowWatcher(cfg["windows"].get("cover") or [], src.mon)
    return src, an, win


def start_hotkeys(cfg, pipe):
    try:
        from pynput import keyboard
        hk = cfg["hotkeys"]
        listener = keyboard.GlobalHotKeys({hk["panic"]: pipe.toggle_panic,
                                           hk["cover_all_text"]: pipe.toggle_cover_all_text})
        listener.start()
        log.info("hotkeys: panic %s, cover-all-text %s", hk["panic"], hk["cover_all_text"])
        return listener
    except Exception as e:
        log.warning("global hotkeys unavailable: %s", e)
        return None


def cmd_run(cfg):
    from .pipeline import Pipeline
    from .sinks import make_sinks

    src, an, win = build(cfg)
    pipe = Pipeline(src, an, make_sinks(cfg, *src.size), cfg, win)
    pipe.start()
    start_hotkeys(cfg, pipe)
    log.info("running on monitor %s %dx%d (config %s). Ctrl+C to stop.",
             cfg["capture"]["monitor"], *src.size, cfg["_source"])
    done = threading.Event()
    signal.signal(signal.SIGINT, lambda *a: done.set())
    signal.signal(signal.SIGTERM, lambda *a: done.set())
    done.wait()
    pipe.stop()


def cmd_monitors(cfg):
    import mss
    with mss.MSS() as s:
        for i, m in enumerate(s.monitors):
            print(i, "(all monitors)" if i == 0 else "", {k: m[k] for k in ("left", "top", "width", "height")},
                  m.get("name", ""), "primary" if m.get("is_primary") else "")


def cmd_windows(cfg):
    from .pipeline import ScreenSource
    from .windows import WindowWatcher
    src = ScreenSource(cfg["capture"]["monitor"])
    ww = WindowWatcher(cfg["windows"].get("cover") or [], src.mon)
    covered = set(ww.covered_rects())
    for w in ww.list_windows():
        print(f"{w['rect']!s:28} class={w['class']!r:40} title={w['title'][:60]!r}")
    print("covered rects on monitor:", sorted(covered))


def cmd_check(cfg):
    """Grab one frame, analyze it, write covered output + list of flagged lines."""
    import cv2
    from .compose import cover
    src, an, _ = build(cfg, with_windows=False)
    frame = src.grab()
    res = an.analyze(frame)
    flagged = [l for l in res.lines if l.reasons]
    for l in flagged:
        print(f"{l.reasons} {l.box}  {l.text!r}")
    print(f"{len(res.lines)} lines, {len(flagged)} flagged, OCR {res.ocr_ms:.0f} ms")
    out = cover(frame.copy(), [l.box for l in flagged], cfg["safety"]["style"], cfg["safety"]["pad"])
    cv2.imwrite("check_output.png", out)
    print("wrote check_output.png (git-ignored; contains your screen)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="streamscreen")
    p.add_argument("cmd", nargs="?", default="run", choices=["run", "monitors", "windows", "check"])
    p.add_argument("-c", "--config")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(name)s: %(message)s", datefmt="%H:%M:%S")
    cfg = config_mod.load(a.config)
    {"run": cmd_run, "monitors": cmd_monitors, "windows": cmd_windows, "check": cmd_check}[a.cmd](cfg)


if __name__ == "__main__":
    sys.exit(main())
