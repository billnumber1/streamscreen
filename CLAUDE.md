# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

StreamScreen is a live filter for streaming on X11 (Linux). It grabs one monitor with mss, OCRs
it on the GPU, covers personal info (PII), and sends only covered frames to OBS. Frames reach OBS
through a localhost MJPEG browser source or a v4l2loopback virtual camera.

The core requirement is that **no raw frame may ever reach a sink**. Keep that true in every change.

## Environment & commands

The conda env is `~/miniconda3/envs/streamscreen` (Python 3.11). Run everything from the repo root:

```bash
PY=~/miniconda3/envs/streamscreen/bin/python
$PY -m pytest -q tests                          # unit tests (fast, no GPU)
$PY -m pytest -q tests/test_pii.py -k email     # single test
$PY tools/leaktest.py [--steps 240] [--save]    # end-to-end leak test (GPU, ~1 min) — run after any pipeline/OCR/PII change
./run.sh [run|monitors|windows|check]           # live app; `check` = one-frame dry run
```

- **GPU:** RTX 5070 Ti (Blackwell) with onnxruntime-gpu 1.32. That needs CUDA 13 and cuDNN 9,
  which come from pip wheels. `onnxruntime.preload_dlls()` must run before creating sessions,
  or ORT silently falls back to CPU. `OCR.__init__` does this.
- **cuDNN:** use `cudnn_conv_algo_search=HEURISTIC`. `DEFAULT` hits "Conv running in Fallback
  mode" and is about 3× slower.
- **Port:** 8765 is taken by another local app, so the MJPEG sink uses 8791.
- **No sudo:** the session has none. v4l2loopback needs `setup_virtualcam.sh`, run by the user.
- **Browser source page:** the page at `/` is an MJPEG `<img>` plus an ES5 script that polls
  `/boot` and reloads the page when the server restarts. Otherwise `<img>` freezes on its last
  frame. A fetch/canvas page rendered black in OBS 30.2's CEF, so keep the `<img>`.
- **Hotkeys:** pynput's `GlobalHotKeys` ignores injected (XTest) keys. `tests/test_hotkeys.py`
  feeds events to the listener's `_on_press` / `_on_release` instead.

## Architecture (the parts that span files)

**Pipeline** (`pipeline.py`) runs four threads:
- capture
- analysis
- output
- stats

The output thread only ever reads `Pipeline._safe`, which only the analysis thread writes, after
`analyze` and `cover`. Status cards are the only other output (start, error, panic). Don't add a
path that sends `src.grab()` output anywhere. `lockstep=True` grabs inside the analysis thread, so
every grab gets analyzed. The leak test uses that mode.

**Incremental analysis** (`analyzer.py`):
1. `_changed_rows` does an exact per-row diff against the last *analyzed* frame. It compares
   8 bytes at a time with no threshold.
2. Changed rows become full-width bands with `band_pad` padding.
3. Bands grow until no cached text line straddles a band edge.
4. Bands are stacked into one image so detection runs once.
5. Cached line verdicts are reused only for rows that are bit-identical.

If more than 60% of the frame changed, it OCRs the full frame.

**OCR** (`ocr.py`) does not use rapidocr's pipeline, which was CPU-bound at about 430 ms per frame.
It loads rapidocr's PP-OCRv6 ONNX models and wraps them with extra ONNX nodes. The wrapped copies
are cached in `~/.cache/streamscreen/`; delete that folder after changing `_wrap_det` or `_wrap_rec`.
- **det:** takes uint8 NHWC BGR and normalizes on the GPU. Its output is a uint8 probability map.
  Post-processing is connected components with a rectangle unclip.
- **rec:** argmax and max over the 18,710-class vocabulary happen on the GPU. CTC decoding happens
  in Python. The character list comes from the ONNX metadata, with blank at index 0 and space last.

**PII** (`pii.py`):
- `DETECTORS` maps a name to a list of (regex, validator). The names enabled are those listed in
  `pii.detectors` in the config.
- The denylist does exact matching, a typed-prefix match (60% of the term) and rapidfuzz
  `partial_ratio`, each with and without spaces.
- Email matching is deliberately loose: `x@y` without a TLD counts, to catch half-typed addresses.

**Row joining** (`Analyzer._classify`): det can split one line into several boxes. Runs of boxes
on the same row are also matched joined, and every box in a matching run is covered.

**Covers** (`compose.py` and `pipeline._rects_for`) apply to:
- PII lines
- `cover_all_text`
- Urdu lines (`Analyzer._second_script`):
  - A line is "unreadable" if its main-OCR score is below `cover_unreadable_below`, or it has too
    few characters for its box.
  - Unreadable lines get a second read with the Arabic PP-OCRv5 rec model.
  - The line is covered only if that read finds 2 or more Arabic-script letters at confidence
    0.5 or above. Icons read as zero Arabic letters.
  - The model writes text in visual order, so it is reversed before denylist matching.
    `pii._norm` folds Arabic and Urdu letter variants (ى/ی, ك/ک, ه/ہ).
- edge-clipped lines (text running off the left or right screen edge)
- window-rule rectangles (`windows.py`, via Xlib; queried before and after each grab)
- static regions

The "blur" style squashes text to about 1 px per 24 px, so it is not recoverable the way a
Gaussian blur or pixelation can be.

## Config

`config.example.yaml` is the defaults file and is committed. `config.yaml` overrides it, is
git-ignored, and holds the user's real denylist. Never commit it, and never put real personal
strings in tests. When you add a config key, add it to `config.example.yaml` with a comment.

## Leak test (`tools/leaktest.py`)

It plays a scripted synthetic desktop with fake PII:
- typing
- scrolling
- a sliding notification
- dark mode
- 12–20 px fonts
- a dense mono terminal at 16–17 px line spacing
- Urdu lines

It runs the real pipeline in lockstep by default. `--threaded` uses the live capture thread
instead; synthetic rendering is slow there, so fps and latency are not representative.
It checks three things:
1. **Structural:** every frame sent was a SafeFrame or a card.
2. **Ink survival:** almost no glyph pixels of a PII string survive in the output.
3. **Independent judge OCR:** rapidocr's own pipeline at 1.5× must read no PII in the output, and
   it must read PII on the raw frames, so a blind judge can't pass.

A change that makes it FAIL is a regression in the core guarantee.
