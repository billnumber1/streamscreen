# StreamScreen

Live screen-sharing filter for streaming. It captures your monitor, reads all the text on it
with GPU OCR, covers anything that looks like personal info, and hands **only the covered
frames** to OBS.

## What is guaranteed and what isn't

- **Guaranteed by construction:** OBS never receives a frame that was not analyzed and
  covered. The output can only show analyzed frames or a status card ("Starting...",
  "Be right back"). It shows a card until the first frame is analyzed, on any error, and in
  panic mode. Unchanged screen regions reuse earlier results only when their pixels are
  bit-identical. Anything that changed is re-read before the frame can go out.
- **Best effort:** *recognising* personal info. Detection relies on OCR plus rules (regexes
  for emails, phones, IPs, cards, keys, addresses… plus **your own denylist**). Text the OCR
  can't read, or info that matches no rule, gets through. Use the denylist, the window rules
  and the panic hotkey to cover the gaps.

**You must remove every Display Capture / Window Capture of this monitor from your OBS
scenes.** Otherwise OBS still has the raw screen.

## Setup

```bash
conda create -n streamscreen python=3.11 && conda activate streamscreen
pip install -r requirements.txt
cp config.example.yaml config.yaml   # then put YOUR name, address, usernames... in pii.denylist
./run.sh                             # = python -m streamscreen run
```

### Getting it into OBS

- **Browser source (no sudo):** add a *Browser* source with URL
  `http://127.0.0.1:8791/`, width 1920, height 1080. The server listens on localhost only.
- **Virtual camera (lower latency, needs sudo once):** run `./setup_virtualcam.sh`. Then set
  `output.sinks: [virtualcam]` in `config.yaml` and add a *Video Capture Device (V4L2)*
  source → "StreamScreen".

### Hotkeys

- `Ctrl+Alt+B`: panic. Covers the whole screen.
- `Ctrl+Alt+Y`: cover all text.

### Gaps the OCR can't close

- **Desktop notifications.** GNOME draws banners inside the shell, so window rules can't
  match them. A chat message with no number or email in it also looks like ordinary text.
  Turn banners off while live:
  `gsettings set org.gnome.desktop.notifications show-banners false` (`true` restores them).
- **Urdu / Arabic script.** The main OCR reads Latin and CJK text. Anything it can't read gets
  a second read with an Arabic-script model. Urdu text is covered, and icons are left alone.
  Urdu names in your denylist are matched too. Text in other scripts (Hindi, Cyrillic, ...)
  is not covered.
- **Images.** Photos, ID cards and maps are not detected. Use window rules or `static_regions`.

## Commands

```bash
./run.sh monitors   # list monitors (set capture.monitor)
./run.sh windows    # list windows + which ones the window rules cover
./run.sh check      # analyze one frame of your screen -> check_output.png + flagged lines
python -m pytest -q tests          # unit tests
python tools/leaktest.py --save    # end-to-end leak test on a synthetic desktop
```

### Always on (systemd user service)

```bash
cp streamscreen.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now streamscreen
journalctl --user -u streamscreen -f     # logs; restart after editing config.yaml:
systemctl --user restart streamscreen
```
