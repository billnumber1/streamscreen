# StreamScreen

**Blur personal info on your screen before it reaches your stream.**

StreamScreen sits between your monitor and OBS. It captures the screen and reads every line of
text with GPU OCR. Anything that looks like personal info gets covered: emails, phone numbers,
addresses, IPs, card numbers, API keys, your name. OBS only ever receives the covered frames.

![Your screen vs. what OBS receives (all data shown is fake test data)](docs/demo.png)

## Requirements

- **Linux with an X11 session.** It captures through X11, so Wayland is not supported.
- **An NVIDIA GPU with a recent driver.** Development used an RTX 5070 Ti with CUDA 13 via pip
  wheels. CPU fallback works but is too slow for live use.
- **Python 3.10+** and **OBS Studio**.

## What it promises, and what it doesn't

- **Strict: no unfiltered frame ever reaches OBS.**
  - OBS gets either a frame that was checked and covered, or a status card ("Starting...",
    "Be right back").
  - The card shows on startup, on any error, and when you press the panic hotkey.
  - Unchanged parts of the screen reuse earlier verdicts only when their pixels are
    bit-identical. Anything that changed is re-read before the frame goes out.
- **Best effort: spotting personal info.**
  - Detection is OCR plus rules, plus your own list of names and places.
  - Text the OCR misreads, and personal info that matches no rule, gets through.
  - It is a safety net, not a guarantee. Keep the panic hotkey handy.

**Remove every Display Capture or Window Capture of the filtered monitor from your OBS
scenes.** If you leave one in, OBS still shows the raw screen.

## What gets covered

- **Emails** (including half-typed ones), **phone numbers**, **IPv4 and IPv6**, **MAC
  addresses**, **card numbers** (Luhn-checked), **IBANs**, **SSN** and **CNIC** numbers,
  **street addresses**, **GPS coordinates** and **crypto wallets**.
- **API keys and tokens:** OpenAI, GitHub, AWS, Google, Slack, JWTs, `password=...` lines,
  stream keys, and long random secrets.
- **Your denylist:** real name, city, street, usernames, family names and so on. It tolerates
  OCR mistakes and typed prefixes. Your login name and hostname are added automatically.
- **Urdu and Arabic text.** Text the main OCR can't read gets a second read with an
  Arabic-script model, and is covered if it turns out to be Urdu or Arabic. Icons are left
  alone. Urdu names in the denylist are matched too.
- **Whole windows** by class or title, such as password managers or mail. Also **fixed
  screen regions** you choose, and **text cut off at the screen edge**.

Covers squash the text to about 1 pixel per 24, so it can't be recovered the way pixelation
or a light blur sometimes can.

## Performance

These figures are from 1080p on an RTX 5070 Ti. Only the changed rows of the screen are re-read.

| Situation | Analyzed fps | Lag |
| --- | --- | --- |
| Normal desktop use | ~26–28 | 40–80 ms |
| While OBS is streaming | ~12 | ~200 ms |
| Full-screen OCR, worst case | — | ~50 ms per frame |

## Install

```bash
git clone https://github.com/billnumber1/streamscreen && cd streamscreen
conda create -n streamscreen python=3.11 && conda activate streamscreen   # or any venv
pip install -r requirements.txt
cp config.example.yaml config.yaml   # put YOUR name, city, usernames... in pii.denylist
./run.sh check                       # one-frame dry run -> check_output.png
./run.sh                             # start
```

The OCR models (PP-OCRv6 via rapidocr, plus PP-OCRv5 Arabic) download on first start.

### Getting it into OBS

- **Browser Source (no root needed):**
  1. Add a *Browser* source with URL `http://127.0.0.1:8791/`, width 1920, height 1080.
  2. The server listens on localhost only.
  3. The page reloads itself when StreamScreen restarts.
- **Virtual camera (lower lag, needs sudo once):**
  1. Run `./setup_virtualcam.sh`.
  2. Set `output.sinks: [virtualcam]` in `config.yaml`.
  3. Add a *Video Capture Device (V4L2)* source and pick "StreamScreen".

### Run it all the time (systemd user service)

```bash
cp streamscreen.service ~/.config/systemd/user/   # edit ExecStart if you cloned elsewhere
systemctl --user daemon-reload && systemctl --user enable --now streamscreen
journalctl --user -u streamscreen -f              # logs
systemctl --user restart streamscreen             # after editing config.yaml
```

### Hotkeys

- `Ctrl+Alt+B`: panic. Replaces the stream with "Be right back". Press again to undo.
- `Ctrl+Alt+Y`: cover all text.

## Gaps to handle yourself

- **Desktop notifications.** GNOME draws its banners inside the shell, so window rules can't
  match them. A message with no number or email in it also looks like normal text. Turn
  banners off while live:
  `gsettings set org.gnome.desktop.notifications show-banners false`.
- **Images.** Photos, ID cards and maps are not detected. Cover them with window rules or
  `static_regions`.
- **Scripts other than Latin, CJK and Arabic** (Hindi, Cyrillic and others) are not covered.

## Testing

```bash
python -m pytest -q tests          # unit tests
python tools/leaktest.py --save    # end-to-end leak test
```

The leak test plays a scripted fake desktop through the real pipeline and checks every output
frame. The desktop includes:
- typing
- scrolling
- a dense terminal
- dark mode
- 12–20 px fonts
- a sliding notification
- Urdu text
- icons

The checks are:
- **Structural:** every frame that reached the output was either analyzed or a status card.
- **Ink survival:** none of the fake personal info's glyph pixels survive.
- **Independent OCR:** a second OCR pipeline reads no personal info in the output. It must read
  it on the raw frames, so a blind judge can't pass.
- **Icons:** icons are not covered.

## Related projects

- [obs-ytsucks](https://github.com/temperne/obs-ytsucks): an OBS OCR filter for personal info.
- [Stream Privacy Guard](https://github.com/neanicc/stream-privacy-guard): an OBS filter for
  faces and personal info, with a fixed delay.
- [obs-ocr](https://github.com/locaal-ai/obs-ocr): an OCR plugin with a text mask you can
  combine with a blur.

Those are native OBS filters. StreamScreen is a separate process, which makes it Linux-only.
In return:
- it never sends an unchecked frame to OBS;
- it re-reads only what changed, so there's no fixed delay;
- it handles Urdu and Arabic text.

## License

MIT
