#!/usr/bin/env bash
# One-time (needs sudo): install + load v4l2loopback so StreamScreen can appear in OBS as a
# camera at /dev/video10. Then set `sinks: [virtualcam]` (or [virtualcam, mjpeg]) in config.yaml.
set -euo pipefail
if command -v mokutil >/dev/null && mokutil --sb-state 2>/dev/null | grep -q enabled; then
  echo "Secure Boot is enabled: the v4l2loopback DKMS module must be signed (you'll be asked to enroll a MOK key on reboot)."
fi
sudo apt-get install -y v4l2loopback-dkms v4l2loopback-utils
sudo modprobe -r v4l2loopback 2>/dev/null || true
sudo modprobe v4l2loopback video_nr=10 card_label=StreamScreen exclusive_caps=1
# load at every boot
echo v4l2loopback | sudo tee /etc/modules-load.d/streamscreen-v4l2loopback.conf >/dev/null
echo "options v4l2loopback video_nr=10 card_label=StreamScreen exclusive_caps=1" | \
  sudo tee /etc/modprobe.d/streamscreen-v4l2loopback.conf >/dev/null
ls -l /dev/video10
