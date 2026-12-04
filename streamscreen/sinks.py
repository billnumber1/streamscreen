"""Where safe frames go: a v4l2loopback virtual camera and/or a localhost MJPEG server."""
from __future__ import annotations

import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VirtualCamSink:
    def __init__(self, w: int, h: int, fps: int, device: str):
        import pyvirtualcam
        self.cam = pyvirtualcam.Camera(w, h, fps, fmt=pyvirtualcam.PixelFormat.BGR,
                                       device=device, backend="v4l2loopback")
        log.info("virtual camera: %s", self.cam.device)

    def send(self, img: np.ndarray) -> None:
        self.cam.send(img)

    def close(self):
        self.cam.close()


# MJPEG <img> (renders in every browser, incl. OBS's CEF). An <img> stream freezes on its last
# frame when the server restarts, so a tiny script polls /boot and reloads the page when the
# server's boot id changes or the stream errors. The video itself needs no script.
BOOT_ID = str(time.time_ns())
_PAGE = ("""<!doctype html><html><body style="margin:0;background:#000;overflow:hidden">
<img id="v" src="/stream.mjpg" style="width:100vw;height:100vh;object-fit:contain;display:block">
<script>
var BOOT = "%s";
function reload() { setTimeout(function () { location.reload(); }, 500); }
document.getElementById("v").onerror = reload;
setInterval(function () {
  var x = new XMLHttpRequest();
  x.open("GET", "/boot?" + Date.now());
  x.timeout = 1500;
  x.onload = function () { if (x.status === 200 && x.responseText !== BOOT) reload(); };
  x.send();
}, 2000);
</script></body></html>""" % BOOT_ID).encode()


class MJPEGSink:
    """Serves only on 127.0.0.1. OBS: Browser Source -> http://127.0.0.1:<port>/"""

    def __init__(self, port: int, quality: int = 90):
        self.quality = quality
        self.cond = threading.Condition()
        self.jpg: bytes | None = None
        self.seq = 0
        self.clients = 0
        self._last = None
        sink = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.split("?")[0] in ("/", "/index.html"):
                    self._send(200, "text/html", _PAGE)
                elif self.path.startswith("/boot"):
                    self._send(200, "text/plain", BOOT_ID.encode())
                elif self.path.startswith("/next.jpg"):
                    # long-poll: wait (<= 2 s) for a frame newer than ?after=N
                    try:
                        after = int(self.path.split("after=", 1)[1].split("&")[0])
                    except (IndexError, ValueError):
                        after = -1
                    with sink.cond:
                        sink.cond.wait_for(lambda: sink.jpg is not None and sink.seq != after, timeout=2)
                        seq, data = sink.seq, sink.jpg
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Seq", str(seq))
                    self.send_header("Content-Length", str(len(data or b"")))
                    self.end_headers()
                    self.wfile.write(data or b"")
                elif self.path.startswith("/frame.jpg"):
                    with sink.cond:
                        sink.cond.wait_for(lambda: sink.jpg is not None, timeout=5)
                        data = sink.jpg
                    self._send(200, "image/jpeg", data or b"")
                elif self.path.startswith("/stream.mjpg"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    sink.clients += 1
                    seen = -1
                    try:
                        while True:
                            with sink.cond:
                                sink.cond.wait_for(lambda: sink.seq != seen, timeout=5)
                                seen, data = sink.seq, sink.jpg
                            if data is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        sink.clients -= 1
                else:
                    self._send(404, "text/plain", b"not found")

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        log.info("MJPEG: OBS Browser Source -> http://127.0.0.1:%d/", port)

    def send(self, img: np.ndarray) -> None:
        if img is self._last:
            return  # same frame object as last tick: already encoded
        self._last = img
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()

    def close(self):
        self.srv.shutdown()


def make_sinks(cfg: dict, w: int, h: int) -> list:
    o = cfg["output"]
    sinks = []
    for name in o["sinks"]:
        try:
            if name == "virtualcam":
                sinks.append(VirtualCamSink(w, h, o["fps"], o.get("virtualcam_device")))
            elif name == "mjpeg":
                sinks.append(MJPEGSink(o["mjpeg_port"], o.get("jpeg_quality", 90)))
            else:
                raise ValueError(f"unknown sink {name!r}")
        except Exception as e:
            log.error("sink %s unavailable: %s", name, e)
    if not sinks:
        raise SystemExit("no output sink could be started")
    return sinks
