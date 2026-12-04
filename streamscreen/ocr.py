"""GPU OCR using the PP-OCRv6 det/rec ONNX models shipped with rapidocr.

We run the models ourselves instead of through rapidocr's pipeline because that pipeline is
CPU-bound for screen-sized input: it normalizes on the CPU and copies the full softmax of the
rec model (T x 18710 floats per line, ~70 MB per batch) back to the host. Here the models are
wrapped with extra ONNX nodes:
  det: uint8 NHWC BGR in -> normalize/transpose on GPU -> prob map as uint8 out
  rec: argmax + max over the vocabulary on GPU -> only (N, T) indices/probs come back
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)
CACHE = Path.home() / ".cache" / "streamscreen"


@dataclass
class Line:
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 in the coords of the image passed in
    text: str
    score: float


def _model_dir() -> Path:
    import rapidocr
    return Path(rapidocr.__file__).parent / "models"


def _ensure_model(name: str) -> Path:
    p = _model_dir() / name
    if not p.exists():  # rapidocr downloads models on first use
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
        mt = ModelType.TINY if "tiny" in name else ModelType.SMALL
        RapidOCR(params={"Rec.lang_type": LangRec.CH, "Rec.ocr_version": OCRVersion.PPOCRV6,
                         "Rec.model_type": mt, "Global.log_level": "error"})
    return p


ARABIC_URL = ("https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv5/rec/"
              "arabic_PP-OCRv5_rec_mobile.onnx")
ARABIC_SHA256 = "c1192e632d0baa9146ae5b756a0e635e3dc63c1733737ebfd1629e87144e9295"


def _ensure_arabic(p: Path) -> Path:
    import hashlib
    import urllib.request
    if not p.exists():
        log.info("downloading Arabic-script recognizer (once)")
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(ARABIC_URL, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != ARABIC_SHA256:
            tmp.unlink()
            raise RuntimeError("Arabic model checksum mismatch")
        tmp.rename(p)
    return p


def _wrap_det(src: Path, dst: Path) -> None:
    import onnx
    from onnx import TensorProto, helper
    m = onnx.load(str(src))
    g = m.graph
    old_in, old_out = g.input[0].name, g.output[0].name
    new_in = helper.make_tensor_value_info("img_u8", TensorProto.UINT8, [1, "H", "W", 3])
    nodes = [
        helper.make_node("Cast", ["img_u8"], ["img_f"], to=TensorProto.FLOAT),
        helper.make_node("Transpose", ["img_f"], ["img_nchw"], perm=[0, 3, 1, 2]),
        helper.make_node("Mul", ["img_nchw", "ss_scale"], ["img_s"]),
        helper.make_node("Sub", ["img_s", "ss_one"], [old_in]),
    ]
    post = [
        helper.make_node("Mul", [old_out, "ss_255"], ["prob_255"]),
        helper.make_node("Cast", ["prob_255"], ["prob_u8"], to=TensorProto.UINT8),
    ]
    g.initializer.extend([helper.make_tensor("ss_scale", TensorProto.FLOAT, [], [1 / 127.5]),
                          helper.make_tensor("ss_one", TensorProto.FLOAT, [], [1.0]),
                          helper.make_tensor("ss_255", TensorProto.FLOAT, [], [255.0])])
    for n in reversed(nodes):
        g.node.insert(0, n)
    g.node.extend(post)
    del g.input[:]
    g.input.append(new_in)
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("prob_u8", TensorProto.UINT8, None))
    onnx.save(m, str(dst))


def _wrap_rec(src: Path, dst: Path) -> list[str]:
    import onnx
    from onnx import TensorProto, helper
    m = onnx.load(str(src))
    g = m.graph
    out = g.output[0].name
    g.node.extend([helper.make_node("ArgMax", [out], ["idx"], axis=2, keepdims=0),
                   helper.make_node("ReduceMax", [out], ["prob"], axes=[2], keepdims=0)])
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info("idx", TensorProto.INT64, None),
                     helper.make_tensor_value_info("prob", TensorProto.FLOAT, None)])
    chars = next(p.value for p in m.metadata_props if p.key == "character").splitlines()
    onnx.save(m, str(dst))
    return chars


ARABIC_SCRIPT = re.compile(r"[\u0600-\u065f\u066e-\u06d3\u06d5\u06fa-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufefc]")


class RecModel:
    """A PP-OCR CTC recognizer, wrapped so argmax/max run on the GPU."""

    def __init__(self, src: Path, tag: str, so, provs, batch: int = 16):
        import onnxruntime as ort
        rec_p, chars_p = CACHE / f"rec_{tag}_wrapped.onnx", CACHE / f"rec_{tag}_chars.txt"
        if not rec_p.exists() or not chars_p.exists():
            chars_p.write_text("\n".join(_wrap_rec(src, rec_p)))
        # index 0 = CTC blank, last = space (PaddleOCR convention)
        self.chars = ["\0"] + chars_p.read_text().split("\n") + [" "]
        self.sess = ort.InferenceSession(str(rec_p), so, providers=provs)
        self.inp = self.sess.get_inputs()[0].name
        self.batch = batch

    def __call__(self, img: np.ndarray, boxes) -> list[tuple[str, float]]:
        crops = []
        for x0, y0, x1, y1 in boxes:
            c = img[y0:y1, x0:x1]
            rw = max(int(math.ceil(48 * c.shape[1] / max(c.shape[0], 1))), 8)
            crops.append(cv2.resize(c, (rw, 48), interpolation=cv2.INTER_LINEAR))
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        res: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        for b in range(0, len(order), self.batch):
            ids = order[b:b + self.batch]
            bw = max(320, max(crops[i].shape[1] for i in ids))
            bw += -bw % 32  # fewer distinct shapes for cuDNN
            batch = np.zeros((len(ids), 48, bw, 3), np.float32)
            for j, i in enumerate(ids):
                batch[j, :, :crops[i].shape[1]] = crops[i] / 127.5 - 1.0
            idx, prob = self.sess.run(None, {self.inp: np.ascontiguousarray(batch.transpose(0, 3, 1, 2))})
            for j, i in enumerate(ids):
                res[i] = self._ctc(idx[j], prob[j])
        return res

    def _ctc(self, idx: np.ndarray, prob: np.ndarray) -> tuple[str, float]:
        keep = idx != 0
        keep[1:] &= idx[1:] != idx[:-1]
        sel = idx[keep]
        if len(sel) == 0:
            return "", 0.0
        return "".join(self.chars[k] if k < len(self.chars) else "" for k in sel), float(prob[keep].mean())


class OCR:
    def __init__(self, use_cuda: bool = True, upscale: float = 1.0, rec_model: str = "small",
                 det_thresh: float = 0.3, box_thresh: float = 0.4, unclip: float = 1.6, rec_batch: int = 16):
        import onnxruntime as ort
        if use_cuda:
            ort.preload_dlls()  # pip-installed CUDA 13 / cuDNN 9 wheels are not on the loader path
        ort.set_default_logger_severity(3)
        CACHE.mkdir(parents=True, exist_ok=True)
        det_src = _ensure_model("PP-OCRv6_det_small.onnx")
        rec_src = _ensure_model(f"PP-OCRv6_rec_{rec_model}.onnx")
        det_p = CACHE / "det_wrapped.onnx"
        if not det_p.exists():
            _wrap_det(det_src, det_p)
        provs = ([("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})] if use_cuda else []) \
            + ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.det = ort.InferenceSession(str(det_p), so, providers=provs)
        self.rec = RecModel(rec_src, rec_model, so, provs, rec_batch)
        # second-opinion reader for Arabic script (Urdu): used only on lines the main model
        # can't read, to tell non-Latin text (cover) from icons (leave alone)
        ar = _model_dir() / "arabic_PP-OCRv5_rec_mobile.onnx"
        self.arabic = RecModel(_ensure_arabic(ar), "arabic", so, provs, rec_batch)
        self.on_gpu = "CUDAExecutionProvider" in self.det.get_providers()
        if use_cuda and not self.on_gpu:
            log.warning("OCR is running on CPU - expect low FPS")
        self.upscale, self.det_thresh, self.box_thresh = upscale, det_thresh, box_thresh
        self.unclip = unclip
        self._k = np.ones((2, 2), np.uint8)

    # ---------- detection ----------
    def detect(self, img: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        ph, pw = -h % 32, -w % 32
        x = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE) if ph or pw else img
        prob = self.det.run(None, {"img_u8": np.ascontiguousarray(x[None])})[0][0, 0, :h, :w]
        binm = (prob >= int(self.det_thresh * 255)).astype(np.uint8)
        binm = cv2.dilate(binm, self._k)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
        boxes = []
        for i in range(1, n):
            x0, y0, bw, bh, area = stats[i]
            if min(bw, bh) < 3:
                continue
            if prob[y0:y0 + bh, x0:x0 + bw][lab[y0:y0 + bh, x0:x0 + bw] == i].mean() < self.box_thresh * 255:
                continue
            d = bw * bh * self.unclip / (2 * (bw + bh))  # PaddleOCR-style unclip for a rectangle
            boxes.append((max(int(x0 - d), 0), max(int(y0 - d), 0),
                          min(int(math.ceil(x0 + bw + d)), w), min(int(math.ceil(y0 + bh + d)), h)))
        return boxes

    # ---------- recognition ----------
    def recognize(self, img: np.ndarray, boxes) -> list[tuple[str, float]]:
        return self.rec(img, boxes)

    def read_arabic(self, img: np.ndarray, boxes) -> list[tuple[str, float]]:
        return self.arabic(img, boxes) if boxes else []

    def __call__(self, img_bgr: np.ndarray) -> list[Line]:
        s = self.upscale
        img = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s != 1 else img_bgr
        boxes = self.detect(img)
        if not boxes:
            return []
        out = []
        for (x0, y0, x1, y1), (t, sc) in zip(boxes, self.recognize(img, boxes)):
            out.append(Line((int(x0 / s), int(y0 / s), int(math.ceil(x1 / s)), int(math.ceil(y1 / s))), t, sc))
        return out

    def warmup(self, w: int = 1920, h: int = 1080):
        img = np.full((h, w, 3), 255, np.uint8)
        cv2.putText(img, "warmup 123", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        for hh in (h, 128, 96, 160, 64):
            self(img[:hh])
        for bw in (40, 120, 400):
            self.read_arabic(img, [(0, 0, bw, 24)] * 3)
