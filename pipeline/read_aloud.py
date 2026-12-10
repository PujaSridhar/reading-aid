"""End-to-end offline read-aloud: photo -> find text -> read Kannada -> speak.

python pipeline/read_aloud.py PHOTO [--rec parseq|easyocr|tesseract] [--wav out.wav]

Stages (all offline once models are on disk):
  1. Find text lines: PP-OCRv6 det_small ONNX (9.9 MB, ships inside the rapidocr wheel)
  2. Read each line: one of the Kannada recognisers in bench/recognisers.py
  3. Clean up (anusvara vs zero, stray marks)
  4. Speak: eSpeak NG Kannada voice to a WAV file
Model paths come from env vars: TESSDATA, EASYOCR_DIR, PARSEQ_KN, IPOCR_REPO.
"""
import argparse, json, os, sys, time
import numpy as np
from PIL import Image
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
sys.path.insert(0, HERE)
from textutil import cleanup  # noqa: E402
import recognisers as R  # noqa: E402
from tts_espeak import synth_to_wav  # noqa: E402


def drop_fragments(boxes):
    """Drop small boxes that sit inside a bigger box's span (stray subscript pieces)."""
    qs = [np.asarray(q, dtype=np.float32) for q in boxes]
    keep = []
    for i, q in enumerate(qs):
        x0, x1, y0, y1 = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
        frag = False
        for j, o in enumerate(qs):
            if i == j:
                continue
            ox0, ox1, oy0, oy1 = o[:, 0].min(), o[:, 0].max(), o[:, 1].min(), o[:, 1].max()
            small = (y1 - y0) < 0.6 * (oy1 - oy0) and (x1 - x0) < 0.3 * (ox1 - ox0)
            near = x0 >= ox0 - 0.1 * (ox1 - ox0) and x1 <= ox1 + 0.1 * (ox1 - ox0) + (oy1 - oy0) \
                and y0 < oy1 + 0.5 * (oy1 - oy0) and y1 > oy0
            if small and near:
                frag = True
                break
        if not frag:
            keep.append(q)
    return keep


def order_boxes(boxes):
    """Top-to-bottom, then left-to-right within a line."""
    boxes = drop_fragments(boxes)
    items = []
    for q in boxes:
        q = np.asarray(q, dtype=np.float32)
        items.append((q[:, 1].mean(), q[:, 0].min(), q, q[:, 1].max() - q[:, 1].min()))
    items.sort(key=lambda t: t[0])
    lines, cur = [], []
    for it in items:
        if cur and abs(it[0] - np.mean([c[0] for c in cur])) > 0.5 * np.median([c[3] for c in cur]):
            lines.append(sorted(cur, key=lambda t: t[1])); cur = []
        cur.append(it)
    if cur:
        lines.append(sorted(cur, key=lambda t: t[1]))
    return [[c[2] for c in ln] for ln in lines]


def crop_quad(img, q, pad=0.08):
    q = q.copy()
    w = int(max(np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[2])))
    h = int(max(np.linalg.norm(q[0] - q[3]), np.linalg.norm(q[1] - q[2])))
    c = q.mean(0); q = c + (q - c) * (1 + pad)
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(q.astype(np.float32), dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE)
    if h > 1.5 * w:  # vertical box: probably rotated text
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return Image.fromarray(out)


def split_words(crop: Image.Image, min_gap=0.14):
    """Cut a text-line crop into word crops at wide vertical gaps.

    Needed for word-level readers (PARSeq was trained on single words and
    drops spaces). Gap must be wider than min_gap x line height.
    """
    g = np.asarray(crop.convert("L"))
    h, w = g.shape
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # text is the minority colour
    ink = bw == 0 if (bw == 0).mean() < 0.5 else bw == 255
    core = ink[int(h * 0.15): int(h * 0.85)]  # ignore top/bottom border bleed
    cols = core.sum(0) > max(1, 0.02 * core.shape[0])
    # Kannada letters already have small gaps between them, so a word gap is
    # one clearly wider than the typical letter gap on this line.
    runs, run, seen = [], 0, False
    for on in cols:
        if on:
            if seen and run:
                runs.append(run)
            seen, run = True, 0
        else:
            run += 1
    thr = max(min_gap * h, 2.2 * float(np.median(runs))) if runs else w
    words, start, gap = [], None, 0
    for x, on in enumerate(cols):
        if on:
            if start is None:
                start = x
            gap = 0
        elif start is not None:
            gap += 1
            if gap > thr:
                words.append((start, x - gap + 1)); start = None; gap = 0
    if start is not None:
        end = len(cols)
        while end > start and not cols[end - 1]:
            end -= 1
        words.append((start, end))
    words = [(a, b) for a, b in words if b - a > 0.15 * h]
    if len(words) <= 1:
        return [crop]
    pad = int(0.12 * h)
    return [crop.crop((max(0, a - pad), 0, min(w, b + pad), h)) for a, b in words]


class Reader:
    def __init__(self, rec="parseq", split=None):
        self.split = (rec == "parseq") if split is None else split
        self.unclip = 2.0
        from rapidocr import RapidOCR
        self.det = RapidOCR()
        self.rec = {"parseq": lambda: R.ParseqKannada(os.environ["PARSEQ_KN"], os.environ["IPOCR_REPO"]),
                    "easyocr": lambda: R.EasyOCRKannada(os.environ["EASYOCR_DIR"]),
                    "tesseract": lambda: R.Tesseract(os.environ["TESSDATA"])}[rec]()

    def read(self, path):
        t0 = time.perf_counter()
        img = np.array(Image.open(path).convert("RGB"))
        # Larger unclip so Kannada subscript letters (ottakshara) stay inside the box
        d = self.det(img, use_det=True, use_cls=False, use_rec=False, unclip_ratio=self.unclip)
        t1 = time.perf_counter()
        boxes = [] if d.boxes is None else list(d.boxes)
        lines = []
        for ln in order_boxes(boxes):
            words = []
            for q in ln:
                c = crop_quad(img, q)
                for wc in (split_words(c) if self.split else [c]):
                    words.append(cleanup(self.rec(wc)))
            words = [w for w in words if w]
            if words:
                lines.append(" ".join(words))
        t2 = time.perf_counter()
        return {"lines": lines, "n_boxes": len(boxes),
                "ms_detect": round(1000 * (t1 - t0)), "ms_read": round(1000 * (t2 - t1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", nargs="+")
    ap.add_argument("--rec", default="parseq")
    ap.add_argument("--wav_dir", default=None)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import torch; torch.set_num_threads(a.threads)
    rd = Reader(a.rec)
    for p in a.photo:
        r = rd.read(p)
        text = ". ".join(r["lines"])
        if a.wav_dir and text:
            os.makedirs(a.wav_dir, exist_ok=True)
            wav = os.path.join(a.wav_dir, os.path.splitext(os.path.basename(p))[0] + f"_{a.rec}.wav")
            t = time.perf_counter(); r["audio_s"] = round(synth_to_wav(text, wav), 2)
            r["ms_speak"] = round(1000 * (time.perf_counter() - t)); r["wav"] = wav
        r["photo"] = os.path.basename(p); r["text"] = text
        print(json.dumps(r, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
