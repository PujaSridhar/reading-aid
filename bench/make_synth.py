"""Render a SYNTHETIC Kannada word-image test set (cropped words).

This is a stand-in until real photos arrive. It is useful for comparing
recognisers against each other, not for claiming real-world accuracy.

Two splits:
  clean  - flat text, good contrast, slight rotation
  street - blur, perspective, low light, JPEG, noise, LED-style boards
Usage: python bench/make_synth.py --fonts DIR --words FILE [--extra FILE] --out DIR --n 300
"""
import argparse, json, random, os, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import cv2


def load_words(path, extra, n_extra, rng):
    words = [w.strip() for w in open(path, encoding="utf-8") if w.strip()]
    if extra and os.path.exists(extra):
        ex = [w.strip() for w in open(extra, encoding="utf-8") if 2 <= len(w.strip()) <= 14]
        words += rng.sample(ex, min(n_extra, len(ex)))
    return words


def render(text, font_path, size, fg, bg, rng):
    font = ImageFont.truetype(font_path, size, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = font.getbbox(text, language="kn")
    pad = int(size * 0.35)
    px = int(size * 0.6)  # extra side room so perspective never cuts letters
    w, h = r - l + 2 * px, b - t + 2 * pad
    img = Image.new("RGB", (w, h), bg)
    ImageDraw.Draw(img).text((px - l, pad - t), text, font=font, fill=fg, language="kn")
    return img


def degrade(img, rng, hard):
    a = np.array(img)
    h, w = a.shape[:2]
    ang = rng.uniform(-3, 3) if not hard else rng.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    a = cv2.warpAffine(a, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if hard:
        d = 0.06
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32([[rng.uniform(-d, d) * w, rng.uniform(-d, d) * h] for _ in range(4)])
        a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
        # lighting: gradient shadow / glare
        g = np.linspace(rng.uniform(0.4, 1.0), rng.uniform(0.7, 1.3), w)[None, :, None]
        a = np.clip(a * g, 0, 255).astype(np.uint8)
        if rng.random() < 0.6:
            k = rng.choice([3, 5, 7])
            if rng.random() < 0.5:
                a = cv2.GaussianBlur(a, (k, k), 0)
            else:  # motion blur, e.g. moving bus
                ker = np.zeros((k, k)); ker[k // 2, :] = 1.0 / k
                a = cv2.filter2D(a, -1, ker)
        # low resolution (far away board) then back up
        s = rng.uniform(0.35, 0.7)
        a = cv2.resize(cv2.resize(a, (max(8, int(w * s)), max(8, int(h * s)))), (w, h))
        a = np.clip(a + rng.normal(0, rng.uniform(4, 14), a.shape), 0, 255).astype(np.uint8)
        q = int(rng.uniform(25, 60))
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return Image.fromarray(a)


def colours(rng, hard):
    if not hard or rng.random() < 0.4:
        return (20, 20, 20), rng.choice([(250, 250, 245), (255, 236, 160), (230, 240, 255)])
    # boards: white on blue/green/red, LED amber on black
    return rng.choice([
        ((255, 255, 255), (20, 60, 140)), ((255, 255, 255), (20, 110, 60)),
        ((255, 190, 40), (15, 15, 15)), ((255, 255, 255), (170, 30, 30)), ((30, 30, 30), (240, 200, 30)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", required=True)
    ap.add_argument("--words", required=True)
    ap.add_argument("--extra")
    ap.add_argument("--n_extra", type=int, default=150)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)

    class R:  # numpy-ish helpers on top of random
        uniform = staticmethod(rng.uniform); random = staticmethod(rng.random)
        choice = staticmethod(rng.choice); normal = staticmethod(nrng.normal)

    fonts = sorted(glob.glob(os.path.join(a.fonts, "**", "*.ttf"), recursive=True))
    fonts = [f for f in fonts if "Italic" not in f and "Thambi" not in f]  # Thambi is a Tamil font
    words = load_words(a.words, a.extra, a.n_extra, rng)
    for split, hard in (("clean", False), ("street", True)):
        d = os.path.join(a.out, split); os.makedirs(d, exist_ok=True)
        labels = {}
        for i, w in enumerate(words):
            f = rng.choice(fonts)
            fg, bg = colours(rng, hard)
            img = degrade(render(w, f, rng.randint(36, 64), fg, bg, rng), R, hard)
            name = f"{split}_{i:04d}.png"
            img.save(os.path.join(d, name))
            labels[name] = {"text": w, "font": os.path.basename(f)}
        json.dump(labels, open(os.path.join(d, "labels.json"), "w"), ensure_ascii=False, indent=1)
        print(split, len(labels))


if __name__ == "__main__":
    main()
