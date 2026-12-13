"""Render a SYNTHETIC word-image test set (cropped words) for one language.

Useful for comparing recognisers against each other, not for claiming
real-world accuracy (see bench/eval_real.py for real photos).

Three splits:
  clean  - flat text, good contrast, slight rotation
  street - blur, perspective, low light, JPEG, noise, LED-style boards
  hard   - street plus a glare spot, very dim light, or a medicine-strip look
           (grey print on shiny silver foil)
Usage: python bench/make_synth.py --lang hi --fonts DIR --words FILE [--extra FILE] --out DIR
"""
import argparse, json, random, os, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import cv2


def load_words(path, extra, n_extra, rng):
    # PARSeq reads at most 25 characters, so very long phrases are left out for every reader
    words = [w.strip() for w in open(path, encoding="utf-8") if 0 < len(w.strip()) <= 24]
    if extra and os.path.exists(extra):
        ex = [w.strip() for w in open(extra, encoding="utf-8") if 2 <= len(w.strip()) <= 14]
        words += rng.sample(ex, min(n_extra, len(ex)))
    return words


LANG = "kn"


def render(text, font_path, size, fg, bg, rng):
    font = ImageFont.truetype(font_path, size, layout_engine=ImageFont.Layout.RAQM)
    l, t, r, b = font.getbbox(text, language=LANG)
    pad = int(size * 0.35)
    px = int(size * 0.6)  # extra side room so perspective never cuts letters
    w, h = r - l + 2 * px, b - t + 2 * pad
    img = Image.new("RGB", (w, h), bg)
    ImageDraw.Draw(img).text((px - l, pad - t), text, font=font, fill=fg, language=LANG)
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


def foil(w, h, rng):
    """Silver blister-pack foil: grey with a soft diagonal sheen and fine lines."""
    x = np.linspace(0, 1, w)[None, :]; y = np.linspace(0, 1, h)[:, None]
    sheen = np.exp(-((x + y * 0.6 - rng.uniform(0.2, 1.0)) ** 2) / 0.03)
    base = 150 + 70 * sheen + 6 * np.sin(np.arange(w)[None, :] * 1.7)
    return np.clip(np.repeat(base[:, :, None], 3, 2), 0, 255)


def make_hard(img, rng, kind):
    a = np.array(img).astype(np.float32)
    h, w = a.shape[:2]
    if kind == "glare":  # bright reflection over part of the word
        cx, cy, r = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h, rng.uniform(0.25, 0.5) * w
        yy, xx = np.mgrid[0:h, 0:w]
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2))[:, :, None]
        a = a * (1 - 0.85 * g) + 255 * 0.85 * g
    elif kind == "dark":  # dim evening light: low contrast, strong noise
        a = a * rng.uniform(0.15, 0.3) + rng.uniform(5, 20)
        a = a + rng.normal(0, rng.uniform(6, 12), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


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
    ap.add_argument("--lang", default="kn")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    global LANG
    LANG = a.lang
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)

    class R:  # numpy-ish helpers on top of random
        uniform = staticmethod(rng.uniform); random = staticmethod(rng.random)
        choice = staticmethod(rng.choice); normal = staticmethod(nrng.normal)

    fonts = sorted(glob.glob(os.path.join(a.fonts, "**", "*.ttf"), recursive=True))
    fonts = [f for f in fonts if "Italic" not in f]
    words = load_words(a.words, a.extra, a.n_extra, rng)
    for split, hard in (("clean", False), ("street", True), ("hard", True)):
        d = os.path.join(a.out, split); os.makedirs(d, exist_ok=True)
        labels = {}
        for i, w in enumerate(words):
            f = rng.choice(fonts)
            fg, bg = colours(rng, hard)
            kind = None
            if split == "hard":
                kind = rng.choice(["glare", "dark", "foil"])
                if kind == "foil":  # small grey print, like a tablet strip
                    fg, bg = (rng.randint(40, 90),) * 3, (190, 190, 190)
            size = rng.randint(22, 34) if kind == "foil" else rng.randint(36, 64)
            img = render(w, f, size, fg, bg, rng)
            if kind == "foil":
                t = np.array(img).astype(np.float32); mask = (t.mean(2, keepdims=True) < 150)
                t = np.where(mask, t, foil(t.shape[1], t.shape[0], rng)); img = Image.fromarray(t.astype(np.uint8))
            img = degrade(img, R, hard)
            if kind in ("glare", "dark"):
                img = make_hard(img, R, kind)
            name = f"{split}_{i:04d}.png"
            img.save(os.path.join(d, name))
            labels[name] = {"text": w, "font": os.path.basename(f), "kind": kind}
        json.dump(labels, open(os.path.join(d, "labels.json"), "w"), ensure_ascii=False, indent=1)
        print(split, len(labels))


if __name__ == "__main__":
    main()
