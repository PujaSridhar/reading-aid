"""Cut word crops out of unlabelled photos, for training the small reader on real text.

    python train/make_crops.py --images "data/real_kn/src_all/Kannada Text Scene Images" \
        --exclude data/real_kn/labels.tsv --exclude data/real_kn/heldout.tsv --out data/crops/kn

Photos named in any --exclude label file are skipped, so the real-photo test stays unseen.
Same text finder, box cutting and word splitting as pipeline/read_aloud.py. The big reader
labels these crops during training (train/distill.py --real_crops).
"""
import argparse, glob, os, sys
import numpy as np
from PIL import Image, ImageOps
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from read_aloud import order_boxes, crop_quad, split_words  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_h", type=int, default=14)
    a = ap.parse_args()
    skip = set()
    for f in a.exclude:
        skip |= {ln.split("\t")[0] for ln in open(f, encoding="utf-8") if ln.strip() and not ln.startswith("#")}
    from rapidocr import RapidOCR
    det = RapidOCR()
    os.makedirs(a.out, exist_ok=True)
    photos = sorted(p for p in glob.glob(os.path.join(a.images, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png")) and os.path.basename(p) not in skip)
    n = 0
    for k, p in enumerate(photos):
        img = np.array(ImageOps.exif_transpose(Image.open(p)).convert("RGB"))
        d = det(img, use_det=True, use_cls=False, use_rec=False, unclip_ratio=1.8)
        if d.boxes is None:
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        for ln in order_boxes(list(d.boxes)):
            for q in ln:
                for wc in split_words(crop_quad(img, q)):
                    if wc.size[1] >= a.min_h and wc.size[0] >= a.min_h:
                        wc.save(os.path.join(a.out, f"{stem}_{n:06d}.png")); n += 1
        if k % 50 == 0:
            print(f"{k}/{len(photos)} photos, {n} crops", flush=True)
    print(f"{len(photos)} photos ({len(skip)} test photos skipped) -> {n} crops in {a.out}")


if __name__ == "__main__":
    main()
