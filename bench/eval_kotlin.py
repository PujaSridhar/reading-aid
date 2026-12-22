"""Score the phone app's reading code (android/core, run on a desktop JVM) on real photos.

python bench/eval_kotlin.py --models DIR --lang kn --labels data/real_kn/heldout.tsv --images IMGDIR --out results/x.json

Photos are turned upright (EXIF) and written as raw RGB first, so the Kotlin code sees
the same pixels the Python pipeline does. The scoring is eval_real.score_photos.
Build the runner first: gradle -p android/jvm :evalcli:installDist
"""
import argparse, json, os, struct, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from PIL import Image, ImageOps
from eval_real import load_labels, score_photos


class Shim:
    """Looks like pipeline Reader to score_photos, answers from the Kotlin run."""
    class R:
        name = "kotlin_onnx"
    rec = R()
    unclip, pad, merge, split, english = 1.8, 0.12, False, True, True

    def __init__(self, out):
        self.out = out

    def read(self, path):
        return self.out[os.path.basename(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--lang", default="kn")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cli", default=os.path.join(REPO, "android/evalcli/build/install/evalcli/bin/evalcli"))
    a = ap.parse_args()
    labels = load_labels(a.labels)
    tmp = tempfile.mkdtemp()
    paths = {}
    for f in labels:
        im = ImageOps.exif_transpose(Image.open(os.path.join(a.images, f))).convert("RGB")
        p = os.path.join(tmp, f + ".rgb")
        with open(p, "wb") as fh:
            fh.write(struct.pack(">ii", im.width, im.height)); fh.write(im.tobytes())
        paths[p] = f
    lst = os.path.join(tmp, "list.txt")
    open(lst, "w").write("\n".join(paths) + "\n")
    res = subprocess.run(["bash", a.cli, a.models, a.lang, lst], capture_output=True, text=True, check=True)
    out = {}
    for ln in res.stdout.splitlines():
        if ln.startswith("{"):
            r = json.loads(ln)
            out[paths[r["file"]]] = r
    ms = sorted(r["ms_detect"] + r["ms_read"] for r in out.values())
    s = score_photos(Shim(out), labels, a.images, a.lang)
    s["ms_per_photo_median"] = ms[len(ms) // 2]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(s, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"{a.lang} kotlin recall={s['word_recall']:.3f} precision={s['word_precision']:.3f} "
          f"all_right={s['signs_all_right']:.3f} ms={s['ms_per_photo_median']}"
          + (f" en_recall={s['en_recall']:.3f}" if "en_recall" in s else ""))


if __name__ == "__main__":
    main()
