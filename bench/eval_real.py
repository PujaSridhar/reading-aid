"""End-to-end score on real photos: detect -> read -> clean up, compared with hand transcriptions.

labels.tsv: <file>\t<text>, lines separated by " | ", '#' lines are comments.
Only text in the target script is labelled, so predicted words with no
character of that script (English, numbers) are left out of precision.

  word_recall     share of labelled words found exactly in the output
  word_precision  share of output words (target script) that match a labelled word
  cer             edit distance / length on the whole sign with spaces removed
  signs_all_right share of photos where every labelled word was found

python bench/eval_real.py --lang kn --labels data/real_kn/labels.tsv --images DIR --recs parseq,easyocr,tesseract --out results/real_kn.json
"""
import argparse, json, os, re, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from textutil import lev, strip_punct  # noqa: E402
from langs import LANGS  # noqa: E402


def load_labels(p):
    out = {}
    for ln in open(p, encoding="utf-8"):
        if ln.startswith("#") or not ln.strip():
            continue
        f, t = ln.rstrip("\n").split("\t")
        out[f] = [strip_punct(x) for x in t.split("|")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="kn")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--recs", default="parseq,easyocr,tesseract")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--unclip", type=float, default=1.8)
    ap.add_argument("--pad", type=float, default=0.12)
    ap.add_argument("--merge", action="store_true", help="join overlapping boxes on a line (off: it also joins neighbouring words)")
    ap.add_argument("--no_split", action="store_true")
    a = ap.parse_args()
    import torch; torch.set_num_threads(a.threads)
    from read_aloud import Reader
    b = LANGS[a.lang]["block"]
    in_script = re.compile(f"[\\u{b:04x}-\\u{b + 0x7f:04x}]")
    labels = load_labels(a.labels)
    res = {}
    for rec in a.recs.split(","):
        try:
            rd = Reader(rec, a.lang, split=False if a.no_split else None,
                        unclip=a.unclip, pad=a.pad, merge=a.merge)
        except ValueError as e:
            print("skip", rec, e); continue
        tot = Counter(); rows = []; ms = []; ed = 0; nch = 0; full = 0
        for f, lines in labels.items():
            t = time.perf_counter(); r = rd.read(os.path.join(a.images, f)); ms.append(time.perf_counter() - t)
            pred_lines = [strip_punct(x) for x in r["lines"]]
            gt_w = Counter(w for x in lines for w in x.split())
            pr_w = Counter(w for x in pred_lines for w in x.split() if in_script.search(w))
            hit = sum((gt_w & pr_w).values())
            tot["gt"] += sum(gt_w.values()); tot["pred"] += sum(pr_w.values()); tot["hit"] += hit
            g = "".join(lines).replace(" ", "")
            p = "".join(w for x in pred_lines for w in x.split() if in_script.search(w))
            ed += lev(g, p); nch += len(g)
            full += hit == sum(gt_w.values())
            rows.append({"photo": f, "truth": " | ".join(lines), "read": " | ".join(r["lines"]), "found": f"{hit}/{sum(gt_w.values())}"})
        ms.sort()
        s = {"reader": rd.rec.name, "settings": {"unclip": a.unclip, "pad": a.pad, "merge": a.merge, "split": rd.split}, "photos": len(labels), "words": tot["gt"],
             "word_recall": round(tot["hit"] / tot["gt"], 3),
             "word_precision": round(tot["hit"] / max(tot["pred"], 1), 3),
             "cer": round(ed / nch, 3), "signs_all_right": round(full / len(labels), 3),
             "ms_per_photo_median": round(1000 * ms[len(ms) // 2]), "rows": rows}
        res[rec] = s
        print(f"{a.lang} {rec:10s} recall={s['word_recall']:.3f} precision={s['word_precision']:.3f} "
              f"cer={s['cer']:.3f} all_right={s['signs_all_right']:.3f} ms={s['ms_per_photo_median']}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
