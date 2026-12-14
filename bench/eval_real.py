"""End-to-end score on real photos: detect -> read -> clean up, compared with hand transcriptions.

labels.tsv: <file>\t<text>, lines separated by " | ", '#' lines are comments.
Indian-script words and English words are scored apart. Older label files
only have the Indian-script text; English scores appear only where English
words are labelled.

  word_recall     share of labelled Indian-script words found exactly in the output
  word_precision  share of output words (Indian script) that match a labelled word
  cer             edit distance / length on the Indian-script text, spaces removed
  signs_all_right share of photos where every labelled Indian-script word was found
  en_recall       share of labelled English words found (case ignored)
  en_precision    share of output English words that match a labelled English word

python bench/eval_real.py --lang kn --labels data/real_kn/labels.tsv --images DIR --recs parseq,easyocr,tesseract --out results/real_kn.json
"""
import argparse, json, os, re, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from textutil import lev, strip_punct, LATIN  # noqa: E402
from langs import LANGS  # noqa: E402


def load_labels(p):
    out = {}
    for ln in open(p, encoding="utf-8"):
        if ln.startswith("#") or not ln.strip():
            continue
        f, t = ln.rstrip("\n").split("\t")
        out[f] = [strip_punct(x) for x in t.split("|")]
    return out


def score_photos(rd, labels, images, lang):
    """Run a Reader on every labelled photo and score it (see the module docstring)."""
    b = LANGS[lang]["block"]
    in_script = re.compile(f"[\\u{b:04x}-\\u{b + 0x7f:04x}]")
    tot = Counter(); rows = []; ms = []; ed = 0; nch = 0; full = 0
    for f, lines in labels.items():
        t = time.perf_counter(); r = rd.read(os.path.join(images, f)); ms.append(time.perf_counter() - t)
        pred_lines = [strip_punct(x) for x in r["lines"]]
        gt_w = Counter(w for x in lines for w in x.split() if in_script.search(w))
        gt_e = Counter(w.lower() for x in lines for w in x.split() if LATIN.search(w) and not in_script.search(w))
        pr_e = Counter(w.lower() for x in pred_lines for w in x.split() if LATIN.search(w) and not in_script.search(w))
        if gt_e:
            he = sum((gt_e & pr_e).values())
            tot["egt"] += sum(gt_e.values()); tot["epred"] += sum(pr_e.values()); tot["ehit"] += he
        pr_w = Counter(w for x in pred_lines for w in x.split() if in_script.search(w))
        hit = sum((gt_w & pr_w).values())
        tot["gt"] += sum(gt_w.values()); tot["pred"] += sum(pr_w.values()); tot["hit"] += hit
        g = "".join(w for x in lines for w in x.split() if in_script.search(w))
        p = "".join(w for x in pred_lines for w in x.split() if in_script.search(w))
        ed += lev(g, p); nch += len(g)
        full += hit == sum(gt_w.values())
        rows.append({"photo": f, "truth": " | ".join(lines), "read": " | ".join(r["lines"]), "found": f"{hit}/{sum(gt_w.values())}"})
    ms.sort()
    s = {"reader": rd.rec.name, "settings": {"unclip": rd.unclip, "pad": rd.pad, "merge": rd.merge, "split": rd.split}, "photos": len(labels), "words": tot["gt"],
         "word_recall": round(tot["hit"] / tot["gt"], 3),
         "word_precision": round(tot["hit"] / max(tot["pred"], 1), 3),
         "cer": round(ed / nch, 3), "signs_all_right": round(full / len(labels), 3),
         "ms_per_photo_median": round(1000 * ms[len(ms) // 2]), "rows": rows}
    s["english"] = rd.english
    if tot["egt"]:
        s["en_words"] = tot["egt"]
        s["en_recall"] = round(tot["ehit"] / tot["egt"], 3)
        s["en_precision"] = round(tot["ehit"] / max(tot["epred"], 1), 3)
    return s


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
    ap.add_argument("--no_english", action="store_true", help="read every word with the Indian-language reader")
    a = ap.parse_args()
    import torch; torch.set_num_threads(a.threads)
    from read_aloud import Reader
    labels = load_labels(a.labels)
    res = {}
    for rec in a.recs.split(","):
        try:
            rd = Reader(rec, a.lang, split=False if a.no_split else None,
                        unclip=a.unclip, pad=a.pad, merge=a.merge,
                        english=False if a.no_english else None)
        except ValueError as e:
            print("skip", rec, e); continue
        s = score_photos(rd, labels, a.images, a.lang)
        res[rec] = s
        print(f"{a.lang} {rec:10s} recall={s['word_recall']:.3f} precision={s['word_precision']:.3f} "
              f"cer={s['cer']:.3f} all_right={s['signs_all_right']:.3f} ms={s['ms_per_photo_median']}"
              + (f" en_recall={s['en_recall']:.3f} en_precision={s['en_precision']:.3f}" if "en_recall" in s else ""),
              flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
