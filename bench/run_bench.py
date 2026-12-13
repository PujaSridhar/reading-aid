"""Score recognisers on a folder of word crops with labels.json.

python bench/run_bench.py --lang kn --data DIR [--data DIR2] --out results/x.json --models tesseract,easyocr,parseq
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from PIL import Image
from textutil import score, norm, cleanup
import recognisers as R


def build(name, a):
    return R.build(name, a.lang, a.tessdata, a.easyocr_dir, a.parseq_dir, a.ipocr_repo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="tesseract,easyocr,parseq")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads; 1 is closest to a budget phone core")
    ap.add_argument("--tessdata", default=os.environ.get("TESSDATA", ""))
    ap.add_argument("--easyocr_dir", default=os.environ.get("EASYOCR_DIR", ""))
    ap.add_argument("--parseq_dir", default=os.environ.get("PARSEQ_DIR", ""), help="folder with <language>.ckpt")
    ap.add_argument("--lang", default="kn", help="kn hi mr ta te ml bn")
    ap.add_argument("--ipocr_repo", default=os.environ.get("IPOCR_REPO", ""))
    a = ap.parse_args()
    import torch; torch.set_num_threads(a.threads)
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    results = {}
    for m in a.models.split(","):
        try:
            rec = build(m, a)
        except ValueError as e:
            print(f"skip {m}: {e}"); continue
        results[m] = {"model": rec.name, "size_mb": round(rec.size_mb, 1), "splits": {}}
        for d in a.data:
            labels = json.load(open(os.path.join(d, "labels.json"), encoding="utf-8"))
            pairs, times, rows = [], [], []
            for fn, lab in labels.items():
                img = Image.open(os.path.join(d, fn))
                t = time.perf_counter(); pred = cleanup(rec(img), a.lang); times.append(time.perf_counter() - t)
                pairs.append((lab["text"], pred)); rows.append([fn, lab["text"], pred])
            s = score(pairs)
            one = [(g, p) for g, p in pairs if " " not in g.strip()]
            s["single_word"] = {k: v for k, v in score(one).items()}  # crops that hold one word
            s["phrase"] = {k: v for k, v in score([x for x in pairs if " " in x[0].strip()]).items()}
            times.sort()
            s["ms_median"] = round(1000 * times[len(times) // 2], 1)
            s["examples"] = rows[:12]
            split = os.path.basename(os.path.normpath(d))
            results[m]["splits"][split] = s
            print(f"{rec.name:28s} {split:8s} n={s['n']} word_acc={s['word_acc']:.3f} cer={s['cer']:.3f} "
                  f"one_word={s['single_word']['word_acc']:.3f} (n={s['single_word']['n']}) ms={s['ms_median']}", flush=True)
    json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
