"""One test harness: every reader on the same test sets, one report.

python bench/harness.py --langs kn hi --readers parseq,small,small_int8,easyocr --out results/harness

Test sets are listed in bench/testsets.json (see bench/HARNESS.md to add one).
Real photos are scored end to end and kept apart from the synthetic practice crops.
Results are merged into OUT/results.json (keyed by test set and reader), so a later
run with one new reader or one new test set adds to the table; --fresh starts over.
OUT/REPORT.md is rebuilt from everything in results.json each time.

Readers: parseq (big, ~95 MB), small and small_int8 (train/distill.py, in $SMALL_DIR),
small2 and small2_int8 (second training round, in $SMALL2_DIR),
easyocr, tesseract. Times are on one CPU thread, the closest thing here to a phone core.
"""
import argparse, fnmatch, glob, json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "pipeline")]
from textutil import score, cleanup
from langs import LANGS
from eval_real import load_labels, score_photos

READER_NAMES = {"parseq": "big PARSeq", "small": "small PARSeq", "small_int8": "small PARSeq int8",
                "small2": "small round 2", "small2_int8": "small round 2 int8",
                "easyocr": "EasyOCR", "tesseract": "Tesseract"}


def expand(s):
    """${VAR} and ${VAR:-default} from the environment; paths relative to the repo."""
    s = re.sub(r"\$\{(\w+)(?::-([^}]*))?\}", lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), s)
    return s if os.path.isabs(s) else os.path.join(REPO, s)


def load_sets(path):
    out = []
    for e in json.load(open(path, encoding="utf-8"))["sets"]:
        for lang in e.get("langs", [e.get("lang")]):
            for split in e.get("splits", [None]):
                f = lambda s: s.replace("{lang}", lang).replace("{split}", split or "")
                d = {k: (f(v) if isinstance(v, str) else v) for k, v in e.items() if k not in ("langs", "splits")}
                d["lang"], d["split"] = lang, split
                d["labels"], d["images"] = expand(d["labels"]), expand(d["images"])
                out.append(d)
    return out


def missing(ts):
    if not os.path.isfile(ts["labels"]):
        return "no labels at " + ts["labels"]
    if not os.path.isdir(ts["images"]):
        return "no images at " + ts["images"]
    return ""


def load_crop_labels(p):
    if p.endswith(".json"):
        return {k: v["text"] if isinstance(v, dict) else v for k, v in json.load(open(p, encoding="utf-8")).items()}
    out = {}
    for ln in open(p, encoding="utf-8"):
        if ln.strip() and not ln.startswith("#"):
            f, t = ln.rstrip("\n").split("\t", 1)
            out[f] = t
    return out


def score_crops(rd, ts, limit=0):
    """Indian-language reader alone on word crops, as bench/run_bench.py does."""
    from PIL import Image
    labels = load_crop_labels(ts["labels"])
    items = list(labels.items())[:limit or None]
    pairs, times, rows = [], [], []
    for fn, gt in items:
        img = Image.open(os.path.join(ts["images"], fn)).convert("RGB")
        t = time.perf_counter(); pred = cleanup(rd.rec(img), ts["lang"]); times.append(time.perf_counter() - t)
        pairs.append((gt, pred)); rows.append([fn, gt, pred])
    s = score(pairs)
    times.sort()
    s.update({"ms_per_word_median": round(1000 * times[len(times) // 2], 1), "examples": rows[:12]})
    return s


def run_photos(rd, ts, limit=0):
    labels = load_labels(ts["labels"])
    if limit:
        labels = dict(list(labels.items())[:limit])
    return score_photos(rd, labels, ts["images"], ts["lang"])


# kind -> scorer(reader, test set, limit) -> dict. A new kind of test (say, aiming
# help, which scores where the text is rather than what it says) adds a scorer here.
SCORERS = {"photos": run_photos, "crops": score_crops}


def report(res, sets_meta):
    """Markdown tables from results.json entries."""
    order = {n: i for i, n in enumerate(sets_meta)}
    by = {}
    for k, v in res.items():
        by.setdefault(v["set"], {})[v["reader"]] = v
    rk = list(READER_NAMES)
    L = ["# Test harness report", "",
         "Every reader on the same test sets, from `bench/harness.py` (test sets in `bench/testsets.json`).",
         "Times are on one CPU thread. Real photos run the whole pipeline: find the text, cut it into words,",
         "send English words to the English reader, then read the rest.", ""]
    photo = [s for s in by if by[s][next(iter(by[s]))]["kind"] == "photos"]
    crops = [s for s in by if by[s][next(iter(by[s]))]["kind"] == "crops"]
    other = [s for s in by if s not in photo and s not in crops]
    sk = lambda s: order.get(s, 1e9)
    if photo:
        L += ["## Real photos", "",
              "Words found = share of the true Indian-language words that the reader got exactly right;",
              "right when read = share of what it read that was right. English = English words found on mixed signs.", "",
              "| Test set | Photos | Reader | Words found | Right when read | English found | ms per photo |",
              "|---|---|---|---|---|---|---|"]
        for s in sorted(photo, key=sk):
            for r in sorted(by[s], key=lambda r: rk.index(r) if r in rk else 99):
                v = by[s][r]["result"]
                en = f"{v['en_recall']:.0%} of {v['en_words']}" if "en_recall" in v else "-"
                L.append(f"| {s} | {v['photos']} | {READER_NAMES.get(r, r)} | {v['word_recall']:.0%} of {v['words']} "
                         f"| {v['word_precision']:.0%} | {en} | {v['ms_per_photo_median']} |")
        L += [""] + [f"- {s}: {by[s][next(iter(by[s]))]['note']}" for s in sorted(photo, key=sk)
                     if by[s][next(iter(by[s]))].get("note")] + [""]
    if crops:
        L += ["## Synthetic practice images (word crops)", "",
              "Share of crops read exactly right. Each cell: clean / street / hard.", ""]
        langs = sorted({by[s][next(iter(by[s]))]["lang"] for s in crops},
                       key=lambda l: list(LANGS).index(l) if l in LANGS else 99)
        readers = sorted({r for s in crops for r in by[s]}, key=lambda r: rk.index(r) if r in rk else 99)
        L += ["| Language | " + " | ".join(READER_NAMES.get(r, r) for r in readers) + " |",
              "|---|" + "---|" * len(readers)]
        for l in langs:
            cells = []
            for r in readers:
                xs = []
                for sp in ("clean", "street", "hard"):
                    v = by.get(f"synth_{l}_{sp}", {}).get(r)
                    xs.append(f"{v['result']['word_acc']:.0%}" if v else "-")
                cells.append(" / ".join(xs))
            L.append(f"| {LANGS[l]['name'] if l in LANGS else l} | " + " | ".join(cells) + " |")
        L += [""]
        extra = [s for s in crops if not re.fullmatch(r"synth_\w+_(clean|street|hard)", s)]
        if extra:
            L += ["Other crop sets:", "", "| Test set | Reader | Right | n |", "|---|---|---|---|"]
            for s in sorted(extra, key=sk):
                for r, v in by[s].items():
                    L.append(f"| {s} | {READER_NAMES.get(r, r)} | {v['result']['word_acc']:.0%} | {v['result']['n']} |")
            L += [""]
    sizes = {}
    for v in res.values():
        key = (v["reader"], v["lang"])
        d = sizes.setdefault(key, {"size": v["size_mb"], "ms": []})
        if "ms_per_word_median" in v["result"]:
            d["ms"].append(v["result"]["ms_per_word_median"])
    if sizes:
        L += ["## Reader size and speed", "",
              "Size of the Indian-language reader alone. Every reader also needs the text finder (10 MB)",
              "and, for English words, the English reader (24 MB, or about 7 MB at int8).", "",
              "| Reader | Language | Size MB | ms per word |", "|---|---|---|---|"]
        for (r, l), d in sorted(sizes.items(), key=lambda x: (rk.index(x[0][0]) if x[0][0] in rk else 99,
                                                               list(LANGS).index(x[0][1]) if x[0][1] in LANGS else 99)):
            ms = sorted(d["ms"])
            L.append(f"| {READER_NAMES.get(r, r)} | {LANGS[l]['name'] if l in LANGS else l} | {d['size']} | "
                     f"{ms[len(ms) // 2] if ms else '-'} |")
        L += [""]
    for s in other:
        L += [f"## {s}", "", "```", json.dumps({r: v["result"] for r, v in by[s].items()}, ensure_ascii=False)[:2000], "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testsets", default=os.path.join(HERE, "testsets.json"))
    ap.add_argument("--langs", nargs="+", default=list(LANGS))
    ap.add_argument("--readers", default="parseq,small,small_int8,easyocr")
    ap.add_argument("--sets", nargs="*", default=["*"], help="test set names to run (wildcards allowed)")
    ap.add_argument("--out", default=os.path.join(REPO, "results/harness"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos/crops of each set (quick check)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--skip_missing", action="store_true", help="skip readers and test sets that are not there")
    ap.add_argument("--fresh", action="store_true", help="ignore earlier results.json")
    ap.add_argument("--list", action="store_true", help="list the test sets and whether their files are there")
    ap.add_argument("--merge", nargs="*", default=[], help="other results.json files to fold in (runs split across machines)")
    ap.add_argument("--report_only", action="store_true", help="only rebuild REPORT.md from results.json")
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    sets = [s for s in load_sets(a.testsets) if s["lang"] in a.langs
            and any(fnmatch.fnmatch(s["name"], p) for p in a.sets)]
    if a.list:
        for s in sets:
            print(f"{s['name']:24s} {s['lang']} {s['kind']:6s} {missing(s) or 'ready'}"
                  + (f"  (get it with {s['fetch']})" if missing(s) and s.get("fetch") else ""))
        return
    os.makedirs(a.out, exist_ok=True)
    rpath = os.path.join(a.out, "results.json")
    res = {} if a.fresh or not os.path.exists(rpath) else json.load(open(rpath, encoding="utf-8"))
    for m in a.merge:
        res.update(json.load(open(m, encoding="utf-8")))
    if a.report_only or a.merge:
        json.dump(res, open(rpath, "w"), ensure_ascii=False, indent=1)
    if a.report_only:
        sets = []
    for s in list(sets):
        why = missing(s)
        if why:
            if not a.skip_missing:
                sys.exit(f"{s['name']}: {why} (get it with {s.get('fetch')}, or pass --skip_missing)")
            print(f"skip test set {s['name']}: {why}"); sets.remove(s)
    if sets:
        import torch; torch.set_num_threads(a.threads)
        from read_aloud import Reader
    for lang in a.langs:
        ls = [s for s in sets if s["lang"] == lang]
        if not ls:
            continue
        for r in a.readers.split(","):
            try:
                rd = Reader(r, lang)
            except (ValueError, OSError) as e:
                if not a.skip_missing:
                    raise
                print(f"skip reader {r} for {lang}: {e}"); continue
            for s in ls:
                t = time.time()
                out = SCORERS[s["kind"]](rd, s, a.limit)
                res[f"{s['name']}|{r}"] = {"set": s["name"], "reader": r, "reader_name": rd.rec.name, "lang": lang,
                                           "kind": s["kind"], "note": s.get("note", ""), "english": rd.english,
                                           "size_mb": round(rd.rec.size_mb, 1), "limit": a.limit, "result": out}
                main_n = out.get("word_recall", out.get("word_acc"))
                print(f"{s['name']:22s} {r:11s} {main_n:.3f} ({time.time() - t:.0f}s)", flush=True)
                json.dump(res, open(rpath, "w"), ensure_ascii=False, indent=1)
            del rd
    meta = [s["name"] for s in load_sets(a.testsets)]
    open(os.path.join(a.out, "REPORT.md"), "w", encoding="utf-8").write(report(res, meta))
    print("wrote", os.path.join(a.out, "REPORT.md"))


if __name__ == "__main__":
    main()
