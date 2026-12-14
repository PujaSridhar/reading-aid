"""Write a training word list for one language from Wikipedia (CC BY-SA), most common first.

    python train/words.py --lang kn            # -> data/words/kn.txt (not committed)

Run where huggingface.co is reachable (the Rutgers login node). Downloads one or two
parquet files of the wikimedia/wikipedia dump for that language, keeps words written
fully in the language's script (zero-width joiners allowed), 1-25 letters, seen at
least twice, and drops every word of the synthetic test set so test scores stay fair.
"""
import argparse, collections, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
from langs import LANGS  # noqa: E402
from distill import test_words  # noqa: E402


def words_from_text(texts, lang):
    b = LANGS[lang]["block"]
    tok = re.compile(f"[\\u{b:04x}-\\u{b + 0x7f:04x}\\u200c\\u200d]+")
    c = collections.Counter()
    for t in texts:
        for w in tok.findall(t):
            w = w.strip("‌‍")
            if 0 < len(w) <= 25:
                c[w] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=list(LANGS))
    ap.add_argument("--dump", default="20231101")
    ap.add_argument("--files", type=int, default=2, help="parquet files to read at most")
    ap.add_argument("--max_words", type=int, default=300000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--from_text", default=None, help="use a local text file instead of Wikipedia")
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, "..", "data", "words", f"{a.lang}.txt")
    if a.from_text:
        c = words_from_text(open(a.from_text, encoding="utf-8"), a.lang)
    else:
        from huggingface_hub import HfApi, hf_hub_download
        import pyarrow.parquet as pq
        repo, prefix = "wikimedia/wikipedia", f"{a.dump}.{a.lang}/"
        files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix))[:a.files]
        assert files, f"no Wikipedia dump {prefix} found"
        c = collections.Counter()
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset")
            texts = pq.read_table(p, columns=["text"]).column("text").to_pylist()
            c.update(words_from_text(texts, a.lang))
            print(f, len(texts), "articles", flush=True)
    bad = test_words(a.lang)
    keep = [w for w, n in c.most_common() if n >= 2 and w not in bad][:a.max_words]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(keep) + "\n")
    print(f"{len(keep)} words -> {out}; most common: {' '.join(keep[:10])}")


if __name__ == "__main__":
    main()
