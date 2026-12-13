"""Print the per-language synthetic table from results/synth_<lang>_v2.json (markdown)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from langs import LANGS
R = os.path.join(os.path.dirname(__file__), "..", "results")
print("| Language | Reader | Size MB | Clean | Street | Hard | Hard, one-word crops | ms/crop |")
print("|---|---|---|---|---|---|---|---|")
for lang in LANGS:
    p = os.path.join(R, f"synth_{lang}_v2.json")
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    for m, v in d.items():
        s = v["splits"]
        pct = lambda x: f"{100 * x:.0f}%"
        one = s["hard"].get("single_word", {}).get("word_acc")
        print(f"| {LANGS[lang]['name']} ({s['clean']['n']}) | {m} | {v['size_mb']:.0f} | {pct(s['clean']['word_acc'])} | "
              f"{pct(s['street']['word_acc'])} | {pct(s['hard']['word_acc'])} | {pct(one) if one is not None else '-'} | "
              f"{s['street']['ms_median']:.0f} |")
