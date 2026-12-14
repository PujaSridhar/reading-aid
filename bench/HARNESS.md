# Test harness

`bench/harness.py` runs every reader on the same test sets and writes one report:

```bash
python bench/harness.py --list                       # which test sets are there, and how to get the missing ones
python bench/harness.py --langs kn hi --readers parseq,small,small_int8,easyocr --skip_missing
python bench/harness.py --sets 'real_*' --limit 5    # quick look: first 5 photos of each real set
```

It writes `results/harness/results.json` and `results/harness/REPORT.md`. Results are kept
by test set and reader, so running one new reader or one new test set adds rows to the
existing report (`--fresh` starts over). Times are on one CPU thread, the closest thing to
a phone core, so compare times only between rows made on the same machine.

The report has three parts:

1. **Real photos**, end to end (find the text, cut it into words, send English words to
   the English reader, read the rest). Indian-language words and English words are
   scored apart, so mixed-language signs show both.
2. **Synthetic practice images**: one word or phrase per crop, clean / street / hard,
   for all seven languages. These are easier than real photos and are kept apart from them.
3. **Size and speed** of each reader per language.

## Readers

| Name | What it is |
|---|---|
| `parseq` | the big IndicPhotoOCR reader, about 95 MB |
| `small`, `small_int8` | the small readers trained by `train/distill.py`, read from `$SMALL_DIR/<language>/` |
| `easyocr` | EasyOCR (Kannada, Hindi, Marathi, Tamil, Telugu, Bengali; no Malayalam) |
| `tesseract` | Tesseract fast models |

## Adding a test set

Add an entry to `bench/testsets.json`. Nothing else changes.

```json
{
 "name": "medicine_strips_hi",
 "lang": "hi",
 "kind": "photos",
 "labels": "data/medicine_hi/labels.tsv",
 "images": "${MEDICINE_IMAGES:-data/medicine_hi/photos}",
 "fetch": "photos taken by hand, see data/medicine_hi/README",
 "note": "medicine strips: name and expiry date"
}
```

- `kind: photos` reads whole photos. `labels` is a TSV: `photo.jpg<TAB>line one|line two`,
  with lines starting `#` as comments. English words on the sign go in the same lines;
  they are scored as English.
- `kind: crops` reads one word or phrase per image. `labels` is a `labels.json`
  (`{"file.png": {"text": "..."}}`, as `bench/make_synth.py` writes) or a TSV `file.png<TAB>text`.
- Paths are relative to the repo. `${VAR}` and `${VAR:-default}` come from the environment,
  so photos that can't be copied into the repo can live anywhere.
- `langs` and `splits` with `{lang}` and `{split}` in the paths make one set per language
  and split (see the synthetic entry).

A test that scores something other than the words read, such as aiming help (is the text
in the frame, which way to move the phone), adds a new `kind` with its own scoring function
in the `SCORERS` table in `bench/harness.py`. The scorer gets the reader, the test set entry
and `--limit`, and returns a dict that goes into `results.json`.
