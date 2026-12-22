# Reading aid for Indian languages

An offline app that reads text aloud for blind and low-vision people in India:
bus boards, medicine strips, shop signs. Point the phone, hear the words, no internet.

Status (13 Dec 2026): a working pipeline on a laptop or cloud CPU for **Kannada, Hindi,
Marathi, Tamil, Telugu, Malayalam and Bengali**. On 32 real Bengaluru sign photos it
had not been tuned on, it finds 67% of the Kannada words. Other languages are tested on
synthetic images only (Hindi also on 3 real photos). English words on two-language
signs are now read by a small English reader and spoken in English (11 of 12 English
words right on the real Delhi signs). Full numbers and what is real vs synthetic:
[results/RESULTS.md](results/RESULTS.md).

New (14 Dec): one test harness that scores every reader on the same test sets
([bench/HARNESS.md](bench/HARNESS.md), report in `results/harness/REPORT.md`), and a
training job for the Rutgers cluster that makes a reader about 7 MB instead of 95 MB
([cluster/RUN.md](cluster/RUN.md)).

New (22 Dec): an offline Android app ([android/README.md](android/README.md)), built on the
cluster with `bash cluster/build_app.sh`.

## Pipeline

```
photo -> find text lines -> cut into words -> read words -> clean up -> speak
         PP-OCRv6 det_small   (gap splitter)    PARSeq,       ಂ vs ೦,    eSpeak NG
         ONNX, 9.9 MB                           one model     ರ್ mark    ~10 MB, offline
                                                per language,            English words in
                                                + English                the English voice
                                                PARSeq-tiny
                                                (more sure wins)
```

```bash
./setup_models.sh all        # or: ./setup_models.sh kn ta   (prints the env vars to export)
export TESSDATA=... EASYOCR_DIR=... PARSEQ_DIR=... IPOCR_REPO=... EN_PARSEQ=...

# read a photo aloud
python pipeline/read_aloud.py photo.jpg --lang ta --wav_dir out/
#   (--no_english reads every word as the Indian language, as before 13 Dec)

# English + Kannada word pairs (IIITG-MLRIT2022 test images)
data/real_mixed_kn/fetch.sh
python bench/eval_real.py --lang kn --labels data/real_mixed_kn/labels.tsv \
    --images data/real_mixed_kn/src/Data --recs parseq --out results/real_mixed_kn.json

# real photos: Kannada (86 Bengaluru photos, labels in data/real_kn)
data/real_kn/fetch.sh
python bench/eval_real.py --lang kn --labels data/real_kn/heldout.tsv \
    --images "data/real_kn/src/Kannada Text Scene Images" --out results/real_kn_heldout.json

# synthetic word crops for any language (clean, street, hard splits)
python bench/make_synth.py --lang ta --fonts third_party/fonts/ta --words data/ta_phrases.txt \
    --extra data/ta_extra_words.txt --out data/synth/ta
python bench/run_bench.py --lang ta --data data/synth/ta/clean --data data/synth/ta/street \
    --data data/synth/ta/hard --out results/synth_ta_v2.json
python bench/summarise.py    # markdown table of every results/synth_<lang>_v2.json

# every reader on every test set, one report (bench/HARNESS.md)
python bench/harness.py --list
python bench/harness.py --langs kn hi --readers parseq,small,small_int8,easyocr --skip_missing
```

Languages: `kn` Kannada, `hi` Hindi, `mr` Marathi, `ta` Tamil, `te` Telugu,
`ml` Malayalam, `bn` Bengali. Per-language settings live in `bench/langs.py`.

## Layout

- `bench/` scoring, recogniser wrappers, language table, synthetic set maker, benchmark
  runners (`run_bench.py` for word crops, `eval_real.py` for real photos end to end)
- `bench/harness.py` + `bench/testsets.json`: every reader on every test set, one report
- `train/` small reader training (`distill.py`), Wikipedia word lists (`words.py`),
  word crops from unlabelled photos (`make_crops.py`)
- `cluster/` Slurm jobs and setup for the Rutgers iLab cluster; steps in `cluster/RUN.md`
- `android/` the Android app and its shared Kotlin reading code (`android/README.md`);
  `export/export_onnx.py` makes the ONNX files it reads with
- `pipeline/` read_aloud.py (end to end), tts_espeak.py, export_easyocr_onnx.py
- `data/` phrase and word lists per language; `real_kn/`, `real_hi/` and
  `real_mixed_kn/` labels (photos are fetched, not committed)
- `models/` EasyOCR Kannada recogniser exported to ONNX (fp32 15 MB, int8 3.9 MB)
- `demo/` two synthetic boards and the WAV files the pipeline spoke for them
- `results/` benchmark JSON and RESULTS.md
- `PLAN.md` what comes next

## Licences of what is used

Tesseract tessdata (Apache-2.0), EasyOCR (Apache-2.0), IndicPhotoOCR code and
checkpoints (MIT), English PARSeq-tiny weights from github.com/baudm/parseq (Apache-2.0), PaddleOCR / RapidOCR (Apache-2.0), eSpeak NG (GPL-3.0: fine for a
prototype, check before shipping inside a closed app), fonts (OFL), Google language
sample texts (Apache-2.0). The Kannada sign photos come from
github.com/Anoshor/KannadaSceneTextDataset, whose README says "Feel free to use" but
which has no licence file, so they are fetched by script and not copied here. Ask the
owner before using them in anything public. The same goes for the English+Kannada
word pairs from github.com/Naosekpam/IIITG-MLRIT2022-Scene-Text (no licence file).

## Safety note

PARSeq checkpoints are never unpickled with code execution: `torch.load(weights_only=True)`
where possible, and for the five checkpoints that also store a training scheduler, a
loader that only accepts plain tensors and dicts and turns anything else into an inert
stub (`bench/recognisers.py: load_ckpt`). The model is rebuilt from the repo's own class.
