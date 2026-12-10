# Reading aid (Kannada first)

An offline app that reads text aloud for blind and low-vision people in India:
bus boards, medicine strips, shop signs. Point the phone, hear the words, no internet.

Week 1 status (10 Dec 2026): a working pipeline on a laptop/cloud CPU, and a first
benchmark of three open Kannada text readers. **Every score so far is on synthetic
images**; no real photo of a Kannada sign has been tested yet.

## Pipeline

```
photo -> find text lines -> cut into words -> read Kannada -> clean up -> speak
         PP-OCRv6 det_small   (gap splitter)    see below      ಂ vs ೦    eSpeak NG kn
         ONNX, 9.9 MB                                                    ~10 MB, offline
```

```bash
./setup_models.sh            # downloads models into third_party/, prints env vars
export TESSDATA=... EASYOCR_DIR=... PARSEQ_KN=... IPOCR_REPO=...
python pipeline/read_aloud.py photo.jpg --rec easyocr --wav_dir out/
python bench/make_synth.py --fonts third_party/gfonts/ofl --words data/kn_phrases.txt \
    --extra <easyocr>/character/kn.txt --out data/synth
python bench/run_bench.py --data data/synth/clean --data data/synth/street --out results/synth.json
```

## Layout

- `bench/` text scoring, recogniser wrappers, synthetic test-set maker, benchmark runner
- `pipeline/` read_aloud.py (end to end), tts_espeak.py, export_easyocr_onnx.py
- `models/` EasyOCR Kannada recogniser exported to ONNX (fp32 15 MB, int8 3.9 MB)
- `demo/` two synthetic boards and the WAV files the pipeline spoke for them
- `results/` benchmark JSON and RESULTS.md
- `PLAN.md` weeks 2-4

## Licences of what is used

Tesseract tessdata (Apache-2.0), EasyOCR (Apache-2.0), IndicPhotoOCR code and
checkpoints (MIT), Bharat Scene Text data (images CC-BY-SA-4.0, repo Apache-2.0),
PaddleOCR / RapidOCR (Apache-2.0), eSpeak NG (GPL-3.0: fine for a prototype, check
before shipping inside a closed app), fonts (OFL).

## Safety note

The PARSeq checkpoint is loaded with `torch.load(weights_only=True)` and the model is
rebuilt from the repo's class, so no pickled code from the checkpoint is run.
