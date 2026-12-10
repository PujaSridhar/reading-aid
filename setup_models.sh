#!/usr/bin/env bash
# Fetch the models the benchmark and pipeline use into ./third_party (not committed).
# Run from the reading-aid folder on your Mac or the cluster. About 420 MB in total.
set -euo pipefail
mkdir -p third_party && cd third_party
python3 -m pip install -r ../requirements.txt
# 1. Tesseract Kannada (Apache-2.0), 3.6 MB
[ -d tessdata_fast ] || { git clone --depth 1 --filter=blob:none --sparse https://github.com/tesseract-ocr/tessdata_fast && (cd tessdata_fast && git sparse-checkout set --no-cone /kan.traineddata /eng.traineddata); }
# 2. EasyOCR Kannada recogniser (Apache-2.0), 15 MB
mkdir -p easyocr && [ -f easyocr/kannada.pth ] || (cd easyocr && curl -sSLO https://github.com/JaidedAI/EasyOCR/releases/download/v1.2/kannada.zip && unzip -oq kannada.zip && rm kannada.zip)
# 3. IndicPhotoOCR (MIT) code + PARSeq Kannada checkpoint, 380 MB (weights are 95 MB; the rest is optimizer state)
[ -d IndicPhotoOCR ] || git clone --depth 1 https://github.com/Bhashini-IITJ/IndicPhotoOCR
[ -f kannada.ckpt ] || curl -sSL -o kannada.ckpt https://github.com/anikde/STocr/releases/download/V2.0.0/kannada.ckpt
# 4. Kannada fonts (OFL) for the synthetic test set
[ -d gfonts ] || { git clone --depth 1 --filter=blob:none --sparse https://github.com/google/fonts gfonts && (cd gfonts && git sparse-checkout set --no-cone /ofl/notosanskannada/ /ofl/notoserifkannada/ /ofl/anekkannada/ /ofl/balootamma2/ /ofl/tirokannada/); }
cat <<MSG
export TESSDATA=$PWD/tessdata_fast EASYOCR_DIR=$PWD/easyocr PARSEQ_KN=$PWD/kannada.ckpt IPOCR_REPO=$PWD/IndicPhotoOCR
MSG
