#!/usr/bin/env bash
# Fetch the models the benchmark and pipeline use into ./third_party (not committed).
# Run from the reading-aid folder on your Mac or the cluster.
#   ./setup_models.sh            Kannada only (about 420 MB, plus the 24 MB English reader)
#   ./setup_models.sh all        all 7 languages (about 2.8 MB of Tesseract per language,
#                                ~15 MB EasyOCR per script, 380 MB PARSeq per language)
#   ./setup_models.sh hi ta      only the languages you name (kn hi mr ta te ml bn)
set -euo pipefail
LANGS="${*:-kn}"; [ "$LANGS" = all ] && LANGS="kn hi mr ta te ml bn"
mkdir -p third_party && cd third_party
[ -n "${SKIP_PIP:-}" ] || python3 -m pip install -r ../requirements.txt

declare -A TESS=([kn]=kan [hi]=hin [mr]=mar [ta]=tam [te]=tel [ml]=mal [bn]=ben)
declare -A PARSEQ=([kn]=kannada [hi]=marathi [mr]=marathi [ta]=tamil [te]=telugu [ml]=malayalam [bn]=bengali)
# EasyOCR recogniser zips (Apache-2.0). No Malayalam model exists; hi and mr share devanagari.
declare -A EASY=([kn]=v1.2/kannada [hi]=pre-v1.1.6/devanagari [mr]=pre-v1.1.6/devanagari
                 [ta]=v1.1.7/tamil [te]=v1.2/telugu [bn]=v1.1.8/bengali)
declare -A FONTS=(
 [kn]="notosanskannada notoserifkannada anekkannada balootamma2 tirokannada"
 [hi]="notosansdevanagari notoserifdevanagari anekdevanagari baloo2 hind mukta yatraone"
 [mr]="notosansdevanagari notoserifdevanagari anekdevanagari baloo2 hind mukta yatraone"
 [ta]="notosanstamil notoseriftamil anektamil baloothambi2 catamaran hindmadurai muktamalar"
 [te]="notosanstelugu notoseriftelugu anektelugu balootammudu2 hindguntur mallanna mandali ramabhadra"
 [ml]="notosansmalayalam notoserifmalayalam anekmalayalam baloochettan2 gayathri manjari"
 [bn]="notosansbengali notoserifbengali anekbangla balooda2 atma galada hindsiliguri tirobangla")

# 1. Tesseract tessdata_fast (Apache-2.0), 1-4 MB per language
[ -d tessdata_fast ] || git clone --depth 1 --filter=blob:none --sparse https://github.com/tesseract-ocr/tessdata_fast
tfiles="/eng.traineddata"; for l in $LANGS; do tfiles="$tfiles /${TESS[$l]}.traineddata"; done
(cd tessdata_fast && git sparse-checkout set --no-cone $tfiles)

# 2. EasyOCR recognisers
mkdir -p easyocr
for l in $LANGS; do
  [ -n "${EASY[$l]:-}" ] || continue
  f=$(basename "${EASY[$l]}")
  [ -f "easyocr/$f.pth" ] || (cd easyocr && curl -sSLO "https://github.com/JaidedAI/EasyOCR/releases/download/${EASY[$l]}.zip" && unzip -oq "$f.zip" && rm "$f.zip")
done

# 3. IndicPhotoOCR (MIT) code + PARSeq checkpoints, 380 MB each (95 MB of weights, the rest
#    is training state; the loader never runs pickled code from them)
[ -d IndicPhotoOCR ] || git clone --depth 1 https://github.com/Bhashini-IITJ/IndicPhotoOCR
mkdir -p parseq
for l in $LANGS; do
  c=${PARSEQ[$l]}
  [ -f "parseq/$c.ckpt" ] || curl -sSL -o "parseq/$c.ckpt" "https://github.com/anikde/STocr/releases/download/V2.0.0/$c.ckpt"
done

# 4. English reader for the English words on two-language signs: PARSeq-tiny
#    (github.com/baudm/parseq, Apache-2.0), 24 MB, a plain weights file
mkdir -p parseq_en
[ -f parseq_en/parseq_tiny-e7a21b54.pt ] || curl -sSL -o parseq_en/parseq_tiny-e7a21b54.pt \
  https://github.com/baudm/parseq/releases/download/v1.0.0/parseq_tiny-e7a21b54.pt

# 5. Fonts (OFL) for the synthetic test sets, linked into fonts/<lang>/
[ -d gfonts ] || git clone --depth 1 --filter=blob:none --sparse https://github.com/google/fonts gfonts
dirs=""; for l in $LANGS; do for d in ${FONTS[$l]}; do dirs="$dirs /ofl/$d/"; done; done
(cd gfonts && git sparse-checkout set --no-cone $dirs)
for l in $LANGS; do
  mkdir -p fonts/$l
  for d in ${FONTS[$l]}; do ln -sf "$PWD"/gfonts/ofl/$d/*.ttf fonts/$l/ 2>/dev/null || true; done
done

cat <<MSG
export TESSDATA=$PWD/tessdata_fast EASYOCR_DIR=$PWD/easyocr PARSEQ_DIR=$PWD/parseq IPOCR_REPO=$PWD/IndicPhotoOCR EN_PARSEQ=$PWD/parseq_en/parseq_tiny-e7a21b54.pt
MSG
