#!/bin/bash -l
# Run on the Rutgers login node (ilab1/2/3), inside the reading-aid folder, never inside a job.
#   bash cluster/setup.sh          Python environment, models, fonts, word lists, real crops (20-30 min)
#   bash cluster/setup.sh check    what is in place
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$RA_REPO"
LANGS_ALL="kn hi mr ta te ml bn"

driver_cuda() {
  local v
  v="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  [ -n "$v" ] || v="$(srun -G 1 -t 2 nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  echo "${v:-12.8}"
}
torch_index() {
  local v major minor; v="$(driver_cuda)"; major="${v%%.*}"; minor="${v#*.}"; minor="${minor%%.*}"
  if [ "$major" -ge 13 ]; then echo cu130
  elif [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; then echo cu128
  elif [ "$major" -eq 12 ] && [ "$minor" -ge 6 ]; then echo cu126
  else echo "GPU driver supports CUDA $v; PyTorch needs 12.6 or newer" >&2; exit 1; fi
}

check() {
  "$VENV/bin/python" - <<'PY'
import os, glob, torch
from PIL import features
print("torch", torch.__version__, "CUDA build", torch.version.cuda)
print("Indic text shaping (raqm):", "OK" if features.check("raqm") else "MISSING - synthetic words would render wrongly")
for k in ("PARSEQ_DIR", "EN_PARSEQ", "IPOCR_REPO", "EASYOCR_DIR", "TESSDATA"):
    print(f"{k:12s}", "OK" if os.path.exists(os.environ[k]) else "missing", os.environ[k])
repo = os.environ["RA_REPO"]
for l in "kn hi mr ta te ml bn".split():
    w = os.path.join(repo, "data/words", l + ".txt")
    nw = sum(1 for _ in open(w, encoding="utf-8")) if os.path.exists(w) else 0
    nf = len(glob.glob(os.path.join(repo, "third_party/fonts", l, "*.ttf")))
    ns = len(glob.glob(os.path.join(repo, "data/synth", l, "*/labels.json")))
    print(f"{l}: {nw} training words, {nf} fonts, {ns}/3 synthetic test splits")
print("real Kannada crops:", len(glob.glob(os.path.join(repo, "data/crops/kn/*.png"))))
PY
  df -h "$RA_ROOT" | tail -1
}

case "${1:-all}" in
  check) check ;;
  all)
    [ -x "$VENV/bin/python" ] || "$PYTHON_BIN" -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    tag="$(torch_index)"
    have="$("$VENV/bin/python" -c "import torch; print('cu' + (torch.version.cuda or '').replace('.', ''))" 2>/dev/null || true)"
    if [ "$have" != "$tag" ]; then
      "$VENV/bin/pip" install -q torch torchvision --index-url "https://download.pytorch.org/whl/$tag"
    fi
    "$VENV/bin/pip" install -q -r cluster/requirements.txt
    source "$VENV/bin/activate"
    SKIP_PIP=1 bash setup_models.sh all
    # synthetic test sets (same seed and word lists as the committed results)
    for l in $LANGS_ALL; do
      [ -f "data/synth/$l/hard/labels.json" ] || python bench/make_synth.py --lang "$l" --fonts "third_party/fonts/$l" \
        --words "data/${l}_phrases.txt" --extra "data/${l}_extra_words.txt" --out "data/synth/$l" > /dev/null
    done
    # training words from Wikipedia (test words left out)
    for l in $LANGS_ALL; do [ -s "data/words/$l.txt" ] || python train/words.py --lang "$l"; done
    # real Kannada photos: the labelled test photos (sparse) and all 804 for training crops
    bash data/real_kn/fetch.sh
    [ -d data/real_kn/src_all/.git ] || git clone -q --depth 1 https://github.com/Anoshor/KannadaSceneTextDataset data/real_kn/src_all
    [ -n "$(ls data/crops/kn 2>/dev/null | head -1)" ] || python train/make_crops.py \
        --images "data/real_kn/src_all/Kannada Text Scene Images" \
        --exclude data/real_kn/labels.tsv --exclude data/real_kn/heldout.tsv --out data/crops/kn
    bash data/real_mixed_kn/fetch.sh
    check ;;
  *) echo "usage: bash cluster/setup.sh [check]"; exit 1 ;;
esac
