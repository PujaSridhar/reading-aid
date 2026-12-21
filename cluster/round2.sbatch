#!/bin/bash -l
# Second training round for one language: start from the round 1 small reader and train it
# on words drawn onto real street photos, with more blur and low resolution, and (Kannada)
# more real word crops. The best save is picked by real crops as well as practice images.
#   sbatch -G 1 --export=ALL,LANG_CODE=kn cluster/round2.sbatch   (or: bash cluster/submit_round2.sh)
# Writes $SMALL2_DIR/<reader>/; round 1 in $SMALL_DIR stays as it is.
#SBATCH --job-name=ra-round2
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --mem=32g
set -euo pipefail
source cluster/env.sh
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'torch cannot use this GPU')"
L="${LANG_CODE:?set LANG_CODE}"
reader="$(python -c "import sys; sys.path.insert(0,'bench'); from langs import LANGS; print(LANGS['$L']['parseq'])")"
init="$SMALL_DIR/$reader/student.pt"
[ -f "$init" ] || { echo "no round 1 reader at $init"; exit 1; }
photos="data/real_kn/src_all/Kannada Text Scene Images"
extra=(--bg_photos "$photos" --bg_exclude data/real_kn/labels.tsv --bg_exclude data/real_kn/heldout.tsv)
[ "$reader" = marathi ] && extra+=(--words data/words/mr.txt --words data/words/hi.txt)
[ "$L" = kn ] && [ -d data/crops/kn ] && extra+=(--real_crops data/crops/kn --real_frac 0.35 --real_val 400)
python train/distill.py --lang "$L" --out "$SMALL2_DIR/$reader" --init "$init" \
    --steps "${STEPS:-20000}" --lr "${LR:-3e-4}" --hard_frac 0.75 --bg_frac 0.4 \
    --eval_every 1000 --workers "${WORKERS:-6}" "${extra[@]}" ${DISTILL_ARGS:-}
echo "done: round 2 reader for $L in $SMALL2_DIR/$reader"
