#!/bin/bash -l
# Train the small reader for one language on one GPU. One job per language:
#   sbatch -G 1 --export=ALL,LANG_CODE=kn cluster/distill.sbatch
#   (or all six at once: bash cluster/submit_all.sh)
# Submitting the same command again continues from $SMALL_DIR/<reader>/last.pt.
#SBATCH --job-name=ra-distill
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --mem=32g
set -euo pipefail
source cluster/env.sh
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'torch cannot use this GPU: run bash cluster/setup.sh on the login node')"
L="${LANG_CODE:?set LANG_CODE}"
reader="$(python -c "import sys; sys.path.insert(0,'bench'); from langs import LANGS; print(LANGS['$L']['parseq'])")"
extra=()
# Hindi and Marathi share one reader (the Marathi checkpoint), so it learns both word lists
[ "$reader" = marathi ] && extra+=(--words data/words/mr.txt --words data/words/hi.txt)
[ "$L" = kn ] && [ -d data/crops/kn ] && extra+=(--real_crops data/crops/kn)
python train/distill.py --lang "$L" --out "$SMALL_DIR/$reader" --steps "${STEPS:-60000}" \
    --workers "${WORKERS:-6}" "${extra[@]}" ${DISTILL_ARGS:-}
echo "done: small reader for $L in $SMALL_DIR/$reader"
