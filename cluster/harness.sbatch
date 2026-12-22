#!/bin/bash -l
# Score every reader on every test set (bench/harness.py), CPU only, one thread like a phone core.
#   sbatch cluster/harness.sbatch            (all languages)
#   LANGS_ARG="kn hi" READERS=small2,small2_int8 sbatch --export=ALL cluster/harness.sbatch
#SBATCH --job-name=ra-harness
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --mem=16g
set -euo pipefail
source cluster/env.sh
source "$VENV/bin/activate"
python bench/harness.py --langs ${LANGS_ARG:-kn hi mr ta te ml bn} --readers ${READERS:-parseq,small,small_int8,small2,small2_int8,easyocr} \
    --out results/harness --skip_missing
echo "done: results/harness/REPORT.md"
