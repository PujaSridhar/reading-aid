#!/bin/bash
# One training job per reader (Hindi and Marathi share one). Extra sbatch options go through, e.g.
#   bash cluster/submit_all.sh -G a4500:1
set -euo pipefail
cd "$(dirname "$0")/.."
for l in kn mr ta te ml bn; do
  sbatch -G 1 "$@" --export=ALL,LANG_CODE=$l cluster/distill.sbatch
done
squeue -u "$USER"
