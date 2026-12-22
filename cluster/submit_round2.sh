#!/bin/bash
# Round 2 for every reader (Hindi and Marathi share one), then the harness scores the new
# readers next to everything already in results/harness once all six are done.
#   bash cluster/submit_round2.sh            (extra sbatch options go through, e.g. -G a4500:1)
set -euo pipefail
cd "$(dirname "$0")/.."
ids=()
for l in kn mr ta te ml bn; do
  ids+=("$(sbatch --parsable -G 1 "$@" --export=ALL,LANG_CODE=$l cluster/round2.sbatch)")
done
dep="$(IFS=:; echo "${ids[*]}")"
# (READERS goes through the environment: sbatch --export splits values at commas)
READERS=small2,small2_int8 sbatch --dependency=afterany:"$dep" --export=ALL cluster/harness.sbatch
squeue -u "$USER"
