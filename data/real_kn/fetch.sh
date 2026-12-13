#!/usr/bin/env bash
# Fetch the real Bengaluru photos that labels.tsv and heldout.tsv describe.
# Source: github.com/Anoshor/KannadaSceneTextDataset (804 photos, no labels;
# its README says "Feel free to use", it has no licence file, so the photos are
# not copied into this repo). Labels in this folder were written by hand for this project.
set -euo pipefail
cd "$(dirname "$0")"
[ -d src ] || git clone --depth 1 --filter=blob:none --sparse https://github.com/Anoshor/KannadaSceneTextDataset src
files=$(cut -f1 labels.tsv heldout.tsv | grep -v '^#' | grep . | sed 's|^|/Kannada Text Scene Images/|')
(cd src && printf '%s\n' "$files" | git sparse-checkout set --no-cone --stdin)
echo "images: $PWD/src/Kannada Text Scene Images"
