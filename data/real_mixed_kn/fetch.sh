#!/usr/bin/env bash
# Fetch the IIITG-MLRIT2022 scene text images into data/real_mixed_kn/src/ (not committed).
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d src/.git ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/Naosekpam/IIITG-MLRIT2022-Scene-Text src
  (cd src && git sparse-checkout set Data)
fi
ls src/Data/ek*.jpg | wc -l
