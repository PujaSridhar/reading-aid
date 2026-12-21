# Sourced by setup.sh and every job. RA_ROOT holds everything big (/common/users has more room than home).
export RA_ROOT="${RA_ROOT:-/common/users/$USER/reading-aid-work}"
export RA_REPO="${RA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export VENV="${VENV:-$RA_ROOT/venv}"
export PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3.12}"
export PIP_CACHE_DIR="$RA_ROOT/pip-cache" HF_HOME="$RA_ROOT/hf-cache" TMPDIR="$RA_ROOT/tmp"
TP="$RA_REPO/third_party"
export TESSDATA="$TP/tessdata_fast" EASYOCR_DIR="$TP/easyocr" PARSEQ_DIR="$TP/parseq" IPOCR_REPO="$TP/IndicPhotoOCR"
export EN_PARSEQ="$TP/parseq_en/parseq_tiny-e7a21b54.pt" SMALL_DIR="${SMALL_DIR:-$RA_ROOT/small}" SMALL2_DIR="${SMALL2_DIR:-$RA_ROOT/small2}"
export PYTHONUNBUFFERED=1
mkdir -p "$RA_ROOT" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR" "$SMALL_DIR" "$SMALL2_DIR" "$RA_REPO/slurm-logs"
