#!/usr/bin/env bash
# Document Ingestion Pipeline — one-command startup script
#
# Linux/macOS: ./run.sh
# Windows: use Python 3.13 from backend/ (see README Development section)
#
# Usage:
#   ./run.sh              Install deps (first run only) and start the API + UI
#   ./run.sh --no-install  Skip dependency installation and just start the server
#
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/backend"

if [[ "$1" != "--no-install" ]]; then
  echo "==> Installing Python dependencies..."
  pip install -q --break-system-packages -r requirements.txt || pip install -q -r requirements.txt

  echo "==> Checking system dependencies (tesseract-ocr, poppler-utils)..."
  if ! command -v tesseract >/dev/null 2>&1; then
    echo "    tesseract not found — installing via apt (requires sudo)..."
    sudo apt-get update -qq && sudo apt-get install -y -qq tesseract-ocr poppler-utils
  fi

  echo "==> Checking OCR language packs (English, Arabic, Urdu)..."
  MISSING_LANGS=""
  for lang in ara urd; do
    if ! tesseract --list-langs 2>/dev/null | grep -qx "$lang"; then
      MISSING_LANGS="$MISSING_LANGS tesseract-ocr-$lang"
    fi
  done
  if [[ -n "$MISSING_LANGS" ]]; then
    echo "    installing:$MISSING_LANGS ..."
    sudo apt-get install -y -qq $MISSING_LANGS
  fi

  echo "==> Downloading NLTK sentence tokenizer data..."
  python3 -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"
fi

echo "==> Starting Document Ingestion Pipeline on http://localhost:8000"
echo "    Upload UI:      http://localhost:8000/"
echo "    API docs:       http://localhost:8000/docs"
echo "    Benchmark data: http://localhost:8000/api/benchmark/report"
echo ""
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
