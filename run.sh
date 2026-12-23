#!/usr/bin/env bash
set -euo pipefail

# Skrip sekali jalan untuk menjalankan backend FastAPI + Web UI
# Penggunaan: ./run.sh [PORT]   (default port: 8000)

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PORT="${1:-8000}"
HOST="127.0.0.1"
URL="http://${HOST}:${PORT}"

# Pilih Python terbaik yang tersedia (utamakan Homebrew Python di macOS)
if [ -x "/opt/homebrew/bin/python3" ]; then
  PYTHON_BIN="/opt/homebrew/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "[ERROR] Python 3 tidak ditemukan. Silakan instal Python 3 terlebih dahulu."
  exit 1
fi

echo "================================================================"
echo "  Pengecekan Emosi & Nada Ulasan Produk E-Commerce (NLP)"
echo "================================================================"

# 1. Buat virtual environment & instal dependensi bila belum ada
if [ ! -d ".venv" ]; then
  echo "[1/3] Membuat virtual environment (.venv) menggunakan ${PYTHON_BIN}..."
  "$PYTHON_BIN" -m venv .venv
fi

VENV_PYTHON="${PROJECT_DIR}/.venv/bin/python"
VENV_PIP="${PROJECT_DIR}/.venv/bin/pip"

# Cek apakah paket utama sudah terinstal
if ! "$VENV_PYTHON" -c "import fastapi, uvicorn, transformers, torch, sklearn, pandas, Sastrawi" >/dev/null 2>&1; then
  echo "[2/3] Menginstal dependensi dari requirements.txt (hanya pertama kali)..."
  "$VENV_PYTHON" -m pip install --upgrade pip
  "$VENV_PIP" install -r requirements.txt
else
  echo "[2/3] Dependensi Python sudah siap di .venv."
fi

# Cek apakah port sedang digunakan
if lsof -iTCP:"${PORT}" -sTCP:LISTEN -t >/dev/null 2>&1; then
  echo "[PERINGATAN] Port ${PORT} sudah digunakan oleh proses lain."
  echo "Silakan hentikan proses tersebut atau jalankan dengan port lain, misal: ./run.sh 8001"
  exit 1
fi

echo "[3/3] Menyalakan server FastAPI + memuat model Hugging Face..."
echo ""
echo "  Buka Web UI di browser : ${URL}"
echo "  Dokumentasi API (Docs) : ${URL}/docs"
echo "  Tekan Ctrl+C untuk menghentikan server."
echo "================================================================"

exec "$VENV_PYTHON" -m uvicorn main:app --host "$HOST" --port "$PORT"
