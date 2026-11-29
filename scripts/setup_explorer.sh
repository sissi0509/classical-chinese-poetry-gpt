#!/bin/bash
# One-time setup on the Northeastern Explorer cluster (run on the login node; light work only).
# Usage: bash scripts/setup_explorer.sh
set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt   # PyPI's Linux torch wheel includes CUDA
mkdir -p logs
echo "setup done"
