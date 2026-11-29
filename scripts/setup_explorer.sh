#!/bin/bash
# One-time setup on the Northeastern Explorer cluster (run on the login node; light work only).
# Usage: bash scripts/setup_explorer.sh
#
# Why a different torch than requirements.txt: torch 2.15 only ships CUDA 13 builds, and
# CUDA 13 dropped V100 GPUs (most of Explorer's free GPUs). torch 2.14.1 + CUDA 12.6 runs on
# V100, A100 and H200, so the job can take whichever GPU frees up first.
set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
grep -v '^torch' requirements.txt > /tmp/req-no-torch.txt
.venv/bin/pip install -r /tmp/req-no-torch.txt
mkdir -p logs
echo "setup done"
