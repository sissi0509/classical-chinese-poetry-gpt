#!/bin/bash
# Train on one school GPU. Submit from ~/gushici-gpt with:
#   sbatch scripts/train_explorer.sbatch                 # default: baseline on one H200
#   sbatch --export=ALL,ARGS="--name tied --tie-weights" scripts/train_explorer.sbatch
# Watch: squeue -u $USER    Log: logs/<jobid>.out
#SBATCH --job-name=gushici-gpt
#SBATCH --partition=gpu-short          # max 2 h per job (gpu = max 8 h); shorter limits start sooner
#SBATCH --gres=gpu:h200:1              # one H200 (all 11 A100s were busy on 11-28; swap to a100 or plain gpu:1 if H200s are full)
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00                # we ask for 1 h; the job is stopped if it runs longer
#SBATCH --output=logs/%j.out

set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -W ignore train.py ${ARGS:---name baseline-h200 --max-iters 5000}
