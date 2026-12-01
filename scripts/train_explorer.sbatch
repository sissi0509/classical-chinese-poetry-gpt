#!/bin/bash
# Train on one school GPU. Submit from ~/gushici-gpt with:
#   sbatch scripts/train_explorer.sbatch                 # default: baseline on any one GPU
#   sbatch --export=ALL,ARGS="--name tied --tie-weights" scripts/train_explorer.sbatch
# Watch: squeue -u $USER    Log: logs/<jobid>.out
#SBATCH --job-name=gushici-gpt
#SBATCH --partition=gpu-short          # max 2 h per job (gpu = max 8 h); shorter limits start sooner
#SBATCH --gres=gpu:1                   # any GPU (V100/A100/H200 all work with the CUDA 12 torch); gpu:h200:1 to insist on H200
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00                # we ask for 2 h (gpu-short max); the job is stopped if it runs longer
#SBATCH --output=logs/%j.out

set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
nvidia-smi --query-gpu=name,memory.total --format=csv
# -u = print each line right away (otherwise the log stays empty until the end)
.venv/bin/python -u -W ignore train.py --require-cuda ${ARGS:---name baseline-gpu --max-iters 5000}
