#!/bin/bash
# Qwen scores the 250 blind judge poems with judge/PROMPT.md, then compares with Claude's scores.
#   sbatch scripts/judge_qwen.sbatch                                          # 7B on a V100
#   sbatch --gres=gpu:a100:1 --export=ALL,MODEL=Qwen2.5-14B-Instruct,OUT=judge/scores_qwen14b scripts/judge_qwen.sbatch
#   sbatch --gres=gpu:h200:1 --export=ALL,MODEL=Qwen2.5-32B-Instruct,OUT=judge/scores_qwen32b scripts/judge_qwen.sbatch
# Log: logs/<jobid>.out
#SBATCH --job-name=judge-qwen
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1           # 32 GB: 7B in fp16 needs ~16 GB, 14B ~30 GB (too tight: use an A100), 32B (~65 GB) needs an H200 (--gres=gpu:h200:1)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.out

set -uo pipefail
module load python/3.13.5
cd ~/gushici-gpt
MODEL_DIR=/scratch/$USER/models/${MODEL:-Qwen2.5-7B-Instruct}
OUT=${OUT:-judge/scores_qwen7b}
BATCH=${BATCH:-16}
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# vLLM first; if it can't run on this GPU, plain transformers (same prompts, same output)
if ! ~/venvs/vllm/bin/python -u -m judge.run_qwen --model "$MODEL_DIR" --out "$OUT" --engine vllm; then
    echo "vLLM failed -> falling back to transformers"
    .venv/bin/python -u -m judge.run_qwen --model "$MODEL_DIR" --out "$OUT" --engine hf --batch-size "$BATCH"
fi
.venv/bin/python -m judge.analyze "$OUT" judge/scores_claude
