#!/bin/bash
# Qwen scores the 250 blind judge poems with judge/PROMPT.md, then compares with Claude's scores.
#   sbatch scripts/judge_qwen.sbatch          Log: logs/<jobid>.out
#SBATCH --job-name=judge-qwen
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:v100-sxm2:1           # 32 GB: a 7B model in fp16 needs ~16 GB (a T4 has only 16 GB)
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.out

set -uo pipefail
module load python/3.13.5
cd ~/gushici-gpt
MODEL_DIR=/scratch/$USER/models/Qwen2.5-7B-Instruct
OUT=judge/scores_qwen7b
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# vLLM first; if it can't run on this GPU, plain transformers (same prompts, same output)
if ! ~/venvs/vllm/bin/python -u -m judge.run_qwen --model "$MODEL_DIR" --out "$OUT" --engine vllm; then
    echo "vLLM failed -> falling back to transformers"
    .venv/bin/python -u -m judge.run_qwen --model "$MODEL_DIR" --out "$OUT" --engine hf
fi
.venv/bin/python -m judge.analyze "$OUT" judge/scores_claude
