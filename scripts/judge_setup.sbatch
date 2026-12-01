#!/bin/bash
# One-time setup for the Qwen judge (CPU only, no GPU): install vLLM in a shared venv and download Qwen.
# Login nodes stop background work at logout, so long installs/downloads run as a job.
#   sbatch scripts/judge_setup.sbatch                                         # Qwen2.5-7B-Instruct
#   sbatch --export=ALL,MODEL=Qwen/Qwen2.5-32B-Instruct scripts/judge_setup.sbatch
# Log: logs/<jobid>.out
#SBATCH --job-name=judge-setup
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out

set -euo pipefail
module load python/3.13.5
cd ~/gushici-gpt
MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
MODEL_DIR=/scratch/$USER/models/${MODEL#*/}
# vLLM: one shared venv for every project (~/venvs/vllm), installed once
if [ ! -x ~/venvs/vllm/bin/vllm ]; then
    rm -rf ~/venvs/vllm && python3 -m venv ~/venvs/vllm
    ~/venvs/vllm/bin/pip install -q --upgrade pip
    ~/venvs/vllm/bin/pip install -q vllm
fi
~/venvs/vllm/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
# fallback engine: transformers in the project venv (its torch already works on these GPUs)
.venv/bin/pip install -q huggingface_hub transformers accelerate
# the model: ~15 GB to scratch (home is small); open weights, no token needed
HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/hf download "$MODEL" --local-dir "$MODEL_DIR"
du -sh "$MODEL_DIR"
echo SETUP_OK
