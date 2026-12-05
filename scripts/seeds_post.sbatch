#!/bin/bash
#SBATCH --job-name=seeds-post
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j.out
# Evaluate the extra-seed runs of scripts/seeds.sh: fair loss, 藏头诗 (the 50 judged heads, seed base 2000),
# copied lines, and the form line each train.log already has. Submit after the training jobs:
#   sbatch --dependency=afterany:<id1>:<id2>:... scripts/seeds_post.sbatch
#   LIST_ONLY=1 bash scripts/seeds_post.sbatch      # print the run names, do nothing else

RUNS="p0-prose-s a1-10k-s a1-50k-s"
for t in seed2 seed3; do
  for s in xs s l; do
    [ "$s" = s ] && RUNS="$RUNS p0-prose-s-$t a1-10k-s-$t a1-50k-s-$t"
    for k in 10k 50k; do for r in a0 a2pre a2; do RUNS="$RUNS $r-$k-$s-$t"; done; done
  done
done
if [ "${LIST_ONLY:-}" = "1" ]; then echo $RUNS; exit 0; fi

module load python/3.13.5
cd ~/gushici-gpt
CK=""; for r in $RUNS; do [ -f checkpoints/$r/ckpt.pt ] && CK="$CK checkpoints/$r/ckpt.pt" || echo "MISSING $r"; done
echo "=== fair loss"
.venv/bin/python -u -W ignore evaluate.py $CK
echo "=== 藏头诗"
for r in $RUNS; do
  case "$r" in p0-*|a2pre-*) continue ;; esac          # pretraining stages: no poems-only model to judge
  [ -f checkpoints/$r/ckpt.pt ] && .venv/bin/python -u -W ignore -m judge.acrostic --models $r --seed-base 2000 | tail -2
done
echo "=== copied lines"
if [ -f private/copycheck_ladder.py ]; then RUNS="$RUNS" .venv/bin/python -u private/copycheck_ladder.py; fi
echo "=== form (from train.log)"
for r in $RUNS; do grep -hE "^\| $r \|" checkpoints/$r/train.log; done
