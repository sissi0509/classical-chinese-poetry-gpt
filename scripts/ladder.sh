#!/bin/bash
# Model-size comparison: submit one size's runs on the school GPU, the same recipes as the scarce-poems runs.
#   a0     poems only (10k / 50k)
#   a2pre  prose + 20% poem windows   ->   a2  poems-only fine-tune (waits for its a2pre job)
# All with --amp (fp16 mixed precision) on a V100. Run from ~/gushici-gpt:
#   scripts/ladder.sh xs              # 4 x 256   (~9M)
#   scripts/ladder.sh s               # 6 x 384   (19M, the scarce-poems size)
#   scripts/ladder.sh l 1.5e-4        # 12 x 768  (~102M); 2nd argument = learning rate for a0 + a2pre (default 3e-4)
#   DRY_RUN=1 scripts/ladder.sh xs    # print the sbatch lines, submit nothing
# Names: a0-10k-xs, a2pre-10k-xs, a2-10k-xs, ... (checkpoints/<name>/)
set -euo pipefail

size=${1:-}
lr=${2:-3e-4}
case "$size" in
  xs) shape="--n-layer 4 --n-head 4 --n-embd 256" ;;
  s)  shape="--n-layer 6 --n-head 6 --n-embd 384" ;;
  l)  shape="--n-layer 12 --n-head 12 --n-embd 768" ;;
  *)  echo "usage: scripts/ladder.sh xs|s|l [lr]   (unknown size: '$size')" >&2; exit 1 ;;
esac

common="--data v6 $shape --amp"
gpu="--gres=gpu:v100-sxm2:1"           # no T4s: they are several times slower
exec 3>&1                               # fd 3 = the terminal; stdout of submit() is captured for job ids

submit() {                              # submit <sbatch options...> -- <train.py args>; prints the job id
  local opts=() args
  while [ "$1" != "--" ]; do opts+=("$1"); shift; done
  shift
  args="$*"
  if [ "${DRY_RUN:-}" = "1" ]; then
    local fake="dry-${opts[0]#--job-name=}"   # a readable stand-in id (a counter would reset inside \$( ))
    echo "$fake sbatch ${opts[*]} $gpu ARGS=$args " >&3
    echo "$fake"
  else
    local id
    id=$(sbatch --parsable "${opts[@]}" "$gpu" --export=ALL,ARGS="$args" scripts/train_explorer.sbatch)
    echo "$id submitted: $args" >&3
    echo "$id"
  fi
}

for n in 10000 50000; do
  k=$((n / 1000))k
  ft_iters=$([ "$n" = 10000 ] && echo 3000 || echo 6000)
  submit --job-name="a0-$k-$size" -- \
    --name "a0-$k-$size" $common --poems $n --poem-frac 1.0 --patience 20 --max-iters 60000 --lr "$lr" >/dev/null
  pre=$(submit --job-name="a2pre-$k-$size" --partition=gpu --time=08:00:00 -- \
    --name "a2pre-$k-$size" $common --poems $n --poem-frac 0.2 --patience 40 --max-iters 60000 --lr "$lr")
  submit --job-name="a2-$k-$size" --dependency=afterok:"$pre" -- \
    --name "a2-$k-$size" $common --init-from "checkpoints/a2pre-$k-$size/ckpt.pt" \
    --poems $n --poem-frac 1.0 --lr 1e-4 --lr-decay --warmup 200 --patience 8 --max-iters "$ft_iters" >/dev/null
done
