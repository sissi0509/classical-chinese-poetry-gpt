#!/bin/bash
# Extra seeds for the scarce-poems runs: one job per (size, seed) trains that size's runs one after another,
# with the same recipes as scripts/ladder.sh (+ p0 -> a1 at S). Only --seed changes: the poem subsets stay the same.
#   S:     p0-prose -> a1-10k, a1-50k;  a0-10k, a0-50k;  a2pre-10k -> a2-10k;  a2pre-50k -> a2-50k
#   XS, L: a0-10k, a0-50k;  a2pre-10k -> a2-10k;  a2pre-50k -> a2-50k
# Run from ~/gushici-gpt:
#   scripts/seeds.sh s 1338             # names end in -seed2 (1338) / -seed3 (1339)
#   scripts/seeds.sh s 1337             # seed 1337 at S: only p0-prose-s, a1-10k-s, a1-50k-s (the rest exist)
#   DRY_RUN=1 scripts/seeds.sh l 1339   # print the job script and the sbatch line, submit nothing
# A failed run doesn't stop the job; only the fine-tune that starts from it is skipped. Log: logs/<jobid>.out
set -euo pipefail

size=${1:-}
seed=${2:-}
case "$size" in
  xs) shape="--n-layer 4 --n-head 4 --n-embd 256" ;;
  s)  shape="--n-layer 6 --n-head 6 --n-embd 384" ;;
  l)  shape="--n-layer 12 --n-head 12 --n-embd 768" ;;
  *)  echo "usage: scripts/seeds.sh xs|s|l <seed>   (unknown size: '$size')" >&2; exit 1 ;;
esac
case "$seed" in
  ''|*[!0-9]*) echo "usage: scripts/seeds.sh xs|s|l <seed>   (seed must be a number: '$seed')" >&2; exit 1 ;;
esac
if [ "$seed" = 1337 ] && [ "$size" != s ]; then
  echo "seed 1337 at $size: every run already exists (the size comparison)" >&2; exit 1
fi

tag=$([ "$seed" = 1337 ] && echo "" || echo "-seed$((seed - 1336))")    # 1338 -> -seed2, 1339 -> -seed3
common="--data v6 $shape --amp --seed $seed"
ft="--poem-frac 1.0 --lr 1e-4 --lr-decay --warmup 200 --patience 8"     # every fine-tune (a1, a2)
iters() { [ "$1" = 10000 ] && echo 3000 || echo 6000; }

lines=()
if [ "$size" = s ]; then
  p0="p0-prose-$size$tag"
  lines+=("run $p0 $common --poem-frac 0.0 --max-iters 60000 --lr 3e-4")
  for n in 10000 50000; do
    a1="a1-$((n / 1000))k-$size$tag"
    lines+=("after $p0 && run $a1 $common --init-from checkpoints/$p0/ckpt.pt --poems $n $ft --max-iters $(iters $n)")
  done
fi
if [ "$seed" != 1337 ]; then
  for n in 10000 50000; do
    lines+=("run a0-$((n / 1000))k-$size$tag $common --poems $n --poem-frac 1.0 --patience 20 --max-iters 60000 --lr 3e-4")
  done
  for n in 10000 50000; do
    pre="a2pre-$((n / 1000))k-$size$tag"
    lines+=("run $pre $common --poems $n --poem-frac 0.2 --patience 40 --max-iters 60000 --lr 3e-4")
    lines+=("after $pre && run a2-$((n / 1000))k-$size$tag $common --init-from checkpoints/$pre/ckpt.pt --poems $n $ft --max-iters $(iters $n)")
  done
fi

runs=$(printf '%s\n' "${lines[@]}")
IFS= read -r -d '' job <<EOF || true
#!/bin/bash
module load python/3.13.5
cd ~/gushici-gpt
nvidia-smi --query-gpu=name,memory.total --format=csv
ok=" "
run() {      # train one run; remember it if it finished
  local name=\$1; shift
  echo "=== \$name \$(date)"
  if .venv/bin/python -u -W ignore train.py --require-cuda --name "\$name" "\$@"; then ok="\$ok\$name "; else echo "FAILED \$name"; fi
}
after() {    # true if the pretraining finished; otherwise say which fine-tune is skipped
  case "\$ok" in *" \$1 "*) return 0 ;; esac
  echo "SKIP the fine-tune of \$1 (it failed)"; return 1
}
# --- runs
$runs
echo "=== done \$(date); finished:\$ok"
EOF

opts=(--job-name="seeds-$size-$seed" --partition=gpu --time=08:00:00 --gres=gpu:v100-sxm2:1
      --cpus-per-task=4 --mem=16G --output=logs/%j.out)
if [ "${DRY_RUN:-}" = "1" ]; then
  printf %s "$job"
  echo "sbatch --parsable ${opts[*]} "
else
  printf %s "$job" | sbatch --parsable "${opts[@]}"
fi
