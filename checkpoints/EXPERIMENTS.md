# Experiments

Every training run, in one place, so they can be compared. **One change per run** against the reference.
Each run has a folder next to this file: `<name>/log.csv` + `samples.txt` (on GitHub) and `ckpt.pt` (best val; laptop only, too big for git); the exact settings are saved in the checkpoint (`torch.load(...)["args"]`).

**Reading the loss:** val loss = average −log(probability of the right next character). Perplexity = e^loss ≈ how many equally likely characters the model is choosing between (vocab = 9,813). Don't compare with Shakespeare's ~1.5: 65 letters vs. 9,813 characters.

## Summary

| # | Run | Change vs. reference | Params | Steps | Best val | Perplexity | Gap @end | Hardware | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | first run (Mac) | 18.23M | 5,000 | 4.2244 | 68 | 0.130 | M3 Mac, 1.47 s/step | works: correct form, some rhyme |
| 2 | **baseline-gpu** | same, school GPU | 18.23M | 5,000 | **4.2241** | 68 | 0.131 | V100, 0.085 s/step | **reference**; matches the Mac run |
| 3 | tied | `--tie-weights` | 14.46M | 5,000 | 4.2595 | 71 | 0.110 | T4, 0.268 s/step | less overfitting, but slower learning → keep off |
| 4 | long10k | `--max-iters 10000` | 18.23M | 10,000 | *running* | | | | does more training help? |

## Loss curves (train / val)

| Step | baseline-gpu | tied |
|---|---|---|
| 0 | 9.274 / 9.275 | 9.273 / 9.273 |
| 1000 | 5.037 / 5.065 | 5.158 / 5.178 |
| 2000 | 4.593 / 4.645 | 4.679 / 4.717 |
| 3000 | 4.348 / 4.424 | 4.454 / 4.517 |
| 4000 | 4.200 / 4.297 | 4.297 / 4.377 |
| 5000 | 4.093 / 4.224 | 4.149 / 4.260 |

## Run notes

### 1 · baseline (11-28, Mac)
`python train.py --name baseline --max-iters 5000` · 2 h 03 min
- All 10 samples in correct 七言 form; several rhyme (杯/陪/苔, 山/斑/间); meaning wanders.
- > 扁舟从道胜于山，烟雾如霜鬓欲斑。纵目故人如此少，寓言未了舌头间。

### 2 · baseline-gpu (11-29, school V100) · reference
`sbatch scripts/train_explorer.sbatch` (default args) · 7 min · job 12233934
- Same seed → same losses as the Mac run (step 1000: train 5.037 vs 5.038). ~17× faster.
- First attempt (job 12227749) silently ran on the CPU: torch 2.15's CUDA 13 build has no V100 support → fixed with torch 2.14.1 + CUDA 12.6 and `--require-cuda`.
- > 雨深深筿未全疏，树向虚窗似昔余。……老病两翁俱寂寞，百年丘壑几人如。

### 3 · tied (11-29)
`ARGS="--name tied --tie-weights"` · 22 min (T4) · job 12238244
- Hypothesis: the train/val gap grows, so fewer params should help.
- Result: gap 0.131 → 0.110 ✅, but val worse at every checkpoint (+0.035 at the end) ❌. The bottleneck at 5,000 steps is learning, not overfitting. Might be worth retrying with much longer training.
- > 武夷仅尔马中干，安得他乡年少寒。谩喜相逢方落屣，何须羁旅恨乘鞍。

### 4 · long10k (11-29)
`ARGS="--name long10k --max-iters 10000"` · job 12238866
- Question: val was still falling at 5,000 steps. Does it keep improving, or does overfitting take over?
- Predictions: Claude: val ≈ 4.10–4.15, gap > 0.2.
