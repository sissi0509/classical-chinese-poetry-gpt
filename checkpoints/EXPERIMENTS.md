# Experiments

> **This is the full lab notebook: every run, every number.** For the analysis, read [FINDINGS.md](../FINDINGS.md); for everything in one table, jump to the [Scoreboard](#scoreboard-all-models-12-01).

Every training run, in one place, so they can be compared. **One change per run** against the reference.
Each run has a folder next to this file: `<name>/train.log` (everything printed: settings, data, params, losses, speed, samples; from run 6 on) + `log.csv` + `samples.txt` (all on GitHub) and `ckpt.pt` (best val; laptop only, too big for git); the exact settings are saved in the checkpoint (`torch.load(...)["args"]`).

**Reading the loss:** val loss = average −log(probability of the right next character). Perplexity = e^loss ≈ how many equally likely characters the model is choosing between (vocab = 9,813). Don't compare with Shakespeare's ~1.5: 65 letters vs. 9,813 characters.

**How precise is "best val"?** (measured 11-29 on long10k) It's an average of 50 random batches. One batch varies by ±0.036, so the 50-batch average is good to about **±0.01** (95%). The exact loss over the whole val set (1.04M tokens) was 4.0730 vs. the logged 4.0726. **Rule: differences under ~0.02 between runs are noise; trust only bigger gaps.**

## Summary

| # | Run | Change vs. reference | Params | Steps | Best val | Perplexity | Gap @end | Hardware | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1 | baseline | first run (Mac) | 18.23M | 5,000 | 4.2244 | 68 | 0.130 | M3 Mac, 1.47 s/step | works: correct form, some rhyme |
| 2 | **baseline-gpu** | same, school GPU | 18.23M | 5,000 | **4.2241** | 68 | 0.131 | V100, 0.085 s/step | **reference**; matches the Mac run |
| 3 | tied | `--tie-weights` | 14.46M | 5,000 | 4.2595 | 71 | 0.110 | T4, 0.268 s/step | less overfitting, but slower learning → keep off |
| 4 | **long10k** | `--max-iters 10000` | 18.23M | 10,000 | **4.0726** | **59** | 0.220 | T4, 0.267 s/step | **more training helps** (−0.15); still improving at 10k; gap growing |
| 5 | **long20k** | `--max-iters 20000` | 18.23M | 20,000 | **4.0053** (step 19,250) | **55** | 0.367 | T4, 0.268 s/step | **val plateaus ≈ 4.01 from ~16k**; gap still growing → best so far, but more steps alone won't help much |
| 6 | drop03-20k | `--dropout 0.3` (vs. long20k) | 18.23M | 20,000 | 4.0521 (step 19,250) | 58 | **0.273** | V100, 0.083 s/step | gap smaller (0.367 → 0.273), but val **worse by 0.047** (beyond the ±0.01 noise) → keep 0.2 at this length |
| 7 | pad-20k | `--data-mode padded --batch-size 124` (vs. long20k) | 18.20M | 20,000 | 3.9303 (step 18,750) ⚠️ | 51 | 0.398 | V100, 0.085 s/step | looked best (−0.075) but the test was easier: **fair per-poem eval = 3.9376, a tie with long20k (3.9337)**; plateau ≈3.94 from ~15k; 10/10 samples in form |
| 8 | **docmask-20k** | `--data-mode docmask` (vs. long20k) | 18.23M | 20,000 | **3.9823** (step 20,000) | **54** | 0.401 | V100, 0.086 s/step | **best layout**: ahead of long20k at every checkpoint; **fair per-poem eval 3.9075 vs 3.9337 (−0.026)**; still falling at 20k; 9/10 samples in form |
| 9 | **v2-40k** | `--data v2 --max-iters 40000 --save-at 20000` (vs. long20k: **only the data changes**, packed) | 19.34M | 40,000 | 3.7943 (v2 val, step 39,250) | 44 | 0.18 | V100, 0.090 s/step | **best so far: fair v1 val 3.8635 (−0.070 vs long20k)**; same step 20k only −0.008, but gap 0.14 vs 0.37 → it kept learning to 40k; val still falling |
| 10 | **v2-60k** | `--data v2 --max-iters 60000 --save-at 40000` (vs. run 9: only more steps) | 19.34M | 60,000 | **3.7697** (v2 val, step 60,000) | 43 | 0.22 | V100, 0.089 s/step | **reproduces run 9 exactly** up to 40k (same seed, constant LR); still falling at 60k (best = last); **fair v1 val 3.8330 (−0.030 vs run 9, −0.101 vs long20k)**, new 3.6105, combined 3.7070 |
| 11 | **v2-deep12** | `--n-layer 12` (vs. run 10: only depth) | 29.98M | 60,000 | **3.7136** (v2 val, step 59,000) | 41 | 0.36 | V100, 0.152 s/step | **best so far: fair combined 3.6505** (v1 3.7773, new 3.5534); −0.057 vs run 10; gap jumps 0.22 → 0.36 (memorising) |
| 12 | v2-wide512 | `--n-embd 512 --n-head 8` (vs. run 10: only width; more heads, same head size 64) | 30.50M | 60,000 | 3.7276 (v2 val, step 55,750) | 42 | 0.33 | V100, 0.137 s/step | fair combined 3.6692 (v1 3.7961, new 3.5719); −0.038 vs run 10, but 0.019 behind deep |
| 13 | v3-60k | `--data v3 --max-iters 60000 --save-at 40000` (Beyond Poems: + 55.5M chars classical prose, <POEM>/<PROSE> tags, aligned packing, 50/50 poem/prose per batch; vs. run 10: only the data) | 19.34M | 60,000 | 3.7936 (v3 val: windows start at <POEM>, not comparable) | 44 | **−0.03** (no overfitting) | V100, 0.095 s/step | **fair combined 3.7987: worse than v2-60k (+0.092) and v2-40k (+0.062)**; v1 3.9153, new 3.7093; still falling at 60k; ≈12.5 poem passes vs 25 (v2-60k) / 17 (v2-40k); batched form: rhyme 78.6%, tones 74.0%, repeat 13.0%; round 5 free taste **3.99 ± 0.08 (46 nonsense of 150, the worst of 9 groups)**, 藏头诗 4.41 ± 0.09 (round 4: 4.35) |
| 14 | v3-150k | `--data v3 --max-iters 150000 --save-at 80000 100000 120000` (vs. run 13: only more steps; same seed + code, so steps 0–60k should reproduce run 13) | 19.34M | 150,000 | 3.7233 (v3 val, step 146,500) | 41 | 0.01 | V100, 0.093 s/step, 3 h 52 min | **reproduces run 13 exactly at 60k** (val 3.7936). Fair combined: 100k 3.7608 · 120k 3.7477 · **150k 3.7360** (v1 3.8553, new 3.6446); still falling, but at 150k still +0.029 behind v2-60k (poems only, 60k). **Window check:** at 120k it has seen the same characters as run 17 (win256, 60k) and is better (3.7477 vs 3.7627), so the longer window did not help; its gain was the extra text. Batched form (500): rhyme 78.8%, tones 80.4%, repeat 11.8%. Round 5 (judge/round5): free taste 4.24 ± 0.08 (29 nonsense), 藏头诗 4.47 ± 0.09; v2-60k 4.85 / 4.72 |
| 15 | v3-deep12 | `--data v3 --max-iters 60000 --save-at 40000 --n-layer 12` (vs. run 13: only depth; vs. run 11: only data) | 29.98M | 60,000 | 3.7185 (v3 val, step 59,250) | 41 | 0.07 | V100, 0.153 s/step, 2 h 33 min | **fair combined 3.7195** (v1 3.8355, new 3.6306): −0.079 vs run 13, best v3 model so far, but +0.069 behind v2-deep12 and +0.013 behind v2-60k; still falling at 60k. Batched form (500): rhyme 79.0%, tones 75.2%, repeat 10.6%. Round 5 (judge/round5): free taste 4.17 ± 0.08 (39 nonsense), 藏头诗 4.37 ± 0.09; v2-60k 4.85 / 4.72 |
| 16 | v3-wide512 | `--data v3 --max-iters 60000 --save-at 40000 --n-embd 512 --n-head 8` (vs. run 13: only width; vs. run 12: only data) | 30.51M | 60,000 | 3.7285 (v3 val, step 59,500) | 42 | 0.05 | V100, 0.143 s/step, 2 h 23 min | **fair combined 3.7298** (v1 3.8507, new 3.6373): −0.069 vs run 13 (width helps more with prose than without: v2 wide gained −0.038), but +0.061 behind v2-wide512 and +0.023 behind v2-60k; still falling at 60k. Batched form (500): rhyme 72.4%, tones 77.8%, repeat 11.8%. Round 5 (judge/round5): free taste 4.50 ± 0.09 (23 nonsense, best v3), 藏头诗 4.58 ± 0.09 (best v3); v2-60k 4.85 / 4.72 |
| 17 | v3-win256 | `--data v3 --max-iters 60000 --save-at 40000 --block-size 256` (vs. run 13: only the window) | 19.39M | 60,000 | 3.7171 (v3 val with 256-char windows, step 59,000: not comparable) | 41 | 0.01 | V100, 0.174 s/step, 2 h 54 min | **fair combined 3.7627** (v1 3.8831, new 3.6704): −0.036 vs run 13, but it also saw 2× the characters, so compare with run 14 at 120k (same characters). Poems are ~60 characters, so a longer window mostly adds the *previous* text, not more of the same poem. Batched form (500): rhyme 79.0%, tones 75.0%, repeat 11.6%. Round 5 (judge/round5): free taste 4.38 ± 0.09 (21 nonsense), 藏头诗 4.55 ± 0.09; v2-60k 4.85 / 4.72 |
| 18 | v4-mix-tags (M1) | `--data v3 --mix --block-size 256 --max-iters 60000 --save-at 40000` (vs. run 17: only the windows: each = one prose block + one block of whole poems, ~50/50, rows take turns prose→poems / poems→prose; tags `<POEM>`/`<PROSE>` kept) | 19.39M | 60,000 | 4.0082 (training-time val = pure 256-char poem windows, which this run never trained on: NOT comparable; use the fair eval) | | | V100, 0.17 s/step, 2 h 54 min | **fair combined 3.7762** (v1 3.8965, new 3.6840): +0.013 vs run 17. Batched form (500): rhyme 78.8%, tones 76.4%, repeat 10.8%. Round 6 (judge/round6): free taste 4.31 ± 0.09 (28 nonsense), 藏头诗 4.39 ± 0.09; v3-win256 4.32 / 4.52. Step 0: prose in front +0.18 (v3-win256 +0.67). |
| 19 | v4-mix-shared (M2) | `--data v3 --mix --shared-tag --block-size 256 --max-iters 60000 --save-at 40000` (vs. run 18: only the markers: one shared marker before every poem and prose piece) | 19.39M | 60,000 | 3.8499 (training-time val = pure 256-char poem windows, which this run never trained on: NOT comparable; use the fair eval) | | | V100, 0.17 s/step, 2 h 52 min | **fair combined 3.7672** (v1 3.8864, new 3.6759): +0.004 vs run 17. Batched form (500): rhyme 76.4%, tones 76.0%, repeat 12.0%. Round 6: free taste 4.23 ± 0.09 (35 nonsense), 藏头诗 4.44 ± 0.09. Step 0: prose in front +0.81 (no tag says a poem starts). |
| 20 | ft-v3-win256 (fine-tune) | `--data v3 --poem-frac 1.0 --block-size 256 --init-from v3-win256` + `--lr 1e-4 --lr-decay --warmup 200 --max-iters 5000` poems only; from run 17 (pure windows, two tags) | same as its start | 5,000 | see notes | | | | done 848 s (V100); best val 3.6638 at 4,750. **fair combined 3.7040** (v1 3.8249, new 3.6113): −0.059 vs its start. Form: rhyme 81.0%, tones 77.4%, repeat 7.4%. Round 6: free taste **4.65 ± 0.10** (27 nonsense; +0.33), 藏头诗 4.56 ± 0.09 |
| 21 | ft-m1 (fine-tune) | `--data v3 --poem-frac 1.0 --block-size 256 --init-from v4-mix-tags` + `--lr 1e-4 --lr-decay --warmup 200 --max-iters 5000` poems only; from run 18 (block windows, two tags) | same as its start | 5,000 | see notes | | | | done 863 s; best val 3.6775 at 4,750. **fair combined 3.7181** (−0.058). Form: 78.0% / 76.6% / 10.4%. Round 6: free taste **4.60 ± 0.09** (25; +0.29), 藏头诗 4.49 ± 0.09 |
| 22 | ft-m2 (fine-tune) | `--data v3 --poem-frac 1.0 --block-size 256 --shared-tag --init-from v4-mix-shared` + `--lr 1e-4 --lr-decay --warmup 200 --max-iters 5000` poems only; from run 19 (block windows, one marker) | same as its start | 5,000 | see notes | | | | done 843 s; best val 3.6685 at 4,750. **fair combined 3.7086** (−0.058). Form: 75.0% / 79.8% / 12.0%. Round 6: free taste **4.55 ± 0.09** (18; +0.32), 藏头诗 4.57 ± 0.09 |
| 23 | ft-v2-60k (fine-tune) | `--data v2 --init-from v2-60k` + `--lr 1e-4 --lr-decay --warmup 200 --max-iters 5000` poems only; from run 10 v2-60k (poems only): control = what the fine-tune alone adds | same as its start | 5,000 | see notes | | | | done 441 s; best val 3.7344 at 4,750 (v2 val). **fair combined 3.6692** (v1 3.7968, new 3.5714; −0.038, best loss so far, = v2-wide512). Form: 80.8% / 76.2% / 7.0%. Round 6: free taste **4.76 ± 0.09** (17; +0.06, within noise), 藏头诗 **4.82 ± 0.09** (paired +0.15 ± 0.08 over v2-60k): best model |
| 24 | v1-60k | `--data v1 --max-iters 60000 --save-at 40000` (vs. run 5 long20k: only more steps; the "nothing added" baseline for v5) | 18.23M | 60,000 | 3.9763 (step 42,750) | 53.3 | 0.63 (train 3.37 / val 4.00) | V100 | done 5,059 s; overfits early: val flat from ~40k while train keeps falling (few poems, ~23 passes). Form: 82.2% / 75.0% / 8.8%. **fair v1 3.9112** (new 3.9382, 361 new poems skipped for unknown characters; combined 3.9264): better than long20k (3.934), worse than v2-60k (3.833). Round 7: free taste **4.71 ± 0.11** (11 nonsense; = v2-60k 4.72), 藏头诗 by head: average rank 2.06 of 3 (v2-60k ranked above it for 65% of heads) |
| 25 | v5-60k | `--data v5 --poem-frac 0.434 --max-iters 60000 --save-at 40000` (data v5 "same size": v1 poems + 10.9M chars of prose = v2's size; proportional sampling; tags, pure windows; vs. run 24: + prose; vs. run 10 v2-60k: prose instead of new poems) | ~19.3M | 60,000 | 3.9576 (step 58,500) | 52.4 | 0.31 (train 3.66 / val 3.97) | V100 | done 5,293 s; val still falling at 60k, half the gap of run 24 (prose acts like a regulariser). Form: 79.4% / 76.2% / 12.0%. **fair v1 3.9629** (new 3.9605, combined 3.9616): +0.05 WORSE than run 24 on fair loss although its training-time val is lower (windows with context vs. each poem from its first character). Same size: prose < nothing < more poems. Round 7: free taste **4.09 ± 0.11** (28 nonsense; −0.62 vs run 24), 藏头诗 by head: average rank 2.29 of 3 (above run 24 for only 41% of heads): last on every test |

## Loss curves (train / val)

| Step | baseline-gpu | tied | long10k | long20k |
|---|---|---|---|---|
| 0 | 9.274 / 9.275 | 9.273 / 9.273 | 9.274 / 9.275 | 9.274 / 9.275 |
| 1000 | 5.037 / 5.065 | 5.158 / 5.178 | 5.046 / 5.073 | 5.046 / 5.073 |
| 2000 | 4.593 / 4.645 | 4.679 / 4.717 | 4.604 / 4.654 | 4.604 / 4.654 |
| 3000 | 4.348 / 4.424 | 4.454 / 4.517 | 4.343 / 4.417 | 4.343 / 4.417 |
| 4000 | 4.200 / 4.297 | 4.297 / 4.377 | 4.197 / 4.293 | 4.197 / 4.293 |
| 5000 | 4.093 / 4.224 | 4.149 / 4.260 | 4.093 / 4.222 | 4.093 / 4.222 |
| 6000 | | | 4.035 / 4.175 | 4.035 / 4.175 |
| 7000 | | | 3.977 / 4.140 | 3.977 / 4.140 |
| 8000 | | | 3.928 / 4.117 | 3.928 / 4.117 |
| 9000 | | | 3.895 / 4.094 | 3.895 / 4.094 |
| 10000 | | | 3.853 / 4.073 | 3.853 / 4.073 |
| 11000 | | | | 3.822 / 4.066 |
| 12000 | | | | 3.786 / 4.051 |
| 13000 | | | | 3.781 / 4.046 |
| 14000 | | | | 3.750 / 4.027 |
| 15000 | | | | 3.725 / 4.037 |
| 16000 | | | | 3.711 / 4.012 |
| 17000 | | | | 3.696 / 4.015 |
| 18000 | | | | 3.678 / 4.022 |
| 19000 | | | | 3.666 / 4.007 |
| 20000 | | | | 3.639 / 4.007 |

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
`ARGS="--name long10k --max-iters 10000"` · 45 min (T4) · job 12238866
- Question: val was still falling at 5,000 steps. Does it keep improving, or does overfitting take over?
- Prediction (Claude): val ≈ 4.10–4.15, gap > 0.2. Actual: val **4.0726** (better than predicted), gap **0.220** (as predicted).
- First 5,000 steps nearly match the reference (same seed; T4 vs. V100 gives tiny numeric differences, e.g. val 5.073 vs. 5.065 at step 1000; 4.222 vs. 4.224 at 5000). Best checkpoint = the last step, so val is **still falling**, just slower: −0.047/1k steps at 5–6k, −0.021/1k at 9–10k.
- The gap keeps growing (0.13 → 0.22): the model is starting to memorize, but val still improves, so memorizing hasn't hurt yet.
- Meaning for model size: val still improving + gap growing → a **bigger** model would likely overfit faster. Longer training (maybe with more dropout) looks like the better next lever.
- > 窄染深青有异花，不容人换蘂珠葩。芦花两岸临溪岸，晚泊人家不要家。

### 5 · long20k (11-29)
`ARGS="--name long20k --max-iters 20000"` · 89 min (T4) · job 12240360 · `train.log` = the cluster output
- Question: at 10k, val was still falling (−0.021 per 1k steps) while the gap grew to 0.22. Where does val stop improving, and does the growing gap start to hurt?
- Prediction (Claude): best val ≈ 3.98–4.02 around 15k–20k; gap > 0.35. Actual: best **4.0053 at step 19,250**; gap **0.367** at 20k. Both inside the prediction.
- First 10k identical to long10k (same seed, same T4).
- **Plateau:** 16k → 20k val = 4.012, 4.015, 4.022, 4.007, 4.007, all within the ±0.01 noise. Real gains stop around 16k; 10k → 20k bought only −0.067 in total.
- Train loss keeps falling (3.85 → 3.64) while val stalls → the extra steps mostly go into memorizing. This is the symptom from the "keep in mind" table: **dropout 0.3** is now justified; a bigger model is not (it would memorize faster).
- > 邦楚皆自切，瘴乡殊未齐。西风吹雁落，野色动人西。远口屯云快，残年望雪迷。青山八千里，无路曳归蹄。

### 6 · drop03-20k (11-29)
`ARGS="--name drop03-20k --max-iters 20000 --dropout 0.3"` · 28 min (V100) · job 12242175 · compare with **long20k** (same length, only dropout changed)
- Why: long20k's val plateaued at ≈4.01 from ~16k while train kept falling (gap 0.367) = overfitting that hurts. Her choice: try dropout 0.3 to see a clear pattern.
- Win condition was: beat 4.0053 by more than ±0.01 and grow the gap more slowly. Result: gap ✅ smaller, val ❌ worse at **every** checkpoint.

| step | long20k (0.2) train / val / gap | drop03-20k (0.3) train / val / gap |
|---|---|---|
| 4000 | 4.197 / 4.293 / 0.096 | 4.386 / 4.462 / 0.076 |
| 8000 | 3.928 / 4.117 / 0.189 | 4.050 / 4.195 / 0.145 |
| 12000 | 3.786 / 4.051 / 0.265 | 3.915 / 4.117 / 0.202 |
| 16000 | 3.711 / 4.012 / 0.301 | 3.846 / 4.067 / 0.221 |
| 20000 | 3.639 / 4.007 / 0.367 | 3.780 / 4.052 / 0.273 |

- Same pattern as tied (run 3): a regularizer shrinks the gap but slows learning, and at 20k steps the slowdown costs more than the overfitting saves. Unlike long20k, val is still falling at the end (16k → 20k: −0.015), so 0.3 might catch up with much longer training (40k+), which is expensive.
- Takeaway: two different regularizers both made val worse → the model isn't overfitting *badly* yet; val ≈ 4.0 may be close to what this data + 18M model can reach. Bigger gains likely need a different setup (padding / document masking, titles) rather than more tuning of these knobs.
- > 两岸秋风起荻花，一汀丛菊又芦花。莫将风雪重重煖，二月江山酿酒家。

### 7 · pad-20k (11-29) · v2
`ARGS="--name pad-20k --data-mode padded --batch-size 124 --max-iters 20000"` · V100 · job 12245372 (second account; first submit 12245175 on the main account waited in the queue and was cancelled) · code a1365c8
- One poem per row: `<BOS>` + poem + `\n` + `<PAD>`s (66 tokens → 65 positions); pad targets ignored. 124 rows × 65 ≈ 8,060 positions per step (long20k: 8,192), but only ~70% are real characters.
- Caveat when comparing val with long20k: padded val always has a poem's full context; packed windows often start mid-poem. Differences ≈ 0.02 mean little; look at the trend and the samples.
- First submit (job 12245175 on the main account) waited ~3 h in the queue at low priority; resubmitted on the second account, started in 22 min. 30 min run.
- Result: best val **3.9303** at step 18,750 (last 3.9404), gap 0.398. Lower than long20k at every checkpoint, by −0.12 at 1k and −0.075 at the end.
- **Why this number flatters padding:** a packed window starts at a random point, so the first characters of a mid-poem cut are predicted with almost no context (hard), and the loss averages over them. Every padded position has its poem from `<BOS>` on (easier). So part of the −0.075 is an easier test, not a better model. And padding learned it while seeing **fewer** real characters per step (~70% of the 8,060 positions are real vs. 8,192 in long20k), so the model itself is probably at least as good.
- Plateau like long20k: 15k → 20k val = 3.947, 3.949, 3.945, 3.944, 3.944, 3.940 (all inside ±0.01).
- Fair test still to do: score every val poem from its start (exact, whole val set) with long20k, pad-20k and docmask-20k. Then the three numbers measure the same thing.
- Samples: 10/10 correct form (long20k also 10/10).
- > 客路风波际，他乡别恨长。始从离别久，时入梦回长。岳静闻殊浦，江空见夕阳。西罗休独笑，路绝正思乡。

### 8 · docmask-20k (11-29) · v3
`ARGS="--name docmask-20k --data-mode docmask --max-iters 20000"` · V100 · job 12245373 (second account; first submit 12245176 cancelled) · code a1365c8
- Packed 128-char windows like v1, but attention = causal AND same poem, and positions restart at each `\n`. No wasted compute; a window's first poem still starts mid-way.
- Val here **is** comparable with long20k: same packed val windows, same cut-off first poems. The only difference is that a poem can't look at the poem before it, and its positions start at 0.
- Result: best val **3.9823 at step 20,000** (the last step), gap 0.401.

| step | long20k train / val | pad-20k train / val ⚠️ | docmask-20k train / val | docmask − long20k (val) |
|---|---|---|---|---|
| 1000 | 5.046 / 5.073 | 4.931 / 4.951 | 4.984 / 5.013 | −0.060 |
| 4000 | 4.197 / 4.293 | 4.118 / 4.231 | 4.149 / 4.255 | −0.038 |
| 8000 | 3.928 / 4.117 | 3.863 / 4.052 | 3.877 / 4.088 | −0.029 |
| 12000 | 3.786 / 4.051 | 3.704 / 3.982 | 3.734 / 4.027 | −0.024 |
| 16000 | 3.711 / 4.012 | 3.617 / 3.949 | 3.656 / 3.990 | −0.022 |
| 20000 | 3.639 / 4.007 | 3.542 / 3.940 | 3.581 / 3.982 | −0.025 |

- Reading: −0.023 at the best checkpoint alone is borderline (noise ±0.01 per run), but docmask is ahead at **all 80** checkpoints, so the gain is real, just small. It's largest early (learns faster: it doesn't waste effort on links between unrelated poems) and settles at ~−0.025.
- Unlike long20k and pad-20k, val is still drifting down at 20k (16k → 20k: 3.990 → 3.982), so it may gain a little more with longer training.
- Gap 0.401 vs. 0.367: a bit larger, but val is lower too, so this isn't overfitting that hurts.
- Samples: 9/10 correct form; one broken (`缄封开府近严宸，未把家书报克宾。我，公私看一人。`: a 1-character line).
- > 紫陌鲜风上苑西，真仙凡事总忘机。两河秋菊年年有，一院山花日夜飞。门外少年曾到此，城头今日独吟归。长亭此日悠悠地，回首高城万事非。

## Fair per-poem eval (11-30) · `evaluate.py`

`.venv/bin/python evaluate.py checkpoints/long20k/ckpt.pt checkpoints/pad-20k/ckpt.pt checkpoints/docmask-20k/ckpt.pt` · Mac (mps), 4 min · same test for all three: **every val poem on its own row, scored from its first character to its closing `\n`**; packed/docmask models start from `\n`, padded from `<BOS>`. Exact: all 22,617 val poems, 1,044,785 characters (no random batches → no ±0.01 sampling noise).

| Run | Training-time val (random windows / rows) | **Per-poem val (fair)** | Perplexity | vs. long20k |
|---|---|---|---|---|
| long20k (packed) | 4.0053 | **3.9337** | 51.1 | — |
| pad-20k (padded) | 3.9303 | **3.9376** | 51.3 | +0.004 → **tie** |
| docmask-20k | 3.9823 | **3.9075** | 49.8 | **−0.026 → better** |

- **Padding's lead was the easier test.** Given the same test, pad-20k = long20k. Mid-poem cuts cost the packed models ~0.07 in their training-time val (long20k: 4.005 → 3.934).
- **Document masking is the real win**: −0.026 on the exact test, and ahead at every training checkpoint.
- Not yet measured: run-to-run variation from a different seed. One run each, so −0.026 is likely but not proven beyond seed luck.

**Takeaway after runs 7–8 + fair eval:** document masking is the better layout (−0.026, fair test); padding ties packing once all are tested the same way. Docmask = the layout to build titles (v2b) on.

## Run 9 · v2-40k (12-01) · data v2, the first run on it
`ARGS="--name v2-40k --data v2 --max-iters 40000 --save-at 20000"` · V100 · job 12296277 (second account), 63 min. Data v2 = v1 + 274,430 金/元/明/清 近体 poems (`data/MANIFEST.md`): 19.3M train characters vs ~8M.

| step | train | val (v2, training-time) | gap |
|---|---|---|---|
| 10,000 | 3.889 | 3.981 | 0.09 |
| 20,000 | 3.741 | 3.879 | 0.14 (long20k: 0.37) |
| 30,000 | 3.667 | 3.835 | 0.17 |
| 39,250 (best) | 3.616 | 3.794 | 0.18 |

**Fair per-poem eval** (`evaluate.py`, Mac, every val poem scored from its first character):

| checkpoint | v1 val | new-era val | combined v2 val |
|---|---|---|---|
| long20k (v1 data) | 3.9337 | 3.9445 (361 poems skipped: characters v1 never saw) | 3.9398 |
| v2-40k @ step 20k | 3.9259 | 3.7099 | 3.8036 |
| **v2-40k @ step 39,250** | **3.8635** | **3.6395** | **3.7367** |

- **More data = the biggest gain so far:** −0.070 on the unchanged v1 val set (docmask gave −0.026).
- At the same step (20k) it's only −0.008: each step now spends less than half its tokens on Tang/Song. The gain comes from the **small gap**, which let it keep improving for twice as long.
- Val is still falling at 40k (slowly) → next: 60k steps (run 10), then an LR schedule, then 8 layers.
- From now on the **combined v2 val** is the headline number; v1 val stays as the column for comparing with runs 1–8.

**Form scores, run 9** (`score_samples.py`, 500 poems = 5 batches × 100, the same seeds as T5):

| | shape | rhyme | tones (all pass) | tone score | repeat ≥ 3 |
|---|---|---|---|---|---|
| real v1 train (180,926) | 100% | 88.1% | 73.6% | 0.954 | 3.3% |
| **real v2 train (400,470)** | 100% | 87.5% | 76.8% | 0.961 | 3.1% |
| long20k (v1) | 98.8 ± 1.1% | 81.6 ± 7.1% | 77.0 ± 3.7% | 0.973 | 8.2 ± 4.0% |
| docmask-20k (v1) | 99.6 ± 0.5% | 78.6 ± 3.0% | 74.4 ± 3.4% | 0.967 | 11.6 ± 1.1% |
| **v2-40k** | 97.6 ± 1.5% | 80.8 ± 4.1% | 75.6 ± 5.0% | 0.970 | **6.4 ± 2.1%** |

- Form is unchanged within the batch spread: tones at the real-poem level, rhyme still ~7 points below real poems.
- Repeats are a little lower (6.4% vs 8–12%), but still 2× the real rate. The loss gain didn't show up as better form, the same lesson as docmask.
- Samples: `checkpoints/v2-40k/t5_samples.jsonl`.

**Taste, run 9** (LLM judge round 2, `judge/round2/`: 150 poems, blind, mixed in the same batches, 3 Claude helpers, same `judge/PROMPT.md`):

| source | sense | coherence | imagery | feeling | **overall** | sense ≤ 3 (gated) |
|---|---|---|---|---|---|---|
| random real (50, new sample) | 8.2 | 7.8 | 6.7 | 6.8 | **7.37** | 0 |
| long20k (50) | 4.3 | 4.1 | 4.2 | 3.8 | **4.08** | 14 |
| **v2-40k** (50) | 4.7 | 4.2 | 4.6 | 3.9 | **4.33** | 10 |

- v2-40k is a little ahead (+0.25 overall, fewer nonsense poems: 10 vs 14), but the standard error is ~0.15 per group, so +0.25 is **likely, not proven** (≈1.2 standard errors). Taste is still far below real poems (4.3 vs 7.4).
- **Only compare inside one round:** the same groups scored higher this round than in round 1 (long20k 4.08 vs 3.83, random 7.37 vs 6.83). The judge drifts between rounds, which is why every round mixes a baseline and real poems into the same batches.

## Run 10 · v2-60k (12-01)
Job 12300879 (second account), V100, 91 min. Identical to run 9 up to step 40,000 (same seed + constant LR → the same losses to 4 decimals), then 20k more steps.

| checkpoint | v1 val | new-era val | combined v2 val |
|---|---|---|---|
| long20k (v1 data) | 3.9337 | 3.9445 | 3.9398 |
| v2-40k (run 9, best) | 3.8635 | 3.6395 | 3.7367 |
| **v2-60k (run 10, step 60k)** | **3.8330** | **3.6105** | **3.7070** |

- 20k more steps: −0.030 on every val part. Still improving at 60k, but more slowly; the train/val gap grows slowly (0.18 → 0.22).
- Next: runs 11–12 (12 layers vs 512 wide, both ~30M, 60k steps), then a learning-rate schedule (warmup + cosine) at the best size.

## Runs 11–12 · deep vs wide at the same size (12-01)
Jobs 12305160 / 12305161 (second account), V100, `gpu` partition, 2.5 h / 2.4 h. Same data (v2), same 60k steps, same seed; only the shape changes, both ≈30M parameters.

| run | shape | params | s/step | best step | gap @60k | fair v1 val | fair new-era val | **fair combined** |
|---|---|---|---|---|---|---|---|---|
| 10 | 6 × 384 | 19.3M | 0.089 | 60,000 | 0.22 | 3.8330 | 3.6105 | 3.7070 |
| **11 deep** | **12 × 384** | 30.0M | 0.152 | 59,000 | 0.36 | **3.7773** | **3.5534** | **3.6505** |
| 12 wide | 6 × 512 (8 heads) | 30.5M | 0.137 | 55,750 | 0.33 | 3.7961 | 3.5719 | 3.6692 |

- **Bigger helps, deeper helps more:** deep −0.057, wide −0.038 vs run 10 (exact eval, every val poem). Deep vs wide = 0.019: one run each, so likely but not proven beyond seed variation.
- **Trade-off:** both memorise much sooner (gap 0.22 → 0.33–0.36; wide's best was already at 55,750). Deep is also ~10% slower per step than wide (more sequential layers).
- **Reading:** capacity was a limit, and depth (more rounds of combining) used it better than width for poems. With more data (v3 prose) the memorising should start later, so the bigger shapes may gain more.

**Form scores, runs 10–12** (`score_samples.py`, 500 poems each, same seeds; ± = spread of the 5 batches):

| | shape | rhyme | tones (all pass) | tone score | repeat ≥ 3 | fair combined loss |
|---|---|---|---|---|---|---|
| real v2 train (400,470) | 100% | 87.5% | 76.8% | 0.961 | 3.1% | |
| v2-40k (run 9) | 97.6 ± 1.5% | 80.8 ± 4.1% | 75.6 ± 5.0% | 0.970 | 6.4 ± 2.1% | 3.7367 |
| **v2-60k (run 10)** | 99.0 ± 1.7% | **84.6 ± 3.6%** | **81.0 ± 1.2%** | 0.974 | 9.6 ± 1.5% | 3.7070 |
| v2-deep12 (run 11) | 99.2 ± 1.3% | 75.2 ± 1.8% | 74.6 ± 2.9% | 0.955 | 8.4 ± 5.6% | **3.6505** |
| v2-wide512 (run 12) | 98.6 ± 1.1% | 83.2 ± 4.4% | 77.8 ± 3.6% | 0.970 | 8.0 ± 1.4% | 3.6692 |

- **Loss and form disagree:** deep has the best loss but the weakest rhyme (75% vs 83–85%); the 19M model at 60k has the best form (tones even above real poems: it follows the rules more strictly than real poets).
- Possible reason: deep memorises more (gap 0.36) and copies the loose rhyming of 古体-like poems more often; or the deep model's samples are simply more varied. Taste (judge round 3) decides which matters.
- Repeats are still 2–3× the real rate in every model.

**Taste, judge round 3** (`judge/round3/`: 250 poems = 50 per group, blind, shuffled, 5 Claude helpers, same `judge/PROMPT.md`; ± = standard error):

| group | sense | coherence | imagery | feeling | **overall** | nonsense (sense ≤ 3) |
|---|---|---|---|---|---|---|
| random real | 8.0 | 7.6 | 6.5 | 6.6 | **7.18 ± 0.11** | 0 |
| long20k (anchor) | 4.7 | 4.6 | 4.5 | 4.2 | **4.45 ± 0.15** | 8 |
| v2-60k | 5.1 | 4.7 | 4.7 | 4.4 | **4.72 ± 0.13** | **2** |
| v2-deep12 | 4.8 | 4.7 | 4.8 | 4.3 | **4.64 ± 0.16** | 10 |
| v2-wide512 | 5.1 | 4.7 | 5.0 | 4.5 | **4.79 ± 0.18** | 6 |

- **v2 data helps taste a little** (all three v2 models +0.2 to +0.3 over long20k, ~1.5–2 standard errors).
- **Between the three v2 models: a tie on taste** (4.64–4.79, inside each other's error bars). Deep's better loss does not show up as better poems; the 19M model writes the fewest nonsense poems (2 of 50).
- Taste is still far below real poems (≈4.7 vs 7.2).

## Scoreboard (all models, 12-01)
↓ = lower is better, ↑ = higher is better. Taste: compare only inside one round (the judge drifts between rounds; long20k is the anchor in every round).

| model | data | shape | params | fair v1 val ↓ | fair combined ↓ | rhyme ↑ | tones ↑ | repeat ≥3 ↓ | taste ↑ r1 | r2 | r3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *real poems* | | | | | | *88.1 / 87.5%* | *73.6 / 76.8%* | *3.3 / 3.1%* | *6.83* | *7.37* | *7.18* |
| long20k | v1 | 6×384 | 18.2M | 3.9337 | 3.9398 | 81.6% | 77.0% | 8.2% | 3.83 | 4.08 | 4.45 → pooled 4.29 |
| pad-20k | v1 | 6×384 | 18.2M | 3.9376 | — | 82.2% | 71.2% | 7.6% | | | |
| docmask-20k | v1 | 6×384 | 18.2M | 3.9075 | 3.9159 | 78.6% | 74.4% | 11.6% | 3.91 | | |
| v2-40k | v2 | 6×384 | 19.3M | 3.8635 | 3.7367 | 80.8% | 75.6% | 6.4% | | 4.33 | |
| v2-60k | v2 | 6×384 | 19.3M | 3.8330 | 3.7070 | **84.6%** | **81.0%** | 9.6% | | | 4.72 → pooled 4.54 |
| **v2-deep12** | v2 | 12×384 | 30.0M | **3.7773** | **3.6505** | 75.2% | 74.6% | 8.4% | | | 4.64 → pooled **4.80** |
| v2-wide512 | v2 | 6×512 | 30.5M | 3.7961 | 3.6692 | 83.2% | 77.8% | 8.0% | | | 4.79 → pooled 4.65 |

**What the three judges say together:** loss keeps improving (data, then steps, then depth); form is already at the real-poem level and doesn't follow loss; taste rose with more data, and (with 100 poems per group) also follows loss slowly: deep best. Better prediction ≠ better poems: the next gains must target taste directly (SFT on the best poems, DPO/RL with the judge, broader reading = Beyond Poems).

**Taste, rounds 3 + 3b pooled = 100 poems per group** (round 3b = 250 *new* poems, same 5 groups, same mix, 5 new helpers; identical design, so drift hits every group equally and pooling is fair):

| group | r3 (50) | r3b (50) | sense | coherence | imagery | feeling | **pooled (100)** | nonsense |
|---|---|---|---|---|---|---|---|---|
| random real | 7.18 | 6.53 | 7.6 | 7.3 | 6.3 | 6.3 | **6.85 ± 0.10** | 0 |
| long20k | 4.45 | 4.14 | 4.5 | 4.3 | 4.4 | 4.0 | **4.29 ± 0.10** | 17 |
| v2-60k | 4.72 | 4.37 | 4.9 | 4.5 | 4.6 | 4.3 | **4.54 ± 0.11** | 13 |
| **v2-deep12** | 4.64 | 4.95 | 5.1 | 4.8 | 4.9 | 4.5 | **4.80 ± 0.11** | 12 |
| v2-wide512 | 4.79 | 4.50 | 5.0 | 4.5 | 4.9 | 4.4 | **4.65 ± 0.12** | 14 |

- **50 poems per group was not enough:** the order of the three v2 models flipped between r3 and r3b (deep 4.64 → 4.95, 60k 4.72 → 4.37).
- **Pooled, the picture matches the loss:** deep best (4.80), then wide (4.65), then 60k (4.54). Deep vs 19M-60k: +0.26 (≈1.7 standard errors: likely). Every v2 model beats long20k; deep by +0.51 (≈3.5 SE: real).
- So the earlier "taste is flat" conclusion was too strong: taste does follow loss, slowly. Still far from real poems (4.8 vs 6.9).

**Taste, rounds 3 + 3b + 3c pooled = 150 poems per group** (3c = 250 more new poems, same design). * = code checks on exactly these judged poems; "copied lines" = lines that appear word for word in any of the 500,590 real poems (data v2 train + val + test).

| group | r3 | r3b | r3c | sense | coherence | imagery | feeling | **taste (150)** | nonsense | rhyme* | tones* | repeat ≥3* | copied lines* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random real | 7.18 | 6.53 | 6.87 | 7.7 | 7.3 | 6.2 | 6.3 | **6.86 ± 0.08** | 0 | 84% | 65% | 2% | (real) |
| long20k | 4.45 | 4.14 | 4.14 | 4.5 | 4.2 | 4.4 | 4.0 | **4.24 ± 0.08** | 29 | 83% | 75% | 5% | 1 / 946 |
| v2-60k | 4.72 | 4.37 | 4.78 | 4.9 | 4.5 | 4.7 | 4.4 | **4.62 ± 0.09** | 16 | 89% | 82% | 8% | 3 / 924 |
| **v2-deep12** | 4.64 | 4.95 | 4.75 | 5.1 | 4.7 | 5.0 | 4.4 | **4.78 ± 0.09** | 18 | 77% | 78% | 7% | 3 / 1,002 |
| v2-wide512 | 4.79 | 4.50 | 4.88 | 5.0 | 4.6 | 4.9 | 4.4 | **4.73 ± 0.10** | 20 | 83% | 78% | 7% | 3 / 940 |

- **Final taste picture:** every v2 model clearly beats long20k (+0.4 to +0.5, ≈4 standard errors). Deep (4.78) and wide (4.73) tie; both are a little above the 19M model (4.62, ≈1.2 SE: likely, not proven). Round-to-round swings of ±0.3 show why one round of 50 was not enough.
- **No memorising:** only 1–3 of ~950 generated lines per model appear word for word in any real poem. The models write new lines.
- One empty poem each from deep and wide (the model ended the poem at its first character) counts as a failure (score 1).
- **Best poems per group** (all copy-checked: no line copied): see `judge/BEST_POEMS.md`.

## 藏头诗 test (12-01) · `judge/acrostic.py`
50 heads (15 idioms, 15 wishes, 10 modern words, 10 nature/feelings), each checked: no real poem in data v2 (train + val + test) starts four consecutive lines with it. Every model writes one 七言绝句 per head with the **same seed per head** (constrained decoding: head characters and punctuation forced). 200 poems judged blind (4 fresh helpers, same rubric). Paired: each head is a small contest between the 4 models.

| model | sense | **taste** | nonsense | rhyme | tones | repeat ≥3 | **wins (of 50 heads)** |
|---|---|---|---|---|---|---|---|
| long20k | 4.4 | 4.07 ± 0.15 | 12 | 98% | 90% | 2% | 7.1 |
| v2-60k | 4.7 | 4.43 ± 0.14 | 6 | 86% | 90% | 6% | 12.4 |
| v2-deep12 | 4.7 | 4.35 ± 0.16 | 7 | 90% | 82% | 2% | 10.6 |
| **v2-wide512** | 4.9 | **4.60 ± 0.18** | 9 | 90% | 84% | 4% | **19.9** |

Paired differences (same head, same seed): deep − long20k +0.28 ± 0.19; deep − 60k −0.09 ± 0.16; **deep − wide −0.25 ± 0.15**.

| style | long20k | v2-60k | v2-deep12 | v2-wide512 |
|---|---|---|---|---|
| idioms (15) | 4.28 | 4.60 | 4.55 | **5.03** |
| wishes (15) | 3.70 | 3.88 | 3.87 | 3.85 |
| modern (10) | 3.67 | **4.40** | 4.05 | 3.92 |
| nature/feelings (10) | 4.67 | 5.05 | 5.08 | **5.75** |

- **Under a constraint, wide wins** (best taste, 20 of 50 head wins; ≈1.7 standard errors ahead of deep: likely). In free poems deep and wide tied. So width may help when the model has to fit given characters (more information per position), depth when it writes freely: a hypothesis, one run each.
- **All v2 models beat long20k** again.
- **Wishes and modern words are hardest** (≈3.7–4.4): greeting characters (如意, 健康) and modern words (人工智能) are rare in poems, so the model writes around them with forced, weak lines. Nature/feelings heads are easiest (up to 5.75).
- **Same seed → similar poems across models** (e.g. 机器学习: 60k, deep and wide all start "机心真…澜…"): the models learned similar distributions, which makes this a good paired test.
- Best acrostic (wide, 7.5): 春梦醒时渔唱尽，江云漠漠草茫茫。花残汉苑莺声老，月照秦台雁影长。 (春江花月)


## v4 Step 0 · tag checks (12-02) · `evaluate.py --start prose` / `--prose-prefix N`

Fair poem loss (v1 + new val poems, scored on the poem only; lower = better). "Wrong tag" = the poem starts with `<PROSE>` instead of `<POEM>`. "Prose in front" = N characters of real training prose (ending at a sentence, the same for every model) before `<POEM>` + poem; the prose is context only, never scored.

| model | windows | markers | normal | wrong tag | 60 prose in front | 128 prose in front |
|---|---|---|---|---|---|---|
| v3-60k | pure | two tags | 3.799 | 4.151 (+0.35) | 4.080 (+0.28) | (window 128: no room) |
| v3-win256 | pure | two tags | 3.763 | 4.123 (+0.36) | 4.428 (+0.67) | 4.560 (+0.80) |
| v4-mix-tags (M1) | blocks | two tags | 3.776 | 4.231 (+0.45) | 3.961 (+0.18) | 3.999 (+0.22) |
| v4-mix-shared (M2) | blocks | one shared marker | 3.767 | (meaningless: M2 never saw `<PROSE>`) | 4.582 (+0.81) | 5.173 (+1.41) |

- **The tags are a mode switch** in v3 and M1: the wrong tag costs +0.35 to +0.45.
- **Pure windows never taught the prose → poem switch:** v3-win256 loses +0.67 / +0.80 with prose in front. **Block windows fix it** when the tags stay: M1 only +0.18 / +0.22.
- **Without tags, a poem after prose is a surprise:** M2's shared marker says only "a new text starts", and after prose the model expects more prose (+0.81 / +1.41, worse with longer prose). At the start of a window M2 is fine (normal 3.767): in training a marker at position 0 always began a poem.
- On its own (normal), mixing changed the fair loss little: M2 3.767 ≈ v3-win256 3.763; M1 3.776. M1/M2 checkpoints were picked by the training-time val (pure poem windows they never trained on): M1 = step 51,250, M2 = 58,750.
