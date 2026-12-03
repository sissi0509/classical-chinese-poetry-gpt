# Round 6b: 藏头诗 (acrostic poems) judged by head (12-02)

Same 1,200 acrostics as [round 6](../round6/README.md) (8 models × 50 heads × 3 seeds), judged a second way: each judge sees **one head's 8 poems together** (one per model, in shuffled order), scores each with the usual rubric, **ranks the 8**, and explains the ranking in one line. 4 heads per judge, 38 fresh blind judges. Rubric: `judge/PROMPT.md` + `judge/PROMPT_GROUPED.md`.

Build / score: `python -m judge.acrostic_grouped build` · `python -m judge.acrostic_grouped taste`.

**Checks:** 1,200 / 1,200 scores and 150 / 150 ranking reasons; every group ranked 1–8 (the 7 groups with identical poems tied exactly those, as asked); every reason that quotes Chinese shares words with its own poem.

## Average rank (1 = best of 8)

| model | **average rank** | wins (of 150 heads) | grouped taste | nonsense | taste scored alone (round 6) |
|---|---|---|---|---|---|
| **ft-v2-60k** (poems only + fine-tune) | **3.32 ± 0.18** | **42.5** | **5.06 ± 0.08** | **7** | **4.82** |
| v2-60k (poems only) | 3.59 ± 0.19 | 32.5 | 5.00 ± 0.08 | 10 | 4.67 |
| ft-m1 | 4.61 ± 0.18 | 16.0 | 4.54 ± 0.08 | 16 | 4.49 |
| v3-win256 | 4.72 ± 0.19 | 15.5 | 4.51 ± 0.08 | 24 | 4.52 |
| ft-v3-win256 | 4.75 ± 0.18 | 13.5 | 4.52 ± 0.08 | 23 | 4.56 |
| ft-m2 | 4.90 ± 0.17 | 9.0 | 4.47 ± 0.08 | 17 | 4.57 |
| v4-mix-tags (M1) | 4.93 ± 0.17 | 10.0 | 4.44 ± 0.08 | 25 | 4.39 |
| v4-mix-shared (M2) | 5.12 ± 0.18 | 11.0 | 4.40 ± 0.08 | 25 | 4.44 |

Random ranking would give every model 4.5. ± = 1 standard error.

## Head to head (same head, same judge)

| pair | A ranked above B (ties count ½) |
|---|---|
| ft-v2-60k vs ft-m2 | **73%** |
| ft-v2-60k vs ft-v3-win256 | **66%** |
| ft-v2-60k vs v2-60k | 57% |
| ft-v3-win256 vs v3-win256 | 56% |
| ft-m1 vs ft-m2 | 55% |
| ft-m1 vs v4-mix-tags | 54% |
| ft-m2 vs v4-mix-shared | 54% |
| v4-mix-tags vs v4-mix-shared | 52% |
| ft-v3-win256 vs ft-m1 | 49% |

With 150 heads, a share needs to be about 58% or more (or 42% or less) to be clearly different from 50%.

## Agreement with scoring each poem alone (round 6)

- Order of the 8 models: rank correlation **0.74**. Per poem: **0.79**.
- **Same conclusions, sharper:** poems-only models first, prose models behind, mixing no effect, fine-tune a small gain.

## What it shows

- **Judged side by side, poems-only is clearly ahead.** ft-v2-60k and v2-60k sit at 3.3–3.6, every prose model at 4.6–5.1: a gap of more than 5 standard errors. Scored alone, ft-m2 (4.57) looked close to v2-60k (4.67); next to each other, ft-v2-60k beats ft-m2 for 73% of heads.
- **The fine-tune helps every model a little, in the same direction:** 54–57% head to head against its own start model (each alone is within noise; all four agree).
- **Mixing changes nothing:** M1 vs M2 52%, ft-m1 vs ft-m2 55%, ft-v3-win256 vs ft-m1 49%.
- **Position bias exists:** poems shown first get better ranks (average rank 4.09 at position 1, 4.89 at position 8). The shuffle spread positions evenly over the models (each model sat 8–27 times at each position), so it adds noise but doesn't favour a model. A future run could show each group twice, in reverse order.
- **A caveat for ranking:** the six prose models often write near-identical poems from the same seed (shared lines), so their ranks within a group are close calls; the two poems-only models write different poems. The ranking is decided mostly between "the v2 poem" and "the prose-family poem".
