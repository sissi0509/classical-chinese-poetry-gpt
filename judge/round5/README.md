# Judge round 5 (after the v3 shape runs, 12-02)

Question: does any v3 model (poems + classical prose) beat the poems-only v2-60k, once it is bigger, trains longer or sees a longer window?

**Free poems:** 150 per group, drawn (seed 5) from each model's *batched* 500-poem set, so every model is sampled the same way; random real poems (not curated) as the yardstick. 1,350 poems shuffled into 27 blind files of 50, one fresh judge helper per file, rubric `judge/PROMPT.md`. Alignment check: every reason quotes its own poem (9 flags, all allusions or abbreviations of the right poem). Judges recognised 1 of 1,350 poems.
**藏头诗 (acrostic):** `judge/acrostic_r5/`: 50 heads × 3 seeds (A 2000, B 3000, C 4000) × 6 models = 900 poems, 18 fresh helpers; v3-60k and v2-60k are the anchors from round 4.

Build / score: `python -m judge.round5` · `python -m judge.round5 taste` · `python -m judge.acrostic_rounds build 5` / `code 5` / `taste 5`.

## One table: loss, form, taste

| model | data | params | steps | fair v1 loss ↓ | fair combined ↓ | rhyme | tones | repeat ≥3 ↓ | copied lines | **free taste** (150) | nonsense (of 150) | **藏头诗 taste** (150) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real poems | | | | | | 88% | 74% | 3% | | **6.85 ± 0.09** | 0 | |
| **v2-60k** | poems | 19.3M | 60k | **3.833** | **3.707** | **81.8%** | 77.4% | 10.4% | 5 | **4.85 ± 0.09** | **10** | **4.72 ± 0.09** |
| v2-40k | poems | 19.3M | 40k | 3.864 | 3.737 | 79.8% | 77.4% | **9.4%** | 4 | 4.51 ± 0.09 | 20 | 4.44 (round 4) |
| v3-wide512 | + prose | 30.5M | 60k | 3.851 | 3.730 | 72.4% | 77.8% | 11.8% | 6 | 4.50 ± 0.09 | 23 | 4.58 ± 0.09 |
| v3-win256 | + prose | 19.4M | 60k (2× chars) | 3.883 | 3.763 | 79.0% | 75.0% | 11.6% | 6 | 4.38 ± 0.09 | 21 | 4.55 ± 0.09 |
| v3-150k | + prose | 19.3M | 150k | 3.855 | 3.736 | 78.8% | **80.4%** | 11.8% | 4 | 4.24 ± 0.08 | 29 | 4.47 ± 0.09 |
| v3-deep12 | + prose | 30.0M | 60k | 3.836 | 3.720 | 79.0% | 75.2% | 10.6% | **2** | 4.17 ± 0.08 | 39 | 4.37 ± 0.09 |
| long20k | v1 poems | 19.3M | 20k | 3.934 | | 79.4% | 76.8% | 9.8% | 8 | 4.02 ± 0.08 | 41 | 4.16 (round 4) |
| v3-60k | + prose | 19.3M | 60k | 3.915 | 3.799 | 78.6% | 74.0% | 13.0% | 5 | 3.99 ± 0.08 | 46 | 4.41 ± 0.09 |

Form = batched 500-poem sets (real poems: every train poem). Copied lines = generated lines (≥5 characters) found word for word in any of the 500,590 real poems, out of ~3,100–3,400 lines per model. ± = 1 standard error. 藏头诗 taste for v2-40k and long20k is from round 4 (other judges, same heads and seeds; the anchors moved by ≤ 0.1 between rounds).

## Free taste, all four criteria

| group | taste | sense | coherence | imagery | feeling | nonsense |
|---|---|---|---|---|---|---|
| real | 6.85 ± 0.09 | 7.63 | 7.34 | 6.13 | 6.29 | 0 |
| v2-60k | 4.85 ± 0.09 | 5.18 | 4.93 | 4.78 | 4.51 | 10 |
| v2-40k | 4.51 ± 0.09 | 4.73 | 4.59 | 4.63 | 4.22 | 20 |
| v3-wide512 | 4.50 ± 0.09 | 4.71 | 4.47 | 4.67 | 4.17 | 23 |
| v3-win256 | 4.38 ± 0.09 | 4.67 | 4.41 | 4.43 | 4.04 | 21 |
| v3-150k | 4.24 ± 0.08 | 4.50 | 4.25 | 4.36 | 3.95 | 29 |
| v3-deep12 | 4.17 ± 0.08 | 4.32 | 4.13 | 4.27 | 3.95 | 39 |
| long20k | 4.02 ± 0.08 | 4.22 | 4.08 | 4.18 | 3.77 | 41 |
| v3-60k | 3.99 ± 0.08 | 4.15 | 4.05 | 4.10 | 3.83 | 46 |

## 藏头诗, per round

| model | A | B | C | sense | taste (150) | nonsense | wins (of 150 heads) | v3-60k minus this (paired) |
|---|---|---|---|---|---|---|---|---|
| v3-60k | 4.39 | 4.25 | 4.59 | 4.6 | 4.41 ± 0.09 | 25 | 20.0 | – |
| v2-60k | 4.72 | 4.57 | 4.88 | 5.0 | 4.72 ± 0.09 | 15 | 38.6 | −0.31 ± 0.10 |
| v3-deep12 | 4.41 | 4.13 | 4.57 | 4.6 | 4.37 ± 0.09 | 29 | 17.5 | +0.04 ± 0.09 |
| v3-wide512 | 4.64 | 4.52 | 4.57 | 4.8 | 4.58 ± 0.09 | 22 | 32.2 | −0.16 ± 0.09 |
| v3-150k | 4.40 | 4.38 | 4.62 | 4.7 | 4.47 ± 0.09 | 23 | 17.9 | −0.06 ± 0.09 |
| v3-win256 | 4.60 | 4.55 | 4.49 | 4.9 | 4.55 ± 0.09 | 13 | 23.8 | −0.13 ± 0.09 |

By head style (idiom / modern words / nature / wishes): v2-60k leads in every style except wishes (v3-win256 4.39, v3-wide512 4.37, v2-60k 4.26). Modern words stay hardest for all (3.77–4.33).
