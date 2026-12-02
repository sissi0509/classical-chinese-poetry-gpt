# Judge round 6 (v4, 12-02): mixed windows and the poem fine-tune

Questions:
1. Do **mixed windows** (one prose block + whole poems in every training window) help, with or without the two tags?
2. Does a short **poem-only fine-tune** (5,000 steps, learning rate 1e-4 falling to 0) close the gap between the prose models and poems-only v2?

Models (all 6 layers × 384):

| model | data | windows | markers | fine-tune |
|---|---|---|---|---|
| v2-60k | poems only | 128 chars | | |
| v3-win256 | poems + prose (50/50) | pure, 256 chars | `<POEM>` / `<PROSE>` | |
| v4-mix-tags (M1) | poems + prose | **blocks**, 256 chars | `<POEM>` / `<PROSE>` | |
| v4-mix-shared (M2) | poems + prose | blocks, 256 chars | **one shared marker** | |
| ft-v2-60k, ft-v3-win256, ft-m1, ft-m2 | the four above | | | **poems only, 5k steps** |

**Free poems:** 150 per group from each model's batched 500-poem set (seed 6) + 150 random real poems (not curated); 1,350 poems in 27 blind files of 50, one fresh judge per file, rubric `judge/PROMPT.md`.
**藏头诗 (acrostic poems):** the same 50 heads × 3 seeds (A 2000, B 3000, C 4000) × 8 models = 1,200 poems, 24 fresh judges.
**Checks:** a shift check (each reason shares more words with its own poem than with its neighbours): 0 shifted answers in 2,550 scores (5 free-poem flags inspected by hand, all correct). Judges recognised 6 poems, all real ones; no model poem was recognised. 7 of the 1,200 acrostics are identical between a fine-tuned model and its start model (same head and seed, so the same random draws).

Second look at the same 藏头诗, each head's 8 poems judged together and ranked: [round 6b](../acrostic_r6g/README.md).

Build / score: `python -m judge.round5 6` · `python -m judge.round5 taste 6` · `python -m judge.acrostic_rounds build 6` / `taste 6`.

## One table: loss, form, taste

| model | fair combined loss ↓ | rhyme | tones | repeat ≥3 ↓ | **free taste** (150) | nonsense (of 150) | **藏头诗 taste** (150) |
|---|---|---|---|---|---|---|---|
| real poems | | 88% | 74% | 3% | **6.99 ± 0.09** | 0 | |
| **ft-v2-60k** | **3.669** | 80.8% | 76.2% | **7.0%** | **4.76 ± 0.09** | **17** | **4.82 ± 0.09** |
| v2-60k | 3.707 | **81.8%** | 77.4% | 10.4% | 4.70 ± 0.09 | 19 | 4.67 ± 0.09 |
| ft-v3-win256 | 3.704 | 81.0% | 77.4% | 7.4% | 4.65 ± 0.10 | 27 | 4.56 ± 0.09 |
| ft-m1 | 3.718 | 78.0% | 76.6% | 10.4% | 4.60 ± 0.09 | 25 | 4.49 ± 0.09 |
| ft-m2 | 3.709 | 75.0% | **79.8%** | 12.0% | 4.55 ± 0.09 | 18 | 4.57 ± 0.09 |
| v3-win256 | 3.763 | 79.0% | 75.0% | 11.6% | 4.32 ± 0.09 | 30 | 4.52 ± 0.09 |
| v4-mix-tags (M1) | 3.776 | 78.8% | 76.4% | 10.8% | 4.31 ± 0.09 | 28 | 4.39 ± 0.09 |
| v4-mix-shared (M2) | 3.767 | 76.4% | 76.0% | 12.0% | 4.23 ± 0.09 | 35 | 4.44 ± 0.09 |

Form = batched 500-poem sets. ± = 1 standard error. Nonsense = sense ≤ 3.

## What it shows

- **The fine-tune is the big win for the prose models:** free taste +0.33 (v3-win256), +0.29 (M1), +0.32 (M2). Before it they were ~0.4 behind v2-60k; after it, 0.1–0.2.
- **For poems-only v2 the fine-tune adds little to free taste** (+0.06, within noise) but more to 藏头诗 (paired v2-60k minus ft-v2-60k = −0.15 ± 0.08). The new part of the fine-tune is the falling learning rate, which no earlier run had.
- **Mixing changed nothing measurable:** M1 and M2 are within noise of v3-win256, before and after the fine-tune, on loss, form and taste.
- **Prose still doesn't beat poems only:** the best model on every taste measure is ft-v2-60k.
- Hint, not a result: ft-m2 has the fewest nonsense poems of the prose models (18, vs 25–27), close to v2 (17–19), but the difference is about 1.5 standard errors.

## 藏头诗, per round

| model | A | B | C | sense | taste (150) | nonsense | wins (of 150 heads) | v2-60k minus this (paired) |
|---|---|---|---|---|---|---|---|---|
| v2-60k | 4.68 | 4.54 | 4.77 | 5.0 | 4.67 ± 0.09 | 16 | 25.5 | – |
| v3-win256 | 4.70 | 4.38 | 4.48 | 4.9 | 4.52 ± 0.09 | 18 | 20.7 | +0.14 ± 0.11 |
| v4-mix-tags | 4.51 | 4.22 | 4.43 | 4.6 | 4.39 ± 0.09 | 29 | 11.2 | +0.28 ± 0.10 |
| v4-mix-shared | 4.37 | 4.36 | 4.61 | 4.7 | 4.44 ± 0.09 | 24 | 15.3 | +0.22 ± 0.10 |
| ft-v2-60k | 4.82 | 4.71 | 4.92 | 5.2 | 4.82 ± 0.09 | 11 | 31.7 | −0.15 ± 0.08 |
| ft-v3-win256 | 4.50 | 4.49 | 4.68 | 4.9 | 4.56 ± 0.09 | 20 | 18.7 | +0.11 ± 0.10 |
| ft-m1 | 4.53 | 4.40 | 4.55 | 4.8 | 4.49 ± 0.09 | 19 | 15.8 | +0.17 ± 0.10 |
| ft-m2 | 4.62 | 4.46 | 4.61 | 4.9 | 4.57 ± 0.09 | 19 | 11.2 | +0.10 ± 0.10 |

By head style: nature/feeling heads are easiest for every model (5.2–5.6), modern words hardest (3.7–4.3).

## Free taste, all four criteria

| group | taste | sense | coherence | imagery | feeling | nonsense |
|---|---|---|---|---|---|---|
| real | 6.99 ± 0.09 | 7.73 | 7.47 | 6.33 | 6.41 | 0 |
| ft-v2-60k | 4.76 ± 0.09 | 5.05 | 4.83 | 4.81 | 4.38 | 17 |
| v2-60k | 4.70 ± 0.09 | 4.91 | 4.81 | 4.73 | 4.41 | 19 |
| ft-v3-win256 | 4.65 ± 0.10 | 4.83 | 4.73 | 4.79 | 4.32 | 27 |
| ft-m1 | 4.60 ± 0.09 | 4.80 | 4.73 | 4.71 | 4.25 | 25 |
| ft-m2 | 4.55 ± 0.09 | 4.73 | 4.66 | 4.63 | 4.23 | 18 |
| v3-win256 | 4.32 ± 0.09 | 4.55 | 4.47 | 4.27 | 4.00 | 30 |
| v4-mix-tags | 4.31 ± 0.09 | 4.50 | 4.41 | 4.48 | 3.99 | 28 |
| v4-mix-shared | 4.23 ± 0.09 | 4.38 | 4.29 | 4.47 | 3.95 | 35 |
