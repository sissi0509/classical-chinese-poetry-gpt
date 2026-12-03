# Judge round 7 (data v5, 12-02): prose or more poems, at the same data size

Question: does prose help poems when the **amount** of training data is held fixed? Until now the prose was added on top of the poems (v3), so it competed with the poems for training steps. Here the extra data is the same size; only its kind changes.

| model | training data (characters) | answers |
|---|---|---|
| v1-60k | v1 poems (Tang + Song regulated verse), 8.4M | nothing added (baseline) |
| **v5-60k** | v1 poems 8.4M + **10.9M classical prose** = 19.3M | prose instead of more poems |
| v2-60k | v1 poems + later poems (Jin, Yuan, Ming, Qing dynasties) = 19.3M | more poems |

All three: 6 layers × 384, window 128, 60,000 steps, learning rate 3e-4, one seed each. v5 keeps the `<POEM>` / `<PROSE>` tags and pure windows of v3; prose is sampled in proportion to its size (43.4% poem windows).

**Free poems:** 100 per group from each model's batched 500-poem set (seed 7) + 100 random real poems (not curated); 400 poems in 8 blind files of 50, one fresh judge per file, rubric `judge/PROMPT.md`.
**藏头诗 (acrostic poems: the first characters of the lines spell a given 4-character "head"), judged by head:** the same 50 heads × 3 seeds (A 2000, B 3000, C 4000) = 150 groups; each group shows the 3 models' poems for one head together (shuffled), scored and ranked 1–3; 10 groups per judge, 15 fresh judges. Rubric `judge/PROMPT.md` + `judge/PROMPT_GROUPED.md` (groups of 3 instead of 8).
**Checks:** shift check (each reason shares more words with its own poem than with its neighbours): 0 flagged in 850 scores. Judges recognised 1 poem, a real one; no model poem was recognised. No position bias: average rank by position in the group 1.97 / 2.07 / 1.96.

Build / score: `python -m judge.round5 7` · `python -m judge.round5 taste 7` · `python -m judge.acrostic_rounds build 7` / `code 7` · `python -m judge.acrostic_grouped build 7` / `taste 7`.

## One table

| model | fair loss, v1 val ↓ | rhyme | tones | repeat ≥3 ↓ | **free taste** (100) | nonsense (of 100) | **藏头诗 average rank** (1 = best of 3) | 藏头诗 taste | 藏头诗 nonsense (of 150) |
|---|---|---|---|---|---|---|---|---|---|
| real poems | | 88% | 74% | 3% | **7.01 ± 0.10** | 0 | | | |
| **v2-60k** (more poems) | **3.833** | 82% | | 10% | **4.72 ± 0.12** | 15 | **1.65 ± 0.06** | **5.11 ± 0.08** | **5** |
| v1-60k (nothing added) | 3.911 | 82.2% | 75.0% | 8.8% | **4.71 ± 0.11** | **11** | 2.06 ± 0.06 | 4.68 ± 0.08 | 19 |
| v5-60k (prose instead) | 3.963 | 79.4% | 76.2% | 12.0% | 4.09 ± 0.11 | 28 | 2.29 ± 0.07 | 4.35 ± 0.09 | 32 |

Fair loss = every v1 val poem scored from its first character (lower = better). Form = 500 poems per model. v2-60k's form numbers are from round 5 (tones not in that table).

Head to head (same head, same judge; ties = ½): **v2-60k above v1-60k for 65% of heads**, v2-60k above v5-60k 69%, **v5-60k above v1-60k only 41%**.

Free taste per criterion:

| group | sense | coherence | imagery | feeling |
|---|---|---|---|---|
| real | 7.74 | 7.50 | 6.43 | 6.36 |
| v2-60k | 5.00 | 4.78 | 4.70 | 4.45 |
| v1-60k | 5.02 | 4.76 | 4.72 | 4.39 |
| v5-60k | 4.26 | 4.16 | 4.23 | 3.80 |

## What it means

- **Prose instead of more poems hurts, even at the same data size.** v5-60k is last on fair loss, free taste (−0.62 vs v1-60k, about 4 standard errors of the difference) and 藏头诗 (ranked below v1-60k for 59% of heads). Nonsense (sense ≤ 3) more than doubles: 28 vs 11 of 100. Sense was the thing prose was supposed to improve; again it got worse.
- **Prose is worse than nothing, not just worse than more poems.** v5-60k saw the v1 poems about 10 times, v1-60k about 23 times. The prose did not make up for the missing poem passes.
- **More poems help in the 藏头诗 test but not in free taste.** v2-60k and v1-60k tie on free poems (4.72 vs 4.71), but side by side v2-60k wins the 藏头诗 clearly (rank 1.65 vs 2.06, 65% of heads, nonsense 5 vs 19). The harder task, writing around forced head characters, shows the benefit of a bigger poem vocabulary that free poems hide.
- **The training-time val misled:** v5-60k's training val (random windows, 3.958) was lower than v1-60k's (3.976): v1-60k memorises its few poems early (train/val gap 0.63, best at step 42,750), and the prose stops that (gap 0.31). But the fair loss and both taste tests put v5 last. Less overfitting did not mean better poems.
- **Form is a tie** (rhyme, tones, repeats within the batch spread), as in every round so far.

**Doesn't prove:** that prose can never help. One ratio, one model size (19M parameters), one seed per run; the tags and pure windows of v3 were kept, and round 6 showed a poem-only fine-tune lifts prose models by about +0.3 (not tried on v5 here).

## Follow-up: is v1-60k copying? No (`python -m judge.copies`)

Why do v1-60k and v2-60k tie on free poems while v2-60k wins the 藏头诗? One guess was that v1-60k (overfitting early) strings together memorised training text, which reads fine in free poems but breaks around forced head characters. Checked against the v1 train poems (all three models trained on them):

| | free: copied lines | free: seen 4-character phrases | 藏头诗: copied lines | 藏头诗: seen 4-character phrases |
|---|---|---|---|---|
| real val poems (500, never trained on) | 54 / 3,112 (1.7%) | 8.2% | | |
| v1-60k | 4 / 3,170 (0.1%) | 4.4% | 0 / 600 | 3.8% |
| v5-60k | 0 / 2,942 (0.0%) | 2.7% | 0 / 600 | 3.0% |
| v2-60k | 3 / 3,212 (0.1%) | 4.1% | 0 / 600 | 3.7% |

- **The guess is wrong:** v1-60k copies no more than v2-60k, whole lines or phrases. Its overfitting is not word-for-word memorising; real poets reuse stock lines and phrases more than any model.
- So the free-vs-藏头诗 difference is more likely the test: side-by-side ranking of paired poems (same head, same seed, same judge) cancels most of the poem-to-poem noise that the separately scored free poems carry. v2-60k's broader training may also give it more ways to continue after an odd head character, which a copy count cannot show.
- v5-60k uses the fewest phrases from the poems (2.7%): its language drifts furthest from the poems, matching its high nonsense count.
