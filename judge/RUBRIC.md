# Taste judge · rubric (DRAFT v0, 11-30, for discussion)

Form (shape, rhyme, 平仄, repeats) is already scored by `checker.py`, so the judge scores **only what the checker can't**.
Her rule (11-30): **sense comes first** — a poem that doesn't make sense can't be good, however pretty its words.

## Criteria (each 1–10)
| # | Criterion | Question | 1–3 | 4–6 | 7–8 | 9–10 |
|---|---|---|---|---|---|---|
| 1 | **通顺 Sense** (gate) | Is every line real, readable classical Chinese? Real words, working grammar, no invented phrases? | several lines are word salad | 1–2 lines don't parse or a phrase is made up | all lines read; a word or two feel forced | every line is natural and exact |
| 2 | **连贯 Coherence** | Do the lines belong to one poem: one scene or topic, couplets that connect, an ending that lands? | lines are unrelated | a topic, but lines drift or jump | clear progression, small jumps | each couplet builds on the last; the ending turns or closes |
| 3 | **意象 Imagery** | Are the images concrete and fresh, and do they fit together? | none, or clashing | generic stock images stacked (山 水 月 风) | concrete, they fit the scene | vivid, surprising, exactly chosen |
| 4 | **情感 Feeling** | Does a clear feeling or point come through (意境)? | none | vague or only stated ("愁") | felt through the images | moving; image and feeling merge |

**Overall** = the average of the 4, **except** sense ≤ 3 → overall = sense (nonsense caps everything).

## Output format (one JSON line per poem)
Reason **before** the scores, so the judge thinks first (this helps small models like Qwen):
```json
{"id": "J001", "reason": "one or two sentences", "sense": 4, "coherence": 3, "imagery": 3, "feeling": 3}
```

## Test set (`python -m judge.make_testset`)
200 poems, shuffled, source hidden in `blind.txt` (answer key: `testset.jsonl`): 50 curated (唐诗三百首/千家诗, train split) · 50 random train poems · 50 long20k · 50 docmask-20k.
**The rubric passes if:** curated ≥ random real > model poems on average, and model poems score lowest on sense.

## Pilot: J001–J008, scored blind by Claude, sources checked afterwards
| id | sense | coherence | imagery | feeling | overall | source | note |
|---|---|---|---|---|---|---|---|
| J001 | 4 | 3 | 3 | 3 | 3.3 | long20k | 局面常须课事枢 / 更欲向前容鬓白 don't parse |
| J002 | 6 | 5 | 6 | 5 | 5.5 | long20k | first half fine; 关东拥物气 odd; 飞 rhymes twice |
| J003 | 9 | 9 | 5 | 7 | 7.5 | random | clear satire of a fortune-teller, plain images |
| J004 | 9 | 8 | 7 | 5 | 7.3 | curated | polished court poem, formulaic praise |
| J005 | 10 | 9 | 8 | 9 | 9.0 | curated | ⚠️ recognised (宋之问《题大庾岭北驿》): possible fame bias |
| J006 | 7 | 6 | 7 | 6 | 6.5 | random | mostly fine; 沙翮衔鱼 strained |
| J007 | 9 | 8 | 8 | 7 | 8.0 | random | quiet night scene, image-led |
| J008 | 9 | 8 | 6 | 6 | 7.3 | random | coherent, conventional 隐逸 theme |

First read: both model poems score lowest, and on **sense** as she predicted. Curated vs random isn't separated yet (one good random poem, J007), and recognising a famous poem is a real risk.

## Decisions (11-30)
- **Sense is a hard gate** (her call): sense ≤ 3 → overall = sense.
- **No separate freshness criterion:** "fresh" is already part of imagery, and fewer criteria make a judge more consistent (especially a small one like Qwen). Repetition and copying are measured in code instead: the checker's repeat count, plus a copy check (lines that appear word-for-word in the train set).

- **Fame bias, both fixes (her call):** a 5th group of 50 little-known poems by master poets (not curated; ≤3 per poet so 陆游 doesn't flood it), and a `"recognised"` flag in the judge's answer. The prompt the judge sees is `judge/PROMPT.md` (the same file Qwen will get).

## Results: Claude as judge, 250 poems (11-30)
5 fresh Claude helpers, 50 poems each, saw only `PROMPT.md` + their blind batch (`judge/scores_claude/`). `python -m judge.analyze judge/scores_claude`:

| source | n | sense | coherence | imagery | feeling | **overall** | recognised |
|---|---|---|---|---|---|---|---|
| curated (famous) | 50 | 9.5 | 9.1 | 8.0 | 8.2 | **8.69** | 74% |
| master (little-known) | 50 | 8.5 | 7.9 | 6.8 | 6.9 | **7.53** | 12% |
| random real | 50 | 7.6 | 7.3 | 6.1 | 6.2 | **6.83** | 2% |
| long20k | 50 | 4.0 | 3.9 | 4.1 | 3.6 | **3.83** | 0% |
| docmask-20k | 50 | 4.1 | 4.0 | 4.0 | 3.6 | **3.91** | 0% |

- **The rubric passes:** curated > master > random real > model poems, and the order holds on every criterion.
- **Real vs model is a big gap** (6.8+ vs 3.9). 36 of 100 model poems hit the sense gate (≤ 3); none score above 6.75. Lowest real poem: 3.75.
- **long20k vs docmask: a tie** (3.83 vs 3.91), the same as in the form scores.
- **Fame bias is real.** Inside the curated group, recognised poems score 9.13 (n=37) and unrecognised ones 7.42 (n=13), about the same as unrecognised master poems (7.35). So most of curated's lead over master comes from recognition. Caveat: famous poems may also simply be better; this test can't fully separate the two.
- **Why it doesn't hurt the main job:** model poems are never recognised (0%), so their scores are text-only. The bias only inflates the famous-poem reference, so never use "matches 唐诗三百首" as the bar; use **unrecognised real poems (~7.4)** as the ceiling and random real (6.8) as "as good as a typical real poem".
- Next: run Qwen on the same 250 with the same `PROMPT.md`, compare rankings (Spearman) with these scores.
