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

## Open question
- Fame bias: a judge may score a poem high because it *recognises* it (J005), not because of the text. Fix: add 50 good but little-known poems, and/or have the judge say when it recognises a poem.
