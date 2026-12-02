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

First read: both model poems score lowest, and on **sense**, as I predicted. Curated vs random isn't separated yet (one good random poem, J007), and recognising a famous poem is a real risk.

## Decisions (11-30)
- **Sense is a hard gate:** sense ≤ 3 → overall = sense.
- **No separate freshness criterion:** "fresh" is already part of imagery, and fewer criteria make a judge more consistent (especially a small one like Qwen). Repetition and copying are measured in code instead: the checker's repeat count, plus a copy check (lines that appear word-for-word in the train set).

- **Fame bias, both fixes:** a 5th group of 50 little-known poems by master poets (not curated; ≤3 per poet so 陆游 doesn't flood it), and a `"recognised"` flag in the judge's answer. The prompt the judge sees is `judge/PROMPT.md` (the same file Qwen will get).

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

## Results: Qwen2.5-7B-Instruct as judge (12-01, job 12275724 on the main account, V100 32 GB)
Same 250 blind poems, same `PROMPT.md`, greedy decoding, one poem per request. 250/250 answers parsed. Engine: **transformers** (vLLM failed, see below); ~6 min including loading. `python -m judge.analyze judge/scores_qwen7b judge/scores_claude`:

| source | sense | coherence | imagery | feeling | **overall** (Qwen) | overall (Claude) |
|---|---|---|---|---|---|---|
| curated | 9.4 | 8.6 | 7.9 | 8.1 | **8.50** | 8.69 |
| master | 8.7 | 7.9 | 7.0 | 7.2 | **7.70** | 7.53 |
| random | 8.5 | 7.5 | 6.6 | 6.9 | **7.39** | 6.83 |
| long20k | 7.8 | 6.2 | 6.0 | 5.9 | **6.48** | 3.83 |
| docmask-20k | 8.1 | 6.8 | 6.1 | 6.3 | **6.83** | 3.91 |

- **Same order, much weaker.** Rank agreement with Claude (Spearman) 0.60 overall (sense 0.52), 0.51 inside real poems.
- **Qwen 7B can't spot nonsense:** model poems get sense 7.8–8.1 (Claude: 4.0) and **0** hit the sense gate (Claude: 36). Example: 注此此功无异策，会看他道有褒标 → Claude sense 3, Qwen 8 ("clear structure and theme").
- **Real vs model:** a random real poem beats a random model poem 70% of the time with Qwen, 98% with Claude.
- Qwen never says it recognises a poem (0%), even 唐诗三百首 → its `recognised` flag is useless.
- **Verdict: not good enough as the judge yet.** Next tries, cheapest first: (1) few-shot: add 3 scored examples to the prompt, incl. a nonsense line scored 2–3; (2) **pairwise** "which poem is better, A or B?" (small models compare better than they score, and DPO needs pairs anyway); (3) a bigger model (Qwen2.5-14B/32B on an A100/H200).
- **vLLM failure, root cause:** `pip install vllm` gave vLLM 0.34 built on torch 2.14 **cu130** (CUDA 13), but the V100 nodes' NVIDIA driver is 545 (CUDA 12.3): "driver too old". Fix later: a vLLM wheel built for CUDA 12, or a node with a newer driver (check A100/H200). The transformers fallback worked fine.

## Results: Qwen2.5-14B-Instruct as judge (12-01, job 12297358 on the second account, 8 min)
Same 250 blind poems, same `PROMPT.md`, greedy decoding, 250/250 parsed (`judge/scores_qwen14b`).

| source | sense | coherence | imagery | feeling | **overall** (14B) | 7B | Claude |
|---|---|---|---|---|---|---|---|
| curated | 7.0 | 4.3 | 5.1 | 5.6 | **5.51** | 8.50 | 8.69 |
| master | 6.1 | 3.8 | 4.6 | 4.9 | **4.84** | 7.70 | 7.53 |
| random | 5.5 | 3.3 | 4.1 | 4.1 | **4.25** | 7.39 | 6.83 |
| long20k | 4.5 | 3.3 | 3.7 | 3.5 | **3.77** | 6.48 | 3.83 |
| docmask-20k | 4.4 | 2.9 | 3.2 | 3.1 | **3.41** | 6.83 | 3.91 |

| | Claude | Qwen 7B | **Qwen 14B** |
|---|---|---|---|
| rank agreement with Claude (Spearman, 250 poems) | 1 | 0.60 | **0.74** |
| … inside real poems only | 1 | 0.51 | 0.43 |
| a random real poem beats a model poem | 96% | 67% | 72% |
| model poems hitting the sense gate (sense ≤ 3) | 36 | 0 | 2 |
| recognises famous poems | 74% | 0% | 6% |

- **Better than 7B, still not a replacement.** 14B keeps the right order of the five groups and agrees with Claude more (0.74), but it is **harsh on everything**: real poems lose 2–3 points (random real 4.25), coherence is low for all groups (3–4). So it pushes real and model poems together instead of telling them apart: a random real poem wins only 72% of the time (Claude 96%).
- It no longer calls word salad fluent (model sense 4.4, near Claude's 4.1), but it rarely gives the very low sense scores that separate nonsense (2 gate hits vs 36).
- **It ranks the two models the other way:** long20k 3.77 > docmask 3.41, while Claude has them tied (3.83 vs 3.91). Model-vs-model gaps this small are exactly where a weaker judge's noise decides.
- **Verdict:** Claude stays the judge. 14B is useful as a second opinion on big differences (real vs model, data v1 vs v2), not on small ones. The 32B job is still waiting for a free node.

## Results: DeepSeek as judge (12-01, by hand in the DeepSeek chat, default mode)
Same 250 blind poems and `PROMPT.md`, 5 batches of 50, a new chat per batch (`judge/deepseek/`, answers in `judge/scores_deepseek`).

**Alignment check (new):** every answer's reason quotes phrases from a poem, so I checked that the quotes come from *that* poem. In the first batch 3, from J105 on, every answer described the *next* poem (21 of 24 checkable reasons): DeepSeek had slipped one line in a long list, so the scores sat on the wrong poems (agreement with Claude dropped to 0.67). That batch is kept in `judge/scores_deepseek_bad/` and was redone as two halves of 25 in new chats; the redo and all other batches match their own poems (≥ 97%). **Lesson: check alignment for any judge that answers a long list in one reply.**

| source | sense | coherence | imagery | feeling | **overall** (DeepSeek) | Claude |
|---|---|---|---|---|---|---|
| curated | 9.1 | 9.0 | 8.4 | 8.4 | **8.72** | 8.69 |
| master | 7.6 | 7.6 | 6.9 | 6.6 | **7.18** | 7.53 |
| random | 7.0 | 7.0 | 6.1 | 6.0 | **6.50** | 6.83 |
| long20k | 4.4 | 4.2 | 4.4 | 4.0 | **4.22** | 3.83 |
| docmask-20k | 4.6 | 4.4 | 4.4 | 3.8 | **4.28** | 3.91 |

| | Qwen 7B | Qwen 14B | **DeepSeek** | Claude |
|---|---|---|---|---|
| rank agreement with Claude (Spearman, 250 poems) | 0.60 | 0.74 | **0.91** | 1 |
| … inside real poems only | 0.51 | 0.43 | **0.77** | 1 |
| a random real poem beats a model poem | 67% | 72% | **87%** | 96% |
| model poems hitting the sense gate (sense ≤ 3) | 0 | 2 | **16** | 36 |

- **DeepSeek is the best second judge by far:** group averages within 0.4 of Claude's, the same order, and it separates real from model poems. Two very different models (Claude, and a Chinese-trained DeepSeek) agreeing at 0.91 is the strongest evidence so far that the taste score measures the poems, not one model's preferences.
- **A little softer on nonsense:** half as many sense-gate hits as Claude (16 vs 36), so model poems score ~0.4 higher.
- **Fame bias, stronger:** real poems it says it recognises score 8.72, the others 6.72 (Claude 9.09 vs 7.37). It "recognised" 47 of 50 anthology poems.
- **Verdict:** Claude stays the main judge (it separates best), DeepSeek is the cross-check: if a result holds with both, it's real.

