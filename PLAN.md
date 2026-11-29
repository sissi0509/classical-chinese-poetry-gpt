# Plan: v1 (unconditional regulated verse: 唐诗 + 宋诗)

Each task is a small slice I can check in about 2 minutes. Each one is test-first: write the failing test, then the code, then all tests green locally and in CI. One PR per task. Claude writes the code and I review it with the checklist.

## T1 · Data
Download the 唐诗 **and 宋诗** (mixed, no era tags: decided 11-28), convert traditional → simplified characters (OpenCC), and keep only regular poems: every line has 5 or 7 characters, and there are 4 lines (绝句) or 8 lines (律诗). Write one poem per line to `data/tang.txt` and print the counts. Also set up the project: venv, `requirements.txt`, pytest, GitHub Actions CI.
- **Dedup + quality flag (measured 11-28):** 唐诗三百首 has 320 poems and 千家诗 has 226 (141 唐, 82 宋, 2 明). They share **31**: 16 exact matches + 15 near-duplicates (variant characters like 牀/床 in 静夜思, or edition differences like 「君家在何處」 vs 「君家何處住」). That leaves ~515 unique curated poems. The curated poems are also **already inside** 全唐诗/宋诗, so don't add them as extra copies. Instead, match each one to the full set and set `curated=True` (→ higher sampling weight in v1.5). Matching = normalize (simplified, strip punctuation, unify variant characters), then exact match, then fuzzy match (similarity > 0.8). Run the same dedup inside the full set too (the same poem can be listed under two poets).
- **Tests:** a known poem (静夜思) survives cleaning unchanged · the 牀/床 version of 静夜思 matches the curated copy · no poem appears twice in `data/` · an irregular poem is dropped · no empty lines
- **Review:** How many poems survive the filter, what share are 唐 vs 宋, and 五言 vs 七言? Do 3 random poems look right?
- **Open question:** simplified or traditional? (Default: simplified.)
- **Data size (from the dataset README):** 55k 唐诗 + 260k 宋诗 (same 绝句/律诗 forms), 21k 宋词. Tiny Shakespeare is 1.1M characters; this set is many times that. 宋词 is the smallest and hardest (irregular line lengths per 词牌), so it waits.
- **Why no era tag:** I just want good classical poems, not "Tang vs. Song". Trade-off: 宋诗 is ~5× bigger, so the style will lean Song. If I later want a Tang flavor, add a `<唐>`/`<宋>` tag then (or rebalance).

## T2 · Tokenizer
Character-level encode/decode, plus special tokens for poem start and end. Report the vocabulary size and how many characters appear only once.
- **Tests:** `decode(encode(x)) == x` · unknown characters are handled
- **Review:** How big is the vocab compared with Shakespeare's 65? What should happen to very rare characters?

## T3 · Model + training
Move the transformer from my build-gpt notebook into `model.py` and `train.py`. Train on the Mac (`mps`) and save a checkpoint plus the loss curve. **Write my prediction first:** what val loss, and what will the samples look like?
- **Tests:** a forward pass gives the right output shape · loss at step 0 ≈ ln(vocab size)
- **Review:** Train vs. val loss: is it overfitting? How long did training take?

## T4 · Form checker
`check(poem)` scores line length, line count, and rhyme (the last characters of the even lines share a rhyme group, using a 平水韵 table).
- **Tests:** real poems from the dataset pass · hand-made broken poems fail on the right rule
- **Review:** Do real Tang poems pass at close to 100%? If not, why (dialect rhyme, rhyme changes over time)?

## T5 · Samples + results
Generate 200 poems, score them with the checker, and write the results into the README (form %, my favorite and worst samples, prediction vs. reality).
- **Review:** What did the model learn first: line length, line count, or rhyme?

## v1.5 · Learn from the best (decided 11-28)
Pretrain on everything (form + language), then **fine-tune on the best poems** (taste). This is the same pattern big LLMs follow: pretrain on the whole web, then fine-tune on curated data. The best set alone (~500 poems ≈ 30k characters) is far too small for training from scratch, since the model would just memorize it.
- **Curated, in the dataset already:** 唐诗三百首 (`蒙学/tangshisanbaishou.json`), 千家诗 (`蒙学/qianjiashi.json`, Tang + Song 诗 mixed, like v1). 宋词三百首 for later.
- **Famous ≠ good:** the dataset's `rank/` folder has search-engine hit counts per poem. That measures fame, so treat it as a middle tier, not "best".
- **Good but not famous:** an LLM judge (e.g. DeepSeek) scores a sample of poems on a rubric. Watch the bias: a judge may favor poems it has memorized, so test whether it scores famous poems higher just because it recognizes them.
- Hold out ~50 of the curated poems as a quality reference for evals.
- **Two ways to use the best poems, then compare (her idea: weights):**
  - **A · Two stages:** pretrain on everything, then fine-tune on the best.
  - **B · Weighted mix:** one training run where each poem is sampled with a weight (e.g. curated ×5, the rest ×1; later maybe a small boost from the fame rank, like log of hits). GPT-3 did this: high-quality sources like Wikipedia were seen several times per epoch, web text less than once. It needs poem-level sampling instead of the notebook's random text offsets.
  - Too high a weight → memorization. Check by searching samples for copied lines.
  - Same eval for A and B: form checker + my blind preference + the copy check.
- **Review:** Do fine-tuned samples read better than v1's (my blind judgment + the form checker)? Did it start copying lines from the 300 (memorization check)?

## After v1
v2 title conditioning + 藏头诗 → v3 poet tags + LLM keyword front end → KV cache → Qwen LoRA comparison → DPO with a code-checked reward. Karpathy's "State of GPT" before the DPO/RL stage, "Reproduce GPT-2" before moving to GPUs.
