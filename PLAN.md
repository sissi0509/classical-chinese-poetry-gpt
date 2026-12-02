# Plan: v1 (unconditional regulated verse: 唐诗 + 宋诗)

Each task is a small slice I can check in about 2 minutes. Each one is test-first: write the failing test, then the code, then all tests green locally and in CI. One PR per task. Claude writes the code and I review it with the checklist.

## T1 · Data (pipeline agreed 11-28)
Five steps, each a small script with its own tests, each writing a JSONL file to `data/` so I can inspect the result between steps:

1. **Slim:** read `poet.tang.*` + `poet.song.*`, keep only `title`, `author`, `dynasty`, `lines` (`author` is kept for the poet tag in v3 and for spotting the same poem listed under two poets). Drop `id` and everything else. → `01_slim.jsonl`
2. **Simplify:** traditional → simplified with OpenCC (a plain library, no LLM). It goes before dedup so variant versions (牀/床) look the same. → `02_simplified.jsonl`
3. **Clean + filter form** (rules from real examples, 11-28):
   - *Clean:* remove **variant-reading notes** `（一作「東風細雨」）`, both bracket and content (keep the main text) · `[爽]` = a character the editors filled in: keep the character, drop the brackets · drop poems with **missing-character marks** `□` / `○` or stray digits · strip quote and title marks `「」『』《》`.
   - *Split into lines* at `，。！？；：、`.
   - *Form filter:* keep the poem only if **every line has the same length, 5 or 7, and there are 4 or 8 lines** (绝句 / 律诗). This drops 2-line fragments, 6/12/16-line poems (排律, 古体), and mixed line lengths.
   - Count "Chinese character" as all CJK blocks, not just the basic one (rare characters like 䍦 live in Extension A).
   - A rough pass on the raw data keeps ~67% of 唐诗 and ~75% of 宋诗 (≈ 230k poems); the real script will report exact numbers and print 5 examples of each drop reason.
   → `03_regular.jsonl`
4. **Dedup:**
   - *Exact:* same text after cleaning → keep one (hash lookup, instant).
   - *Near (≥ 80% similar):* comparing every pair (~10¹⁰) is too slow, so only compare **candidate pairs: poems that share at least one identical line** (build an index line → poems). Skip lines that appear in very many poems (stock phrases) so groups stay small. Then similarity = `difflib` ratio on the full text; ≥ 0.8 = duplicate, keep one.
   - Print 20 removed pairs around 0.75–0.9 to check the threshold by eye.
   → `04_dedup.jsonl`
5. ~~**Tag:**~~ *Changed 11-28 (her idea): merge the anthologies into step 1 instead, as `curated: true` rows, and let dedup carry the flag. This also adds curated poems the main set lacks (杜牧《清明》 is only in 千家诗). Old plan:* match 唐诗三百首 (`全唐诗/唐诗三百首.json`) + 千家诗 (`蒙学/qianjiashi.json`) against the deduped set with **the same matcher as step 4** (simplify → clean → exact, then near) and set `curated: true`. Report how many of the ~515 were found. → `data/poems.jsonl` (final)

Also: venv, `requirements.txt` (opencc), pytest, GitHub Actions CI.
- **Tests:** 静夜思 survives all steps unchanged · 牀/床 versions of 静夜思 become one poem · 乾坤 stays 乾坤 after simplifying · an irregular poem is dropped · a near-duplicate pair is merged, two different poems sharing one line are not · no poem appears twice in the final file
- **Review:** counts after each step (how much does each step remove?) · 唐 vs 宋 share · 五言 vs 七言 share · do the removed near-duplicate pairs really look like the same poem? · how many curated poems were found?
- **Data size (from the dataset README):** 57.6k 唐诗 + 254k 宋诗 raw (counted: 3.07M + 13.15M characters). 宋词 (21k) is downloaded but waits.
- **Why no era tag:** I just want good classical poems, not "Tang vs. Song". Trade-off: 宋诗 is ~4× bigger, so the style will lean Song. If I later want a Tang flavor, add a `<唐>`/`<宋>` tag then (or rebalance).

## T2 · Tokenizer
Character-level encode/decode, plus special tokens for poem start and end. Report the vocabulary size and how many characters appear only once.
- **Tests:** `decode(encode(x)) == x` · unknown characters are handled
- **Review:** How big is the vocab compared with Shakespeare's 65? What should happen to very rare characters?

## T3 · Model + training (planned 11-28)
Same structure as *Let's build GPT* (token + position embeddings → N × [LayerNorm → multi-head attention → residual, LayerNorm → MLP → residual] → LayerNorm → linear to vocab), refined with nanoGPT's choices. Files: `model.py`, `train.py`.

**What changes vs. the video (each one comes with a test that proves it):**
1. **Multi-head as one tensor (nanoGPT).** The video keeps a list of `Head` modules and `torch.cat`s their outputs. nanoGPT uses one `Linear(n_embd, 3·n_embd)` for q, k, v of all heads, reshapes `(B, T, C) → (B, n_head, T, head_size)`, so heads become a batch dimension: one matmul for all heads. Then it reshapes back, which *is* the concatenation. **Test:** copy the weights into a video-style per-head version and check the outputs are equal. Same math, just faster.
2. **`F.scaled_dot_product_attention(is_causal=True)`** instead of a manual mask + softmax (fused kernel). **Test:** equal to the manual version.
3. **Weight tying** (`lm_head.weight = wte.weight`), as a flag. With 9,813 characters, each of these matrices is 9,813 × 384 ≈ 3.8M parameters, so tying saves ~20% of the model. **Test:** parameter count drops by exactly vocab × n_embd.
4. nanoGPT init (normal, std 0.02).

**Training (`train.py`):**
- Split **by poem, stratified, 80/10/10** (her idea, 11-28): each group of (dynasty, 五/七言, 4/8 lines, curated) is split 80/10/10 on its own, so train, val and test have the same mix. The test set is saved to `data/split/test.jsonl` and used only once, for the final evaluation.
- Batches: random windows from the concatenated train text, like the video (baseline).
- Starting config: block_size 128 (an 8-line 七律 is 64 characters), batch 64, 6 layers, 6 heads, n_embd 384, dropout 0.2, AdamW lr 3e-4, `mps`. Time the first 100 steps, then choose max_iters.
- Saves `checkpoints/` + a loss curve, and prints 10 sample poems at the end.
- **Write my prediction first:** val loss at step 0 should be ≈ ln(9,813) = 9.19. What will it end at, and what will the samples look like?
- **Tests:** output shapes · loss at step 0 ≈ 9.19 · the multi-head equivalence test · the tying parameter-count test · train/val share no poem
- **Review:** train vs val loss (overfitting?) · time per step · do samples have 5/7-character lines and ，。 in the right places?

**Experiments after the baseline** (same seed, same steps, compare val loss + the T4 form checker):
- **Weight tying:** on vs off.
- **Curated weighting (my idea, v1.5):** sample poems, with curated ×5, vs plain random windows.

## T4 · Form checker (plan approved 11-30; built 11-30: `checker.py`, `preprocess/pingshui.py`, 14 tests)
Goal: a score for every poem, so models can be compared without anyone judging taste. Real **train** poems are the yardstick: a model is "good at form" when its pass rates get close to the pass rates of real val poems (not 100%: some poems in our data are 古体, which don't follow the tone rules).

**Data: the 平水韵 table** (`preprocess/pingshui.py` → `data/pingshui.json`)
- Source: Wikisource 《平水韻》 (public domain; page text CC BY-SA 4.0, credited in SOURCE.md). One page, 106 rhyme groups under 5 headings: 上平聲, 下平聲 (= 平), 上聲, 去聲, 入聲 (= 仄). Each group = a paragraph of characters.
- Save the raw page to `data/raw/` (gitignored), parse it into `{character: [rhyme groups]}`, e.g. 东 → ["上平一东"]. Tone comes from the heading: 平 or 仄.
- A character listed in several groups is 多音字 (two readings, e.g. 看 平/仄) → it can match either.
- The table is traditional; convert with OpenCC t2s like T1. Converting can merge two characters into one (發/髮 → 发); the merged character simply keeps all groups of both.
- Characters not in the table: "unknown", skipped by the tone checks and counted.

**`checker.py`: `check(poem_text)` → one result per rule** (pass/fail + the reason)
1. **shape:** 4 or 8 lines, all 5 or all 7 characters, "，。" alternating (the rule we already use in samples).
2. **rhyme:** the last characters of lines 2, 4, 6, 8 share at least one 平声 rhyme group. Strict 平水韵 (no 邻韵 neighbour groups) to start. Line 1 rhyming is optional and only reported.
3. **tones (平仄)**, the classic simplified rules "一三五不论，二四六分明":
   - inside a line: characters 2 and 4 differ (and 4 and 6 differ in 七言);
   - **对:** in each couplet, line 2's 2nd character is the opposite of line 1's;
   - **粘:** each new couplet's first line has the same 2nd-character tone as the line before it.
   - Score = share of these checks that pass; "tones pass" = all pass.
4. **repeats:** the most often used character and its count (a number to compare, not pass/fail; real poems repeat too, e.g. 叠字).

Not in v1 (keep in mind): 孤平, 三平尾, 拗救 (allowed exceptions), 邻韵. Add only if the real-poem pass rate shows they matter.

**Tests first** (`tests/test_checker.py`)
- Table: 东 is 平 in 一东; a 入声 character is 仄; a 多音字 has both.
- Real regulated poems pass all rules: 杜甫《春望》 (五律, rhyme 深/心/金/簪), 王之涣《登鹳雀楼》 (五绝).
- Same poems, broken on purpose, fail on the right rule: swap a rhyme character → rhyme fails; swap a 2nd character's tone → 对 or 粘 fails; drop a character → shape fails.
- 《静夜思》 (古绝) passes shape but fails tones (it isn't regulated).

**Built 11-30.** Table: 106 groups, 10,876 characters (simplified + traditional originals) + 61 variants + 15 added by hand. Whole train set (180,926 poems) scored in 8 s:

| train poems | poems | shape | rhyme | tones (all pass) | avg tone score | repeat ≥3 |
|---|---|---|---|---|---|---|
| **all** | 180,926 | 100% | **89.0%** | **73.6%** | **0.954** | 3.3% |
| Tang 五绝 | 3,200 | 100% | 75.0% | 52.8% | 0.876 | 2.7% |
| Tang 五律 | 11,480 | 100% | 89.5% | 62.2% | 0.942 | 2.5% |
| Tang 七绝 | 8,472 | 100% | 94.1% | 81.0% | 0.970 | 2.9% |
| Tang 七律 | 6,560 | 100% | 93.0% | 78.2% | 0.979 | 4.0% |
| Song 五绝 | 10,296 | 100% | 67.6% | 50.7% | 0.854 | 2.8% |
| Song 五律 | 36,211 | 100% | 84.9% | 59.9% | 0.921 | 2.5% |
| Song 七绝 | 57,131 | 100% | 93.1% | 85.1% | 0.977 | 3.0% |
| Song 七律 | 47,576 | 100% | 91.1% | 77.6% | 0.975 | 4.5% |

- Read 12 failing Tang 七绝 by hand: the failures are real, not checker bugs. Rhyme fails = 仄韵 poems (已/起, 路/步: allowed in 古体, not 近体) or 邻韵 borrowing (聪 东 / 峰 冬). Tone fails = real broken rules (拗句, 失粘).
- 五言 pass less often: many 五言 in the data are 古体 (no tone rules). 七言 are mostly 近体.
- **Yardstick for T5:** a model that imitates the train set perfectly should land near rhyme 89%, tones 74%, tone score 0.95.

**Review (original question):** What share of real val poems pass each rule? Tang vs Song, 五言 vs 七言? If a rule fails often on real poems, is it the checker (missing 多音字, conversion errors) or the poems (古体)?

## T5 · Samples + results (plan 11-30)
- **Real poems first (her idea, 11-30): the train set is the yardstick**, since that's what the models learned to imitate. The checker is only table lookups (no model), so score **all 180,926 train poems**: exact, no sampling noise. Also split by Tang/Song × 五言/七言 × 绝句/律诗.
- **Then the models:** each model writes 500 poems as **5 batches of 100** (different seeds per batch, the same seeds across models). Report the mean of the 5 batches and their spread, so we can see how much a % moves by chance (her idea: several batches, then average).
- One table: shape % · rhyme % · tones % (all pass) · average tone score · repeats, per model + the train set. Rough guide: with 500 poems, differences under ~5 points are ties; the batch spread will show the real number.
- Then README results + favourite/worst samples (for the pinned repo and the LinkedIn post).
- **Review:** Which rule did the models learn best, and which worst? Does docmask's better loss show up in any rule?

**Results (11-30, `score_samples.py`, 5 batches × 100 per model, seeds 1001–1005, temperature 1.0, on the Mac in ~25 min).** Every rate is out of all poems (a wrong shape or an unknown rhyme character counts as a fail, so train rhyme is 88.1% here, not 89.0%). ± = spread between the 5 batches.

| | poems | shape | rhyme | tones (all pass) | avg tone score | repeat ≥3 | form mix (五绝 五律 七绝 七律) |
|---|---|---|---|---|---|---|---|
| **train (yardstick)** | 180,926 | 100% | **88.1%** | **73.6%** | **0.954** | **3.3%** | 7% 26% 36% 30% |
| long20k | 500 | 98.8 ± 1.1% | 81.6 ± 7.1% | 77.0 ± 3.7% | 0.973 ± 0.005 | 8.2 ± 4.0% | 5% 28% 37% 29% |
| pad-20k | 500 | 100.0 ± 0.0% | 82.2 ± 7.2% | 71.2 ± 2.9% | 0.960 ± 0.011 | 7.6 ± 4.0% | 8% 27% 39% 26% |
| docmask-20k | 500 | 99.6 ± 0.5% | 78.6 ± 3.0% | 74.4 ± 3.4% | 0.967 ± 0.009 | 11.6 ± 1.1% | 5% 33% 30% 32% |

- **Learned best: shape and 平仄.** Tones are at or above the train rate: the models copy the majority style (regulated 近体) a little more consistently than the real, mixed data.
- **Weaker: rhyme** (79–82% vs 88%). The failures are near misses: 3 of 4 rhyme characters agree and one drifts (风/茫/同/翁), or a neighbour group (庐 六鱼 / 厨 七虞 = 邻韵). The model has no rhyme table; it only knows which endings sound alike from co-occurrence.
- **Worst: repeats** (8–12% vs 3.3%). Typical small-model habit: 年年有几年, 草萋萋 twice.
- **Between models: a tie.** The batch spread (±3–7 points) is as large as the gaps. docmask's better loss (−0.026) does not show up in form. Loss measures how well a model predicts real poems; form is only a small part of that.
- Samples: `checkpoints/<run>/t5_samples.jsonl` (seed + poem).
- **Next (her plan, 11-30):** taste. LLM judge (tested first) → fine-tune on the best poems → DPO with the judge's pairs → maybe real RL later. True distillation (copying the teacher's probabilities) is not possible here: the API hides them, the vocabularies differ, and the teacher isn't better than real Tang poets.

## Data v3 "Beyond Poems" · classical prose (her idea "功夫在诗外", 12-01; name chosen 12-01)
**Hypothesis:** a model trained only on poems learns the rules but not meaning (like a child who memorised poems). Reading broadly in 文言文 first should improve **sense** (judge), while tags keep the poem form.

**Data checked 12-01:**
| source | characters | notes |
|---|---|---|
| poems v2 | ~24M (19.3M train) | unchanged |
| [NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern) `古文原文` (MIT), 327 books | **72.2M** | already simplified (OpenCC still changes a few variant characters in 241 books → run it anyway); punctuated (quote marks were stripped to spaces); 3 books barely punctuated (三朝北盟会编, 夷坚志, 册府元龟) |
| … histories, philosophy, essays, encyclopedias | ~61M | biggest: 清史稿 4.6M, 宋史 3.9M, 太平御览 3.8M, 明史 2.7M, 资治通鉴 2.6M |
| … novels + drama (红楼梦, 三国演义, 聊斋志异, 牡丹亭 … 39 books) | 11.3M (16%) | 白话 / semi-classical; her call: "maybe OK" |
| 古文观止 (local, `蒙学/guwenguanzhi.json`, traditional) | 0.12M | the famous essays (出师表, 滕王阁序, 岳阳楼记 …); NOT in NiuTrans; = "curated prose" |

**Status 12-01:** steps 1–3 done (`preprocess/prose.py`, `data/PROSE_REPORT.md`): 55.5M clean characters (NiuTrans 55.0M, 文选 0.39M from Wikisource, 古文观止, 诗经, 楚辞, 周易); 17,294 duplicate paragraphs and 1,197 paragraphs quoting a val/test poem removed. Her calls: keep ALL categories (medicine, fortune-telling too: broad reading); poem val/test unchanged, prose only in training.

**Status at the end of 12-01 (hand-over):** built and tested (128 tests), NOT run yet: `preprocess/v3.py` + `train.py --data v3 --poem-frac 0.5` (tags <POEM>/<PROSE> as new ids; aligned packing: windows start at tag positions; long paragraphs cut at sentence ends into ≤120-char pieces that stay adjacent in the stream; "\n" only at a poem's or paragraph's real end; vocab v3 = v2 + 、：；？！ + unknown □ for rare characters (0.10% of prose) → 11,266, so model size ≈ v2). Her decisions: option A first (50/50 mix inside each batch), **normal shape 6×384** (deep vs wide too close to pick), window 128 (bigger = later experiment), poem split = data v2 unchanged.
**Next session, in order:** (1) 2-step smoke run on the Mac (`--data v3 --max-iters 2`), check `sample.py` and `--head` start from <POEM> and never write tags; (2) copy `data/prose/prose.jsonl` + `data/vocab_v3.json` to the second account, submit `--name v3-60k --data v3 --max-iters 60000 --save-at 40000` on a V100; (3) compare with run 10 (v2-60k): fair eval, form (500), judge round with v2-60k + long20k anchor + real poems (150 each), 藏头诗 test (same 50 heads).

**Status 12-01 (late):** smoke run on the Mac OK (loss 9.36 → 8.64 in 2 steps); it found one bug, fixed test-first: free `poem()` used `GPT.generate`, which could write the invisible <POEM>/<PROSE> tags (2 of 4,000 tokens) → now samples through `next_id` with the tags banned; `--head` was already safe. Data copied to the second account (md5 match). **v3-60k submitted: job 12313823** (partition gpu, 3 h limit, since v2-60k took 89 min and v3 adds ~5 min of prose encoding: too close to gpu-short's 2 h). Caveat for the comparison: half of each batch is prose, so v3-60k sees about half as many poem windows as v2-60k. Qwen judge jobs 12297358/9 still pending.

**Her prediction before the result (12-01, written down before seeing it):** more data, even if not directly related, is still better, but not sure. Her worry: 60k steps may not be enough for 4.4× the text. Round 4 prep done: `judge/round4/pool_v2-40k.jsonl` (150 of v2-40k's 500 T5 poems, seed 4; v2-40k ≈ 15 poem passes, close to v3-60k's ≈ 12.5, so it is the second reference) and `judge/acrostic/poems_v2-40k.jsonl` (same 50 heads, same seeds; seeds checked: re-running v2-60k reproduces its saved poems exactly).

**Evaluation plan after v3-60k finishes (her call, 12-01 night): loss is not the single standard → one comparison table with code checks + LLM judge.**
- Models: v3-60k vs v2-60k (same compute) vs v2-40k (≈ same poem passes); long20k = anchor; real poems in the free-poem rounds.
- Code checks: fair eval (v1/new/combined), form on 500 poems (rhyme, tones, repeat ≥3), copied lines.
- LLM judge, free poems: 150 per model (v2-40k pool ready in `judge/round4/`), fresh blind sub-agents.
- LLM judge, 藏头诗: **3 blind rounds**, same 50 heads (`judge/acrostic/heads.json`), new seeds per round: A = 2000+i (existing poems), B = 3000+i, C = 4000+i; 4 models × 50 per round, fresh helpers each round; pooled 150 per model, paired by head + seed. Rounds D/E only if two models end within ~1 error bar.
- Then ONE table (loss · form · taste free · taste 藏头诗 · nonsense · copies). Only after that, decide with her: deeper / wider model, more steps (later talk, based on the result).

**Pipeline order (her call, 12-01): download → clean → dedup → THEN decide how to combine with the poems.**
1. Download every prose source: NiuTrans 古文原文, 古文观止, 诗经, 楚辞, 周易, a plain 文选 (Daizhige's has 李善 commentary mixed in → Wikisource 《昭明文選》), later more public-domain texts from zh.wikisource (CC BY-SA; database dump) as broad reading.
2. Clean: OpenCC → simplified; normalise punctuation (，。！？：；); strip notes/commentary; drop novels/drama; drop the 3 barely-punctuated books (三朝北盟会编, 夷坚志, 册府元龟): adding punctuation needs a trained model.
3. Dedup across ALL prose sources, paragraph by paragraph (collections like 古文观止 and 文选 copy from 左传, 史记, 楚辞 and each other); keep the cleanest copy (诗经/楚辞/古文观止 first). Then check no poem val/test text appears inside the prose.
4. Only then: how to combine with the poems (tags, stages, weights, curriculum: 蒙学 → 四书五经 → 史/子 → 集 → poems).

**Training design (her calls, 12-01) — for review before building:**
- **Tags:** `<诗>` before every poem, `<文>` before every prose paragraph (two new special tokens; generation starts from `<诗>`).
- **Poem split unchanged:** data v2 train/val/test as they are; prose goes into training (optional: ~1% prose held out only to watch prose learning, not used for comparisons).
- **Every window starts with a tag ("aligned packing", no padding):** two token streams (poems, prose); record the position of every tag; a window starts at a randomly chosen tag position and runs 128 characters (continuing into the next poem/paragraph). Her concern answered: padding wastes ~29% compute and cuts prose into disconnected 65-character pieces; aligned packing keeps full windows and cross-sentence context.
- **Mixing, options to compare:** A · mix inside each batch (e.g. 32 poem + 32 prose windows; `--poem-frac 0.5`) = first run; D · two stages (prose first, then poems: the scholar's curriculum) = second run. B (alternating batches) and C (one shuffled stream) are probably not worth a run each.
- **Model:** the best shape so far (deep 12×384, or wide: wide won the 藏头诗 test, deep the loss; decide before the run). Compare with the same shape trained on poems only (run 11 or 12), same steps.
- **Eval:** fair poem val (start token `<诗>`), form checker (500 poems), judge (150 poems, blind, mixed with the poems-only model), 藏头诗 test (same 50 heads).

**Design questions (to decide with her):**
1. **Telling poem from prose: mode tags.** Every text starts with a tag: `<诗>…\n` or `<文>…\n`; generation starts from `<诗>`, so the model knows it's writing a poem. (Two new special tokens, like `<BOS>` in padded mode.)
2. **Order:** (a) two stages: prose first, then poems (like a person who reads widely, then studies poetry) vs (b) one mixed run with weights (poems sampled more often). Proposal: (a) first: clearest test of the hypothesis.
3. **Novels/drama (16%):** keep or drop? Proposal: drop in the first run (stay close to 文言文), test keeping them later.
4. **Prose units:** a "document" = one chapter file (22,612 files); packed windows of 128 characters, the same as poems. Window 256 = a separate later experiment (one change per run).
5. **Val/test for prose:** hold out 10% of chapters by book section, so prose val measures prose; **poem val (v1/v2) stays exactly the same** so the hypothesis is tested on the same poems.
6. **Dedup/leak:** prose that quotes poems is fine; but check that no val/test poem appears verbatim inside the prose training text.
7. **Model size:** with ~4× the text, the bigger shapes from runs 11/12 finally have enough data → use the winner of runs 11/12.

**Eval (same as always):** fair poem val (v1/new/combined) + form checker + judge (sense especially) vs run 10 / the best of 11–12. Success = higher sense without worse form.
**Not decided yet → no code.** Build after her review; then test-first like data v2.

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

## Change list from reading the code (started 11-29)
Collected while reading model.py / train.py. **One change per run**, compared with the baseline (val 4.2241, `checkpoints/baseline-gpu/`), so each result means something.

**Order (her plan, 11-29):** 1. finish reading the code → 2. 10k steps (running: `long10k`) → 3. model size, if the 10k result calls for it → 4. padding vs. document masking → 5. titles.

**To do (her decisions):**
- [ ] **Bias off in both attention Linears:** `c_proj` gets `bias=False` like `c_attn` (now inconsistent).
- [ ] **v2a · Padding:** one poem per row, pad to 65 with `<PAD>`, loss ignores pads (~29% wasted compute). **Plus a start token** (her idea, 11-29): `<BOS>春眠…。\n<PAD>…`, so the first character gets trained and generation starts from `<BOS>`; in v2b `<T>` can be the start token.
- [ ] **v2a′ · Document masking** (alternative to padding, try both): keep poems packed, but block attention across `\n` (block-shaped causal mask instead of a plain triangle). No wasted compute; Llama 3 does this. Problem both fix: a window holding 2 poems lets poem B attend to unrelated poem A.
- [x] **Sampler class + 藏头诗** (her design, done 11-29 → `sample.py`; form is forced, rhyme is not yet): new `sample.py` with `class Sampler` (model + tokenizer): `from_checkpoint(path)`, `poem(temperature)`, `acrostic("春夏秋冬")` (constrained decoding: force the head character at the start and after each `，`/`。`; optionally force punctuation after 5/7 chars), `write_samples(path, n)`. `GPT.generate` stays ids-only; `train.py`'s `write_samples` moves to `Sampler`.
- [ ] **v2b · Titles:** `<T>title</T>poem\n`, titles cut at 16 chars (90% fit), strip `其N`; compare loss on the **body only**.

**Keep in mind: use only when the matching problem shows up** (her rule, 11-29: no fix without a symptom; each is a trade-off worth explaining in interviews)
| Tool | Symptom that would call for it | Trade-off |
|---|---|---|
| Dropout 0.3 | train/val gap keeps growing (now 0.03 → 0.13) | less overfitting vs. slower learning |
| Weight decay (matrices only) | overfitting; weights growing large | simpler model vs. underfitting if too strong |
| LR warmup + cosine decay | early loss unstable / late loss plateaus | better final loss vs. 2 more hyperparameters |
| Gradient clipping (1.0) | sudden loss spikes | stability vs. slightly slower progress |
| Weight tying | too many params for the data (vocab tables = 42% of 18.2M) | −21% params vs. input and output forced to share one table |
| Scaled init for residual layers | unstable start in deeper models | matters more past ~12 layers |
| Top-k sampling | samples with odd rare characters | fewer weird picks vs. less variety |
| v2c · Form tag | want to choose 五绝/七律 on demand | control vs. one more field (Yuefu does it) |

## Experiment results
All runs and results live in **[checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md)** (summary table, loss curves, notes per run).

## After v1
v2 title conditioning + 藏头诗 → v3 poet tags + LLM keyword front end → KV cache → Qwen LoRA comparison → DPO with a code-checked reward. Karpathy's "State of GPT" before the DPO/RL stage, "Reproduce GPT-2" before moving to GPUs.
