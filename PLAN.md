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
