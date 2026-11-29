# Plan: v1 (unconditional Tang poems)

Each task is a small slice I can check in about 2 minutes. Each one is test-first: write the failing test, then the code, then all tests green locally and in CI. One PR per task. Claude writes the code and I review it with the checklist.

## T1 · Data
Download the Tang poems, convert traditional → simplified characters (OpenCC), and keep only regular poems: every line has 5 or 7 characters, and there are 4 lines (绝句) or 8 lines (律诗). Write one poem per line to `data/tang.txt` and print the counts. Also set up the project: venv, `requirements.txt`, pytest, GitHub Actions CI.
- **Tests:** a known poem (静夜思) survives cleaning unchanged · an irregular poem is dropped · no empty lines
- **Review:** How many poems survive the filter, and what share are 五言 vs 七言? Do 3 random poems look right?
- **Open question:** simplified or traditional? (Default: simplified.)
- **Data size (from the dataset README):** 55k 唐诗, 260k 宋诗, 21k 宋词. 唐诗 ≈ 3M characters before filtering (Tiny Shakespeare is 1.1M). If v1 needs more data, add 宋诗: same 绝句/律诗 forms, ~5× the data. 宋词 is the smallest and hardest (irregular line lengths per 词牌), so it waits.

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

## After v1
v2 title conditioning + 藏头诗 → v3 poet tags + LLM keyword front end → KV cache → Qwen LoRA comparison → DPO with a code-checked reward. Karpathy's "State of GPT" before the DPO/RL stage, "Reproduce GPT-2" before moving to GPUs.
