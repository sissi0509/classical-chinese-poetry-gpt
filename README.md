# gushici-gpt 古诗词 GPT

A small GPT I build from scratch that writes classical Chinese poems. It starts with **regulated verse (近体诗: 绝句 and 律诗) from the Tang and Song dynasties**, 唐诗 and 宋诗 mixed together. 宋词 may come later (one tag per 词牌).

It grows out of [build-gpt](https://github.com/sissi0509/build-gpt), my code-along of Andrej Karpathy's *Let's build GPT*. I'm using the same transformer here, with one Chinese character per token instead of one English letter.

## Why character-level
- In classical Chinese, one character is usually one word.
- Poem rules are counted in characters: 5 or 7 per line, rhyme on the last character, a given first character for 藏头诗. With one token per character, all of these are easy to check and to enforce while generating.
- Big models like DeepSeek use byte-level BPE (common words merge into one token). That works for general text, but one token could then cross a line boundary in a poem.

## Roadmap
| Version | What it does | Status |
|---|---|---|
| v1 | Writes 绝句 / 律诗 (no prompt) + a form checker that scores line length, line count, rhyme | data + tokenizer ready (T1–T2) |
| v2 | Writes on a classical subject (`<题>秋月<诗>…`) and 藏头诗 (forced first characters) | — |
| v3 | Poet style (`<李白>`), and a modern subject turned into classical keywords by a big LLM | — |
| later | KV cache (measure the speedup) · LoRA fine-tune of a small pretrained model (Qwen) to compare · DPO / RL with a code-checked reward (rhyme, 平仄) | — |

Details and per-task review checklists: [PLAN.md](PLAN.md).

## Data
[chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT license): about 55,000 唐诗 and 260,000 宋诗 in JSON. v1 keeps only regular poems (5 or 7 characters per line, 4 or 8 lines).

## Data pipeline (T1)
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# download the raw data first: see data/SOURCE.md
.venv/bin/python prepare_data.py        # ~20 s, ALL data prep in one command:
#   1. preprocess  → data/poems.jsonl + data/report.md   (alone: python -m preprocess.run [--keep-steps])
#   2. vocab       → data/vocab.json                     (alone: python tokenizer.py)
#   3. split       → data/split/{train,val,test}.jsonl   (alone: python split.py)
.venv/bin/pytest -q
```

| Step | Script | Poems left |
|---|---|---|
| 1 Slim + **merge**: main set (311,855, `curated: false`) + Tang/Song poems from 唐诗三百首 and 千家诗 (589, `curated: true`) | `preprocess/slim.py` | 312,444 |
| 2 Traditional → simplified (OpenCC) | `preprocess/simplify.py` | 312,444 |
| 3 Clean notes + keep 4/8 lines × 5/7 characters | `preprocess/clean.py` | 232,155 |
| 4 Dedup: exact, then ≥ 80% similar (≥ 70% if same author). Keeps the main-set copy; if any copy was curated, the kept one is curated | `preprocess/dedup.py` | 226,160 (432 curated) |

Final set: 37,142 唐诗 + 189,018 宋诗, incl. 5 curated poems the main set lacked (e.g. 杜牧《清明》). Forms: 七绝 82k, 七律 68k, 五律 60k, 五绝 17k. **Training file: `data/poems.jsonl`**, one poem per line, every poem has the same five fields:
```json
{"title": "…", "author": "…", "dynasty": "tang", "lines": ["夫子何为者", "栖栖一代中", "…"], "curated": true}
```
It's 54 MB, so it's gitignored (not on GitHub). Rerun the script to rebuild it.

## Tokenizer (T2)
One character = one token (`tokenizer.py`). Each poem becomes one line of training text, with `，` after odd lines, `。` after even lines, and `\n` to end the poem:
```
床前明月光，疑是地上霜。举头望明月，低头思故乡。
```
```bash
.venv/bin/python tokenizer.py     # → data/vocab.json + stats
```
- **Vocab: 9,813** (Tiny Shakespeare: 65) · **10.4M tokens**, about 10× Tiny Shakespeare
- Top 1,000 characters cover 85% of all tokens, top 3,000 cover 98%
- 1,358 characters appear only once. Kept for now (v1 = simplest); the model just won't learn them well.

## Model + training (T3)
`model.py` = the *Let's build GPT* model with nanoGPT refinements: multi-head attention as one tensor `(B, n_head, T, head_size)` (a test proves it equals per-head + `torch.cat`), fused `scaled_dot_product_attention`, optional weight tying. `split.py` = stratified 80/10/10 split by poem (run by `prepare_data.py`). `train.py` = training; it only reads `data/vocab.json` + `data/split/`, never re-splits.
```bash
.venv/bin/python train.py --name baseline --max-iters 5000     # ~2 h on an M3: 18.2M params, ~1.5 s/step
```
Step-0 loss 9.27 vs. the expected ln(9,813) = 9.19.

### Notebooks (reading the code)
`notebooks/` = playgrounds that **import** the real `.py` code and only read `data/` (no preprocessing).
Setup once: `.venv/bin/pip install -r requirements-dev.txt`, then open a notebook in VS Code and pick the `.venv` kernel.
- `01_tokenizer.ipynb`: `poem_to_text`, `from_texts` unpacked step by step, `stoi`, encode/decode, vocab stats + charts (coverage, top 100 in 4 graphs, long tail, Zipf)
- `02_model.ipynb`: one poem line through layer 1's attention, line by line; `F.scaled_dot_product_attention` written out in 5 steps; attention heatmaps of the trained model (all heads, layers 1 and 6)
- `03_train.ipynb`: what `load_split()` and `self.data` hold, `get_batch` windows decoded as text, the 3 lines of learning on a tiny model, val curves of every run

Write poems with a trained model (`sample.py`, class `Sampler`):
```bash
.venv/bin/python sample.py checkpoints/long20k/ckpt.pt                                  # normal poems
.venv/bin/python sample.py checkpoints/long20k/ckpt.pt --head 春夏秋冬 --temperature 0.8  # 藏头诗 (acrostic)
```
> 明朝骑马上高低，月满长淮向海西。清唱不随人怨别，风前飞送马蹄嘶。 (head 明月清风)

Three data modes (`--data-mode`): **packed** (default = v1, git tag `v1-packed`: random 128-char windows over all poems joined), **padded** (one poem per row: `<BOS>` + poem + `<PAD>`s, 65 positions; use `--batch-size 124` for the same compute per step), **docmask** (packed windows, but attention and positions reset at every poem).

Results of every training run: **[checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md)**.

### Training on the school GPU (Northeastern Explorer)
```bash
ssh explorer                                   # ~/.ssh/config: login.explorer.northeastern.edu
git clone https://github.com/sissi0509/gushici-gpt.git && cd gushici-gpt
bash scripts/setup_explorer.sh                 # once: Python venv with the CUDA build of torch
# copy the prepared data from the laptop:  scp -r data/vocab.json data/split explorer:gushici-gpt/data/
sbatch scripts/train_explorer.sbatch           # any one GPU, ≤ 2 h (stops if no GPU)
squeue -u $USER                                # PD = waiting in the queue, R = running
tail -f logs/<jobid>.out
```
Copy results back: `scp -r explorer:gushici-gpt/checkpoints/baseline-gpu checkpoints/`
