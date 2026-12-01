# gushici-gpt 古诗词 GPT

A small GPT I build from scratch that writes classical Chinese poems. It starts with **regulated verse (近体诗: 绝句 and 律诗) from the Tang and Song dynasties**, 唐诗 and 宋诗 mixed together. 宋词 may come later (one tag per 词牌).

It grows out of [build-gpt](https://github.com/sissi0509/build-gpt), my code-along of Andrej Karpathy's *Let's build GPT*. I'm using the same transformer here, with one Chinese character per token instead of one English letter.

## Results so far (v1, Dec 2026)
**18.2M-parameter character-level GPT** (6 layers, 6 heads, 384 dims, 128-character context), trained from scratch on 180,926 Tang/Song poems on one school GPU (V100, ~30 min per 20k steps).

**1 · Loss, measured fairly.** Three data layouts, all scored the same way: every val poem on its own row, from its first character (`evaluate.py`).

| Layout | Training-time val | **Fair per-poem val** | Perplexity |
|---|---|---|---|
| packed (random 128-char windows) | 4.005 | 3.934 | 51.1 |
| padded (one poem per row) | 3.930 ⚠️ | 3.938 | 51.3 |
| **document masking** (packed, attention stops at each poem) | 3.982 | **3.908** | **49.8** |

Padding *looked* best by 0.075, but its val test was easier (every row starts at a poem's first character). With the same test it ties packing. Document masking is the real gain (−0.026). Details: [checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md).

**2 · Form, scored by code** (`checker.py`: 平水韵 rhyme groups + 平仄 tone rules). The yardstick is how often **real** poems pass: many poems in the data are 古体 and never followed these rules. 500 poems per model, 5 batches of 100 (± = spread between batches).

| | Rhyme | Tones (all pass) | Tone score | Repeat ≥ 3 |
|---|---|---|---|---|
| real train poems (180,926) | 88.1% | 73.6% | 0.954 | 3.3% |
| packed | 81.6 ± 7.1% | 77.0 ± 3.7% | 0.973 | 8.2% |
| padded | 82.2 ± 7.2% | 71.2 ± 2.9% | 0.960 | 7.6% |
| docmask | 78.6 ± 3.0% | 74.4 ± 3.4% | 0.967 | 11.6% |

The models learned the tone rules as well as real poets follow them. Rhyme is a little weaker (near misses: one ending from a neighbouring rhyme group), and they repeat characters 2–3× as often. The three layouts tie on form: lower loss ≠ better form.

**3 · Taste, scored by an LLM judge** (`judge/`). Rubric: sense (a hard gate: a poem that doesn't make sense is capped), coherence, imagery, feeling. 250 poems, shuffled, source hidden.

| Source | Overall (1–10) |
|---|---|
| famous (唐诗三百首 / 千家诗) | 8.69 |
| little-known poems by master poets | 7.53 |
| random real poems | 6.83 |
| model (packed) | 3.83 |
| model (docmask) | 3.91 |

- The judge ranks the groups in the expected order, so the rubric works. Form is mostly learned; **taste is the gap**.
- **Fame bias, caught:** famous poems the judge *recognised* scored 9.13, the ones it didn't 7.42, about the same as little-known master poems (7.35). Model poems are never recognised, so their scores are text-only.
- **A small open judge isn't enough:** Qwen2.5-7B ranked the poems with only 0.60 rank agreement and couldn't spot nonsense (model poems: sense 7.8 vs 4.0). <!-- TODO: Qwen 14B / 32B results -->

**Best and worst model poems** (judge overall score):
> 薄寒沙上宿，夜半值残更。搘策一尊酒，倚栏双目明。月窥生桂影，风过断松声。宿鹭宿前渚，远村归鸟惊。 (6.75)
>
> 径斜杨柳绿毵毵，小艇归来半醉酣。打伴老僧痴不耐，只今全在钓鱼庵。 (6.75)
>
> 于巴者郢我非吴，何况真风起不诬。蚩蚩灵高犹可测，有求明所得中都。 (2: in form, but word salad)

## Why character-level
- In classical Chinese, one character is usually one word.
- Poem rules are counted in characters: 5 or 7 per line, rhyme on the last character, a given first character for 藏头诗. With one token per character, all of these are easy to check and to enforce while generating.
- Big models like DeepSeek use byte-level BPE (common words merge into one token). That works for general text, but one token could then cross a line boundary in a poem.

## Roadmap
| Version | What it does | Status |
|---|---|---|
| v1 | Writes 绝句 / 律诗 (no prompt) + a form checker (shape, rhyme, 平仄) + an LLM taste judge | **done** (T1–T5 + judge) |
| v1.5 | Taste: fine-tune on the best poems → DPO with judge pairs → RL (GRPO) | next |
| v2 | Writes on a classical subject (`<题>秋月<诗>…`) and 藏头诗 (forced first characters) | 藏头诗 done (constrained decoding) |
| v3 | Poet style (`<李白>`), and a modern subject turned into classical keywords by a big LLM | — |
| later | KV cache (measure the speedup) · LoRA fine-tune of a small pretrained model (Qwen) to compare | — |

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
