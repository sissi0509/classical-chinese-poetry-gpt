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

## Data sources
All texts are classical and in the public domain; the digital collections are credited below. Raw files are not in this repo (too large): `data/SOURCE.md` has the exact download commands, and `data/MANIFEST.md` the checksums of every built file.

**Poems** (the training target: 近体诗, 4 or 8 lines × 5 or 7 characters)
| Data version | Source | License | What we use | Poems kept |
|---|---|---|---|---|
| v1 | [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry): 全唐诗 folder (Tang + Song 诗), 唐诗三百首, 千家诗 | MIT | 唐诗 + 宋诗 | 226,160 (432 curated) |
| v2 | [Werneror/Poetry](https://github.com/Werneror/Poetry) | MIT | 金 / 元 / 明 / 清 诗 | +274,430 (after dedup vs v1) |

**Classical prose: "功夫在诗外"** (planned for data v3, not in training yet: broad reading before poetry, the way scholars learned)
| Group | Books | Source | License |
|---|---|---|---|
| 蒙学 (children's primers) | 三字经, 千字文, 百家姓, 幼学琼林, 声律启蒙, 笠翁对韵 | NiuTrans, chinese-poetry | MIT |
| 经 (classics) | 诗经, 周易, 尚书, 礼记, 左传, 公羊传, 谷梁传, 论语, 孟子, 中庸, 大学 | chinese-poetry, NiuTrans, Daizhige | MIT / see note |
| 史 (history) | 史记, 汉书, 后汉书, 三国志, 资治通鉴, 晋书, 旧唐书, 宋史, 明史 … | NiuTrans | MIT |
| 子 (philosophers) | 老子, 庄子, 荀子, 韩非子, 墨子, 世说新语 … | NiuTrans | MIT |
| 集 (literature) | 楚辞, 文选, 古文观止 | chinese-poetry, Daizhige | MIT / see note |

- [NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern) (MIT): 327 classical books, 72.2M characters; novels and drama (红楼梦, 三国演义 …, 16%) are left out.
- [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT): 诗经, 楚辞, 古文观止 (and the 蒙学 primers).
- [殆知阁 daizhigev20](https://github.com/garychowcmu/daizhigev20): 周易 and 文选. The texts are ancient (public domain); the repo states no license for its digital files, so they are only used for training here, never redistributed.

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
