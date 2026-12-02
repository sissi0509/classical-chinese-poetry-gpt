# classical-chinese-poetry-gpt · 古诗词 GPT

A small GPT I built from scratch that writes **classical Chinese poems**: regulated verse (近体诗: 绝句 and 律诗, 5 or 7 characters per line) and 藏头诗 (acrostic poems whose lines start with given characters). One Chinese character = one token.

It grows out of [build-gpt](https://github.com/sissi0509/build-gpt), my code-along of Andrej Karpathy's *Let's build GPT*: the same transformer, trained on Chinese poems instead of Shakespeare.

> 萧森绿树倚云齐，酒熟山家日易西。不道好时来客少，隔墙时有鹧鸪啼。
> *(written by the 30M model; none of its lines appears in the 500,590 real poems)*

**What it is now**
- **Data:** 500,590 poems (唐/宋 + 金/元/明/清), and in data v3 "Beyond Poems" also **55.5M characters of classical prose** (histories, philosophers, essays): broad reading before poetry, the way scholars learned (功夫在诗外).
- **Models:** 18–30M parameters (6–12 layers), trained on a laptop (M3) and a school V100.
- **Judged three ways, because lower loss ≠ better poems:** exact loss on held-out poems · code checks of form (rhyme in 平水韵, 平仄, repeats) · a blind LLM judge for taste (sense, coherence, imagery, feeling), with real poems mixed in as the reference.

**Results so far** (full scoreboard: [checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md))
- Form is close to real poems (data v2 models: rhyme 75–85% vs 88% for real poems; 平仄 75–81% vs 74–77%); taste is not (≈ 4.8 vs 6.9 out of 10 for random real poems).
- More data and more depth lower the loss; taste follows only slowly. Under the 藏头诗 constraint the wider model wins.
- The models write new lines (1–3 copied lines in ~950), they don't recall memorised ones.
- Running now: does reading classical prose (data v3) make the poems make more sense?

## Why character-level
- In classical Chinese, one character is usually one word.
- Poem rules are counted in characters: 5 or 7 per line, rhyme on the last character, a given first character for 藏头诗. With one token per character, all of these are easy to check and to enforce while generating.
- Big models like DeepSeek use byte-level BPE (common words merge into one token). That works for general text, but one token could then cross a line boundary in a poem.

## How a model is judged (loss is not the only standard)
A lower loss means the model predicts the next character better; it does not prove the poems are better. So every model gets the same checks, and the scoreboard at the bottom of [EXPERIMENTS.md](checkpoints/EXPERIMENTS.md) puts them in one table.
| check | what it measures | command |
|---|---|---|
| fair eval | exact loss on every val poem, each scored from its own start (packed val windows start mid-poem) | `.venv/bin/python evaluate.py checkpoints/<run>/ckpt.pt …` |
| form | rhyme (平水韵), 平仄, repeats, on 500 poems per model (5 seeds × 100, the same seeds for every model), vs. real poems | `.venv/bin/python score_samples.py checkpoints/<run>/ckpt.pt …` |
| taste | LLM judge, blind: poems from several models + real poems shuffled, scored on sense / coherence / imagery / feeling ([judge/PROMPT.md](judge/PROMPT.md), [judge/RUBRIC.md](judge/RUBRIC.md)); fresh judge helpers each round; 150 poems per model, pooled over rounds; long20k is the anchor in every round | `judge/round*/`, `python -m judge.analyze` |
| 藏头诗 | the same 50 unseen heads ([judge/acrostic/heads.json](judge/acrostic/heads.json)) for every model; head *i* always gets seed 2000 + *i*, so each head is a paired contest; blind-judged like taste | `.venv/bin/python -m judge.acrostic --models <run>` |
| copying | lines that appear word for word in any of the 500,590 real poems | in the judge rounds |

## How it developed
| stage | what changed | fair loss ↓ | rhyme / 平仄 ↑ | taste ↑ (LLM judge, /10) | what I learned |
|---|---|---|---|---|---|
| **v1** | 226k 唐诗 + 宋诗, 6 layers × 384 (18M params), 20k steps | 3.93 | 82% / 77% | 4.24 | the form comes quickly; the meaning wanders |
| v1 layouts | one poem per row with padding, or document masking (attention stops at each poem) | 3.94 / 3.91 | 82% / 71%, 79% / 74% | – | about the same as plain packed windows → kept the simple layout |
| **v2** | + 274k 金/元/明/清 poems: less famous, same forms (500k poems in all), 60k steps | 3.83 | 85% / 81% | 4.62 | **the biggest gain: more poems, even ordinary ones** (v1 had stopped improving at ~16k steps, so the steps alone were not the reason) |
| v2 bigger | deeper (12 × 384) or wider (6 × 512), about 30M params each | 3.78 / 3.80 | 75% / 75%, 83% / 78% | 4.78 / 4.73 | the loss drops for real (beyond the noise), but taste rises only +0.1–0.2 (≈ 1 standard error) and form doesn't improve; wider wins the 藏头诗 test |
| **v3 "Beyond Poems"** | v2 poems + 55.5M characters of classical prose, half of every batch (功夫在诗外) | training now | | | does broad reading make the poems make more sense? |
| *real poems* | | | 88% / 74% | 6.86 | |

Fair loss = exact loss on the data v1 val poems, each scored from its own start; taste = 150 poems per model, judged blind together with real poems. Every run, with its settings and notes: [EXPERIMENTS.md](checkpoints/EXPERIMENTS.md).

**Ideas for later** (to decide after v3): a bigger model or more steps if v3 calls for it · titles (`<题>秋月<诗>…`) · fine-tuning on the best poems (唐诗三百首) · DPO / RL with a code-checked reward (rhyme, 平仄) · poet style · KV cache · comparing with a LoRA fine-tune of a small pretrained model (Qwen).

Plans and design decisions: [PLAN.md](PLAN.md).

## Data sources
All texts are classical and in the public domain; the digital collections are credited below. Raw files are not in this repo (too large): `data/SOURCE.md` has the exact download commands, and `data/MANIFEST.md` the checksums of every built file.

**Poems** (the training target: 近体诗, 4 or 8 lines × 5 or 7 characters)
| Data version | Source | License | What we use | Poems kept |
|---|---|---|---|---|
| v1 | [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry): 全唐诗 folder (Tang + Song 诗), 唐诗三百首, 千家诗 | MIT | 唐诗 + 宋诗 | 226,160 (432 curated) |
| v2 | [Werneror/Poetry](https://github.com/Werneror/Poetry) | MIT | 金 / 元 / 明 / 清 诗 | +274,430 (after dedup vs v1) |

**Classical prose: "功夫在诗外"** (data v3 "Beyond Poems": broad reading before poetry, the way scholars learned). After cleaning and dedup: **55.5M characters** (NiuTrans 55.0M, 文选 0.39M, 古文观止 0.11M, 诗经, 楚辞, 周易); counts and every removal in [data/PROSE_REPORT.md](data/PROSE_REPORT.md). Prose is only training data: poem val/test stay exactly data v2, so every model is compared on the same poems.
| Group | Books | Source | License |
|---|---|---|---|
| 蒙学 (children's primers) | 三字经, 千字文, 百家姓, 幼学琼林, 声律启蒙, 笠翁对韵 | NiuTrans, chinese-poetry | MIT |
| 经 (classics) | 诗经, 周易, 尚书, 礼记, 左传, 公羊传, 谷梁传, 论语, 孟子, 中庸, 大学 | chinese-poetry, NiuTrans, Daizhige | MIT / see note |
| 史 (history) | 史记, 汉书, 后汉书, 三国志, 资治通鉴, 晋书, 旧唐书, 宋史, 明史 … | NiuTrans | MIT |
| 子 (philosophers) | 老子, 庄子, 荀子, 韩非子, 墨子, 世说新语 … | NiuTrans | MIT |
| 集 (literature) | 楚辞, 文选, 古文观止 | chinese-poetry, Wikisource | MIT / CC BY-SA (page text) |

- [NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern) (MIT): 327 classical books, 72.2M characters; novels and drama (红楼梦, 三国演义 …, 16%) are left out.
- [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT): 诗经, 楚辞, 古文观止 (and the 蒙学 primers).
- [Wikisource 《昭明文選》](https://zh.wikisource.org/wiki/昭明文選): 文选 (李善's commentary removed exactly; the text is public domain, the page text CC BY-SA 4.0).
- [殆知阁 daizhigev20](https://github.com/garychowcmu/daizhigev20): 周易. The text is ancient (public domain); the repo states no license for its digital files, so it is only used for training here, never redistributed.
- Dropped: 3 barely punctuated books (三朝北盟会编, 夷坚志, 册府元龟) and 39 novels/dramas; 17,294 duplicate paragraphs; 1,197 paragraphs that quote a val/test poem.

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

Data versions (`--data`): **v1** (default), **v2** (+ 金/元/明/清 poems), **v3** = Beyond Poems:
- two new tokens `<POEM>` and `<PROSE>` mark the start of every poem / prose piece; generation starts from `<POEM>` and never writes either tag;
- **aligned packing**: every 128-character window starts at a tag (no padding, full windows, it simply runs on into the next text);
- long paragraphs are cut at sentence ends into ≤120-character pieces that stay next to each other; `\n` only at a poem's or paragraph's real end;
- `--poem-frac 0.5` (default): half of every batch is poem windows, half prose; val = poems only;
- vocab v3 = v2 + 、：；？！ + `□` for very rare characters (0.10% of prose) = 11,266 characters, so the model is the same size as v2.
```bash
.venv/bin/python train.py --name v3-60k --data v3 --max-iters 60000 --save-at 40000
```

Results of every training run: **[checkpoints/EXPERIMENTS.md](checkpoints/EXPERIMENTS.md)**.
