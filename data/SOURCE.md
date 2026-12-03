# Data source

Raw data lives in `data/raw/` (gitignored: ~144 MB). To re-download it, run this from the repo root:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/chinese-poetry/chinese-poetry.git data/raw/chinese-poetry
git -C data/raw/chinese-poetry sparse-checkout set 全唐诗 蒙学 宋词
```

- Repo: [chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry), MIT license
- Commit: `b8594f81a89752241442f2ce267d6f66f96704ee` (2026-06-17), downloaded 2026-11-28
- Folders: `全唐诗/` (despite the name, it holds both Tang and Song 诗) `蒙学/` (children's primers; we only need 千家诗 from it), and `宋词/` (Song lyrics, simplified, ~21k, kept for later; not in v1)

## What's inside (counted 2026-11-28, before any cleaning)
| Set | Files | Poems | Characters | Distinct characters |
|---|---|---|---|---|
| 唐诗 `poet.tang.*.json` | 58 | 57,607 | 3.07M | 8,945 |
| 宋诗 `poet.song.*.json` | 255 | 254,248 | 13.15M | 10,922 |
| 唐诗三百首 `蒙学/tangshisanbaishou.json` | 1 | 320 | | |
| 千家诗 `蒙学/qianjiashi.json` | 1 | 226 | | |

Tiny Shakespeare, for comparison: 1.1M characters, 65 distinct.

Each poem: `{"author", "title", "paragraphs": [lines], "id"}`, in **traditional** characters. The dataset README warns that automatic traditional→simplified conversion can pick the wrong character for the context.

`全唐诗/唐诗三百首.json` also exists, so 三百首 doesn't need `蒙学/`.

## 平水韵 rhyme table (T4 form checker, added 2026-11-30)
- Source: Wikisource [《平水韻》](https://zh.wikisource.org/wiki/%E5%B9%B3%E6%B0%B4%E9%9F%BB) (劉淵 / 王文鬱, 106 rhyme groups; public domain, page text CC BY-SA 4.0), downloaded 2026-11-30.
- Re-download (from the repo root), then rebuild `data/pingshui.json`:
  ```bash
  mkdir -p data/raw/pingshui && curl -sL "https://zh.wikisource.org/w/index.php?title=%E5%B9%B3%E6%B0%B4%E9%9F%BB&action=raw" -o data/raw/pingshui/pingshui.wiki
  .venv/bin/python -m preprocess.pingshui
  ```
- `data/pingshui_extra.json` is hand-written: 61 variant forms the page writes differently (沉 → 沈, 堤 → 隄) and 15 common characters the page lacks (迹, 遍, 惭 ...). After it, 0.33% of the characters the checker looks up in train poems are still unknown (they are skipped, not failed).

## Data v2: 金/元/明/清 近体诗 (added 2026-12-01)
- Repo: [Werneror/Poetry](https://github.com/Werneror/Poetry), MIT license, ~853k poems (pre-Qin → modern), simplified, one CSV per era; rare characters were replaced by `?` there (those poems are dropped by the cleaner).
- We use 13 files (132 MB): 宋末元初, 金, 金末元初, 元, 元末明初, 明_1–4, 明末清初, 清_1, 清_2, 清末民国初. Re-download into `data/raw/werneror/`:
  ```bash
  mkdir -p data/raw/werneror && cd data/raw/werneror
  for f in 宋末元初 金 金末元初 元 元末明初 明_1 明_2 明_3 明_4 明末清初 清_1 清_2 清末民国初; do
    curl -sfLO "https://raw.githubusercontent.com/Werneror/Poetry/master/$(python3 -c 'import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))' "$f.csv")"; done
  ```
- Then `python -m preprocess.v2`; check the result against `data/MANIFEST.md` (rows + md5 of every file).

## Data v3 "Beyond Poems": classical prose (downloaded 2026-12-01; built by `python -m preprocess.prose`, used by `train.py --data v3`)
- [NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern), MIT license, commit `4e746ea9`; only the `古文原文` folder (327 books, 22,612 chapter files, 72.2M characters, simplified). Re-download:
  ```bash
  git clone --depth 1 --filter=blob:none --sparse https://github.com/NiuTrans/Classical-Modern.git data/raw/niutrans
  git -C data/raw/niutrans sparse-checkout set 古文原文
  ```
- 古文观止: already in `data/raw/chinese-poetry/蒙学/guwenguanzhi.json` (traditional; 222 essays, ~0.12M characters).
- 诗经 + 楚辞: from the same chinese-poetry repo, added to the sparse checkout: `git -C data/raw/chinese-poetry sparse-checkout add 诗经 楚辞` (`诗经/shijing.json`, `楚辞/chuci.json`).
- 周易 + 文选: from [殆知阁 daizhigev20](https://github.com/garychowcmu/daizhigev20) (no license stated; the texts are ancient and public domain; used for training only, not redistributed), into `data/raw/daizhige/`:
  ```bash
  mkdir -p data/raw/daizhige && cd data/raw/daizhige
  for p in "易藏/易经/周易.txt" "集藏/文总集/文选昭明文选.txt"; do
    curl -sfL -o "$(basename "$p")" "https://raw.githubusercontent.com/garychowcmu/daizhigev20/master/$(python3 -c 'import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))' "$p")"; done
  ```
  ⚠️ This 文选 file has 李善's commentary mixed into the text with no markers (e.g. 出师表 is interrupted by 孟子曰：…), so it can't be used as clean text. Not used. The plain 文选 comes from Wikisource instead (below).
- 文选: [Wikisource 《昭明文選》](https://zh.wikisource.org/wiki/昭明文選) (text public domain; page text CC BY-SA 4.0), downloaded 2026-12-01: 62 pages (卷1–60, 卷19續, 序) as raw wikitext into `data/raw/wikisource/wenxuan/`. 李善's commentary is marked as `{{*|…}}` templates there, so `preprocess/prose.py` removes it exactly → 391,132 characters of original text. Re-download: list the pages with the API (`action=query&list=allpages&apprefix=昭明文選/`), then fetch each with `action=raw` (one request per second).


## What the classical prose covers (moved from the README, 12-02)

**Classical prose: "功夫在诗外" ("the skill lies outside poetry")** (data v3 "Beyond Poems": broad reading before poetry, the way scholars learned). After cleaning and dedup: **55.5M characters** (NiuTrans 55.0M, 文选 *Selections of Refined Literature* 0.39M, 古文观止 *The Finest of Ancient Prose* 0.11M, 诗经 *Book of Songs*, 楚辞 *Songs of Chu*, 周易 *Book of Changes*); counts and every removal in [data/PROSE_REPORT.md](PROSE_REPORT.md). Prose is only training data: poem val/test stay exactly data v2, so every model is compared on the same poems.
| Group | Books | Source | License |
|---|---|---|---|
| 蒙学 (children's primers) | 三字经 *Three Character Classic*, 千字文 *Thousand Character Classic*, 百家姓 *Hundred Family Surnames*, 幼学琼林, 声律启蒙 and 笠翁对韵 (primers of rhyme and couplets) | NiuTrans, chinese-poetry | MIT |
| 经 (classics) | 诗经 *Book of Songs*, 周易 *Book of Changes*, 尚书 *Book of Documents*, 礼记 *Book of Rites*, 左传 / 公羊传 / 谷梁传 (three commentaries on the *Spring and Autumn Annals*), 论语 *Analects*, 孟子 *Mencius*, 中庸 *Doctrine of the Mean*, 大学 *Great Learning* | chinese-poetry, NiuTrans, Daizhige | MIT / see note |
| 史 (history) | 史记 *Records of the Grand Historian*, 汉书 / 后汉书 (*Book of Han* / *Later Han*), 三国志 *Records of the Three Kingdoms*, 资治通鉴 *Comprehensive Mirror for Aid in Government*, and the official dynastic histories (晋书, 旧唐书, 宋史, 明史 …) | NiuTrans | MIT |
| 子 (philosophers) | 老子 *Laozi*, 庄子 *Zhuangzi*, 荀子 *Xunzi*, 韩非子 *Han Feizi*, 墨子 *Mozi*, 世说新语 *A New Account of Tales of the World* … | NiuTrans | MIT |
| 集 (literature) | 楚辞 *Songs of Chu*, 文选 *Selections of Refined Literature*, 古文观止 *The Finest of Ancient Prose* | chinese-poetry, Wikisource | MIT / CC BY-SA (page text) |

- [NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern) (MIT): 327 classical books, 72.2M characters; novels and drama (红楼梦 *Dream of the Red Chamber*, 三国演义 *Romance of the Three Kingdoms* …, 16%) are left out.
- [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT): 诗经, 楚辞, 古文观止 (and the 蒙学 children's primers).
- [Wikisource 《昭明文選》](https://zh.wikisource.org/wiki/昭明文選): 文选 (the commentary by Li Shan 李善, 7th century, removed exactly; the text is public domain, the page text CC BY-SA 4.0).
- [殆知阁 Daizhige, daizhigev20](https://github.com/garychowcmu/daizhigev20): 周易. The text is ancient (public domain); the repo states no license for its digital files, so it is only used for training here, never redistributed.
- Dropped: 3 barely punctuated books (三朝北盟会编, 夷坚志, 册府元龟: two histories and a story collection) and 39 novels/dramas; 17,294 duplicate paragraphs; 1,197 paragraphs that quote a val/test poem.
