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
