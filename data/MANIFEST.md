# Data manifest

Rebuild: `prepare_data.py` (v1), then `python -m preprocess.v2` (v2), then `python -m preprocess.prose` (v3 prose), then `python -m preprocess.v3` (vocab v3). Matching md5 = the same data.

| file | rows | md5 |
|---|---|---|
| `data/split/train.jsonl` | 180,926 | `3ef6786edb8abe38cd1c03d009fd1f7c` |
| `data/split/val.jsonl` | 22,617 | `1817b6a5287a7431b8cd63fd88ba05f8` |
| `data/split/test.jsonl` | 22,617 | `5602f4dd4f6b17363cacda09b5b8115f` |
| `data/vocab.json` | 1 | `2df916a901883852334c347a23b160e8` |
| `data/split_v2/train.jsonl` | 400,470 | `101feaae62bd1112ab90c31845bfc89a` |
| `data/split_v2/val.jsonl` | 50,060 | `9d7746de6b303d6bd1926e7beab303cc` |
| `data/split_v2/test.jsonl` | 50,060 | `5081c2569c4737a716c551407b820d76` |
| `data/split_v2/new_val.jsonl` | 27,443 | `57b4daf27a4478b2423b7017caa9417b` |
| `data/split_v2/new_test.jsonl` | 27,443 | `954e679c83efae04de6d3355961c79c8` |
| `data/vocab_v2.json` | 1 | `5d15139dbc17ace7d2e1d13cede9f668` |
| `data/prose/prose.jsonl` | 19,464 | `a615dc980caee49de8a04d950429f74e` |
| `data/vocab_v3.json` | 1 | `f1b40b617e310cabf80484bdd0485eeb` |

## v2 build
- new CSV rows: 431,042 → 近体 after clean: 282,950 (dropped: {'line_count': 132302, 'line_length': 11046, 'missing_char': 3988, 'other_symbol': 756})
- removed as duplicates of v1 or of each other: 8,520 → new poems kept: 274,430 (jin 1,923 ming 182,285 qing 66,130 yuan 24,092)
- vocab: v1 9,813 → v2 11,260 characters (v1 ids unchanged)
- v2 train: 400,470 poems = v1 180,926 + new 219,544
- v2 val: 50,060 poems = v1 22,617 + new 27,443
- v2 test: 50,060 poems = v1 22,617 + new 27,443
