# gushici-gpt 古诗词 GPT

A small GPT I build from scratch that writes classical Chinese poems. It starts with **唐诗** (Tang poems), and 宋词 may come later (one tag per 词牌).

It grows out of [build-gpt](https://github.com/sissi0509/build-gpt), my code-along of Andrej Karpathy's *Let's build GPT*. I'm using the same transformer here, with one Chinese character per token instead of one English letter.

## Why character-level
- In classical Chinese, one character is usually one word.
- Poem rules are counted in characters: 5 or 7 per line, rhyme on the last character, a given first character for 藏头诗. With one token per character, all of these are easy to check and to enforce while generating.
- Big models like DeepSeek use byte-level BPE (common words merge into one token). That works for general text, but one token could then cross a line boundary in a poem.

## Roadmap
| Version | What it does | Status |
|---|---|---|
| v1 | Writes Tang-style 绝句 / 律诗 (no prompt) + a form checker that scores line length, line count, rhyme | planned |
| v2 | Writes on a classical subject (`<题>秋月<诗>…`) and 藏头诗 (forced first characters) | — |
| v3 | Poet style (`<李白>`), and a modern subject turned into classical keywords by a big LLM | — |
| later | KV cache (measure the speedup) · LoRA fine-tune of a small pretrained model (Qwen) to compare · DPO / RL with a code-checked reward (rhyme, 平仄) | — |

Details and per-task review checklists: [PLAN.md](PLAN.md).

## Data
[chinese-poetry/chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) (MIT license): about 55,000 Tang poems in JSON.
