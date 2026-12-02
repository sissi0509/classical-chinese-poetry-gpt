# DeepSeek as judge: how to run it by hand

Same 250 blind poems and the same prompt (`judge/PROMPT.md`) that Claude and Qwen judged, split into 5 batches of 50 (the same split as Claude's `scores_claude/batch1–5`).

1. Open https://chat.deepseek.com. Pick one mode and keep it for all 5 batches (default, or DeepThink; write down which).
2. **New chat for every batch** (so batch 2 can't be influenced by batch 1, like the fresh helpers Claude used).
3. Paste the whole content of `batch1.txt` and send.
4. Copy DeepSeek's whole answer into `judge/scores_deepseek/batch1.txt` (fences or extra text are fine, the script cleans them).
5. If an answer stops early (fewer than 50 lines), type "continue" in the same chat and copy the rest into the same file.
6. Repeat for batches 2–5.

Then: compare with Claude and Qwen (Claude Code runs `judge.analyze` on `scores_deepseek`).
