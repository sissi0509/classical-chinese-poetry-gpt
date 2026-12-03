You are judging 藏头诗 (acrostic poems): the first character of each line was forced to spell a head, e.g. 春江花月. Read judge/PROMPT.md first: its rubric (sense, coherence, imagery, feeling; 1-10 each) applies unchanged. Form (line length, rhyme, 平仄) is checked elsewhere, so ignore it. Do not punish a poem just because the head characters are unusual, but do score lines that become nonsense around them as nonsense.

What is different here: the poems come in **groups**. Each group starts with a header line `## K… · head XXXX` and has 8 poems written for that same head.

For each group:
1. Score each poem **on its own** with the rubric, as if you saw it alone. Write its reason first, then the numbers.
2. Then **rank** the 8 poems of the group from best (1) to worst (8). Give equal ranks only to poems with identical text.
3. After the group's 8 poem lines, write one line explaining the ranking: why the best beat the rest and what sank the worst (1-3 sentences).

Answer with JSON lines only, nothing else, in this order for each group: the 8 poem lines (in the order the poems appear), then the group line.

{"id": "H0001", "reason": "one or two sentences", "recognised": false, "sense": 6, "coherence": 5, "imagery": 6, "feeling": 5, "rank": 3}
{"group": "K001", "head": "春江花月", "ranking_reason": "1-3 sentences"}
