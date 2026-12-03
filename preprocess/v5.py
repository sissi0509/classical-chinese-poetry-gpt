"""Data v5 "same size" (12-02): v1 poems + a fixed sample of the v3 prose, exactly as big as what v2 added.

v2 = v1 + 10,908,416 characters of new (金/元/明/清) poems. v5 = v1 + 10,908,416 characters of classical prose
instead, so v5 and v2 are the same size and differ only in what the extra data is. Training uses the v3 code path
(<POEM>/<PROSE> tags, pure windows) with the v1 poem split and the v3 vocabulary (train.py --data v5).

The sample: whole texts (chapters) in a fixed random order, until the target is reached; the last text is cut at a
paragraph boundary. Paragraphs are never cut, and a text's paragraphs stay together and in order. The v3 prose was
already checked against the poem val/test sets, so a sample of it is clean too.

Usage (from the repo root): .venv/bin/python -m preprocess.v5   -> prints the sample size and the proportional poem share
"""
import json
import random

from preprocess.v3 import MAX_PIECE, PROSE_FILE, chunk_paragraph

V5_PROSE_CHARS = 19_266_414 - 8_357_998          # v2 train characters - v1 train characters = what v2 added
SEED = 5


def sample_records(records, target_chars, seed=SEED):
    """Whole texts in a fixed random order until target_chars is reached (the last one cut at a paragraph)."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    picked, total = [], 0
    for i in order:
        paragraphs = []
        for p in records[i]["paragraphs"]:
            paragraphs.append(p)
            total += len(p)
            if total >= target_chars:
                break
        picked.append({**records[i], "paragraphs": paragraphs})
        if total >= target_chars:
            break
    return picked


def prose_pieces_v5(path=PROSE_FILE, target_chars=V5_PROSE_CHARS, seed=SEED, max_len=MAX_PIECE):
    """Like preprocess.v3.prose_pieces, but only over the v5 sample: pieces of <= max_len characters, and only a
    paragraph's last piece ends with "\\n"."""
    records = [json.loads(line) for line in open(path, encoding="utf-8")]
    for r in sample_records(records, target_chars, seed):
        for paragraph in r["paragraphs"]:
            pieces = chunk_paragraph(paragraph, max_len)
            yield from pieces[:-1]
            yield pieces[-1] + "\n"


def main():
    from split import data_paths, load_split
    from tokenizer import poem_to_text
    records = [json.loads(line) for line in open(PROSE_FILE, encoding="utf-8")]
    picked = sample_records(records, V5_PROSE_CHARS)
    chars = sum(len(p) for r in picked for p in r["paragraphs"])
    pieces = list(prose_pieces_v5())
    prose_tokens = sum(len(p) for p in pieces) + len(pieces)                  # + one tag per piece
    train = load_split(data_paths("v1")[0])[0]
    poem_tokens = sum(len(poem_to_text(p)) for p in train) + len(train)      # + one tag per poem
    books = {r.get("book") for r in picked}
    print(f"v5 prose sample: {len(picked):,} of {len(records):,} texts, {len(books):,} books, {chars:,} characters "
          f"(target {V5_PROSE_CHARS:,}), {len(pieces):,} pieces")
    print(f"tokens: v1 poems {poem_tokens:,} + prose {prose_tokens:,}  ->  proportional poem share "
          f"--poem-frac {poem_tokens / (poem_tokens + prose_tokens):.3f}")


if __name__ == "__main__":
    main()
