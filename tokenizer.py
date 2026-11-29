"""T2: character-level tokenizer. One Chinese character = one token.

Poems become training text like this (one poem per line):
    床前明月光，疑是地上霜。举头望明月，低头思故乡。\n
"，" ends odd lines, "。" ends even lines, and "\n" ends the poem, so the model
learns the shape and generation can stop at "\n". No other special tokens needed.

Usage (from the repo root):  .venv/bin/python tokenizer.py
→ builds data/vocab.json from data/poems.jsonl and prints vocab stats.
"""
import json
from collections import Counter
from pathlib import Path


def poem_to_text(poem):
    parts = [line + ("，" if i % 2 == 0 else "。") for i, line in enumerate(poem["lines"])]
    return "".join(parts) + "\n"


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_texts(cls, texts):
        return cls(sorted(set("".join(texts))))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {''.join(unknown)}")
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)

    def save(self, path):
        Path(path).write_text(json.dumps({"chars": self.chars}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["chars"])


def main():
    poems = [json.loads(line) for line in open("data/poems.jsonl", encoding="utf-8")]
    texts = [poem_to_text(p) for p in poems]
    tok = CharTokenizer.from_texts(texts)
    tok.save("data/vocab.json")

    counts = Counter("".join(texts))
    total = sum(counts.values())
    ranked = [n for _, n in counts.most_common()]
    print(f"poems: {len(poems):,}   tokens: {total:,}   vocab size: {tok.vocab_size:,} (Tiny Shakespeare: 65)")
    print("most common:", " ".join(f"{c!r}:{n:,}" for c, n in counts.most_common(12)))
    for k in (1000, 3000, 5000):
        print(f"top {k:,} characters cover {sum(ranked[:k]) / total:.2%} of all tokens")
    for n in (1, 2, 5):
        print(f"characters seen <= {n} times: {sum(v <= n for v in counts.values()):,}")
    print("example:", texts[0], end="")
    print("encoded:", tok.encode(texts[0])[:12], "...")
    print("saved data/vocab.json")


if __name__ == "__main__":
    main()
