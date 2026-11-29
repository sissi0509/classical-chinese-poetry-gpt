"""Step 2: traditional -> simplified characters with OpenCC (phrase-aware, no LLM)."""
import opencc

_t2s = opencc.OpenCC("t2s")


def to_simplified(text):
    return _t2s.convert(text)


def simplify_poem(poem):
    return {**poem,
            "title": to_simplified(poem["title"]),
            "author": to_simplified(poem["author"]),
            "lines": [to_simplified(line) for line in poem["lines"]]}
