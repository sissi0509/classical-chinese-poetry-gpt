"""Prompts for a large pretrained model (base, not chat): a page that looks like a poetry book.

Page = one header line, then 4 real example poems (no titles, one poem per line, a blank line after each),
then the model writes the next poem. Examples are little-known train poems (curated anthology poems excluded,
so the page doesn't cue "recite the classics"), a different random 4 per prompt (fixed seeds).
Free poems: one example per form, shuffled, so the model picks the form itself. 藏头诗 (acrostic poems):
four 七绝 examples, then the same forcing rule as our own model (Sampler.acrostic): the head characters and
the punctuation are written for the model; it fills the other characters, one Chinese character at a time.
"""
import re

from judge.copies import verse_lines
from tokenizer import poem_to_text

HEADER = "以下是我新写的近体诗：\n\n"          # "below are recent-style poems I newly wrote"
FORMS = ("五绝", "五律", "七绝", "七律")
MAX_LINES = 8
HAN = re.compile(r"[一-鿿]")


def form(poem):
    """-> "五绝" / "五律" / "七绝" / "七律", or None for any other shape."""
    lines = poem["lines"]
    if len(lines) not in (4, 8) or len({len(l) for l in lines}) != 1 or len(lines[0]) not in (5, 7):
        return None
    return ("五" if len(lines[0]) == 5 else "七") + ("绝" if len(lines) == 4 else "律")


def example_pool(poems):
    """-> {form: [poems]}: the poems that may be examples (one of the 4 forms, not curated/famous)."""
    pool = {f: [] for f in FORMS}
    for p in poems:
        f = form(p)
        if f and not p.get("curated"):
            pool[f].append(p)
    return pool


def page(examples):
    return HEADER + "".join(poem_to_text(p) + "\n" for p in examples)


def free_page(pool, rng):
    """One random example per form, in random order."""
    examples = [rng.choice(pool[f]) for f in FORMS]
    rng.shuffle(examples)
    return page(examples)


def acrostic_page(pool, rng, n=4):
    return page(rng.sample(pool["七绝"], n))


def cut_poem(text):
    """The model's continuation -> its first poem: up to the first line break, at most MAX_LINES lines."""
    text = text.lstrip("\n").split("\n", 1)[0].strip()
    ends = [m.end() for m in re.finditer(r"[，。！？；]", text)]
    return text[:ends[MAX_LINES - 1]] if len(ends) > MAX_LINES else text


def single_char_ids(decode, vocab_size):
    """Token ids that decode to exactly one Chinese character (allowed while filling an acrostic line)."""
    out = []
    for i in range(vocab_size):
        s = decode(i)
        if s and len(s) == 1 and HAN.match(s):
            out.append(i)
    return out


def acrostic(head, next_char, line_len=7):
    """藏头诗: line i starts with head[i]; next_char(poem so far) -> one Chinese character.
    Same rule as Sampler.acrostic: heads and ，/。 are forced, the model fills line_len - 1 characters per line."""
    text = ""
    for i, h in enumerate(head):
        text += h
        for _ in range(line_len - 1):
            text += next_char(text)
        last = i == len(head) - 1
        text += "，" if i % 2 == 0 and not last else "。"
    return text


def copied_from_page(poem_text, page_text):
    """How many lines of the poem appear word for word among the page's example lines."""
    seen = set(verse_lines(page_text[len(HEADER):]))
    return sum(line in seen for line in verse_lines(poem_text))
