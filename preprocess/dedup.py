"""Step 4: remove exact duplicates, then near-duplicates (>= 80% similar, or >= 70% by the same author).

Comparing every pair of ~230k poems is ~10^10 comparisons, so we only compare
candidate pairs: poems that share at least one identical line.
"""
from collections import defaultdict
from difflib import SequenceMatcher

THRESHOLD = 0.8               # different authors: must be >= 80% similar
SAME_AUTHOR_THRESHOLD = 0.7   # same author: a revised version can differ more (蔡襄《上元应制》 vs 《上元进诗》: 0.786)
MAX_LINE_FREQ = 50   # lines shared by more poems than this are stock phrases; don't use them to find candidates


def similarity(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


class Matcher:
    """Finds whether a poem matches one already added (exact text, or a near-duplicate)."""

    def __init__(self, threshold=THRESHOLD, same_author_threshold=SAME_AUTHOR_THRESHOLD):
        self.threshold = threshold
        self.same_author_threshold = same_author_threshold
        self.items = []
        self.by_text = {}
        self.by_line = defaultdict(list)

    def add(self, item, lines):
        idx = len(self.items)
        self.items.append(("".join(lines), item))
        self.by_text.setdefault("".join(lines), idx)
        for line in set(lines):
            self.by_line[line].append(idx)
        return idx

    def find(self, lines, author=None):
        """Return (index, similarity) of the best match, or (None, best score).

        A candidate by the same author only needs SAME_AUTHOR_THRESHOLD; others need THRESHOLD.
        """
        text = "".join(lines)
        if text in self.by_text:
            return self.by_text[text], 1.0
        candidates = set()
        for line in set(lines):
            postings = self.by_line.get(line, [])
            if len(postings) <= MAX_LINE_FREQ:
                candidates.update(postings)
        best, best_score = None, 0.0
        for idx in candidates:
            score = similarity(text, self.items[idx][0])
            other = self.items[idx][1]
            same_author = author is not None and isinstance(other, dict) and other.get("author") == author
            needed = self.same_author_threshold if same_author else self.threshold
            if score >= needed and score > best_score:
                best, best_score = idx, score
        if best is not None:
            return best, best_score
        return None, 0.0


def dedup(poems):
    """Keep the first copy of each poem; if a removed copy was curated, mark the kept copy curated.

    Returns (kept, removed) where removed rows say what they matched.
    """
    matcher = Matcher()
    kept, removed = [], []
    for poem in poems:
        idx, score = matcher.find(poem["lines"], poem.get("author"))
        if idx is None:
            matcher.add(poem, poem["lines"])
            kept.append(poem)
        else:
            if poem.get("curated"):
                matcher.items[idx][1]["curated"] = True   # a curated copy makes the kept copy curated
            removed.append({"poem": poem, "kept": matcher.items[idx][1], "similarity": round(score, 3)})
    return kept, removed
