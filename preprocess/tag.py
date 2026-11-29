"""Step 5: mark poems that appear in the curated anthologies (唐诗三百首, 千家诗)."""
from preprocess.common import han_only, split_lines
from preprocess.dedup import Matcher
from preprocess.simplify import to_simplified


def tag_curated(poems, anthology):
    """anthology: list of poems, each a list of raw (traditional, punctuated) lines.

    Uses the same matcher as dedup. Returns (poems with a `curated` field, number of anthology poems found).
    """
    matcher = Matcher()
    for i, poem in enumerate(poems):
        matcher.add(i, poem["lines"])
    curated = set()
    for raw_lines in anthology:
        lines = [han_only(line) for line in split_lines(to_simplified("".join(raw_lines)))]
        idx, _ = matcher.find([line for line in lines if line])
        if idx is not None:
            curated.add(matcher.items[idx][1])
    tagged = [{**poem, "curated": i in curated} for i, poem in enumerate(poems)]
    return tagged, len(curated)
