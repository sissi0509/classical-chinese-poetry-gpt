"""Step 3: remove editorial marks, then keep only 绝句/律诗 shapes (4 or 8 lines of 5 or 7 characters)."""
import re

from preprocess.common import HAN_LINE, split_lines

VARIANT_NOTE = re.compile(r"[（(〔][^（）()〔〕]*[）)〕]")   # （一作「東風細雨」）: another edition's wording; 〔圜钟为宫〕: music key
EDITOR_FILL = re.compile(r"\[([^\[\]]*)\]")         # [爽]: a lost character the editors filled in
MISSING = re.compile(r"[□○{}]")                     # □ ○ = lost character; {𥫗/戢} = no Unicode character exists
QUOTES = re.compile(r"[「」『』《》·]")


def clean_poem(poem):
    """Return (cleaned poem, None) or (None, drop reason)."""
    text = "".join(poem["lines"])
    while VARIANT_NOTE.search(text):          # innermost notes first, so nested notes disappear too
        text = VARIANT_NOTE.sub("", text)
    text = re.split(r"[（(〔]", text)[0]       # an unclosed note runs to the end (trailing source notes)
    if MISSING.search(text):
        return None, "missing_char"
    text = EDITOR_FILL.sub(r"\1", text)
    text = QUOTES.sub("", text)
    lines = split_lines(text)
    if not all(HAN_LINE.fullmatch(line) for line in lines):
        return None, "other_symbol"
    if len(lines) not in (4, 8):
        return None, "line_count"
    lengths = {len(line) for line in lines}
    if len(lengths) != 1 or lengths.pop() not in (5, 7):
        return None, "line_length"
    return {**poem, "lines": lines}, None
