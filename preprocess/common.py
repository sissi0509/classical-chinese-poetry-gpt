"""Shared helpers: what counts as a Chinese character, line splitting, JSONL I/O."""
import json
import re
from pathlib import Path

# All CJK ideograph blocks, so rare characters (e.g. 䍦 in Extension A) count as Chinese.
HAN = r"㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f"
HAN_LINE = re.compile(f"[{HAN}]+")
LINE_BREAKS = re.compile(r"[，。！？；：、,.!?;:]")


def split_lines(text):
    """Split poem text into lines at punctuation, dropping empty pieces."""
    return [line for line in LINE_BREAKS.split(text) if line]


def han_only(text):
    """Keep only Chinese characters (used to compare poems, ignoring punctuation)."""
    return "".join(re.findall(f"[{HAN}]", text))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
