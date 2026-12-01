"""T4 data: the 平水韵 rhyme table (106 rhyme groups), for the form checker.

Source: Wikisource 《平水韻》 (public domain; see data/SOURCE.md). The page has 5 sections
(上平聲, 下平聲 = 平; 上聲, 去聲, 入聲 = 仄); each rhyme group is a heading like "上平聲一{{++|東}}"
followed by paragraphs of its characters (some start with 【詞】 or 【辭】: extra characters, kept).

Usage (from the repo root):
    .venv/bin/python -m preprocess.pingshui      # data/raw/pingshui/pingshui.wiki -> data/pingshui.json
Download the page first (see data/SOURCE.md).
"""
import json
import re
from pathlib import Path

from preprocess.simplify import _t2s

RAW = Path("data/raw/pingshui/pingshui.wiki")
TABLE = Path("data/pingshui.json")
EXTRA = Path("data/pingshui_extra.json")      # hand-written: variant forms + characters the page lacks
HEADING = re.compile(r"^(上平|下平|上|去|入)聲(\S+?)\{\{\+\+\|(.)\}\}")


def parse_wikitext(text):
    """-> {group name: {"tone": "平" or "仄", "chars": its characters}}, in page order.
    Each character is converted to simplified one by one and kept next to its traditional original,
    since some poems keep traditional forms (乾, 簷). Two originals that become one (髮, 發 -> 发)
    give 发 once."""
    groups, current = {}, None
    for line in text.splitlines():
        line = line.strip()
        m = HEADING.match(line)
        if m:
            part, number, rhyme = m.groups()
            current = _t2s.convert(f"{part}{number}{rhyme}")          # e.g. 上平一东, 下平十二侵, 入一屋
            groups[current] = {"tone": "平" if part in ("上平", "下平") else "仄", "chars": ""}
        elif current and line and not line.startswith(("=", "{{", "[[")):
            for ch in re.sub(r"【.*?】", "", line):
                for form in (_t2s.convert(ch), ch):
                    if form not in groups[current]["chars"]:
                        groups[current]["chars"] += form
    return groups


def load_table(path=TABLE, groups=None, extra=EXTRA):
    """-> {character: [(group, tone), ...]}. A character in several groups (多音字) has several readings.
    extra (data/pingshui_extra.json): "variants" = a form the page writes differently (沉 -> 沈) gets the
    readings of that form; "added" = characters with no form on the page, with their groups."""
    if groups is None:
        groups = json.loads(Path(path).read_text(encoding="utf-8"))
    table = {}
    for name, g in groups.items():
        for ch in g["chars"]:
            table.setdefault(ch, []).append((name, g["tone"]))
    if extra:
        more = json.loads(Path(extra).read_text(encoding="utf-8"))
        tone = {name: g["tone"] for name, g in groups.items()}
        for variant, target in more["variants"].items():
            if target in table and variant not in table:
                table[variant] = list(table[target])
        for ch, names in more["added"].items():
            if ch not in table and all(n in tone for n in names):
                table[ch] = [(n, tone[n]) for n in names]
    return table


def main():
    groups = parse_wikitext(RAW.read_text(encoding="utf-8"))
    TABLE.write_text(json.dumps(groups, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    table = load_table(groups=groups, extra=None)
    many = sum(len({t for _, t in r}) > 1 for r in table.values())
    print(f"{len(groups)} rhyme groups, {len(table):,} characters ({many:,} can be both 平 and 仄) -> {TABLE}")


if __name__ == "__main__":
    main()
