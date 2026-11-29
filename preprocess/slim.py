"""Step 1: keep only title, author, dynasty, lines (+ curated) from the raw JSON files.

Two sources are merged here, before any cleaning:
- the main set (全唐诗 folder: every Tang and Song 诗), curated = False
- the anthologies 唐诗三百首 + 千家诗 (Tang/Song poems only), curated = True
Dedup later keeps one copy of each poem; if any copy was curated, the kept one is curated.
"""
import json
import re
from pathlib import Path

DYNASTIES = {"唐": "tang", "宋": "song"}


def slim(title, author, dynasty, lines, curated):
    return {"title": title, "author": author, "dynasty": dynasty, "lines": lines, "curated": curated}


def load_raw(folder):
    folder = Path(folder)
    for dynasty in ("tang", "song"):
        files = sorted(folder.glob(f"poet.{dynasty}.*.json"), key=lambda f: int(f.name.split(".")[2]))
        for f in files:
            for p in json.loads(f.read_text(encoding="utf-8")):
                yield slim(p.get("title", ""), p.get("author", ""), dynasty, p.get("paragraphs", []), False)


def load_anthologies(raw):
    raw = Path(raw)
    for p in json.loads((raw / "全唐诗/唐诗三百首.json").read_text(encoding="utf-8")):
        yield slim(p["title"], p["author"], "tang", p["paragraphs"], True)

    qjs = json.loads((raw / "蒙学/qianjiashi.json").read_text(encoding="utf-8"))
    for section in qjs["content"]:
        for p in section["content"]:
            match = re.match(r"（(.)）(.*)", p["author"])        # "（唐）孟浩然" -> 唐, 孟浩然
            if not match or match.group(1) not in DYNASTIES:
                continue                                        # skip Ming poems and unknown dynasties
            dynasty, author = DYNASTIES[match.group(1)], match.group(2)
            if isinstance(p["paragraphs"][0], str):
                yield slim(p["chapter"], author, dynasty, p["paragraphs"], True)
            else:                                               # multi-part poem: 其一, 其二 …
                for part in p["paragraphs"]:
                    yield slim(f"{p['chapter']} {part['subchapter']}", author, dynasty, part["paragraphs"], True)
