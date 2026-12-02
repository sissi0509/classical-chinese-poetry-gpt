"""Data v3 ("Beyond Poems", from 功夫在诗外): classical prose for broad reading, cleaned and deduplicated. Not combined with the poems here.

Her pipeline (PLAN.md "Data v3"): download -> clean -> dedup -> (later) decide how to combine.
Sources (see data/SOURCE.md), in priority order: the first copy of a text wins in dedup.
  诗经, 楚辞 (chinese-poetry) -> 周易 (Daizhige) -> 古文观止 (chinese-poetry 蒙学) -> NiuTrans 古文原文 (327 books)
Left out: novels and drama (白话, her call), 3 books with almost no punctuation, Daizhige's 文选 (commentary mixed in).

Output: data/prose/prose.jsonl (one document per line: source, book, title, paragraphs) + data/PROSE_REPORT.md
Usage (from the repo root):  .venv/bin/python -m preprocess.prose
"""
import json
import re
from collections import Counter
from pathlib import Path

from preprocess.clean import VARIANT_NOTE
from preprocess.common import HAN, han_only
from preprocess.simplify import to_simplified
from split import data_paths, load_split

RAW = Path("data/raw")
OUT = Path("data/prose/prose.jsonl")
REPORT = Path("data/PROSE_REPORT.md")
NOVELS_AND_DRAMA = {"红楼梦", "三国演义", "水浒传", "儒林外史", "封神演义", "东周列国志", "镜花缘", "老残游记", "官场现形记",
                    "海上花列传", "孽海花", "济公全传", "三侠五义", "绿野仙踪", "花月痕", "初刻拍案惊奇", "二刻拍案惊奇",
                    "三刻拍案惊奇", "十二楼", "醒世恒言", "警世通言", "喻世明言", "东游记", "南游记", "北游记", "三遂平妖传",
                    "南北史演义", "狄公案", "何典", "浮生六记", "长生殿", "牡丹亭", "隋唐演义", "杨家将", "西厢记", "桃花扇",
                    "聊斋志异", "阅微草堂笔记", "剪灯新话"}
UNPUNCTUATED = {"三朝北盟会编", "夷坚志", "册府元龟"}
EXCLUDED_BOOKS = NOVELS_AND_DRAMA | UNPUNCTUATED
DROP_MARKS = re.compile(r"[“”‘’「」『』《》〈〉·\s　]")       # quotes, book-title marks, spaces (NiuTrans left spaces for quotes)
SENTENCE_END = re.compile(r"[。！？；]")
MIN_HAN = 8                                                   # shorter = a heading ("卷一"), not prose


def join_wrapped(lines):
    """Daizhige hard-wraps every ~60 characters, even mid-sentence: join a line to the next one
    until it ends a sentence. Returns paragraphs without the full-width indent."""
    paragraphs, buf = [], ""
    for line in lines:
        line = line.strip("　 \t\r\n")
        if not line:
            continue
        buf += line
        if re.search(r"[。！？；”」』]$", buf):
            paragraphs.append(buf)
            buf = ""
    if buf:
        paragraphs.append(buf)
    return paragraphs


def clean_paragraph(text):
    """-> simplified paragraph with only Chinese characters and ，。！？；：、 kept, or None if unusable."""
    while VARIANT_NOTE.search(text):
        text = VARIANT_NOTE.sub("", text)
    text = DROP_MARKS.sub("", to_simplified(text))
    if re.search(r"[□○■�]", text) or "?" in text:
        return None
    text = text.replace(",", "，").replace(";", "；").replace(":", "：").replace("!", "！")
    if len(han_only(text)) < MIN_HAN:
        return None
    if re.search(f"[^{HAN}，。！？；：、]", text):
        text = re.sub(f"[^{HAN}，。！？；：、]", "", text)      # stray symbols (digits, brackets) go
    return text


def sentences(paragraph):
    """Sentences as Chinese characters only, so the same sentence matches across editions' punctuation."""
    return [s for s in (han_only(p) for p in SENTENCE_END.split(paragraph)) if s]


def dedup_prose(docs, overlap=0.5):
    """Drop a paragraph when more than `overlap` of its characters are in sentences seen before
    (in an earlier document or source). Collections (古文观止, 文选) copy from 左传, 史记 ... and split
    paragraphs differently, so sentences are compared, not whole paragraphs. -> (kept docs, paragraphs removed)."""
    seen, kept, removed = set(), [], 0
    for d in docs:
        paragraphs = []
        for p in d["paragraphs"]:
            sents = sentences(p)
            total = sum(len(s) for s in sents) or 1
            dup = sum(len(s) for s in sents if len(s) >= 4 and s in seen)
            if dup / total > overlap:
                removed += 1
                continue
            seen.update(s for s in sents if len(s) >= 4)
            paragraphs.append(p)
        if paragraphs:
            kept.append({**d, "paragraphs": paragraphs})
    return kept, removed


def leaked(paragraph, held_out_poems, min_lines=2):
    """True if the paragraph contains at least `min_lines` lines of one val/test poem (a quoted poem)."""
    text = han_only(paragraph)
    return any(sum(line in text for line in p["lines"]) >= min_lines for p in held_out_poems)


def load_niutrans(folder=RAW / "niutrans/古文原文"):
    for path in sorted(Path(folder).glob("**/text.txt")):
        book = path.relative_to(folder).parts[0]
        if book in EXCLUDED_BOOKS:
            continue
        title = "/".join(path.relative_to(folder).parts[1:-1])
        yield {"source": "niutrans", "book": book, "title": title,
               "paragraphs": [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]}


def load_poetry_json(path, book):
    for p in json.loads(Path(path).read_text(encoding="utf-8")):
        yield {"source": "chinese-poetry", "book": book, "title": p.get("title", ""),
               "paragraphs": ["".join(p["content"])]}


def load_guwenguanzhi(path=RAW / "chinese-poetry/蒙学/guwenguanzhi.json"):
    for volume in json.loads(Path(path).read_text(encoding="utf-8"))["content"]:
        for piece in volume["content"]:
            yield {"source": "chinese-poetry", "book": "古文观止", "title": piece["chapter"],
                   "paragraphs": piece["paragraphs"]}


def load_zhouyi(path=RAW / "daizhige/周易.txt"):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    yield {"source": "daizhige", "book": "周易", "title": "周易", "paragraphs": join_wrapped(lines)}


def strip_templates(text):
    """Remove every {{...}} (including nested ones, e.g. 李善's commentary {{*|...}})."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
        elif text.startswith("}}", i) and depth:
            depth -= 1
            i += 2
        else:
            if not depth:
                out.append(text[i])
            i += 1
    return "".join(out)


def parse_wenxuan(wikitext):
    """One Wikisource page of 《昭明文選》 -> pieces [{title, paragraphs}]. 李善's notes are {{*|...}}
    templates, so they are removed exactly; [[link|shown]] keeps the shown text; a piece starts at "== title ==" """
    text = strip_templates(wikitext)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)      # [[作者:孔融|孔文舉]] -> 孔文舉
    text = re.sub(r"<[^>]+>", "", text)                                 # <div ...>, <br> ...
    pieces, current = [], None
    for line in text.splitlines():
        m = re.match(r"^==\s*([^=]+?)\s*==\s*$", line)
        if m:
            current = {"title": m.group(1), "paragraphs": []}
            pieces.append(current)
        elif current is not None and line.strip("　 ") and not line.startswith((";", "=")):
            current["paragraphs"].append(line.strip("　 "))
    return [p for p in pieces if p["paragraphs"]]


def load_wenxuan(folder=RAW / "wikisource/wenxuan"):
    for path in sorted(Path(folder).glob("*.wiki")):
        for piece in parse_wenxuan(path.read_text(encoding="utf-8")):
            yield {"source": "wikisource", "book": "文选", "title": f"{path.stem}/{piece['title']}",
                   "paragraphs": piece["paragraphs"]}


def load_all():
    """In priority order: the first copy wins in dedup."""
    yield from load_poetry_json(RAW / "chinese-poetry/诗经/shijing.json", "诗经")
    yield from load_poetry_json(RAW / "chinese-poetry/楚辞/chuci.json", "楚辞")
    yield from load_zhouyi()
    yield from load_guwenguanzhi()
    yield from load_wenxuan()
    yield from load_niutrans()


def main():
    docs, dropped = [], 0
    for d in load_all():
        paragraphs = [c for c in map(clean_paragraph, d["paragraphs"]) if c]
        dropped += len(d["paragraphs"]) - len(paragraphs)
        if paragraphs:
            docs.append({**d, "paragraphs": paragraphs})
    kept, removed = dedup_prose(docs)
    split_dir = data_paths("v2")[0]
    _, val, test = load_split(split_dir)
    held_out = val + test
    lines = {l for p in held_out for l in p["lines"]}
    leaks = 0
    for d in kept:                      # fast pre-filter: only paragraphs containing some held-out line
        safe = []
        for p in d["paragraphs"]:
            text = han_only(p)
            if any(text[i:i + 5] in lines or text[i:i + 7] in lines for i in range(len(text) - 4)) and leaked(p, held_out):
                leaks += 1
            else:
                safe.append(p)
        d["paragraphs"] = safe
    kept = [d for d in kept if d["paragraphs"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in kept)

    chars = Counter()
    for d in kept:
        chars[d["book"] if d["source"] != "niutrans" else "NiuTrans (327 books − excluded)"] += sum(len(han_only(p)) for p in d["paragraphs"])
    report = ["# Prose report (data v3, \"Beyond Poems\")", "",
              f"- documents kept: {len(kept):,}; paragraphs dropped in cleaning: {dropped:,}; "
              f"removed as duplicates: {removed:,}; removed for quoting a val/test poem: {leaks:,}",
              f"- excluded books: {len(EXCLUDED_BOOKS)} (novels/drama + 3 unpunctuated)", "",
              "| source | Chinese characters |", "|---|---|"]
    report += [f"| {k} | {v:,} |" for k, v in chars.most_common()]
    report.append(f"| **total** | **{sum(chars.values()):,}** |")
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
