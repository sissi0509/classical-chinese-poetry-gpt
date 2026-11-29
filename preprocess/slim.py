"""Step 1: keep only title, author, dynasty and lines from the raw JSON files."""
import json
from pathlib import Path


def load_raw(folder):
    folder = Path(folder)
    for dynasty in ("tang", "song"):
        files = sorted(folder.glob(f"poet.{dynasty}.*.json"), key=lambda f: int(f.name.split(".")[2]))
        for f in files:
            for p in json.loads(f.read_text(encoding="utf-8")):
                yield {"title": p.get("title", ""), "author": p.get("author", ""),
                       "dynasty": dynasty, "lines": p.get("paragraphs", [])}
