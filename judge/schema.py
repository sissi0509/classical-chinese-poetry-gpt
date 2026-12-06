"""Check every LLM-judge answer against a fixed shape (Pydantic) before any analysis uses it.

The judges are Claude subagents that write files, so the format can't be forced while they write. It is checked
afterwards: a bad line is reported by file and line, and those poems go back to a judge.

Answer types:
  PoemScore       {"id", "reason", "recognised", "sense", "coherence", "imagery", "feeling"}, scores 1-10
  RankedScore     the same + "rank" (grouped rounds: rank inside the group, 1 = best)
  GroupReason     {"group", "head", "ranking_reason"} (one line per group in the grouped rounds)
  续写 picks       text blocks `## X05` / best / worst / middle better / why (letters A-D)
Whole-file checks: no id scored twice; in grouped rounds each group's ranks are 1..n once each (groups from the
round's testset.jsonl).

Usage (from the repo root):
    .venv/bin/python -m judge.schema                     # every judge score folder under judge/
    .venv/bin/python -m judge.schema DIR [DIR ...]       # chosen folders (*.jsonl scores, or scores_b*.txt for 续写)
"""
import json
import re
import sys
from pathlib import Path
from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

Score = Annotated[int, Field(ge=1, le=10)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")      # no "yes" for true, no 6.5 for 6, no unknown fields


class PoemScore(Strict):
    id: Text
    reason: Text
    recognised: bool
    sense: Score
    coherence: Score
    imagery: Score
    feeling: Score


class RankedScore(PoemScore):
    rank: Annotated[int, Field(ge=1)]


class GroupReason(Strict):
    group: Text
    head: Text
    ranking_reason: Text


class XuxiePick(Strict):
    best: Annotated[str, Field(pattern="^[ABCD]$")]
    worst: Annotated[str, Field(pattern="^[ABCD]$")]
    middle_better: Annotated[str, Field(pattern="^([ABCD]|tie)$")]
    why: Optional[str] = None


def model_for(row):
    if "group" in row and "id" not in row:
        return GroupReason
    return RankedScore if "rank" in row else PoemScore


def errors(e):
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'line'}: {x['msg']}" for x in e.errors())


def check_line(line):
    """-> None if the line is a valid judge answer, else a short description of what is wrong."""
    try:
        row = json.loads(line)
    except json.JSONDecodeError as e:
        return f"not valid JSON ({e.msg})"
    if not isinstance(row, dict):
        return "not a JSON object"
    try:
        model_for(row).model_validate(row)
    except ValidationError as e:
        return errors(e)
    return None


def check_ids(rows):
    seen, problems = set(), []
    for r in rows:
        if "id" in r:
            if r["id"] in seen:
                problems.append(f"{r['id']} scored twice")
            seen.add(r["id"])
    return problems


def check_ranks(rows, group_of, text_of=None):
    """Each group whose poems are all ranked must use ranks 1..n once each; equal ranks are allowed only for poems
    with identical text (the grouped prompt says so), written as 1, 1, 3, ..."""
    by_group, text_of = {}, text_of or {}
    for r in rows:
        if "rank" in r and r.get("id") in group_of:
            by_group.setdefault(group_of[r["id"]], []).append((r["rank"], r["id"]))
    size = {}
    for g in group_of.values():
        size[g] = size.get(g, 0) + 1
    problems = []
    for g, members in sorted(by_group.items()):
        if len(members) != size[g]:
            continue
        members.sort()
        ok = all(rank == k + 1 or (k and rank == members[k - 1][0] and text_of.get(pid) is not None
                                   and text_of.get(pid) == text_of.get(members[k - 1][1]))
                 for k, (rank, pid) in enumerate(members))
        if not ok:
            problems.append(f"group {g}: ranks {[r for r, _ in members]}, expected 1..{size[g]} "
                            "(equal ranks only for identical poems)")
    return problems


def check_xuxie(text):
    """-> problems in a 续写 answer file (blocks `## X..` with best / worst / middle better / why)."""
    blocks, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"## (X\d+)", line)
        if m:
            cur = blocks.setdefault(m.group(1), {})
            continue
        m = re.match(r"(best|worst|middle better|why): ?(.*)", line)
        if cur is not None and m:
            cur[m.group(1).replace(" ", "_")] = m.group(2).strip()
    problems = []
    for hid, b in blocks.items():
        try:
            p = XuxiePick.model_validate(b)
        except ValidationError as e:
            problems.append(f"{hid}: {errors(e)}")
            continue
        if p.best == p.worst:
            problems.append(f"{hid}: best and worst are the same letter ({p.best})")
        elif p.middle_better in (p.best, p.worst):
            problems.append(f"{hid}: middle better ({p.middle_better}) must be one of the other two letters or tie")
    return problems


def check_folder(folder):
    """-> (answers checked, problems) for one folder of judge files."""
    folder, n, problems = Path(folder), 0, []
    for f in sorted(folder.glob("scores_b*.txt")):
        text = f.read_text(encoding="utf-8")
        n += text.count("\n## ") + text.startswith("## ")
        problems += [f"{f.name}: {p}" for p in check_xuxie(text)]
    rows = []
    for f in sorted(folder.glob("*.jsonl")):
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            n += 1
            bad = check_line(line)
            if bad:
                problems.append(f"{f.name}:{i}: {bad}")
            else:
                rows.append(json.loads(line))
    problems += check_ids(rows)
    testset = folder.parent / "testset.jsonl"
    if testset.exists() and any("rank" in r for r in rows):
        tests = [json.loads(line) for line in testset.read_text(encoding="utf-8").splitlines() if line.strip()]
        group_of = {t["id"]: t["group"] for t in tests if "group" in t}
        problems += check_ranks(rows, group_of, {t["id"]: t.get("poem") for t in tests})
    return n, problems


def score_folders(root=Path("judge")):
    """Folders under judge/ that hold judge answers (named scores or scores_*)."""
    return sorted({p for p in root.rglob("scores*") if p.is_dir()})


def main(argv):
    folders = [Path(a) for a in argv] or score_folders()
    total, bad = 0, 0
    for folder in folders:
        n, problems = check_folder(folder)
        total, bad = total + n, bad + len(problems)
        print(f"{'OK ' if not problems else 'BAD'} {folder}: {n} answers" + (f", {len(problems)} problems" if problems else ""))
        for p in problems[:10]:
            print("     ", p)
        if len(problems) > 10:
            print(f"      ... {len(problems) - 10} more")
    print(f"\n{total} answers in {len(folders)} folders, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
