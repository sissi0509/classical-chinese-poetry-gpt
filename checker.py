"""T4: score a poem on the rules of regulated verse (近体诗), using the 平水韵 table.

check(text) -> {
    "shape":      True/False   4 or 8 lines, all 5 or all 7 characters, "，" and "。" alternating
    "rhyme":      True/False/None   lines 2, 4, 6, 8 end in one shared 平声 rhyme group
    "tones":      True/False/None   every 平仄 check below passes
    "tone_score": 0.0-1.0/None      share of the 平仄 checks that pass
    "unknown":    how many looked-up characters the table doesn't have (their checks are skipped)
    "repeat":     (character, count) of the most used character
    "reasons":    what failed, in words
}
None = can't tell: the shape is wrong, or the characters needed are unknown.

平仄 checks ("一三五不论，二四六分明": only the 2nd, 4th, 6th characters matter):
    inside a line: the 2nd and 4th characters differ (and the 4th and 6th in 七言);
    对: in each couplet, the 2nd character of line 2 is the opposite of line 1's;
    粘: each new couplet's first line has the same 2nd-character tone as the line before it.
A 多音字 (both 平 and 仄 readings) can play either role, so it never fails a check.
"""
import re
from collections import Counter

from preprocess.pingshui import load_table

TABLE = load_table()


def tones_of(ch):
    """-> {"平"}, {"仄"}, {"平", "仄"} (多音字), or None (not in the table)."""
    readings = TABLE.get(ch)
    return {tone for _, tone in readings} if readings else None


def must_differ(a, b):
    """False only when both characters have one fixed tone and it's the same."""
    return not (len(a) == 1 and a == b)


def must_match(a, b):
    """False only when both characters have one fixed tone and they differ."""
    return not (len(a) == 1 and len(b) == 1 and a != b)


def split_lines(text):
    """-> the lines without punctuation, or None if the text isn't line，line。line，line。..."""
    lines = re.findall(r"[^，。]+[，。]", text)
    if "".join(lines) != text or not lines:
        return None
    if any(line[-1] != ("，" if i % 2 == 0 else "。") for i, line in enumerate(lines)):
        return None
    return [line[:-1] for line in lines]


def check(text):
    text = text.strip()
    result = {"shape": False, "rhyme": None, "tones": None, "tone_score": None, "unknown": 0,
              "repeat": Counter(c for c in text if c not in "，。").most_common(1)[0] if text else ("", 0),
              "reasons": []}
    lines = split_lines(text)
    if not lines or len(lines) not in (4, 8) or len({len(l) for l in lines}) != 1 or len(lines[0]) not in (5, 7):
        result["reasons"].append("shape: not 4/8 lines of 5/7 characters with ，。")
        return result
    result["shape"] = True
    n = len(lines[0])

    looked_up = {}                      # (line, position) -> tones, for every character a rule needs
    for i, line in enumerate(lines):
        for k in (1, 3, 5)[: n // 2]:   # 2nd, 4th (, 6th) characters
            looked_up[i, k] = tones_of(line[k])
    ends = [line[-1] for line in lines[1::2]]
    result["unknown"] = (sum(t is None for t in looked_up.values())
                         + sum(ch not in TABLE for ch in ends))

    # rhyme: one 平声 group shared by every even line's last character
    if all(ch in TABLE for ch in ends):
        shared = set.intersection(*({g for g, tone in TABLE[ch] if tone == "平"} for ch in ends))
        result["rhyme"] = bool(shared)
        if not shared:
            result["reasons"].append(f"rhyme: {'/'.join(ends)} share no 平声 rhyme group")

    # 平仄
    checks = []                         # (passed, reason if it failed)
    def add(rule, a, b, same):
        ta, tb = looked_up[a], looked_up[b]
        if ta is None or tb is None:
            return                      # unknown character: skip
        ok = must_match(ta, tb) if same else must_differ(ta, tb)
        checks.append((ok, f"{rule}: {lines[a[0]][a[1]]} / {lines[b[0]][b[1]]}"))
    for i in range(len(lines)):
        add(f"line {i + 1} 2nd/4th", (i, 1), (i, 3), same=False)
        if n == 7:
            add(f"line {i + 1} 4th/6th", (i, 3), (i, 5), same=False)
    for i in range(0, len(lines), 2):
        add(f"对 lines {i + 1}-{i + 2}", (i, 1), (i + 1, 1), same=False)
    for i in range(2, len(lines), 2):
        add(f"粘 lines {i}-{i + 1}", (i - 1, 1), (i, 1), same=True)
    if checks:
        passed = sum(ok for ok, _ in checks)
        result["tone_score"] = passed / len(checks)
        result["tones"] = passed == len(checks)
        result["reasons"] += [reason for ok, reason in checks if not ok]
    return result
