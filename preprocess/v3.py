"""Data v3 "Beyond Poems": poems (data v2, unchanged split) + classical prose, with tags, option A (12-01).

- Two special tokens after the vocabulary: <POEM> before every poem, <PROSE> before every prose piece.
  They are new ids, not the characters 诗 / 文, so the model can't confuse them with text.
- Long prose paragraphs are cut at sentence ends into pieces of <= 120 characters, each with its own <PROSE>,
  so every part of a long paragraph can start a training window. The pieces stay next to each other in the
  stream, so a window reads straight on into the next piece. "\n" only at a paragraph's real end (like poems).
- "Aligned packing": each stream is one long tensor; a window starts at a randomly chosen tag position and
  runs block_size tokens (continuing into the next poem / piece). No padding.
- Option A: every batch mixes poem windows and prose windows (poem_frac of the rows are poems).
- v4 (12-02): --mix = "block windows": every window = ONE prose block + ONE block of whole poems (about half
  each, so 50/50 without copies); rows take turns prose -> poems / poems -> prose; the two blocks meet at a piece
  boundary and every poem is whole. --shared-tag = prose gets the <POEM> id too (one shared marker for every text).

Usage (from the repo root, after preprocess.prose):  .venv/bin/python -m preprocess.v3   -> data/vocab_v3.json
(vocab v3 = v2 + 5 prose punctuation marks + one unknown token □ for rare characters)
"""
import json
import re
from pathlib import Path

import torch

from tokenizer import CharTokenizer

PROSE_FILE = Path("data/prose/prose.jsonl")
V2_VOCAB, V3_VOCAB = Path("data/vocab_v2.json"), Path("data/vocab_v3.json")
MAX_PIECE = 120                     # leaves room for the window to continue into the next piece


def chunk_paragraph(paragraph, max_len=MAX_PIECE):
    """Cut at sentence ends (。！？；), packing whole sentences up to max_len; a single sentence that is too
    long is cut at commas, and as a last resort every max_len characters."""
    if len(paragraph) <= max_len:
        return [paragraph]
    units = []
    for sentence in re.findall(r"[^。！？；]+[。！？；]?", paragraph):
        if len(sentence) <= max_len:
            units.append(sentence)
            continue
        for clause in re.findall(r"[^，、：]+[，、：]?", sentence):
            units += [clause[i:i + max_len] for i in range(0, len(clause), max_len)]
    pieces, current = [], ""
    for u in units:
        if current and len(current) + len(u) > max_len:
            pieces.append(current)
            current = ""
        current += u
    if current:
        pieces.append(current)
    return pieces


PROSE_PUNCT = ["、", "：", "；", "？", "！"]      # poems only use ，。; prose needs these (1.54M of 1.60M new characters)
UNKNOWN = "□"                                      # stands for the ~3,800 rare characters (0.1% of the prose)


def extend_vocab_v3(v2_chars):
    """v2 characters keep their ids; + prose punctuation + one unknown token. Rare prose characters are NOT
    added, so the model size stays the same as on v2 (only the data changes)."""
    return list(v2_chars) + [c for c in PROSE_PUNCT if c not in v2_chars] + [UNKNOWN]


def replace_rare(text, vocab):
    """Characters outside the vocabulary become the unknown token."""
    return "".join(c if c in vocab else UNKNOWN for c in text)


def tagged_stream(texts, tag_id, tok):
    """-> (stream, offsets): tag + text for every text, joined; offsets = where each tag is."""
    ids, offsets = [], []
    for t in texts:
        offsets.append(len(ids))
        ids.append(tag_id)
        ids += tok.encode(t)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


def get_aligned_batch(stream, offsets, n, block_size, device):
    """n windows that each start at a random tag position. x = window, y = the same shifted by one."""
    usable = offsets[offsets + block_size + 1 <= len(stream)]
    starts = usable[torch.randint(len(usable), (n,))]
    x = torch.stack([stream[i:i + block_size] for i in starts])
    y = torch.stack([stream[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def mixed_batch(poems, prose, batch_size, poem_frac, block_size, device):
    """Option A: the first round(batch_size * poem_frac) rows are poem windows, the rest prose windows."""
    n_poem = round(batch_size * poem_frac)
    if n_poem == batch_size:                         # fine-tune on poems only (--poem-frac 1.0)
        return get_aligned_batch(*poems, n_poem, block_size, device)
    if n_poem == 0:                                  # prose only (--poem-frac 0.0): no empty poem part to stack
        return get_aligned_batch(*prose, batch_size, block_size, device)
    xp, yp = get_aligned_batch(*poems, n_poem, block_size, device)
    xs, ys = get_aligned_batch(*prose, batch_size - n_poem, block_size, device)
    return torch.cat([xp, xs]), torch.cat([yp, ys])


def pick_poems(lengths, target, max_poems=8):
    """Indices of different random poems whose total length is closest to target (at least one poem)."""
    chosen, total = [], 0
    for i in torch.randint(len(lengths), (max_poems,)).tolist():   # (randperm of 400k poems per row is too slow)
        if i in chosen:
            continue
        if chosen and abs(total + lengths[i] - target) >= abs(total - target):
            break
        chosen.append(i)
        total += lengths[i]
    return chosen


def block_batch(poems, prose, n, block_size, device):
    """v4 block windows: every row = ONE prose block + ONE block of whole, different poems (about half each).
    Even rows: prose -> poems; the prose ends at a piece end (a sentence end), the row ends with a whole poem.
    Odd rows: poems -> prose; the prose starts at a piece (a tag) and is cut at the window's end.
    Rows are block_size + 1 ids long: x = row[:-1], y = row[1:]."""
    (poem_ids, poem_off), (prose_ids, prose_off) = poems, prose
    poem_end = torch.cat([poem_off[1:], torch.tensor([len(poem_ids)])])
    lengths = (poem_end - poem_off).tolist()
    piece_end = torch.cat([prose_off[1:], torch.tensor([len(prose_ids)])])
    rows = []
    for r in range(n):
        picked = pick_poems(lengths, (block_size + 1) / 2)
        poem_part = torch.cat([poem_ids[poem_off[i]:poem_end[i]] for i in picked])
        need = block_size + 1 - len(poem_part)
        if r % 2 == 0:                                   # prose -> poems: a prose slice that ends at a piece end
            lo = int(torch.searchsorted(piece_end, need))              # ends are sorted: valid = a suffix
            e = piece_end[torch.randint(lo, len(piece_end), (1,))].item()
            rows.append(torch.cat([prose_ids[e - need:e], poem_part]))
        else:                                            # poems -> prose: a prose slice that starts at a piece
            hi = int(torch.searchsorted(prose_off, len(prose_ids) - need, right=True))   # valid = a prefix
            b = prose_off[torch.randint(hi, (1,))].item()
            rows.append(torch.cat([poem_part, prose_ids[b:b + need]]))
    rows = torch.stack(rows)
    return rows[:, :-1].to(device), rows[:, 1:].to(device)


def prose_pieces(path=PROSE_FILE, max_len=MAX_PIECE):
    """Every prose piece (long paragraphs cut at sentence ends), before rare characters are replaced.
    Only the last piece of a paragraph ends with "\n": like a poem's "\n", it means "this text really ends".
    A cut inside a paragraph gets no "\n": the next piece simply continues."""
    for line in open(path, encoding="utf-8"):
        for paragraph in json.loads(line)["paragraphs"]:
            pieces = chunk_paragraph(paragraph, max_len)
            yield from pieces[:-1]
            yield pieces[-1] + "\n"


def main():
    from split import load_split
    from tokenizer import poem_to_text
    chars = extend_vocab_v3(CharTokenizer.load(V2_VOCAB).chars)
    CharTokenizer(chars).save(V3_VOCAB)
    vocab = set(chars)
    pieces = [replace_rare(p, vocab) for p in prose_pieces()]
    n, unk = sum(len(p) for p in pieces), sum(p.count(UNKNOWN) for p in pieces)
    print(f"prose pieces: {len(pieces):,} ({n:,} characters, avg {n / len(pieces):.0f}, unknown {unk:,} = {unk / n:.2%})   "
          f"vocab v2 {CharTokenizer.load(V2_VOCAB).vocab_size:,} -> v3 {len(chars):,} -> {V3_VOCAB}")


if __name__ == "__main__":
    main()
