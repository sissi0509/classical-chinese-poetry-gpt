"""T3: train the poem GPT.

Runs on an NVIDIA GPU (cuda) if there is one, else the Mac GPU (mps), else CPU.
On the school cluster, submit scripts/train_explorer.sbatch instead.

Needs data/vocab.json + data/split/ (v1: prepare_data.py) or data/vocab_v2.json + data/split_v2/ (--data v2: python -m preprocess.v2)

Usage (from the repo root):
    .venv/bin/python train.py --name baseline --max-iters 5000
    .venv/bin/python train.py --name tied --tie-weights --max-iters 5000
    .venv/bin/python train.py --name timing --max-iters 100      # quick speed check
    .venv/bin/python train.py --name a0-10k --data v6 --poems 10000 --poem-frac 1.0 --patience 20   # scarce poems
    add --amp on an NVIDIA GPU for fp16 mixed precision (faster; used for the bigger size-ladder models)

Writes checkpoints/<name>/: ckpt.pt (best val loss), log.csv, samples.txt
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from sample import Sampler
from split import data_paths, load_split
from tokenizer import CharTokenizer, poem_to_text


def pick_device(require_cuda=False):
    """NVIDIA GPU (school cluster) first, then the Mac GPU, then CPU.

    require_cuda=True (used on the cluster) stops the run instead of silently
    training on the CPU, e.g. when the installed PyTorch doesn't support the GPU.
    """
    if torch.cuda.is_available():
        return "cuda"
    if require_cuda:
        raise SystemExit("no usable GPU: torch.cuda.is_available() is False "
                         f"(torch {torch.__version__}, built for CUDA {torch.version.cuda})")
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--max-iters", type=int, default=5000)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--n-embd", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tie-weights", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--require-cuda", action="store_true", help="stop if no NVIDIA GPU (cluster runs)")
    ap.add_argument("--save-at", type=int, nargs="*", default=[],
                    help="also keep the checkpoint at these steps (e.g. 20000), even if it isn't the best")
    ap.add_argument("--data", choices=("v1", "v2", "v3", "v5", "v6"), default="v1",
                    help="v2 = v1 + 金/元/明/清; v3 = v2 poems + classical prose (Beyond Poems), tagged, aligned packing; "
                         "v5 = v1 poems + a prose sample as big as what v2 added (same code path as v3); "
                         "v6 = v1 poems + ALL the prose (scarce-poems runs, with --poems)")
    ap.add_argument("--poem-frac", type=float, default=0.5,
                    help="v3/v5/v6: share of each batch that is poem windows (0.0 = prose only, 1.0 = poems only)")
    ap.add_argument("--poems", type=int, default=None,
                    help="train on only N of the train poems: same mix of forms, smaller sets inside bigger ones "
                         "(val/test unchanged)")
    ap.add_argument("--patience", type=int, default=None,
                    help="stop when the val loss hasn't improved for this many evals (eval = every --eval-interval steps)")
    ap.add_argument("--mix", action="store_true",
                    help="v3 only: block windows = one prose block + whole poems per row, order alternating (v4 M1); else pure windows")
    ap.add_argument("--shared-tag", action="store_true",
                    help="v3 only: one shared marker before every poem AND prose piece (v4 M2); else <POEM>/<PROSE>")
    ap.add_argument("--init-from", help="fine-tune: start from this checkpoint's weights (same shape + tags)")
    ap.add_argument("--lr-decay", action="store_true", help="cosine learning rate from --lr down to 0 at --max-iters")
    ap.add_argument("--warmup", type=int, default=0, help="steps of linear learning-rate warm-up (fine-tunes: ~200)")
    ap.add_argument("--sample-set", type=int, default=100,
                    help="after training: write 5 seeds x this many batched poems (t5_samples_batched.jsonl) "
                         "and log their form scores; 0 = skip")
    ap.add_argument("--amp", action="store_true",
                    help="NVIDIA GPU only: fp16 autocast + loss scaling (V100 has no bf16); elsewhere plain fp32")
    ap.add_argument("--data-mode", choices=("packed", "padded", "docmask"), default="packed",
                    help="packed = random windows over all poems joined (v1); padded = one poem per row, "
                         "<BOS> + poem + <PAD>s; docmask = packed windows, attention + positions reset at each poem")
    args = ap.parse_args()
    if (args.mix or args.shared_tag) and args.data != "v3":
        ap.error("--mix and --shared-tag need --data v3")
    return args


TAGGED = ("v3", "v5", "v6")            # data versions with <POEM>/<PROSE> tags + classical prose


def prose_source(data):
    """The prose pieces a tagged data version trains on: v5 = its v2-sized sample, v3 and v6 = all of it."""
    if data == "v5":
        from preprocess.v5 import prose_pieces_v5
        return prose_pieces_v5
    from preprocess.v3 import prose_pieces
    return prose_pieces


def form(poem):
    """(characters per line, number of lines): 五绝 = (5, 4), 七绝 = (7, 4), 五律 = (5, 8), 七律 = (7, 8)."""
    return len(poem["lines"][0]), len(poem["lines"])


def poem_subset(poems, n, seed=0):
    """n poems with the same mix of forms as `poems`; for one seed, a smaller subset is always inside a bigger one.

    Each form's poems are put in a fixed random order (sorted first, so the input order doesn't matter). The k-th of
    a form's L poems gets the place (k + 0.5) / L, and the n poems with the lowest places are taken: every form then
    keeps its share within one poem, at every n, and growing n only ever adds poems."""
    if n > len(poems):
        raise ValueError(f"--poems {n}: only {len(poems):,} train poems")
    groups = {}
    for p in poems:
        groups.setdefault(form(p), []).append(p)
    rng, ranked = random.Random(seed), []
    for f in sorted(groups):
        group = sorted(groups[f], key=lambda p: json.dumps(p, ensure_ascii=False, sort_keys=True))
        rng.shuffle(group)
        ranked += [((k + 0.5) / len(group), f, p) for k, p in enumerate(group)]
    ranked.sort(key=lambda r: (r[0], r[1]))
    return [p for _, _, p in ranked[:n]]


def poems_md5(poems):
    """Fingerprint of a list of poems (in order), to check two runs trained on the same subset."""
    text = "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in poems)
    return hashlib.md5(text.encode("utf-8")).hexdigest()


class Patience:
    """Early stop: should_stop(val) is True once the val loss hasn't beaten its best for `patience` evals in a row.
    patience None = never stop."""

    def __init__(self, patience):
        self.patience, self.best, self.waited = patience, float("inf"), 0

    def should_stop(self, val):
        if val < self.best:
            self.best, self.waited = val, 0
        else:
            self.waited += 1
        return self.patience is not None and self.waited >= self.patience


class Precision:
    """--amp on cuda: forward + loss in fp16 autocast, the loss scaled before backward so small gradients don't
    round to zero (GradScaler). Off, or not on cuda: plain fp32, the same steps as before the flag existed."""

    def __init__(self, device, amp):
        self.on = bool(amp) and device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.on)

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.on else contextlib.nullcontext()

    def step(self, loss, optimizer):
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()      # disabled scaler: plain loss.backward()
        self.scaler.step(optimizer)             # disabled: optimizer.step(); on: skips the step if grads overflowed
        self.scaler.update()


def lr_at(step, max_iters, base, warmup=0, decay=False):
    """Learning rate at a step: linear warm-up over `warmup` steps, then constant or a cosine down to 0."""
    if step < warmup:
        return base * (step + 1) / warmup
    if not decay:
        return base
    progress = (step - warmup) / max(max_iters - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * progress))


def load_init(model, cfg, special, path):
    """Fine-tune start: copy a checkpoint's weights into model. Refuses another shape or other special tags."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["config"] != cfg.__dict__:
        raise ValueError(f"--init-from {path}: model shape {ckpt['config']} != this run's {cfg.__dict__}")
    if ckpt.get("special") != special:
        raise ValueError(f"--init-from {path}: special tags {ckpt.get('special')} != this run's {special}")
    model.load_state_dict(ckpt["model"])
    return ckpt


def get_batch(data, batch_size, block_size, device):
    """Cut batch_size random windows of block_size ids from one long tensor.

    x = the windows (B, T); y = the same windows shifted one id later, so y[b, t] is the
    character that follows x[b, t].
    """
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def build_padded(poems, tok, bos_id, pad_id, row_len=66):
    """One poem per row: <BOS> + poem text (ending in "\n") + <PAD>s up to row_len. -> (num_poems, row_len)."""
    rows = torch.full((len(poems), row_len), pad_id, dtype=torch.long)
    for i, poem in enumerate(poems):
        ids = [bos_id] + tok.encode(poem_to_text(poem))
        if len(ids) > row_len:
            raise ValueError(f"poem {i} needs {len(ids)} tokens, row_len is {row_len}")
        rows[i, :len(ids)] = torch.tensor(ids)
    return rows


def get_padded_batch(rows, batch_size, pad_id, device):
    """Pick batch_size random poems (rows). x = row without its last token, y = row shifted by one;
    targets that are <PAD> become -100, which cross_entropy ignores."""
    r = rows[torch.randint(len(rows), (batch_size,))]
    x, y = r[:, :-1], r[:, 1:].clone()
    y[y == pad_id] = -100
    return x.to(device), y.to(device)


def doc_mask_and_positions(x, sep_id):
    """For packed windows x (B, T): every sep ("\n") opens a new poem.
    mask (B, 1, T, T): position i may look at j only if j <= i AND both are in the same poem.
    pos (B, T): position inside the poem (0 at the "\n"), so wpe means "position in the poem"."""
    B, T = x.shape
    is_start = x == sep_id
    poem_no = torch.cumsum(is_start.long(), dim=1)                     # which poem each position belongs to
    idx = torch.arange(T, device=x.device).expand(B, T)
    poem_start = torch.cummax(torch.where(is_start, idx, torch.zeros_like(idx)), dim=1).values
    pos = idx - poem_start
    same_poem = poem_no[:, :, None] == poem_no[:, None, :]
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    return (same_poem & causal).unsqueeze(1), pos


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def log_line(path, message):
    """Print a message and append it to the run's log file (so nothing is lost when the terminal closes)."""
    print(message, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def snapshot_path(out, step):
    return Path(out) / f"ckpt_step{step}.pt"


class Trainer:
    """One training run: holds the data, model and optimizer, so its methods need few inputs."""

    def __init__(self, args):
        self.args = args
        self.device = pick_device(args.require_cuda)
        self.out = Path("checkpoints") / args.name
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "train.log").write_text("", encoding="utf-8")   # start a fresh log for this run
        self.log(f"run {args.name}: {vars(args)}")                    # every setting, for reproducing the run
        self.log(f"code: git commit {git_commit()}")

        # data: the split made by prepare_data.py (the test set is not used here)
        split_dir, vocab_path = data_paths(args.data)
        train_poems, val_poems, test_poems = load_split(split_dir)
        if args.poems is not None:                    # scarce poems: a fixed, form-stratified, nested subset
            train_poems = poem_subset(train_poems, args.poems)
            self.log(f"poem subset: {len(train_poems):,} train poems, md5 {poems_md5(train_poems)}")
        self.tok = CharTokenizer.load(vocab_path)
        self.newline = self.tok.stoi["\n"]
        vocab_size, block_size, self.special = self.tok.vocab_size, args.block_size, None
        parts = (("train", train_poems), ("val", val_poems))
        if args.data in TAGGED:
            # Beyond Poems: <POEM> and <PROSE> are two new ids after the vocabulary; every window starts at a tag.
            # special["bos"] = <POEM>: sampling and the fair eval start from it; "pad" = <PROSE>: never generated.
            from preprocess.v3 import replace_rare, tagged_stream
            assert args.data_mode == "packed", "v3 uses its own aligned packing"
            poem_id, prose_id = self.tok.vocab_size, self.tok.vocab_size + 1
            self.special = {"bos": poem_id, "pad": prose_id, "poem": poem_id, "prose": prose_id}
            vocab_size += 2
            vocab = set(self.tok.chars)
            self.data = {name: tagged_stream([poem_to_text(p) for p in part], poem_id, self.tok) for name, part in parts}
            prose_tag = poem_id if args.shared_tag else prose_id      # M2: one shared marker for every text
            self.prose = tagged_stream([replace_rare(p, vocab) for p in prose_source(args.data)()], prose_tag, self.tok)
            sizes = (f"tokens poems train/val: {len(self.data['train'][0]):,} / {len(self.data['val'][0]):,}   "
                     f"prose: {len(self.prose[0]):,} ({len(self.prose[1]):,} pieces)   poem share per batch: {args.poem_frac}")
            if args.mix:
                sizes += "   MIXED: block windows (one prose block + whole poems, rows take turns)"
            sizes += f"   shared tag: {args.shared_tag}"
        elif args.data_mode == "padded":
            # two extra ids after the real vocabulary, so every character keeps its old id
            self.special = {"bos": self.tok.vocab_size, "pad": self.tok.vocab_size + 1}
            vocab_size += 2
            self.data = {name: build_padded(part, self.tok, self.special["bos"], self.special["pad"])
                         for name, part in parts}
            block_size = self.data["train"].shape[1] - 1                # 66-token rows -> 65 positions
            sizes = f"rows train/val: {tuple(self.data['train'].shape)} / {tuple(self.data['val'].shape)}"
        else:
            self.data = {name: torch.tensor(self.tok.encode("".join(poem_to_text(p) for p in part)),
                                            dtype=torch.long) for name, part in parts}
            sizes = f"tokens train/val: {len(self.data['train']):,} / {len(self.data['val']):,}"
        if self.device == "cuda":
            self.log(f"GPU: {torch.cuda.get_device_name(0)}")
        self.log(f"poems train/val/test: {len(train_poems):,} / {len(val_poems):,} / {len(test_poems):,}   "
                 f"{sizes}   data mode: {args.data_mode}   device: {self.device}")

        # model + optimizer
        self.cfg = GPTConfig(vocab_size=vocab_size, block_size=block_size, n_layer=args.n_layer,
                             n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
                             tie_weights=args.tie_weights)
        self.model = GPT(self.cfg).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        self.log(f"parameters: {n_params / 1e6:.2f}M   tie_weights: {args.tie_weights}   "
              f"expected step-0 loss ln({vocab_size}) = {math.log(vocab_size):.2f}")
        if args.init_from:                            # fine-tune: same shape, same tags, trained weights
            init = load_init(self.model, self.cfg, self.special, args.init_from)
            self.log(f"init from {args.init_from} (its step {init.get('step')}, val {init.get('val_loss', float('nan')):.4f})")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr)
        self.precision = Precision(self.device, args.amp)
        self.log(f"mixed precision (fp16): {'on' if self.precision.on else 'off'}")

    def log(self, message):
        log_line(self.out / "train.log", message)

    def get_batch(self, split):
        """-> x, y, extra: extra holds the model's optional inputs (attn_mask, pos) for docmask, else {}."""
        if self.args.data in TAGGED:
            from preprocess.v3 import get_aligned_batch, mixed_batch
            if split == "train" and self.args.mix:     # v4: block windows, prose + whole poems in every row
                from preprocess.v3 import block_batch
                x, y = block_batch(self.data["train"], self.prose, self.args.batch_size, self.args.block_size,
                                   self.device)
            elif split == "train":                     # option A: poem and prose windows in every batch
                x, y = mixed_batch(self.data["train"], self.prose, self.args.batch_size, self.args.poem_frac,
                                   self.args.block_size, self.device)
            else:                                      # val = poems only (the same poems as every earlier run)
                x, y = get_aligned_batch(*self.data[split], self.args.batch_size, self.args.block_size, self.device)
            return x, y, {}
        if self.args.data_mode == "padded":
            x, y = get_padded_batch(self.data[split], self.args.batch_size, self.special["pad"], self.device)
            return x, y, {}
        x, y = get_batch(self.data[split], self.args.batch_size, self.args.block_size, self.device)
        if self.args.data_mode == "docmask":
            mask, pos = doc_mask_and_positions(x, self.newline)
            return x, y, {"attn_mask": mask, "pos": pos}
        return x, y, {}

    @torch.no_grad()
    def estimate_loss(self):
        """Average loss over eval_iters batches of train and val, with dropout off."""
        self.model.eval()
        result = {}
        for split in ("train", "val"):
            losses = torch.zeros(self.args.eval_iters)
            for k in range(self.args.eval_iters):
                x, y, extra = self.get_batch(split)
                with self.precision.autocast():
                    _, loss = self.model(x, y, **extra)
                losses[k] = loss.item()
            result[split] = losses.mean().item()
        self.model.train()
        return result

    def save_checkpoint(self, step, val_loss, path=None):
        torch.save({"model": self.model.state_dict(), "config": self.cfg.__dict__, "step": step,
                    "val_loss": val_loss, "args": vars(self.args), "special": self.special},
                   path or self.out / "ckpt.pt")

    def fit(self):
        """The training loop: every eval_interval steps log the losses and keep the best checkpoint."""
        args = self.args
        log = open(self.out / "log.csv", "w", newline="")
        writer = csv.writer(log)
        writer.writerow(["step", "train_loss", "val_loss", "seconds"])
        best_val, t0 = float("inf"), time.time()
        patience = Patience(args.patience)
        for step in range(args.max_iters + 1):
            if step % args.eval_interval == 0 or step == args.max_iters:
                losses = self.estimate_loss()
                elapsed = time.time() - t0
                writer.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{elapsed:.0f}"])
                log.flush()
                self.log(f"step {step:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}  ({elapsed:.0f}s)")
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    self.save_checkpoint(step, best_val)
                if step in args.save_at:                    # a fixed step, to compare runs at the same step
                    self.save_checkpoint(step, losses["val"], snapshot_path(self.out, step))
                if patience.should_stop(losses["val"]):
                    self.log(f"early stop at step {step}: val hasn't improved for {args.patience} evals "
                             f"(best {best_val:.4f})")
                    break
            if step == args.max_iters:
                break
            for group in self.optimizer.param_groups:
                group["lr"] = lr_at(step, args.max_iters, args.lr, args.warmup, args.lr_decay)
            x, y, extra = self.get_batch("train")
            with self.precision.autocast():
                _, loss = self.model(x, y, **extra)
            self.precision.step(loss, self.optimizer)
        log.close()
        self.log(f"done: {step} steps in {time.time() - t0:.0f}s, "
              f"{(time.time() - t0) / max(step, 1):.3f}s/step, best val {best_val:.4f}")
        return best_val

    def write_samples(self, n=10):
        """Write n poems from the best checkpoint to samples.txt (via Sampler, which also does acrostics)."""
        self.model.load_state_dict(torch.load(self.out / "ckpt.pt", map_location=self.device)["model"])
        sampler = Sampler(self.model, self.tok, self.device, self.special)
        samples = sampler.write_samples(self.out / "samples.txt", n)
        self.log("samples:\n" + "\n".join(samples))
        if self.args.sample_set:                     # the standard 500-poem set + its form scores
            from score_samples import HEADER, write_sample_set
            line = write_sample_set(sampler, self.out / "t5_samples_batched.jsonl", n=self.args.sample_set)
            self.log("sample set (form check):\n" + HEADER + "\n" + line)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    trainer = Trainer(args)
    trainer.fit()
    trainer.write_samples()


if __name__ == "__main__":
    main()
