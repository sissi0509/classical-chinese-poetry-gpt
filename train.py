"""T3: train the poem GPT.

Runs on an NVIDIA GPU (cuda) if there is one, else the Mac GPU (mps), else CPU.
On the school cluster, submit scripts/train_explorer.sbatch instead (see README).

Needs data/vocab.json + data/split/ - make them once with: .venv/bin/python prepare_data.py

Usage (from the repo root):
    .venv/bin/python train.py --name baseline --max-iters 5000
    .venv/bin/python train.py --name tied --tie-weights --max-iters 5000
    .venv/bin/python train.py --name timing --max-iters 100      # quick speed check

Writes checkpoints/<name>/: ckpt.pt (best val loss), log.csv, samples.txt
"""
import argparse
import csv
import math
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from split import load_split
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
    return ap.parse_args()


def get_batch(data, batch_size, block_size, device):
    """Cut batch_size random windows of block_size ids from one long tensor.

    x = the windows (B, T); y = the same windows shifted one id later, so y[b, t] is the
    character that follows x[b, t].
    """
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def log_line(path, message):
    """Print a message and append it to the run's log file (so nothing is lost when the terminal closes)."""
    print(message, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(message + "\n")


class Trainer:
    """One training run: holds the data, model and optimizer, so its methods need few inputs."""

    def __init__(self, args):
        self.args = args
        self.device = pick_device(args.require_cuda)
        self.out = Path("checkpoints") / args.name
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "train.log").write_text("", encoding="utf-8")   # start a fresh log for this run
        self.log(f"run {args.name}: {vars(args)}")                    # every setting, for reproducing the run

        # data: the split made by prepare_data.py (the test set is not used here)
        train_poems, val_poems, test_poems = load_split()
        self.tok = CharTokenizer.load("data/vocab.json")
        self.data = {name: torch.tensor(self.tok.encode("".join(poem_to_text(p) for p in part)), dtype=torch.long)
                     for name, part in (("train", train_poems), ("val", val_poems))}
        if self.device == "cuda":
            self.log(f"GPU: {torch.cuda.get_device_name(0)}")
        self.log(f"poems train/val/test: {len(train_poems):,} / {len(val_poems):,} / {len(test_poems):,}   "
              f"tokens train/val: {len(self.data['train']):,} / {len(self.data['val']):,}   device: {self.device}")

        # model + optimizer
        self.cfg = GPTConfig(vocab_size=self.tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                             n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
                             tie_weights=args.tie_weights)
        self.model = GPT(self.cfg).to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        self.log(f"parameters: {n_params / 1e6:.2f}M   tie_weights: {args.tie_weights}   "
              f"expected step-0 loss ln({self.tok.vocab_size}) = {math.log(self.tok.vocab_size):.2f}")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr)

    def log(self, message):
        log_line(self.out / "train.log", message)

    def get_batch(self, split):
        return get_batch(self.data[split], self.args.batch_size, self.args.block_size, self.device)

    @torch.no_grad()
    def estimate_loss(self):
        """Average loss over eval_iters batches of train and val, with dropout off."""
        self.model.eval()
        result = {}
        for split in ("train", "val"):
            losses = torch.zeros(self.args.eval_iters)
            for k in range(self.args.eval_iters):
                _, loss = self.model(*self.get_batch(split))
                losses[k] = loss.item()
            result[split] = losses.mean().item()
        self.model.train()
        return result

    def save_checkpoint(self, step, val_loss):
        torch.save({"model": self.model.state_dict(), "config": self.cfg.__dict__, "step": step,
                    "val_loss": val_loss, "args": vars(self.args)}, self.out / "ckpt.pt")

    def train(self):
        """The training loop: every eval_interval steps log the losses and keep the best checkpoint."""
        args = self.args
        log = open(self.out / "log.csv", "w", newline="")
        writer = csv.writer(log)
        writer.writerow(["step", "train_loss", "val_loss", "seconds"])
        best_val, t0 = float("inf"), time.time()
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
            if step == args.max_iters:
                break
            _, loss = self.model(*self.get_batch("train"))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        log.close()
        self.log(f"done: {args.max_iters} steps in {time.time() - t0:.0f}s, "
              f"{(time.time() - t0) / max(args.max_iters, 1):.3f}s/step, best val {best_val:.4f}")
        return best_val

    def write_samples(self, n=10):
        """Write n poems from the best checkpoint to samples.txt (each starts after "\\n", stops at "\\n")."""
        self.model.load_state_dict(torch.load(self.out / "ckpt.pt", map_location=self.device)["model"])
        self.model.eval()
        newline = self.tok.stoi["\n"]
        samples = []
        for _ in range(n):
            start = torch.tensor([[newline]], device=self.device)
            ids = self.model.generate(start, max_new_tokens=100, stop_token=newline)[0, 1:].tolist()
            samples.append(self.tok.decode(ids).strip())
        (self.out / "samples.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
        self.log("samples:\n" + "\n".join(samples))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    trainer = Trainer(args)
    trainer.train()
    trainer.write_samples()


if __name__ == "__main__":
    main()
