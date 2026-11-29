"""T3: train the poem GPT.

Runs on an NVIDIA GPU (cuda) if there is one, else the Mac GPU (mps), else CPU.
On the school cluster, submit scripts/train_explorer.sbatch instead (see README).

Usage (from the repo root):
    .venv/bin/python train.py --name baseline --max-iters 5000
    .venv/bin/python train.py --name tied --tie-weights --max-iters 5000
    .venv/bin/python train.py --name timing --max-iters 100      # quick speed check

Writes checkpoints/<name>/: ckpt.pt (best val loss), log.csv, samples.txt
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from model import GPT, GPTConfig
from split import stratified_split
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


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.require_cuda)
    out = Path("checkpoints") / args.name
    out.mkdir(parents=True, exist_ok=True)

    # ---- data: stratified 80/10/10 split by poem (the test set is saved, not used here) ----
    poems = [json.loads(line) for line in open("data/poems.jsonl", encoding="utf-8")]
    train_poems, val_poems, test_poems = stratified_split(poems, seed=0)
    split_dir = Path("data/split")
    split_dir.mkdir(exist_ok=True)
    for name, part in (("train", train_poems), ("val", val_poems), ("test", test_poems)):
        with open(split_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in part)

    tok = CharTokenizer.load("data/vocab.json")
    data = {name: torch.tensor(tok.encode("".join(poem_to_text(p) for p in part)), dtype=torch.long)
            for name, part in (("train", train_poems), ("val", val_poems))}
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"poems train/val/test: {len(train_poems):,} / {len(val_poems):,} / {len(test_poems):,}   "
          f"tokens train/val: {len(data['train']):,} / {len(data['val']):,}   device: {device}")

    def get_batch(split):
        d = data[split]
        ix = torch.randint(len(d) - args.block_size, (args.batch_size,))
        x = torch.stack([d[i:i + args.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + args.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        result = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                _, loss = model(*get_batch(split))
                losses[k] = loss.item()
            result[split] = losses.mean().item()
        model.train()
        return result

    # ---- model ----
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout, tie_weights=args.tie_weights)
    model = GPT(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params / 1e6:.2f}M   tie_weights: {args.tie_weights}   "
          f"expected step-0 loss ln({tok.vocab_size}) = {math.log(tok.vocab_size):.2f}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # ---- train ----
    log = open(out / "log.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "train_loss", "val_loss", "seconds"])
    best_val, t0 = float("inf"), time.time()
    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss()
            elapsed = time.time() - t0
            writer.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{elapsed:.0f}"])
            log.flush()
            print(f"step {step:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}  ({elapsed:.0f}s)")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step,
                            "val_loss": best_val, "args": vars(args)}, out / "ckpt.pt")
        if step == args.max_iters:
            break
        _, loss = model(*get_batch("train"))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    log.close()
    print(f"done: {args.max_iters} steps in {time.time() - t0:.0f}s, "
          f"{(time.time() - t0) / max(args.max_iters, 1):.3f}s/step, best val {best_val:.4f}")

    # ---- samples from the best checkpoint ----
    model.load_state_dict(torch.load(out / "ckpt.pt", map_location=device)["model"])
    model.eval()
    newline = tok.stoi["\n"]
    samples = []
    for _ in range(10):
        start = torch.tensor([[newline]], device=device)
        ids = model.generate(start, max_new_tokens=100, stop_token=newline)[0, 1:].tolist()
        samples.append(tok.decode(ids).strip())
    (out / "samples.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
    print("samples:\n" + "\n".join(samples))


if __name__ == "__main__":
    main()
