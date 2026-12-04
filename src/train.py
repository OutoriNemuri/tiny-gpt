#!/usr/bin/env python3
"""训练 tiny-gpt。

    python3 src/train.py --steps 2000 --batch 8 --d-model 128 --n-layer 4
    python3 src/train.py --resume checkpoints/last.npz

每一步都写一行 JSON 到 out/train.log.jsonl，随时可以 tail。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, AdamW

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def get_batch(data, batch, ctx, rng):
    ix = rng.integers(0, len(data) - ctx - 1, batch)
    x = np.stack([data[i:i + ctx] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + ctx] for i in ix]).astype(np.int64)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--tag", type=str, default="tiny-gpt")
    args = ap.parse_args()

    train = np.memmap(DATA / "train.npy", dtype=np.uint16, mode="r")
    val = np.memmap(DATA / "val.npy", dtype=np.uint16, mode="r")
    meta = json.loads((DATA / "meta.json").read_text())
    cfg = {"vocab_size": meta["vocab_size"], "ctx": args.ctx,
           "d_model": args.d_model, "n_layer": args.n_layer, "n_head": args.n_head}

    if args.resume:
        model = GPT.load(args.resume)
        print(f"resumed {args.resume}", file=sys.stderr)
    else:
        model = GPT(cfg, seed=args.seed)
    opt = AdamW(model)
    rng = np.random.default_rng(args.seed)

    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    log = open(out / "train.log.jsonl", "a")
    ckdir = ROOT / "checkpoints"
    ckdir.mkdir(exist_ok=True)

    # 固定验证批次，loss 可比
    vrng = np.random.default_rng(999)
    vx, vy = get_batch(val, 8, args.ctx, vrng)

    print(f"{args.tag}: {model.n_params/1e6:.2f}M params, "
          f"train={len(train)/1e6:.2f}M tok, cfg={cfg}", file=sys.stderr)
    t0 = time.time()
    best = 1e9
    for step in range(1, args.steps + 1):
        # cosine schedule with warmup
        if step <= args.warmup:
            lr = args.lr * step / args.warmup
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * prog))

        x, y = get_batch(train, args.batch, args.ctx, rng)
        _, loss, cache = model.forward(x, y)
        model.backward(cache)
        gnorm, scale = model.step(opt, lr, args.wd, args.clip)
        dt = time.time() - t0

        rec = {"step": step, "loss": round(loss, 4), "lr": float(f"{lr:.2e}"),
               "gnorm": round(gnorm, 3), "sec": round(dt, 1)}
        if step % args.eval_every == 0 or step == 1:
            _, vloss, _ = model.forward(vx, vy)
            rec["val_loss"] = round(vloss, 4)
            rec["ppl"] = round(math.exp(min(vloss, 20)), 2)
            print(json.dumps(rec, ensure_ascii=False), file=sys.stderr)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        t0 = time.time()

        if step % args.ckpt_every == 0 or step == args.steps:
            if "val_loss" not in rec:          # 最后一步没赶上评估窗口，补一次
                _, vloss, _ = model.forward(vx, vy)
                rec["val_loss"] = round(vloss, 4)
                rec["ppl"] = round(math.exp(min(vloss, 20)), 2)
                log.write(json.dumps(rec) + "\n")
            model.save(ckdir / "last.npz")
            if rec["val_loss"] < best:
                best = rec["val_loss"]
                model.save(ckdir / "best.npz")

    print(f"done: best val_loss={best}", file=sys.stderr)


if __name__ == "__main__":
    main()
