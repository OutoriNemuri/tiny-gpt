#!/usr/bin/env python3
"""采样生成。

    python3 src/sample.py "学而时习之" --tokens 120 --temp 0.9 --top-k 40
    python3 src/sample.py --ckpt checkpoints/best.npz --tokens 200
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import GPT, softmax

ROOT = Path(__file__).resolve().parent.parent


def generate(model, ids, n_new, temp=1.0, top_k=0, top_p=1.0, rng=None):
    rng = rng or np.random.default_rng()
    ids = list(ids)
    T = model.cfg["ctx"]
    for _ in range(n_new):
        ctx = np.asarray(ids[-T:], dtype=np.int64)[None, :]
        logits, _, _ = model.forward(ctx)
        last = logits[0, -1].astype(np.float64) / max(temp, 1e-6)
        if top_k:
            kth = np.sort(last)[-min(top_k, last.size)]
            last[last < kth] = -np.inf
        if top_p < 1.0:
            order = np.argsort(-last)
            probs = softmax(last[order])
            keep = np.cumsum(probs) <= top_p
            keep[0] = True
            cut = order[~keep][0] if (~keep).any() else None
            if cut is not None:
                last[last < last[cut]] = -np.inf
        p = softmax(last)
        nxt = int(rng.choice(len(p), p=p))
        ids.append(nxt)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/last.npz"))
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n", type=int, default=1)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(ROOT / "checkpoints/tokenizer.json"))
    model = GPT.load(args.ckpt)
    rng = np.random.default_rng(args.seed)
    prompt = args.prompt or "<|doc|>"
    ids = tok.encode(prompt).ids
    for _ in range(args.n):
        out = generate(model, ids, args.tokens, args.temp, args.top_k, args.top_p, rng)
        print("-" * 60)
        print(tok.decode(out))


if __name__ == "__main__":
    main()
