#!/usr/bin/env python3
"""数值梯度校验：确认手写反向传播正确。

用 double 精度、一个小模型、随机 token 序列，对每个参数张量抽样若干个
元素，比较解析梯度与 (f(x+eps)-f(x-eps))/2eps。
"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])

from model import GPT

cfg = {"vocab_size": 48, "ctx": 10, "d_model": 24, "n_layer": 2, "n_head": 4}
model = GPT(cfg, seed=0)
for k in model.p:
    model.p[k] = model.p[k].astype(np.float64)
for k in model.g:
    model.g[k] = model.g[k].astype(np.float64)

rng = np.random.default_rng(1)
idx = rng.integers(0, cfg["vocab_size"], (2, cfg["ctx"]))
tgt = rng.integers(0, cfg["vocab_size"], (2, cfg["ctx"]))


def loss_of():
    _, loss, _ = model.forward(idx, tgt)
    return loss


_, base, cache = model.forward(idx, tgt)
model.backward(cache)
print(f"loss={base:.6f}")

worst = 0.0
eps = 1e-6
for name, P in model.p.items():
    flat = P.reshape(-1)
    n = min(6, flat.size)
    picks = rng.choice(flat.size, n, replace=False)
    nums, anas = [], []
    for pi in picks:
        old = flat[pi]
        flat[pi] = old + eps
        lp = loss_of()
        flat[pi] = old - eps
        lm = loss_of()
        flat[pi] = old
        nums.append((lp - lm) / (2 * eps))
        anas.append(model.g[name].reshape(-1)[pi])
    nums, anas = np.array(nums), np.array(anas)
    rel = np.abs(nums - anas) / (np.abs(nums) + np.abs(anas) + 1e-8)
    rel_max = float(rel.max())
    worst = max(worst, rel_max)
    flag = "OK " if rel_max < 2e-4 else "BAD"
    print(f"{flag} {name:10s} max_rel_err={rel_max:.2e}  an={anas[0]:+.5f} num={nums[0]:+.5f}")

print("\nWORST", f"{worst:.2e}")
sys.exit(0 if worst < 2e-4 else 1)
