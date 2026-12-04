#!/usr/bin/env python3
"""tiny-gpt 模型：numpy 手写的 decoder-only Transformer。

不用任何深度学习框架 —— 前向和反向传播都是显式矩阵运算，
所以整个项目只有 numpy + tokenizers 两个依赖，在任何机器上都能跑。

结构（Pre-LN, LLaMA 风格，无 dropout，权重共享）:
    wte + wpe
    N x [ x = x + Attn(LN(x));  x = x + MLP(LN(x)) ]
    LN -> logits = h @ wte.T
"""
import json
import numpy as np


def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def dgelu(x):
    t = np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608028654 * (1 + 3 * 0.044715 * x * x)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def layernorm(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (x - mu) * inv
    return xh * g + b, (xh, inv, g)


def layernorm_backward(dy, cache):
    xh, inv, g = cache
    d = xh.shape[-1]
    dg = (dy * xh).reshape(-1, d).sum(0)
    db = dy.reshape(-1, d).sum(0)
    dxh = dy * g
    dx = inv * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg, db


class GPT:
    def __init__(self, cfg, seed=1337):
        self.cfg = cfg
        self.V = cfg["vocab_size"]
        self.T = cfg["ctx"]
        self.d = cfg["d_model"]
        self.L = cfg["n_layer"]
        self.H = cfg["n_head"]
        assert self.d % self.H == 0
        self.hd = self.d // self.H
        self.scale = 1.0 / np.sqrt(self.hd)
        rng = np.random.default_rng(seed)

        def mat(*shape, std=None):
            std = std if std is not None else 0.02
            return (rng.standard_normal(shape) * std).astype(np.float32)

        p = {"wte": mat(self.V, self.d, std=0.02), "wpe": mat(self.T, self.d, std=0.01)}
        for i in range(self.L):
            p[f"ln1g{i}"] = np.ones(self.d, np.float32)
            p[f"ln1b{i}"] = np.zeros(self.d, np.float32)
            p[f"wqkv{i}"] = mat(self.d, 3 * self.d, std=0.02)
            p[f"bqkv{i}"] = np.zeros(3 * self.d, np.float32)
            p[f"wo{i}"] = mat(self.d, self.d, std=0.02)
            p[f"bo{i}"] = np.zeros(self.d, np.float32)
            p[f"ln2g{i}"] = np.ones(self.d, np.float32)
            p[f"ln2b{i}"] = np.zeros(self.d, np.float32)
            p[f"w1{i}"] = mat(self.d, 4 * self.d, std=0.02)
            p[f"b1{i}"] = np.zeros(4 * self.d, np.float32)
            p[f"w2{i}"] = mat(4 * self.d, self.d, std=0.02)
            p[f"b2{i}"] = np.zeros(self.d, np.float32)
        p["lnfg"] = np.ones(self.d, np.float32)
        p["lnfb"] = np.zeros(self.d, np.float32)
        self.p = p
        self.g = {k: np.zeros_like(v) for k, v in p.items()}
        self.n_params = sum(v.size for v in p.values())

    # ---------------- forward ----------------
    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.T
        c = self.cfg
        p = self.p
        x = p["wte"][idx] + p["wpe"][:T][None, :, :]
        mask = np.triu(np.full((T, T), -1e9, np.float32), k=1)[None, None, :, :]
        cache = {"idx": idx, "x0": x, "layers": []}

        for i in range(self.L):
            # attention
            ln1, c1 = layernorm(x, p[f"ln1g{i}"], p[f"ln1b{i}"])
            qkv = ln1 @ p[f"wqkv{i}"] + p[f"bqkv{i}"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(B, T, self.H, self.hd).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, self.H, self.hd).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, self.H, self.hd).transpose(0, 2, 1, 3)
            att = (q @ k.transpose(0, 1, 3, 2)) * self.scale + mask
            probs = softmax(att)
            o = probs @ v                                   # (B,H,T,hd)
            oc = o.transpose(0, 2, 1, 3).reshape(B, T, self.d)
            attn_out = oc @ p[f"wo{i}"] + p[f"bo{i}"]
            x = x + attn_out
            cache["layers"].append({"ln1": c1, "ln1_o": ln1, "q": q, "k": k, "v": v,
                                    "probs": probs, "oc": oc})
            # mlp
            ln2, c2 = layernorm(x, p[f"ln2g{i}"], p[f"ln2b{i}"])
            h = ln2 @ p[f"w1{i}"] + p[f"b1{i}"]
            a = gelu(h)
            mlp = a @ p[f"w2{i}"] + p[f"b2{i}"]
            x = x + mlp
            cache["layers"][-1].update({"ln2": c2, "ln2_o": ln2, "h": h, "a": a})

        hf, cf = layernorm(x, p["lnfg"], p["lnfb"])
        logits = hf @ p["wte"].T                            # 权重共享
        cache.update({"hf": hf, "cf": cf, "x_final": x})

        loss = None
        if targets is not None:
            lg = logits.reshape(-1, self.V)
            tg = targets.reshape(-1)
            lg = lg - lg.max(-1, keepdims=True)
            logp = lg - np.log(np.exp(lg).sum(-1, keepdims=True))
            nll = -logp[np.arange(tg.size), tg]
            loss = float(nll.mean())
            grad = np.exp(logp).astype(np.float32)
            grad[np.arange(tg.size), tg] -= 1.0
            grad /= tg.size
            cache["loss_grad"] = grad
        return logits, loss, cache

    # ---------------- backward ----------------
    def backward(self, cache):
        g, p, c = self.g, self.p, self.cfg
        for k in g:
            g[k][...] = 0
        B, T = cache["idx"].shape

        dlogits = cache["loss_grad"].reshape(B, T, self.V).astype(np.float32)
        g["wte"] += dlogits.reshape(-1, self.V).T @ cache["hf"].reshape(-1, self.d)
        dhf = dlogits @ p["wte"]
        dx, g["lnfg"], g["lnfb"] = layernorm_backward(dhf, cache["cf"])

        for i in reversed(range(self.L)):
            L = cache["layers"][i]
            # ---- mlp ----
            dmlp = dx
            g[f"b2{i}"] += dmlp.reshape(-1, self.d).sum(0)
            g[f"w2{i}"] += L["a"].reshape(-1, 4 * self.d).T @ dmlp.reshape(-1, self.d)
            da = dmlp @ p[f"w2{i}"].T
            dh = da * dgelu(L["h"])
            g[f"b1{i}"] += dh.reshape(-1, 4 * self.d).sum(0)
            g[f"w1{i}"] += L["ln2_o"].reshape(-1, self.d).T @ dh.reshape(-1, 4 * self.d)
            dln2 = dh @ p[f"w1{i}"].T
            dxa, g[f"ln2g{i}"], g[f"ln2b{i}"] = layernorm_backward(dln2, L["ln2"])
            dx = dx + dxa
            # ---- attention ----
            dattn = dx
            g[f"bo{i}"] += dattn.reshape(-1, self.d).sum(0)
            g[f"wo{i}"] += L["oc"].reshape(-1, self.d).T @ dattn.reshape(-1, self.d)
            doc = dattn @ p[f"wo{i}"].T                     # (B,T,d)
            do = doc.reshape(B, T, self.H, self.hd).transpose(0, 2, 1, 3)
            dp = do @ L["v"].transpose(0, 1, 3, 2)
            dv = L["probs"].transpose(0, 1, 3, 2) @ do
            ds = L["probs"] * (dp - (dp * L["probs"]).sum(-1, keepdims=True))
            dq = (ds @ L["k"]) * self.scale
            dk = (ds.transpose(0, 1, 3, 2) @ L["q"]) * self.scale
            dqkv = np.concatenate([t.transpose(0, 2, 1, 3).reshape(B, T, self.d) for t in (dq, dk, dv)], -1)
            g[f"bqkv{i}"] += dqkv.reshape(-1, 3 * self.d).sum(0)
            g[f"wqkv{i}"] += L["ln1_o"].reshape(-1, self.d).T @ dqkv.reshape(-1, 3 * self.d)
            dln1 = dqkv @ p[f"wqkv{i}"].T
            dxa, g[f"ln1g{i}"], g[f"ln1b{i}"] = layernorm_backward(dln1, L["ln1"])
            dx = dx + dxa

        np.add.at(g["wte"], cache["idx"].reshape(-1), dx.reshape(-1, self.d))
        g["wpe"][:T] += dx.sum(0)

    def step(self, opt, lr, wd, clip=1.0):
        """AdamW + 全局梯度裁剪"""
        total = 0.0
        for k in self.g:
            total += float((self.g[k] ** 2).sum())
        norm = np.sqrt(total)
        s = min(1.0, clip / (norm + 1e-6))
        opt.t += 1
        b1, b2, eps = 0.9, 0.95, 1e-8
        for k, gr in self.g.items():
            if s != 1.0:
                gr = gr * s
            m, v = opt.m[k], opt.v[k]
            m *= b1
            m += (1 - b1) * gr
            v *= b2
            v += (1 - b2) * gr * gr
            mhat = m / (1 - b1 ** opt.t)
            vhat = v / (1 - b2 ** opt.t)
            if gr.ndim > 1:
                self.p[k] -= lr * (mhat / (np.sqrt(vhat) + eps) + wd * self.p[k])
            else:
                self.p[k] -= lr * (mhat / (np.sqrt(vhat) + eps))
        return norm, s

    def save(self, path):
        path = str(path)
        if not path.endswith(".npz"):
            path += ".npz"
        np.savez(path, **self.p)
        with open(path + ".json", "w") as f:
            json.dump(self.cfg, f)

    @classmethod
    def load(cls, path):
        path = str(path)
        if not path.endswith(".npz"):
            path += ".npz"
        d = np.load(path)
        cfg = json.load(open(path + ".json"))
        m = cls(cfg)
        for k in m.p:
            m.p[k][...] = d[k]
        return m


class AdamW:
    def __init__(self, model):
        self.m = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in model.p.items()}
        self.t = 0
