#!/usr/bin/env python3
"""把 numpy checkpoint 导出成浏览器可直接加载的格式。

产物 (web/):
    model.bin      int8 权重（2D 矩阵，每张量一个 scale）+ float32 向量，按名字排序拼接
    model.json     结构与每块权重的 offset/scale
    vocab.json     BPE 词表 {token: id}
    merges.json    BPE 合并规则 [[a, b], ...]，顺序即 rank
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
WEB.mkdir(exist_ok=True)

CKPT = ROOT / "out/run/tiny-gpt-3/checkpoints/best.npz"


def main():
    d = np.load(CKPT)
    cfg = json.loads(Path(str(CKPT) + ".json").read_text())
    cfg["vocab_size"] = int(d["wte"].shape[0])
    cfg["d_model"] = int(d["wte"].shape[1])
    cfg["ctx"] = int(d["wpe"].shape[0])

    blob = bytearray()
    meta = {}
    for name in sorted(d.files):
        a = d[name].astype(np.float32)
        # numpy 里层内矩阵是 (in, out)；转成 (out, in) 让 JS 做 row-major 的 matvec
        if a.ndim == 2 and any(name.startswith(p) for p in ("wqkv", "wo", "w1", "w2")):
            a = a.T.copy()
        if a.ndim == 2:                      # 大矩阵：int8 量化，每张量一个 scale
            scale = float(np.abs(a).max()) / 127.0 or 1.0
            data = np.clip(np.round(a / scale), -127, 127).astype(np.int8).tobytes()
            meta[name] = {"dtype": "i8", "shape": list(a.shape),
                          "offset": len(blob), "scale": scale}
        else:                                # bias / LayerNorm：float32
            data = a.tobytes()
            meta[name] = {"dtype": "f32", "shape": list(a.shape), "offset": len(blob)}
        blob += data

    (WEB / "model.bin").write_bytes(bytes(blob))
    (WEB / "model.json").write_text(json.dumps({"cfg": cfg, "tensors": meta}))
    print(f"model.bin {len(blob)/1e6:.2f} MB, {len(meta)} tensors")

    t = json.loads((ROOT / "checkpoints/tokenizer.json").read_text())
    (WEB / "vocab.json").write_text(json.dumps(t["model"]["vocab"], ensure_ascii=False))
    (WEB / "merges.json").write_text(json.dumps(t["model"]["merges"], ensure_ascii=False))
    added = {a["content"]: a["id"] for a in t.get("added_tokens", [])}
    (WEB / "specials.json").write_text(json.dumps(added, ensure_ascii=False))
    print(f"vocab {len(t['model']['vocab'])}, merges {len(t['model']['merges'])}, specials {added}")


if __name__ == "__main__":
    main()
