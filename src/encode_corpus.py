#!/usr/bin/env python3
"""把 corpus.txt 编码成 uint16 token 序列，按文档做训练/验证切分。

多语种配比通过“重复采样”实现：语料里古代名著只有 ~1.2M 字符，
而英文 6.8M，直接拼接会让模型几乎只学英文。这里按来源重复，
把各来源的实际 token 占比拉到大致均衡。
"""
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DOC = "<|doc|>"
REPEAT = {"classics": 3, "gutenberg": 1, "arxiv": 1}  # 见 build_corpus.py 的来源顺序
VAL_FRAC = 0.02


def main():
    tok = Tokenizer.from_file(str(ROOT / "checkpoints/tokenizer.json"))
    doc_id = tok.token_to_id(DOC)
    corpus = (DATA / "corpus.txt").read_text(encoding="utf-8")
    docs = [d for d in corpus.split(DOC) if d.strip()]
    print(f"{len(docs)} docs, tokenizer vocab={tok.get_vocab_size()}")

    n_val = max(1, int(len(docs) * VAL_FRAC))
    val_docs, train_docs = docs[-n_val:], docs[:-n_val]

    def encode_all(block, repeat=1):
        ids = []
        for _ in range(repeat):
            for d in block:
                enc = tok.encode(d).ids
                ids.extend(enc)
                ids.append(doc_id)
        return np.asarray(ids, dtype=np.uint16)

    # 前 5 篇是古籍，随后 5 篇英文书，其余 arXiv —— 按顺序重复古籍
    classics_n = 5
    parts = []
    for i, d in enumerate(train_docs):
        r = REPEAT["classics"] if i < classics_n else 1
        for _ in range(r):
            parts.append(tok.encode(d).ids)
            parts.append([doc_id])
    train = np.concatenate([np.asarray(p, dtype=np.uint16) for p in parts])
    val = encode_all(val_docs)

    DATA.mkdir(exist_ok=True)
    train.tofile(DATA / "train.npy")
    val.tofile(DATA / "val.npy")

    chars = sum(len(d) for d in train_docs)
    meta = {"vocab_size": tok.get_vocab_size(), "doc_id": doc_id,
            "train_tokens": int(train.size), "val_tokens": int(val.size),
            "train_chars": chars, "chars_per_token": round(chars / max(1, train.size), 3)}
    (DATA / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
