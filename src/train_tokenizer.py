#!/usr/bin/env python3
"""训练 byte-level BPE 分词器，并把语料编码成 token id。

用法:
    python3 src/train_tokenizer.py --vocab 8192
    python3 src/encode_corpus.py

产物:
    checkpoints/tokenizer.json     HuggingFace tokenizers 格式
    data/{train,val}.npy           uint16 token id 序列
    data/meta.json                 词表大小、切分位置等
"""
import argparse
import json
from pathlib import Path

from tokenizers import ByteLevelBPETokenizer, Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CKPT = ROOT / "checkpoints"

SPECIALS = ["<|doc|>", "<|pad|>", "<|unk|>"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--min-freq", type=int, default=2)
    args = ap.parse_args()

    corpus = DATA / "corpus.txt"
    tok = Tokenizer(BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=args.vocab,
        min_frequency=args.min_freq,
        special_tokens=SPECIALS,
        initial_alphabet=ByteLevel.alphabet(),  # 256 个字节全部保留，保证任何输入可编码
        show_progress=False,
    )
    tok.train([str(corpus)], trainer)

    CKPT.mkdir(parents=True, exist_ok=True)
    out = CKPT / "tokenizer.json"
    tok.save(str(out))

    # 自检：round-trip 无损
    samples = [
        "学而时习之，不亦说乎？",
        "The quick brown fox jumps over the lazy dog.",
        "神经网络语言模型的缩放定律 (scaling laws) — 2024",
        "日本語のテキスト and Ελληνικά",
    ]
    for s in samples:
        ids = tok.encode(s).ids
        back = tok.decode(ids)
        assert back == s, f"round-trip failed: {s!r} -> {back!r}"
    print(f"vocab={tok.get_vocab_size()}  round-trip OK")
    print("样例:", samples[0], "->", tok.encode(samples[0]).ids[:12], "...")
    print("样例:", samples[1], "->", tok.encode(samples[1]).ids[:12], "...")

    meta = {"vocab_size": tok.get_vocab_size(), "specials": SPECIALS,
            "doc_id": tok.token_to_id("<|doc|>")}
    (DATA / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
