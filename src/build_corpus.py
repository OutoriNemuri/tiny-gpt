#!/usr/bin/env python3
"""把原始语料整理成干净的训练文本。

输入:  data/cm/**/text.txt      文言古籍（NiuTrans/Classical-Modern）
        data/en_*.txt             Project Gutenberg 公版书
        data/arxiv.xml            arXiv API 摘要
输出:  data/corpus.txt           纯文本，文档之间用 <|doc|> 分隔
       data/stats.json           各来源字符数统计
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DOC = "<|doc|>"


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t\u3000]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def load_classics():
    docs = []
    base = DATA / "cm" / "古文原文"
    if not base.exists():
        return docs
    for book in sorted(base.iterdir()):
        if not book.is_dir():
            continue
        chunks = []
        for f in sorted(book.rglob("*.txt")):
            t = clean_text(f.read_text(encoding="utf-8", errors="ignore"))
            if t:
                chunks.append(t)
        if chunks:
            docs.append((book.name, "\n\n".join(chunks)))
    return docs


GUT_START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
GUT_END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I | re.S)


def load_gutenberg():
    docs = []
    for f in sorted(DATA.glob("en_*.txt")):
        t = f.read_text(encoding="utf-8", errors="ignore")
        m = GUT_START.search(t)
        if m:
            t = t[m.end():]
        m = GUT_END.search(t)
        if m:
            t = t[:m.start()]
        t = clean_text(t)
        if t:
            docs.append((f.stem, t))
    return docs


def load_arxiv():
    import xml.etree.ElementTree as ET
    ns = {"a": "http://www.w3.org/2005/Atom"}
    docs = []
    p = DATA / "arxiv.xml"
    if not p.exists():
        return docs
    root = ET.parse(p).getroot()
    for e in root.findall("a:entry", ns):
        title = re.sub(r"\s+", " ", (e.findtext("a:title", "", ns) or "")).strip()
        summ = re.sub(r"\s+", " ", (e.findtext("a:summary", "", ns) or "")).strip()
        cats = ",".join(c.get("term", "") for c in e.findall("a:category", ns))
        if title and summ:
            docs.append((cats, f"{title}\nAbstract: {summ}"))
    return docs


def main():
    parts, stats = [], {}
    for name, loader in (("classics", load_classics), ("gutenberg", load_gutenberg), ("arxiv", load_arxiv)):
        docs = loader()
        chars = sum(len(t) for _, t in docs)
        stats[name] = {"docs": len(docs), "chars": chars}
        print(f"{name:10s} {len(docs):5d} docs  {chars/1e6:6.2f} M chars", file=sys.stderr)
        for _, t in docs:
            parts.append(t)

    corpus = f"\n{DOC}\n".join(parts)
    out = DATA / "corpus.txt"
    out.write_text(corpus, encoding="utf-8")
    stats["total"] = {"docs": len(parts), "chars": len(corpus)}
    (DATA / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}  {len(corpus)/1e6:.2f} M chars", file=sys.stderr)


if __name__ == "__main__":
    main()
