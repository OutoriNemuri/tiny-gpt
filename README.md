# tiny-gpt

一个从零实现的小型语言模型：**没有 PyTorch，没有深度学习框架**，只有 numpy（手写前向 + 反向传播）和一个 byte-level BPE 分词器。

语料是中外对照的混合体：文言古籍 + 英文公版小说 + arXiv 论文摘要。

## 结构

```
src/build_corpus.py     原始语料 → data/corpus.txt（去重、清洗、统一分隔符）
src/train_tokenizer.py  训练 8192 词表 byte-level BPE（HF tokenizers）
src/encode_corpus.py    语料 → train.npy / val.npy（uint16），按来源做重复配比
src/model.py            decoder-only Transformer + 手写反向传播 + AdamW
src/train.py            训练循环（warmup + cosine、梯度裁剪、日志、checkpoint）
src/sample.py           top-k / top-p 采样生成
src/gradcheck.py        数值梯度校验（每个参数张量都查）
```

模型：Pre-LN、无 bias 之外的多余结构、lm_head 与词嵌入共享权重。

## 语料（约 800 万字符 / 500 万 token）

| 来源 | 内容 | 字符 |
|---|---|---|
| 古籍 | 史记、孟子、左传、庄子、战国策（[NiuTrans/Classical-Modern](https://github.com/NiuTrans/Classical-Modern)） | 1.16 M |
| 英文文学 | Pride and Prejudice、Moby Dick、A Tale of Two Cities、The Count of Monte Cristo、Romeo and Juliet（Project Gutenberg） | 3.68 M |
| 论文 | arXiv cs.CL / cs.LG / cs.AI 最新 2000 篇摘要 | 3.10 M |

古籍在编码时重复 3 次，避免 8:1 的语种失衡把模型训成纯英文模型。

## 本地运行

```bash
pip install -r requirements.txt

# 1. 抓原始语料（需要联网）
#    古籍：git sparse-checkout 上述仓库的 5 个目录到 data/cm
#    英文：curl https://gutenberg.pglaf.org/cache/epub/<id>/pg<id>.txt
#    论文：curl "https://export.arxiv.org/api/query?..." -o data/arxiv.xml
python3 src/build_corpus.py

# 2. 分词器 + 编码（仓库里已带训练好的 tokenizer.json）
python3 src/encode_corpus.py

# 3. 训练 / 生成
python3 src/train.py --steps 3000 --d-model 192 --n-layer 6 --n-head 6 --batch 12
python3 src/sample.py "学而时习之" --tokens 200 --ckpt checkpoints/best.npz
```

## CI 训练（GitHub Actions，手动触发）

`.github/workflows/train.yml` 只有 `workflow_dispatch`，push 不会自动消耗额度。

Actions → train → Run workflow，可以填步数、d_model、层数、批大小、学习率。
跑完把 `best.npz` + 日志 + 采样输出上传成 artifact（保留 5 天），同名 artifact 可以填进 `resume_artifact` 续训。

> 公开仓库的标准 runner 不计分钟数，这也是仓库设成 public 的原因。

## 说明

- 这是 CPU 上能跑通的最小完整链路，不是有实用价值的对话模型：参数量在 2M–5M 量级，只学了 1 个 epoch。
- 数值梯度校验（`src/gradcheck.py`）是改模型后的第一道防线：任何一个矩阵转置写错都会在这里暴露。
- 在 iSH 这类环境下务必 `OPENBLAS_NUM_THREADS=1`：小矩阵乘法开多线程会慢 100 倍。

## 网页版（纯前端推理）

**https://outorinemuri.github.io/tiny-gpt/**

模型被量化成 int8（4.3 MB）后直接跑在浏览器里，没有后端：
`web/tokenizer.js` 复刻 HF 的 ByteLevel BPE（与 Python 逐 id 一致），
`web/model.js` 是带 KV cache 的 JS 前向（logits top-10 与 numpy 完全一致）。

可调参数：temperature、top-k、top-p、max tokens、repetition penalty。
实测 iPhone Safari 上 47–56 tok/s，比 iSH 里的 numpy 快约 40 倍。

上下文只有 128 token，超过后会自动滑动窗口（保留尾部 3/4 重建 KV cache）。

导出：`python3 tools/export_web.py`（从 `out/run/*/checkpoints/best.npz` 生成 `web/` 下的产物）。
