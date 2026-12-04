import json
from tokenizers import Tokenizer
tok = Tokenizer.from_file('checkpoints/tokenizer.json')
cases = [
 "学而时习之，不亦说乎？",
 "The quick brown fox jumps over the lazy dog.",
 "Abstract: We propose a new method (2024) with 3.5% gain.",
 "孟子见梁惠王。王曰：叟！不远千里而来。",
 "  leading space and\ttabs\n\nnewlines ",
 "混合 texto 与 数字 1234567890",
 "《史记》卷七 —— 项羽本纪",
 "emoji 😀 and ünïcode",
 "",
]
out = [{"text": c, "ids": tok.encode(c).ids, "back": tok.decode(tok.encode(c).ids)} for c in cases]
json.dump(out, open('/tmp/tok_cases.json','w'), ensure_ascii=False)
print('cases', len(out))
