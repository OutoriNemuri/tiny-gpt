/* byte-level BPE，复刻 HF tokenizers 的 ByteLevel 行为（无 normalizer，无 prefix space） */
(function (root) {
  function bytesToUnicode() {
    const bs = [], cs = [];
    for (let i = 33; i <= 126; i++) { bs.push(i); cs.push(i); }
    for (let i = 161; i <= 172; i++) { bs.push(i); cs.push(i); }
    for (let i = 174; i <= 255; i++) { bs.push(i); cs.push(i); }
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
    }
    const enc = {}, dec = {};
    for (let i = 0; i < bs.length; i++) {
      enc[bs[i]] = String.fromCharCode(cs[i]);
      dec[String.fromCharCode(cs[i])] = bs[i];
    }
    return { enc, dec };
  }
  const { enc: BYTE_TO_CHAR, dec: CHAR_TO_BYTE } = bytesToUnicode();

  // HF ByteLevel pre-tokenizer 的正则（use_regex=true, add_prefix_space=false）
  const PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

  const decoder = new TextDecoder('utf-8', { fatal: false });
  const encoder = new TextEncoder();

  class ByteBPE {
    constructor(vocab, merges, specials = {}) {
      this.vocab = vocab;                       // token(string) -> id
      this.inv = new Array(Object.keys(vocab).length); // id -> token
      for (const [k, v] of Object.entries(vocab)) this.inv[v] = k;
      this.ranks = new Map();
      merges.forEach(([a, b], i) => this.ranks.set(a + ' ' + b, i));
      this.specials = specials;                 // "<|doc|>" -> id
      this.specialRe = Object.keys(specials).length
        ? new RegExp('(' + Object.keys(specials).map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'g')
        : null;
      this.unk = specials['<|unk|>'] ?? 0;
    }

    _bpe(chunk) {
      let word = Array.from(chunk);
      if (word.length < 2) return word;
      const pairs = () => {
        const p = [];
        for (let i = 0; i < word.length - 1; i++) p.push(word[i] + ' ' + word[i + 1]);
        return p;
      };
      while (true) {
        const ps = pairs();
        let best = -1, bestRank = Infinity;
        for (const p of ps) {
          const r = this.ranks.get(p);
          if (r !== undefined && r < bestRank) { bestRank = r; best = p; }
        }
        if (best === null || best === -1) break;
        const [a, b] = best.split(' ');
        const next = [];
        for (let i = 0; i < word.length; i++) {
          if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
            next.push(a + b); i++;
          } else next.push(word[i]);
        }
        if (next.length === word.length) break;
        word = next;
        if (word.length === 1) break;
      }
      return word;
    }

    encode(text, { allowSpecials = true } = {}) {
      const ids = [];
      const pieces = [];
      if (allowSpecials && this.specialRe) {
        let last = 0, m;
        this.specialRe.lastIndex = 0;
        while ((m = this.specialRe.exec(text)) !== null) {
          if (m.index > last) pieces.push({ t: text.slice(last, m.index) });
          pieces.push({ sp: m[1] });
          last = m.index + m[1].length;
        }
        if (last < text.length) pieces.push({ t: text.slice(last) });
      } else pieces.push({ t: text });

      for (const p of pieces) {
        if (p.sp !== undefined) { ids.push(this.specials[p.sp]); continue; }
        // 顺序很重要：先按正则切原始文本，再逐段做 byte→unicode 映射（HF ByteLevel 的行为）
        const chunks = p.t.match(PAT) || [];
        for (const c of chunks) {
          const bytes = encoder.encode(c);
          let mapped = '';
          for (const b of bytes) mapped += BYTE_TO_CHAR[b];
          for (const sym of this._bpe(mapped)) {
            const id = this.vocab[sym];
            ids.push(id === undefined ? this.unk : id);
          }
        }
      }
      return ids;
    }

    decode(ids) {
      let s = '';
      for (const id of ids) {
        const t = this.inv[id];
        if (t === undefined) continue;
        if (this.specials[t] !== undefined) { s += t; continue; }
        s += t;
      }
      const bytes = [];
      for (const ch of s) {
        const b = CHAR_TO_BYTE[ch];
        if (b !== undefined) bytes.push(b);
      }
      return decoder.decode(new Uint8Array(bytes));
    }
  }

  root.ByteBPE = ByteBPE;
  if (typeof module !== 'undefined' && module.exports) module.exports = { ByteBPE };
})(typeof window !== 'undefined' ? window : globalThis);
