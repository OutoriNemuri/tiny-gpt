/* tiny-gpt 的纯 JS 推理：int8 权重 + KV cache，一次前向只算新 token */
(function (root) {
  const SQRT2PI = 0.7978845608028654;

  function matvec(w, x, out, rows, cols) {
    // out[r] = dot(w[r*cols ...], x)
    for (let r = 0; r < rows; r++) {
      const base = r * cols;
      let s = 0;
      let c = 0;
      for (; c + 3 < cols; c += 4) {
        s += w[base + c] * x[c] + w[base + c + 1] * x[c + 1] +
             w[base + c + 2] * x[c + 2] + w[base + c + 3] * x[c + 3];
      }
      for (; c < cols; c++) s += w[base + c] * x[c];
      out[r] = s;
    }
  }

  function layernorm(x, g, b, out, d, eps = 1e-5) {
    let mu = 0;
    for (let i = 0; i < d; i++) mu += x[i];
    mu /= d;
    let v = 0;
    for (let i = 0; i < d; i++) { const t = x[i] - mu; v += t * t; }
    v /= d;
    const inv = 1 / Math.sqrt(v + eps);
    for (let i = 0; i < d; i++) out[i] = (x[i] - mu) * inv * g[i] + b[i];
  }

  class TinyGPT {
    constructor(meta, buf) {
      this.cfg = meta.cfg;
      this.T = {};
      for (const [name, info] of Object.entries(meta.tensors)) {
        const n = info.shape.reduce((a, b) => a * b, 1);
        if (info.dtype === 'i8') {
          this.T[name] = { q: new Int8Array(buf.slice(info.offset, info.offset + n)), scale: info.scale, shape: info.shape };
        } else {
          this.T[name] = { f: new Float32Array(buf.slice(info.offset, info.offset + n * 4)), shape: info.shape };
        }
      }
      const c = this.cfg;
      this.d = c.d_model;
      this.H = c.n_head;
      this.hd = c.d_model / c.n_head;
      this.V = c.vocab_size;
      this.L = c.n_layer;
      this.scale = 1 / Math.sqrt(this.hd);
      // 每层 KV cache：ctx * d
      this.kcache = [];
      this.vcache = [];
      for (let i = 0; i < this.L; i++) {
        this.kcache.push(new Float32Array(c.ctx * this.d));
        this.vcache.push(new Float32Array(c.ctx * this.d));
      }
      // 复用缓冲区
      this.buf = {
        x: new Float32Array(this.d), ln: new Float32Array(this.d),
        qkv: new Float32Array(3 * this.d), att: new Float32Array(this.d),
        h: new Float32Array(4 * this.d), o: new Float32Array(this.d),
        scores: new Float32Array(c.ctx), logits: new Float32Array(this.V),
        atmp: new Float32Array(this.d),
      };
      this.t = 0; // 已缓存的 token 数
    }

    reset() { this.t = 0; }

    // 处理一个 token（位置 = this.t），返回 logits
    forward(tok) {
      const c = this.cfg, d = this.d, H = this.H, hd = this.hd, L = this.L;
      const B = this.buf, T = this.T;
      const pos = this.t;
      if (pos >= c.ctx) throw new Error('context full');
      const x = B.x;

      // 词向量 + 位置向量（wte 是 int8）
      const wte = T.wte, wpe = T.wpe;
      const s = wte.scale;
      for (let i = 0; i < d; i++) {
        x[i] = wte.q[tok * d + i] * s + wpe.q[pos * d + i] * wpe.scale;
      }

      for (let l = 0; l < L; l++) {
        const ln = B.ln, qkv = B.qkv, att = B.att;
        layernorm(x, T['ln1g' + l].f, T['ln1b' + l].f, ln, d);
        matvec(T['wqkv' + l].q, ln, qkv, 3 * d, d);
        const ws = T['wqkv' + l].scale;
        const bq = T['bqkv' + l].f;
        for (let i = 0; i < 3 * d; i++) qkv[i] = qkv[i] * ws + bq[i];

        const kc = this.kcache[l], vc = this.vcache[l];
        const koff = pos * d;
        for (let i = 0; i < d; i++) {
          kc[koff + i] = qkv[d + i];
          vc[koff + i] = qkv[2 * d + i];
        }
        // 注意力：对每个 head
        att.fill(0);
        const scores = B.scores;
        for (let h = 0; h < H; h++) {
          const ho = h * hd;
          let mx = -Infinity;
          for (let p = 0; p <= pos; p++) {
            let dot = 0;
            const ko = p * d + ho;
            for (let i = 0; i < hd; i++) dot += qkv[ho + i] * kc[ko + i];
            dot *= this.scale;
            scores[p] = dot;
            if (dot > mx) mx = dot;
          }
          let sum = 0;
          for (let p = 0; p <= pos; p++) { const e = Math.exp(scores[p] - mx); scores[p] = e; sum += e; }
          const inv = 1 / sum;
          for (let p = 0; p <= pos; p++) {
            const pr = scores[p] * inv;
            const vo = p * d + ho;
            for (let i = 0; i < hd; i++) att[ho + i] += pr * vc[vo + i];
          }
        }
        // 输出投影
        matvec(T['wo' + l].q, att, B.o, d, d);
        const wos = T['wo' + l].scale, bo = T['bo' + l].f;
        for (let i = 0; i < d; i++) x[i] += B.o[i] * wos + bo[i];

        // MLP
        layernorm(x, T['ln2g' + l].f, T['ln2b' + l].f, ln, d);
        matvec(T['w1' + l].q, ln, B.h, 4 * d, d);
        const w1s = T['w1' + l].scale, b1 = T['b1' + l].f;
        for (let i = 0; i < 4 * d; i++) {
          const v = B.h[i] * w1s + b1[i];
          B.h[i] = 0.5 * v * (1 + Math.tanh(SQRT2PI * (v + 0.044715 * v * v * v)));
        }
        matvec(T['w2' + l].q, B.h, B.o, d, 4 * d);
        const w2s = T['w2' + l].scale, b2 = T['b2' + l].f;
        for (let i = 0; i < d; i++) x[i] += B.o[i] * w2s + b2[i];
      }

      layernorm(x, T.lnfg.f, T.lnfb.f, B.ln, d);
      // 输出头 = wte^T（权重共享）
      const lg = B.logits;
      const hf = B.ln;
      for (let v = 0; v < this.V; v++) {
        const base = v * d;
        let acc = 0;
        for (let i = 0; i < d; i++) acc += wte.q[base + i] * hf[i];
        lg[v] = acc * wte.scale;
      }
      this.t++;
      return lg;
    }
  }

  root.TinyGPT = TinyGPT;
  if (typeof module !== 'undefined' && module.exports) module.exports = { TinyGPT, layernorm, matvec };
})(typeof window !== 'undefined' ? window : globalThis);
