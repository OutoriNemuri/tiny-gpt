/* tiny-gpt 前端：采样 + 流式渲染 */
(function () {
  const $ = (id) => document.getElementById(id);
  const out = $('out'), statsTok = $('stat-tok'), statsSpeed = $('stat-speed'), statsTime = $('stat-time');
  const runBtn = $('run'), stopBtn = $('stop'), clearBtn = $('clear'), promptEl = $('prompt');

  let tok, model, busy = false, abort = false;

  // 文档分隔符在界面上就是段落换行
  const clean = (s) => s.replace(/<\|doc\|>/g, '\n\n').replace(/<\|pad\|>/g, '').replace(/<\|unk\|>/g, '');

  // ---------- 加载 ----------
  async function fetchWithProgress(url, onPct) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(url + ' ' + res.status);
    const total = Number(res.headers.get('content-length')) || 0;
    if (!res.body || !total) return await res.arrayBuffer();
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onPct(Math.min(1, got / total));
    }
    const buf = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    return buf.buffer;
  }

  async function boot() {
    const bar = $('bar'), txt = $('boot-text');
    const t0 = performance.now();
    try {
      txt.textContent = '读取分词器…'; bar.style.width = '8%';
      const [vocab, merges, specials] = await Promise.all([
        fetch('vocab.json').then(r => r.json()),
        fetch('merges.json').then(r => r.json()),
        fetch('specials.json').then(r => r.json()),
      ]);
      tok = new ByteBPE(vocab, merges, specials);
      txt.textContent = '读取权重 4.3 MB…'; bar.style.width = '15%';
      const [meta, buf] = await Promise.all([
        fetch('model.json?v=3').then(r => r.json()),
        fetchWithProgress('model.bin?v=3', p => { bar.style.width = (15 + p * 80) + '%'; }),
      ]);
      txt.textContent = '装配模型…'; bar.style.width = '97%';
      await new Promise(r => setTimeout(r, 30));
      model = new TinyGPT(meta, buf);
      bar.style.width = '100%';
      txt.textContent = `就绪 · ${(performance.now() - t0).toFixed(0)} ms`;
      setTimeout(() => $('boot').classList.add('hide'), 320);
      runBtn.disabled = false;
      window.__ready = true;
    } catch (e) {
      txt.textContent = '加载失败：' + e.message;
      console.error(e);
    }
  }

  // ---------- 采样 ----------
  function sample(logits, opt) {
    const V = logits.length;
    const T = Math.max(opt.temp, 1e-4);
    const lg = Float32Array.from(logits, v => v / T);

    // 重复惩罚
    if (opt.rep > 1 && opt.seen && opt.seen.length) {
      const p = opt.rep;
      for (const id of opt.seen) {
        lg[id] = lg[id] > 0 ? lg[id] / p : lg[id] * p;
      }
    }

    // top-k
    let idx = null;
    if (opt.topk > 0 && opt.topk < V) {
      idx = Array.from({ length: V }, (_, i) => i).sort((a, b) => lg[b] - lg[a]).slice(0, opt.topk);
    }

    // 以候选集算 softmax
    const pool = idx || Array.from({ length: V }, (_, i) => i);
    let mx = -Infinity;
    for (const i of pool) if (lg[i] > mx) mx = lg[i];
    let sum = 0;
    const probs = new Float32Array(pool.length);
    for (let k = 0; k < pool.length; k++) {
      const e = Math.exp(lg[pool[k]] - mx);
      probs[k] = e; sum += e;
    }
    for (let k = 0; k < pool.length; k++) probs[k] /= sum;

    // top-p
    let cut = pool.length;
    if (opt.topp < 1) {
      let acc = 0;
      cut = 0;
      while (cut < pool.length && acc < opt.topp) { acc += probs[cut]; cut++; }
      cut = Math.max(1, cut);
      let s2 = 0;
      for (let k = 0; k < cut; k++) s2 += probs[k];
      for (let k = 0; k < cut; k++) probs[k] /= s2;
    }

    let r = Math.random(), pick = 0;
    for (let k = 0; k < cut; k++) {
      r -= probs[k];
      if (r <= 0) { pick = k; break; }
      pick = k;
    }
    return pool[pick];
  }

  // ---------- 生成 ----------
  async function generate() {
    if (busy || !model) return;
    busy = true; abort = false;
    runBtn.disabled = true; stopBtn.disabled = false;

    const opt = {
      temp: +$('temp').value, topk: +$('topk').value, topp: +$('topp').value,
      max: +$('max').value, rep: +$('rep').value, seen: [],
    };
    const prompt = promptEl.value || '';
    const ids = tok.encode(prompt);

    out.innerHTML = '';
    const span = document.createElement('span');
    const caret = document.createElement('span');
    caret.className = 'cursor';
    span.textContent = clean(tok.decode(ids));
    out.append(span, caret);

    model.reset();
    const ctx = model.cfg.ctx;
    // 若 prompt 过长，只保留尾部
    let ctxIds = ids.slice(-Math.min(ids.length, ctx - 1));
    model.reset();
    let lg = null;
    for (const id of ctxIds) lg = model.forward(id);
    if (!lg) lg = model.forward(tok.specials['<|doc|>'] ?? 0);

    let shown = span.textContent.length;
    const t0 = performance.now();
    let n = 0;

    for (let step = 0; step < opt.max; step++) {
      if (abort) break;

      // 上下文满了就滑动窗口：保留尾部 3/4，重算 KV
      if (model.t >= ctx) {
        const keep = Math.floor(ctx * 0.75);
        const tail = ctxIds.slice(-keep);
        model.reset();
        let last = null;
        for (const id of tail) last = model.forward(id);
        ctxIds = tail;
        lg = last;
      }

      const id = sample(lg, opt);
      ctxIds.push(id);
      opt.seen.push(id);

      lg = model.forward(id);
      n++;

      const text = clean(tok.decode(ctxIds));
      if (text.length > shown) {
        span.textContent = text;
        shown = text.length;
      }

      if (n % 4 === 0 || step === opt.max - 1) {
        const dt = (performance.now() - t0) / 1000;
        statsTok.textContent = n + ' tok';
        statsSpeed.textContent = (n / dt).toFixed(1) + ' tok/s';
        statsTime.textContent = dt.toFixed(1) + ' s';
        await new Promise(r => setTimeout(r, 0));  // 让出主线程，保持可交互
      }
    }

    caret.remove();
    busy = false; runBtn.disabled = false; stopBtn.disabled = true;
  }

  // ---------- 绑定 ----------
  const bind = (id, label, fmt) => {
    const el = $(id), v = $(label);
    const upd = () => { v.textContent = fmt(+el.value); };
    el.addEventListener('input', upd); upd();
  };
  bind('temp', 'v-temp', v => v.toFixed(2));
  bind('topk', 'v-topk', v => v | 0);
  bind('topp', 'v-topp', v => v.toFixed(2));
  bind('max', 'v-max', v => v | 0);
  bind('rep', 'v-rep', v => v.toFixed(2));

  document.querySelectorAll('.chips button').forEach(b => {
    b.addEventListener('click', () => { promptEl.value = b.dataset.p; promptEl.focus(); });
  });

  runBtn.addEventListener('click', generate);
  stopBtn.addEventListener('click', () => { abort = true; });
  clearBtn.addEventListener('click', () => {
    out.innerHTML = '<span class="placeholder">在下面写几个字，或者点一个提示语。</span>';
    statsTok.textContent = '0 tok'; statsSpeed.textContent = '—'; statsTime.textContent = '—';
  });

  runBtn.disabled = true;
  boot();
})();
