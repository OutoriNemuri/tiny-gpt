const fs=require('fs');
const {ByteBPE}=require('/var/minis/workspace/tiny-gpt/web/tokenizer.js');
const {TinyGPT}=require('/var/minis/workspace/tiny-gpt/web/model.js');
const W='/var/minis/workspace/tiny-gpt/web/';
const meta=JSON.parse(fs.readFileSync(W+'model.json'));
const buf=fs.readFileSync(W+'model.bin');
const ab=buf.buffer.slice(buf.byteOffset, buf.byteOffset+buf.byteLength);
const m=new TinyGPT(meta, ab);
const V=JSON.parse(fs.readFileSync(W+'vocab.json')), M=JSON.parse(fs.readFileSync(W+'merges.json')), S=JSON.parse(fs.readFileSync(W+'specials.json'));
const b=new ByteBPE(V,M,S);
const prompts=["学而时习之，不亦说乎？","孟子见梁惠王。","The quick brown fox"];
const res=[];
for(const p of prompts){
  const ids=b.encode(p); m.reset(); let lg=null;
  const t0=Date.now();
  for(const id of ids) lg=m.forward(id);
  const dt=(Date.now()-t0)/ids.length;
  const idx=Array.from(lg.keys()).sort((a,c)=>lg[c]-lg[a]).slice(0,10);
  res.push({prompt:p, ids, ms_per_tok:dt, top:idx.map(i=>[i,b.decode([i]),+lg[i].toFixed(3)])});
  console.log(p, 'ids',ids.length,'ms/tok',dt.toFixed(1));
  console.log(' top10:', idx.map(i=>b.decode([i])).join(' | '));
}
fs.writeFileSync('/tmp/js_forward.json', JSON.stringify(res));
