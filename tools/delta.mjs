
import fs from 'fs';
const t = JSON.parse(fs.readFileSync('pytab_full.json','utf8'));
function parseRanges(s){ const set=new Set(); if(!s) return set; for (const part of s.split(',')){ const [a,b]=part.split('-'); const lo=parseInt(a,16), hi=b?parseInt(b,16):lo; for(let c=lo;c<=hi;c++) set.add(c);} return set; }
function parseMap(s){ const m=new Map(); for (const part of s.split(';')){ if(!part) continue; const i=part.indexOf('>'); m.set(parseInt(part.slice(0,i),16), part.slice(i+1)); } return m; }
function enc(cps){ cps=cps.sort((a,b)=>a-b); const out=[]; let s=null,p=null; for(const c of cps){ if(s===null){s=p=c;} else if(c===p+1){p=c;} else {out.push(s===p?s.toString(16):s.toString(16)+'-'+p.toString(16)); s=p=c;} } if(s!==null) out.push(s===p?s.toString(16):s.toString(16)+'-'+p.toString(16)); return out.join(','); }
const props = {
  word: [parseRanges(t.word), c => /[\p{L}\p{N}_]/u.test(c)],
  mn: [parseRanges(t.mn), c => /\p{Mn}/u.test(c)],
  alpha: [parseRanges(t.alpha), c => /\p{L}/u.test(c)],
  upper: [parseRanges(t.upper), c => c.toUpperCase()!==c && c.toLowerCase()===c || /\p{Lu}|\p{Lt}/u.test(c)],
  digit: [parseRanges(t.digit), c => /\p{Nd}/u.test(c)],
  space: [parseRanges(t.space), c => /^\s$/u.test(c)],
};
const out = {v: t.v};
for (const [name,[pyset, jsf]] of Object.entries(props)) {
  const add=[], rem=[];
  for (let cp=0; cp<0x110000; cp++){ if(cp>=0xD800&&cp<=0xDFFF) continue; const c=String.fromCodePoint(cp); const j=jsf(c), p=pyset.has(cp); if(p&&!j) add.push(cp); if(!p&&j) rem.push(cp);}
  out[name+'_add']=enc(add); out[name+'_rem']=enc(rem);
  console.log(name, 'add', add.length, 'rem', rem.length);
}
const lower = parseMap(t.lower); const nfkd = parseMap(t.nfkd);
let ld=[], nd=[];
for (let cp=0; cp<0x110000; cp++){ if(cp>=0xD800&&cp<=0xDFFF) continue; const c=String.fromCodePoint(cp);
  const pl = lower.get(cp) ?? c; if (pl !== c.toLowerCase()) ld.push(cp.toString(16)+'>'+pl);
  const pn = nfkd.get(cp) ?? c; if (pn !== c.normalize('NFKD')) nd.push(cp.toString(16)+'>'+pn);
}
out.lower_diff = ld.join(';'); out.nfkd_diff = nd.join(';');
console.log('lower diff', ld.length, 'nfkd diff', nd.length);
const s = JSON.stringify(out);
fs.writeFileSync('../web/src/lib/ml/pyUnicodeDelta.json', s);
console.log('bytes', s.length);
