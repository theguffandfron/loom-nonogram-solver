// Reinforced sum-product messages over clue automata, then exact probing/DFS repair.
// Fixed-seed xorshift supplies deterministic tie-breaking noise; no clocks or external state.
import { mkdirSync, readdirSync, readFileSync, writeFileSync, unlinkSync, existsSync, chmodSync } from 'node:fs';
import { join } from 'node:path';
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
function parse(text) {
  const a = text.trimEnd().split(/\r?\n/);
  const [w,h] = a.shift().trim().split(/\s+/).map(Number);
  const clues = a.map(s => s.trim().split(/\s+/).map(Number).filter(v => v > 0));
  return {w,h,clues};
}
function line(cells, clue) {
  const zero = [], one = [];
  const add = () => {zero.push(-1); one.push(-1); return zero.length-1;};
  let gap = add();
  for (let k=0;k<clue.length;k++) {
    zero[gap]=gap;
    let cur=gap;
    for(let j=0;j<clue[k];j++) {const next=add(); one[cur]=next; cur=next;}
    if(k+1<clue.length) {gap=add();zero[cur]=gap;} else gap=cur;
  }
  zero[gap]=gap;
  const s=zero.length;
  return {cells,zero,one,s,end:gap,f:new Float64Array((cells.length+1)*s),b:new Float64Array((cells.length+1)*s)};
}
function exact(p, initial, cap) {
  const {w,h,clues}=p, n=w*h;
  const lines=[];
  for(let y=0;y<h;y++) lines.push(line(Array.from({length:w},(_,x)=>y*w+x),clues[y]));
  for(let x=0;x<w;x++) lines.push(line(Array.from({length:h},(_,y)=>y*w+x),clues[h+x]));
  // Bound transition work, not elapsed time; big lines consume more of the cap.
  const budget = cap;
  let work=0,nodes=0,probes=0,bestKnown=0,best=new Int8Array(n).fill(-1),exhausted=false;
  function propagate(g,initial) {
    const queued=new Uint8Array(w+h),q=[];
    function push(i) {if(!queued[i]) {queued[i]=1;q.push(i);}}
    if(initial===undefined) {for(let i=0;i<w+h;i++) push(i);} else {push(Math.floor(initial/w));push(h+initial%w);}
    const prob=new Float64Array(n).fill(-1);
    for(let head=0;head<q.length;head++) {
      const li=q[head];queued[li]=0;
      const {cells,zero,one,s,end,f,b}=lines[li],len=cells.length;
      work+=len*s;
      if(work>budget) {exhausted=true;return null;}
      f.fill(0);f[0]=1;
      for(let i=0;i<len;i++) {
        const v=g[cells[i]],off=i*s,next=off+s;
        for(let t=0;t<s;t++) if(f[off+t]) {
          if(v!==1&&zero[t]>=0) f[next+zero[t]]+=f[off+t];
          if(v!==0&&one[t]>=0) f[next+one[t]]+=f[off+t];
        }
      }
      const count=f[len*s+end];
      if(!count) return false;
      b.fill(0);b[len*s+end]=1;
      for(let i=len-1;i>=0;i--) {
        const v=g[cells[i]],off=i*s,next=off+s;
        let c0=0,c1=0;
        for(let t=0;t<s;t++) {
          let a=0,d=0;
          if(v!==1&&zero[t]>=0) a=b[next+zero[t]];
          if(v!==0&&one[t]>=0) d=b[next+one[t]];
          b[off+t]=a+d;c0+=f[off+t]*a;c1+=f[off+t]*d;
        }
        const cell=cells[i];
        if(g[cell]<0) {
          if(!c0||!c1) {g[cell]=c0?0:1;push(li<h?h+cell%w:Math.floor(cell/w));}
          else prob[cell]=c1/(c0+c1);
        }
      }
    }
    let known=0;
    for(const v of g) if(v>=0) known++;
    if(known>bestKnown) {bestKnown=known;best=g.slice();}
    return prob;
  }
  function search(g,initial,depth) {
    if(exhausted||depth>n) return null;
    nodes++;
    let probs=propagate(g,initial);
    if(!probs) return null;
    for(;;) {
      const candidates=[];
      for(let c=0;c<n;c++) if(g[c]<0) {
        let neighbors=0;
        if(c%w&&g[c-1]>=0) neighbors++;
        if(c%w+1<w&&g[c+1]>=0) neighbors++;
        if(c>=w&&g[c-w]>=0) neighbors++;
        if(c+w<n&&g[c+w]>=0) neighbors++;
        candidates.push({c,rank:Math.abs((probs[c]<0?0.5:probs[c])-0.5)+neighbors*0.03});
      }
      if(!candidates.length) return g;
      candidates.sort((a,b)=>b.rank-a.rank||a.c-b.c);
      let forced=false,choice=null,quality=-1;
      // Probe promising cells in both directions. Merge common implications.
      for(let k=0;k<Math.min(depth===0?candidates.length:depth<3?96:16,candidates.length);k++) {
        const c=candidates[k].c,a=g.slice(),b=g.slice();a[c]=0;b[c]=1;probes+=2;
        const pa=propagate(a,c),pb=propagate(b,c);
        if(exhausted) return null;
        if(!pa&&!pb) return null;
        if(!pa||!pb) {g=!pa?b:a;probs=!pa?pb:pa;forced=true;break;}
        let na=0,nb=0,common=0;
        for(let j=0;j<n;j++) if(g[j]<0) {
          if(a[j]>=0) na++;if(b[j]>=0) nb++;
          if(a[j]>=0&&a[j]===b[j]) {g[j]=a[j];common++;}
        }
        if(common) {probs=propagate(g);if(!probs) return null;forced=true;break;}
        const score=(na+1)*(nb+1);
        if(score>quality) {quality=score;choice={a,b,na,nb,c};}
      }
      if(forced) continue;
      // A more strongly propagating branch is more likely to expose a conflict.
      if(choice) {
        const order=choice.na>=choice.nb?[choice.a,choice.b]:[choice.b,choice.a];
        for(const child of order) {const result=search(child,undefined,depth+1);if(result) return result;if(exhausted) return null;}
        return null;
      }
      return null;
    }
  }
  const result=search(initial ?? new Int8Array(n).fill(-1),undefined,0);
  console.error(JSON.stringify({size:`${w}x${h}`,solved:!!result,nodes,probes,work,budget,known:bestKnown}));
  return {result,best,work};
}
function soft({w,h,clues}){
const N=w*h,lines=[];let seed=1234567;const rand=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return(seed>>>0)/4294967296;};
function line(cells,clue){const z=[],o=[];const add=()=>{z.push(-1);o.push(-1);return z.length-1;};let gap=add();for(let k=0;k<clue.length;k++){z[gap]=gap;let cur=gap;for(let j=0;j<clue[k];j++){let next=add();o[cur]=next;cur=next;}if(k+1<clue.length){gap=add();z[cur]=gap;}else gap=cur;}z[gap]=gap;const s=z.length;return {cells,z,o,s,end:gap,f:new Float64Array((cells.length+1)*s),b:new Float64Array((cells.length+1)*s)};}
for(let y=0;y<h;y++)lines.push(line(Array.from({length:w},(_,x)=>y*w+x),clues[y]));for(let x=0;x<w;x++)lines.push(line(Array.from({length:h},(_,y)=>y*w+x),clues[h+x]));
const a=new Float64Array(N),b=new Float64Array(N),rein=new Float64Array(N),g=new Int8Array(N);let best=Infinity,bestGrid=null,bestConfidence=null;
for(let restart=0;restart<1;restart++){
 a.fill(0);b.fill(0);rein.fill(0);
 for(let iter=0;iter<400;iter++){
 let error=0;
 for(let li=0;li<lines.length;li++){
 const {cells,z,o,s,end,f,b:back}=lines[li],L=cells.length,src=li<h?b:a,dst=li<h?a:b;
 const probs=cells.map(c=>1/(1+Math.exp(-Math.max(-30,Math.min(30,src[c]+rein[c])))));
 f.fill(0);f[0]=1;
 for(let i=0;i<L;i++){const p=probs[i],off=i*s,next=off+s;let norm=0;for(let t=0;t<s;t++)if(f[off+t]){if(z[t]>=0)f[next+z[t]]+=f[off+t]*(1-p);if(o[t]>=0)f[next+o[t]]+=f[off+t]*p;}for(let t=0;t<s;t++)norm+=f[next+t];if(norm)for(let t=0;t<s;t++)f[next+t]/=norm;}
 back.fill(0);back[L*s+end]=1;
 for(let i=L-1;i>=0;i--){const p=probs[i],off=i*s,next=off+s;let norm=0,c0=0,c1=0;for(let t=0;t<s;t++){const x=z[t]>=0?back[next+z[t]]:0,y=o[t]>=0?back[next+o[t]]:0;back[off+t]=(1-p)*x+p*y;norm+=back[off+t];c0+=f[off+t]*x;c1+=f[off+t]*y;}if(norm)for(let t=0;t<s;t++)back[off+t]/=norm;const msg=Math.max(-30,Math.min(30,Math.log((c1+1e-100)/(c0+1e-100))));const c=cells[i];dst[c]=dst[c]*0.5+msg*0.5;}
 }
 const strength=Math.min(1.2,iter/1000);
 for(let c=0;c<N;c++){const x=a[c]+b[c]+(rand()-0.5)*0.02;rein[c]=strength*x;g[c]=x>=0?1:0;}
 for(let li=0;li<lines.length;li++){const {cells,z,o,end}=lines[li];let state=0;for(const c of cells){state=g[c]?o[state]:z[state];if(state<0)break;}if(state!==end)error++;}
 if(error<best){best=error;bestGrid=g.slice();bestConfidence=Float64Array.from(a,(v,c)=>Math.abs(v+b[c]));}
 if(!error)return {grid:g,confidence:bestConfidence,error,iterations:iter+1};
 }
}
return {grid:bestGrid,confidence:bestConfidence,error:best,iterations:400};
}
function solve(p) {
  const n=p.w*p.h;
  const softResult=soft(p);
  console.error(JSON.stringify({size:`${p.w}x${p.h}`,softErrors:softResult.error,iterations:softResult.iterations}));
  if(!softResult.error) return softResult.grid;
  const order=Array.from({length:n},(_,c)=>c).sort((a,b)=>softResult.confidence[a]-softResult.confidence[b]||a-b);
  let remaining=100000000;
  for(const fraction of [0.25,0.5,0.75,1]) {
    const initial=softResult.grid.slice();
    for(const c of order.slice(0,Math.ceil(n*fraction))) initial[c]=-1;
    const attempt=exact(p,initial,remaining);
    remaining-=attempt.work;
    if(attempt.result) return attempt.result;
    if(remaining<=0) break;
  }
  return softResult.grid;
}
for(const id of readdirSync(INPUT).filter(s=>/^i\d{3}$/.test(s)).sort()) {
  const p=parse(readFileSync(join(INPUT,id,'puzzle.txt'),'utf8'));
  const grid=solve(p);
  const text=Array.from({length:p.h},(_,y)=>Array.from({length:p.w},(_,x)=>grid[y*p.w+x]===1?'#':'.').join('')).join('\n')+'\n';
  const dir=join(OUTPUT,id);mkdirSync(dir,{recursive:true,mode:0o755});chmodSync(dir,0o755);
  const dest=join(dir,'solution.txt');if(existsSync(dest)) unlinkSync(dest);
  writeFileSync(dest,text,{mode:0o644,flag:'wx'});chmodSync(dest,0o644);
}
