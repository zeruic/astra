// Max |Δ| over a burst -> heat map PNG (via BMP) + event location stats. usage: node heat.mjs <prefix> <count> <out.png>
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync } from 'node:fs';
const [prefix, countS, outPng] = process.argv.slice(2); const count = Number(countS);
const S = './';
function loadBmp(p){const bmp=p.replace(/\.png$/,'.bmp'); if(!existsSync(bmp)) execFileSync('sips',['-s','format','bmp',p,'--out',bmp],{stdio:'ignore'}); const b=readFileSync(bmp); const off=b.readUInt32LE(10),w=b.readInt32LE(18),h=Math.abs(b.readInt32LE(22)),bpp=b.readUInt16LE(28); const td=b.readInt32LE(22)<0; const st=Math.floor((w*bpp/8+3)/4)*4; const px=new Float32Array(w*h); for(let y=0;y<h;y++){const row=td?y:h-1-y; for(let x=0;x<w;x++){const o=off+row*st+x*(bpp/8); px[y*w+x]=0.114*b[o]+0.587*b[o+1]+0.299*b[o+2];}} return {w,h,px};}
const frames=[]; for(let i=0;i<count;i++) frames.push(loadBmp(`${S}${prefix}-${i}.png`));
const {w,h}=frames[0]; const mx=new Float32Array(w*h);
for(let f=1;f<frames.length;f++){const a=frames[f-1].px,b=frames[f].px; for(let i=0;i<w*h;i++){const d=Math.abs(a[i]-b[i]); if(d>mx[i]) mx[i]=d;}}
// stats: events (>24) by 40-px row band and 80-px column band (excluding the panel x>=960)
const rows={}, cols={}; let total=0;
for(let y=0;y<h;y++)for(let x=0;x<960;x++){ if(mx[y*w+x]>24){ total++; const ry=Math.floor(y/40)*40, cx=Math.floor(x/80)*80; rows[ry]=(rows[ry]||0)+1; cols[cx]=(cols[cx]||0)+1; } }
console.log('pixels with any |Δ|>24 across the burst (x<960):', total);
console.log('by row band:', Object.entries(rows).map(([k,v])=>`${k}:${v}`).join(' '));
console.log('by col band:', Object.entries(cols).map(([k,v])=>`${k}:${v}`).join(' '));
// write a BMP heat map (grayscale, |Δ| scaled x3, red where >24)
const stride=Math.floor((w*3+3)/4)*4; const buf=Buffer.alloc(54+stride*h);
buf.write('BM',0); buf.writeUInt32LE(buf.length,2); buf.writeUInt32LE(54,10); buf.writeUInt32LE(40,14); buf.writeInt32LE(w,18); buf.writeInt32LE(-h,22); buf.writeUInt16LE(1,26); buf.writeUInt16LE(24,28);
for(let y=0;y<h;y++)for(let x=0;x<w;x++){const v=mx[y*w+x]; const o=54+y*stride+x*3; const g=Math.min(255,Math.round(v*3)); if(v>24){buf[o]=0;buf[o+1]=0;buf[o+2]=255;} else {buf[o]=g;buf[o+1]=g;buf[o+2]=g;}}
const bmpOut=outPng.replace(/\.png$/,'.bmp'); writeFileSync(S+bmpOut,buf); execFileSync('sips',['-s','format','png',S+bmpOut,'--out',S+outPng],{stdio:'ignore'}); console.log('wrote',outPng);
