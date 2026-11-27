import { execFileSync } from 'node:child_process';
import { readFileSync, existsSync } from 'node:fs';
const [prefix, countS, ...z] = process.argv.slice(2); const [x0,y0,x1,y1] = z.map(Number);
const S = './';
function loadBmp(p){const bmp=p.replace(/\.png$/,'.bmp'); if(!existsSync(bmp)) execFileSync('sips',['-s','format','bmp',p,'--out',bmp],{stdio:'ignore'}); const b=readFileSync(bmp); const off=b.readUInt32LE(10),w=b.readInt32LE(18),h=Math.abs(b.readInt32LE(22)),bpp=b.readUInt16LE(28); const td=b.readInt32LE(22)<0; const st=Math.floor((w*bpp/8+3)/4)*4; const px=new Float32Array(w*h); for(let y=0;y<h;y++){const row=td?y:h-1-y; for(let x=0;x<w;x++){const o=off+row*st+x*(bpp/8); px[y*w+x]=0.114*b[o]+0.587*b[o+1]+0.299*b[o+2];}} return {w,h,px};}
const out=[]; for(let i=0;i<Number(countS);i++){const f=loadBmp(`${S}${prefix}-${i}.png`); let s=0,n=0,bright=0; for(let y=y0;y<y1;y++)for(let x=x0;x<x1;x++){const v=f.px[y*f.w+x]; s+=v;n++; if(v>120) bright++;} out.push(`${(s/n).toFixed(1)}/${bright}`);}
console.log(prefix.padEnd(10), 'mean lum / px>120 per frame:', out.join(' '));
