// Procedural sample clips from both FlyReact frontends, used by export_sample_clips.py.
// Copied verbatim (logic unchanged) from:
//   - app/flyreact.html (single-file app; its four DEMOS)          -> window.HTML_DEMOS
//   - Replit app artifacts/flyreact/src/lib/demos.ts (types stripped) -> window.REPLIT_DEMOS
// Both draw onto a 320x240 canvas; each clip is 10 s long.
window.HTML_DEMOS = (function () {
  const SW = 320, SH = 240;
  function rng(seed){let a=seed*2654435761>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
const tri=u=>1-Math.abs(2*(((u%1)+1)%1)-1);
const DEMOS={
  invaders:{name:'Sample: Space shooter',draw(c,t){const g=c.createLinearGradient(0,0,0,SH);g.addColorStop(0,'#dbe7f3');g.addColorStop(1,'#9fb3c8');c.fillStyle=g;c.fillRect(0,0,SW,SH);
    const per=1.1,n=Math.floor(t/per);for(let k=Math.max(0,n-3);k<=n;k++){const age=t-k*per;if(age<0)continue;const r=rng(k+7);const x0=50+r()*220,y0=40+r()*120,s=3*Math.exp(1.9*age);if(s>420)continue;
      const x=x0+(x0-160)*age*.6,y=y0+(y0-120)*age*.6;c.fillStyle='#161a24';c.fillRect(x-s/2,y-s/3,s,s*.62);c.fillRect(x-s/2,y+s*.25,s*.18,s*.2);c.fillRect(x+s*.32,y+s*.25,s*.18,s*.2);
      c.fillStyle='#e8f0ff';c.fillRect(x-s*.28,y-s*.12,s*.14,s*.14);c.fillRect(x+s*.14,y-s*.12,s*.14,s*.14);}
    const px=160+90*Math.sin(t*1.3);c.fillStyle='#2b3a55';c.beginPath();c.moveTo(px,SH-34);c.lineTo(px-14,SH-12);c.lineTo(px+14,SH-12);c.fill();}},
  racer:{name:'Sample: Racing',draw(c,t){c.fillStyle='#07081a';c.fillRect(0,0,SW,SH);const vx=160+70*Math.sin(t*.8),vy=92;c.fillStyle='#22165a';c.fillRect(0,0,SW,vy);
    c.strokeStyle='#ff4fd8';c.lineWidth=2;c.beginPath();c.moveTo(vx,vy);c.lineTo(10,SH);c.moveTo(vx,vy);c.lineTo(310,SH);c.stroke();
    for(let i=0;i<12;i++){const p=(t*2.4+i/12)%1,z=p*p,y=vy+(SH-vy)*z,sz=2+z*34,cxp=vx+(160-vx)*z;c.fillStyle='#fdf6b2';c.fillRect(cxp-sz*.08,y,sz*.16,sz*.5);
      c.fillStyle='#4fe3ff';const lx=vx+(-50-vx)*z,rx=vx+(370-vx)*z;c.fillRect(lx-sz*.15,y-sz,sz*.3,sz);c.fillRect(rx-sz*.15,y-sz,sz*.3,sz);}}},
  pong:{name:'Sample: Arcade paddle',draw(c,t){c.fillStyle='#3a3f47';c.fillRect(0,0,SW,SH);c.fillStyle='#6b7280';for(let y=6;y<SH;y+=18)c.fillRect(158,y,4,10);
    const bx=24+tri(t*.45)*272,by=16+tri(t*.7+.3)*208;c.fillStyle='#f5f5f5';c.fillRect(bx-4,by-4,8,8);
    const ly=Math.max(26,Math.min(SH-26,by+18*Math.sin(t*2))),ry=Math.max(26,Math.min(SH-26,by-14*Math.cos(t*1.7)));c.fillRect(10,ly-24,6,48);c.fillRect(SW-16,ry-24,6,48);}},
  puzzle:{name:'Sample: Block puzzle',draw(c,t){c.fillStyle='#f1e6d8';c.fillRect(0,0,SW,SH);c.strokeStyle='rgba(120,100,80,.12)';for(let x=0;x<=SW;x+=40){c.beginPath();c.moveTo(x,0);c.lineTo(x,SH);c.stroke();}
    const cols=['#c9b6e4','#a8d5c2','#f5c6a5','#b6cde8'];const n=Math.floor(t/1.6);
    for(let k=0;k<=n;k++){const age=t-k*1.6,col=(k*3)%8,target=SH-24*(1+Math.floor(k/8));const y=Math.min(-24+age*42,target-24);c.fillStyle=cols[k%4];c.fillRect(col*40+2,y,36,22);}}}
};
  return {
    invaders: (c, t) => DEMOS.invaders.draw(c, t),
    racer: (c, t) => DEMOS.racer.draw(c, t),
    pong: (c, t) => DEMOS.pong.draw(c, t),
    puzzle: (c, t) => DEMOS.puzzle.draw(c, t),
  };
})();
window.REPLIT_DEMOS = (function () {

const tri = (x) => { const m = ((x % 2) + 2) % 2; return m < 1 ? m : 2 - m; };
const ease = (x) => x * x * (3 - 2 * x);
const INVADER = ['00100000100','00010001000','00111111100','01101110110','11111111111','10111111101','10100000101','00011011000'];
function space(ctx, w, h, t) {
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, '#bcd9ee'); g.addColorStop(1, '#eef4f4');
  ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = 'rgba(255,255,255,.7)';
  for (let i = 0; i < 4; i++) { const cx = ((i * 97 + t * 6 * (1 + i * 0.3)) % (w + 120)) - 60; ctx.fillRect(cx, 24 + i * 38, 70, 7); }
  const dur = 1.7;
  for (let i = 0; i < 14; i++) {
    const start = i * 0.72; const p = (t - start) / dur;
    if (p < 0 || p > 1) continue;
    const size = (0.012 + 0.34 * Math.pow(p, 3.2)) * w; const cell = size / 11;
    const fx = 0.5 + Math.sin(i * 2.399) * 0.22; const fy = 0.42 + Math.cos(i * 1.7) * 0.1;
    const cx = (0.5 + (fx - 0.5) * (0.3 + p * 1.1)) * w; const cy = (0.45 + (fy - 0.45) * (0.3 + p * 1.1)) * h;
    ctx.fillStyle = '#161a22';
    for (let r = 0; r < INVADER.length; r++) for (let c = 0; c < 11; c++)
      if (INVADER[r][c] === '1') ctx.fillRect(cx - size / 2 + c * cell, cy - (cell * 8) / 2 + r * cell, cell + 0.5, cell + 0.5);
  }
  ctx.fillStyle = '#1c2230'; ctx.fillRect(w / 2 - 14 + Math.sin(t * 1.4) * w * 0.3, h - 20, 28, 8);
}
function racing(ctx, w, h, t) {
  ctx.fillStyle = '#0a0c1c'; ctx.fillRect(0, 0, w, h);
  const hz = h * 0.42;
  const sky = ctx.createLinearGradient(0, 0, 0, hz); sky.addColorStop(0, '#0a0c1c'); sky.addColorStop(1, '#2a1244');
  ctx.fillStyle = sky; ctx.fillRect(0, 0, w, hz);
  const vx = w / 2 + Math.sin(t * 0.7) * w * 0.14 + Math.sin(t * 1.9) * w * 0.03;
  ctx.fillStyle = '#17182b'; ctx.beginPath(); ctx.moveTo(vx - 6, hz); ctx.lineTo(vx + 6, hz); ctx.lineTo(w * 1.1, h); ctx.lineTo(-w * 0.1, h); ctx.fill();
  const at = (p) => ({ y: hz + p * (h - hz), x: (bx) => vx + (bx - vx) * p });
  const speed = 1.5; const n = 9;
  for (let k = 0; k < n; k++) {
    const z = (k + t * speed) % n / n; const p = z * z * z * 0.98 + 0.02; const a = at(p);
    const lw = Math.max(1.5, p * 14);
    ctx.fillStyle = '#4bf3ff'; ctx.fillRect(vx - lw / 2 + (w / 2 - vx) * p * 0.0, a.y, lw, Math.max(2, p * 34));
    const side = p * w * 0.62;
    for (const s of [-1, 1]) {
      const px = vx + s * side * 1.0; const ph = Math.max(3, p * 70);
      ctx.fillStyle = '#2b2f55'; ctx.fillRect(px - p * 3, a.y - ph, Math.max(2, p * 6), ph);
      ctx.fillStyle = s < 0 ? '#ff3fa4' : '#ffd23f'; ctx.fillRect(px - p * 7, a.y - ph - p * 7, Math.max(3, p * 14), Math.max(3, p * 9));
    }
    ctx.fillStyle = '#ff3fa4'; const ew = Math.max(1, p * 6);
    ctx.fillRect(vx - side * 0.9, a.y, ew, Math.max(2, p * 30)); ctx.fillRect(vx + side * 0.9 - ew, a.y, ew, Math.max(2, p * 30));
  }
  ctx.fillStyle = 'rgba(255,63,164,.35)'; ctx.fillRect(0, hz - 1, w, 2);
}
function pong(ctx, w, h, t) {
  ctx.fillStyle = '#8b8e93'; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = '#a9acb0'; for (let y = 8; y < h; y += 22) ctx.fillRect(w / 2 - 2, y, 4, 11);
  const bx = 16 + tri(t * 0.62) * (w - 32); const by = 8 + tri(t * 0.93 + 0.3) * (h - 16); const ph = h * 0.22;
  const ly = Math.min(h - ph, Math.max(0, 8 + tri(t * 0.93 + 0.18) * (h - 16) - ph / 2));
  const ry = Math.min(h - ph, Math.max(0, 8 + tri(t * 0.93 + 0.42) * (h - 16) - ph / 2));
  ctx.fillStyle = '#d8d9db'; ctx.fillRect(10, ly, 8, ph); ctx.fillRect(w - 18, ry, 8, ph);
  ctx.fillStyle = '#e9e9ea'; ctx.fillRect(bx - 5, by - 5, 10, 10);
}
const PASTELS = ['#f4b8c8', '#b9d8f0', '#c6e8c8', '#f6dfa6', '#d6c4ee', '#f4c9a8'];
const COLS = 6; const SEQ = [2, 3, 2, 1, 3, 4, 2, 3];
function blocks(ctx, w, h, t) {
  ctx.fillStyle = '#f2eee6'; ctx.fillRect(0, 0, w, h);
  const bw = w / (COLS + 2); const bh = h / 10; const x0 = bw;
  ctx.fillStyle = '#e4ded2'; ctx.fillRect(x0, h - bh * 0.35, bw * COLS, bh * 0.35);
  const level = new Array(COLS).fill(0);
  for (let i = 0; i < SEQ.length; i++) {
    const col = SEQ[i]; const rest = h - bh * 0.35 - (level[col] + 1) * bh; level[col]++;
    const start = 0.4 + i * 1.2; const p = (t - start) / 1.4;
    if (p < 0) continue;
    const y = p >= 1 ? rest : -bh + (rest + bh) * ease(Math.min(1, Math.max(0, p)));
    ctx.fillStyle = PASTELS[i % PASTELS.length]; ctx.fillRect(x0 + col * bw + 1, y + 1, bw - 2, bh - 2);
  }
}
return { space, racing, arcade: pong, blocks };

})();
