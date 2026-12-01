// Renderizador visual compartilhado. Não altera os landmarks enviados à IA.
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[17,0]];
const TIPS = new Set([4,8,12,16,20]);
const PALM = [0,5,9,13,17];
export function drawHandOverlay(canvas, result, time = performance.now()) {
  const ctx = canvas.getContext('2d');
  if (!ctx || !canvas.width || !canvas.height) return;
  const w=canvas.width, h=canvas.height;
  ctx.clearRect(0,0,w,h);
  const unit=Math.max(.7, Math.min(w,h)/480);
  const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  (result?.landmarks || []).forEach((landmarks,index)=>{
    if(landmarks.length!==21 || landmarks.some(p=>![p.x,p.y,p.z].every(Number.isFinite))) return;
    const points=landmarks.map(p=>({x:p.x*w,y:p.y*h,z:p.z}));
    const cyan=index%2===0?'#5deeff':'#b7b5ff', blue=index%2===0?'#3475ff':'#8a64ff';
    const depth=points.map(p=>p.z), min=Math.min(...depth), range=Math.max(.001,Math.max(...depth)-min);
    const size=p=>.85+.35*(1-(p.z-min)/range);
    const path=ids=>{ctx.beginPath(); ids.forEach((id,i)=>{const p=points[id]; if(i)ctx.lineTo(p.x,p.y);else ctx.moveTo(p.x,p.y);});};
    ctx.save();ctx.lineJoin='round';ctx.lineCap='round';
    const a=points[0], b=points[9];
    const fill=ctx.createLinearGradient(a.x,a.y,b.x,b.y);fill.addColorStop(0,'rgba(36,107,253,.24)');fill.addColorStop(1,index%2===0?'rgba(91,238,255,.10)':'rgba(177,151,255,.10)');
    path(PALM);ctx.closePath();ctx.fillStyle=fill;ctx.fill();
    ctx.strokeStyle='rgba(210,243,255,.24)';ctx.lineWidth=.8*unit;
    path([0,9,17,5,13,0]);ctx.stroke();
    // Contorno escuro, halo, núcleo gradiente e reflexo fino.
    ctx.beginPath();for(const [i,j] of BONES){ctx.moveTo(points[i].x,points[i].y);ctx.lineTo(points[j].x,points[j].y);}
    ctx.strokeStyle='rgba(3,12,32,.66)';ctx.lineWidth=7*unit;ctx.stroke();
    ctx.strokeStyle=blue;ctx.globalAlpha=.55;ctx.shadowColor=cyan;ctx.shadowBlur=12*unit;ctx.lineWidth=4.5*unit;ctx.stroke();ctx.globalAlpha=1;ctx.shadowBlur=0;
    for(const [i,j] of BONES){const a=points[i],b=points[j];const gradient=ctx.createLinearGradient(a.x,a.y,b.x,b.y);gradient.addColorStop(0,blue);gradient.addColorStop(.55,cyan);gradient.addColorStop(1,'#effcff');ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.strokeStyle=gradient;ctx.lineWidth=2.3*unit*(size(a)+size(b))/2;ctx.stroke();}
    points.forEach((p,i)=>{
      const tip=TIPS.has(i), radius=(i===0?5:tip?4:2.8)*unit*size(p);
      if(tip||i===0){const pulse=reduced?1:1+.13*Math.sin(time/430+i*.6);ctx.beginPath();ctx.arc(p.x,p.y,radius*1.9*pulse,0,Math.PI*2);ctx.strokeStyle=cyan;ctx.globalAlpha=.54;ctx.lineWidth=unit;ctx.stroke();ctx.globalAlpha=1;}
      const glow=ctx.createRadialGradient(p.x-radius*.25,p.y-radius*.25,0,p.x,p.y,radius);glow.addColorStop(0,'#ffffff');glow.addColorStop(.48,cyan);glow.addColorStop(1,blue);ctx.beginPath();ctx.arc(p.x,p.y,radius,0,Math.PI*2);ctx.fillStyle=glow;ctx.shadowColor=cyan;ctx.shadowBlur=(tip?9:4)*unit;ctx.fill();ctx.shadowBlur=0;ctx.strokeStyle='#e8fbff';ctx.lineWidth=.9*unit;ctx.stroke();
    });
    ctx.restore();
  });
}
