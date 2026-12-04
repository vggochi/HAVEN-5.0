// Classificador local de letras estáticas, baseado exclusivamente em amostras reais.
const STATIC = new Set('ABCDEFGHIKLMNOPQRSTUVWXY');
function vector(frame) {
  if (frame?.hands?.length !== 1) return null;
  const h=frame.hands[0], p=h.landmarks;
  if (p?.length!==21 || !p.every(q=>[q.x,q.y,q.z].every(Number.isFinite))) return null;
  if (!['left','right'].includes(String(h.handedness).toLowerCase())) return null;
  const scale=Math.hypot(p[9].x-p[0].x,p[9].y-p[0].y);
  if(scale<.015) return null;
  const mirror=String(h.handedness).toLowerCase()==='left'?-1:1;
  return p.flatMap(q=>[mirror*(q.x-p[0].x)/scale,(q.y-p[0].y)/scale,(q.z-p[0].z)/scale]);
}
const distance=(a,b)=>Math.sqrt(a.reduce((s,v,i)=>s+(v-b[i])**2,0)/a.length);
function median(a){const b=[...a].sort((x,y)=>x-y);return b[Math.floor(b.length/2)];}
function representative(frames){
  const vs=frames.map(vector).filter(Boolean);
  if(vs.length<8)return null;
  const center=vs[0].map((_,i)=>median(vs.map(v=>v[i])));
  if(median(vs.map(v=>distance(v,center)))>.20)return null;
  return center;
}
export function buildLocalModel(samples){
  const groups=new Map();
  for(const sample of samples){
    if(sample.category!=='alfabeto_manual'||!STATIC.has(sample.label)||!Array.isArray(sample.frames))continue;
    const v=representative(sample.frames);
    if(!v)continue;
    if(!groups.has(sample.label))groups.set(sample.label,[]);
    groups.get(sample.label).push(v);
  }
  const counts=Object.fromEntries([...groups].map(([label,vs])=>[label,vs.length]));
  const pending=[...groups].filter(([label,vs])=>vs.length<5);
  for(const [label,vs] of groups)if(vs.length<5)groups.delete(label);
  const classes=[...groups.keys()].sort();
  if(classes.length<2)return {classes,counts,ready:false};
  const radii=new Map();
  for(const [label,vs] of groups){
    const nearest=vs.map((v,i)=>Math.min(...vs.filter((_,j)=>j!==i).map(w=>distance(v,w))));
    radii.set(label,Math.min(.35,Math.max(.065,median(nearest)*2)));
  }
  return {classes,counts,ready:true,predict(frames){
    const v=representative(frames);
    if(!v)return {accepted:false};
    const ranked=classes.map(label=>{
      const ds=groups.get(label).map(w=>distance(v,w)).sort((a,b)=>a-b);
      return {label,d:(ds[0]+ds[1]+ds[2])/3};
    }).sort((a,b)=>a.d-b.d);
    const [a,b]=ranked;
    const pendingDistance=Math.min(Infinity,...pending.flatMap(([label,vs])=>vs.map(w=>distance(v,w))));
    return {label:a.label,accepted:a.d<=radii.get(a.label)&&b.d-a.d>=.025&&a.d<=b.d*.8&&pendingDistance>a.d*1.15,local:true};
  }};
}
export async function loadLocalModel(){
  const samples=await new Promise((resolve,reject)=>{
    const req=indexedDB.open('haven-sign-dataset',1);
    req.onupgradeneeded=()=>{if(!req.result.objectStoreNames.contains('samples'))req.result.createObjectStore('samples',{keyPath:'id'});};
    req.onerror=()=>reject(req.error);
    req.onsuccess=()=>{const db=req.result;const tx=db.transaction('samples','readonly');const read=tx.objectStore('samples').getAll();read.onsuccess=()=>resolve(read.result||[]);read.onerror=()=>reject(read.error);tx.oncomplete=()=>db.close();tx.onabort=()=>db.close();};
  });
  return buildLocalModel(samples);
}
