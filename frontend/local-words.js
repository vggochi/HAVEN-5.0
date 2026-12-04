// Experimental, browser-local template matching using actual recorded signs.
const N=32;
function frameVector(frame){
  const out=new Array(136).fill(0);let count=0;
  for(const h of frame?.hands||[]){
    const side=String(h.handedness).toLowerCase(), p=h.landmarks;
    if(!['left','right'].includes(side)||p?.length!==21||!p.every(q=>[q.x,q.y,q.z].every(Number.isFinite)))continue;
    const scale=Math.hypot(p[9].x-p[0].x,p[9].y-p[0].y);
    if(scale<.015)continue;
    const v=p.flatMap(q=>[(q.x-p[0].x)/scale,(q.y-p[0].y)/scale,(q.z-p[0].z)/scale]);
    v.push(p[0].x*3,p[0].y*3,p[0].z,scale*3,1);
    out.splice(side==='left'?0:68,68,...v);count++;
  }
  return count?out:null;
}
export function sequence(frames){
  if(!Array.isArray(frames))return null;
  const v=frames.map(frameVector).filter(Boolean);
  // Repair short handedness swaps when a single tracked hand crosses the other side.
  for(let i=1;i<v.length-1;i++){const p=v[i-1],q=v[i],n=v[i+1];for(const k of [0,68]){const other=68-k;if(p[k+67]&&n[k+67]&&!p[other+67]&&!n[other+67]&&!q[k+67]&&q[other+67]){const d=Math.hypot(q[other+63]-p[k+63],q[other+64]-p[k+64]);if(d<.35){q.splice(k,68,...q.slice(other,other+68));q.fill(0,other,other+68);}}}}
  // Interpolate isolated missing detections only when the same hand is visible on both sides.
  for(const k of [0,68])for(let i=1;i<v.length-1;i++){if(!v[i][k+67]&&v[i-1][k+67]&&v[i+1][k+67]){for(let j=0;j<68;j++)v[i][k+j]=(v[i-1][k+j]+v[i+1][k+j])/2;}}
  if(v.length<8)return null;
  // Remove only stationary margins, preserving internal pauses and repeated strokes.
  const motion=(a,b)=>Math.sqrt(a.reduce((sum,x,k)=>sum+(x-b[k])**2,0)/a.length);
  const steps=v.slice(1).map((x,i)=>motion(x,v[i]));
  const peak=Math.max(...steps);
  const gate=Math.max(.025,peak*.12);
  const first=steps.findIndex(x=>x>gate);
  let last=steps.length-1;while(last>=0&&steps[last]<=gate)last--;
  const clip=first>=0&&last-first>=3?v.slice(Math.max(0,first-2),Math.min(v.length,last+4)):v;
  const res=Array.from({length:N},(_,i)=>{const t=i*(clip.length-1)/(N-1),lo=Math.floor(t),hi=Math.min(clip.length-1,lo+1),w=t-lo;return clip[lo].map((x,k)=>{const base=k<68?0:68;return clip[lo][base+67]===clip[hi][base+67]?x*(1-w)+clip[hi][k]*w:clip[Math.round(t)][k];});});
  // Track displacement from the initial wrist position, not only absolute position.
  const origins=[0,68].map(k=>res.find(f=>f[k+67]===1)?.slice(k+63,k+66)||[0,0,0]);
  return res.map((f,i)=>{const prev=res[Math.max(0,i-1)];const extra=[];
    for(const [h,k] of [0,68].entries()){
      const present=f[k+67]===1, both=present&&prev[k+67]===1;
      for(let j=0;j<3;j++)extra.push(present?(f[k+63+j]-origins[h][j])*2:0);
      for(let j=0;j<3;j++)extra.push(both?(f[k+63+j]-prev[k+63+j])*3:0);
      extra.push(both?motion(f.slice(k,k+68),prev.slice(k,k+68))*3:0);
    }
    return [...f,...extra];
  });
}
function distance(a,b){
  let prev=new Array(N+1).fill(Infinity);prev[0]=0;
  for(let i=1;i<=N;i++){
    const row=new Array(N+1).fill(Infinity);
    for(let j=Math.max(1,i-8);j<=Math.min(N,i+8);j++){
      let sum=0;for(let k=0;k<a[i-1].length;k++)sum+=(a[i-1][k]-b[j-1][k])**2*(k>=136?2:1);
      row[j]=Math.sqrt(sum/a[i-1].length)+Math.min(prev[j],row[j-1],prev[j-1]);
    }
    prev=row;
  }
  return prev[N]/N;
}
const median=xs=>[...xs].sort((a,b)=>a-b)[Math.floor(xs.length/2)];
export function buildWordModel(samples){
  const groups=new Map(), recorded=new Map();
  for(const s of samples){
    if(s.category!=='palavras'||typeof s.label!=='string'||!s.label.trim())continue;
    const label=s.label.trim().normalize('NFC').toLocaleLowerCase('pt-BR');
    recorded.set(label,(recorded.get(label)||0)+1);
    const seq=sequence(s.frames);if(!seq)continue;if(!groups.has(label))groups.set(label,[]);
    groups.get(label).push(seq);
  }
  const counts=Object.fromEntries([...recorded].map(([k])=>[k,groups.get(k)?.length||0]));
  const totals=Object.fromEntries(recorded);
  const pending=[...groups].filter(([k,v])=>v.length<5);
  for(const [k,v] of groups){if(v.length<5)groups.delete(k);else groups.set(k,v.slice(-20));}
  const classes=[...groups.keys()].sort();
  if(classes.length<1)return {classes:[],counts,totals,ready:false};
  const radii=new Map(), calibration=new Map();
  for(const [k,vs] of groups){
    const matrix=vs.map(()=>[]);for(let i=0;i<vs.length;i++)for(let j=i+1;j<vs.length;j++){const d=distance(vs[i],vs[j]);matrix[i].push(d);matrix[j].push(d);}
    const ds=matrix.map(row=>{row.sort((a,b)=>a-b);return (row[0]+row[1]+row[2])/3;});
    const ordered=[...ds].sort((a,b)=>a-b), typical=median(ds), upper=ordered[Math.floor((ordered.length-1)*.8)];
    const radius=Math.min(.30,Math.max(.035,typical*1.8,upper*1.25));
    radii.set(k,radius);calibration.set(k,{typical,upper,radius});
  }
  return {classes,counts,totals,calibration:Object.fromEntries(calibration),ready:true,predict(frames,target=null){
    const seq=sequence(frames);if(!seq)return {accepted:false,message:'Poucos quadros válidos para reconhecer o sinal.'};
    const scored=classes.flatMap(label=>groups.get(label).map(v=>({label,d:distance(seq,v)})));
    const ranked=classes.map(label=>{const ds=scored.filter(x=>x.label===label).map(x=>x.d).sort((a,b)=>a-b);return {label,d:(ds[0]+ds[1]+ds[2])/3};}).sort((a,b)=>a.d-b.d);
    if(target){const chosen=ranked.find(x=>x.label===target);if(!chosen)return {accepted:false,message:'Palavra ainda não treinada.'};const other=ranked.find(x=>x.label!==target);const radius=radii.get(target);const accepted=chosen.d<=radius&&(!other||chosen.d<other.d);return {accepted,label:accepted?target:null,local:true,message:accepted?'Sinal de teste reconhecido.':'Movimento diferente das amostras de '+target+'.',diagnostics:{distance:chosen.d,threshold:radius}};}
    const [a,b]=ranked;if(!b)return {accepted:false,message:'Apenas uma palavra treinada. Selecione-a no modo de teste individual.'};
    const neighbors=scored.sort((a,b)=>a.d-b.d).slice(0,5);
    const votes=neighbors.filter(n=>n.label===a.label).length;
    const pendingDistance=Math.min(Infinity,...pending.flatMap(([label,vs])=>vs.map(v=>distance(seq,v))));
    const radius=radii.get(a.label), within=a.d<=radius, gap=b.d-a.d;
    // Allow well-separated, internally diverse classes without weakening ambiguous matches.
    const separated=gap>=Math.max(.012,Math.min(.025,radius*.15))&&a.d<=b.d*.80;
    const consensus=votes>=4||(votes===3&&a.d<=radius*.75&&a.d<=b.d*.60);
    const pendingClear=pendingDistance>a.d*1.15;
    const accepted=within&&separated&&consensus&&pendingClear;
    const reason=!within?'Movimento diferente das amostras':!pendingClear?'Sinal parecido com palavra em treinamento':!separated?'Sinais semelhantes: '+a.label+' / '+b.label:!consensus?'Amostras discordantes':'Sinal identificado';
    return {label:accepted?a.label:null,candidate:a.label,accepted,local:true,diagnostics:{distance:a.d,margin:b.d-a.d,votes,threshold:radii.get(a.label)},message:accepted?'Sinal identificado.':reason+'. Repita o movimento completo.',reason};
  }};
}
export async function loadWordModel(){
  const samples=await new Promise((resolve,reject)=>{
    const req=indexedDB.open('haven-sign-dataset',1);
    req.onupgradeneeded=()=>{if(!req.result.objectStoreNames.contains('samples'))req.result.createObjectStore('samples',{keyPath:'id'});};
    req.onerror=()=>reject(req.error);
    req.onsuccess=()=>{const db=req.result;const tx=db.transaction('samples','readonly');const read=tx.objectStore('samples').getAll();read.onsuccess=()=>resolve(read.result||[]);read.onerror=()=>reject(read.error);tx.oncomplete=()=>db.close();tx.onabort=()=>db.close();};
  });
  return buildWordModel(samples);
}
