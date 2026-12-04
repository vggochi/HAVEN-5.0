import { FilesetResolver, HandLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32';

import { drawHandOverlay } from './hand-overlay.js';
import { loadLocalModel } from './local-letters.js?v=3';
import { loadMultimodal } from './multimodal.js';
import { loadWordModel } from './local-words.js?v=7';
import { formatPhrase } from './phrase-grammar.mjs?v=1';

// Camada visual e captura; mantém o protocolo de reconhecimento original.
(() => {
  const $ = id => document.getElementById(id);
  const video = $('cameraVideo'), canvas = $('cameraOverlay'), box = $('cameraBox');
  const start = $('cameraStart'), stop = $('cameraStop'), output = $('recognizedText');
  const help = $('cameraHelp'), status = $('cameraStatus');
  if (![video, canvas, box, start, stop, output, help, status].every(Boolean)) return;
  const mode = $('recognitionMode');
  const info = $('cameraRecognitionStatus') || help;
  const api = (window.HAVEN_API_URL || ((['localhost','127.0.0.1'].includes(location.hostname) && location.port !== '8000') ? 'http://127.0.0.1:8000' : location.origin)).replace(/\/+$/, '');
  const capture = document.createElement('button');
  capture.type = 'button'; capture.className = 'btn secondary';
  capture.textContent = 'Reconhecer sinal'; capture.disabled = true;
  start.parentElement.append(capture);
  const autoLabel = document.createElement('label'); autoLabel.className='subtle';
  autoLabel.style.cssText='display:flex;align-items:center;gap:8px;margin-top:10px;cursor:pointer';
  const auto = document.createElement('input'); auto.type='checkbox'; auto.checked=true;
  auto.style.cssText='width:18px;height:18px;accent-color:#246BFD';
  autoLabel.append(auto,document.createTextNode('Reconhecimento automático (retire as mãos para iniciar outro sinal)'));
  const vocabulary = document.createElement('p'); vocabulary.className='subtle'; vocabulary.style.marginTop='8px';
  vocabulary.setAttribute('aria-live','polite');
  info.after(autoLabel,vocabulary);
  let detector, loading, raf = 0, active = false, generation = 0;
  let armed = true, visibleSince = 0, absentSince = 0, lastHealth = 0;
  let preRoll = [], lastSample = -Infinity;
  let recording = null, last = -1, ownStream = null, busy = false, health = null, starting = false, requestId = 0;
  const ctx = canvas.getContext('2d');
  const hud = $('handHudStatus'), count = $('handHudCount'), progress = $('captureProgress');
  const setHUD = (n, enabled) => {
    if (hud) hud.textContent = enabled ? (n ? 'RASTREAMENTO ATIVO' : 'BUSCANDO MÃOS') : 'CÂMERA OFF';
    if (count) count.textContent = `${String(n).padStart(2,'0')} ${n===1?'MÃO':'MÃOS'} · ${String(n*21).padStart(2,'0')} PONTOS`;
  };
  const setProgress = (value, show=true) => { if (progress) { progress.hidden=!show; progress.firstElementChild.style.width=`${Math.max(0,Math.min(100,value))}%`; } };
  const selected = () => mode?.value === 'letters' ? 'letters' : mode?.value === 'phrases' ? 'phrases' : mode?.value === 'sentences' ? 'sentences' : 'words';
  const modelKind = () => selected()==='phrases'?'words':selected();
  let phraseTokens=[], pendingSign=null;
  const confirmSign=document.createElement('button');confirmSign.type='button';confirmSign.className='btn primary';confirmSign.hidden=true;confirmSign.style.display='none';start.parentElement.append(confirmSign);
  const rejectSign=document.createElement('button');rejectSign.type='button';rejectSign.className='btn secondary';rejectSign.textContent='Repetir sinal';rejectSign.hidden=true;rejectSign.style.display='none';start.parentElement.append(rejectSign);
  function clearPending(){pendingSign=null;for(const b of [confirmSign,rejectSign]){b.hidden=true;b.style.display='none';}}
  confirmSign.addEventListener('click',()=>{if(!pendingSign||selected()!=='phrases')return;phraseTokens.push(pendingSign);clearPending();renderPhrase();info.textContent='Sinal confirmado. Retire as mãos e faça o próximo.';capture.disabled=!active||!ready()||busy;});
  rejectSign.addEventListener('click',()=>{clearPending();armed=false;info.textContent='Sinal descartado. Retire as mãos e repita ou clique em Reconhecer sinal.';capture.disabled=!active||!ready()||busy;});
  const finish=document.createElement('button'); finish.type='button'; finish.className='btn secondary'; finish.textContent='Finalizar frase'; finish.hidden=true; start.parentElement.append(finish);
  const undo=document.createElement('button'); undo.type='button'; undo.className='btn secondary'; undo.textContent='Desfazer sinal'; undo.hidden=true; start.parentElement.append(undo);
  const phraseText=()=>formatPhrase(phraseTokens,{final:false}).text;
  function renderPhrase(){output.value=phraseText();output.dispatchEvent(new Event('input',{bubbles:true}));}
  finish.addEventListener('click',()=>{if(busy||recording||pendingSign||!phraseTokens.length)return; const result=formatPhrase(phraseTokens);output.value=result.text;output.dispatchEvent(new Event('input',{bubbles:true}));phraseTokens=[];armed=false;info.textContent=result.review?'Frase composta com estrutura não prevista. Revise os sinais e o texto antes de salvar.':'Frase organizada em português. Revise o resultado antes de salvar.';});
  undo.addEventListener('click',()=>{if(busy||recording)return;phraseTokens.pop();renderPhrase();});
  function phraseUI(){const enabled=selected()==='phrases';finish.hidden=undo.hidden=!enabled;finish.style.display=undo.style.display=enabled?'':'none';} phraseUI();
  let localModel=null, localWords=null, checking=false, localLoading=true, localLoadFailed=false, reloadRequested=false, multimodal=null, preparingSentence=false;
  const showLocal=()=>{
    if(selected()!=='letters'||!localModel?.ready||!active)return;
    info.textContent='Letras disponíveis no modelo local. Mantenha a mão estável.';
    vocabulary.textContent='Letras locais: '+localModel.classes.join(' · ');
    capture.disabled=busy||!!recording;
  };
  const letterTools=document.createElement('div');letterTools.style.cssText='display:none;gap:8px;flex-wrap:wrap;margin-top:8px';info.after(letterTools);
  for(const [label,edit] of [['Espaço',v=>v+' '],['Apagar letra',v=>Array.from(v).slice(0,-1).join('')],['Limpar texto',()=> '']]){
    const button=document.createElement('button');button.type='button';button.className='btn secondary';button.textContent=label;button.addEventListener('click',()=>{if(selected()!=='letters'||busy||recording)return;output.value=edit(output.value);output.dispatchEvent(new Event('input',{bubbles:true}));});letterTools.append(button);
  }
  function letterUI(){letterTools.style.display=selected()==='letters'?'flex':'none';}letterUI();mode?.addEventListener('change',letterUI);
  const targetSelect=document.createElement('select');targetSelect.setAttribute('aria-label','Palavra para teste individual');targetSelect.style.cssText='margin-top:8px;max-width:100%';targetSelect.add(new Option('Reconhecimento normal',''));vocabulary.after(targetSelect);
  function targetUI(){const old=targetSelect.value;targetSelect.replaceChildren(new Option('Reconhecimento normal',''));for(const label of localWords?.classes||[])targetSelect.add(new Option('Testar somente: '+label,label));targetSelect.value=(localWords?.classes||[]).includes(old)?old:'';targetSelect.hidden=selected()!=='words';}
  mode?.addEventListener('change',targetUI);targetUI();
  const localWordMode=()=>modelKind()==='words' && localWords?.ready;
  const wordSamplesPending=()=>modelKind()==='words' && Object.keys(localWords?.counts||{}).length>0 && !localWords?.ready;
  function showWords(){targetUI();if(modelKind()!=='words')return;const remote=health?.models?.words?.ready?health.models.words.classes:[];const local=localWords?.ready?localWords.classes:[];const pending=Object.entries(localWords?.counts||{}).filter(([k,n])=>n<5||!localWords.ready).map(([k,n])=>k+' ('+n+'/5 válidas; '+(localWords?.totals?.[k]??n)+' gravadas)');vocabulary.textContent=(localWords?.ready?'Servidor (não utilizado no modo local): ':'Servidor: ')+(remote.join(' · ')||'indisponível')+' | Treinados neste navegador: '+(local.join(' · ')||'nenhum')+(pending.length?' | Em treinamento: '+pending.join(' · '):'');if(localWords?.ready)info.textContent='Reconhecimento local disponível. '+local.length+' palavras treinadas. Faça um sinal completo.';else if(wordSamplesPending())info.textContent='Treinamento local incompleto: grave 5 amostras válidas de cada uma de pelo menos 2 palavras.';}
  const ready=()=>!localLoading && !localLoadFailed && !reloadRequested && !wordSamplesPending() && Boolean(health?.models?.[modelKind()]?.ready || (selected()==='letters' && localModel?.ready)||localWordMode());
  async function load() {
    if (detector) return;
    if (!loading) loading = (async () => {
      const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm');
      const opts = {baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',delegate:'GPU'},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.5,minHandPresenceConfidence:.5,minTrackingConfidence:.5};
      try { detector = await HandLandmarker.createFromOptions(files, opts); }
      catch { opts.baseOptions.delegate='CPU'; detector = await HandLandmarker.createFromOptions(files, opts); }

    })().finally(() => { loading = null; });
    await loading;
  }
  async function checkModel() {
    if(checking){reloadRequested=true;return;}
    checking=true;lastHealth=performance.now();reloadRequested=false;localLoading=true;localLoadFailed=false;capture.disabled=true;info.textContent='Atualizando as amostras cadastradas…';
    const token=generation;
    try { const [candidate,words]=await Promise.all([loadLocalModel(),loadWordModel()]); if(active&&token===generation){localModel=candidate;localWords=words;showLocal();showWords();capture.disabled=!ready()||busy||!!recording;} } catch { if(token===generation){localModel=null;localWords=null;localLoadFailed=true;} } finally {if(token===generation)localLoading=false;}
    try {
      if(!active || token!==generation)return;
      if(localLoadFailed){info.textContent='Não foi possível ler as amostras locais. Atualize o treinamento.';return;}
      if(localWordMode() || wordSamplesPending() || (selected()==='letters'&&localModel?.ready))return;
      if(!ready()) info.textContent='Conectando à IA… O rastreamento das mãos continua ativo.';
      const r = await fetch(api+'/api/recognition/health', {signal:AbortSignal.timeout(60000)});
      if (!r.ok) throw Error('Rota indisponível');
      const nextHealth = await r.json();
      if(!active || token!==generation)return;
      health = nextHealth;
      const model = health.models?.[modelKind()];
      lastHealth=performance.now();
      info.textContent = model?.ready ? `IA disponível: ${model.classes.length} classes. ${auto.checked?'Mostre as mãos e faça um sinal completo.':'Clique em Reconhecer sinal.'}` : 'Modelo não treinado. Execute ATIVAR-RECONHECIMENTO.bat na pasta do HAVEN (ou TREINAR-LETRAS.bat para letras).';
      vocabulary.textContent = model?.ready ? 'Vocabulário treinado: '+model.classes.join(' · ') : 'O desenho das mãos não significa que o modelo de Libras esteja disponível.';
      capture.disabled = !active || !model?.ready || busy || !!recording;
    } catch { if(active && token===generation){ lastHealth=performance.now(); health = null; info.textContent = 'Servidor de reconhecimento temporariamente indisponível. Reconectando automaticamente; rastreamento ativo.'; capture.disabled = true; } }
    finally {
      checking=false;
      if(active && (reloadRequested || token!==generation)){void checkModel();return;}
      if(!active || token!==generation)return;
      if(selected()==='letters' && (localModel?.ready || !health?.models?.letters?.ready)){
        info.textContent=localModel?.ready?'Reconhecimento de letras ativo. Mantenha a mão estável e retire-a entre letras.':'Grave 5 amostras válidas de cada uma de pelo menos 2 letras no painel de treinamento, neste navegador.';
        vocabulary.textContent='Letras treinadas: '+(localModel?.classes?.join(' · ')||'nenhuma')+' | Amostras válidas: '+(Object.entries(localModel?.counts||{}).map(([k,n])=>k+' ('+n+'/5)').join(' · ')||'nenhuma');
      }
      if(selected()==='sentences' && !health?.models?.sentences?.ready){info.textContent='Modelo de frases completas ainda não treinado. Use sinais em sequência enquanto isso.';vocabulary.textContent='Tradução de frases indisponível sem modelo validado.';}
      showWords();if(localLoadFailed)info.textContent='Não foi possível ler as amostras locais. Clique em Atualizar treinamento.';capture.disabled=!active||!ready()||busy||!!recording;
    }
  }
  async function predict(frames, token, kind) {
    busy = true; capture.disabled = true;
    try {
      let data;
      if(kind==='letters' && localModel?.ready){
        data=localModel.predict(frames);
      } else if((kind==='words'||kind==='phrases') && localWords?.ready){
        data=localWords.predict(frames,kind==='words'?targetSelect.value||null:null);
        // Local and remote models have different vocabularies. Never reinterpret a rejected local sign as a remote class.
        if(!data.accepted) data={...data,accepted:false,message:data.message||'Sinal local não identificado com segurança.'};
      } else {
      const response = await fetch(api+'/api/recognition/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:kind==='phrases'?'words':kind,frames}),signal:AbortSignal.timeout(30000)});
      data = await response.json();
      if (!active || token !== generation || kind !== selected()) return;
      if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Falha na previsão.');
      }
      if (!active || token !== generation || kind !== selected()) return;
      if (!data.accepted || !data.label) { info.textContent = data.message || 'Sinal não identificado. Retire as mãos e tente novamente.'; return; }
      if(kind==='sentences'){output.value=[output.value.trim(),data.label].filter(Boolean).join(' ');output.dispatchEvent(new Event('input',{bubbles:true}));info.textContent='Frase identificada: '+data.label+' — revise o resultado.';return;}
      if(kind==='phrases'){pendingSign=data.label;confirmSign.textContent='Confirmar: '+data.label;for(const b of [confirmSign,rejectSign]){b.hidden=false;b.style.display='';}info.textContent='Sinal sugerido: '+data.label+'. Confirme ou repita antes de continuar.';return;}
      output.value = kind === 'letters' ? output.value + data.label : [output.value.trim(), data.label].filter(Boolean).join(' ');
      output.dispatchEvent(new Event('input',{bubbles:true}));
      info.textContent = data.local && kind==='words'&&targetSelect.value ? 'Teste individual: '+data.label+' — correspondência com as amostras.' : data.local ? `Reconhecido: ${data.label} · modelo local experimental` : `Reconhecido: ${data.label} · pontuação do modelo ${(data.confidence*100).toFixed(1)}%`;
    } catch (e) { if (active && token === generation) { health=null; lastHealth=performance.now()-10000; info.textContent='Falha na comunicação com a IA. Reconectando automaticamente.'; } }
    finally { busy = false; capture.disabled = !active || !ready() || !!pendingSign; }
  }
  function loop() {
    if (!active) return;
    if (!video.srcObject || !video.srcObject.getVideoTracks().some(t=>t.readyState==='live')) { end(); return; }
    if (video.readyState >= 2 && last !== video.currentTime) {
      last = video.currentTime;
      try {
        const now = performance.now(), result = detector.detectForVideo(video, now);
        if(canvas.width!==video.videoWidth || canvas.height!==video.videoHeight){ canvas.width=video.videoWidth; canvas.height=video.videoHeight; }
        ctx.clearRect(0,0,canvas.width,canvas.height);
        const hands = (result.landmarks || []).map((points,i)=>({handedness:result.handedness?.[i]?.[0]?.categoryName || 'Unknown',landmarks:points.map(({x,y,z})=>({x,y,z}))}));
        drawHandOverlay(canvas,result,now);
        setHUD(hands.length,true);
        if (now-lastSample >= 50) { lastSample=now; preRoll.push({time:now,hands}); preRoll=preRoll.filter(f=>now-f.time<=650); }
        if (hands.length) { if (!visibleSince) visibleSince=now; absentSince=0; }
        else { visibleSince=0; if(!absentSince) absentSince=now; if(now-absentSince>700 && !recording && !busy) armed=true; }
        if (selected()!=='sentences' && auto.checked && armed && !busy && !recording && !pendingSign && visibleSince && now-visibleSince>120 && ready()) beginCapture();
        if(!recording && !busy && !pendingSign && !checking && (reloadRequested || (!ready() && now-lastHealth>10000))) { lastHealth=now; checkModel(); }
        motionUI();if(recording) setProgress(100*(now-recording.start)/recording.duration);
        status.textContent = hands.length ? 'Mãos detectadas' : 'Procurando mãos';
        if (recording && now-recording.last >= (recording.localMotion?50:65)) { recording.last=now; recording.frames.push(recording.kind==='sentences'?{hands,...multimodal.detect(video,now)}:{hands}); }
        if (recording && (now-recording.start >= recording.duration || (recording.localMotion && auto.checked && now-recording.start>=2200 && absentSince && now-absentSince>=1000) || (!localWordMode() && recording.kind==='phrases' && now-recording.start>=650 && absentSince && now-absentSince>=350))) {
          const clip = recording; recording = null; motionUI();setProgress(100,false);
          predict(clip.frames.slice(0,clip.kind==='sentences'?160:clip.localMotion?160:64),generation,clip.kind);
        }
      } catch(e) { info.textContent='Erro no detector: '+e.message; }
    }
    raf=requestAnimationFrame(loop);
  }
  function end() { clearPending();preRoll=[]; lastSample=-Infinity; armed=true; visibleSince=0; absentSince=0; setHUD(0,false); setProgress(0,false); generation++; active=false; recording=null; motionUI();cancelAnimationFrame(raf); capture.disabled=true; ctx.clearRect(0,0,canvas.width,canvas.height); }
  async function attach() {
    if (active || !video.srcObject) return;
    const token = ++generation;
    active=true; localLoading=true;localLoadFailed=false;health=null;localModel=null;localWords=null;info.textContent='Carregando detector de mãos…';
    try { await load(); if (!active || token!==generation) return; last=-1; loop(); void checkModel(); }
    catch(e){ if(token===generation){ window.havenTranslatorCameraStop(); info.textContent='Detector indisponível: '+e.message; } }
  }
  async function beginCapture() {
    if (!active || busy || recording || pendingSign || preparingSentence || !ready()) return;
    const kind=selected();
    if(kind==='sentences' && !multimodal){
      const token=generation;preparingSentence=true;capture.disabled=true;info.textContent='Carregando detectores de rosto e corpo…';
      try{multimodal=await loadMultimodal();}catch(e){if(active&&token===generation)info.textContent='Detector de rosto/corpo indisponível: '+e.message;return;}finally{preparingSentence=false;capture.disabled=!active||!ready()||busy||!!recording;}
      if(!active||token!==generation||selected()!==kind)return;
    } armed=false; capture.disabled=true;
    const now=performance.now(); recording={kind,start:now,last:now,frames:kind==='sentences'?[]:preRoll.filter(f=>f.hands.length).map(({hands})=>({hands})),localMotion:localWordMode(),duration:kind==='sentences'?9000:kind==='letters'?1600:localWordMode()?6500:3300};
    setProgress(0); info.textContent=kind==='sentences'?'Enquadre rosto, tronco e mãos. Faça a frase e clique em Encerrar captura (máximo 9 segundos).':kind==='letters'?'Mantenha a letra estática visível.':kind==='phrases'?'Execute o movimento completo e retire as mãos ao terminar (até 6,5 segundos no modo local).':'Execute o movimento completo e retire as mãos ao terminar.';
  }
  const endSentence=document.createElement('button');endSentence.type='button';endSentence.className='btn secondary';endSentence.textContent='Encerrar captura';endSentence.hidden=true;endSentence.style.display='none';start.parentElement.append(endSentence);
  endSentence.addEventListener('click',()=>{if(!recording||recording.kind!=='sentences')return;const clip=recording;recording=null;setProgress(0,false);predict(clip.frames.slice(0,160),generation,clip.kind);});
  const endMotion=document.createElement('button');endMotion.type='button';endMotion.className='btn secondary';endMotion.textContent='Concluir movimento';endMotion.hidden=true;endMotion.style.display='none';start.parentElement.append(endMotion);
  function motionUI(){const enabled=localWordMode()&&!!recording?.localMotion;endMotion.hidden=!enabled;endMotion.style.display=enabled?'':'none';}
  endMotion.addEventListener('click',()=>{if(!recording?.localMotion)return;const clip=recording;recording=null;motionUI();setProgress(0,false);predict(clip.frames.slice(0,160),generation,clip.kind);});
  const refreshTraining=document.createElement('button');refreshTraining.type='button';refreshTraining.className='btn secondary';refreshTraining.textContent='Atualizar treinamento';start.parentElement.append(refreshTraining);
  refreshTraining.addEventListener('click',()=>{if(!active){info.textContent='Ative a câmera para carregar as amostras atualizadas.';return;}if(busy||recording||pendingSign){info.textContent='Conclua a captura atual antes de atualizar.';return;}armed=false;void checkModel();});
  window.addEventListener('haven:samples-changed',()=>{reloadRequested=true;if(active&&!busy&&!recording&&!pendingSign)void checkModel();});
  capture.addEventListener('click', beginCapture);
  auto.addEventListener('change',()=>{ armed=true; visibleSince=0; if(active && !busy && !recording) checkModel(); });
  mode?.addEventListener('change',()=>{ endSentence.hidden=selected()!=='sentences';endSentence.style.display=endSentence.hidden?'none':'';phraseUI(); clearPending();phraseTokens=[];  recording=null; preRoll=[]; armed=true; visibleSince=0; absentSince=0; setProgress(0,false); if(active && detector){capture.disabled=!ready()||busy;showLocal();showWords();checkModel();} });
  video.addEventListener('emptied',()=>{ if(active && !video.srcObject) end(); });
  // Compatibilidade com a versão que delega o start/stop ao módulo externo.
  window.havenTranslatorCameraStart=async()=>{
    if(starting || active || ownStream) return;
    starting=true; const id=++requestId; start.disabled=true; stop.disabled=false;
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw Error('Abra o HAVEN pelo endereço localhost ou HTTPS.');
      const stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'user',width:{ideal:1280},height:{ideal:720}},audio:false});
      if(id!==requestId){ stream.getTracks().forEach(t=>t.stop()); return; }
      ownStream=stream; video.srcObject=stream;
      await video.play(); if(id!==requestId) return;
      box.classList.add('on'); status.textContent='Ativa'; help.textContent='A imagem permanece no navegador; somente os landmarks são enviados durante a captura.';
      await attach();
    } catch(e){ if(id===requestId){ window.havenTranslatorCameraStop(); info.textContent='Não foi possível iniciar a câmera: '+e.message; } }
    finally { if(id===requestId) starting=false; }
  };
  window.havenTranslatorCameraStop=()=>{ requestId++; starting=false; end(); ownStream?.getTracks().forEach(t=>t.stop()); ownStream=null; video.srcObject=null; box.classList.remove('on'); start.disabled=false; stop.disabled=true; status.textContent='Desativada'; info.textContent='Câmera desligada.'; };
  window.addEventListener('pagehide',()=>window.havenTranslatorCameraStop());
  if(video.srcObject) attach();
})();
