import { drawHandOverlay } from './hand-overlay.js';

// Camada visual e captura; mantém o protocolo de reconhecimento original.
(() => {
  const $ = id => document.getElementById(id);
  const video = $('cameraVideo'), canvas = $('cameraOverlay'), box = $('cameraBox');
  const start = $('cameraStart'), stop = $('cameraStop'), output = $('recognizedText');
  const help = $('cameraHelp'), status = $('cameraStatus');
  if (![video, canvas, box, start, stop, output, help, status].every(Boolean)) return;
  const mode = $('recognitionMode');
  const facing = $('cameraFacing');
  const mobile = matchMedia('(pointer: coarse)').matches;
  let lastDetection = -Infinity;
  const info = $('cameraRecognitionStatus') || help;
  const api = (window.HAVEN_API_URL ?? '').replace(/\/+$/, '');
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
  let recording = null, last = -1, ownStream = null, busy = false, health = null, starting = false, requestId = 0;
  const ctx = canvas.getContext('2d');
  const hud = $('handHudStatus'), count = $('handHudCount'), progress = $('captureProgress');
  const setHUD = (n, enabled) => {
    if (hud) hud.textContent = enabled ? (n ? 'RASTREAMENTO ATIVO' : 'BUSCANDO MÃOS') : 'CÂMERA OFF';
    if (count) count.textContent = `${String(n).padStart(2,'0')} ${n===1?'MÃO':'MÃOS'} · ${String(n*21).padStart(2,'0')} PONTOS`;
  };
  const setProgress = (value, show=true) => { if (progress) { progress.hidden=!show; progress.firstElementChild.style.width=`${Math.max(0,Math.min(100,value))}%`; } };
  const selected = () => mode?.value === 'letters' ? 'letters' : 'words';
  async function load() {
    if (detector) return;
    if (!loading) loading = (async () => {
      const { FilesetResolver, HandLandmarker } = await import('/mediapipe/vision_bundle.mjs');
      const files = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      const opts = {baseOptions:{modelAssetPath:'/models/hand_landmarker.task',delegate:mobile ? 'CPU' : 'GPU'},runningMode:'VIDEO',numHands:2,minHandDetectionConfidence:.5,minHandPresenceConfidence:.5,minTrackingConfidence:.5};
      try { detector = await HandLandmarker.createFromOptions(files, opts); }
      catch { opts.baseOptions.delegate = mobile ? 'GPU' : 'CPU'; detector = await HandLandmarker.createFromOptions(files, opts); }

    })().finally(() => { loading = null; });
    await loading;
  }
  async function fetchRecognition(path, options, timeout) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(api + path, { ...options, signal: controller.signal });
      return { response, data: await response.json() };
    } finally {
      clearTimeout(timer);
    }
  }
  async function checkModel() {
    const token = generation;
    try {
      const { response, data: result } = await fetchRecognition('/api/recognition/health', {}, 15000);
      if (!response.ok) throw Error('Rota indisponível');
      if (token !== generation) return;
      health = result;
      const model = health.models?.[selected()];
      lastHealth=performance.now();
      if (!active) return;
      info.textContent = model?.ready ? `IA disponível: ${model.classes.length} classes. ${auto.checked?'Mostre as mãos e faça um sinal completo.':'Clique em Reconhecer sinal.'}` : 'Modelo não treinado. Execute ATIVAR-RECONHECIMENTO.bat na pasta do HAVEN (ou TREINAR-LETRAS.bat para letras).';
      vocabulary.textContent = model?.ready ? 'Vocabulário treinado: '+model.classes.join(' · ') : 'O desenho das mãos não significa que o modelo de Libras esteja disponível.';
      capture.disabled = !active || !model?.ready || busy || !!recording;
    } catch { if (token !== generation) return; lastHealth=performance.now(); health = null; info.textContent = 'API de reconhecimento indisponível. Confira o FastAPI.'; capture.disabled = true; }
  }
  async function predict(frames, token, kind) {
    busy = true; capture.disabled = true;
    try {
      const { response, data } = await fetchRecognition('/api/recognition/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: kind, frames })
      }, 15000);
      if (!active || token !== generation || kind !== selected()) return;
      if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Falha na previsão.');
      if (!data.accepted || !data.label) { info.textContent = 'Sinal não identificado. Retire as mãos e tente novamente.'; return; }
      output.value = kind === 'letters' ? output.value + data.label : [output.value.trim(), data.label].filter(Boolean).join(' ');
      output.dispatchEvent(new Event('input',{bubbles:true}));
      info.textContent = `Reconhecido: ${data.label} · pontuação do modelo ${(data.confidence*100).toFixed(1)}%`;
    } catch (e) { if (token === generation) info.textContent = e.message; }
    finally { busy = false; capture.disabled = !active || !health?.models?.[selected()]?.ready; }
  }
  function loop() {
    if (!active) return;
    if (!video.srcObject || !video.srcObject.getVideoTracks().some(t=>t.readyState==='live')) { window.havenTranslatorCameraStop(); return; }
    const now = performance.now();
    if (video.readyState >= 2 && last !== video.currentTime && now - lastDetection >= 65) {
      lastDetection = now;
      last = video.currentTime;
      try {
        const result = detector.detectForVideo(video, now);
        if(canvas.width!==video.videoWidth || canvas.height!==video.videoHeight){ canvas.width=video.videoWidth; canvas.height=video.videoHeight; }
        ctx.clearRect(0,0,canvas.width,canvas.height);
        const hands = (result.landmarks || []).map((points,i)=>({handedness:result.handedness?.[i]?.[0]?.categoryName || 'Unknown',landmarks:points.map(({x,y,z})=>({x,y,z}))}));
        drawHandOverlay(canvas,result,now);
        setHUD(hands.length,true);
        if (hands.length) { if (!visibleSince) visibleSince=now; absentSince=0; }
        else { visibleSince=0; if(!absentSince) absentSince=now; if(now-absentSince>700 && !recording && !busy) armed=true; }
        if (auto.checked && armed && !busy && !recording && visibleSince && now-visibleSince>250 && health?.models?.[selected()]?.ready) beginCapture();
        if(!recording && !busy && !health?.models?.[selected()]?.ready && now-lastHealth>10000) { lastHealth=now; checkModel(); }
        if(recording) setProgress(100*(now-recording.start)/recording.duration);
        status.textContent = hands.length ? 'Mãos detectadas' : 'Procurando mãos';
        if (recording && now-recording.last >= 80) { recording.last=now; recording.frames.push({hands}); }
        if (recording && now-recording.start >= recording.duration) {
          const clip = recording; recording = null; setProgress(100,false);
          predict(clip.frames.slice(0,64),generation,clip.kind);
        }
      } catch(e) { window.havenTranslatorCameraStop(); info.textContent='Erro no detector: '+e.message; return; }
    }
    raf=requestAnimationFrame(loop);
  }
  function end() { armed=true; visibleSince=0; absentSince=0; setHUD(0,false); setProgress(0,false); generation++; active=false; recording=null; cancelAnimationFrame(raf); capture.disabled=true; ctx.clearRect(0,0,canvas.width,canvas.height); }
  async function attach() {
    if (active || !video.srcObject) return;
    const token = ++generation;
    active=true; info.textContent='Carregando detector de mãos…';
    try { await load(); if (!active || token!==generation) return; last=-1; lastDetection=-Infinity; await checkModel(); if(active && token===generation) loop(); }
    catch(e){ if(token===generation){ window.havenTranslatorCameraStop(); info.textContent='Detector indisponível: '+e.message; } }
  }
  function beginCapture() {
    if (!active || busy || recording || !health?.models?.[selected()]?.ready) return;
    const kind=selected(); armed=false; capture.disabled=true;
    const now=performance.now(); recording={kind,start:now,last:now-100,frames:[],duration:kind==='letters'?850:3000};
    setProgress(0); info.textContent=kind==='letters'?'Mantenha a letra visível.':'Faça um sinal completo agora (3 segundos).';
  }
  capture.addEventListener('click', beginCapture);
  auto.addEventListener('change',()=>{ armed=true; visibleSince=0; if(active && !busy && !recording) checkModel(); });
  mode?.addEventListener('change',()=>{ recording=null; armed=true; visibleSince=0; absentSince=0; setProgress(0,false); if(active && detector) checkModel(); });
  video.addEventListener('emptied',()=>{ if(active && !video.srcObject) end(); });
  // Compatibilidade com a versão que delega o start/stop ao módulo externo.
  window.havenTranslatorCameraStart=async()=>{
    if(starting || active || ownStream) return;
    starting=true; const id=++requestId; start.disabled=true; stop.disabled=false;
    try {
      if (!window.isSecureContext) throw Error('Abra o HAVEN pelo endereço HTTPS.');
      if (!navigator.mediaDevices?.getUserMedia) throw Error('Abra o HAVEN diretamente no Safari ou Chrome.');
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facing?.value || 'user' }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 20, max: 30 } },
        audio: false
      });
      if(id!==requestId){ stream.getTracks().forEach(t=>t.stop()); return; }
      ownStream=stream; video.srcObject=stream;
      stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (ownStream === stream) window.havenTranslatorCameraStop();
      }));
      await video.play(); if(id!==requestId) return;
      box.classList.add('on'); status.textContent='Ativa'; help.textContent='A imagem permanece no navegador; somente os landmarks são enviados durante a captura.';
      await attach();
    } catch(e){ if(id===requestId){ window.havenTranslatorCameraStop(); info.textContent = ({
        NotAllowedError: 'Permita o acesso à câmera nas configurações deste site e tente novamente.',
        NotFoundError: 'Nenhuma câmera foi encontrada neste dispositivo.',
        NotReadableError: 'Não deu para acessar a câmera. Feche outros apps que a estejam usando e tente novamente.'
      })[e.name] || 'Não foi possível iniciar a câmera: ' + e.message; } }
    finally { if(id===requestId) starting=false; }
  };
  window.havenTranslatorCameraStop=()=>{ requestId++; starting=false; end(); ownStream?.getTracks().forEach(t=>t.stop()); ownStream=null; video.srcObject=null; box.classList.remove('on'); start.disabled=false; stop.disabled=true; status.textContent='Desativada'; info.textContent='Câmera desligada.'; };
  facing?.addEventListener('change', () => {
    if (!ownStream && !starting) return;
    window.havenTranslatorCameraStop();
    window.havenTranslatorCameraStart();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && (ownStream || starting)) window.havenTranslatorCameraStop();
  });
  window.addEventListener('pagehide',()=>window.havenTranslatorCameraStop());
  if(video.srcObject) attach();
})();
