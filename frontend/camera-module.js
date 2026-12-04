import { drawHandOverlay } from './hand-overlay.js';

const UNKNOWN = 'Sinal não identificado. Tente novamente.';
// Match the 10 Hz landmark stream used to train and calibrate the word model.
const SAMPLE_INTERVAL = 100;
const QUIET_PERIOD = 400;
const CAPTURE_LIMIT = 3200;

function handMotion(previous, current) {
  let motion = 0;
  for (const hand of current) {
    const before = previous.find(other => other.handedness === hand.handedness);
    if (!before) continue;
    const points = hand.landmarks;
    const scale = Math.hypot(points[9].x - points[0].x, points[9].y - points[0].y);
    if (scale < 1e-5) continue;
    const movement = points.reduce((sum, point, index) => {
      const old = before.landmarks[index];
      return sum + Math.hypot(point.x - old.x, point.y - old.y);
    }, 0) / (21 * scale);
    motion = Math.max(motion, movement);
  }
  return motion;
}

(() => {
  const $ = id => document.getElementById(id);
  const video = $('cameraVideo'), canvas = $('cameraOverlay'), box = $('cameraBox');
  const start = $('cameraStart'), stop = $('cameraStop'), output = $('recognizedText');
  const help = $('cameraHelp'), status = $('cameraStatus');
  if (![video, canvas, box, start, stop, output, help, status].every(Boolean)) return;
  const mode = $('recognitionMode');
  const facing = $('cameraFacing');
  const mobile = matchMedia('(pointer: coarse)').matches;
  let nextDetection = 0;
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
  let armed = true, absentSince = null, lastHealth = 0;
  let predictionController;
  const leadIn = [];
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
  async function fetchRecognition(path, options, timeout, controller = new AbortController()) {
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
      info.textContent = model?.ready ? `IA disponível: ${model.classes.length} classes. ${auto.checked?'Mostre as mãos e faça um sinal completo.':'Clique em Reconhecer sinal.'}` : 'Reconhecimento indisponível neste modo.';
      vocabulary.textContent = model?.ready ? 'Vocabulário treinado: '+model.classes.join(' · ') : '';
      updateCaptureButton();
    } catch { if (token !== generation) return; lastHealth=performance.now(); health = null; info.textContent = 'API de reconhecimento indisponível. Confira o FastAPI.'; capture.disabled = true; }
  }
  function updateCaptureButton() {
    const label = recording ? 'Finalizar sinal' : 'Reconhecer sinal';
    if (capture.textContent !== label) capture.textContent = label;
    const enoughFrames = !recording || recording.frames.length >= (recording.kind === 'words' ? 8 : 5);
    capture.disabled = !active || busy || !enoughFrames || !health?.models?.[selected()]?.ready;
  }
  function cancelPrediction() {
    predictionController?.abort();
    predictionController = null;
    busy = false;
  }
  async function predict(frames, token, kind, motionCapture) {
    const controller = new AbortController();
    predictionController = controller;
    busy = true; updateCaptureButton();
    try {
      const { response, data } = await fetchRecognition('/api/recognition/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: kind, frames, motion_capture: motionCapture })
      }, 15000, controller);
      if (controller.signal.aborted || !active || token !== generation || kind !== selected()) return;
      if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Falha na previsão.');
      if (!data.accepted || !data.label) {
        const feedback = {
          insufficient_landmarks: 'Perdi a visão das mãos. Mantenha-as no enquadramento durante todo o sinal.',
          insufficient_motion: 'A captura ficou sem movimento suficiente. Faça o sinal completo.',
          uncertain: 'Não consegui distinguir esse sinal. Tente novamente ou consulte o vocabulário abaixo.',
        };
        info.textContent = feedback[data.reason] || UNKNOWN;
        return;
      }
      output.value = kind === 'letters' ? output.value + data.label : [output.value.trim(), data.label].filter(Boolean).join(' ');
      output.dispatchEvent(new Event('input',{bubbles:true}));
      info.textContent = `Reconhecido: ${data.label} · pontuação do modelo ${(data.confidence*100).toFixed(1)}%`;
    } catch (e) {
      if (predictionController === controller && token === generation) {
        info.textContent = controller.signal.aborted ? UNKNOWN : e.message;
      }
    } finally {
      if (predictionController === controller) {
        predictionController = null;
        busy = false;
        updateCaptureButton();
      }
    }
  }
  function finishCapture() {
    const clip = recording;
    if (!clip) return;
    recording = null;
    setProgress(100, false);
    predict(clip.frames, generation, clip.kind, clip.kind === 'words');
  }
  function captureFrame(now, hands) {
    const clip = recording;
    const previous = clip.frames.at(-1)?.hands || [];
    const earlier = clip.frames.at(-2)?.hands || [];
    clip.frames.push({ hands });
    if (handMotion(previous, hands) >= 0.12 || handMotion(earlier, hands) >= 0.21) {
      clip.lastMotion = now;
    }
    updateCaptureButton();

    const elapsed = now - clip.start;
    const wordModel = health?.models?.words;
    const minimum = wordModel?.capture_min_ms || 1800;
    const complete = clip.kind === 'letters'
      ? elapsed >= 850
      : clip.frames.length >= 8 && clip.lastMotion !== null && elapsed >= minimum && now - clip.lastMotion >= QUIET_PERIOD;
    const duration = clip.kind === 'letters' ? 850 : (wordModel?.capture_max_ms || CAPTURE_LIMIT);
    setProgress(100 * elapsed / duration);
    if (!complete && elapsed < duration) return;

    if (complete) {
      finishCapture();
    } else {
      recording = null;
      setProgress(0, false);
      info.textContent = 'A captura terminou antes de detectar a pausa. Você também pode usar Reconhecer sinal e depois Finalizar sinal.';
      updateCaptureButton();
    }
  }
  function loop() {
    if (!active) return;
    if (!video.srcObject || !video.srcObject.getVideoTracks().some(t=>t.readyState==='live')) { window.havenTranslatorCameraStop(); return; }
    const now = performance.now();
    if (video.readyState >= 2 && last !== video.currentTime && now >= nextDetection) {
      // Keep the cadence anchored between frames without attempting to catch up after a stall.
      nextDetection += (Math.floor((now - nextDetection) / SAMPLE_INTERVAL) + 1) * SAMPLE_INTERVAL;
      last = video.currentTime;
      try {
        const result = detector.detectForVideo(video, now);
        if(canvas.width!==video.videoWidth || canvas.height!==video.videoHeight){ canvas.width=video.videoWidth; canvas.height=video.videoHeight; }
        ctx.clearRect(0,0,canvas.width,canvas.height);
        const hands = (result.landmarks || []).map((points,i)=>({handedness:result.handedness?.[i]?.[0]?.categoryName || 'Unknown',landmarks:points.map(({x,y,z})=>({x,y,z}))}));
        drawHandOverlay(canvas,result,now);
        setHUD(hands.length,true);
        if (hands.length) {
          absentSince = null;
        } else {
          absentSince ??= now;
          if (now - absentSince >= 700 && !armed && !recording && !busy) {
            armed = true;
            updateCaptureButton();
          }
        }
        if (auto.checked && armed && !busy && !recording && hands.length) {
          if (selected() === 'letters') {
            beginCapture(now);
          } else {
            const moving = leadIn.some(frame => handMotion(frame.hands, hands) >= 0.25);
            if (moving) {
              beginCapture(now, leadIn);
            } else {
              leadIn.push({ hands });
              if (leadIn.length > 3) leadIn.shift();
            }
          }
        }
        if (!hands.length) leadIn.length = 0;
        if (!recording && !busy && !health?.models?.[selected()]?.ready && now-lastHealth>10000) {
          lastHealth = now;
          checkModel();
        }
        status.textContent = hands.length ? 'Mãos detectadas' : 'Procurando mãos';
        if (recording) captureFrame(now, hands);
      } catch(e) { window.havenTranslatorCameraStop(); info.textContent='Erro no detector: '+e.message; return; }
    }
    raf=requestAnimationFrame(loop);
  }
  function end() { cancelPrediction(); leadIn.length=0; armed=true; absentSince=null; setHUD(0,false); setProgress(0,false); generation++; active=false; recording=null; cancelAnimationFrame(raf); capture.disabled=true; capture.textContent = 'Reconhecer sinal'; ctx.clearRect(0,0,canvas.width,canvas.height); }
  async function attach() {
    if (active || !video.srcObject) return;
    const token = ++generation;
    active=true; info.textContent='Carregando detector de mãos…';
    try { await load(); if (!active || token!==generation) return; last=-1; nextDetection=performance.now(); await checkModel(); if(active && token===generation) loop(); }
    catch(e){ if(token===generation){ window.havenTranslatorCameraStop(); info.textContent='Detector indisponível: '+e.message; } }
  }
  function beginCapture(now, previous = []) {
    if (!active || busy || recording || !health?.models?.[selected()]?.ready) return;
    const kind = selected();
    armed = false;
    capture.disabled = true;
    recording = {
      kind, start: now,
      lastMotion: previous.length ? now : null,
      frames: previous.map(({hands}) => ({hands})),
    };
    leadIn.length = 0;
    setProgress(0);
    updateCaptureButton();
    info.textContent = kind === 'letters' ? 'Mantenha a letra visível.' : 'Faça o sinal e aguarde a pausa ou clique em Finalizar sinal.';
  }
  capture.addEventListener('click', () => {
    if (recording && !capture.disabled) finishCapture();
    else beginCapture(performance.now());
  });
  auto.addEventListener('change', () => {
    leadIn.length = 0;
    if (active && !busy && !recording) checkModel();
  });
  mode?.addEventListener('change', () => {
    cancelPrediction();
    leadIn.length = 0;
    recording = null;
    setProgress(0, false);
    updateCaptureButton();
    if (active && detector) checkModel();
  });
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
