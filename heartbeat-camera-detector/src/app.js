// Orchestration. Two views share one page:
//  • selfie: one face close up → MediaPipe landmarks (or a manual box) → PersonVitals → magnified mirror.
//  • scene:  many faces at a distance → tiled detection + tracker → a PersonVitals per person.
import { amplifyPulse, expandRegion, followSkin, measureRegion } from './face-roi.js';
import { observeFace } from './face-geometry.js';
import { drawFrame, drawHud, drawPeople, drawPolygons, drawSpectrum, drawTrend, fitRect, regionToCanvas } from './hud.js';
import { PersonVitals } from './person.js';
import { ScenePipeline } from './scene.js';
import { traceScale, traceValueAt } from './vitals-estimator.js';
import { getFaceLandmarker } from './vision.js';

const SELFIE_WIDTH = 640;
const SCENE_MAX_WIDTH = 1920;
const DISPLAY_DELAY_SEC = 0.5;        // selfie view shows frames slightly late so the zero-phase filter has settled
const ESTIMATE_INTERVAL_SEC = 0.5;
const TRACE_SEC = 6;
const DEFAULT_REGION = { x: 0.37, y: 0.2, width: 0.26, height: 0.34 };
const ACCENT = '#ff3b2f';
const REGION_NAMES = { face: 'all regions', forehead: 'forehead', rightCheek: 'right cheek', leftCheek: 'left cheek' };
const CAMERA_UNAVAILABLE = 'The camera can’t be opened on this page (hosted pages aren’t allowed to use cameras). Record or load a clip instead, or run Pulsecam locally for the live mirror.';

const $ = (id) => document.getElementById(id);
const ui = {
  stage: $('stage'), mirror: $('mirror'), idle: $('idle'), status: $('status'),
  startCamera: $('start-camera'), recordInput: $('record-input'), loadInput: $('load-input'),
  analyze: $('analyze'), stop: $('stop'), magnify: $('magnify'), magnifyValue: $('magnify-value'),
  useLandmarks: $('use-landmarks'), sceneFps: $('scene-fps'), sceneTiles: $('scene-tiles'),
  bpm: $('bpm'), bpmNote: $('bpm-note'), breath: $('breath'), hrv: $('hrv'), quality: $('quality'), qualityNote: $('quality-note'),
  blinks: $('blinks'), pose: $('pose'), poseNote: $('pose-note'),
  fps: $('fps'), spectrum: $('spectrum'), trend: $('trend'), copy: $('copy-csv'), summary: $('summary'),
  rosterList: $('roster-list'), rosterEmpty: $('roster-empty'), viewButtons: document.querySelectorAll('.views button'),
};

const video = document.createElement('video');
video.muted = true;
video.playsInline = true;
const frameCanvas = document.createElement('canvas');
const frameContext = frameCanvas.getContext('2d', { willReadFrequently: true });
const outputCanvas = document.createElement('canvas');
const outputContext = outputCanvas.getContext('2d', { willReadFrequently: true });
const mirrorContext = ui.mirror.getContext('2d');

const state = {
  mode: 'idle',            // idle | camera | clip-ready | clip | done
  view: 'selfie',          // selfie | scene
  stream: null, fileUrl: null, frameHandle: null,
  region: { ...DEFAULT_REGION }, draftRegion: null, dragStart: null,
  person: new PersonVitals(),
  landmarker: null, landmarkerTried: false, face: null,   // face: latest landmark result in the selfie view
  scene: null, selectedId: null,
  frames: [], lastFrameTime: -1, sessionStartSec: null,
  lastEstimateSec: -Infinity, latest: null, trend: [], log: [],
  magnify: Number(ui.magnify.value) / 10,
  previousPulseValue: 0, lastBeatSec: -Infinity, beatGlow: 0,
};

const isMirrored = () => state.mode === 'camera' && state.view === 'selfie';
const isRunning = () => state.mode === 'camera' || state.mode === 'clip';
const sceneTracks = () => state.scene?.tracker.tracks ?? [];

function showStatus(message, tone = 'info') {
  ui.status.textContent = message;
  ui.status.dataset.tone = tone;
}

function setMode(mode) {
  state.mode = mode;
  document.body.dataset.mode = mode;
  ui.idle.hidden = mode !== 'idle';
  ui.analyze.hidden = mode !== 'clip-ready' && mode !== 'done';
  ui.analyze.textContent = mode === 'done' ? 'Analyze again' : 'Analyze clip';
  ui.stop.hidden = mode === 'idle';
}

function setView(view) {
  state.view = view;
  document.body.dataset.view = view;
  for (const button of ui.viewButtons) button.setAttribute('aria-pressed', String(button.dataset.view === view));
  ui.recordInput.setAttribute('capture', view === 'selfie' ? 'user' : 'environment');
}

/** The person whose numbers fill the readout panel. */
function currentPerson() {
  if (state.view === 'selfie') return state.person;
  const tracks = sceneTracks();
  const selected = tracks.find((track) => track.id === state.selectedId);
  return (selected ?? tracks[0])?.person ?? null;
}

// ---------- models ----------

async function ensureModels() {
  if (state.view === 'selfie') {
    if (!state.landmarkerTried) {
      state.landmarkerTried = true;
      showStatus('Loading face landmarks…');
      state.landmarker = await getFaceLandmarker('VIDEO', 1);
      if (!state.landmarker) {
        ui.useLandmarks.checked = false;
        ui.useLandmarks.disabled = true;
        showStatus('Face landmarks unavailable (run `npm run vendor`). Using the manual box.', 'warn');
      }
    }
    return true;
  }
  state.scene ??= new ScenePipeline();
  state.scene.tileSize = Number(ui.sceneTiles.value);
  showStatus('Loading face detector and landmarks…');
  const ready = await state.scene.init();
  if (!ready) showStatus('Scene mode needs the MediaPipe models. Run `npm run vendor`, then reload.', 'warn');
  return ready;
}

// ---------- sources ----------

async function startCamera() {
  stopSource();
  if (!navigator.mediaDevices?.getUserMedia) return showStatus(CAMERA_UNAVAILABLE, 'warn');
  try {
    const selfie = state.view === 'selfie';
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: selfie
        ? { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } }
        : { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
    });
    video.srcObject = state.stream;
    await video.play();
    if (!(await ensureModels())) return stopSource();
    setMode('camera');
    beginSession();
    showStatus(selfie
      ? 'Sit still, face a window or lamp. Forehead and cheeks are found automatically.'
      : 'Watching the scene. Each face gets an ID; select one below to see its charts.');
  } catch (error) {
    stopSource();
    const denied = error?.name === 'NotAllowedError' || error?.name === 'SecurityError';
    showStatus(denied ? CAMERA_UNAVAILABLE : `Couldn’t start the camera (${error?.message || error}).`, 'warn');
  }
}

function prepareClip(file) {
  if (!file) return;
  stopSource();
  state.fileUrl = URL.createObjectURL(file);
  video.srcObject = null;
  video.src = state.fileUrl;
  video.onloadeddata = async () => {
    setMode('clip-ready');
    state.region = { ...DEFAULT_REGION };
    captureFrame(video.currentTime, { analyze: false });
    await ensureModels();
    showStatus(state.view === 'selfie'
      ? 'Press Analyze clip. It plays once at normal speed. Untick Face landmarks to place a box by hand.'
      : `Press Analyze clip. The ${Math.round(video.duration)} s clip is stepped frame by frame, so it may take longer than real time.`);
  };
  video.onerror = () => showStatus('This browser couldn’t decode that video. MP4 (H.264) or WebM clips work best.', 'warn');
  video.onended = () => { if (state.view === 'selfie') finishClip(); };
  video.load();
}

async function analyzeClip() {
  setMode('clip');
  beginSession();
  if (state.view === 'scene') return stepSceneClip();
  video.currentTime = 0;
  try { await video.play(); } catch (error) { showStatus(`Playback failed: ${error.message}`, 'warn'); setMode('clip-ready'); }
  showStatus('Analyzing… keep this tab visible.');
}

function seek(timeSec) {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, 3000);   // never hang if a seek is abandoned (e.g. Stop)
    video.addEventListener('seeked', () => { clearTimeout(timer); resolve(); }, { once: true });
    video.currentTime = timeSec;
  });
}

/** Scene clips are stepped rather than played, so heavy multi-face frames are never dropped. */
async function stepSceneClip() {
  cancelFrameLoop();
  video.pause();
  const step = 1 / Number(ui.sceneFps.value);
  const startedAt = performance.now();
  for (let timeSec = 0; timeSec < video.duration && state.mode === 'clip'; timeSec += step) {
    await seek(timeSec);
    if (state.mode !== 'clip') return;
    captureFrame(timeSec, { analyze: true });
    if (timeSec - state.lastEstimateSec >= ESTIMATE_INTERVAL_SEC) {
      runEstimate(timeSec);
      const speed = timeSec / ((performance.now() - startedAt) / 1000);
      showStatus(`Analyzing ${timeSec.toFixed(0)} of ${video.duration.toFixed(0)} s · ${sceneTracks().length} faces · ${speed.toFixed(2)}× real time`);
    }
  }
  finishClip();
}

function finishClip() {
  if (state.mode !== 'clip') return;
  cancelFrameLoop();
  runEstimate(state.lastFrameTime);
  setMode('done');
  if (state.view === 'scene') {
    const people = state.scene.tracker.allTracks();
    const measured = people.filter((track) => track.result?.heart && track.result.heart.confidence !== 'low');
    showStatus(`Finished: ${people.length} people tracked, ${measured.length} with a usable heart-rate reading. Copy the CSV for every reading.`, measured.length ? 'info' : 'warn');
    return;
  }
  const confident = state.trend.filter((point) => point.confidence !== 'low');
  if (!confident.length) {
    showStatus('Finished, but the signal was too weak for a confident reading. Try brighter, even light, a steadier camera, and 30+ seconds.', 'warn');
  } else {
    const average = confident.reduce((total, point) => total + point.bpm, 0) / confident.length;
    showStatus(`Finished: ${Math.round(state.person.estimators.face.bufferedSeconds())} s of usable signal, average ${Math.round(average)} BPM.`);
  }
}

function stopSource() {
  cancelFrameLoop();
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  video.pause();
  video.onended = null;
  if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
  state.fileUrl = null;
  video.removeAttribute('src');
  video.srcObject = null;
  state.frames = [];
  setMode('idle');
  clearMirror();
}

// ---------- frame loop ----------

function beginSession() {
  state.person.reset();
  state.scene?.reset();
  state.selectedId = null;
  state.trend = [];
  state.log = [];
  state.frames = [];
  state.face = null;
  state.lastFrameTime = -1;
  state.lastEstimateSec = -Infinity;
  state.sessionStartSec = null;
  state.latest = null;
  renderReadouts(null);
  if (!(state.view === 'scene' && state.mode === 'clip')) scheduleFrame();
}

function scheduleFrame() {
  if (video.requestVideoFrameCallback) state.frameHandle = { video: video.requestVideoFrameCallback(onVideoFrame) };
  else state.frameHandle = { animation: requestAnimationFrame((now) => onVideoFrame(now, null)) };
}

function cancelFrameLoop() {
  if (state.frameHandle?.video !== undefined) video.cancelVideoFrameCallback?.(state.frameHandle.video);
  if (state.frameHandle?.animation !== undefined) cancelAnimationFrame(state.frameHandle.animation);
  state.frameHandle = null;
}

function onVideoFrame(now, metadata) {
  if (!isRunning()) return;
  const timeSec = state.mode === 'clip' ? (metadata?.mediaTime ?? video.currentTime) : now / 1000;
  if (timeSec !== state.lastFrameTime && video.videoWidth) captureFrame(timeSec, { analyze: true });
  if (timeSec - state.lastEstimateSec >= ESTIMATE_INTERVAL_SEC) runEstimate(timeSec);
  scheduleFrame();
}

function frameSize() {
  const maxWidth = state.view === 'selfie' ? SELFIE_WIDTH : SCENE_MAX_WIDTH;
  const width = Math.min(maxWidth, video.videoWidth || maxWidth);
  return { width, height: Math.round((width * video.videoHeight) / video.videoWidth) || Math.round(width * 0.75) };
}

function captureFrame(timeSec, { analyze }) {
  const { width, height } = frameSize();
  for (const canvas of [frameCanvas, outputCanvas]) {
    if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  }
  frameContext.drawImage(video, 0, 0, width, height);
  if (analyze) {
    state.lastFrameTime = timeSec;
    if (state.sessionStartSec === null) state.sessionStartSec = timeSec;
  }
  if (state.view === 'scene') {
    if (analyze) state.scene.process(frameCanvas, frameContext, timeSec);
    renderScene(timeSec);
    return;
  }
  const image = frameContext.getImageData(0, 0, width, height);
  if (analyze) analyzeSelfie(image, timeSec);
  state.frames.push({ image, timeSec, face: state.face });
  while (state.frames.length > 2 && state.frames[0].timeSec < timeSec - DISPLAY_DELAY_SEC - 0.3) state.frames.shift();
  renderMirror(timeSec);
}

function analyzeSelfie(image, timeSec) {
  const { width, height } = image;
  let mesh = null, result = null;
  if (state.landmarker && ui.useLandmarks.checked) {
    result = state.landmarker.detectForVideo(frameCanvas, performance.now());
    mesh = result.faceLandmarks?.[0] ?? null;
  }
  if (mesh) {
    const landmarks = mesh.map((point) => ({ x: point.x * width, y: point.y * height }));
    const { observation, polygons } = observeFace({
      image, timeSec, frameHeight: height, landmarks,
      matrix: result.facialTransformationMatrixes?.[0] ?? null, blendshapes: result.faceBlendshapes?.[0] ?? null,
    });
    state.person.addObservation(observation);
    const box = observation.faceBox;
    state.face = { polygons, region: { x: box.x / width, y: box.y / height, width: box.width / width, height: box.height / height } };
    state.lastSkinFraction = observation.face.skinFraction;
    return;
  }
  // Manual box: the original skin-mask region that drifts to follow skin.
  state.face = null;
  const measurement = measureRegion(image, state.region);
  const box = { x: state.region.x * width, y: state.region.y * height, width: state.region.width * width, height: state.region.height * height };
  const face = { ...measurement, pixelCount: Math.round(measurement.skinFraction * box.width * box.height), greyscale: false };
  state.person.addObservation({ timeSec, faceBox: box, frameHeight: height, face, rois: {}, pose: null, ear: null });
  state.region = followSkin(state.region, measurement, width, height);
  state.lastSkinFraction = measurement.skinFraction;
}

// ---------- rendering ----------

function sizeMirror() {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(ui.mirror.clientWidth * ratio), height = Math.round(ui.mirror.clientHeight * ratio);
  if (ui.mirror.width !== width || ui.mirror.height !== height) { ui.mirror.width = width; ui.mirror.height = height; }
  return ratio;
}

function clearMirror() {
  sizeMirror();
  mirrorContext.clearRect(0, 0, ui.mirror.width, ui.mirror.height);
}

function pickDisplayFrame(latestSec) {
  const target = latestSec - (isRunning() ? DISPLAY_DELAY_SEC : 0);
  let best = state.frames[0];
  for (const frame of state.frames) if (Math.abs(frame.timeSec - target) < Math.abs(best.timeSec - target)) best = frame;
  return best;
}

/** Pulse value (-1..1-ish) of a person at a time, plus the trace and its scale. */
function pulseAt(person, timeSec) {
  const pulse = isRunning() && person ? person.pulseTrace(12) : null;
  const scale = traceScale(pulse);
  return { pulse, scale, value: pulse ? traceValueAt(pulse, timeSec) / scale : 0 };
}

function renderMirror(latestSec) {
  if (!state.frames.length) return;
  const pixelRatio = sizeMirror();
  const frame = pickDisplayFrame(latestSec);
  const { pulse, scale, value: pulseValue } = pulseAt(state.person, frame.timeSec);
  updateBeat(pulseValue, frame.timeSec);

  const region = frame.face?.region ?? state.region;
  const shown = pulse && state.magnify > 0
    ? amplifyPulse(frame.image, expandRegion(region, frame.face ? 1.3 : 2.6), Math.max(-1.5, Math.min(1.5, pulseValue)) * state.magnify)
    : frame.image;
  outputContext.putImageData(shown, 0, 0);

  const { width, height } = ui.mirror;
  mirrorContext.clearRect(0, 0, width, height);
  const fit = fitRect(width, height, outputCanvas.width, outputCanvas.height);
  drawFrame(mirrorContext, outputCanvas, fit, isMirrored());

  const breath = isRunning() ? state.person.estimators.face.breathTrace() : null;
  const breathValue = breath ? traceValueAt(breath, frame.timeSec) / traceScale(breath) : null;
  const pulsePoints = pulse ? sampleTrace(pulse, frame.timeSec - TRACE_SEC, frame.timeSec, 150, scale) : null;
  drawHud(mirrorContext, {
    fit, pixelRatio, pulsePoints, breathValue, beatGlow: state.beatGlow,
    regionBox: regionToCanvas(region, fit, isMirrored()),
    draftBox: state.draftRegion ? regionToCanvas(state.draftRegion, fit, isMirrored()) : null,
  });
  if (frame.face) {
    drawPolygons(mirrorContext, frame.face.polygons, { fit, frameWidth: outputCanvas.width, frameHeight: outputCanvas.height, mirrored: isMirrored(), pixelRatio });
  }
  state.lastFit = fit;
}

function renderScene(timeSec) {
  const pixelRatio = sizeMirror();
  const tracks = sceneTracks();
  const selected = tracks.find((track) => track.id === state.selectedId) ?? null;
  outputContext.drawImage(frameCanvas, 0, 0);
  const { pulse, scale, value: pulseValue } = pulseAt(selected?.person, timeSec);
  updateBeat(pulseValue, timeSec);
  if (selected && pulse && state.magnify > 0) {
    // Magnify just the selected face: work on a crop so 1080p frames stay cheap.
    const box = selected.box, pad = box.width * 0.15;
    const crop = { x: Math.max(0, Math.floor(box.x - pad)), y: Math.max(0, Math.floor(box.y - pad)) };
    crop.width = Math.min(outputCanvas.width - crop.x, Math.ceil(box.width + 2 * pad));
    crop.height = Math.min(outputCanvas.height - crop.y, Math.ceil(box.height + 2 * pad));
    if (crop.width > 2 && crop.height > 2) {
      const image = outputContext.getImageData(crop.x, crop.y, crop.width, crop.height);
      const amount = Math.max(-1.5, Math.min(1.5, pulseValue)) * state.magnify;
      outputContext.putImageData(amplifyPulse(image, { x: 0, y: 0, width: 1, height: 1 }, amount), crop.x, crop.y);
    }
  }
  const { width, height } = ui.mirror;
  mirrorContext.clearRect(0, 0, width, height);
  const fit = fitRect(width, height, outputCanvas.width, outputCanvas.height);
  drawFrame(mirrorContext, outputCanvas, fit, false);
  drawPeople(mirrorContext, tracks.map((track) => describeTrack(track, track === selected)), {
    fit, frameWidth: outputCanvas.width, frameHeight: outputCanvas.height, pixelRatio, beatGlow: state.beatGlow,
  });
  if (selected && pulse) {
    drawHud(mirrorContext, {
      fit, pixelRatio, breathValue: null, beatGlow: 0, regionBox: { x: 0, y: 0, width: 0, height: 0 },
      pulsePoints: sampleTrace(pulse, timeSec - TRACE_SEC, timeSec, 150, scale),
    });
  }
  state.lastFit = fit;
}

function describeTrack(track, selected) {
  const result = track.result;
  const status = result?.quality.status ?? 'warming';
  const heart = result?.heart;
  let label = `#${track.id}`;
  if (heart && status === 'measuring') label += ` ${Math.round(heart.bpm)} BPM${heart.confidence === 'low' ? '?' : ''}`;
  const detail = result?.quality.reasons[0] ?? (status === 'warming' ? 'locking on…' : null);
  return { id: track.id, box: track.box, status, label, detail, selected, polygons: track.latest?.polygons };
}

function sampleTrace(trace, fromSec, toSec, count, scale) {
  const points = [];
  for (let index = 0; index < count; index++) {
    const timeSec = fromSec + ((toSec - fromSec) * index) / (count - 1);
    points.push(timeSec < trace.startSec ? 0 : traceValueAt(trace, timeSec) / scale);
  }
  return points;
}

function updateBeat(pulseValue, timeSec) {
  const minimumGapSec = state.latest?.heart ? 0.6 * (60 / state.latest.heart.bpm) : 0.33;
  if (state.previousPulseValue < 0.55 && pulseValue >= 0.55 && timeSec - state.lastBeatSec > minimumGapSec) {
    state.lastBeatSec = timeSec;
    state.beatGlow = 1;
    ui.bpm.classList.remove('beat');
    void ui.bpm.offsetWidth;
    ui.bpm.classList.add('beat');
  } else {
    state.beatGlow *= 0.88;
  }
  state.previousPulseValue = pulseValue;
}

function logRow(trackId, result, elapsedSec) {
  state.log.push({
    elapsedSec, trackId, bpm: result.heart.bpm, snrDb: result.heart.snrDb, confidence: result.heart.confidence,
    region: result.heart.region, breathsPerMin: result.breathing?.breathsPerMin ?? null, rmssdMs: result.variability?.rmssdMs ?? null,
    blinksPerMin: result.blink.perMin, pose: result.pose, facePx: result.quality.faceWidthPx, status: result.quality.status,
  });
}

function runEstimate(timeSec) {
  state.lastEstimateSec = timeSec;
  const elapsedSec = state.sessionStartSec === null ? 0 : state.lastFrameTime - state.sessionStartSec;
  if (state.view === 'scene') {
    for (const track of sceneTracks()) {
      track.result = track.person.estimate();
      if (track.result.heart && track.result.quality.status === 'measuring') logRow(track.id, track.result, elapsedSec);
    }
    if (state.selectedId === null || !sceneTracks().some((track) => track.id === state.selectedId)) {
      const candidates = sceneTracks().filter((track) => track.result?.heart);
      const best = candidates.sort((a, b) => b.result.heart.snrDb - a.result.heart.snrDb)[0] ?? sceneTracks()[0];
      selectTrack(best?.id ?? null, { silent: true });
    }
  }
  const person = currentPerson();
  const result = state.view === 'scene' ? sceneTracks().find((track) => track.id === state.selectedId)?.result ?? null : person?.estimate() ?? null;
  state.latest = result;
  if (state.view === 'selfie' && result?.heart) logRow(0, result, elapsedSec);
  if (result?.heart && state.sessionStartSec !== null) {
    state.trend.push({ elapsedSec, bpm: result.heart.bpm, confidence: result.heart.confidence });
  }
  renderReadouts(result);
}

function selectTrack(id, { silent = false } = {}) {
  if (id === state.selectedId) return;
  state.selectedId = id;
  state.trend = state.log.filter((row) => row.trackId === id).map((row) => ({ elapsedSec: row.elapsedSec, bpm: row.bpm, confidence: row.confidence }));
  if (!silent) {
    const track = sceneTracks().find((candidate) => candidate.id === id);
    renderReadouts(track?.result ?? null);
    if (!isRunning()) renderScene(state.lastFrameTime);
  }
}

const formatDegrees = (value) => `${value >= 0 ? '' : '−'}${Math.abs(Math.round(value))}`;

function renderReadouts(result) {
  const heart = result?.heart;
  const quality = result?.quality;
  ui.bpm.textContent = heart && quality?.status !== 'unmeasurable' ? String(Math.round(heart.bpm)) : '--';
  ui.bpm.dataset.confidence = heart && quality?.status !== 'unmeasurable' ? heart.confidence : 'none';
  if (!result) ui.bpmNote.textContent = state.view === 'scene' ? 'Waiting for faces' : 'Waiting for a face';
  else if (quality?.status === 'unmeasurable') ui.bpmNote.textContent = `Not measurable: ${quality.reasons.join(', ')}`;
  else if (!heart) ui.bpmNote.textContent = result.bufferedSec > 0
    ? `Locking on… ${Math.floor(result.bufferedSec)} of ${result.warmupSec} s`
    : 'No skin in view: face the camera';
  else {
    const parts = [`${heart.confidence} confidence`, `${heart.snrDb.toFixed(1)} dB`, heart.method === 'pos' ? 'POS' : 'green', REGION_NAMES[heart.region] ?? heart.region];
    if (state.view === 'scene') parts.unshift(`#${state.selectedId}`);
    if (quality?.reasons.length) parts.push(quality.reasons.join(', '));
    ui.bpmNote.textContent = parts.join(' · ');
  }

  ui.breath.textContent = result?.breathing ? `${Math.round(result.breathing.breathsPerMin)}` : '--';
  ui.hrv.textContent = result?.variability ? `${Math.round(result.variability.rmssdMs)}` : '--';
  ui.fps.textContent = result?.frameRate ? `${Math.round(result.frameRate)}` : '--';
  ui.blinks.textContent = Number.isFinite(result?.blink?.perMin) ? `${Math.round(result.blink.perMin)}` : '--';
  const pose = result?.pose;
  ui.pose.textContent = pose ? `${formatDegrees(pose.yaw)} / ${formatDegrees(pose.pitch)} / ${formatDegrees(pose.roll)}` : '--';
  ui.poseNote.textContent = pose && (Math.abs(pose.yaw) > 35 || Math.abs(pose.pitch) > 30) ? 'turned too far: frames skipped' : 'yaw / pitch / roll °';
  if (state.view === 'scene') {
    ui.quality.textContent = quality ? `${Math.round(quality.faceWidthPx)}` : '--';
    ui.qualityNote.textContent = 'px face width · 48+ best';
  } else {
    ui.quality.textContent = state.lastSkinFraction !== undefined && result ? `${Math.round(state.lastSkinFraction * 100)}%` : '--';
    ui.qualityNote.textContent = state.face ? 'of forehead + cheeks' : 'of box area';
  }
  drawSpectrum(ui.spectrum, result?.spectrum ?? null, ACCENT);
  drawTrend(ui.trend, state.trend, ACCENT);
  ui.copy.disabled = !state.log.length;
  ui.summary.textContent = state.log.length
    ? `${state.log.length} readings recorded this session${state.view === 'scene' ? ` across ${new Set(state.log.map((row) => row.trackId)).size} people` : ''}`
    : 'Readings appear here once the signal locks on';
  if (state.view === 'scene') renderRoster();
}

function renderRoster() {
  const tracks = sceneTracks();
  ui.rosterEmpty.hidden = tracks.length > 0;
  const items = tracks.map((track) => {
    const result = track.result;
    const status = result?.quality.status ?? 'warming';
    const value = result?.heart && status === 'measuring' ? `${Math.round(result.heart.bpm)}` : '--';
    const detail = status === 'measuring'
      ? `${result.heart?.confidence ?? 'no'} confidence · ${Math.round(result.quality.faceWidthPx)} px${Number.isFinite(result.blink.perMin) ? ` · ${Math.round(result.blink.perMin)} blinks/min` : ''}`
      : result?.quality.reasons.join(', ') || 'locking on…';
    return { id: track.id, value, detail, selected: track.id === state.selectedId };
  });
  // Rebuild only when something visible changed, so focus and clicks survive.
  const signature = JSON.stringify(items);
  if (signature === ui.rosterList.dataset.signature) return;
  ui.rosterList.dataset.signature = signature;
  ui.rosterList.replaceChildren(...items.map((item) => {
    const entry = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-pressed', String(item.selected));
    button.dataset.track = item.id;
    const text = document.createElement('span');
    text.textContent = `Person #${item.id}`;
    const small = document.createElement('small');
    small.textContent = item.detail;
    text.append(small);
    const value = document.createElement('b');
    value.textContent = item.value;
    button.append(text, value);
    entry.append(button);
    return entry;
  }));
}

// ---------- interaction ----------

function eventToRegionPoint(event) {
  const bounds = ui.mirror.getBoundingClientRect(), ratio = window.devicePixelRatio || 1;
  const fit = state.lastFit;
  if (!fit) return null;
  let x = ((event.clientX - bounds.left) * ratio - fit.x) / fit.width;
  const y = ((event.clientY - bounds.top) * ratio - fit.y) / fit.height;
  if (isMirrored()) x = 1 - x;
  return { x: Math.min(Math.max(x, 0), 1), y: Math.min(Math.max(y, 0), 1) };
}

ui.mirror.addEventListener('pointerdown', (event) => {
  if (state.mode === 'idle') return;
  const point = eventToRegionPoint(event);
  if (!point) return;
  if (state.view === 'scene') {
    const x = point.x * frameCanvas.width, y = point.y * frameCanvas.height;
    const hit = sceneTracks().find(({ box }) => x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height);
    if (hit) selectTrack(hit.id);
    return;
  }
  state.dragStart = point;
  ui.mirror.setPointerCapture(event.pointerId);
});
ui.mirror.addEventListener('pointermove', (event) => {
  if (!state.dragStart) return;
  const point = eventToRegionPoint(event);
  state.draftRegion = {
    x: Math.min(point.x, state.dragStart.x), y: Math.min(point.y, state.dragStart.y),
    width: Math.abs(point.x - state.dragStart.x), height: Math.abs(point.y - state.dragStart.y),
  };
  if (!isRunning()) renderMirror(state.frames[state.frames.length - 1]?.timeSec ?? 0);
});
ui.mirror.addEventListener('pointerup', () => {
  const draft = state.draftRegion;
  state.dragStart = null;
  state.draftRegion = null;
  if (draft && draft.width > 0.05 && draft.height > 0.05) {
    state.region = draft;
    if (ui.useLandmarks.checked) ui.useLandmarks.checked = false;
    if (state.mode === 'camera') { state.person.reset(); state.trend = []; }
    showStatus('Manual box set; face landmarks paused. Tick Face landmarks to resume automatic regions.');
  }
  if (!isRunning() && state.frames.length) renderMirror(state.frames[state.frames.length - 1].timeSec);
});

ui.rosterList.addEventListener('click', (event) => {
  const button = event.target.closest('button[data-track]');
  if (button) selectTrack(Number(button.dataset.track));
});
for (const button of ui.viewButtons) button.addEventListener('click', () => setView(button.dataset.view));
ui.useLandmarks.addEventListener('change', () => {
  state.person.reset();
  state.trend = [];
  showStatus(ui.useLandmarks.checked ? 'Face landmarks on: forehead and cheeks are found automatically.' : 'Manual box: drag on the mirror to place it.');
});
ui.sceneTiles.addEventListener('change', () => { if (state.scene) state.scene.tileSize = Number(ui.sceneTiles.value); });
ui.startCamera.addEventListener('click', startCamera);
for (const input of [ui.recordInput, ui.loadInput]) {
  input.addEventListener('change', () => { prepareClip(input.files?.[0]); input.value = ''; });
}
ui.analyze.addEventListener('click', analyzeClip);
ui.stop.addEventListener('click', () => { stopSource(); showStatus('Stopped. Nothing was recorded or uploaded.'); renderReadouts(null); });
ui.magnify.addEventListener('input', () => {
  state.magnify = Number(ui.magnify.value) / 10;
  ui.magnifyValue.textContent = state.magnify ? `${state.magnify.toFixed(1)}×` : 'off';
});
ui.copy.addEventListener('click', async () => {
  const rows = ['elapsed_s,track_id,heart_bpm,snr_db,confidence,region,breaths_per_min,rmssd_ms,blinks_per_min,yaw_deg,pitch_deg,roll_deg,face_px,status', ...state.log.map((row) => [
    row.elapsedSec.toFixed(1), row.trackId, row.bpm.toFixed(1), row.snrDb.toFixed(2), row.confidence, row.region,
    row.breathsPerMin?.toFixed(1) ?? '', row.rmssdMs?.toFixed(1) ?? '', row.blinksPerMin?.toFixed(1) ?? '',
    row.pose?.yaw.toFixed(1) ?? '', row.pose?.pitch.toFixed(1) ?? '', row.pose?.roll.toFixed(1) ?? '', Math.round(row.facePx), row.status,
  ].join(','))];
  try {
    await navigator.clipboard.writeText(rows.join('\n'));
    ui.copy.textContent = 'Copied';
  } catch {
    ui.copy.textContent = 'Copy blocked';
  }
  setTimeout(() => { ui.copy.textContent = 'Copy session CSV'; }, 1600);
});
new ResizeObserver(() => {
  if (state.view === 'scene' && frameCanvas.width && state.mode !== 'idle') renderScene(state.lastFrameTime);
  else if (state.frames.length) renderMirror(state.frames[state.frames.length - 1].timeSec);
  renderReadouts(state.latest);
}).observe(ui.stage);
document.addEventListener('visibilitychange', () => {
  if (document.hidden && state.mode === 'clip' && state.view === 'selfie') {
    video.pause(); showStatus('Paused while the tab was hidden. Press Analyze again to restart.', 'warn'); setMode('done'); cancelFrameLoop();
  }
});

setView('selfie');
setMode('idle');
renderReadouts(null);
