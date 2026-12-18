// Clip-collection dashboard: guided protocols with live cues, face-size feedback, reference
// heart-rate entry, and upload to the local server (scripts/serve.mjs). Browser-only.
import { getFaceDetector } from './vision.js';

const PROTOCOLS = [
  {
    id: 'rest-still', reference: 'required', title: 'Resting, close up', durationSec: 60, wanted: 2, view: 'close', distance: 0.6, people: 1, face: [120, 400],
    steps: ['Sit facing the camera at arm’s length, in steady light (a window or lamp in front of you, not behind).', 'Read your reference heart rate, enter it as "BPM at start", then press Record.', 'Stay relaxed and still, breathing normally. Enter "BPM at end" after it stops.'],
  },
  {
    id: 'blink-cued', reference: 'none', title: 'Blinks on cue', durationSec: 60, wanted: 1, view: 'close', distance: 0.6, people: 1, face: [120, 400], cues: 'blink',
    steps: ['Same position as resting.', 'Blink once, clearly, each time the screen says BLINK. Natural blinks in between are fine.', 'This gives exact blink times to check the blink detector against.'],
  },
  {
    id: 'pose-cued', reference: 'none', title: 'Head turns on cue', durationSec: 50, wanted: 1, view: 'close', distance: 0.6, people: 1, face: [120, 400], cues: 'pose',
    steps: ['Same position as resting.', 'Follow the cues: turn your head (not your eyes) to your LEFT, RIGHT, UP or DOWN by about 30°, and hold it until the next cue.', 'This checks the head-pose angles and their signs.'],
  },
  {
    id: 'exercise', reference: 'required', title: 'After exercise', durationSec: 90, wanted: 1, view: 'close', distance: 0.6, people: 1, face: [120, 400],
    steps: ['Do about 30 seconds of squats or jumping jacks, then sit down in front of the camera.', 'Read your reference immediately, enter it as "BPM at start", and press Record.', 'Sit still while your heart rate falls. Enter "BPM at end" right after it stops. A continuous reference is especially useful here.'],
  },
  {
    id: 'dim-light', reference: 'required', title: 'Dim light', durationSec: 60, wanted: 1, view: 'close', distance: 0.6, people: 1, face: [120, 400],
    steps: ['Same as resting, but with the room dim (one lamp off to the side, or a screen as the only light).', 'Set Lighting to "Dim".'],
  },
  {
    id: 'distance', reference: 'required', title: 'Across the room', durationSec: 60, wanted: 2, view: 'far', distance: 2.5, people: 1, face: [24, 90],
    steps: ['Put the camera 2–4 m away, ideally up high and looking down like a security camera. Use 1920×1080.', 'Sit facing roughly toward the camera, still. Check the face-size readout: 30–80 px is the range to test.', 'Enter the real distance and camera height.'],
  },
  {
    id: 'scene-multi', reference: 'optional', title: 'Several people', durationSec: 120, wanted: 2, view: 'far', distance: 3, people: 2, face: [24, 160],
    steps: ['Only with everyone’s agreement. Two or more people in frame, camera high and 2–5 m away, 1920×1080.', 'People sit or stand, talk, and move naturally. One person walking in and out partway through tests tracking.', 'If anyone has a reference device, enter their readings under "Per person", described by position (e.g. "left, blue shirt").'],
  },
  {
    id: 'walk-through', reference: 'none', title: 'Walk-through', durationSec: 45, wanted: 1, view: 'far', distance: 4, people: 1, face: [16, 120],
    steps: ['Camera high, covering a doorway or corridor. Walk in, stop and look toward the camera for about 10 seconds, then walk out.', 'Tests detection, tracking, and that a moving face is labelled rather than guessed.'],
  },
];

const $ = (id) => document.getElementById(id);
const ui = Object.fromEntries(['folder', 'protocols', 'protocol-title', 'instructions', 'camera', 'resolution', 'framerate', 'open-camera', 'stage', 'preview', 'overlay', 'face-size', 'timer', 'cue', 'ref-device', 'ref-start', 'ref-end', 'ref-file', 'people', 'distance', 'height', 'lighting', 'glasses', 'people-refs', 'notes', 'consent', 'record', 'stop', 'save', 'discard', 'status', 'clips']
  .map((id) => [id.replace(/-(\w)/g, (_, c) => c.toUpperCase()), $(id)]));

const state = { protocol: null, stream: null, recorder: null, chunks: [], blob: null, mimeType: '', cues: [], startedAt: 0, timer: null, cueTimers: [], detector: null, clips: [], recording: false, durationSec: 0 };

function status(message, tone = 'info') { ui.status.textContent = message; ui.status.dataset.tone = tone; }

// ---------- protocols ----------

function renderProtocols() {
  ui.protocols.replaceChildren(...PROTOCOLS.map((protocol) => {
    const done = state.clips.filter((clip) => clip.protocol === protocol.id).length;
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-pressed', String(state.protocol?.id === protocol.id));
    button.innerHTML = `<b></b><span class="count${done >= protocol.wanted ? ' done' : ''}">${done}/${protocol.wanted}</span><small></small>`;
    button.querySelector('b').textContent = protocol.title;
    button.querySelector('small').textContent = `${protocol.durationSec} s · ${protocol.view === 'close' ? 'close up' : `${protocol.distance}+ m`}${protocol.cues ? ' · on-screen cues' : ''} · HR reference ${protocol.reference === 'required' ? 'needed' : protocol.reference}`;
    button.addEventListener('click', () => selectProtocol(protocol));
    item.append(button);
    return item;
  }));
}

function selectProtocol(protocol) {
  if (state.recording) return;
  state.protocol = protocol;
  ui.protocolTitle.textContent = protocol.title;
  ui.instructions.innerHTML = '<ol></ol>';
  ui.instructions.querySelector('ol').append(...protocol.steps.map((step) => Object.assign(document.createElement('li'), { textContent: step })));
  if (protocol.reference === 'none') ui.refDevice.value = 'none';
  else if (ui.refDevice.value === 'none') ui.refDevice.value = 'pulse-oximeter';
  ui.refStart.placeholder = ui.refEnd.placeholder = protocol.reference === 'none' ? 'not needed' : protocol.reference === 'optional' ? 'optional' : 'required';
  ui.people.value = protocol.people;
  ui.distance.value = protocol.distance;
  ui.height.value = protocol.view === 'far' ? 'high' : 'eye';
  ui.lighting.value = protocol.id === 'dim-light' ? 'dim' : ui.lighting.value === 'dim' ? 'indoor' : ui.lighting.value;
  if (protocol.view === 'far' && ui.resolution.value !== '1920x1080') ui.resolution.value = '1920x1080';
  ui.stage.classList.toggle('mirror', protocol.view === 'close');
  renderPeopleRefs();
  renderProtocols();
  updateButtons();
}

function renderPeopleRefs() {
  const count = Math.max(1, Number(ui.people.value) || 1);
  if (count < 2) { ui.peopleRefs.replaceChildren(); return; }
  const existing = [...ui.peopleRefs.querySelectorAll('.person')];
  const rows = [];
  for (let index = 0; index < count; index++) {
    if (existing[index]) { rows.push(existing[index]); continue; }
    const row = document.createElement('div');
    row.className = 'person';
    row.innerHTML = `<label>Person ${index + 1}: where <input data-k="where" placeholder="left, blue shirt"></label><label>BPM start <input data-k="startBpm" type="number" min="30" max="230"></label><label>BPM end <input data-k="endBpm" type="number" min="30" max="230"></label><label>Device <select data-k="device"><option value="none">None</option><option value="pulse-oximeter">Pulse oximeter</option><option value="chest-strap">Chest strap</option><option value="smartwatch">Smartwatch</option></select></label>`;
    rows.push(row);
  }
  ui.peopleRefs.replaceChildren(Object.assign(document.createElement('p'), { className: 'muted', textContent: 'Per person (optional, for anyone wearing a reference device):' }), ...rows);
}

// ---------- camera ----------

async function listCameras() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((device) => device.kind === 'videoinput');
  const current = ui.camera.value;
  ui.camera.replaceChildren(...devices.map((device, index) => Object.assign(document.createElement('option'), { value: device.deviceId, textContent: device.label || `Camera ${index + 1}` })));
  if (devices.some((device) => device.deviceId === current)) ui.camera.value = current;
}

async function openCamera() {
  state.stream?.getTracks().forEach((track) => track.stop());
  const [width, height] = ui.resolution.value.split('x').map(Number);
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { deviceId: ui.camera.value ? { exact: ui.camera.value } : undefined, width: { ideal: width }, height: { ideal: height }, frameRate: { ideal: Number(ui.framerate.value) } },
    });
  } catch (error) {
    return status(`Couldn’t open the camera: ${error.message}`, 'warn');
  }
  ui.preview.srcObject = state.stream;
  await ui.preview.play();
  await listCameras();
  const settings = state.stream.getVideoTracks()[0].getSettings();
  status(`Camera open: ${settings.width}×${settings.height} at ${Math.round(settings.frameRate)} fps.`);
  state.detector ??= await getFaceDetector({ minDetectionConfidence: 0.4 });
  if (!state.detector) status('Camera open. Face-size readout unavailable (run npm run vendor).', 'warn');
  updateButtons();
  watchFaces();
}

const probe = document.createElement('canvas');
const probeContext = probe.getContext('2d', { willReadFrequently: true });

/** Every 400 ms: detect faces and show their width in pixels at the recording resolution. */
function watchFaces() {
  clearInterval(state.faceTimer);
  state.faceTimer = setInterval(() => {
    const video = ui.preview, overlay = ui.overlay;
    if (!video.videoWidth) return;
    overlay.width = video.videoWidth; overlay.height = video.videoHeight;
    const context = overlay.getContext('2d');
    context.clearRect(0, 0, overlay.width, overlay.height);
    if (!state.detector) return;
    // Tile like scene mode so small faces show up too.
    const faces = [];
    const tile = 640, cols = Math.ceil(video.videoWidth / tile), rows = Math.ceil(video.videoHeight / tile);
    const passes = [{ x: 0, y: 0, w: video.videoWidth, h: video.videoHeight }];
    if (cols * rows > 1) for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) passes.push({ x: Math.min(c * tile, video.videoWidth - tile), y: Math.min(r * tile, video.videoHeight - tile), w: tile, h: tile });
    for (const pass of passes) {
      const scale = Math.min(1, 640 / Math.max(pass.w, pass.h));
      probe.width = Math.round(pass.w * scale); probe.height = Math.round(pass.h * scale);
      probeContext.drawImage(video, pass.x, pass.y, pass.w, pass.h, 0, 0, probe.width, probe.height);
      for (const detection of state.detector.detect(probe).detections) {
        const box = detection.boundingBox;
        const face = { x: pass.x + box.originX / scale, y: pass.y + box.originY / scale, w: box.width / scale, h: box.height / scale };
        if (!faces.some((other) => Math.abs(other.x - face.x) < face.w / 2 && Math.abs(other.y - face.y) < face.h / 2)) faces.push(face);
      }
    }
    const [low, high] = state.protocol?.face ?? [24, 400];
    for (const face of faces) {
      const good = face.w >= low && face.w <= high;
      context.strokeStyle = good ? '#3ddc84' : '#ffd166';
      context.lineWidth = Math.max(2, overlay.width / 400);
      context.strokeRect(face.x, face.y, face.w, face.h);
    }
    const widths = faces.map((face) => Math.round(face.w)).sort((a, b) => b - a);
    ui.faceSize.textContent = widths.length
      ? `${widths.length} face${widths.length > 1 ? 's' : ''}: ${widths.join(', ')} px wide · target ${low}–${high} px`
      : `No face found · target ${low}–${high} px`;
  }, 400);
}

// ---------- recording ----------

function cueSchedule(kind, durationSec) {
  const cues = [];
  if (kind === 'blink') {
    let t = 5;
    while (t < durationSec - 3) { cues.push({ t, type: 'blink', label: 'BLINK' }); t += 3 + Math.random() * 2.5; }
  } else if (kind === 'pose') {
    const sequence = ['center', 'left', 'center', 'right', 'center', 'up', 'center', 'down', 'center', 'left', 'right', 'center'];
    const hold = durationSec / sequence.length;
    sequence.forEach((direction, index) => cues.push({ t: index * hold, type: 'pose', direction, label: direction === 'center' ? 'LOOK AT CAMERA' : `TURN ${direction.toUpperCase()}` }));
  }
  return cues;
}

function pickMimeType() {
  for (const type of ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/mp4;codecs=avc1', 'video/webm', 'video/mp4']) {
    if (MediaRecorder.isTypeSupported(type)) return type;
  }
  return '';
}

async function countdown(seconds) {
  for (let left = seconds; left > 0; left--) { ui.cue.textContent = String(left); await new Promise((resolve) => setTimeout(resolve, 1000)); }
  ui.cue.textContent = '';
}

async function record() {
  if (!state.stream || !state.protocol) return;
  if (!ui.consent.checked) return status('Tick the consent box first: everyone visible must have agreed.', 'warn');
  if (state.protocol.reference === 'required' && ui.refDevice.value !== 'none' && !ui.refStart.value) return status('Enter the reference BPM at start (or set Device to None).', 'warn');
  state.recording = true;
  updateButtons();
  await countdown(3);
  state.mimeType = pickMimeType();
  state.chunks = [];
  state.recorder = new MediaRecorder(state.stream, { mimeType: state.mimeType, videoBitsPerSecond: 16_000_000 });
  state.recorder.ondataavailable = (event) => { if (event.data.size) state.chunks.push(event.data); };
  state.recorder.onstop = onRecordingStopped;
  state.cues = cueSchedule(state.protocol.cues, state.protocol.durationSec);
  state.recorder.onstart = () => {
    state.startedAt = performance.now();
    state.startedIso = new Date().toISOString();
    for (const cue of state.cues) {
      state.cueTimers.push(setTimeout(() => {
        cue.shownAtSec = (performance.now() - state.startedAt) / 1000;   // actual display time
        ui.cue.textContent = cue.label;
        if (cue.type === 'blink') setTimeout(() => { if (ui.cue.textContent === cue.label) ui.cue.textContent = ''; }, 700);
      }, cue.t * 1000));
    }
    state.timer = setInterval(() => {
      const elapsed = (performance.now() - state.startedAt) / 1000;
      ui.timer.innerHTML = `<span id="rec-dot">●</span> ${elapsed.toFixed(0)} / ${state.protocol.durationSec} s`;
      if (elapsed >= state.protocol.durationSec) stopRecording();
    }, 200);
  };
  state.recorder.start(1000);
  status('Recording…');
}

function stopRecording() {
  if (state.recorder?.state === 'recording') state.recorder.stop();
}

function onRecordingStopped() {
  clearInterval(state.timer);
  state.cueTimers.forEach(clearTimeout);
  state.cueTimers = [];
  ui.cue.textContent = '';
  state.durationSec = (performance.now() - state.startedAt) / 1000;
  ui.timer.textContent = `Recorded ${state.durationSec.toFixed(1)} s`;
  state.blob = new Blob(state.chunks, { type: state.mimeType.split(';')[0] });
  state.recording = false;
  status(`Recorded ${(state.blob.size / 1e6).toFixed(1)} MB. Enter the reference BPM at end, then Save clip.`, 'ok');
  ui.refEnd.focus();
  updateButtons();
}

async function save() {
  if (!state.blob) return;
  const id = `${state.protocol.id}-${state.startedIso.replace(/[^0-9]/g, '').slice(0, 14)}`;
  const track = state.stream.getVideoTracks()[0];
  let referenceFile = null;
  const file = ui.refFile.files?.[0];
  if (file) {
    if (file.size > 20 * 1024 * 1024) return status('Reference file is over 20 MB; trim it to the recording time.', 'warn');
    referenceFile = { name: file.name, type: file.type, text: await file.text() };
  }
  const people = [...ui.peopleRefs.querySelectorAll('.person')].map((row) => Object.fromEntries([...row.querySelectorAll('[data-k]')].map((input) => [input.dataset.k, input.type === 'number' ? (input.value ? Number(input.value) : null) : input.value])));
  const meta = {
    protocol: state.protocol.id, recordedAt: state.startedIso, durationSec: Number(state.durationSec.toFixed(2)),
    mimeType: state.mimeType, bytes: state.blob.size,
    camera: { label: track.label, ...track.getSettings() },
    reference: { device: ui.refDevice.value, startBpm: numberOrNull(ui.refStart.value), endBpm: numberOrNull(ui.refEnd.value), file: referenceFile },
    scene: { people: Number(ui.people.value), distanceM: Number(ui.distance.value), cameraHeight: ui.height.value, lighting: ui.lighting.value, glasses: ui.glasses.value, perPerson: people },
    cues: state.cues.map(({ t, type, direction, label, shownAtSec }) => ({ t, shownAtSec: shownAtSec ?? null, type, direction, label })),
    notes: ui.notes.value, consent: ui.consent.checked, userAgent: navigator.userAgent,
  };
  ui.save.disabled = true;
  status('Saving…');
  try {
    const upload = await fetch(`/api/clips/${id}/video`, { method: 'PUT', headers: { 'Content-Type': state.blob.type }, body: state.blob });
    if (!upload.ok) throw new Error((await upload.json()).error);
    const saved = await upload.json();
    meta.file = saved.file;
    meta.remuxed = saved.remuxed;
    const metaUpload = await fetch(`/api/clips/${id}/meta`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(meta) });
    if (!metaUpload.ok) throw new Error((await metaUpload.json()).error);
  } catch (error) {
    ui.save.disabled = false;
    return status(`Save failed: ${error.message}. Is the page served by npm start (scripts/serve.mjs)?`, 'warn');
  }
  status(`Saved ${id}.`, 'ok');
  resetTake();
  await loadClips();
}

function resetTake() {
  state.blob = null; state.chunks = [];
  ui.refStart.value = ''; ui.refEnd.value = ''; ui.refFile.value = ''; ui.notes.value = '';
  ui.timer.textContent = '';
  updateButtons();
}

const numberOrNull = (value) => (value === '' ? null : Number(value));

function updateButtons() {
  ui.record.disabled = !state.stream || !state.protocol || state.recording || Boolean(state.blob);
  ui.stop.disabled = !state.recording;
  ui.save.disabled = !state.blob;
  ui.discard.disabled = !state.blob;
  ui.openCamera.textContent = state.stream ? 'Reopen camera' : 'Open camera';
}

// ---------- saved clips ----------

async function loadClips() {
  try {
    const response = await fetch('/api/clips');
    const { folder, clips } = await response.json();
    ui.folder.textContent = folder;
    state.clips = clips;
  } catch {
    ui.folder.textContent = '(server not reachable: start it with npm start)';
    state.clips = [];
  }
  ui.clips.replaceChildren(...[...state.clips].reverse().map((clip) => {
    const row = document.createElement('tr');
    const reference = clip.reference?.startBpm ? `${clip.reference.startBpm}→${clip.reference.endBpm ?? '?'} (${clip.reference.device})${clip.reference.file ? ' + file' : ''}` : 'none';
    const cells = [new Date(clip.recordedAt).toLocaleString(), PROTOCOLS.find((p) => p.id === clip.protocol)?.title ?? clip.protocol, `${Math.round(clip.durationSec)} s`,
      `${clip.camera?.width}×${clip.camera?.height} · ${(clip.bytes / 1e6).toFixed(0)} MB`, reference, clip.scene?.people ?? 1, clip.notes || ''];
    row.append(...cells.map((text) => Object.assign(document.createElement('td'), { textContent: String(text) })));
    const remove = Object.assign(document.createElement('button'), { className: 'act ghost', type: 'button', textContent: 'Delete' });
    remove.style.minHeight = '30px';
    remove.addEventListener('click', async () => {
      if (!window.confirm(`Delete ${clip.id}? This removes the video file.`)) return;
      await fetch(`/api/clips/${clip.id}`, { method: 'DELETE' });
      loadClips();
    });
    const cell = document.createElement('td');
    cell.append(remove);
    row.append(cell);
    return row;
  }));
  renderProtocols();
}

ui.openCamera.addEventListener('click', openCamera);
ui.camera.addEventListener('change', () => state.stream && openCamera());
ui.resolution.addEventListener('change', () => state.stream && openCamera());
ui.framerate.addEventListener('change', () => state.stream && openCamera());
ui.people.addEventListener('input', renderPeopleRefs);
ui.record.addEventListener('click', record);
ui.stop.addEventListener('click', stopRecording);
ui.save.addEventListener('click', save);
ui.discard.addEventListener('click', () => { resetTake(); status('Discarded.'); });
window.addEventListener('beforeunload', (event) => { if (state.blob || state.recording) event.preventDefault(); });

selectProtocol(PROTOCOLS[0]);
loadClips();
