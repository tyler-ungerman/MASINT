// Drawing for the mirror: the magnified frame, the face brackets, breath ring and pulse trace.

const PULSE_COLOR = '#ff3b2f';

/** Largest rectangle of the frame's aspect ratio centred inside the canvas. */
export function fitRect(canvasWidth, canvasHeight, frameWidth, frameHeight) {
  const scale = Math.min(canvasWidth / frameWidth, canvasHeight / frameHeight);
  const width = frameWidth * scale, height = frameHeight * scale;
  return { x: (canvasWidth - width) / 2, y: (canvasHeight - height) / 2, width, height };
}

/** Normalized frame region to canvas pixels, honouring the selfie mirror. */
export function regionToCanvas(region, fit, mirrored) {
  const x = mirrored ? 1 - region.x - region.width : region.x;
  return { x: fit.x + x * fit.width, y: fit.y + region.y * fit.height, width: region.width * fit.width, height: region.height * fit.height };
}

export function drawFrame(context, frameCanvas, fit, mirrored) {
  context.save();
  if (mirrored) {
    context.translate(fit.x + fit.width, fit.y);
    context.scale(-1, 1);
    context.drawImage(frameCanvas, 0, 0, fit.width, fit.height);
  } else {
    context.drawImage(frameCanvas, fit.x, fit.y, fit.width, fit.height);
  }
  context.restore();
}

function drawBrackets(context, box, color, lineWidth) {
  const arm = Math.min(box.width, box.height) * 0.18;
  context.strokeStyle = color;
  context.lineWidth = lineWidth;
  context.beginPath();
  for (const [cornerX, cornerY, directionX, directionY] of [
    [box.x, box.y, 1, 1], [box.x + box.width, box.y, -1, 1],
    [box.x, box.y + box.height, 1, -1], [box.x + box.width, box.y + box.height, -1, -1],
  ]) {
    context.moveTo(cornerX + directionX * arm, cornerY);
    context.lineTo(cornerX, cornerY);
    context.lineTo(cornerX, cornerY + directionY * arm);
  }
  context.stroke();
}

/**
 * hud: { fit, mirrored, regionBox, draftBox, pulsePoints, breathValue, beatGlow, pixelRatio }
 * pulsePoints: array of values -1..1 (oldest first) for the trace across the bottom.
 */
export function drawHud(context, hud) {
  const { fit, regionBox, draftBox, pulsePoints, breathValue, beatGlow, pixelRatio } = hud;

  if (beatGlow > 0) {
    const gradient = context.createRadialGradient(
      regionBox.x + regionBox.width / 2, regionBox.y + regionBox.height / 2, regionBox.width * 0.3,
      regionBox.x + regionBox.width / 2, regionBox.y + regionBox.height / 2, fit.width * 0.7,
    );
    gradient.addColorStop(0, 'rgba(255,59,47,0)');
    gradient.addColorStop(1, `rgba(255,59,47,${0.22 * beatGlow})`);
    context.fillStyle = gradient;
    context.fillRect(fit.x, fit.y, fit.width, fit.height);
  }

  if (breathValue !== null) {
    const centerX = regionBox.x + regionBox.width / 2, centerY = regionBox.y + regionBox.height / 2;
    const growth = 1 + 0.08 * breathValue;
    context.strokeStyle = 'rgba(255,255,255,0.55)';
    context.lineWidth = 1.5 * pixelRatio;
    context.setLineDash([2 * pixelRatio, 6 * pixelRatio]);
    context.beginPath();
    context.ellipse(centerX, centerY, regionBox.width * 1.05 * growth, regionBox.height * 1.0 * growth, 0, 0, Math.PI * 2);
    context.stroke();
    context.setLineDash([]);
  }

  drawBrackets(context, regionBox, 'rgba(255,255,255,0.9)', 2 * pixelRatio);
  if (draftBox) {
    context.setLineDash([6 * pixelRatio, 4 * pixelRatio]);
    context.strokeStyle = PULSE_COLOR;
    context.lineWidth = 2 * pixelRatio;
    context.strokeRect(draftBox.x, draftBox.y, draftBox.width, draftBox.height);
    context.setLineDash([]);
  }

  if (pulsePoints && pulsePoints.length > 1) {
    const baseline = fit.y + fit.height * 0.86, amplitude = fit.height * 0.07;
    const shade = context.createLinearGradient(0, fit.y + fit.height * 0.7, 0, fit.y + fit.height);
    shade.addColorStop(0, 'rgba(0,0,0,0)');
    shade.addColorStop(1, 'rgba(0,0,0,0.55)');
    context.fillStyle = shade;
    context.fillRect(fit.x, fit.y + fit.height * 0.7, fit.width, fit.height * 0.3);
    const fade = context.createLinearGradient(fit.x, 0, fit.x + fit.width, 0);
    fade.addColorStop(0, 'rgba(255,59,47,0)');
    fade.addColorStop(0.35, PULSE_COLOR);
    fade.addColorStop(1, PULSE_COLOR);
    context.strokeStyle = fade;
    context.lineWidth = 2.5 * pixelRatio;
    context.lineJoin = 'round';
    context.beginPath();
    pulsePoints.forEach((value, index) => {
      const x = fit.x + (index / (pulsePoints.length - 1)) * fit.width;
      const y = baseline - Math.max(-1.4, Math.min(1.4, value)) * amplitude;
      if (index) context.lineTo(x, y); else context.moveTo(x, y);
    });
    context.stroke();
    const lastY = baseline - Math.max(-1.4, Math.min(1.4, pulsePoints[pulsePoints.length - 1])) * amplitude;
    context.fillStyle = PULSE_COLOR;
    context.beginPath();
    context.arc(fit.x + fit.width - 3 * pixelRatio, lastY, (3 + 3 * beatGlow) * pixelRatio, 0, Math.PI * 2);
    context.fill();
  }
}

/** Simple line/bar charts for the readout panel. Values are plain numbers. */
export function drawSpectrum(canvas, spectrum, color) {
  const context = sizeCanvas(canvas);
  const { width, height } = canvas;
  context.clearRect(0, 0, width, height);
  if (!spectrum) return;
  const minBpm = 40, maxBpm = 180;
  const ratio = window.devicePixelRatio || 1;
  context.fillStyle = getComputedStyle(canvas).color;
  context.font = `${11 * ratio}px Inter, system-ui, sans-serif`;
  for (const bpm of [60, 90, 120, 150]) {
    const x = ((bpm - minBpm) / (maxBpm - minBpm)) * width;
    context.globalAlpha = 0.5;
    context.fillText(String(bpm), x + 3 * ratio, height - 4 * ratio);
    context.fillRect(x, 0, ratio, height - 18 * ratio);
  }
  context.globalAlpha = 1;
  context.strokeStyle = color;
  context.lineWidth = 2 * ratio;
  context.beginPath();
  spectrum.power.forEach((power, index) => {
    const bpm = (spectrum.startHz + index * spectrum.binHz) * 60;
    const x = ((bpm - minBpm) / (maxBpm - minBpm)) * width;
    const y = (height - 20 * ratio) * (1 - power) + 2 * ratio;
    if (index) context.lineTo(x, y); else context.moveTo(x, y);
  });
  context.stroke();
}

export function drawTrend(canvas, points, color) {
  const context = sizeCanvas(canvas);
  const { width, height } = canvas;
  context.clearRect(0, 0, width, height);
  if (points.length < 2) return;
  const ratio = window.devicePixelRatio || 1;
  const values = points.map((point) => point.bpm);
  const low = Math.min(...values) - 5, high = Math.max(...values) + 5;
  const start = points[0].elapsedSec, span = Math.max(points[points.length - 1].elapsedSec - start, 1);
  context.strokeStyle = color;
  context.lineWidth = 2 * ratio;
  context.beginPath();
  points.forEach((point, index) => {
    const x = ((point.elapsedSec - start) / span) * width;
    const y = height - ((point.bpm - low) / (high - low)) * (height - 16 * ratio) - 8 * ratio;
    if (index) context.lineTo(x, y); else context.moveTo(x, y);
  });
  context.stroke();
  context.fillStyle = getComputedStyle(canvas).color;
  context.font = `${11 * ratio}px Inter, system-ui, sans-serif`;
  context.fillText(`${Math.round(high - 5)}`, 2 * ratio, 12 * ratio);
  context.fillText(`${Math.round(low + 5)}`, 2 * ratio, height - 3 * ratio);
}

function sizeCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(canvas.clientWidth * ratio)), height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  return canvas.getContext('2d');
}

/** Frame-pixel point to canvas pixels (frame is frameWidth × frameHeight inside `fit`). */
function frameToCanvas(point, fit, frameWidth, frameHeight, mirrored) {
  const x = point.x / frameWidth;
  return { x: fit.x + (mirrored ? 1 - x : x) * fit.width, y: fit.y + (point.y / frameHeight) * fit.height };
}

/** Outlines of the forehead/cheek regions. polygons: { name: [{x, y}] } in frame pixels. */
export function drawPolygons(context, polygons, { fit, frameWidth, frameHeight, mirrored, pixelRatio, color = 'rgba(255,255,255,0.75)' }) {
  if (!polygons) return;
  context.strokeStyle = color;
  context.lineWidth = 1.5 * pixelRatio;
  context.setLineDash([4 * pixelRatio, 3 * pixelRatio]);
  for (const polygon of Object.values(polygons)) {
    if (!polygon?.length) continue;
    context.beginPath();
    polygon.forEach((point, index) => {
      const { x, y } = frameToCanvas(point, fit, frameWidth, frameHeight, mirrored);
      if (index) context.lineTo(x, y); else context.moveTo(x, y);
    });
    context.closePath();
    context.stroke();
  }
  context.setLineDash([]);
}

const TONES = { measuring: '#3ddc84', warming: '#ffd166', unmeasurable: '#9aa4ad' };

/**
 * Scene overlay. people: [{ id, box (frame px), status, label, detail, selected, polygons }].
 */
export function drawPeople(context, people, { fit, frameWidth, frameHeight, pixelRatio, beatGlow = 0 }) {
  const font = `600 ${12 * pixelRatio}px Inter, system-ui, sans-serif`;
  for (const person of people) {
    const topLeft = frameToCanvas(person.box, fit, frameWidth, frameHeight, false);
    const bottomRight = frameToCanvas({ x: person.box.x + person.box.width, y: person.box.y + person.box.height }, fit, frameWidth, frameHeight, false);
    const box = { x: topLeft.x, y: topLeft.y, width: bottomRight.x - topLeft.x, height: bottomRight.y - topLeft.y };
    const tone = TONES[person.status] ?? TONES.unmeasurable;
    if (person.selected) {
      drawPolygons(context, person.polygons, { fit, frameWidth, frameHeight, mirrored: false, pixelRatio, color: 'rgba(255,255,255,0.6)' });
      if (beatGlow > 0) {
        context.fillStyle = `rgba(255,59,47,${0.25 * beatGlow})`;
        context.fillRect(box.x, box.y, box.width, box.height);
      }
      drawBrackets(context, { x: box.x - 4 * pixelRatio, y: box.y - 4 * pixelRatio, width: box.width + 8 * pixelRatio, height: box.height + 8 * pixelRatio }, PULSE_COLOR, 2.5 * pixelRatio);
    }
    context.strokeStyle = tone;
    context.lineWidth = (person.selected ? 2 : 1.5) * pixelRatio;
    context.strokeRect(box.x, box.y, box.width, box.height);

    context.font = font;
    const lines = [person.label, person.detail].filter(Boolean);
    const padding = 4 * pixelRatio, lineHeight = 15 * pixelRatio;
    const width = Math.max(...lines.map((line) => context.measureText(line).width)) + padding * 2;
    const height = lines.length * lineHeight + padding;
    const labelY = box.y - height - 2 * pixelRatio > fit.y ? box.y - height - 2 * pixelRatio : box.y + box.height + 2 * pixelRatio;
    context.fillStyle = 'rgba(0,0,0,0.65)';
    context.fillRect(box.x, labelY, width, height);
    lines.forEach((line, index) => {
      context.fillStyle = index ? '#d6dbdf' : tone;
      context.fillText(line, box.x + padding, labelY + (index + 1) * lineHeight - 3 * pixelRatio);
    });
  }
}
