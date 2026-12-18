import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  EYE_LANDMARKS, approximateYaw, blinkScore, convexHull, eyeAspectRatio, headPoseFromMatrix, measurePolygon,
  roiPolygons, roiPolygonsFromBox,
} from '../src/face-geometry.js';
import { BlinkDetector } from '../src/blink.js';
import { PersonVitals } from '../src/person.js';
import { FaceTracker, cropAround, intersectionOverUnion, nonMaxSuppression, tileGrid } from '../src/tracker.js';

function solidImage(width, height, [red, green, blue]) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel++) data.set([red, green, blue, 255], pixel * 4);
  return { data, width, height };
}

function rotationMatrix(yawDeg, pitchDeg, rollDeg) {
  const [y, p, r] = [yawDeg, pitchDeg, rollDeg].map((degrees) => (degrees * Math.PI) / 180);
  const multiply = (a, b) => a.map((row) => b[0].map((_, column) => row.reduce((total, value, k) => total + value * b[k][column], 0)));
  const ry = [[Math.cos(y), 0, Math.sin(y)], [0, 1, 0], [-Math.sin(y), 0, Math.cos(y)]];
  const rx = [[1, 0, 0], [0, Math.cos(p), -Math.sin(p)], [0, Math.sin(p), Math.cos(p)]];
  const rz = [[Math.cos(r), -Math.sin(r), 0], [Math.sin(r), Math.cos(r), 0], [0, 0, 1]];
  return multiply(multiply(ry, rx), rz);
}

function transform4x4(rotation, translation, columnMajor) {
  const full = [[...rotation[0], translation[0]], [...rotation[1], translation[1]], [...rotation[2], translation[2]], [0, 0, 0, 1]];
  const data = [];
  for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) data.push(columnMajor ? full[b][a] : full[a][b]);
  return { rows: 4, columns: 4, data };
}

test('convexHull drops interior points', () => {
  const hull = convexHull([{ x: 0, y: 0 }, { x: 4, y: 0 }, { x: 4, y: 4 }, { x: 0, y: 4 }, { x: 2, y: 2 }, { x: 1, y: 3 }]);
  assert.equal(hull.length, 4);
});

test('measurePolygon averages skin inside the polygon and counts its area', () => {
  const image = solidImage(40, 40, [200, 140, 120]);
  const square = [{ x: 10, y: 10 }, { x: 30, y: 10 }, { x: 30, y: 30 }, { x: 10, y: 30 }];
  const measurement = measurePolygon(image, square);
  assert.ok(Math.abs(measurement.pixelCount - 400) <= 40, `count ${measurement.pixelCount}`);
  assert.equal(measurement.red, 200);
  assert.equal(measurement.greyscale, false);
  assert.ok(Math.abs(measurement.centroidX - 19.5) < 1);
  // Offsets map frame-space polygons into a crop.
  const shifted = measurePolygon(image, square.map((p) => ({ x: p.x + 100, y: p.y + 50 })), { offsetX: 100, offsetY: 50 });
  assert.equal(shifted.pixelCount, measurement.pixelCount);
  assert.ok(Math.abs(shifted.centroidX - 119.5) < 1);
});

test('measurePolygon falls back to all pixels on greyscale (IR) footage', () => {
  const measurement = measurePolygon(solidImage(20, 20, [90, 90, 90]), [{ x: 2, y: 2 }, { x: 18, y: 2 }, { x: 10, y: 18 }]);
  assert.equal(measurement.greyscale, true);
  assert.equal(measurement.skinFraction, 1);
  assert.equal(measurement.green, 90);
});

test('ROI polygons come from landmarks or, for tiny faces, from the box', () => {
  const landmarks = Array.from({ length: 478 }, (_, index) => ({ x: (index * 37) % 100, y: (index * 53) % 100 }));
  const polygons = roiPolygons(landmarks);
  assert.deepEqual(Object.keys(polygons), ['forehead', 'rightCheek', 'leftCheek']);
  for (const polygon of Object.values(polygons)) assert.ok(polygon.length >= 3);
  const fromBox = roiPolygonsFromBox({ x: 100, y: 100, width: 30, height: 30 });
  assert.ok(fromBox.forehead[0].y < fromBox.rightCheek[0].y);
  assert.ok(fromBox.rightCheek[0].x < fromBox.leftCheek[0].x);
});

test('eyeAspectRatio is high for an open eye and low for a closed one', () => {
  const eye = (openness) => {
    const landmarks = [];
    const [p1, p2, p3, p4, p5, p6] = EYE_LANDMARKS.right;
    landmarks[p1] = { x: 0, y: 0 }; landmarks[p4] = { x: 30, y: 0 };
    landmarks[p2] = { x: 10, y: -openness }; landmarks[p3] = { x: 20, y: -openness };
    landmarks[p6] = { x: 10, y: openness }; landmarks[p5] = { x: 20, y: openness };
    return eyeAspectRatio(landmarks, EYE_LANDMARKS.right);
  };
  assert.ok(Math.abs(eye(4.5) - 0.3) < 1e-9);
  assert.ok(eye(0.5) < 0.05);
  assert.equal(blinkScore([{ categoryName: 'eyeBlinkLeft', score: 0.2 }, { categoryName: 'eyeBlinkRight', score: 0.4 }]), 0.30000000000000004);
});

test('headPoseFromMatrix recovers yaw/pitch/roll in either storage order', () => {
  const rotation = rotationMatrix(20, -10, 5);
  for (const columnMajor of [true, false]) {
    const pose = headPoseFromMatrix(transform4x4(rotation, [1, 2, -50], columnMajor));
    assert.ok(Math.abs(pose.yaw - 20) < 1e-6 && Math.abs(pose.pitch + 10) < 1e-6 && Math.abs(pose.roll - 5) < 1e-6, JSON.stringify(pose));
  }
  assert.ok(Math.abs(approximateYaw({ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 10, y: 5 })) < 1e-9);
  assert.ok(approximateYaw({ x: 0, y: 0 }, { x: 20, y: 0 }, { x: 15, y: 5 }) > 20);
});

test('BlinkDetector counts blinks and ignores long eye closures', () => {
  const detector = new BlinkDetector();
  let events = 0;
  for (let frame = 0; frame < 60 * 30; frame++) {
    const timeSec = frame / 30;
    const phase = timeSec % 3;
    let ear = 0.3 + 0.01 * Math.sin(frame);
    if (timeSec > 1 && phase < 0.12) ear = 0.08;                 // blink every 3 s
    if (timeSec > 40 && timeSec < 43) ear = 0.08;                // eyes shut for 3 s
    if (detector.add(timeSec, ear)) events++;
  }
  // 20 blink slots in 60 s; the closure swallows one.
  assert.ok(events >= 18 && events <= 20, `events ${events}`);
  assert.ok(Math.abs(detector.rate() - events) < 1.5, `rate ${detector.rate()}`);
});

/** Pulse-bearing ROI measurements for a synthetic person. */
function synthesizeObservation(timeSec, { heartHz = 1.2, faceWidth = 90, seed = 0, yaw = 0 } = {}) {
  const pulse = Math.sin(2 * Math.PI * heartHz * timeSec) + 0.3 * Math.sin(4 * Math.PI * heartHz * timeSec + 0.5);
  const noise = (k) => 0.2 * Math.sin(timeSec * (37.1 + k + seed) + k);
  const region = (k) => ({
    red: 180 * (1 + 0.001 * pulse) + noise(k), green: 120 * (1 + 0.0023 * pulse) + noise(k + 1), blue: 100 * (1 + 0.0016 * pulse) + noise(k + 2),
    skinFraction: 0.8, pixelCount: 400, greyscale: false, centroidX: 100, centroidY: 100,
  });
  const rois = { forehead: region(1), rightCheek: region(5), leftCheek: region(9) };
  return {
    timeSec, faceBox: { x: 100, y: 100 + 0.5 * Math.sin(2 * Math.PI * 0.25 * timeSec), width: faceWidth, height: faceWidth * 1.2 },
    frameHeight: 1080, face: region(0), rois, pose: { yaw, pitch: 0, roll: 0 }, ear: 0.3, blendScore: null,
  };
}

test('PersonVitals reads a pulse across regions and reports which region won', () => {
  const person = new PersonVitals();
  for (let frame = 0; frame < 20 * 15; frame++) person.addObservation(synthesizeObservation(frame / 15));
  const result = person.estimate();
  assert.ok(Math.abs(result.heart.bpm - 72) < 3, `bpm ${result.heart?.bpm}`);
  assert.ok(['face', 'forehead', 'rightCheek', 'leftCheek'].includes(result.heart.region));
  assert.equal(result.quality.status, 'measuring');
  assert.deepEqual(result.quality.reasons, []);
});

test('PersonVitals refuses tiny or turned-away faces with a reason', () => {
  const tiny = new PersonVitals();
  for (let frame = 0; frame < 150; frame++) tiny.addObservation(synthesizeObservation(frame / 15, { faceWidth: 16 }));
  const tinyResult = tiny.estimate();
  assert.equal(tinyResult.heart, null);
  assert.equal(tinyResult.quality.status, 'unmeasurable');
  assert.match(tinyResult.quality.reasons[0], /too small \(16 px\)/);

  const turned = new PersonVitals();
  for (let frame = 0; frame < 150; frame++) turned.addObservation(synthesizeObservation(frame / 15, { yaw: 60 }));
  assert.match(turned.estimate().quality.reasons[0], /turned away/);
});

test('low-resolution faces never claim high confidence', () => {
  const person = new PersonVitals();
  for (let frame = 0; frame < 20 * 15; frame++) person.addObservation(synthesizeObservation(frame / 15, { faceWidth: 36 }));
  const result = person.estimate();
  assert.ok(result.heart);
  assert.notEqual(result.heart.confidence, 'high');
  assert.match(result.quality.reasons.join(), /low resolution/);
});

test('tiles cover a 1080p frame and crops stay inside it', () => {
  const tiles = tileGrid(1920, 1080);
  assert.deepEqual(tiles[0], { x: 0, y: 0, width: 1920, height: 1080 });
  for (const tile of tiles) assert.ok(tile.x + tile.width <= 1920 && tile.y + tile.height <= 1080);
  for (const [x, y] of [[0, 0], [1919, 1079], [960, 540]]) {
    assert.ok(tiles.slice(1).some((tile) => x >= tile.x && x < tile.x + tile.width && y >= tile.y && y < tile.y + tile.height));
  }
  assert.equal(tileGrid(640, 480).length, 1);
  const crop = cropAround({ x: 1900, y: 1060, width: 30, height: 30 }, 1920, 1080);
  assert.ok(crop.x + crop.width <= 1920 && crop.y + crop.height <= 1080 && crop.width === 54);
});

test('NMS merges duplicate detections from overlapping tiles', () => {
  const kept = nonMaxSuppression([
    { box: { x: 0, y: 0, width: 10, height: 10 }, score: 0.8 },
    { box: { x: 1, y: 1, width: 10, height: 10 }, score: 0.9 },
    { box: { x: 50, y: 50, width: 10, height: 10 }, score: 0.7 },
  ]);
  assert.equal(kept.length, 2);
  assert.equal(kept[0].score, 0.9);
  assert.equal(intersectionOverUnion({ x: 0, y: 0, width: 2, height: 2 }, { x: 1, y: 0, width: 2, height: 2 }), 1 / 3);
});

test('FaceTracker keeps IDs for moving people and retires those who leave', () => {
  const tracker = new FaceTracker({ makePerson: () => null });
  for (let frame = 0; frame <= 30; frame++) {
    const timeSec = frame / 10;
    const detections = [{ box: { x: 100 + frame * 4, y: 100, width: 50, height: 60 }, score: 0.9 }];
    if (timeSec < 1) detections.push({ box: { x: 600, y: 300, width: 40, height: 50 }, score: 0.8 });
    tracker.update(detections, timeSec);
  }
  assert.equal(tracker.tracks.length, 1);
  assert.equal(tracker.tracks[0].id, 1);
  assert.equal(tracker.retired.length, 1);
  assert.equal(tracker.retired[0].id, 2);
  assert.equal(tracker.nextId, 3);
});
