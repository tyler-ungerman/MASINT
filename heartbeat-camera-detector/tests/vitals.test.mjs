import { test } from 'node:test';
import assert from 'node:assert/strict';
import { bandpass, dominantFrequency, findPeaks, resampleUniform, rootMeanSquareSuccessiveDifferences } from '../src/signal.js';
import { measureRegion, isSkinPixel } from '../src/face-roi.js';
import { VitalsEstimator } from '../src/vitals-estimator.js';

// Deterministic pseudo-random noise so tests never flake.
function seededRandom(seed) {
  let state = seed;
  return () => ((state = (state * 1664525 + 1013904223) % 4294967296) / 4294967296) - 0.5;
}

/** Synthetic face video: pulse in skin colour, lighting flicker, breathing head bob, timing jitter. */
function synthesizeSession({ durationSec, heartHz, breathHz, frameRate = 30, seed = 7, sensorNoise = 0.4 }) {
  const random = seededRandom(seed);
  const samples = [];
  for (let frame = 0; frame < durationSec * frameRate; frame++) {
    const timeSec = frame / frameRate + random() * 0.006;
    const pulse = Math.sin(2 * Math.PI * heartHz * timeSec) + 0.3 * Math.sin(4 * Math.PI * heartHz * timeSec + 0.5);
    const lighting = 1 + 0.01 * Math.sin(2 * Math.PI * 0.27 * timeSec) + 0.002 * random();
    const pulseStrength = 0.003;
    samples.push({
      timeSec,
      red: 180 * lighting * (1 + pulseStrength * 0.33 * pulse) + sensorNoise * random(),
      green: 120 * lighting * (1 + pulseStrength * 0.77 * pulse) + sensorNoise * random(),
      blue: 100 * lighting * (1 + pulseStrength * 0.53 * pulse) + sensorNoise * random(),
      centroidY: 0.5 + 0.002 * Math.sin(2 * Math.PI * breathHz * timeSec) + 0.0004 * random(),
      skinFraction: 0.6,
    });
  }
  return samples;
}

test('resampleUniform interpolates linearly', () => {
  const output = resampleUniform([0, 1, 2], [0, 10, 20], 2);
  assert.deepEqual(Array.from(output), [0, 5, 10, 15, 20]);
});

test('dominantFrequency finds a pure tone to within 0.02 Hz', () => {
  const tone = Float64Array.from({ length: 300 }, (_, index) => Math.sin(2 * Math.PI * 1.37 * index / 30));
  const { frequencyHz, snrDb } = dominantFrequency(tone, 30, 0.7, 3.5);
  assert.ok(Math.abs(frequencyHz - 1.37) < 0.02, `got ${frequencyHz}`);
  assert.ok(snrDb > 5);
});

test('bandpass removes drift and keeps the pulse band', () => {
  const signal = Float64Array.from({ length: 600 }, (_, index) => 5 * index / 600 + Math.sin(2 * Math.PI * 1.2 * index / 30));
  const filtered = bandpass(signal, 30, 0.7, 3.5);
  const { frequencyHz } = dominantFrequency(filtered, 30, 0.1, 5);
  assert.ok(Math.abs(frequencyHz - 1.2) < 0.03);
});

test('findPeaks and RMSSD on a steady rhythm', () => {
  const signal = Float64Array.from({ length: 300 }, (_, index) => Math.sin(2 * Math.PI * index / 30));
  const peaks = findPeaks(signal, 30, 0.5);
  assert.equal(peaks.length, 10);
  const intervals = peaks.slice(1).map((peak, index) => (peak - peaks[index]) * 1000 / 30);
  assert.ok(rootMeanSquareSuccessiveDifferences(intervals) < 1);
});

test('estimator recovers heart rate and breathing from a synthetic session', () => {
  const estimator = new VitalsEstimator();
  for (const sample of synthesizeSession({ durationSec: 35, heartHz: 1.2, breathHz: 0.25 })) estimator.addSample(sample);
  const result = estimator.estimate();
  assert.ok(Math.abs(result.heart.bpm - 72) < 2, `heart ${result.heart.bpm}`);
  assert.notEqual(result.heart.confidence, 'low');
  assert.ok(Math.abs(result.breathing.breathsPerMin - 15) < 1.5, `breath ${result.breathing.breathsPerMin}`);
});

test('variability is near zero for a clean steady rhythm', () => {
  const estimator = new VitalsEstimator();
  for (const sample of synthesizeSession({ durationSec: 35, heartHz: 1.2, breathHz: 0.25, sensorNoise: 0.1 })) estimator.addSample(sample);
  const { variability } = estimator.estimate();
  assert.ok(variability && variability.rmssdMs < 35, `rmssd ${variability?.rmssdMs}`);
});

test('estimator tracks a fast heart rate and rejects frames without skin', () => {
  const estimator = new VitalsEstimator();
  assert.equal(estimator.addSample({ timeSec: 0, red: 1, green: 1, blue: 1, centroidY: 0.5, skinFraction: 0 }), false);
  for (const sample of synthesizeSession({ durationSec: 15, heartHz: 2.1, breathHz: 0.3, seed: 3 })) estimator.addSample(sample);
  assert.ok(Math.abs(estimator.estimate().heart.bpm - 126) < 3);
});

test('a gap over one second restarts the buffer', () => {
  const estimator = new VitalsEstimator();
  const sample = { red: 180, green: 120, blue: 100, centroidY: 0.5, skinFraction: 0.5 };
  estimator.addSample({ ...sample, timeSec: 0 });
  estimator.addSample({ ...sample, timeSec: 0.5 });
  estimator.addSample({ ...sample, timeSec: 3 });
  assert.equal(estimator.bufferedSeconds(), 0);
});

test('measureRegion averages only skin pixels', () => {
  const width = 4, height = 2, data = new Uint8ClampedArray(width * height * 4);
  for (let pixel = 0; pixel < width * height; pixel++) {
    const [red, green, blue] = pixel < 4 ? [200, 140, 120] : [20, 60, 200];
    data.set([red, green, blue, 255], pixel * 4);
  }
  assert.ok(isSkinPixel(200, 140, 120));
  const measurement = measureRegion({ data, width, height }, { x: 0, y: 0, width: 1, height: 1 });
  assert.equal(measurement.skinFraction, 0.5);
  assert.equal(measurement.red, 200);
  assert.equal(measurement.centroidY, 0);
});
