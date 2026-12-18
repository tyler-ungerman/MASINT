// Rolling estimator: raw per-frame skin colour samples in, vital-sign estimates out. DOM-free.
import {
  bandpass, dominantFrequency, findPeaks, median, posPulse, resampleUniform, rootMeanSquareSuccessiveDifferences,
} from './signal.js';

export const ANALYSIS_RATE_HZ = 30;
export const HEART_BAND_HZ = [0.7, 3.5];   // 42–210 BPM
export const BREATH_BAND_HZ = [0.1, 0.6];  // 6–36 breaths/min

const HEART_WINDOW_SEC = 12;
export const HEART_MIN_SEC = 6;
const BREATH_WINDOW_SEC = 32, BREATH_MIN_SEC = 16;
const VARIABILITY_WINDOW_SEC = 30, VARIABILITY_MIN_SEC = 20;
const MAX_GAP_SEC = 1;
const MIN_SKIN_FRACTION = 0.1;
const SMOOTHING_ESTIMATES = 7;

export function classifyConfidence(snrDb) {
  if (snrDb >= 2) return 'high';
  if (snrDb >= -2) return 'medium';
  return 'low';
}

/** Value of a uniform trace ({ startSec, sampleRate, values }) at an absolute time. */
export function traceValueAt(trace, timeSec) {
  if (!trace || !trace.values.length) return 0;
  const position = (timeSec - trace.startSec) * trace.sampleRate;
  const lastIndex = trace.values.length - 1;
  if (position <= 0) return trace.values[0];
  if (position >= lastIndex) return trace.values[lastIndex];
  const index = Math.floor(position), fraction = position - index;
  return trace.values[index] * (1 - fraction) + trace.values[index + 1] * fraction;
}

/** Robust amplitude for normalising a trace to roughly -1..1. */
export function traceScale(trace) {
  if (!trace || !trace.values.length) return 1;
  const settled = trace.values.length > 4 * trace.sampleRate ? trace.values.slice(trace.sampleRate * 2) : trace.values;
  const magnitudes = Array.from(settled, Math.abs).sort((a, b) => a - b);
  return magnitudes[Math.floor(magnitudes.length * 0.95)] || 1;
}

export class VitalsEstimator {
  constructor({ historySec = 60 } = {}) {
    this.historySec = historySec;
    this.reset();
  }

  reset() {
    this.samples = [];
    this.recentHeartBpm = [];
    this.preferredMethod = 'pos';
  }

  /** sample: { timeSec, red, green, blue, centroidY, skinFraction }. Returns false if rejected. */
  addSample(sample) {
    const usable = sample.skinFraction >= MIN_SKIN_FRACTION
      && [sample.red, sample.green, sample.blue, sample.centroidY, sample.timeSec].every(Number.isFinite);
    if (!usable) return false;
    const last = this.samples[this.samples.length - 1];
    if (last && sample.timeSec === last.timeSec) return false;
    if (last && (sample.timeSec < last.timeSec || sample.timeSec - last.timeSec > MAX_GAP_SEC)) this.reset();
    this.samples.push(sample);
    const oldestAllowed = sample.timeSec - this.historySec;
    while (this.samples.length && this.samples[0].timeSec < oldestAllowed) this.samples.shift();
    return true;
  }

  bufferedSeconds() {
    if (this.samples.length < 2) return 0;
    return this.samples[this.samples.length - 1].timeSec - this.samples[0].timeSec;
  }

  measuredFrameRate() {
    const recent = this.windowSamples(5);
    if (recent.length < 2) return 0;
    return (recent.length - 1) / (recent[recent.length - 1].timeSec - recent[0].timeSec);
  }

  windowSamples(windowSec) {
    if (!this.samples.length) return [];
    const cutoff = this.samples[this.samples.length - 1].timeSec - windowSec;
    let first = this.samples.length - 1;
    while (first > 0 && this.samples[first - 1].timeSec >= cutoff) first--;
    return this.samples.slice(first);
  }

  uniformChannel(samples, key) {
    return resampleUniform(samples.map((sample) => sample.timeSec), samples.map((sample) => sample[key]), ANALYSIS_RATE_HZ);
  }

  /**
   * Band-passed pulse over the last windowSec, or null. Uses the extraction method that won
   * the last spectral comparison ('pos' or 'green'), with its sign aligned so that positive
   * means more blood in the skin (blood absorbs green light, so green falls).
   */
  pulseTrace(windowSec = HEART_WINDOW_SEC, method = this.preferredMethod) {
    const samples = this.windowSamples(windowSec);
    if (samples.length < 2 || samples[samples.length - 1].timeSec - samples[0].timeSec < 3) return null;
    const red = this.uniformChannel(samples, 'red'), green = this.uniformChannel(samples, 'green');
    const blue = this.uniformChannel(samples, 'blue');
    const greenMean = green.reduce((total, value) => total + value, 0) / green.length || 1;
    const bloodFromGreen = bandpass(Float64Array.from(green, (value) => 1 - value / greenMean), ANALYSIS_RATE_HZ, ...HEART_BAND_HZ);
    let values = bloodFromGreen;
    if (method === 'pos') {
      values = bandpass(posPulse(red, green, blue, ANALYSIS_RATE_HZ), ANALYSIS_RATE_HZ, ...HEART_BAND_HZ);
      let agreement = 0;
      for (let index = 0; index < values.length; index++) agreement += values[index] * bloodFromGreen[index];
      if (agreement < 0) for (let index = 0; index < values.length; index++) values[index] = -values[index];
    }
    return { startSec: samples[0].timeSec, sampleRate: ANALYSIS_RATE_HZ, values, method };
  }

  /** Band-passed vertical skin-centroid motion (breathing proxy), or null. */
  breathTrace(windowSec = BREATH_WINDOW_SEC) {
    const samples = this.windowSamples(windowSec);
    if (samples.length < 2 || samples[samples.length - 1].timeSec - samples[0].timeSec < 10) return null;
    const motion = this.uniformChannel(samples, 'centroidY');
    return { startSec: samples[0].timeSec, sampleRate: ANALYSIS_RATE_HZ, values: bandpass(motion, ANALYSIS_RATE_HZ, ...BREATH_BAND_HZ) };
  }

  estimate() {
    const bufferedSec = this.bufferedSeconds();
    const result = {
      bufferedSec, warmupSec: HEART_MIN_SEC, frameRate: this.measuredFrameRate(),
      heart: null, breathing: null, variability: null, spectrum: null,
    };
    if (bufferedSec < HEART_MIN_SEC) return result;

    // Compare extractors on the same window; compression often hides the chroma the POS method relies on.
    const candidates = ['pos', 'green'].map((method) => {
      const trace = this.pulseTrace(HEART_WINDOW_SEC, method);
      return { method, peak: dominantFrequency(trace.values, ANALYSIS_RATE_HZ, ...HEART_BAND_HZ) };
    });
    const best = candidates[0].peak.snrDb >= candidates[1].peak.snrDb ? candidates[0] : candidates[1];
    this.preferredMethod = best.method;
    const heartPeak = best.peak;
    this.recentHeartBpm.push(heartPeak.frequencyHz * 60);
    if (this.recentHeartBpm.length > SMOOTHING_ESTIMATES) this.recentHeartBpm.shift();
    const bpm = median(this.recentHeartBpm);
    result.heart = { bpm, rawBpm: heartPeak.frequencyHz * 60, snrDb: heartPeak.snrDb, confidence: classifyConfidence(heartPeak.snrDb), method: best.method };
    result.spectrum = { ...heartPeak.spectrum, peakHz: heartPeak.frequencyHz };

    if (bufferedSec >= BREATH_MIN_SEC) {
      const breath = this.breathTrace(BREATH_WINDOW_SEC);
      const breathPeak = dominantFrequency(breath.values, ANALYSIS_RATE_HZ, ...BREATH_BAND_HZ, { peakHalfWidthHz: 0.05 });
      result.breathing = { breathsPerMin: breathPeak.frequencyHz * 60, snrDb: breathPeak.snrDb };
    }

    if (bufferedSec >= VARIABILITY_MIN_SEC && result.heart.confidence === 'high') {
      result.variability = this.estimateVariability(bpm / 60);
    }
    return result;
  }

  /** Beat-to-beat variability (RMSSD) from peaks of a narrow band around the heart rate. */
  estimateVariability(heartHz) {
    const pulse = this.pulseTrace(VARIABILITY_WINDOW_SEC);
    const narrow = bandpass(pulse.values, ANALYSIS_RATE_HZ, Math.max(0.6, heartHz - 0.5), heartHz + 0.5);
    const peaks = findPeaks(narrow, ANALYSIS_RATE_HZ, 0.65 / heartHz);
    const intervalsMs = [];
    for (let index = 1; index < peaks.length; index++) intervalsMs.push(((peaks[index] - peaks[index - 1]) * 1000) / ANALYSIS_RATE_HZ);
    const typical = median(intervalsMs);
    const plausible = intervalsMs.filter((interval) => Math.abs(interval - typical) < 0.25 * typical);
    if (plausible.length < 10) return null;
    return { rmssdMs: rootMeanSquareSuccessiveDifferences(plausible), beats: plausible.length + 1 };
  }
}
