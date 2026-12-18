// Pure signal-processing helpers for remote photoplethysmography (rPPG).
// DOM-free so every function can be unit-tested in Node.

export function mean(values) {
  if (!values.length) return 0;
  let total = 0;
  for (const value of values) total += value;
  return total / values.length;
}

export function standardDeviation(values) {
  if (!values.length) return 0;
  const average = mean(values);
  let total = 0;
  for (const value of values) total += (value - average) ** 2;
  return Math.sqrt(total / values.length);
}

export function median(values) {
  if (!values.length) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

/** Linear-interpolate irregularly timed samples onto a uniform grid. */
export function resampleUniform(timesSec, values, sampleRate) {
  const count = timesSec.length;
  if (count < 2) return new Float64Array(0);
  const startSec = timesSec[0];
  const outputLength = Math.floor((timesSec[count - 1] - startSec) * sampleRate) + 1;
  const output = new Float64Array(outputLength);
  let left = 0;
  for (let index = 0; index < outputLength; index++) {
    const timeSec = startSec + index / sampleRate;
    while (left < count - 2 && timesSec[left + 1] < timeSec) left++;
    const span = timesSec[left + 1] - timesSec[left];
    const fraction = span > 0 ? Math.min(Math.max((timeSec - timesSec[left]) / span, 0), 1) : 0;
    output[index] = values[left] + (values[left + 1] - values[left]) * fraction;
  }
  return output;
}

function biquadCoefficients(type, cutoffHz, sampleRate) {
  const omega = (2 * Math.PI * cutoffHz) / sampleRate;
  const cosOmega = Math.cos(omega);
  const alpha = Math.sin(omega) / (2 * Math.SQRT1_2);
  const isLowpass = type === 'lowpass';
  const b0 = isLowpass ? (1 - cosOmega) / 2 : (1 + cosOmega) / 2;
  const b1 = isLowpass ? 1 - cosOmega : -(1 + cosOmega);
  const a0 = 1 + alpha;
  return { b0: b0 / a0, b1: b1 / a0, b2: b0 / a0, a1: (-2 * cosOmega) / a0, a2: (1 - alpha) / a0 };
}

function applyBiquad(input, coefficients) {
  const { b0, b1, b2, a1, a2 } = coefficients;
  const output = new Float64Array(input.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let index = 0; index < input.length; index++) {
    const x0 = input[index];
    const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    output[index] = y0;
    x2 = x1; x1 = x0; y2 = y1; y1 = y0;
  }
  return output;
}

/** Zero-phase 4th-order Butterworth-style band-pass (biquads run forward then backward). */
export function bandpass(signal, sampleRate, lowHz, highHz) {
  if (signal.length < 4) return Float64Array.from(signal);
  // Odd-reflection padding (as in scipy's filtfilt) keeps the ends free of start-up transients.
  const padLength = Math.min(signal.length - 1, Math.round((1.5 * sampleRate) / lowHz));
  const length = signal.length;
  let filtered = new Float64Array(length + 2 * padLength);
  for (let index = 0; index < padLength; index++) {
    filtered[index] = 2 * signal[0] - signal[padLength - index];
    filtered[length + padLength + index] = 2 * signal[length - 1] - signal[length - 2 - index];
  }
  filtered.set(signal, padLength);
  const average = mean(filtered);
  for (let index = 0; index < filtered.length; index++) filtered[index] -= average;
  const stages = [biquadCoefficients('highpass', lowHz, sampleRate), biquadCoefficients('lowpass', highHz, sampleRate)];
  for (let pass = 0; pass < 2; pass++) {
    for (const stage of stages) filtered = applyBiquad(filtered, stage);
    filtered.reverse();
  }
  return filtered.slice(padLength, padLength + length);
}

function nextPowerOfTwo(value) {
  let power = 1;
  while (power < value) power <<= 1;
  return power;
}

/** In-place iterative radix-2 FFT. Arrays must have a power-of-two length. */
export function fftInPlace(real, imaginary) {
  const size = real.length;
  for (let index = 1, swapIndex = 0; index < size; index++) {
    let bit = size >> 1;
    for (; swapIndex & bit; bit >>= 1) swapIndex ^= bit;
    swapIndex ^= bit;
    if (index < swapIndex) {
      [real[index], real[swapIndex]] = [real[swapIndex], real[index]];
      [imaginary[index], imaginary[swapIndex]] = [imaginary[swapIndex], imaginary[index]];
    }
  }
  for (let length = 2; length <= size; length <<= 1) {
    const angle = (-2 * Math.PI) / length;
    const stepReal = Math.cos(angle), stepImaginary = Math.sin(angle);
    for (let blockStart = 0; blockStart < size; blockStart += length) {
      let twiddleReal = 1, twiddleImaginary = 0;
      for (let offset = 0; offset < length / 2; offset++) {
        const even = blockStart + offset, odd = even + length / 2;
        const productReal = real[odd] * twiddleReal - imaginary[odd] * twiddleImaginary;
        const productImaginary = real[odd] * twiddleImaginary + imaginary[odd] * twiddleReal;
        real[odd] = real[even] - productReal;
        imaginary[odd] = imaginary[even] - productImaginary;
        real[even] += productReal;
        imaginary[even] += productImaginary;
        const nextReal = twiddleReal * stepReal - twiddleImaginary * stepImaginary;
        twiddleImaginary = twiddleReal * stepImaginary + twiddleImaginary * stepReal;
        twiddleReal = nextReal;
      }
    }
  }
}

/**
 * Strongest frequency in [minHz, maxHz] with sub-bin (parabolic) refinement.
 * snrDb compares power near the peak (and its 2nd harmonic) with the rest of the band.
 */
export function dominantFrequency(signal, sampleRate, minHz, maxHz, { fftSize = 4096, peakHalfWidthHz = 0.15 } = {}) {
  const size = Math.max(fftSize, nextPowerOfTwo(signal.length));
  const real = new Float64Array(size), imaginary = new Float64Array(size);
  const average = mean(signal);
  for (let index = 0; index < signal.length; index++) {
    const hann = 0.5 - 0.5 * Math.cos((2 * Math.PI * index) / Math.max(signal.length - 1, 1));
    real[index] = (signal[index] - average) * hann;
  }
  fftInPlace(real, imaginary);
  const binHz = sampleRate / size;
  const firstBin = Math.max(1, Math.ceil(minHz / binHz));
  const lastBin = Math.min(size / 2 - 1, Math.floor(maxHz / binHz));
  const power = new Float64Array(lastBin - firstBin + 1);
  let peakOffset = 0;
  for (let bin = firstBin; bin <= lastBin; bin++) {
    const offset = bin - firstBin;
    power[offset] = real[bin] ** 2 + imaginary[bin] ** 2;
    if (power[offset] > power[peakOffset]) peakOffset = offset;
  }
  let refinement = 0;
  if (peakOffset > 0 && peakOffset < power.length - 1) {
    const before = power[peakOffset - 1], peak = power[peakOffset], after = power[peakOffset + 1];
    const curvature = before - 2 * peak + after;
    if (curvature !== 0) refinement = Math.max(-0.5, Math.min(0.5, (0.5 * (before - after)) / curvature));
  }
  const frequencyHz = (firstBin + peakOffset + refinement) * binHz;

  let signalPower = 0, noisePower = 0;
  for (let offset = 0; offset < power.length; offset++) {
    const binFrequency = (firstBin + offset) * binHz;
    const nearPeak = Math.abs(binFrequency - frequencyHz) <= peakHalfWidthHz
      || Math.abs(binFrequency - 2 * frequencyHz) <= peakHalfWidthHz;
    if (nearPeak) signalPower += power[offset]; else noisePower += power[offset];
  }
  const snrDb = 10 * Math.log10((signalPower + 1e-12) / (noisePower + 1e-12));
  const maxPower = power[peakOffset] || 1;
  return {
    frequencyHz,
    snrDb,
    spectrum: { startHz: firstBin * binHz, binHz, power: Float64Array.from(power, (value) => value / maxPower) },
  };
}

/** Plane-Orthogonal-to-Skin pulse extraction (Wang et al., 2017) with overlap-add. */
export function posPulse(red, green, blue, sampleRate, windowSec = 1.6) {
  const length = red.length;
  const windowLength = Math.ceil(windowSec * sampleRate);
  const pulse = new Float64Array(length);
  if (length < windowLength) return pulse;
  const projectionOne = new Float64Array(windowLength), projectionTwo = new Float64Array(windowLength);
  for (let start = 0; start <= length - windowLength; start++) {
    let redMean = 0, greenMean = 0, blueMean = 0;
    for (let offset = 0; offset < windowLength; offset++) {
      redMean += red[start + offset]; greenMean += green[start + offset]; blueMean += blue[start + offset];
    }
    redMean /= windowLength; greenMean /= windowLength; blueMean /= windowLength;
    if (redMean <= 0 || greenMean <= 0 || blueMean <= 0) continue;
    for (let offset = 0; offset < windowLength; offset++) {
      const normalizedRed = red[start + offset] / redMean;
      const normalizedGreen = green[start + offset] / greenMean;
      const normalizedBlue = blue[start + offset] / blueMean;
      projectionOne[offset] = normalizedGreen - normalizedBlue;
      projectionTwo[offset] = normalizedGreen + normalizedBlue - 2 * normalizedRed;
    }
    const alpha = standardDeviation(projectionOne) / (standardDeviation(projectionTwo) || 1e-9);
    let combinedMean = 0;
    for (let offset = 0; offset < windowLength; offset++) combinedMean += projectionOne[offset] + alpha * projectionTwo[offset];
    combinedMean /= windowLength;
    for (let offset = 0; offset < windowLength; offset++) {
      pulse[start + offset] += projectionOne[offset] + alpha * projectionTwo[offset] - combinedMean;
    }
  }
  return pulse;
}

/** Local maxima above zero, at least minIntervalSec apart, as fractional sample indices. */
export function findPeaks(signal, sampleRate, minIntervalSec) {
  const minGap = Math.max(1, Math.round(minIntervalSec * sampleRate));
  const peakIndices = [];
  for (let index = 1; index < signal.length - 1; index++) {
    if (!(signal[index] > signal[index - 1] && signal[index] >= signal[index + 1] && signal[index] > 0)) continue;
    const previous = peakIndices[peakIndices.length - 1];
    if (previous !== undefined && index - previous < minGap) {
      if (signal[index] > signal[previous]) peakIndices[peakIndices.length - 1] = index;
    } else {
      peakIndices.push(index);
    }
  }
  return peakIndices.map((index) => {
    const before = signal[index - 1], peak = signal[index], after = signal[index + 1];
    const curvature = before - 2 * peak + after;
    return index + (curvature !== 0 ? (0.5 * (before - after)) / curvature : 0);
  });
}

/** Root mean square of successive differences between beat intervals (ms). */
export function rootMeanSquareSuccessiveDifferences(intervalsMs) {
  if (intervalsMs.length < 2) return null;
  let total = 0;
  for (let index = 1; index < intervalsMs.length; index++) total += (intervalsMs[index] - intervalsMs[index - 1]) ** 2;
  return Math.sqrt(total / (intervalsMs.length - 1));
}
