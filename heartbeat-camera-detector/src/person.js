// Everything measured about one face over time: per-region pulse estimators, blinks, head pose,
// and a quality gate that says when the footage cannot support a reading. DOM-free.
import { BlinkDetector } from './blink.js';
import { median } from './signal.js';
import { ROI_NAMES } from './face-geometry.js';
import { HEART_MIN_SEC, VitalsEstimator, classifyConfidence } from './vitals-estimator.js';

export const QUALITY_LIMITS = {
  minFacePx: 24,        // below this, too few skin pixels for any pulse
  lowResFacePx: 48,     // below this, readings are flagged low resolution
  minBlinkFacePx: 60,   // eye landmarks are unreliable on smaller faces
  maxYawDeg: 35,
  maxPitchDeg: 30,
  maxMotion: 0.6,       // face widths per second
};
const REGIONS = ['face', ...ROI_NAMES];
const SMOOTHING = 7;
const REASON_TEXT = {
  small: 'face too small', turned: 'turned away', moving: 'moving', noSkin: 'no skin visible',
};

export class PersonVitals {
  constructor({ limits = QUALITY_LIMITS } = {}) {
    this.limits = limits;
    this.estimators = Object.fromEntries(REGIONS.map((name) => [name, new VitalsEstimator()]));
    this.blink = new BlinkDetector();
    this.reset();
  }

  reset() {
    for (const estimator of Object.values(this.estimators)) estimator.reset();
    this.blink.reset();
    this.recentBpm = [];
    this.decisions = [];      // { timeSec, reason|null } for the last few seconds
    this.pose = null;
    this.faceWidthPx = 0;
    this.greyscale = false;
    this.lastCenter = null;
    this.bestRegion = 'face';
    this.firstSec = null;
    this.lastSec = null;
  }

  /**
   * observation: { timeSec, faceBox {x, y, width, height} (px), frameHeight, face (combined
   * measurement), rois { forehead, rightCheek, leftCheek } (measurements), pose {yaw, pitch, roll} | null,
   * ear | null, blendScore | null }. Returns the rejection reason, or null when the frame was used.
   */
  addObservation(observation) {
    const { timeSec, faceBox, frameHeight, pose = null } = observation;
    this.firstSec ??= timeSec;
    this.lastSec = timeSec;
    this.faceWidthPx = faceBox.width;
    if (pose) this.pose = this.pose ? smoothPose(this.pose, pose) : pose;
    this.greyscale = Boolean(observation.face?.greyscale);

    const center = { x: faceBox.x + faceBox.width / 2, y: faceBox.y + faceBox.height / 2, timeSec };
    let motion = 0;
    if (this.lastCenter && timeSec > this.lastCenter.timeSec) {
      const elapsed = timeSec - this.lastCenter.timeSec;
      motion = Math.hypot(center.x - this.lastCenter.x, center.y - this.lastCenter.y) / Math.max(faceBox.width, 1) / elapsed;
    }
    this.lastCenter = center;

    let reason = null;
    if (faceBox.width < this.limits.minFacePx) reason = 'small';
    else if (pose && (Math.abs(pose.yaw) > this.limits.maxYawDeg || Math.abs(pose.pitch) > this.limits.maxPitchDeg)) reason = 'turned';
    else if (motion > this.limits.maxMotion) reason = 'moving';

    if (Number.isFinite(observation.ear) && faceBox.width >= this.limits.minBlinkFacePx && reason !== 'turned') {
      this.blink.add(timeSec, observation.ear, observation.blendScore);
    }

    if (!reason) {
      const centroidY = center.y / frameHeight;
      const sources = { face: observation.face, ...observation.rois };
      let used = false;
      for (const name of REGIONS) {
        const measurement = sources[name];
        if (!measurement) continue;
        used = this.estimators[name].addSample({ timeSec, ...measurement, centroidY }) || used;
      }
      if (!used) reason = 'noSkin';
    }
    this.decisions.push({ timeSec, reason });
    while (this.decisions.length && this.decisions[0].timeSec < timeSec - 5) this.decisions.shift();
    return reason;
  }

  visibleSec() { return this.firstSec === null ? 0 : this.lastSec - this.firstSec; }

  /** Band-passed pulse from the region that currently reads best (for traces and magnification). */
  pulseTrace(windowSec) { return this.estimators[this.bestRegion].pulseTrace(windowSec); }

  estimate() {
    const perRegion = Object.fromEntries(REGIONS.map((name) => [name, this.estimators[name].estimate()]));
    let best = null;
    for (const name of REGIONS) {
      const heart = perRegion[name].heart;
      if (heart && (!best || heart.snrDb > best.heart.snrDb)) best = { name, ...perRegion[name] };
    }
    const face = perRegion.face;
    const result = {
      bufferedSec: face.bufferedSec, warmupSec: face.warmupSec, frameRate: face.frameRate,
      heart: null, breathing: face.breathing, variability: null, spectrum: null,
      regions: Object.fromEntries(REGIONS.map((name) => [name, perRegion[name].heart?.snrDb ?? null])),
      blink: { perMin: this.blink.rate(), count: this.blink.blinks.length, eyesClosed: this.blink.eyesClosed },
      pose: this.pose,
      quality: this.assessQuality(),
    };
    if (best) {
      this.bestRegion = best.name;
      this.recentBpm.push(best.heart.rawBpm);
      if (this.recentBpm.length > SMOOTHING) this.recentBpm.shift();
      result.heart = { ...best.heart, bpm: median(this.recentBpm), region: best.name, confidence: classifyConfidence(best.heart.snrDb) };
      if (result.quality.lowResolution && result.heart.confidence === 'high') result.heart.confidence = 'medium';
      result.spectrum = best.spectrum;
      result.variability = best.heart.confidence === 'high' ? best.variability : null;
    }
    return result;
  }

  /** status: measuring | warming | unmeasurable, with human-readable reasons. */
  assessQuality() {
    const reasons = [];
    const counts = {};
    for (const { reason } of this.decisions) if (reason) counts[reason] = (counts[reason] || 0) + 1;
    const rejectedShare = this.decisions.length ? Object.values(counts).reduce((a, b) => a + b, 0) / this.decisions.length : 0;
    if (rejectedShare > 0.5) {
      const main = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];
      reasons.push(main === 'small' ? `${REASON_TEXT.small} (${Math.round(this.faceWidthPx)} px)` : REASON_TEXT[main]);
    }
    const lowResolution = this.faceWidthPx < this.limits.lowResFacePx;
    if (lowResolution && !reasons.length) reasons.push(`low resolution (${Math.round(this.faceWidthPx)} px face)`);
    if (this.greyscale) reasons.push('greyscale/IR: colour methods off');
    const buffered = this.estimators.face.bufferedSeconds();
    let status = 'measuring';
    if (rejectedShare > 0.5) status = 'unmeasurable';
    else if (buffered < HEART_MIN_SEC) status = 'warming';
    return { status, reasons, faceWidthPx: this.faceWidthPx, lowResolution, greyscale: this.greyscale, rejectedShare };
  }
}

function smoothPose(previous, next, rate = 0.4) {
  return {
    yaw: previous.yaw + rate * (next.yaw - previous.yaw),
    pitch: previous.pitch + rate * (next.pitch - previous.pitch),
    roll: previous.roll + rate * (next.roll - previous.roll),
  };
}
