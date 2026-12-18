// Blink detection from the eye aspect ratio (and optionally the eyeBlink blendshapes). DOM-free.
// The "open" level adapts per person, so it works across face sizes, eye shapes and camera angles.

const BASELINE_SEC = 4;          // open-eye level = 80th percentile of the last few seconds
const CLOSE_RATIO = 0.72;        // closed below 72% of the open level...
const REOPEN_RATIO = 0.85;       // ...open again above 85% (hysteresis)
const MIN_BLINK_SEC = 0.04, MAX_BLINK_SEC = 0.8;  // longer closures are eyes shut, not blinks
const MIN_RATE_SEC = 15;

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * fraction))];
}

export class BlinkDetector {
  constructor({ windowSec = 60 } = {}) {
    this.windowSec = windowSec;
    this.reset();
  }

  reset() {
    this.recent = [];       // { timeSec, ear } while eyes are open, for the baseline
    this.blinks = [];       // blink start times
    this.closedSince = null;
    this.firstSec = null;
    this.lastSec = null;
  }

  /** Adds one frame; returns { timeSec, durationSec } when a blink completes, else null. */
  add(timeSec, ear, blendScore = null) {
    if (!Number.isFinite(ear) || !Number.isFinite(timeSec)) return null;
    if (this.lastSec !== null && (timeSec <= this.lastSec || timeSec - this.lastSec > 1)) {
      const blinks = this.blinks;
      this.reset();
      this.blinks = blinks;   // keep the count across tracking gaps; rate uses observed time only
    }
    this.firstSec ??= timeSec;
    this.observedSec = (this.observedSec ?? 0) + (this.lastSec !== null ? timeSec - this.lastSec : 0);
    this.lastSec = timeSec;
    while (this.recent.length && this.recent[0].timeSec < timeSec - BASELINE_SEC) this.recent.shift();
    const baseline = this.recent.length >= 5 ? percentile(this.recent.map((sample) => sample.ear), 0.8) : null;
    const hasBlend = Number.isFinite(blendScore);

    let event = null;
    if (this.closedSince === null) {
      const closedByEar = baseline !== null && ear < CLOSE_RATIO * baseline;
      const closedByBlend = hasBlend && blendScore > 0.6;
      if (closedByEar || closedByBlend) this.closedSince = timeSec;
      else this.recent.push({ timeSec, ear });
    } else {
      const openByEar = baseline === null || ear > REOPEN_RATIO * baseline;
      const openByBlend = !hasBlend || blendScore < 0.4;
      if (openByEar && openByBlend) {
        const durationSec = timeSec - this.closedSince;
        if (durationSec >= MIN_BLINK_SEC && durationSec <= MAX_BLINK_SEC) {
          event = { timeSec: this.closedSince, durationSec };
          this.blinks.push(this.closedSince);
        }
        this.closedSince = null;
        this.recent.push({ timeSec, ear });
      }
    }
    while (this.blinks.length && this.blinks[0] < timeSec - this.windowSec) this.blinks.shift();
    return event;
  }

  get eyesClosed() { return this.closedSince !== null; }

  /** Blinks per minute over the window, or null before enough observation. */
  rate() {
    const observed = Math.min(this.observedSec ?? 0, this.windowSec);
    if (observed < MIN_RATE_SEC) return null;
    return (this.blinks.length / observed) * 60;
  }
}
