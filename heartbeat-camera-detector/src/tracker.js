// Multi-face tracking for scene footage: tiled detection helpers and a greedy IoU tracker that
// gives each person a stable ID and their own PersonVitals. DOM-free. Boxes are pixels {x, y, width, height}.
import { PersonVitals } from './person.js';

export function intersectionOverUnion(a, b) {
  const left = Math.max(a.x, b.x), top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width), bottom = Math.min(a.y + a.height, b.y + b.height);
  const overlap = Math.max(0, right - left) * Math.max(0, bottom - top);
  const union = a.width * a.height + b.width * b.height - overlap;
  return union > 0 ? overlap / union : 0;
}

/** Keeps the highest-scoring box among overlapping ones. items: [{ box, score, ... }]. */
export function nonMaxSuppression(items, threshold = 0.4) {
  const kept = [];
  for (const item of [...items].sort((a, b) => b.score - a.score)) {
    if (kept.every((other) => intersectionOverUnion(item.box, other.box) < threshold)) kept.push(item);
  }
  return kept;
}

/**
 * Overlapping square tiles covering the frame, so small faces stay big enough for a detector
 * that resizes its input to 128–192 px. Always includes one whole-frame pass for large faces.
 */
export function tileGrid(width, height, { tileSize = 640, overlap = 0.25 } = {}) {
  const tiles = [{ x: 0, y: 0, width, height }];
  if (Math.max(width, height) <= tileSize * 1.25) return tiles;
  const step = Math.round(tileSize * (1 - overlap));
  const starts = (length) => {
    if (length <= tileSize) return [0];
    const positions = [];
    for (let start = 0; start + tileSize < length; start += step) positions.push(start);
    positions.push(length - tileSize);
    return positions;
  };
  const size = Math.min(tileSize, width, height);
  for (const y of starts(height)) for (const x of starts(width)) tiles.push({ x, y, width: Math.min(size, width), height: Math.min(size, height) });
  return tiles;
}

/** Square crop around a box, grown by `factor` and clamped to the frame (integer pixels). */
export function cropAround(box, frameWidth, frameHeight, factor = 1.8) {
  const side = Math.min(Math.max(box.width, box.height) * factor, frameWidth, frameHeight);
  const centerX = box.x + box.width / 2, centerY = box.y + box.height / 2;
  const x = Math.round(Math.min(Math.max(centerX - side / 2, 0), frameWidth - side));
  const y = Math.round(Math.min(Math.max(centerY - side / 2, 0), frameHeight - side));
  return { x, y, width: Math.round(side), height: Math.round(side) };
}

export class FaceTracker {
  constructor({ matchIou = 0.25, maxMissSec = 1.5, minScore = 0.5, makePerson = () => new PersonVitals() } = {}) {
    Object.assign(this, { matchIou, maxMissSec, minScore, makePerson });
    this.tracks = [];
    this.retired = [];
    this.nextId = 1;
  }

  /**
   * Associates detections [{ box, score }] with existing tracks. Unmatched detections start
   * tracks; tracks unseen for maxMissSec retire. Returns the active tracks.
   */
  update(detections, timeSec) {
    const pairs = [];
    this.tracks.forEach((track, trackIndex) => detections.forEach((detection, detectionIndex) => {
      const overlap = intersectionOverUnion(track.box, detection.box);
      const centerGap = Math.hypot(
        track.box.x + track.box.width / 2 - (detection.box.x + detection.box.width / 2),
        track.box.y + track.box.height / 2 - (detection.box.y + detection.box.height / 2),
      ) / Math.max(track.box.width, 1);
      // Fast movers can lose overlap between detection passes; a near centre still counts.
      const affinity = overlap >= this.matchIou ? overlap : centerGap < 0.5 ? 0.01 + (0.5 - centerGap) * 0.1 : 0;
      if (affinity > 0) pairs.push({ affinity, trackIndex, detectionIndex });
    }));
    pairs.sort((a, b) => b.affinity - a.affinity);
    const usedTracks = new Set(), usedDetections = new Set();
    for (const { trackIndex, detectionIndex } of pairs) {
      if (usedTracks.has(trackIndex) || usedDetections.has(detectionIndex)) continue;
      usedTracks.add(trackIndex); usedDetections.add(detectionIndex);
      this.observe(this.tracks[trackIndex], detections[detectionIndex].box, timeSec);
    }
    detections.forEach((detection, index) => {
      if (usedDetections.has(index) || detection.score < this.minScore) return;
      this.tracks.push({ id: this.nextId++, box: { ...detection.box }, firstSec: timeSec, lastSeenSec: timeSec, hits: 1, person: this.makePerson(), latest: null });
    });
    this.prune(timeSec);
    return this.tracks;
  }

  /** Refines a track's box from a fresher source (e.g. landmarks) between detection passes. */
  observe(track, box, timeSec, smoothing = 0.6) {
    const blend = (from, to) => from + smoothing * (to - from);
    track.box = { x: blend(track.box.x, box.x), y: blend(track.box.y, box.y), width: blend(track.box.width, box.width), height: blend(track.box.height, box.height) };
    track.lastSeenSec = timeSec;
    track.hits++;
  }

  prune(timeSec) {
    const keep = [];
    for (const track of this.tracks) (timeSec - track.lastSeenSec > this.maxMissSec || timeSec < track.lastSeenSec ? this.retired : keep).push(track);
    this.tracks = keep;
  }

  allTracks() { return [...this.retired, ...this.tracks]; }
}
