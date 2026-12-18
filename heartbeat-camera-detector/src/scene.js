// Scene mode: many people at a distance (security-camera style). Browser-only.
// Per frame: tiled face detection every detectEverySec → tracker → for each track, a native-resolution
// crop is landmarked (upscaled for the model) and its forehead/cheek colour measured.
import { getFaceDetector, getFaceLandmarker } from './vision.js';
import { observeFace } from './face-geometry.js';
import { FaceTracker, cropAround, nonMaxSuppression, tileGrid } from './tracker.js';

const LANDMARK_INPUT = 256;      // crops are resized to this before landmarking
const MIN_LANDMARK_FACE_PX = 36; // smaller faces use box-fraction ROIs instead of landmarks

export class ScenePipeline {
  constructor({ tileSize = 480, detectEverySec = 0.4, maxFaces = 16 } = {}) {
    Object.assign(this, { tileSize, detectEverySec, maxFaces });
    this.tracker = new FaceTracker();
    this.lastDetectSec = -Infinity;
    this.tileCanvas = document.createElement('canvas');
    this.tileContext = this.tileCanvas.getContext('2d', { willReadFrequently: true });
    this.landmarkCanvas = Object.assign(document.createElement('canvas'), { width: LANDMARK_INPUT, height: LANDMARK_INPUT });
    this.landmarkContext = this.landmarkCanvas.getContext('2d');
  }

  async init() {
    [this.detector, this.landmarker] = await Promise.all([getFaceDetector(), getFaceLandmarker('IMAGE', 1)]);
    return Boolean(this.detector);
  }

  reset() {
    this.tracker = new FaceTracker();
    this.lastDetectSec = -Infinity;
  }

  /** source: a canvas holding the full-resolution frame; context: its 2D context. */
  process(source, context, timeSec) {
    if (timeSec < this.lastDetectSec) this.reset();
    if (timeSec - this.lastDetectSec >= this.detectEverySec) {
      this.lastDetectSec = timeSec;
      this.tracker.update(this.detect(source), timeSec);
    } else {
      this.tracker.prune(timeSec);
    }
    const tracks = [...this.tracker.tracks].sort((a, b) => b.box.width - a.box.width).slice(0, this.maxFaces);
    for (const track of tracks) this.observeTrack(track, source, context, timeSec);
    return this.tracker.tracks;
  }

  detect(source) {
    const detections = [];
    for (const tile of tileGrid(source.width, source.height, { tileSize: this.tileSize })) {
      // The whole-frame pass is shrunk (big faces only); tiles run at native resolution.
      const scale = Math.min(1, 640 / Math.max(tile.width, tile.height));
      const width = Math.round(tile.width * scale), height = Math.round(tile.height * scale);
      if (this.tileCanvas.width !== width || this.tileCanvas.height !== height) Object.assign(this.tileCanvas, { width, height });
      this.tileContext.drawImage(source, tile.x, tile.y, tile.width, tile.height, 0, 0, width, height);
      for (const detection of this.detector.detect(this.tileCanvas).detections) {
        const box = detection.boundingBox;
        detections.push({
          score: detection.categories?.[0]?.score ?? 0,
          box: { x: tile.x + box.originX / scale, y: tile.y + box.originY / scale, width: box.width / scale, height: box.height / scale },
        });
      }
    }
    return nonMaxSuppression(detections, 0.35);
  }

  observeTrack(track, source, context, timeSec) {
    const crop = cropAround(track.box, source.width, source.height, 1.8);
    if (crop.width < 8 || crop.height < 8) return;
    const image = context.getImageData(crop.x, crop.y, crop.width, crop.height);
    let landmarks = null, matrix = null, blendshapes = null;
    if (this.landmarker && track.box.width >= MIN_LANDMARK_FACE_PX) {
      this.landmarkContext.drawImage(source, crop.x, crop.y, crop.width, crop.height, 0, 0, LANDMARK_INPUT, LANDMARK_INPUT);
      const result = this.landmarker.detect(this.landmarkCanvas);
      const mesh = result.faceLandmarks?.[0];
      if (mesh) {
        landmarks = mesh.map((point) => ({ x: crop.x + point.x * crop.width, y: crop.y + point.y * crop.height }));
        matrix = result.facialTransformationMatrixes?.[0] ?? null;
        blendshapes = result.faceBlendshapes?.[0] ?? null;
      }
    }
    const { observation, polygons } = observeFace({
      image, offsetX: crop.x, offsetY: crop.y, timeSec, frameHeight: source.height,
      landmarks, box: track.box, matrix, blendshapes,
    });
    if (landmarks) this.tracker.observe(track, observation.faceBox, timeSec, 0.5);
    const reason = track.person.addObservation(observation);
    track.latest = { polygons, landmarked: Boolean(landmarks), reason, timeSec };
  }
}
