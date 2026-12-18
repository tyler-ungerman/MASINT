// Loads MediaPipe tasks-vision from vendor/ (run `npm run vendor` once). Browser-only.
// Every getter resolves to null when the library or a model is missing, so the app can fall back
// to the manual box instead of failing.
const VENDOR = new URL('../vendor/', import.meta.url).href;
const MODELS = `${VENDOR}models/`;

let visionPromise = null;
const cache = new Map();

function loadVision() {
  visionPromise ??= (async () => {
    const tasks = await import(`${VENDOR}tasks-vision/vision_bundle.mjs`);
    const fileset = await tasks.FilesetResolver.forVisionTasks(`${VENDOR}tasks-vision/wasm`);
    return { tasks, fileset };
  })();
  return visionPromise;
}

async function create(key, factory) {
  if (!cache.has(key)) {
    cache.set(key, (async () => {
      try {
        return await factory(await loadVision());
      } catch (error) {
        console.warn(`[pulsecam] ${key} unavailable:`, error);
        return null;
      }
    })());
  }
  return cache.get(key);
}

async function withDelegateFallback(build) {
  try { return await build('GPU'); } catch { return build('CPU'); }
}

/** mode: 'VIDEO' (one tracked face, temporal smoothing) or 'IMAGE' (independent crops). */
export function getFaceLandmarker(mode = 'VIDEO', numFaces = 1) {
  return create(`landmarker-${mode}-${numFaces}`, ({ tasks, fileset }) => withDelegateFallback((delegate) => tasks.FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: `${MODELS}face_landmarker.task`, delegate },
    runningMode: mode, numFaces,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.4, minFacePresenceConfidence: 0.4, minTrackingConfidence: 0.4,
  })));
}

/** Full-range BlazeFace, for faces far from the camera. Always IMAGE mode (called per tile). */
export function getFaceDetector({ fullRange = true, minDetectionConfidence = 0.45 } = {}) {
  const model = fullRange ? 'blaze_face_full_range.tflite' : 'blaze_face_short_range.tflite';
  return create(`detector-${model}-${minDetectionConfidence}`, ({ tasks, fileset }) => withDelegateFallback((delegate) => tasks.FaceDetector.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: `${MODELS}${model}`, delegate },
    runningMode: 'IMAGE', minDetectionConfidence,
  })));
}
