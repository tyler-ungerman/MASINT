#!/usr/bin/env bash
# Downloads MediaPipe tasks-vision (JS + WASM) and the face models into vendor/ so the app
# runs offline and makes no CDN requests at runtime. Re-run to update; files are gitignored.
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${MEDIAPIPE_VERSION:-1.4.0}"
VENDOR="vendor"
MODELS="$VENDOR/models"
mkdir -p "$VENDOR" "$MODELS"

if [ ! -f "$VENDOR/tasks-vision/package.json" ] || ! grep -q "\"version\": \"$VERSION\"" "$VENDOR/tasks-vision/package.json"; then
  work="$(mktemp -d)"
  (cd "$work" && npm pack "@mediapipe/tasks-vision@$VERSION" --silent >/dev/null)
  rm -rf "$VENDOR/tasks-vision"
  mkdir -p "$VENDOR/tasks-vision"
  tar -xzf "$work"/mediapipe-tasks-vision-*.tgz -C "$VENDOR/tasks-vision" --strip-components=1
  rm -rf "$work"
fi

fetch() { # url destination
  [ -s "$2" ] && return 0
  curl -fL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}
fetch https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task "$MODELS/face_landmarker.task"
fetch https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range/resolve/main/blaze_face_full_range.tflite "$MODELS/blaze_face_full_range.tflite"
fetch https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite "$MODELS/blaze_face_short_range.tflite"

du -sh "$VENDOR"/tasks-vision "$MODELS"/*
