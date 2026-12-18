"""Scene pipeline: tiled full-range face detection → tracker → per-crop landmarks → Person vitals."""
from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from . import geometry
from .person import Tracker, nms

MODELS = Path(__file__).resolve().parents[2] / "vendor" / "models"
LANDMARK_INPUT, MIN_LANDMARK_FACE_PX = 256, 36


def tile_grid(width: int, height: int, tile: int = 480, overlap: float = 0.25):
    tiles = [(0, 0, width, height)]
    if max(width, height) <= tile * 1.25:
        return tiles
    step = int(tile * (1 - overlap))

    def starts(length):
        if length <= tile:
            return [0]
        return list(range(0, length - tile, step)) + [length - tile]

    size = min(tile, width, height)
    return tiles + [(x, y, size, size) for y in starts(height) for x in starts(width)]


def crop_around(box, width, height, factor=1.8):
    x, y, w, h = box
    side = min(max(w, h) * factor, width, height)
    cx, cy = x + w / 2, y + h / 2
    x0 = int(round(min(max(cx - side / 2, 0), width - side)))
    y0 = int(round(min(max(cy - side / 2, 0), height - side)))
    return x0, y0, int(round(side))


class ScenePipeline:
    def __init__(self, tile: int = 480, detect_every_sec: float = 0.4, max_faces: int = 16, models: Path = MODELS):
        if not (models / "face_landmarker.task").exists():
            raise FileNotFoundError(f"models missing in {models}; run scripts/fetch-vendor.sh")
        self.detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(models / "blaze_face_full_range.tflite")),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.45))
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(models / "face_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.4, min_face_presence_confidence=0.4))
        self.tile, self.detect_every_sec, self.max_faces = tile, detect_every_sec, max_faces
        self.tracker = Tracker()
        self.last_detect = -np.inf

    def detect(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        found = []
        for x, y, tw, th in tile_grid(w, h, self.tile):
            scale = min(1.0, 640 / max(tw, th))
            patch = np.ascontiguousarray(rgb[y : y + th, x : x + tw])
            if scale < 1:
                patch = cv2.resize(patch, (round(tw * scale), round(th * scale)), interpolation=cv2.INTER_AREA)
            result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=patch))
            for d in result.detections:
                b = d.bounding_box
                found.append(((x + b.origin_x / scale, y + b.origin_y / scale, b.width / scale, b.height / scale), d.categories[0].score))
        return nms(found)

    def process(self, rgb: np.ndarray, t: float):
        h, w = rgb.shape[:2]
        if t - self.last_detect >= self.detect_every_sec:
            self.last_detect = t
            self.tracker.update(self.detect(rgb), t)
        else:
            self.tracker.prune(t)
        for track in sorted(self.tracker.tracks, key=lambda tr: -tr.box[2])[: self.max_faces]:
            self.observe(track, rgb, t, w, h)
        return self.tracker.tracks

    def observe(self, track, rgb, t, w, h):
        x0, y0, side = crop_around(track.box, w, h)
        if side < 8:
            return
        landmarks = matrix = blend = None
        if track.box[2] >= MIN_LANDMARK_FACE_PX:
            crop = cv2.resize(np.ascontiguousarray(rgb[y0 : y0 + side, x0 : x0 + side]), (LANDMARK_INPUT, LANDMARK_INPUT), interpolation=cv2.INTER_LINEAR)
            result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            if result.face_landmarks:
                landmarks = np.array([[x0 + p.x * side, y0 + p.y * side] for p in result.face_landmarks[0]])
                matrix = result.facial_transformation_matrixes[0] if result.facial_transformation_matrixes else None
                if result.face_blendshapes:
                    scores = [c.score for c in result.face_blendshapes[0] if c.category_name in ("eyeBlinkLeft", "eyeBlinkRight")]
                    blend = float(np.mean(scores)) if scores else None
        if landmarks is not None:
            polygons = geometry.roi_polygons(landmarks)
            lo, hi = landmarks.min(axis=0), landmarks.max(axis=0)
            box = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
            self.tracker.observe(track, box, t, 0.5)
        else:
            polygons = geometry.roi_polygons_from_box(*track.box)
            box = track.box
        regions = {name: geometry.measure_polygon(rgb, poly) for name, poly in polygons.items()}
        regions["face"] = geometry.combine(list(regions.values()))
        track.person.add(t, box, h, regions,
                         pose=geometry.head_pose(matrix) if matrix is not None else None,
                         ear=geometry.eye_aspect_ratio(landmarks) if landmarks is not None else None, blend=blend)
        track.polygons = polygons


def iterate_frames(path: str, sample_fps: float | None = None, frame_rate: float | None = None):
    """Yields (time_sec, rgb). Time comes from container timestamps, or frame index / frame_rate
    when the container's timing is unreliable. Subsamples to sample_fps if given."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    next_t, index = 0.0, -1
    try:
        while True:
            ok = capture.grab()
            if not ok:
                break
            index += 1
            t = index / frame_rate if frame_rate else capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if sample_fps and t + 1e-6 < next_t:
                continue
            ok, bgr = capture.retrieve()
            if not ok:
                continue
            next_t = t + 1.0 / sample_fps if sample_fps else 0
            yield t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
