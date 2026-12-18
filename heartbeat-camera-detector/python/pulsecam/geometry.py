"""Face geometry: ROI polygons, skin measurement, eye aspect ratio, head pose. Mirrors src/face-geometry.js."""
from __future__ import annotations

import cv2
import numpy as np

ROI_LANDMARKS = {
    "forehead": [67, 109, 10, 338, 297, 296, 336, 9, 107, 66],
    "right_cheek": [117, 118, 119, 100, 142, 203, 206, 216, 207, 187, 123, 50],
    "left_cheek": [346, 347, 348, 329, 371, 423, 426, 436, 427, 411, 352, 280],
}
EYE_LANDMARKS = {"right": [33, 160, 158, 133, 153, 144], "left": [362, 385, 387, 263, 373, 380]}


def roi_polygons(landmarks_px: np.ndarray) -> dict[str, np.ndarray]:
    return {name: cv2.convexHull(landmarks_px[idx].astype(np.float32)).reshape(-1, 2) for name, idx in ROI_LANDMARKS.items()}


def roi_polygons_from_box(x: float, y: float, w: float, h: float) -> dict[str, np.ndarray]:
    def rect(fx, fy, fw, fh):
        x0, y0 = x + fx * w, y + fy * h
        return np.array([[x0, y0], [x0 + fw * w, y0], [x0 + fw * w, y0 + fh * h], [x0, y0 + fh * h]], dtype=np.float32)
    return {"forehead": rect(0.3, 0.08, 0.4, 0.17), "right_cheek": rect(0.15, 0.5, 0.22, 0.2), "left_cheek": rect(0.63, 0.5, 0.22, 0.2)}


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., k].astype(np.float32) for k in range(3))
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (luma > 40) & (luma < 250) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)


def measure_polygon(rgb: np.ndarray, polygon: np.ndarray) -> dict | None:
    """Mean RGB of skin inside polygon (all pixels if the frame is greyscale/IR)."""
    h, w = rgb.shape[:2]
    x0, y0 = np.floor(polygon.min(axis=0)).astype(int).clip(0, [w - 1, h - 1])
    x1, y1 = np.ceil(polygon.max(axis=0)).astype(int).clip(0, [w - 1, h - 1])
    if x1 <= x0 or y1 <= y0:
        return None
    crop = rgb[y0 : y1 + 1, x0 : x1 + 1]
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon - [x0, y0]).astype(np.int32), 1)
    inside = mask.astype(bool)
    pixels = crop[inside].astype(np.float32)
    if not len(pixels):
        return None
    greyscale = float(np.mean(np.abs(pixels[:, 0] - pixels[:, 1]) + np.abs(pixels[:, 1] - pixels[:, 2]))) < 4
    chosen = pixels if greyscale else crop[inside & skin_mask(crop)].astype(np.float32)
    if not len(chosen):
        return None
    return {"rgb": chosen.mean(axis=0), "count": len(chosen), "skin_fraction": 1.0 if greyscale else len(chosen) / len(pixels), "greyscale": greyscale}


def combine(measurements: list[dict | None]) -> dict | None:
    valid = [m for m in measurements if m]
    if not valid:
        return None
    weights = np.array([m["count"] for m in valid], dtype=float)
    return {
        "rgb": np.average([m["rgb"] for m in valid], axis=0, weights=weights),
        "count": int(weights.sum()),
        "skin_fraction": float(np.average([m["skin_fraction"] for m in valid], weights=weights)),
        "greyscale": any(m["greyscale"] for m in valid),
    }


def eye_aspect_ratio(landmarks_px: np.ndarray) -> float:
    def one(idx):
        p = landmarks_px[idx]
        width = np.linalg.norm(p[0] - p[3])
        return (np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * width) if width else np.nan
    return float((one(EYE_LANDMARKS["left"]) + one(EYE_LANDMARKS["right"])) / 2)


def head_pose(matrix: np.ndarray) -> dict:
    """Yaw/pitch/roll (degrees) from a 4x4 transform, R = Ry(yaw)·Rx(pitch)·Rz(roll)."""
    r = np.asarray(matrix, dtype=float)[:3, :3]
    r = r / (np.linalg.norm(r, axis=0) + 1e-12)
    return {
        "yaw": float(np.degrees(np.arctan2(r[0, 2], r[2, 2]))),
        "pitch": float(np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1)))),
        "roll": float(np.degrees(np.arctan2(r[1, 0], r[1, 1]))),
    }
