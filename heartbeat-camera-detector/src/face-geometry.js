// Face geometry from MediaPipe Face Landmarker output (478-point mesh) or a bare detection box.
// DOM-free: landmark arrays in, pixel polygons, skin colour, eye openness and head pose out.
import { isSkinPixel } from './face-roi.js';

// Mesh indices. "Right" means the subject's right (image left when not mirrored).
export const ROI_LANDMARKS = {
  forehead: [67, 109, 10, 338, 297, 296, 336, 9, 107, 66],
  rightCheek: [117, 118, 119, 100, 142, 203, 206, 216, 207, 187, 123, 50],
  leftCheek: [346, 347, 348, 329, 371, 423, 426, 436, 427, 411, 352, 280],
};
export const ROI_NAMES = Object.keys(ROI_LANDMARKS);
// p1..p6 for the eye aspect ratio: corners, then upper/lower lid pairs.
export const EYE_LANDMARKS = {
  right: [33, 160, 158, 133, 153, 144],
  left: [362, 385, 387, 263, 373, 380],
};

/** Normalized landmarks ({x, y} in 0..1) to pixel points. */
export function toPixels(landmarks, width, height) {
  return landmarks.map((point) => ({ x: point.x * width, y: point.y * height }));
}

/** Andrew's monotone chain; returns the hull counter-clockwise without repeating the first point. */
export function convexHull(points) {
  const sorted = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (sorted.length < 3) return sorted;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [], upper = [];
  for (const point of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], point) <= 0) lower.pop();
    lower.push(point);
  }
  for (let index = sorted.length - 1; index >= 0; index--) {
    const point = sorted[index];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], point) <= 0) upper.pop();
    upper.push(point);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/** Pixel-space polygons for each ROI from pixel-space landmarks. */
export function roiPolygons(pixelLandmarks) {
  const polygons = {};
  for (const name of ROI_NAMES) polygons[name] = convexHull(ROI_LANDMARKS[name].map((index) => pixelLandmarks[index]));
  return polygons;
}

/** Fallback ROIs for faces too small to landmark: fixed fractions of a face box {x, y, width, height} (pixels). */
export function roiPolygonsFromBox(box) {
  const rect = (fx, fy, fw, fh) => {
    const x = box.x + fx * box.width, y = box.y + fy * box.height, w = fw * box.width, h = fh * box.height;
    return [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }];
  };
  return {
    forehead: rect(0.3, 0.08, 0.4, 0.17),
    rightCheek: rect(0.15, 0.5, 0.22, 0.2),
    leftCheek: rect(0.63, 0.5, 0.22, 0.2),
  };
}

export function boundingBox(points) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const { x, y } of points) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
}

/**
 * Mean colour inside a convex pixel polygon. Uses the YCbCr skin mask unless the image is
 * effectively greyscale (IR night mode), where every pixel is used and `greyscale` is set.
 * offsetX/offsetY shift the polygon into the image's coordinates (for crops).
 */
export function measurePolygon(image, polygon, { offsetX = 0, offsetY = 0 } = {}) {
  const empty = { red: NaN, green: NaN, blue: NaN, skinFraction: 0, pixelCount: 0, greyscale: false, centroidX: NaN, centroidY: NaN };
  if (!polygon || polygon.length < 3) return empty;
  const { data, width, height } = image;
  const points = polygon.map((point) => ({ x: point.x - offsetX, y: point.y - offsetY }));
  const top = Math.max(0, Math.ceil(Math.min(...points.map((point) => point.y))));
  const bottom = Math.min(height - 1, Math.floor(Math.max(...points.map((point) => point.y))));
  const all = { red: 0, green: 0, blue: 0, count: 0, x: 0, y: 0, chroma: 0 };
  const skin = { red: 0, green: 0, blue: 0, count: 0, x: 0, y: 0 };
  for (let row = top; row <= bottom; row++) {
    const scanY = row + 0.5;
    let left = Infinity, right = -Infinity;
    for (let index = 0; index < points.length; index++) {
      const a = points[index], b = points[(index + 1) % points.length];
      if ((a.y <= scanY && b.y > scanY) || (b.y <= scanY && a.y > scanY)) {
        const x = a.x + ((scanY - a.y) / (b.y - a.y)) * (b.x - a.x);
        if (x < left) left = x; if (x > right) right = x;
      }
    }
    if (!(right > left)) continue;
    const firstColumn = Math.max(0, Math.ceil(left - 0.5)), lastColumn = Math.min(width - 1, Math.floor(right - 0.5));
    for (let column = firstColumn; column <= lastColumn; column++) {
      const offset = (row * width + column) * 4;
      const red = data[offset], green = data[offset + 1], blue = data[offset + 2];
      all.red += red; all.green += green; all.blue += blue; all.count++; all.x += column; all.y += row;
      all.chroma += Math.abs(red - green) + Math.abs(green - blue);
      if (isSkinPixel(red, green, blue)) {
        skin.red += red; skin.green += green; skin.blue += blue; skin.count++; skin.x += column; skin.y += row;
      }
    }
  }
  if (!all.count) return empty;
  const greyscale = all.chroma / all.count < 4;
  const source = greyscale ? all : skin;
  if (!source.count) return { ...empty, pixelCount: all.count };
  return {
    red: source.red / source.count,
    green: source.green / source.count,
    blue: source.blue / source.count,
    skinFraction: greyscale ? 1 : skin.count / all.count,
    pixelCount: source.count,
    greyscale,
    centroidX: source.x / source.count + offsetX,
    centroidY: source.y / source.count + offsetY,
  };
}

/** Pixel-count-weighted mean of several region measurements (the "whole face" signal). */
export function combineMeasurements(measurements) {
  let red = 0, green = 0, blue = 0, count = 0, skinWeighted = 0, x = 0, y = 0, greyscale = false;
  for (const measurement of measurements) {
    if (!(measurement?.pixelCount > 0) || !Number.isFinite(measurement.red)) continue;
    const weight = measurement.pixelCount;
    red += measurement.red * weight; green += measurement.green * weight; blue += measurement.blue * weight;
    x += measurement.centroidX * weight; y += measurement.centroidY * weight;
    skinWeighted += measurement.skinFraction * weight; count += weight;
    greyscale ||= measurement.greyscale;
  }
  if (!count) return { red: NaN, green: NaN, blue: NaN, skinFraction: 0, pixelCount: 0, greyscale: false, centroidX: NaN, centroidY: NaN };
  return { red: red / count, green: green / count, blue: blue / count, skinFraction: skinWeighted / count, pixelCount: count, greyscale, centroidX: x / count, centroidY: y / count };
}

const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** Eye aspect ratio (Soukupová & Čech 2016) of one eye from pixel landmarks: ~0.3 open, <0.15 closed. */
export function eyeAspectRatio(pixelLandmarks, indices) {
  const [p1, p2, p3, p4, p5, p6] = indices.map((index) => pixelLandmarks[index]);
  const width = distance(p1, p4);
  return width > 0 ? (distance(p2, p6) + distance(p3, p5)) / (2 * width) : NaN;
}

export function meanEyeAspectRatio(pixelLandmarks) {
  return (eyeAspectRatio(pixelLandmarks, EYE_LANDMARKS.left) + eyeAspectRatio(pixelLandmarks, EYE_LANDMARKS.right)) / 2;
}

/** Mean of the eyeBlinkLeft/eyeBlinkRight blendshape scores, or null. */
export function blinkScore(blendshapes) {
  const categories = blendshapes?.categories ?? blendshapes;
  if (!Array.isArray(categories)) return null;
  const scores = categories.filter((category) => category.categoryName === 'eyeBlinkLeft' || category.categoryName === 'eyeBlinkRight');
  return scores.length ? scores.reduce((total, category) => total + category.score, 0) / scores.length : null;
}

const DEGREES = 180 / Math.PI;

/**
 * Yaw/pitch/roll (degrees) from MediaPipe's 4x4 facial transformation matrix.
 * Decomposes R = Ry(yaw)·Rx(pitch)·Rz(roll). Storage order is inferred from the affine
 * bottom row [0, 0, 0, 1] unless columnMajor is given.
 */
export function headPoseFromMatrix(matrix, { columnMajor } = {}) {
  const data = matrix?.data ?? matrix;
  if (!data || data.length < 16) return null;
  if (columnMajor === undefined) {
    const rowMajorBottom = Math.abs(data[12]) + Math.abs(data[13]) + Math.abs(data[14]);
    const columnMajorBottom = Math.abs(data[3]) + Math.abs(data[7]) + Math.abs(data[11]);
    columnMajor = columnMajorBottom <= rowMajorBottom;
  }
  const at = (row, column) => (columnMajor ? data[column * 4 + row] : data[row * 4 + column]);
  // Remove any uniform scale by normalising the rotation columns.
  const scale = [0, 1, 2].map((column) => Math.hypot(at(0, column), at(1, column), at(2, column)) || 1);
  const r = (row, column) => at(row, column) / scale[column];
  return {
    yaw: Math.atan2(r(0, 2), r(2, 2)) * DEGREES,
    pitch: Math.asin(Math.max(-1, Math.min(1, -r(1, 2)))) * DEGREES,
    roll: Math.atan2(r(1, 0), r(1, 1)) * DEGREES,
  };
}

/**
 * Rough yaw (degrees) from 2D points when no landmarks or matrix exist (e.g. detector keypoints):
 * how far the nose sits from the eyes' midpoint, relative to half the eye spacing.
 */
export function approximateYaw(rightEye, leftEye, nose) {
  const halfSpan = distance(rightEye, leftEye) / 2;
  if (!halfSpan) return NaN;
  const offset = (nose.x - (rightEye.x + leftEye.x) / 2) / halfSpan;
  return Math.asin(Math.max(-1, Math.min(1, offset))) * DEGREES;
}

/**
 * One frame of one face → a PersonVitals observation plus the ROI polygons used (pixels).
 * landmarks: pixel-space mesh points, or null to fall back to fixed fractions of `box`.
 * image may be a crop of the frame starting at (offsetX, offsetY).
 */
export function observeFace({ image, offsetX = 0, offsetY = 0, timeSec, frameHeight, landmarks = null, box = null, matrix = null, blendshapes = null }) {
  const polygons = landmarks ? roiPolygons(landmarks) : roiPolygonsFromBox(box);
  const rois = {};
  for (const name of ROI_NAMES) rois[name] = measurePolygon(image, polygons[name], { offsetX, offsetY });
  const faceBox = landmarks ? boundingBox(landmarks) : box;
  return {
    polygons,
    observation: {
      timeSec, frameHeight, faceBox, rois,
      face: combineMeasurements(Object.values(rois)),
      pose: matrix ? headPoseFromMatrix(matrix) : null,
      ear: landmarks ? meanEyeAspectRatio(landmarks) : null,
      blendScore: blinkScore(blendshapes),
    },
  };
}
