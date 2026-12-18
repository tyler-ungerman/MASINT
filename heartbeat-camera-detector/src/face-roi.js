// Skin-region measurement on ImageData-like objects ({ data, width, height }).
// No face model: a user-placed box, filtered by a YCbCr skin mask, that drifts to follow skin.

export function isSkinPixel(red, green, blue) {
  const luma = 0.299 * red + 0.587 * green + 0.114 * blue;
  const chromaBlue = 128 - 0.168736 * red - 0.331264 * green + 0.5 * blue;
  const chromaRed = 128 + 0.5 * red - 0.418688 * green - 0.081312 * blue;
  return luma > 40 && luma < 250 && chromaBlue >= 77 && chromaBlue <= 127 && chromaRed >= 133 && chromaRed <= 173;
}

/** Normalized region {x, y, width, height} (0..1) to integer pixel bounds clamped to the image. */
export function regionToPixels(region, imageWidth, imageHeight) {
  const left = Math.max(0, Math.floor(region.x * imageWidth));
  const top = Math.max(0, Math.floor(region.y * imageHeight));
  const right = Math.min(imageWidth, Math.ceil((region.x + region.width) * imageWidth));
  const bottom = Math.min(imageHeight, Math.ceil((region.y + region.height) * imageHeight));
  return { left, top, right, bottom };
}

/** Mean colour of skin pixels in the region, plus skin coverage and centroid (pixels). */
export function measureRegion(image, region) {
  const { left, top, right, bottom } = regionToPixels(region, image.width, image.height);
  const { data, width } = image;
  let redTotal = 0, greenTotal = 0, blueTotal = 0, skinCount = 0, columnTotal = 0, rowTotal = 0;
  const pixelCount = Math.max(0, right - left) * Math.max(0, bottom - top);
  for (let row = top; row < bottom; row++) {
    for (let column = left; column < right; column++) {
      const offset = (row * width + column) * 4;
      const red = data[offset], green = data[offset + 1], blue = data[offset + 2];
      if (!isSkinPixel(red, green, blue)) continue;
      redTotal += red; greenTotal += green; blueTotal += blue;
      columnTotal += column; rowTotal += row; skinCount++;
    }
  }
  if (!skinCount) return { red: NaN, green: NaN, blue: NaN, skinFraction: 0, centroidX: NaN, centroidY: NaN };
  return {
    red: redTotal / skinCount,
    green: greenTotal / skinCount,
    blue: blueTotal / skinCount,
    skinFraction: pixelCount ? skinCount / pixelCount : 0,
    centroidX: columnTotal / skinCount,
    centroidY: rowTotal / skinCount,
  };
}

/** Nudge the region's centre toward the skin centroid so it follows small head movements. */
export function followSkin(region, measurement, imageWidth, imageHeight, followRate = 0.12) {
  if (!(measurement.skinFraction > 0.15)) return region;
  const centerX = region.x + region.width / 2, centerY = region.y + region.height / 2;
  const nextCenterX = centerX + followRate * (measurement.centroidX / imageWidth - centerX);
  const nextCenterY = centerY + followRate * (measurement.centroidY / imageHeight - centerY);
  return {
    ...region,
    x: Math.min(Math.max(nextCenterX - region.width / 2, 0), 1 - region.width),
    y: Math.min(Math.max(nextCenterY - region.height / 2, 0), 1 - region.height),
  };
}

/** Region grown around its centre, clamped to the frame. */
export function expandRegion(region, factor) {
  const width = Math.min(1, region.width * factor), height = Math.min(1, region.height * factor);
  const x = Math.min(Math.max(region.x + region.width / 2 - width / 2, 0), 1 - width);
  const y = Math.min(Math.max(region.y + region.height / 2 - height / 2, 0), 1 - height);
  return { x, y, width, height };
}

/**
 * Eulerian-style colour magnification: returns a copy of the frame where skin inside the
 * ellipse inscribed in `region` is tinted by `pulseAmount` (about -1..1 times gain), fading
 * smoothly to nothing at the ellipse edge. Positive = more blood in the skin.
 */
export function amplifyPulse(image, region, pulseAmount) {
  const output = new ImageData(new Uint8ClampedArray(image.data), image.width, image.height);
  if (!pulseAmount) return output;
  const { left, top, right, bottom } = regionToPixels(region, image.width, image.height);
  const { data, width } = output;
  const centerX = (left + right) / 2, centerY = (top + bottom) / 2;
  const radiusX = Math.max(1, (right - left) / 2), radiusY = Math.max(1, (bottom - top) / 2);
  for (let row = top; row < bottom; row++) {
    const dy = (row - centerY) / radiusY;
    for (let column = left; column < right; column++) {
      const dx = (column - centerX) / radiusX;
      const falloff = 1 - (dx * dx + dy * dy);
      if (falloff <= 0) continue;
      const offset = (row * width + column) * 4;
      if (!isSkinPixel(data[offset], data[offset + 1], data[offset + 2])) continue;
      const strength = pulseAmount * Math.min(1, falloff * 2.5);
      data[offset] += 38 * strength; data[offset + 1] -= 22 * strength; data[offset + 2] -= 14 * strength;
    }
  }
  return output;
}
