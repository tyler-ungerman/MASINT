# Pulsecam

Measures heart rate from an ordinary camera using remote photoplethysmography (rPPG), then shows it by
magnifying the pulse back onto the video, so your face visibly flushes with each beat (Eulerian-style colour magnification).

Runs fully in the browser. No dependencies, no build step, and no frames ever leave the device.

## Run

```bash
npm start            # python3 -m http.server 8000
# open http://localhost:8000  (camera access needs localhost or https)
npm test             # DSP + estimator unit tests (Node 20+)
```

## What it estimates

| Signal | Method | Reliability |
|---|---|---|
| Heart rate | Skin-pixel RGB means → POS (Wang et al. 2017) and green-channel extractors, best by spectral SNR → band-pass 0.7–3.5 Hz → FFT peak | Good when still, in steady light |
| Breathing rate | Vertical skin-centroid motion → band-pass 0.1–0.6 Hz → FFT peak | Experimental |
| HRV (RMSSD) | Peak-to-peak beat intervals from a narrow band around HR, shown only at high confidence | Experimental; noise inflates it |

## Layout

- `src/signal.js`: pure DSP (resampling, zero-phase band-pass, FFT, POS, peaks, RMSSD)
- `src/face-roi.js`: skin mask, region measurement and tracking, pulse magnification
- `src/vitals-estimator.js`: rolling buffer → estimates and traces (DOM-free, unit-tested)
- `src/hud.js`: mirror and chart drawing
- `src/app.js`: camera/clip sources, frame loop, interaction

## Limitations / next steps

- No face landmarks yet: the region is a user-placed box filtered by a YCbCr skin mask. Adding MediaPipe Face Landmarker would give forehead/cheek ROIs, blink rate and head pose.
- Video compression removes much of the chroma signal; recorded clips read worse than live camera.
- Not a medical device.
