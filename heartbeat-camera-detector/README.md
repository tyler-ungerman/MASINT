# Pulsecam

Measures heart rate from an ordinary camera using remote photoplethysmography (rPPG), then shows it by
magnifying the pulse back onto the video, so faces visibly flush with each beat (Eulerian-style colour magnification).

Two views:

- **One face, close up** (webcam/selfie): MediaPipe Face Landmarker finds the forehead and both cheeks, and also gives blink rate and head pose.
- **Scene, many people** (security-camera style): tiled full-range face detection and a tracker give each person an ID and their own vitals. A person whose face is too small, turned away or moving is labelled with the reason instead of being given a guessed number.

Everything runs locally. No frames leave the device.

## Run

```bash
npm run vendor       # once: downloads MediaPipe tasks-vision + face models into vendor/ (~40 MB, gitignored)
npm start            # local server → http://localhost:8000 (app) and /collect.html (clip-collection dashboard)
npm test             # DSP, geometry, blink, pose, quality-gate and tracker unit tests (Node 20+)
```

Without `vendor/` the selfie view falls back to the original manual box, and the scene view is unavailable.

### Batch (Python)

For long recordings, use the same pipeline without a browser:

```bash
cd python && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/pulsecam-batch footage.mp4 --out out/ --fps 15 --tile 480 --annotate   # readings.csv, summary.json, annotated.mp4
.venv/bin/pulsecam-eval clip.avi --ppg ppg.npy --ppg-fs 100 --scales 1,0.5,0.25,0.125 --crf none,28,35,42
.venv/bin/pulsecam-mcd ~/data/datasets/mcd_rppg_subset          # MCD-rPPG degradation sweep
.venv/bin/pulsecam-clips ~/data/datasets/pulsecam-clips --crf 30  # score dashboard clips (HR, cued blinks, cued pose)
.venv/bin/python -m pytest tests
```

Dashboard clips are saved to `$DATA_ROOT/datasets/pulsecam-clips/<id>/` (`clip.webm` + `meta.json` with camera settings, reference BPM, cue times and consent), outside the repo.

`pulsecam-eval` re-encodes a clip that has a synchronized contact PPG/ECG at lower resolution and higher
compression, to measure where readings break down on security-camera-like footage.

## What it estimates

| Signal | Method | Reliability |
|---|---|---|
| Heart rate | Forehead, left and right cheek, and their pixel-weighted union, each through POS (Wang et al. 2017) and green-channel extraction; best by spectral SNR → band-pass 0.7–3.5 Hz → FFT peak | Good when still, in steady light, with a face 48+ px across |
| Breathing rate | Vertical face motion → band-pass 0.1–0.6 Hz → FFT peak | Experimental |
| HRV (RMSSD) | Peak-to-peak beat intervals, shown only at high confidence | Experimental; noise inflates it |
| Blink rate | Eye aspect ratio from the mesh with an adaptive per-person threshold, cross-checked with the `eyeBlink` blendshapes | Faces 60+ px across |
| Head pose | Yaw/pitch/roll decomposed from the landmarker's facial transformation matrix | Good; frames beyond 35° yaw or 30° pitch are left out of the pulse |

## Security-camera footage: what to expect

| Factor | Effect |
|---|---|
| Face < 24 px | Not measured ("face too small") |
| Face 24–48 px | Measured but flagged low resolution; never shown as high confidence |
| Face < 36 px | No landmarks; regions are fixed fractions of the detector box |
| Heavy H.264/H.265 | Strips the chroma the POS method relies on; the green method usually wins |
| IR / night (greyscale) | Skin mask off, colour methods off; brightness only |
| 10–15 fps | Fine for heart rate; HRV unreliable |

Scene clips are stepped frame by frame (Sample 10/15/30 fps) rather than played, so busy frames are never dropped.
The **Small faces** setting controls the detection tile size: smaller tiles find smaller faces but run slower.

## Results so far (2026-12-18)

**MCD-rPPG subset**: 24 recordings from 12 subjects, before and after exercise, 640×480 front camera, first 60 s of each, scored against the contact PPG (`pulsecam-mcd`). Values are mean absolute error / share of readings within 5 BPM:

| Face width | Source quality | H.264 CRF 30 | CRF 40 |
|---|---|---|---|
| ~91 px | **13.2 BPM / 59%** | 28.2 / 11% | 33.2 / 7% |
| ~46 px | 13.6 / 56% | 28.0 / 11% | 47.0 / 4% |
| ~25 px | 17.1 / 56% (69% coverage) | 29.0 / 6% | 29.1 / 7% |
| ~12 px | refused (face too small) | refused | refused |

Averaging the spectra of all regions and methods beat picking the best region by SNR (17.7 → 13.2 BPM MAE at source quality), so it is now the Python default.

**Dashboard clips** (one person, MacBook camera, 1080p, about 8 Mbps VP9, `pulsecam-clips`). Each row is a single clip, so treat these as spot checks:

| Test | Source (~340 px face) | ~88 px | ~43 px | ~33 px |
|---|---|---|---|---|
| Heart rate vs counted reference (66→64) | 3.8 BPM, 79% within 5 | 4.4 (CRF 30: 8.0) | 2.5 (CRF 30: 4.2) | 8.6, 20% within 5 |
| Cued blinks found (13 cues) | 13/13, 0 extra | 13/13 (CRF 30: 11, CRF 40: 6) | off by design (< 60 px) | off |
| Head pose, cued L/R/U/D | all signs correct, ±27–63° yaw, ±34–46° pitch | correct (incl. CRF 40) | correct | no landmarks (< 36 px) |

Sign convention: turning to the subject's left gives positive yaw; looking up gives negative pitch.
Open question: the heavily compressed MCD footage loses the pulse, while the one clean resting clip survived re-compression. More dashboard clips (after exercise, across the room, several people) are needed to tell whether the difference is the source quality or the subject.

## Layout

- `src/signal.js`: pure DSP (resampling, zero-phase band-pass, FFT, POS, peaks, RMSSD)
- `src/vitals-estimator.js`: rolling buffer → estimates and traces
- `src/face-geometry.js`: landmark ROIs, polygon skin measurement, eye aspect ratio, head pose
- `src/blink.js`: adaptive blink detector
- `src/person.js`: per-person estimators per region plus the quality gate
- `src/tracker.js`: tiling, NMS, IoU tracker
- `src/vision.js`, `src/scene.js`: MediaPipe loading, scene pipeline (browser)
- `src/face-roi.js`, `src/hud.js`, `src/app.js`: manual box, magnification, drawing, UI
- `python/pulsecam/`: Python port (`dsp`, `geometry`, `person`, `pipeline`, `cli`, `evaluate`)

Not a medical device. Detecting and measuring people in footage raises consent and privacy questions. Use it on footage you are entitled to analyse.
