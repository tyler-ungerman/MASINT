"""pulsecam-eval: how far can footage degrade before rPPG fails?

Re-encodes one clip with a synchronized contact PPG/ECG at several downscales and H.264 CRF levels
(simulating distant, heavily compressed security cameras), runs the scene pipeline on each, and
scores heart rate against the reference over the same sliding windows.

  pulsecam-eval clip.avi --ppg ppg.npy --ppg-fs 100 --scales 1,0.5,0.25,0.125 --crf none,28,35,42
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import dsp
from .pipeline import ScenePipeline, iterate_frames


def load_signal(path: str, column: str | None = None) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p).astype(float).ravel()
    if p.suffix == ".json":
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            key = column or next(k for k, v in data.items() if isinstance(v, list) and len(v) > 100)
            data = data[key]
        return np.asarray(data, dtype=float).ravel()
    rows = np.genfromtxt(p, delimiter=",", names=True if column else None)
    return np.asarray(rows[column] if column else rows, dtype=float).ravel()


def degrade(src: str, scale: float, crf: str, workdir: Path, max_frames: int | None = None) -> str:
    if scale == 1 and crf == "none" and not max_frames:
        return src
    out = workdir / f"{Path(src).stem}_s{scale}_crf{crf}.mp4"
    limit = ["-frames:v", str(max_frames)] if max_frames else []
    codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", crf] if crf != "none" else ["-c:v", "libx264", "-qp", "0", "-preset", "ultrafast"]
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-vf", f"scale=trunc(iw*{scale}/2)*2:-2", "-an", *limit, *codec, str(out)], check=True)
    return str(out)


def score(video: str, ppg: np.ndarray, fs: float, offset: float, args, frame_rate: float | None = None) -> dict:
    """frame_rate: if given, ppg has one sample per decoded frame and time = frame index / frame_rate
    (for datasets whose container timestamps are wrong, e.g. MCD-rPPG)."""
    pipeline = ScenePipeline(tile=args.tile)
    errors, windows, measured, face_px, last = [], 0, 0, [], -np.inf
    frames = iterate_frames(video, args.fps, frame_rate=frame_rate)
    for t, rgb in frames:
        tracks = pipeline.process(rgb, t)
        if t - last < args.step or t < args.window:
            continue
        last = t
        start, end = int((t - args.window + offset) * fs), int((t + offset) * fs)
        if start < 0 or end > len(ppg):
            continue
        windows += 1
        reference = dsp.reference_heart_rate(ppg[start:end], fs)
        if not tracks:
            continue
        subject = max(tracks, key=lambda tr: tr.box[2])   # datasets have one subject: take the biggest face
        result = subject.person.estimate()
        face_px.append(result["face_px"])
        if result["heart"] and result["status"] == "measuring":
            measured += 1
            errors.append(abs(result["heart"]["bpm"] - reference))
    errors = np.array(errors)
    return {
        "windows": windows, "coverage": measured / windows if windows else 0.0,
        "mae_bpm": float(errors.mean()) if len(errors) else None,
        "within_5_bpm": float((errors <= 5).mean()) if len(errors) else None,
        "median_face_px": float(np.median(face_px)) if face_px else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--ppg", required=True, help=".npy, .json or .csv reference signal")
    parser.add_argument("--ppg-column", help="key/column inside json/csv")
    parser.add_argument("--ppg-fs", type=float, required=True)
    parser.add_argument("--ppg-offset", type=float, default=0.0, help="reference time (s) at video t=0")
    parser.add_argument("--scales", default="1,0.5,0.25,0.125")
    parser.add_argument("--crf", default="none,28,35,42", help="'none' = lossless re-encode")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--tile", type=int, default=480)
    parser.add_argument("--window", type=float, default=12)
    parser.add_argument("--step", type=float, default=2)
    parser.add_argument("--out", default="out/eval.csv")
    args = parser.parse_args(argv)

    ppg = load_signal(args.ppg, args.ppg_column)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for scale in (float(s) for s in args.scales.split(",")):
            for crf in args.crf.split(","):
                result = score(degrade(args.video, scale, crf, Path(tmp)), ppg, args.ppg_fs, args.ppg_offset, args)
                rows.append({"video": Path(args.video).name, "scale": scale, "crf": crf, **result})
                fmt = lambda v, spec: format(v, spec) if v is not None else "  n/a"
                print(f"scale {scale:<6} crf {crf:<5} face {fmt(result['median_face_px'], '5.0f')} px · coverage {result['coverage']:.0%} · "
                      f"MAE {fmt(result['mae_bpm'], '5.1f')} BPM · ≤5 BPM {fmt(result['within_5_bpm'], '.0%')}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)
    print(f"appended {len(rows)} rows → {out}")


if __name__ == "__main__":
    main()
