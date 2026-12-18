"""pulsecam-batch: per-person heart rate, breathing, blinks and head pose from a video file.

Writes <out>/readings.csv (one row per person per estimate) and <out>/summary.json, plus an
annotated MP4 with --annotate.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .pipeline import ScenePipeline, iterate_frames

COLUMNS = ["time_s", "track_id", "status", "heart_bpm", "snr_db", "confidence", "method", "region",
           "breaths_per_min", "blinks_per_min", "yaw_deg", "pitch_deg", "roll_deg", "face_px", "reasons"]
TONES = {"measuring": (132, 220, 61), "warming": (102, 209, 255), "unmeasurable": (173, 164, 154)}


def row(t, track) -> dict:
    r = track.result
    heart, pose = r["heart"] or {}, r["pose"] or {}
    fmt = lambda v, d=1: "" if v is None else round(float(v), d)
    return {"time_s": round(t, 2), "track_id": track.id, "status": r["status"], "heart_bpm": fmt(heart.get("bpm")),
            "snr_db": fmt(heart.get("snr_db"), 2), "confidence": heart.get("confidence", ""), "method": heart.get("method", ""),
            "region": heart.get("region", ""), "breaths_per_min": fmt((r["breathing"] or {}).get("breaths_per_min")),
            "blinks_per_min": fmt(r["blinks_per_min"]), "yaw_deg": fmt(pose.get("yaw")), "pitch_deg": fmt(pose.get("pitch")),
            "roll_deg": fmt(pose.get("roll")), "face_px": round(r["face_px"]), "reasons": "; ".join(r["reasons"])}


def annotate(bgr, tracks):
    for track in tracks:
        x, y, w, h = (int(v) for v in track.box)
        r = track.result or {"status": "warming", "heart": None, "reasons": []}
        tone = TONES[r["status"]]
        cv2.rectangle(bgr, (x, y), (x + w, y + h), tone, 2)
        label = f"#{track.id}"
        if r["heart"] and r["status"] == "measuring":
            label += f" {round(r['heart']['bpm'])} BPM"
        for i, text in enumerate([label] + r["reasons"][:1]):
            cv2.putText(bgr, text, (x, max(14, y - 6 - 16 * (len(r["reasons"][:1]) - i))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, tone, 1, cv2.LINE_AA)
    return bgr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--out", default="out")
    parser.add_argument("--fps", type=float, default=15, help="analysis sample rate (default 15)")
    parser.add_argument("--tile", type=int, default=480, help="detection tile size; smaller finds smaller faces (default 480)")
    parser.add_argument("--max-width", type=int, default=1920, help="downscale wider frames to this")
    parser.add_argument("--annotate", action="store_true", help="also write annotated.mp4")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipeline = ScenePipeline(tile=args.tile)
    writer = None
    last_estimate, started, frames = -np.inf, time.time(), 0
    with open(out / "readings.csv", "w", newline="") as handle:
        table = csv.DictWriter(handle, COLUMNS)
        table.writeheader()
        for t, rgb in iterate_frames(args.video, args.fps):
            if rgb.shape[1] > args.max_width:
                scale = args.max_width / rgb.shape[1]
                rgb = cv2.resize(rgb, (args.max_width, round(rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            tracks = pipeline.process(rgb, t)
            frames += 1
            if t - last_estimate >= 1.0:
                last_estimate = t
                for track in tracks:
                    track.result = track.person.estimate()
                    table.writerow(row(t, track))
                print(f"\r{t:7.1f} s · {len(tracks)} faces · {frames / (time.time() - started):.1f} frames/s", end="", file=sys.stderr)
            if args.annotate:
                bgr = annotate(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), tracks)
                if writer is None:
                    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (bgr.shape[1], bgr.shape[0]))
                writer.write(bgr)
    if writer:
        writer.release()
    print(file=sys.stderr)

    people = []
    for track in pipeline.tracker.retired + pipeline.tracker.tracks:
        result = track.person.estimate()
        people.append({"track_id": track.id, "first_s": round(track.first_seen, 2), "last_s": round(track.last_seen, 2), **{
            k: v for k, v in result.items() if k in ("status", "reasons", "face_px", "blinks_per_min")},
            "heart": result["heart"], "breathing": result["breathing"], "pose": result["pose"]})
    (out / "summary.json").write_text(json.dumps({"video": args.video, "people": people}, indent=2, default=float))
    measured = sum(1 for p in people if p["heart"] and p["status"] == "measuring")
    print(f"{len(people)} people tracked, {measured} with a heart-rate reading → {out}/readings.csv, {out}/summary.json")


if __name__ == "__main__":
    main()
