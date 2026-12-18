"""pulsecam-clips: score clips recorded with the collection dashboard (collect.html).

  heart rate  vs the reference BPM (start→end, linearly interpolated)
  blinks      vs BLINK cue display times (a detection 0–1.5 s after a cue counts as a hit)
  head pose   vs LEFT/RIGHT/UP/DOWN cues (median yaw/pitch while each pose is held)

Optional --crf / --scale re-encode first, to see how the same clip fares as security-camera footage.

  pulsecam-clips ~/data/datasets/pulsecam-clips [--only blink-cued] [--crf 30] [--scale 0.25]
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .evaluate import degrade
from .pipeline import ScenePipeline, iterate_frames

REACTION_SEC = (0.0, 1.5)


def analyse(video: str, fps: float | None):
    """Runs the pipeline; returns per-frame records for the biggest (= nearest) face, and the person."""
    pipeline = ScenePipeline()
    frames, estimates, last_estimate = [], [], -np.inf
    for t, rgb in iterate_frames(video, fps):
        tracks = pipeline.process(rgb, t)
        if not tracks:
            continue
        track = max(tracks, key=lambda tr: tr.box[2])
        person = track.person
        frames.append({"t": t, "track": track.id, "pose": person.raw_pose, "blinks": len(person.blinks.times)})
        if t - last_estimate >= 2 and t >= 12:
            last_estimate = t
            estimates.append({"t": t, "track": track.id, **person.estimate()})
    subject = max(pipeline.tracker.tracks + pipeline.tracker.retired, key=lambda tr: tr.last_seen - tr.first_seen)
    return frames, estimates, subject


def score_heart(meta, estimates):
    ref = meta["reference"]
    if not ref.get("startBpm"):
        return None
    start, end = ref["startBpm"], ref.get("endBpm") or ref["startBpm"]
    duration = meta["durationSec"]
    errors, shown = [], []
    for e in estimates:
        if e["heart"] and e["status"] == "measuring":
            truth = start + (end - start) * min(e["t"] / duration, 1)
            errors.append(abs(e["heart"]["bpm"] - truth))
            shown.append(round(e["heart"]["bpm"]))
    errors = np.array(errors)
    return {
        "reference": f"{start}→{end} ({ref['device']})", "readings": len(errors), "of": len(estimates),
        "mae_bpm": round(float(errors.mean()), 1) if len(errors) else None,
        "within_5": f"{(errors <= 5).mean():.0%}" if len(errors) else None,
        "estimates_bpm": shown,
    }


def score_blinks(meta, subject):
    cues = [c["shownAtSec"] if c.get("shownAtSec") is not None else c["t"] for c in meta["cues"] if c["type"] == "blink"]
    if not cues:
        return None
    detected = sorted(subject.person.blinks.times)
    used, hits, delays = set(), 0, []
    for cue in cues:
        match = next((i for i, t in enumerate(detected) if i not in used and REACTION_SEC[0] <= t - cue <= REACTION_SEC[1]), None)
        if match is not None:
            used.add(match)
            hits += 1
            delays.append(detected[match] - cue)
    return {
        "cues": len(cues), "detected": len(detected), "cue_recall": f"{hits / len(cues):.0%}",
        "median_delay_s": round(float(np.median(delays)), 2) if delays else None,
        "uncued_detections": len(detected) - len(used),
        "blinks_per_min": round(subject.person.blinks.rate() or 0, 1),
    }


def score_pose(meta, frames):
    cues = [c for c in meta["cues"] if c["type"] == "pose"]
    if not cues:
        return None
    rows = []
    for index, cue in enumerate(cues):
        start = (cue.get("shownAtSec") or cue["t"]) + 1.0          # allow 1 s to turn
        end = (cues[index + 1].get("shownAtSec") or cues[index + 1]["t"]) if index + 1 < len(cues) else meta["durationSec"]
        poses = [f["pose"] for f in frames if start <= f["t"] < end and f["pose"]]
        if poses:
            rows.append({"cue": cue["direction"], "yaw": float(np.median([p["yaw"] for p in poses])), "pitch": float(np.median([p["pitch"] for p in poses])), "roll": float(np.median([p["roll"] for p in poses]))})
    by = lambda d, k: [r[k] for r in rows if r["cue"] == d]
    mean = lambda v: float(np.mean(v)) if v else float("nan")
    centre_yaw, centre_pitch = mean(by("center", "yaw")), mean(by("center", "pitch"))
    left, right = mean(by("left", "yaw")) - centre_yaw, mean(by("right", "yaw")) - centre_yaw
    up, down = mean(by("up", "pitch")) - centre_pitch, mean(by("down", "pitch")) - centre_pitch
    return {
        "segments": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
        "yaw_left_vs_centre": round(left, 1), "yaw_right_vs_centre": round(right, 1),
        "pitch_up_vs_centre": round(up, 1), "pitch_down_vs_centre": round(down, 1),
        "left_right_opposite": bool(np.sign(left) == -np.sign(right) and min(abs(left), abs(right)) > 10),
        "up_down_opposite": bool(np.sign(up) == -np.sign(down) and min(abs(up), abs(down)) > 8),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--only", help="protocol id or clip id prefix")
    parser.add_argument("--fps", type=float, default=None, help="analysis rate (default: every frame; blinks need ≥15)")
    parser.add_argument("--crf", default="none")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("out/clips_eval.json"))
    args = parser.parse_args(argv)
    os.environ.setdefault("GLOG_minloglevel", "2")

    results = []
    for folder in sorted(p for p in args.root.expanduser().iterdir() if (p / "meta.json").exists()):
        meta = json.loads((folder / "meta.json").read_text())
        if args.only and not (meta["protocol"].startswith(args.only) or meta["id"].startswith(args.only)):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            video = degrade(str(folder / meta["file"]), args.scale, args.crf, Path(tmp))
            frames, estimates, subject = analyse(video, args.fps)
        face_px = float(np.median([e["face_px"] for e in estimates])) if estimates else None
        result = {"id": meta["id"], "protocol": meta["protocol"], "scale": args.scale, "crf": args.crf,
                  "face_px": round(face_px) if face_px else None, "tracks": subject.id,
                  "heart": score_heart(meta, estimates), "blinks": score_blinks(meta, subject), "pose": score_pose(meta, frames)}
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if v is not None}, indent=1, default=str), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
