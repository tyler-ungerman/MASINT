"""pulsecam-mcd: degradation benchmark on an MCD-rPPG subset (Egorov et al., ACM MM 2025).

Uses ppg_sync_npy (one contact-PPG sample per decoded frame) and meta/ frame timestamps for the true
frame rate, since the AVI headers say 24 fps for ~30 fps footage.

  pulsecam-mcd ~/data/datasets/mcd_rppg_subset --seconds 60 --scales 1,0.5,0.25,0.125 --crf none,30,40
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .evaluate import degrade, score


def true_frame_rate(meta_file: Path) -> float:
    stamps = [dt.datetime.fromisoformat(line.split(None, 1)[1].strip()).timestamp() for line in meta_file.read_text().splitlines() if line.strip()]
    return (len(stamps) - 1) / (stamps[-1] - stamps[0])


def recordings(root: Path):
    rows = {r["video"]: r for r in csv.DictReader(open(root / "db.csv"))}
    for video in sorted((root / "video").glob("*.avi")):
        row = rows[f"video/{video.name}"]
        ppg = root / "ppg_sync_npy" / f"mcd__{row['patient_id']}__{row['step']}_{row['view']}.npy"
        meta = root / row["meta"]
        if ppg.exists() and meta.exists():
            yield {"video": video, "ppg": ppg, "meta": meta, "subject": row["patient_id"], "step": row["step"], "oximeter_bpm": row["pulse"]}


def run_job(job: dict) -> dict:
    os.environ.setdefault("GLOG_minloglevel", "2")
    fps = true_frame_rate(job["meta"])
    frames = int(job["seconds"] * fps)
    ppg = np.load(job["ppg"])[:frames]
    args = SimpleNamespace(fps=job["sample_fps"], tile=job["tile"], window=12.0, step=2.0)
    with tempfile.TemporaryDirectory() as tmp:
        clip = degrade(str(job["video"]), job["scale"], job["crf"], Path(tmp), max_frames=frames)
        result = score(clip, ppg, fps, 0.0, args, frame_rate=fps)
    return {"subject": job["subject"], "step": job["step"], "scale": job["scale"], "crf": job["crf"], "oximeter_bpm": job["oximeter_bpm"], "true_fps": round(fps, 2), **result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--scales", default="1,0.5,0.25,0.125")
    parser.add_argument("--crf", default="none,30,40")
    parser.add_argument("--sample-fps", type=float, default=15)
    parser.add_argument("--tile", type=int, default=480)
    parser.add_argument("--limit", type=int, default=0, help="first N recordings only")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--out", type=Path, default=Path("out/mcd_eval.csv"))
    args = parser.parse_args(argv)

    recs = list(recordings(args.root.expanduser()))[: args.limit or None]
    jobs = [{**rec, "scale": float(scale), "crf": crf, "seconds": args.seconds, "sample_fps": args.sample_fps, "tile": args.tile}
            for rec in recs for scale in args.scales.split(",") for crf in args.crf.split(",")]
    print(f"{len(recs)} recordings × {len(jobs) // max(len(recs), 1)} conditions = {len(jobs)} runs on {args.workers} workers", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, open(args.out, "w", newline="") as handle:
        writer = None
        for future in as_completed([pool.submit(run_job, job) for job in jobs]):
            row = future.result()
            rows.append(row)
            if writer is None:
                writer = csv.DictWriter(handle, list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(f"[{len(rows)}/{len(jobs)}] {row['subject']} {row['step']:<6} scale {row['scale']:<5} crf {row['crf']:<4} "
                  f"face {row['median_face_px'] or 0:4.0f}px cov {row['coverage']:.0%} MAE {row['mae_bpm'] if row['mae_bpm'] is not None else float('nan'):5.1f}", flush=True)
    summarize(rows)


def summarize(rows: list[dict]):
    print("\nscale  crf   face_px  coverage  MAE_bpm  ≤5bpm   (pooled over recordings)")
    keys = sorted({(r["scale"], r["crf"]) for r in rows}, key=lambda k: (-k[0], k[1] != "none", k[1]))
    for scale, crf in keys:
        group = [r for r in rows if r["scale"] == scale and r["crf"] == crf]
        face = np.nanmedian([r["median_face_px"] or np.nan for r in group])
        coverage = np.mean([r["coverage"] for r in group])
        maes = [r["mae_bpm"] for r in group if r["mae_bpm"] is not None]
        within = [r["within_5_bpm"] for r in group if r["within_5_bpm"] is not None]
        print(f"{scale:<6} {crf:<5} {face:7.0f}  {coverage:8.0%}  {np.mean(maes) if maes else float('nan'):7.1f}  {np.mean(within) if within else float('nan'):5.0%}")


if __name__ == "__main__":
    main()
