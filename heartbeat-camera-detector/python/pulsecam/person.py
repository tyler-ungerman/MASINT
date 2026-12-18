"""Per-person rolling vitals with the same quality gates as src/person.js, plus the IoU tracker."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import os

import numpy as np

from . import dsp

MIN_FACE_PX, LOW_RES_FACE_PX, MIN_BLINK_FACE_PX = 24, 48, 60
MAX_YAW, MAX_PITCH, MAX_MOTION = 35.0, 30.0, 0.6
REGIONS = ("face", "forehead", "right_cheek", "left_cheek")
HEART_WINDOW_SEC, HISTORY_SEC = 12.0, 60.0
FUSION = os.environ.get("PULSECAM_FUSION", "average")   # average (default: +4.5 BPM MAE better on MCD subset) | max_snr


class Blinks:
    """Adaptive-threshold EAR blink counter (see src/blink.js)."""

    def __init__(self):
        self.recent: deque = deque()
        self.closed_since = None
        self.times: list[float] = []
        self.observed = 0.0
        self.last = None

    def add(self, t: float, ear: float, blend: float | None = None):
        if not np.isfinite(ear):
            return
        if self.last is not None and 0 < t - self.last <= 1:
            self.observed += t - self.last
        elif self.last is not None:
            self.recent.clear()
            self.closed_since = None
        self.last = t
        while self.recent and self.recent[0][0] < t - 4:
            self.recent.popleft()
        base = np.percentile([e for _, e in self.recent], 80) if len(self.recent) >= 5 else None
        if self.closed_since is None:
            if (base is not None and ear < 0.72 * base) or (blend is not None and blend > 0.6):
                self.closed_since = t
            else:
                self.recent.append((t, ear))
        elif (base is None or ear > 0.85 * base) and (blend is None or blend < 0.4):
            if 0.04 <= t - self.closed_since <= 0.8:
                self.times.append(self.closed_since)
            self.closed_since = None
            self.recent.append((t, ear))

    def rate(self) -> float | None:
        return len(self.times) / self.observed * 60 if self.observed >= 15 else None


@dataclass
class Person:
    samples: dict = field(default_factory=lambda: {name: deque() for name in REGIONS})
    centroid: deque = field(default_factory=deque)
    decisions: deque = field(default_factory=deque)
    blinks: Blinks = field(default_factory=Blinks)
    pose: dict | None = None
    raw_pose: dict | None = None
    face_px: float = 0.0
    greyscale: bool = False
    last_center: tuple | None = None
    recent_bpm: deque = field(default_factory=lambda: deque(maxlen=7))

    def add(self, t, box, frame_h, regions: dict, pose=None, ear=None, blend=None) -> str | None:
        x, y, w, h = box
        self.face_px = w
        self.raw_pose = pose
        if pose:
            self.pose = pose if self.pose is None else {k: self.pose[k] + 0.4 * (pose[k] - self.pose[k]) for k in pose}
        cx, cy = x + w / 2, y + h / 2
        motion = 0.0
        if self.last_center and t > self.last_center[2]:
            motion = np.hypot(cx - self.last_center[0], cy - self.last_center[1]) / max(w, 1) / (t - self.last_center[2])
        self.last_center = (cx, cy, t)
        reason = None
        if w < MIN_FACE_PX:
            reason = "face too small"
        elif pose and (abs(pose["yaw"]) > MAX_YAW or abs(pose["pitch"]) > MAX_PITCH):
            reason = "turned away"
        elif motion > MAX_MOTION:
            reason = "moving"
        if ear is not None and w >= MIN_BLINK_FACE_PX and reason != "turned away":
            self.blinks.add(t, ear, blend)
        if reason is None:
            face = regions.get("face")
            if not face or face["skin_fraction"] < 0.1:
                reason = "no skin visible"
            else:
                self.greyscale = face["greyscale"]
                for name in REGIONS:
                    m = regions.get(name)
                    if m and m["skin_fraction"] >= 0.1:
                        buf = self.samples[name]
                        if buf and t - buf[-1][0] > 1:
                            buf.clear()
                        buf.append((t, *m["rgb"]))
                        while buf and buf[0][0] < t - HISTORY_SEC:
                            buf.popleft()
                self.centroid.append((t, cy / frame_h))
                while self.centroid and self.centroid[0][0] < t - HISTORY_SEC:
                    self.centroid.popleft()
        self.decisions.append((t, reason))
        while self.decisions and self.decisions[0][0] < t - 5:
            self.decisions.popleft()
        return reason

    def estimate(self) -> dict:
        best, windows = None, []
        for name in REGIONS:
            buf = [s for s in self.samples[name] if s[0] >= (self.samples[name][-1][0] - HEART_WINDOW_SEC if self.samples[name] else 0)]
            if len(buf) < 2:
                continue
            arr = np.array(buf)
            windows.append((arr[:, 0], arr[:, 1:4]))
            if FUSION == "max_snr":
                heart = dsp.heart_rate(arr[:, 0], arr[:, 1:4], greyscale=self.greyscale)
                if heart and (best is None or heart["snr_db"] > best["snr_db"]):
                    best = {**heart, "region": name}
        if FUSION == "average":
            best = dsp.fused_heart_rate(windows, greyscale=self.greyscale)
            if best:
                best["region"] = "fused"
        reasons = [r for _, r in self.decisions if r]
        rejected = len(reasons) / len(self.decisions) if self.decisions else 0
        notes = []
        if rejected > 0.5:
            main = max(set(reasons), key=reasons.count)
            notes.append(f"{main} ({round(self.face_px)} px)" if main == "face too small" else main)
        elif self.face_px < LOW_RES_FACE_PX:
            notes.append(f"low resolution ({round(self.face_px)} px face)")
        if self.greyscale:
            notes.append("greyscale/IR: colour methods off")
        status = "unmeasurable" if rejected > 0.5 else "measuring" if best else "warming"
        if best:
            self.recent_bpm.append(best["bpm"])
            best["bpm"] = float(np.median(self.recent_bpm))
            if self.face_px < LOW_RES_FACE_PX and best["confidence"] == "high":
                best["confidence"] = "medium"
        breathing = None
        if len(self.centroid) > 2:
            c = np.array(self.centroid)
            breathing = dsp.breathing_rate(c[:, 0], c[:, 1])
        return {"heart": best, "breathing": breathing, "blinks_per_min": self.blinks.rate(), "pose": self.pose,
                "face_px": self.face_px, "status": status, "reasons": notes}


def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    union = aw * ah + bw * bh - ix * iy
    return ix * iy / union if union > 0 else 0.0


def nms(items: list[tuple], threshold: float = 0.35) -> list[tuple]:
    kept = []
    for item in sorted(items, key=lambda d: -d[1]):
        if all(iou(item[0], k[0]) < threshold for k in kept):
            kept.append(item)
    return kept


@dataclass
class Track:
    id: int
    box: tuple
    last_seen: float
    first_seen: float
    person: Person = field(default_factory=Person)
    result: dict | None = None


class Tracker:
    def __init__(self, match_iou=0.25, max_miss_sec=1.5, min_score=0.5):
        self.match_iou, self.max_miss_sec, self.min_score = match_iou, max_miss_sec, min_score
        self.tracks: list[Track] = []
        self.retired: list[Track] = []
        self.next_id = 1

    def update(self, detections: list[tuple], t: float):
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, (box, _) in enumerate(detections):
                overlap = iou(track.box, box)
                gap = np.hypot(track.box[0] + track.box[2] / 2 - box[0] - box[2] / 2, track.box[1] + track.box[3] / 2 - box[1] - box[3] / 2) / max(track.box[2], 1)
                affinity = overlap if overlap >= self.match_iou else (0.01 + (0.5 - gap) * 0.1 if gap < 0.5 else 0)
                if affinity > 0:
                    pairs.append((affinity, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs, reverse=True):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.observe(self.tracks[ti], detections[di][0], t)
        for di, (box, score) in enumerate(detections):
            if di not in used_d and score >= self.min_score:
                self.tracks.append(Track(self.next_id, tuple(box), t, t))
                self.next_id += 1
        self.prune(t)

    def observe(self, track: Track, box, t: float, smoothing: float = 0.6):
        track.box = tuple(a + smoothing * (b - a) for a, b in zip(track.box, box))
        track.last_seen = t

    def prune(self, t: float):
        keep = []
        for track in self.tracks:
            (self.retired if t - track.last_seen > self.max_miss_sec else keep).append(track)
        self.tracks = keep
