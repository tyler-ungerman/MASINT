import numpy as np

from pulsecam import dsp, geometry
from pulsecam.person import Person, Tracker, nms
from pulsecam.pipeline import crop_around, tile_grid


def synthetic_rgb(seconds=20, fps=15, heart_hz=1.2, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fps)
    pulse = np.sin(2 * np.pi * heart_hz * t) + 0.3 * np.sin(4 * np.pi * heart_hz * t + 0.5)
    rgb = np.stack([180 * (1 + 0.001 * pulse), 120 * (1 + 0.0023 * pulse), 100 * (1 + 0.0016 * pulse)], axis=1)
    return t, rgb + rng.normal(0, 0.05, rgb.shape)


def test_heart_rate_recovers_synthetic_pulse():
    t, rgb = synthetic_rgb()
    result = dsp.heart_rate(t, rgb)
    assert abs(result["bpm"] - 72) < 2
    assert result["confidence"] != "low"


def test_reference_heart_rate_from_ppg():
    fs = 100
    t = np.arange(0, 12, 1 / fs)
    assert abs(dsp.reference_heart_rate(np.sin(2 * np.pi * 1.5 * t), fs) - 90) < 1


def test_measure_polygon_skin_and_greyscale():
    skin = np.full((40, 40, 3), (200, 140, 120), np.uint8)
    square = np.array([[10, 10], [30, 10], [30, 30], [10, 30]], np.float32)
    m = geometry.measure_polygon(skin, square)
    assert m["rgb"][0] == 200 and not m["greyscale"] and m["count"] > 350
    grey = geometry.measure_polygon(np.full((40, 40, 3), 90, np.uint8), square)
    assert grey["greyscale"] and grey["skin_fraction"] == 1


def test_head_pose_round_trip():
    y, p, r = np.radians([20, -10, 5])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = ry @ rx @ rz
    pose = geometry.head_pose(m)
    assert np.allclose([pose["yaw"], pose["pitch"], pose["roll"]], [20, -10, 5])


def region(rgb):
    return {"rgb": rgb, "count": 400, "skin_fraction": 0.8, "greyscale": False}


def test_person_measures_and_gates_small_faces():
    t, rgb = synthetic_rgb()
    big, tiny = Person(), Person()
    for ti, c in zip(t, rgb):
        regions = {name: region(c) for name in ("face", "forehead", "right_cheek", "left_cheek")}
        big.add(ti, (100, 100, 90, 110), 1080, regions, pose={"yaw": 0, "pitch": 0, "roll": 0})
        tiny.add(ti, (100, 100, 16, 20), 1080, regions)
    result = big.estimate()
    assert result["status"] == "measuring" and abs(result["heart"]["bpm"] - 72) < 3
    small = tiny.estimate()
    assert small["status"] == "unmeasurable" and "too small" in small["reasons"][0]


def test_tracking_helpers():
    tiles = tile_grid(1920, 1080)
    assert tiles[0] == (0, 0, 1920, 1080) and all(x + w <= 1920 and y + h <= 1080 for x, y, w, h in tiles)
    x, y, side = crop_around((1900, 1060, 30, 30), 1920, 1080)
    assert x + side <= 1920 and y + side <= 1080
    assert len(nms([((0, 0, 10, 10), 0.8), ((1, 1, 10, 10), 0.9), ((50, 50, 10, 10), 0.7)])) == 2
    tracker = Tracker()
    for frame in range(31):
        dets = [((100 + frame * 4, 100, 50, 60), 0.9)] + ([((600, 300, 40, 50), 0.8)] if frame < 10 else [])
        tracker.update(dets, frame / 10)
    assert [tr.id for tr in tracker.tracks] == [1] and [tr.id for tr in tracker.retired] == [2]
