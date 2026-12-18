"""Find key presses in audio alone: a frame classifier for press / release / nothing.

Frames are 10 ms windows every 5 ms. Each band is measured against its own noise floor over the
previous 3 s (never the future), so the same numbers come out offline and live. A small dilated
1-D CNN sees +-220 ms around each frame, which is what lets it tell a release from a press.
Needs PyTorch (the 'cnn' extra).
"""

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import percentile_filter

from .audio_features import mel_filterbank

SAMPLE_RATE_HZ = 48_000
FEATURE_VERSION = 1
HOP = 240            # 5 ms
WINDOW = 480         # 10 ms
FFT_SIZE = 512
BAND_COUNT = 32
FLOOR_FRAMES = 600   # 3 s
FLOOR_PERCENTILE = 20
CONTEXT_FRAMES = 44  # the network looks this far each side (220 ms)
MIN_GAP_FRAMES = 6   # two presses cannot be closer than 30 ms
NOTHING, PRESS, RELEASE = 0, 1, 2


def log_mel_frames(audio: np.ndarray) -> np.ndarray:
    """Log-mel energy of every whole frame in `audio`, shape (frames, BAND_COUNT)."""
    frame_count = max(0, 1 + (len(audio) - WINDOW) // HOP)
    starts = np.arange(frame_count) * HOP
    filters = mel_filterbank(SAMPLE_RATE_HZ, FFT_SIZE, BAND_COUNT, min_hz=200.0, max_hz=20_000.0)
    window = np.hanning(WINDOW).astype(np.float32)
    log_mel = np.empty((frame_count, BAND_COUNT), np.float32)
    for first in range(0, frame_count, 4096):  # chunked to bound memory
        chunk = audio[starts[first:first + 4096, None] + np.arange(WINDOW)] * window
        power = np.abs(rfft(chunk, FFT_SIZE, axis=1)) ** 2
        log_mel[first:first + 4096] = np.log10(power @ filters.T + 1e-10)
    return log_mel


def frame_features(audio: np.ndarray) -> np.ndarray:
    """Log-mel energy above the trailing noise floor, shape (frames, BAND_COUNT)."""
    log_mel = log_mel_frames(audio)
    if not len(log_mel):
        return log_mel
    floor = percentile_filter(log_mel, FLOOR_PERCENTILE, size=(FLOOR_FRAMES, 1),
                              origin=(FLOOR_FRAMES // 2 - 1, 0), mode="nearest")
    return log_mel - floor


class FeatureStream:
    """`frame_features` computed chunk by chunk: the same values, without redoing old frames."""

    def __init__(self, keep_frames: int = 800):
        self.keep_frames = keep_frames
        self.features = np.zeros((0, BAND_COUNT), np.float32)
        self.first_frame = 0                      # absolute frame number of features[0]
        self._audio = np.zeros(0, np.float32)     # samples not yet covered by a frame
        self._recent: np.ndarray | None = None    # log-mel rows the next noise floor needs

    def push(self, chunk: np.ndarray) -> None:
        self._audio = np.concatenate([self._audio, chunk.astype(np.float32)])
        new = log_mel_frames(self._audio)
        if not len(new):
            return
        self._audio = self._audio[len(new) * HOP:]
        if self._recent is None:
            self._recent = np.repeat(new[:1], FLOOR_FRAMES - 1, axis=0)
        combined = np.concatenate([self._recent, new])
        rank = FLOOR_FRAMES * FLOOR_PERCENTILE // 100
        windows = np.lib.stride_tricks.sliding_window_view(combined, FLOOR_FRAMES, axis=0)
        floor = np.concatenate([np.partition(windows[first:first + 256], rank, axis=2)[:, :, rank]
                                for first in range(0, len(new), 256)])
        self._recent = combined[-(FLOOR_FRAMES - 1):]
        self.features = np.concatenate([self.features, new - floor])
        excess = len(self.features) - self.keep_frames
        if excess > 0:
            self.features = self.features[excess:]
            self.first_frame += excess


def sample_to_frame(sample: float) -> int:
    return int(round((sample - WINDOW / 2) / HOP))


def frame_to_sample(frame: int) -> int:
    return int(frame * HOP + WINDOW // 2)


def frame_targets(frame_count: int, press_samples, release_samples) -> np.ndarray:
    targets = np.zeros(frame_count, np.int64)
    for label, samples in ((RELEASE, release_samples), (PRESS, press_samples)):  # press wins a clash
        for sample in samples:
            frame = sample_to_frame(sample)
            targets[max(0, frame - 1):max(0, frame + 2)] = label
    return targets


def build_network():
    import torch.nn as nn

    layers, channels = [], BAND_COUNT
    for dilation in (1, 1, 2, 2, 4, 4, 8):
        layers += [nn.Conv1d(channels, 64, 5, padding=2 * dilation, dilation=dilation),
                   nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2)]
        channels = 64
    layers.append(nn.Conv1d(channels, 3, 1))
    return nn.Sequential(*layers)


def train_network(features: list[np.ndarray], targets: list[np.ndarray], steps: int = 2500,
                  crop: int = 400, batch: int = 32, seed: int = 0):
    """Train on random crops of whole sessions, with random per-band offsets standing in for new setups."""
    import torch

    torch.manual_seed(seed)
    generator = np.random.default_rng(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    network = build_network().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=3e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=8e-3, total_steps=steps)
    lengths = np.array([max(len(item) - crop, 1) for item in features], dtype=float)
    network.train()
    for _ in range(steps):
        inputs = np.zeros((batch, crop, BAND_COUNT), np.float32)
        wanted = np.zeros((batch, crop), np.int64)
        for row in range(batch):
            session = generator.choice(len(features), p=lengths / lengths.sum())
            start = generator.integers(0, max(1, len(features[session]) - crop))
            piece = features[session][start:start + crop]
            inputs[row, :len(piece)] = piece + generator.normal(0, 0.15, BAND_COUNT) + generator.normal(0, 0.2)
            wanted[row, :len(piece)] = targets[session][start:start + crop]
        optimizer.zero_grad()
        logits = network(torch.from_numpy(inputs).to(device).transpose(1, 2))
        loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(wanted).to(device))
        loss.backward()
        optimizer.step()
        scheduler.step()
    return network.cpu().eval()  # inference is small enough for the CPU


def frame_probabilities(network, features: np.ndarray) -> np.ndarray:
    """(frames, 3) probabilities of nothing / press / release."""
    import torch

    if not len(features):
        return np.zeros((0, 3))
    with torch.no_grad():
        logits = network(torch.from_numpy(features).T.unsqueeze(0))[0]
        return torch.softmax(logits, dim=0).T.numpy()


@dataclass
class Press:
    sample: int
    probability: float


def pick_presses(probabilities: np.ndarray, threshold: float) -> list[Press]:
    """Local maxima of press probability, strongest first, at least MIN_GAP_FRAMES apart."""
    press = probabilities[:, PRESS]
    candidates = np.flatnonzero((press >= threshold) & (press >= np.roll(press, 1)) & (press >= np.roll(press, -1)))
    taken = np.zeros(len(press), bool)
    frames = []
    for frame in candidates[np.argsort(-press[candidates])]:
        if not taken[frame]:
            frames.append(int(frame))
            taken[max(0, frame - MIN_GAP_FRAMES + 1):frame + MIN_GAP_FRAMES] = True
    return [Press(frame_to_sample(frame), float(press[frame])) for frame in sorted(frames)]


def match_events(truth: np.ndarray, found: np.ndarray, tolerance: int) -> list[tuple[int, int]]:
    """One-to-one (truth index, found index) pairs within `tolerance` samples; both arrays sorted."""
    pairs, i, j = [], 0, 0
    while i < len(truth) and j < len(found):
        difference = found[j] - truth[i]
        if abs(difference) <= tolerance:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif difference < 0:
            j += 1
        else:
            i += 1
    return pairs
