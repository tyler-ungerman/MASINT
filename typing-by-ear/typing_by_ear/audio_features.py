"""Keystroke onset detection and spectral features (numpy/scipy only).

Kept local to this project for now; move to a shared MASINT library once a second project needs it.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import dct, rfft
from scipy.ndimage import median_filter


def energy_envelope(audio: np.ndarray, sample_rate_hz: int, frame_sec: float = 0.002) -> np.ndarray:
    """Short-time energy in non-overlapping frames of `frame_sec`."""
    frame_length = max(1, int(round(frame_sec * sample_rate_hz)))
    usable_length = (len(audio) // frame_length) * frame_length
    frames = audio[:usable_length].reshape(-1, frame_length)
    return np.mean(frames.astype(np.float64) ** 2, axis=1)


def detect_onsets(audio: np.ndarray, sample_rate_hz: int, min_gap_sec: float = 0.04,
                  threshold_db: float = 10.0, frame_sec: float = 0.002, background_sec: float = 0.25) -> np.ndarray:
    """Sample indices where energy rises `threshold_db` above the local noise floor.

    The floor is a rolling median of frame energy over `background_sec`; keystroke clicks are
    short, so they barely move it. Each rising edge through the threshold is one onset, and
    onsets closer than `min_gap_sec` keep only the first.
    """
    envelope = energy_envelope(audio, sample_rate_hz, frame_sec)
    if len(envelope) < 3:
        return np.zeros(0, dtype=np.int64)
    background_frames = max(3, int(round(background_sec / frame_sec)) | 1)
    noise_floor = median_filter(envelope, size=background_frames, mode="nearest")
    level_above_floor_db = 10.0 * np.log10((envelope + 1e-12) / (noise_floor + 1e-12))
    above = level_above_floor_db >= threshold_db
    rising_frames = np.flatnonzero(above & ~np.concatenate(([False], above[:-1])))
    min_gap_frames = int(round(min_gap_sec / frame_sec))
    kept_frames: list[int] = []
    for frame in rising_frames:
        if not kept_frames or frame - kept_frames[-1] >= min_gap_frames:
            kept_frames.append(int(frame))
    frame_length = int(round(frame_sec * sample_rate_hz))
    return np.asarray(kept_frames, dtype=np.int64) * frame_length


@lru_cache(maxsize=16)
def mel_filterbank(sample_rate_hz: int, fft_size: int, mel_band_count: int,
                   min_hz: float = 20.0, max_hz: float | None = None) -> np.ndarray:
    """Triangular mel filters, shape (mel_band_count, fft_size // 2 + 1)."""
    max_hz = max_hz or sample_rate_hz / 2
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10 ** (np.asarray(mel) / 2595.0) - 1.0)
    band_edges_hz = mel_to_hz(np.linspace(hz_to_mel(min_hz), hz_to_mel(max_hz), mel_band_count + 2))
    bin_frequencies_hz = np.linspace(0, sample_rate_hz / 2, fft_size // 2 + 1)
    filters = np.zeros((mel_band_count, len(bin_frequencies_hz)))
    for band in range(mel_band_count):
        lower, center, upper = band_edges_hz[band:band + 3]
        rising = (bin_frequencies_hz - lower) / (center - lower)
        falling = (upper - bin_frequencies_hz) / (upper - center)
        filters[band] = np.maximum(0.0, np.minimum(rising, falling))
    return filters


def log_mel_spectrogram(clip: np.ndarray, sample_rate_hz: int, fft_size: int = 1024,
                        hop_size: int = 256, mel_band_count: int = 64) -> np.ndarray:
    """Log-mel spectrogram, shape (mel_band_count, frame_count). Clip is peak-normalised first."""
    clip = np.asarray(clip, dtype=np.float64)
    clip = clip / (np.max(np.abs(clip)) + 1e-9)
    if len(clip) < fft_size:
        clip = np.pad(clip, (0, fft_size - len(clip)))
    frame_count = 1 + (len(clip) - fft_size) // hop_size
    frame_starts = np.arange(frame_count) * hop_size
    frames = clip[frame_starts[:, None] + np.arange(fft_size)] * np.hanning(fft_size)
    power = np.abs(rfft(frames, axis=1)) ** 2
    mel_power = power @ mel_filterbank(sample_rate_hz, fft_size, mel_band_count).T
    return np.log10(mel_power.T + 1e-10).astype(np.float32)


def mfcc_features(clip: np.ndarray, sample_rate_hz: int, coefficient_count: int = 20) -> np.ndarray:
    """Flattened MFCC matrix (coefficients x frames): keeps the keystroke's time shape for the baseline."""
    log_mel = log_mel_spectrogram(clip, sample_rate_hz)
    coefficients = dct(log_mel, type=2, axis=0, norm="ortho")[:coefficient_count]
    return coefficients.reshape(-1).astype(np.float32)
