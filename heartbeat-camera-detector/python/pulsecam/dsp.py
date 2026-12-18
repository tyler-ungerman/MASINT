"""Signal processing: same methods and constants as src/signal.js and src/vitals-estimator.js."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

ANALYSIS_RATE_HZ = 30.0
HEART_BAND_HZ = (0.7, 3.5)
BREATH_BAND_HZ = (0.1, 0.6)


def resample_uniform(times: np.ndarray, values: np.ndarray, rate: float = ANALYSIS_RATE_HZ) -> np.ndarray:
    if len(times) < 2:
        return np.zeros(0)
    grid = np.arange(times[0], times[-1] + 1e-9, 1.0 / rate)
    return np.interp(grid, times, values)


def bandpass(signal: np.ndarray, rate: float, low: float, high: float, order: int = 2) -> np.ndarray:
    if len(signal) < 3 * (2 * order + 1):
        return signal - np.mean(signal) if len(signal) else signal
    sos = butter(order, [low, high], btype="bandpass", fs=rate, output="sos")
    return sosfiltfilt(sos, signal - np.mean(signal))


def dominant_frequency(signal: np.ndarray, rate: float, low: float, high: float, fft_size: int = 4096, half_width: float = 0.15):
    """(frequency_hz, snr_db): spectral peak in band, SNR of peak+harmonic vs rest of band."""
    size = max(fft_size, 1 << int(np.ceil(np.log2(max(len(signal), 2)))))
    windowed = (signal - np.mean(signal)) * np.hanning(len(signal))
    power = np.abs(np.fft.rfft(windowed, n=size)) ** 2
    freqs = np.fft.rfftfreq(size, 1.0 / rate)
    band = (freqs >= low) & (freqs <= high)
    if not band.any():
        return float("nan"), float("-inf")
    band_freqs, band_power = freqs[band], power[band]
    peak = int(np.argmax(band_power))
    refinement = 0.0
    if 0 < peak < len(band_power) - 1:
        a, b, c = band_power[peak - 1 : peak + 2]
        curvature = a - 2 * b + c
        if curvature:
            refinement = float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))
    frequency = band_freqs[peak] + refinement * (freqs[1] - freqs[0])
    near = (np.abs(band_freqs - frequency) <= half_width) | (np.abs(band_freqs - 2 * frequency) <= half_width)
    snr = 10 * np.log10((band_power[near].sum() + 1e-12) / (band_power[~near].sum() + 1e-12))
    return float(frequency), float(snr)


def pos_pulse(rgb: np.ndarray, rate: float = ANALYSIS_RATE_HZ, window_sec: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (Wang et al. 2017). rgb: (n, 3)."""
    n = len(rgb)
    w = int(np.ceil(window_sec * rate))
    pulse = np.zeros(n)
    if n < w:
        return pulse
    projection = np.array([[0, 1, -1], [-2, 1, 1]], dtype=float)
    for start in range(n - w + 1):
        block = rgb[start : start + w]
        means = block.mean(axis=0)
        if np.any(means <= 0):
            continue
        s = (block / means) @ projection.T
        alpha = s[:, 0].std() / (s[:, 1].std() or 1e-9)
        h = s[:, 0] + alpha * s[:, 1]
        pulse[start : start + w] += h - h.mean()
    return pulse


def band_spectrum(trace: np.ndarray, rate: float, low: float, high: float, fft_size: int = 4096):
    """(freqs, power) inside [low, high], power normalised to sum to 1."""
    size = max(fft_size, 1 << int(np.ceil(np.log2(max(len(trace), 2)))))
    power = np.abs(np.fft.rfft((trace - np.mean(trace)) * np.hanning(len(trace)), n=size)) ** 2
    freqs = np.fft.rfftfreq(size, 1.0 / rate)
    band = (freqs >= low) & (freqs <= high)
    return freqs[band], power[band] / (power[band].sum() + 1e-12)


def peak_of(freqs: np.ndarray, power: np.ndarray, half_width: float = 0.15):
    peak = int(np.argmax(power))
    near = (np.abs(freqs - freqs[peak]) <= half_width) | (np.abs(freqs - 2 * freqs[peak]) <= half_width)
    return float(freqs[peak]), float(10 * np.log10((power[near].sum() + 1e-12) / (power[~near].sum() + 1e-12)))


def pulse_traces(times: np.ndarray, rgb: np.ndarray, rate: float = ANALYSIS_RATE_HZ, greyscale: bool = False) -> dict:
    channels = np.stack([resample_uniform(times, rgb[:, k], rate) for k in range(3)], axis=1)
    green = channels[:, 1]
    traces = {"green": bandpass(1 - green / (green.mean() or 1), rate, *HEART_BAND_HZ)}
    if not greyscale:
        traces["pos"] = bandpass(pos_pulse(channels, rate), rate, *HEART_BAND_HZ)
    return traces


def fused_heart_rate(windows: list[tuple[np.ndarray, np.ndarray]], rate: float = ANALYSIS_RATE_HZ, greyscale: bool = False):
    """Average the normalised spectra of every (region, method) pulse trace and take the common peak."""
    spectra = []
    for times, rgb in windows:
        if len(times) < 2 or times[-1] - times[0] < 6:
            continue
        for trace in pulse_traces(times, rgb, rate, greyscale).values():
            spectra.append(band_spectrum(trace, rate, *HEART_BAND_HZ))
    if not spectra:
        return None
    freqs = spectra[0][0]
    power = np.mean([p for f, p in spectra if len(f) == len(freqs)], axis=0)
    frequency, snr = peak_of(freqs, power)
    return {"bpm": frequency * 60, "snr_db": snr, "method": "fused", "confidence": classify_confidence(snr)}


def classify_confidence(snr_db: float) -> str:
    return "high" if snr_db >= 2 else "medium" if snr_db >= -2 else "low"


def heart_rate(times: np.ndarray, rgb: np.ndarray, rate: float = ANALYSIS_RATE_HZ, greyscale: bool = False):
    """Best of POS and green-channel extraction by SNR → dict(bpm, snr_db, method) or None."""
    if len(times) < 2 or times[-1] - times[0] < 6:
        return None
    channels = np.stack([resample_uniform(times, rgb[:, k], rate) for k in range(3)], axis=1)
    green = channels[:, 1]
    candidates = {"green": bandpass(1 - green / (green.mean() or 1), rate, *HEART_BAND_HZ)}
    if not greyscale:
        candidates["pos"] = bandpass(pos_pulse(channels, rate), rate, *HEART_BAND_HZ)
    best = None
    for method, trace in candidates.items():
        frequency, snr = dominant_frequency(trace, rate, *HEART_BAND_HZ)
        if best is None or snr > best["snr_db"]:
            best = {"bpm": frequency * 60, "snr_db": snr, "method": method}
    best["confidence"] = classify_confidence(best["snr_db"])
    return best


def breathing_rate(times: np.ndarray, centroid_y: np.ndarray, rate: float = ANALYSIS_RATE_HZ):
    if len(times) < 2 or times[-1] - times[0] < 16:
        return None
    motion = bandpass(resample_uniform(times, centroid_y, rate), rate, *BREATH_BAND_HZ)
    frequency, snr = dominant_frequency(motion, rate, *BREATH_BAND_HZ, half_width=0.05)
    return {"breaths_per_min": frequency * 60, "snr_db": snr}


def reference_heart_rate(ppg: np.ndarray, fs: float) -> float:
    """Ground-truth BPM from a contact PPG/ECG window via the same spectral peak."""
    filtered = bandpass(np.asarray(ppg, dtype=float), fs, *HEART_BAND_HZ)
    return dominant_frequency(filtered, fs, *HEART_BAND_HZ, fft_size=1 << 15)[0] * 60
