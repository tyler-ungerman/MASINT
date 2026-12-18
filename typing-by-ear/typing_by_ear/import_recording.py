"""Align an external recording (e.g. an iPhone Voice Memo) to a session's key log and add it as a mic.

The phone records on its own clock with an unknown start offset and slight drift versus the Mac.
We recover both automatically, with no clapper or manual marker:

1. Convert the recording to mono 48 kHz WAV (afconvert on macOS, else ffmpeg).
2. Build an "expectation" train of unit impulses at the reference mic's key-down times.
3. Cross-correlate it with the recording's energy envelope to find the coarse start offset.
4. Split the session into chunks; find the local offset in each; fit offset + drift by least squares.
5. Store the recording as another microphone whose clock_pairs map its samples back to the
   reference mic's event clock, so segmentation treats it like any other mic.
"""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio_features import energy_envelope
from .session_io import (
    microphone_slug, read_key_events, read_metadata, read_wav, write_metadata, write_wav,
)

ENVELOPE_FRAME_SEC = 0.002
TARGET_SAMPLE_RATE_HZ = 48_000
DRIFT_CHUNK_SEC = 20.0
MIN_KEYS_PER_CHUNK = 15


@dataclass
class AlignmentResult:
    microphone_slug: str
    start_offset_sec: float      # recording time = reference time * (1 + drift) + offset
    drift_parts_per_million: float
    correlation_peak: float      # 0..1, how cleanly the coarse offset stood out
    chunk_count: int
    residual_ms: float           # RMS of per-chunk offset residuals after the linear fit


def convert_to_wav(input_path: Path, output_path: Path, sample_rate_hz: int = TARGET_SAMPLE_RATE_HZ) -> None:
    """Convert any audio file to mono WAV at sample_rate_hz.

    A .wav input is handled in-process (read, downmix, resample) so no external tool is needed;
    other formats (e.g. .m4a Voice Memos) use afconvert on macOS or ffmpeg.
    """
    if input_path.suffix.lower() == ".wav":
        from math import gcd
        from scipy.signal import resample_poly

        audio, source_rate_hz = read_wav(input_path)
        if source_rate_hz != sample_rate_hz:
            divisor = gcd(int(source_rate_hz), sample_rate_hz)
            audio = resample_poly(audio, sample_rate_hz // divisor, int(source_rate_hz) // divisor)
        write_wav(output_path, np.clip(audio * 32768, -32768, 32767).astype(np.int16), sample_rate_hz)
        return
    if shutil.which("afconvert"):
        command = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sample_rate_hz}", "-c", "1",
                   str(input_path), str(output_path)]
    elif shutil.which("ffmpeg"):
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(input_path),
                   "-ac", "1", "-ar", str(sample_rate_hz), str(output_path)]
    else:
        raise RuntimeError("Need afconvert (macOS) or ffmpeg to convert a non-WAV recording.")
    subprocess.run(command, check=True)


def impulse_train(event_times_sec: np.ndarray, duration_sec: float, frame_rate_hz: float) -> np.ndarray:
    """Unit impulses on an envelope-rate grid at each key-down time (the expected click pattern)."""
    train = np.zeros(int(duration_sec * frame_rate_hz) + 1)
    frames = np.round(event_times_sec * frame_rate_hz).astype(np.int64)
    train[frames[(frames >= 0) & (frames < len(train))]] = 1.0
    return train


def normalized_cross_correlation(signal: np.ndarray, pattern: np.ndarray) -> tuple[int, float]:
    """Best lag (in samples) to shift `pattern` forward into `signal`, and the peak correlation 0..1."""
    signal = signal - signal.mean()
    pattern = pattern - pattern.mean()
    correlation = np.correlate(signal, pattern, mode="full")
    scale = np.sqrt(np.sum(signal ** 2) * np.sum(pattern ** 2)) + 1e-12
    best_index = int(np.argmax(correlation))
    lag = best_index - (len(pattern) - 1)
    return lag, float(correlation[best_index] / scale)


def _local_offset_sec(envelope: np.ndarray, key_times_sec: np.ndarray, frame_rate_hz: float,
                      search_center_sec: float, search_half_width_sec: float) -> float | None:
    """Offset (sec) within a window that best lines the key impulses up with the envelope."""
    pattern = impulse_train(key_times_sec - key_times_sec[0], key_times_sec[-1] - key_times_sec[0], frame_rate_hz)
    center_frame = int((key_times_sec[0] + search_center_sec) * frame_rate_hz)
    half = int(search_half_width_sec * frame_rate_hz)
    start = max(0, center_frame - half)
    window = envelope[start:center_frame + half + len(pattern)]
    if len(window) < len(pattern):
        return None
    lag, peak = normalized_cross_correlation(window, pattern)
    if peak < 0.05:
        return None
    return (start + lag) / frame_rate_hz - key_times_sec[0]


def align_recording(recording_audio: np.ndarray, recording_rate_hz: int,
                    key_down_times_sec: np.ndarray) -> AlignmentResult:
    """Recover start offset and drift of a recording against reference-clock key-down times."""
    frame_rate_hz = 1.0 / ENVELOPE_FRAME_SEC
    envelope = energy_envelope(recording_audio, recording_rate_hz, ENVELOPE_FRAME_SEC)
    log_envelope = np.log10(envelope + 1e-12)
    log_envelope -= np.median(log_envelope)
    log_envelope = np.maximum(log_envelope, 0.0)

    span_sec = key_down_times_sec[-1] - key_down_times_sec[0]
    coarse_pattern = impulse_train(key_down_times_sec - key_down_times_sec[0], span_sec, frame_rate_hz)
    coarse_lag, coarse_peak = normalized_cross_correlation(log_envelope, coarse_pattern)
    coarse_offset_sec = coarse_lag / frame_rate_hz - key_down_times_sec[0]

    # Local offsets per chunk, then a least-squares line (offset + drift) through them.
    chunk_centers, chunk_offsets = [], []
    chunk_count = max(1, int(span_sec / DRIFT_CHUNK_SEC))
    for chunk in range(chunk_count):
        low = key_down_times_sec[0] + chunk * span_sec / chunk_count
        high = key_down_times_sec[0] + (chunk + 1) * span_sec / chunk_count
        chunk_keys = key_down_times_sec[(key_down_times_sec >= low) & (key_down_times_sec < high)]
        if len(chunk_keys) < MIN_KEYS_PER_CHUNK:
            continue
        local = _local_offset_sec(log_envelope, chunk_keys, frame_rate_hz, coarse_offset_sec, 0.5)
        if local is not None:
            chunk_centers.append(chunk_keys.mean())
            chunk_offsets.append(local)

    if len(chunk_offsets) >= 2:
        drift, offset_at_zero = np.polyfit(chunk_centers, chunk_offsets, 1)
        residuals = np.array(chunk_offsets) - (drift * np.array(chunk_centers) + offset_at_zero)
        residual_ms = float(np.sqrt(np.mean(residuals ** 2)) * 1000)
    else:
        drift, offset_at_zero, residual_ms = 0.0, coarse_offset_sec, float("nan")

    return AlignmentResult(
        microphone_slug="", start_offset_sec=offset_at_zero, drift_parts_per_million=drift * 1e6,
        correlation_peak=coarse_peak, chunk_count=len(chunk_offsets), residual_ms=residual_ms,
    )


def clock_pairs_from_alignment(alignment: AlignmentResult, recording_rate_hz: int, span_sec: float,
                               reference_origin_sec: float, pair_count: int = 200) -> list[list[float]]:
    """Map recording sample index -> reference event-clock time (absolute), as pairs segmentation can fit.

    Alignment is in origin-relative time r (0..span): recording_time = r*(1+drift) + offset.
    The reference event clock is absolute: reference_time = reference_origin_sec + r.
    """
    drift = alignment.drift_parts_per_million * 1e-6
    relative_times = np.linspace(0, span_sec, pair_count)
    recording_samples = (relative_times * (1 + drift) + alignment.start_offset_sec) * recording_rate_hz
    return [[float(sample), float(reference_origin_sec + relative_time)]
            for sample, relative_time in zip(recording_samples, relative_times)]


def import_recording(session_directory: Path, recording_path: Path, reference_microphone: str | None = None,
                     device_name: str | None = None) -> AlignmentResult:
    """Convert, align and attach an external recording to an existing session."""
    session_directory, recording_path = Path(session_directory), Path(recording_path)
    metadata = read_metadata(session_directory)
    reference = reference_microphone or metadata["microphones"][0]["slug"]
    reference_entry = next((m for m in metadata["microphones"] if m["slug"] == reference), None)
    if reference_entry is None:
        raise KeyError(f"No reference microphone '{reference}' in {session_directory.name}")

    legacy = metadata.get("legacy_single_clock", False)
    key_down_times = []
    for event in read_key_events(session_directory):
        if event["kind"] != "down":
            continue
        time = event.get("stream_time_sec") if legacy else event.get("stream_times_sec", {}).get(reference)
        if time is not None:
            key_down_times.append(time)
    reference_origin_sec = min(key_down_times)  # absolute reference-clock time of the first key
    key_down_times = np.array(sorted(key_down_times)) - reference_origin_sec  # seconds from first key

    slug = microphone_slug(device_name or recording_path.stem)
    existing = {m["slug"] for m in metadata["microphones"]}
    while slug in existing:
        slug += "2"
    wav_path = session_directory / f"audio-{slug}.wav"
    convert_to_wav(recording_path, wav_path)
    audio, recording_rate_hz = read_wav(wav_path)

    alignment = align_recording(audio, recording_rate_hz, key_down_times)
    alignment.microphone_slug = slug
    metadata["microphones"].append({
        "slug": slug,
        "device_name": device_name or recording_path.stem,
        "audio_file": wav_path.name,
        "sample_rate_hz": recording_rate_hz,
        "clock_pairs": clock_pairs_from_alignment(alignment, recording_rate_hz, key_down_times[-1], reference_origin_sec),
        "event_clock": reference,
        "imported_from": recording_path.name,
        "alignment": {
            "start_offset_sec": alignment.start_offset_sec,
            "drift_ppm": alignment.drift_parts_per_million,
            "correlation_peak": alignment.correlation_peak,
            "chunk_count": alignment.chunk_count,
            "residual_ms": alignment.residual_ms,
        },
    })
    metadata.pop("legacy_single_clock", None)
    write_metadata(session_directory, metadata)
    return alignment
