"""Turn capture sessions into labelled keystroke clips.

1. Map each key-down's stream time onto the audio sample axis (linear fit of clock pairs).
2. Estimate the fixed delay between logged key-down and the audible click (median over matches).
3. Snap each key-down to the nearest detected onset near (event + delay) and cut a clip.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scipy.signal import resample_poly

from .audio_features import detect_onsets, energy_envelope
from .keys import LABEL_TO_INDEX
from .session_io import CaptureSession, list_microphones, load_session

SNAP_WINDOW_SEC = 0.02       # how far an onset may sit from the predicted click (built-in mic)
SNAP_WINDOW_SEC_LOOSE = 0.04 # wider for Bluetooth / imported mics (more clock jitter)
CLIP_PRE_SEC = 0.01          # audio kept before the click
CLIP_LENGTH_SEC = 0.15       # press click plus most of the key's ring-down
DATASET_SAMPLE_RATE_HZ = 48_000  # every dataset is resampled to this so mics are comparable


@dataclass
class SegmentationReport:
    session_name: str
    microphone: str
    key_down_count: int
    labelled_key_count: int
    matched_count: int
    delay_ms: float
    overlap_count: int


def stream_times_to_samples(stream_times_sec: np.ndarray, clock_pairs: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    """Least-squares line through (stream time -> sample index); falls back to the nominal rate."""
    stream_times_sec = np.asarray(stream_times_sec, dtype=np.float64)
    if len(clock_pairs) >= 2 and np.ptp(clock_pairs[:, 1]) > 0:
        slope, intercept = np.polyfit(clock_pairs[:, 1], clock_pairs[:, 0], 1)
    elif len(clock_pairs) == 1:
        slope, intercept = sample_rate_hz, clock_pairs[0, 0] - sample_rate_hz * clock_pairs[0, 1]
    else:
        raise ValueError("session has no clock pairs; cannot align key events with audio")
    return slope * stream_times_sec + intercept


def estimate_click_delay(audio: np.ndarray, event_samples: np.ndarray, sample_rate_hz: int,
                         min_delay_sec: float = -0.1, max_delay_sec: float = 0.4, frame_sec: float = 0.002) -> float:
    """Lag (samples) at which audio energy, averaged over every key-down, peaks.

    Robust to spurious onsets (key releases, noise) because it never pairs events with
    individual onsets. Bluetooth mics add ~100-250 ms, hence the wide default window.
    """
    if not len(event_samples):
        return 0.0
    envelope = energy_envelope(audio, sample_rate_hz, frame_sec)
    log_envelope = np.log10(envelope + 1e-12)
    log_envelope -= np.median(log_envelope)
    frame_length = int(round(frame_sec * sample_rate_hz))
    event_frames = np.round(np.asarray(event_samples) / frame_length).astype(np.int64)
    lag_frames = np.arange(int(min_delay_sec / frame_sec), int(max_delay_sec / frame_sec) + 1)
    lag_scores = []
    for lag in lag_frames:
        positions = event_frames + lag
        positions = positions[(positions >= 0) & (positions < len(log_envelope))]
        lag_scores.append(log_envelope[positions].mean() if len(positions) else -np.inf)
    return float(lag_frames[int(np.argmax(lag_scores))] * frame_length)


def refine_click_delay(coarse_delay_samples: float, event_samples: np.ndarray, onset_samples: np.ndarray,
                       sample_rate_hz: int, window_sec: float = 0.03) -> float:
    """Median event-to-onset offset among onsets within `window_sec` of the coarse estimate."""
    window_samples = window_sec * sample_rate_hz
    offsets = []
    for event_sample in event_samples:
        predicted = event_sample + coarse_delay_samples
        position = np.searchsorted(onset_samples, predicted)
        neighbours = onset_samples[max(0, position - 1):position + 1]
        if len(neighbours):
            nearest = neighbours[np.argmin(np.abs(neighbours - predicted))]
            if abs(nearest - predicted) <= window_samples:
                offsets.append(nearest - event_sample)
    return float(np.median(offsets)) if offsets else coarse_delay_samples


def _click_samples(session: CaptureSession, snap_window_sec: float, onset_threshold_db: float,
                   reference_offsets_sec: dict[int, float] | None = None,
                   keep_unsnapped: bool = True) -> tuple[dict[int, int], float]:
    """Audible click sample for each key-down (indexed in key-down order) and the click delay in samples.

    Without a reference, each predicted click snaps to a detected onset. With `reference_offsets_sec`
    (each click's time after its key-down, from a clear reference mic plus the measured lag), clicks are
    placed there and cut directly, which works even when this mic's clicks sit near the
    noise floor (distant mics), where onset snapping latches onto the wrong sounds.
    """
    sample_rate_hz = session.sample_rate_hz
    key_downs = [event for event in session.key_events if event["kind"] == "down"]
    down_samples = stream_times_to_samples([event["stream_time_sec"] for event in key_downs],
                                           session.clock_pairs, sample_rate_hz)
    if reference_offsets_sec is not None:
        clicks = {index: int(round(sample + reference_offsets_sec[index] * sample_rate_hz))
                  for index, sample in enumerate(down_samples) if index in reference_offsets_sec}
        delay_samples = float(np.median(list(reference_offsets_sec.values()))) * sample_rate_hz if clicks else 0.0
        return clicks, delay_samples

    onset_samples = detect_onsets(session.audio, sample_rate_hz, threshold_db=onset_threshold_db)
    delay_samples = refine_click_delay(estimate_click_delay(session.audio, down_samples, sample_rate_hz),
                                       down_samples, onset_samples, sample_rate_hz)
    snap_samples = int(snap_window_sec * sample_rate_hz)
    clicks = {}
    for index, event_sample in enumerate(down_samples):
        predicted_click = event_sample + delay_samples
        position = np.searchsorted(onset_samples, predicted_click)
        neighbours = onset_samples[max(0, position - 1):position + 1]
        nearest = int(neighbours[np.argmin(np.abs(neighbours - predicted_click))]) if len(neighbours) else None
        if nearest is not None and abs(nearest - predicted_click) <= snap_samples:
            clicks[index] = nearest
        elif keep_unsnapped:
            # Fast typing merges clicks into one onset; dropping those keys would delete letters
            # from words. The clock fit is accurate to a few ms, so cut at the prediction instead.
            clicks[index] = int(round(predicted_click))
    return clicks, delay_samples


def _high_band_log_envelope(audio: np.ndarray, sample_rate_hz: int, frame_sec: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    high_pass = butter(4, 1000, "hp", fs=sample_rate_hz, output="sos")  # drop hum and voice lows
    envelope = np.log10(energy_envelope(sosfiltfilt(high_pass, audio), sample_rate_hz, frame_sec) + 1e-12)
    return envelope - np.median(envelope)


def acoustic_lag_sec(reference: CaptureSession, session: CaptureSession, max_lag_sec: float = 0.3,
                     frame_sec: float = 0.002) -> float:
    """How much later (seconds) a sound reaches `session`'s audio than `reference`'s, after mapping
    both through their key-event clocks. Found by cross-correlating high-band energy envelopes, which
    stays reliable when this mic's clicks are faint."""
    def downs(capture):
        events = [event["stream_time_sec"] for event in capture.key_events if event["kind"] == "down"]
        return stream_times_to_samples(events, capture.clock_pairs, capture.sample_rate_hz) / capture.sample_rate_hz
    clock_offset_sec = float(np.median(downs(reference) - downs(session)))  # reference time = session time + this
    reference_envelope = _high_band_log_envelope(reference.audio, reference.sample_rate_hz, frame_sec)
    session_envelope = _high_band_log_envelope(session.audio, session.sample_rate_hz, frame_sec)
    shift_frames = int(round(clock_offset_sec / frame_sec))
    max_lag_frames = int(max_lag_sec / frame_sec)
    best_lag, best_score = 0, -np.inf
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        offset = shift_frames - lag  # reference frame r pairs with session frame r - offset
        first = max(0, offset)
        last = min(len(reference_envelope), len(session_envelope) + offset)
        if last - first < 1000:
            continue
        a = reference_envelope[first:last]
        b = session_envelope[first - offset:last - offset]
        score = np.corrcoef(a, b)[0, 1]
        if score > best_score:
            best_lag, best_score = lag, score
    return best_lag * frame_sec


def reference_click_times(reference: CaptureSession, session: CaptureSession,
                          snap_window_sec: float = SNAP_WINDOW_SEC) -> dict[int, float]:
    """Per key-down click time on `session`'s clock, as (click - predicted key-down) in seconds.

    Uses the reference mic's snapped clicks plus the measured acoustic lag between the two mics.
    """
    clicks, _ = _click_samples(reference, snap_window_sec, 10.0)
    key_downs = [event for event in reference.key_events if event["kind"] == "down"]
    reference_downs = stream_times_to_samples([event["stream_time_sec"] for event in key_downs],
                                              reference.clock_pairs, reference.sample_rate_hz)
    lag_sec = acoustic_lag_sec(reference, session)
    return {index: (click - reference_downs[index]) / reference.sample_rate_hz + lag_sec
            for index, click in clicks.items()}


def segment_session(session: CaptureSession, snap_window_sec: float = SNAP_WINDOW_SEC,
                    onset_threshold_db: float = 10.0,
                    reference_offsets_sec: dict[int, float] | None = None) -> tuple[np.ndarray, list[str], SegmentationReport]:
    sample_rate_hz = session.sample_rate_hz
    key_downs = [event for event in session.key_events if event["kind"] == "down"]
    labelled_downs = [event for event in key_downs if event["key"] in LABEL_TO_INDEX]
    pre_samples = int(CLIP_PRE_SEC * sample_rate_hz)
    clip_samples = int(CLIP_LENGTH_SEC * sample_rate_hz)

    clicks, delay_samples = _click_samples(session, snap_window_sec, onset_threshold_db, reference_offsets_sec)
    sorted_clicks = np.sort(np.array(list(clicks.values()))) if clicks else np.zeros(0)

    clip_list, labels, overlap_count = [], [], 0
    for index, event in enumerate(key_downs):
        if event["key"] not in LABEL_TO_INDEX or index not in clicks:
            continue
        start = clicks[index] - pre_samples
        end = start + clip_samples
        if start < 0 or end > len(session.audio):
            continue
        later_clicks = sorted_clicks[sorted_clicks > clicks[index]]
        if len(later_clicks) and later_clicks[0] < end:
            overlap_count += 1  # next key's click falls inside this clip; kept, but counted
        clip_list.append(session.audio[start:end])
        labels.append(event["key"])

    report = SegmentationReport(session.name, session.microphone, len(key_downs), len(labelled_downs),
                                len(clip_list), 1000.0 * delay_samples / sample_rate_hz, overlap_count)
    clip_array = np.stack(clip_list).astype(np.float32) if clip_list else np.zeros((0, clip_samples), np.float32)
    return clip_array, labels, report


def resample_clips(clips: np.ndarray, source_rate_hz: int, target_rate_hz: int) -> np.ndarray:
    """Resample each clip to target_rate_hz so datasets from different mics share a time axis."""
    if source_rate_hz == target_rate_hz or not len(clips):
        return clips.astype(np.float32)
    from math import gcd

    divisor = gcd(source_rate_hz, target_rate_hz)
    resampled = resample_poly(clips, target_rate_hz // divisor, source_rate_hz // divisor, axis=1)
    return resampled.astype(np.float32)


def snap_window_for(session: CaptureSession) -> float:
    """Looser onset snapping for Bluetooth and imported mics, which have more clock jitter."""
    entry = next((m for m in session.metadata.get("microphones", []) if m["slug"] == session.microphone), {})
    return SNAP_WINDOW_SEC_LOOSE if entry.get("is_bluetooth") or entry.get("imported_from") else SNAP_WINDOW_SEC


def build_dataset(session_directories: list[Path], output_path: Path, microphone: str | None = None,
                  onset_threshold_db: float = 10.0, reference_microphone: str | None = None) -> list[SegmentationReport]:
    """Segment one microphone across sessions and save a dataset resampled to DATASET_SAMPLE_RATE_HZ.

    microphone=None uses each session's first microphone (so v1 sessions and single-mic use still work).
    """
    all_clips, all_labels, all_session_ids, reports = [], [], [], []
    for session_directory in session_directories:
        available = list_microphones(session_directory)
        if microphone is not None and microphone not in available:
            continue  # this session lacks the requested mic; skip it
        session = load_session(session_directory, microphone)
        offsets = None
        if reference_microphone and reference_microphone != session.microphone and reference_microphone in available:
            offsets = reference_click_times(load_session(session_directory, reference_microphone), session)
        clips, labels, report = segment_session(session, snap_window_for(session), onset_threshold_db, offsets)
        reports.append(report)
        all_clips.append(resample_clips(clips, session.sample_rate_hz, DATASET_SAMPLE_RATE_HZ))
        all_labels.extend(labels)
        all_session_ids.extend([session.name] * len(labels))
    if not all_labels:
        raise ValueError("no keystrokes matched; check the recording has audible typing")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, clips=np.concatenate(all_clips), labels=np.array(all_labels),
                        session_ids=np.array(all_session_ids), sample_rate_hz=DATASET_SAMPLE_RATE_HZ)
    return reports
