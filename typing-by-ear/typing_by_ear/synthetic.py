"""Synthetic typing sessions for tests and dry runs: each key gets its own resonant 'click'.

Real keystrokes are far less separable; this checks the plumbing, not real-world accuracy.
"""

from pathlib import Path

import numpy as np

from .keys import LABEL_SET, text_to_labels
from .prompts import prompts_for_session
from .session_io import FORMAT_VERSION, microphone_slug, write_session_files, write_wav


def keystroke_sound(label: str, sample_rate_hz: int, generator: np.random.Generator, length_sec: float = 0.06) -> np.ndarray:
    """A noise burst plus three decaying resonances whose frequencies depend on the key."""
    label_index = LABEL_SET.index(label)
    time_axis = np.arange(int(length_sec * sample_rate_hz)) / sample_rate_hz
    resonances_hz = (900 + 110 * label_index, 2400 + 70 * ((label_index * 7) % 37), 5200 + 45 * ((label_index * 13) % 37))
    sound = 0.3 * generator.standard_normal(len(time_axis)) * np.exp(-time_axis / 0.002)
    for harmonic_number, frequency_hz in enumerate(resonances_hz):
        jittered_hz = frequency_hz * (1 + 0.01 * generator.standard_normal())
        sound += np.exp(-time_axis / (0.01 + 0.004 * harmonic_number)) * np.sin(2 * np.pi * jittered_hz * time_axis)
    return sound * (0.5 + 0.2 * generator.random())


def write_synthetic_session(session_directory: Path, prompt_count: int = 20, sample_rate_hz: int = 48_000,
                            click_delay_sec: float = 0.03, clock_offset_sec: float = 1234.5, seed: int = 0) -> Path:
    """Fake a capture session: audio with key clicks, key events on a shifted clock, clock pairs."""
    generator = np.random.default_rng(seed)
    session_directory = Path(session_directory)
    session_directory.mkdir(parents=True, exist_ok=True)
    prompts = prompts_for_session(prompt_count, seed)
    key_events, click_times_sec, click_labels = [], [], []
    current_time_sec = 0.5
    for prompt in prompts:
        for label in text_to_labels(prompt):
            current_time_sec += 0.14 + 0.06 * generator.random()
            key_events.append({"kind": "down", "key": label, "stream_time_sec": clock_offset_sec + current_time_sec})
            key_events.append({"kind": "up", "key": label, "stream_time_sec": clock_offset_sec + current_time_sec + 0.08})
            click_times_sec.append(current_time_sec + click_delay_sec)
            click_labels.append(label)
        current_time_sec += 0.6
        key_events.append({"kind": "down", "key": "enter", "stream_time_sec": clock_offset_sec + current_time_sec})
    total_samples = int((current_time_sec + 1.0) * sample_rate_hz)
    audio = 0.003 * generator.standard_normal(total_samples)
    for click_time_sec, label in zip(click_times_sec, click_labels):
        sound = keystroke_sound(label, sample_rate_hz, generator)
        start = int(click_time_sec * sample_rate_hz)
        audio[start:start + len(sound)] += 0.25 * sound
    write_wav(session_directory / "audio.wav", np.clip(audio * 32767, -32768, 32767).astype(np.int16), sample_rate_hz)
    block_size = 512
    clock_pairs = [[sample_index, clock_offset_sec + sample_index / sample_rate_hz]
                   for sample_index in range(0, total_samples, block_size * 10)]
    write_session_files(session_directory, key_events, {
        "sample_rate_hz": sample_rate_hz, "clock_pairs": clock_pairs, "prompts": prompts,
        "input_device": "synthetic", "keyboard": "synthetic", "stream_warnings": [],
    })
    return session_directory


def _generate_truth(prompt_count: int, seed: int) -> tuple[list[str], np.ndarray, list[str], float]:
    """Keystroke timeline on a shared 'truth' clock (seconds from session start)."""
    generator = np.random.default_rng(seed)
    prompts = prompts_for_session(prompt_count, seed)
    truth_times_sec, labels = [], []
    current_time_sec = 0.5
    for prompt in prompts:
        for label in text_to_labels(prompt):
            current_time_sec += 0.14 + 0.06 * generator.random()
            truth_times_sec.append(current_time_sec)
            labels.append(label)
        current_time_sec += 0.6
    return prompts, np.array(truth_times_sec), labels, current_time_sec + 1.0


def _render_mic_audio(truth_times_sec: np.ndarray, labels: list[str], total_sec: float, sample_rate_hz: int,
                      generator: np.random.Generator, delay_sec: float, lowpass_hz: float | None,
                      noise_level: float) -> np.ndarray:
    """Render one mic's audio: clicks at truth_times + delay, optionally low-pass filtered."""
    audio = noise_level * generator.standard_normal(int(total_sec * sample_rate_hz))
    for truth_time_sec, label in zip(truth_times_sec, labels):
        sound = keystroke_sound(label, sample_rate_hz, generator)
        start = int((truth_time_sec + delay_sec) * sample_rate_hz)
        if 0 <= start < len(audio) - len(sound):
            audio[start:start + len(sound)] += 0.25 * sound
    if lowpass_hz:
        from scipy.signal import butter, sosfiltfilt
        audio = sosfiltfilt(butter(6, lowpass_hz, "lowpass", fs=sample_rate_hz, output="sos"), audio)
    return audio


def write_synthetic_multimic_session(session_directory: Path, prompt_count: int = 20, sample_rate_hz: int = 48_000,
                                     seed: int = 0, microphones: tuple[dict, ...] | None = None) -> Path:
    """Fake a v2 session where several mics hear the same keystrokes with per-mic clocks/delays.

    Each microphone spec: {"name", "delay_sec", "lowpass_hz", "clock_offset_sec", "is_bluetooth"}.
    """
    microphones = microphones or (
        {"name": "MacBook Pro Microphone", "delay_sec": 0.02, "lowpass_hz": None, "clock_offset_sec": 1000.0},
        {"name": "Tyler's AirPods", "delay_sec": 0.09, "lowpass_hz": 11_000, "clock_offset_sec": 5000.0, "is_bluetooth": True},
    )
    generator = np.random.default_rng(seed)
    session_directory = Path(session_directory)
    session_directory.mkdir(parents=True, exist_ok=True)
    prompts, truth_times_sec, labels, total_sec = _generate_truth(prompt_count, seed)

    slugs = [microphone_slug(mic["name"]) for mic in microphones]
    key_events = []
    for truth_time_sec, label in zip(truth_times_sec, labels):
        key_events.append({"kind": "down", "key": label, "stream_times_sec": {
            slug: mic["clock_offset_sec"] + truth_time_sec for slug, mic in zip(slugs, microphones)}})
        key_events.append({"kind": "up", "key": label, "stream_times_sec": {
            slug: mic["clock_offset_sec"] + truth_time_sec + 0.08 for slug, mic in zip(slugs, microphones)}})

    microphone_entries = []
    for slug, mic in zip(slugs, microphones):
        audio = _render_mic_audio(truth_times_sec, labels, total_sec, sample_rate_hz, generator,
                                  mic["delay_sec"], mic.get("lowpass_hz"), 0.003)
        audio_file = f"audio-{slug}.wav"
        write_wav(session_directory / audio_file, np.clip(audio * 32767, -32768, 32767).astype(np.int16), sample_rate_hz)
        total_samples = len(audio)
        clock_pairs = [[sample_index, mic["clock_offset_sec"] + sample_index / sample_rate_hz]
                       for sample_index in range(0, total_samples, 5120)]
        microphone_entries.append({
            "slug": slug, "device_name": mic["name"], "audio_file": audio_file, "sample_rate_hz": sample_rate_hz,
            "clock_pairs": clock_pairs, "event_clock": slug, "is_bluetooth": mic.get("is_bluetooth", False),
        })

    write_session_files(session_directory, key_events, {
        "format_version": FORMAT_VERSION, "sample_rate_hz": sample_rate_hz, "microphones": microphone_entries,
        "prompts": prompts, "keyboard": "synthetic", "created_at": "synthetic",
    })
    return session_directory


def write_external_recording(path: Path, prompt_count: int = 20, sample_rate_hz: int = 48_000, seed: int = 0,
                             reference_offset_sec: float = 1000.0, start_offset_sec: float = 7.3,
                             drift_ppm: float = 120.0) -> tuple[Path, np.ndarray, list[str], float]:
    """Render a standalone recording (phone) with a start offset and drift vs. the reference truth clock.

    Returns (path, truth key-down times on the reference clock, labels, drift_ppm) for test assertions.
    The recording's own time = truth_time * (1 + drift) + start_offset, truth_time from session start.
    """
    generator = np.random.default_rng(seed + 777)
    prompts, truth_times_sec, labels, total_sec = _generate_truth(prompt_count, seed)
    drift = drift_ppm * 1e-6
    recording_times_sec = truth_times_sec * (1 + drift) + start_offset_sec
    recording_total_sec = total_sec * (1 + drift) + start_offset_sec + 2.0
    audio = 0.004 * generator.standard_normal(int(recording_total_sec * sample_rate_hz))
    for recording_time_sec, label in zip(recording_times_sec, labels):
        sound = keystroke_sound(label, sample_rate_hz, generator)
        start = int(recording_time_sec * sample_rate_hz)
        if 0 <= start < len(audio) - len(sound):
            audio[start:start + len(sound)] += 0.25 * sound
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, np.clip(audio * 32767, -32768, 32767).astype(np.int16), sample_rate_hz)
    return path, truth_times_sec + reference_offset_sec, labels, drift_ppm
