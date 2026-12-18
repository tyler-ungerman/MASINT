"""Reading and writing capture sessions.

Format v2 (multi-microphone) session directory:
  audio-<mic>.wav   one mono int16 recording per microphone
  events.jsonl      {"kind": "down"|"up", "key": "a", "stream_times_sec": {"<mic>": 12.345, ...}}
  session.json      {"format_version": 2, "microphones": [{"slug", "device_name", "audio_file",
                     "sample_rate_hz", "clock_pairs", "event_clock"}, ...], "prompts": [...], ...}

Each microphone's clock_pairs map its sample index to the stream time named by "event_clock"
(its own clock for live mics; the reference mic's clock for imported recordings).
Format v1 (one mic: audio.wav, top-level clock_pairs, events with "stream_time_sec") still loads.
"""

import json
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT_VERSION = 2


@dataclass
class CaptureSession:
    """One microphone's view of a session; key event times are on that mic's event clock."""
    name: str
    microphone: str
    audio: np.ndarray            # float32 in [-1, 1]
    sample_rate_hz: int
    key_events: list[dict]       # each has "kind", "key", "stream_time_sec"
    clock_pairs: np.ndarray      # shape (n, 2): sample index, event-clock time in seconds
    metadata: dict


def microphone_slug(device_name: str) -> str:
    """Short stable name for a device: 'MacBook Pro Microphone' -> 'macbook', "Tyler's AirPods" -> 'airpods'."""
    lowered = device_name.lower()
    for keyword in ("macbook", "airpods", "iphone", "ipad", "beats"):
        if keyword in lowered:
            return keyword
    return re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")[:24] or "mic"


def write_wav(path: Path, samples_int16: np.ndarray, sample_rate_hz: int) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(np.asarray(samples_int16, dtype="<i2").tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit audio, got {8 * wav_file.getsampwidth()}-bit")
        channel_count = wav_file.getnchannels()
        sample_rate_hz = wav_file.getframerate()
        raw = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
    samples = raw.reshape(-1, channel_count).mean(axis=1) if channel_count > 1 else raw
    return (samples.astype(np.float32) / 32768.0), sample_rate_hz


def write_session_files(session_directory: Path, key_events: list[dict], metadata: dict) -> None:
    with open(session_directory / "events.jsonl", "w", encoding="utf-8") as events_file:
        for event in key_events:
            events_file.write(json.dumps(event) + "\n")
    write_metadata(session_directory, metadata)


def write_metadata(session_directory: Path, metadata: dict) -> None:
    with open(Path(session_directory) / "session.json", "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)


def read_metadata(session_directory: Path) -> dict:
    with open(Path(session_directory) / "session.json", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if "microphones" not in metadata:  # format v1: a single mic
        slug = microphone_slug(metadata.get("input_device", "mic"))
        metadata["microphones"] = [{
            "slug": slug, "device_name": metadata.get("input_device", "unknown"), "audio_file": "audio.wav",
            "sample_rate_hz": metadata["sample_rate_hz"], "clock_pairs": metadata.get("clock_pairs", []),
            "event_clock": slug,
        }]
        metadata["legacy_single_clock"] = True
    return metadata


def list_microphones(session_directory: Path) -> list[str]:
    return [microphone["slug"] for microphone in read_metadata(session_directory)["microphones"]]


def read_key_events(session_directory: Path) -> list[dict]:
    with open(Path(session_directory) / "events.jsonl", encoding="utf-8") as events_file:
        return [json.loads(line) for line in events_file if line.strip()]


def event_time_on_clock(event: dict, clock_slug: str, legacy_single_clock: bool) -> float | None:
    if legacy_single_clock or "stream_times_sec" not in event:
        return event.get("stream_time_sec")
    return event["stream_times_sec"].get(clock_slug)


def load_session(session_directory: Path, microphone: str | None = None) -> CaptureSession:
    """Load one microphone's view of a session (the first microphone when none is named)."""
    session_directory = Path(session_directory)
    for required in ("events.jsonl", "session.json"):
        if not (session_directory / required).exists():
            raise FileNotFoundError(f"{session_directory} is missing {required}")
    metadata = read_metadata(session_directory)
    microphones = {entry["slug"]: entry for entry in metadata["microphones"]}
    slug = microphone or metadata["microphones"][0]["slug"]
    if slug not in microphones:
        raise KeyError(f"{session_directory.name} has no microphone '{slug}' (has: {', '.join(microphones)})")
    entry = microphones[slug]
    audio, sample_rate_hz = read_wav(session_directory / entry["audio_file"])
    if entry["sample_rate_hz"] != sample_rate_hz:
        raise ValueError(f"{session_directory}: session.json sample rate disagrees with {entry['audio_file']}")
    key_events = []
    for event in read_key_events(session_directory):
        event_time = event_time_on_clock(event, entry["event_clock"], metadata.get("legacy_single_clock", False))
        if event_time is not None:
            key_events.append({"kind": event["kind"], "key": event["key"], "stream_time_sec": event_time})
    clock_pairs = np.asarray(entry.get("clock_pairs", []), dtype=np.float64).reshape(-1, 2)
    return CaptureSession(session_directory.name, slug, audio, sample_rate_hz, key_events, clock_pairs, metadata)
