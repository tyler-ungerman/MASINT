"""One self-contained HTML page replaying a held-out session: audio, presses, typed vs heard."""

import base64
import json
import subprocess
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from . import detector, evaluate
from .keys import LABEL_SET
from .lm import english_model
from .pipeline import MATCH_TOLERANCE, SAMPLE_RATE_HZ, LabelledAudio, clip_features, transcribe
from .session_io import write_wav

PEAKS_PER_SEC = 100
TEMPLATE_PATH = Path(__file__).with_name("replay_template.html")


def press_markers(session: LabelledAudio, found: np.ndarray, guesses: list[str]) -> list[dict]:
    """Every detected or typed press with its outcome: right, wrong key, false alarm or missed."""
    pairs = detector.match_events(session.presses, found, MATCH_TOLERANCE)
    truth_for = {found_index: truth_index for truth_index, found_index in pairs}
    markers = []
    for index, sample in enumerate(found):
        if index in truth_for:
            typed = session.keys[truth_for[index]]
            markers.append({"t": sample / SAMPLE_RATE_HZ, "heard": guesses[index], "typed": typed,
                            "kind": "right" if guesses[index] == typed else "wrong"})
        else:
            markers.append({"t": sample / SAMPLE_RATE_HZ, "heard": guesses[index], "typed": None, "kind": "false"})
    matched = {truth_index for truth_index, _ in pairs}
    markers += [{"t": sample / SAMPLE_RATE_HZ, "heard": None, "typed": session.keys[index], "kind": "missed"}
                for index, sample in enumerate(session.presses) if index not in matched]
    return sorted(markers, key=lambda marker: marker["t"])


def word_diff(typed: list[str], heard: list[str]) -> list[dict]:
    """Aligned runs of words: {"same": bool, "typed": [...], "heard": [...]}."""
    matcher = SequenceMatcher(a=typed, b=heard, autojunk=False)
    return [{"same": tag == "equal", "typed": typed[first:last], "heard": heard[start:end]}
            for tag, first, last, start, end in matcher.get_opcodes()]


def waveform_peaks(audio: np.ndarray) -> list[int]:
    """Peak level per bin on a square-root scale (so quiet clicks stay visible), 0-100."""
    size = SAMPLE_RATE_HZ // PEAKS_PER_SEC
    usable = len(audio) // size * size
    peaks = np.abs(audio[:usable]).reshape(-1, size).max(axis=1)
    ceiling = np.percentile(peaks, 99.5) + 1e-9
    return np.round(100 * np.sqrt(np.clip(peaks / ceiling, 0, 1))).astype(int).tolist()


def busiest_excerpt_start(found: np.ndarray, length_sec: float) -> float:
    """Start time of the window with the most presses, so the embedded audio is worth playing."""
    if not len(found):
        return 0.0
    times = found / SAMPLE_RATE_HZ
    counts = np.searchsorted(times, times + length_sec) - np.arange(len(times))
    return max(0.0, float(times[int(np.argmax(counts))]) - 0.5)


def audio_data_url(samples: np.ndarray) -> str:
    """AAC via macOS `afconvert` or `ffmpeg`; 16 kHz WAV if neither is there."""
    louder = samples / (np.percentile(np.abs(samples), 99.9) + 1e-9) * 0.7
    pcm = np.round(np.clip(louder, -1, 1) * 32767).astype(np.int16)
    with tempfile.TemporaryDirectory() as folder:
        source, target = Path(folder) / "clip.wav", Path(folder) / "clip.m4a"
        write_wav(source, pcm, SAMPLE_RATE_HZ)
        for command in (["afconvert", "-f", "m4af", "-d", "aac", "-b", "96000", str(source), str(target)],
                        ["ffmpeg", "-loglevel", "error", "-i", str(source), "-b:a", "96k", str(target)]):
            try:
                subprocess.run(command, check=True, capture_output=True)
                return "data:audio/mp4;base64," + base64.b64encode(target.read_bytes()).decode()
            except (FileNotFoundError, subprocess.CalledProcessError):
                continue
        write_wav(source, pcm[::3], SAMPLE_RATE_HZ // 3)
        return "data:audio/wav;base64," + base64.b64encode(source.read_bytes()).decode()


def render_page(data: dict) -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE_PATH.read_text(encoding="utf-8").replace("/*DATA*/null", payload)


def write_replay(session_name: str, output: Path, sessions_directory: Path, microphone: str,
                 audio_seconds: float) -> None:
    from .cli_live import load_sessions

    sessions = load_sessions(sessions_directory, microphone)
    by_name = {session.name: session for session in sessions}
    if session_name not in by_name or len(sessions) < 2:
        sys.exit(f"Need two or more sessions, and a session from: {', '.join(by_name)}")
    held_out = by_name[session_name]
    training = [session for session in sessions if session.name != session_name]
    print(f"Training on {', '.join(session.name for session in training)} (never on {session_name}) ...")
    language_model = english_model()
    _, report, bundle = evaluate.audio_readout(training, held_out, microphone, language_model)
    transcript = transcribe(bundle, held_out.audio, language_model)
    found = np.array([press.sample for press in transcript.presses])
    guesses = [LABEL_SET[index] for index in bundle.press_probabilities(
        clip_features(held_out.audio, found)).argmax(axis=1)]
    truth = evaluate.typed_words(held_out)
    word_error, character_error = evaluate.error_rates(truth, transcript.words)

    data = {
        "session": session_name, "microphone": microphone, "trainedOn": [session.name for session in training],
        "duration": len(held_out.audio) / SAMPLE_RATE_HZ, "peaksPerSec": PEAKS_PER_SEC,
        "peaks": waveform_peaks(held_out.audio), "markers": press_markers(held_out, found, guesses),
        "diff": word_diff(truth, transcript.words),
        "numbers": {**report, "word_error": word_error, "character_error": character_error},
        "audio": None,
    }
    if audio_seconds > 0:
        start = busiest_excerpt_start(found, audio_seconds)
        piece = held_out.audio[int(start * SAMPLE_RATE_HZ):int((start + audio_seconds) * SAMPLE_RATE_HZ)]
        data["audio"] = {"start": start, "length": len(piece) / SAMPLE_RATE_HZ, "url": audio_data_url(piece)}
    output.write_text(render_page(data), encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size / 1024:.0f} KB). Listen to the audio before sharing it: "
          "it holds whatever else the room heard.")
