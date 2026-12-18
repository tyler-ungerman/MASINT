"""Audio-only transcription: detect presses, classify each one, beam-decode to words.

`train_bundle` learns both models from labelled sessions; the key log is used only there. The
classifier is trained on clips cut where the detector fires, so training matches live conditions.
"""

import datetime
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import detector
from .audio_features import detect_onsets, mfcc_features
from .beam import BeamDecoder, DecoderSettings
from .keys import LABEL_SET, LABEL_TO_INDEX
from .lm import LanguageModel
from .segment import (CLIP_LENGTH_SEC, CLIP_PRE_SEC, _click_samples, estimate_click_delay, refine_click_delay,
                      snap_window_for, stream_times_to_samples)
from .session_io import CaptureSession, load_session

SAMPLE_RATE_HZ = detector.SAMPLE_RATE_HZ
CLIP_PRE_SAMPLES = int(CLIP_PRE_SEC * SAMPLE_RATE_HZ)
CLIP_SAMPLES = int(CLIP_LENGTH_SEC * SAMPLE_RATE_HZ)
DEFAULT_THRESHOLD = 0.25
MATCH_TOLERANCE = int(0.015 * SAMPLE_RATE_HZ)
LABEL_TOLERANCE = int(0.025 * SAMPLE_RATE_HZ)  # for naming a detected clip during training
BUNDLE_FORMAT = 1
# Tuned on one session and reported on others: a detected press may be a false alarm.
# min_backspace: without it, doubtful letters were read as backspaces and words silently shrank.
AUDIO_ONLY_SETTINGS = DecoderSettings(detection_weight=2.0, min_backspace=0.2)


@dataclass
class LabelledAudio:
    """One session's audio with the true press and release click positions (from the key log)."""
    name: str
    audio: np.ndarray
    presses: np.ndarray        # sample of every key-down click, sorted
    keys: list[str]            # key of each press (may be outside LABEL_SET, e.g. shift)
    releases: np.ndarray       # sample of every key-up click, sorted
    release_delay_ms: float


def release_clicks(session: CaptureSession) -> tuple[np.ndarray, float]:
    """Audible release positions. Releases lag their key-up by their own delay (not the press delay)."""
    rate = session.sample_rate_hz
    ups = stream_times_to_samples([event["stream_time_sec"] for event in session.key_events if event["kind"] == "up"],
                                  session.clock_pairs, rate)
    onsets = detect_onsets(session.audio, rate, threshold_db=8.0)
    delay = refine_click_delay(estimate_click_delay(session.audio, ups, rate), ups, onsets, rate, window_sec=0.015)
    snapped = []
    for predicted in ups + delay:
        nearest = onsets[np.argmin(np.abs(onsets - predicted))] if len(onsets) else predicted
        snapped.append(nearest if abs(nearest - predicted) <= 0.01 * rate else predicted)
    return np.sort(np.array(snapped, dtype=np.int64)), 1000.0 * delay / rate


def load_labelled(session_directory: Path, microphone: str) -> LabelledAudio:
    session = load_session(session_directory, microphone)
    if session.sample_rate_hz != SAMPLE_RATE_HZ:
        raise ValueError(f"{session.name}: the live pipeline needs {SAMPLE_RATE_HZ} Hz audio")
    clicks, _ = _click_samples(session, snap_window_for(session), 10.0)
    downs = [event for event in session.key_events if event["kind"] == "down"]
    order = sorted(clicks, key=clicks.get)
    releases, release_delay_ms = release_clicks(session)
    return LabelledAudio(session.name, session.audio, np.array([clicks[index] for index in order]),
                         [downs[index]["key"] for index in order], releases, release_delay_ms)


def cut_clip(audio: np.ndarray, press_sample: int) -> np.ndarray:
    """The classifier's window for one press, zero-padded at the edges of the recording."""
    start = press_sample - CLIP_PRE_SAMPLES
    piece = audio[max(start, 0):start + CLIP_SAMPLES]
    return np.pad(piece, (max(-start, 0), CLIP_SAMPLES - max(-start, 0) - len(piece)))


def clip_features(audio: np.ndarray, press_samples) -> np.ndarray:
    return np.stack([mfcc_features(cut_clip(audio, int(sample)), SAMPLE_RATE_HZ) for sample in press_samples])


@dataclass
class TrainedBundle:
    network: object            # detector CNN
    classifier: object         # sklearn pipeline over MFCCs
    threshold: float
    decoder_settings: DecoderSettings
    metadata: dict

    def press_probabilities(self, features: np.ndarray) -> np.ndarray:
        from .baseline import full_probabilities

        return full_probabilities(self.classifier, features)

    def detect(self, audio: np.ndarray) -> list[detector.Press]:
        probabilities = detector.frame_probabilities(self.network, detector.frame_features(audio))
        return detector.pick_presses(probabilities, self.threshold)


def train_detector(sessions: list[LabelledAudio], steps: int = 2500, seed: int = 0):
    features = [detector.frame_features(session.audio) for session in sessions]
    targets = [detector.frame_targets(len(item), session.presses, session.releases)
               for item, session in zip(features, sessions)]
    return detector.train_network(features, targets, steps=steps, seed=seed)


def labelled_detections(session: LabelledAudio, found: list[detector.Press]) -> tuple[list[int], list[str]]:
    """Detected positions that correspond to a real, learnable key, with that key's name."""
    positions = np.array([press.sample for press in found])
    pairs = detector.match_events(session.presses, positions, LABEL_TOLERANCE)
    matched = [(int(positions[found_index]), session.keys[truth_index]) for truth_index, found_index in pairs
               if session.keys[truth_index] in LABEL_TO_INDEX]
    return [sample for sample, _ in matched], [key for _, key in matched]


def train_bundle(sessions: list[LabelledAudio], microphone: str, threshold: float = DEFAULT_THRESHOLD,
                 decoder_settings: DecoderSettings = AUDIO_ONLY_SETTINGS, steps: int = 2500) -> TrainedBundle:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    network = train_detector(sessions, steps=steps)
    bundle = TrainedBundle(network, None, threshold, decoder_settings, {})
    features, labels = [], []
    for session in sessions:
        positions, keys = labelled_detections(session, bundle.detect(session.audio))
        features.append(clip_features(session.audio, positions))
        labels.extend(LABEL_TO_INDEX[key] for key in keys)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05))
    bundle.classifier = classifier.fit(np.concatenate(features), np.array(labels))
    bundle.metadata = {
        "microphone": microphone, "sample_rate_hz": SAMPLE_RATE_HZ, "feature_version": detector.FEATURE_VERSION,
        "labels": list(LABEL_SET), "sessions": [session.name for session in sessions],
        "keystrokes": len(labels), "date": datetime.date.today().isoformat(),
    }
    return bundle


def save_bundle(bundle: TrainedBundle, path: Path) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"format": BUNDLE_FORMAT, "network": bundle.network.state_dict(), "classifier": bundle.classifier,
                 "threshold": bundle.threshold, "decoder": asdict(bundle.decoder_settings),
                 "metadata": bundle.metadata}, path)


def load_bundle(path: Path) -> TrainedBundle:
    """Load a saved model. joblib files can run code when loaded: only open ones you made."""
    import joblib

    stored = joblib.load(path)
    metadata = stored["metadata"]
    if (stored["format"] != BUNDLE_FORMAT or metadata["feature_version"] != detector.FEATURE_VERSION
            or tuple(metadata["labels"]) != LABEL_SET):
        raise ValueError(f"{path} was made by a different version; run 'typing-by-ear fit' again")
    network = detector.build_network()
    network.load_state_dict(stored["network"])
    return TrainedBundle(network.eval(), stored["classifier"], stored["threshold"],
                         replace(AUDIO_ONLY_SETTINGS, **stored["decoder"]), metadata)  # older files lack newer settings


@dataclass
class Transcript:
    presses: list[detector.Press]
    probabilities: np.ndarray   # (presses, labels)
    words: list[str]


def transcribe(bundle: TrainedBundle, audio: np.ndarray, language_model: LanguageModel) -> Transcript:
    """Audio in, words out. No key log involved."""
    presses = bundle.detect(audio)
    if not presses:
        return Transcript([], np.zeros((0, len(LABEL_SET))), [])
    probabilities = bundle.press_probabilities(clip_features(audio, [press.sample for press in presses]))
    decoder = BeamDecoder(language_model, bundle.decoder_settings)
    for press, click in zip(presses, probabilities):
        decoder.push(click, press.probability)
    return Transcript(presses, probabilities, decoder.finish())
