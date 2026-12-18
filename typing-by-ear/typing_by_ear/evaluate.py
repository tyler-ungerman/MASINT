"""Leave-one-session-out numbers, with key-log timing and from audio alone.

"Key-log timing" cuts clips where the log says a key went down (what `decode` does). "Audio only"
finds the presses with the detector, which is what `listen` does. Neither model sees the held-out
session. Some settings were tuned on one session (see README); that fold is not an honest test.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from . import detector, rerank
from .beam import DecoderSettings, beam_decode
from .decode import error_rates, true_words
from .keys import LABEL_TO_INDEX
from .lm import LanguageModel
from .pipeline import (MATCH_TOLERANCE, LabelledAudio, TrainedBundle, clip_features, labelled_detections,
                       train_bundle, transcribe)


@dataclass
class Readout:
    """One way of finding the presses, scored against the typed words."""
    probabilities: np.ndarray
    times_sec: np.ndarray
    settings: DecoderSettings
    detection_probabilities: np.ndarray | None = None
    words: list[str] = field(default_factory=list)

    def decode(self, language_model: LanguageModel) -> list[str]:
        from .beam import BeamDecoder

        decoder = BeamDecoder(language_model, self.settings)
        for index, click in enumerate(self.probabilities):
            decoder.push(click, 1.0 if self.detection_probabilities is None
                         else float(self.detection_probabilities[index]))
        self.words = decoder.finish()
        return self.words

    def candidates(self, language_model: LanguageModel) -> list[rerank.Candidates]:
        wide = replace(self.settings, beam_width=200, histories_per_state=4)
        return rerank.sentence_candidates(self.probabilities, self.times_sec, language_model, wide,
                                          self.detection_probabilities)


def typed_words(session: LabelledAudio) -> list[str]:
    return true_words([key for key in session.keys if key in LABEL_TO_INDEX])


def keylog_readout(training: list[LabelledAudio], held_out: LabelledAudio) -> tuple[Readout, float]:
    """Classifier and clips placed by the key log. Returns the readout and per-key top-1."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .baseline import full_probabilities

    def labelled(session):
        chosen = [index for index, key in enumerate(session.keys) if key in LABEL_TO_INDEX]
        return session.presses[chosen], np.array([LABEL_TO_INDEX[session.keys[index]] for index in chosen])

    features, labels = [], []
    for session in training:
        positions, targets = labelled(session)
        features.append(clip_features(session.audio, positions))
        labels.append(targets)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05))
    model.fit(np.concatenate(features), np.concatenate(labels))
    positions, targets = labelled(held_out)
    probabilities = full_probabilities(model, clip_features(held_out.audio, positions))
    accuracy = float(np.mean(probabilities.argmax(axis=1) == targets))
    return Readout(probabilities, positions / detector.SAMPLE_RATE_HZ, DecoderSettings()), accuracy


def detector_report(bundle: TrainedBundle, held_out: LabelledAudio, presses: list[detector.Press]) -> dict:
    found = np.array([press.sample for press in presses])
    pairs = detector.match_events(held_out.presses, found, MATCH_TOLERANCE)
    used = {found_index for _, found_index in pairs}
    spare = np.array([sample for index, sample in enumerate(found) if index not in used])
    positions, keys = labelled_detections(held_out, presses)
    guesses = bundle.press_probabilities(clip_features(held_out.audio, positions)).argmax(axis=1)
    return {
        "precision": len(pairs) / max(len(found), 1), "recall": len(pairs) / max(len(held_out.presses), 1),
        "detected": len(found), "typed": len(held_out.presses),
        "releases_as_presses": len(detector.match_events(held_out.releases, spare, MATCH_TOLERANCE)),
        "per_key_top1": float(np.mean(guesses == [LABEL_TO_INDEX[key] for key in keys])),
    }


def audio_readout(training: list[LabelledAudio], held_out: LabelledAudio, microphone: str,
                  language_model: LanguageModel) -> tuple[Readout, dict, TrainedBundle]:
    bundle = train_bundle(training, microphone)
    transcript = transcribe(bundle, held_out.audio, language_model)
    readout = Readout(transcript.probabilities,
                      np.array([press.sample for press in transcript.presses]) / detector.SAMPLE_RATE_HZ,
                      bundle.decoder_settings,
                      np.array([press.probability for press in transcript.presses]), transcript.words)
    return readout, detector_report(bundle, held_out, transcript.presses), bundle


def reranked_words(candidates: list[rerank.Candidates], scores: list[np.ndarray], weight: float,
                   margin: float) -> list[str]:
    return [word for item, score in zip(candidates, scores) for word in rerank.choose(item, score, weight, margin)]


def rerank_report(readout: Readout, truth: list[str], language_model: LanguageModel) -> dict:
    """Word and character error before and after re-ranking the same sentence candidates."""
    candidates = readout.candidates(language_model)
    score = rerank.gpt2_scorer()
    scores = [score([" ".join(words) for words in item.readings]) for item in candidates]
    before = [word for item in candidates for word in item.readings[0]]
    after = reranked_words(candidates, scores, rerank.WEIGHT, rerank.MARGIN)
    return {"before": error_rates(truth, before), "after": error_rates(truth, after), "words": after}
