"""Detector, streaming, re-ranking and replay tests on synthetic audio."""

import os

import numpy as np
import pytest

from typing_by_ear import detector, rerank
from typing_by_ear.keys import LABEL_SET
from typing_by_ear.lm import LanguageModel
from typing_by_ear.synthetic import write_synthetic_session

pytest.importorskip("torch")

WORDS = LanguageModel({"the": 0.05, "there": 0.02, "cat": 0.01}, {"the": {"cat": 10.0}})


def test_frame_features_never_look_ahead():
    audio = 0.01 * np.random.default_rng(0).standard_normal(48_000 * 5).astype(np.float32)
    changed = audio.copy()
    changed[48_000 * 4:] *= 30
    before = detector.frame_features(audio)
    after = detector.frame_features(changed)
    boundary = detector.sample_to_frame(48_000 * 4) - 3
    np.testing.assert_allclose(before[:boundary], after[:boundary], atol=1e-5)


def test_match_events_is_one_to_one():
    truth, found = np.array([1000, 5000]), np.array([990, 1010, 9000])
    assert detector.match_events(truth, found, 100) == [(0, 0)]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from typing_by_ear.pipeline import load_labelled, train_bundle

    root = tmp_path_factory.mktemp("live")
    for index in range(2):
        write_synthetic_session(root / f"s{index}", prompt_count=12, seed=index)
    sessions = [load_labelled(root / f"s{index}", "synthetic") for index in range(2)]
    return train_bundle(sessions[:1], "synthetic", steps=200), sessions[1]


def test_detector_finds_presses_and_not_releases(trained):
    bundle, held_out = trained
    found = np.array([press.sample for press in bundle.detect(held_out.audio)])
    pairs = detector.match_events(held_out.presses, found, 720)
    assert len(pairs) > 0.95 * len(held_out.presses)
    assert len(pairs) > 0.95 * len(found)


def test_streaming_matches_offline_and_survives_reload(trained, tmp_path):
    from typing_by_ear.listen import StreamingTranscriber
    from typing_by_ear.pipeline import load_bundle, save_bundle, transcribe

    bundle, held_out = trained
    save_bundle(bundle, tmp_path / "model.joblib")
    bundle = load_bundle(tmp_path / "model.joblib")
    offline = transcribe(bundle, held_out.audio, WORDS)
    live = StreamingTranscriber(bundle, WORDS)
    for start in range(0, len(held_out.audio), 1024):
        live.feed(held_out.audio[start:start + 1024])
    live.finish()
    offline_samples = np.array([press.sample for press in offline.presses])
    pairs = detector.match_events(offline_samples, np.array(live.press_samples), 480)
    assert len(pairs) > 0.97 * max(len(offline_samples), len(live.press_samples))


def test_completion_is_shown_but_never_heard(trained):
    from typing_by_ear.listen import StreamingTranscriber

    transcriber = StreamingTranscriber(trained[0], WORDS)
    for key in "th":
        probabilities = np.full(len(LABEL_SET), 1e-4)
        probabilities[LABEL_SET.index(key)] = 1.0
        transcriber.decoder.push(probabilities)
        transcriber.heard.append((key, 0.99))
    words, current, completion = transcriber.view()
    assert (words, "".join(key for key, _ in current), completion) == ([[]], "th", "e")
    from rich.console import Console

    from typing_by_ear.listen import render

    Console(file=open(os.devnull, "w")).print(render(transcriber, "header", None))
    assert transcriber.decoder.finish() == ["th"]


def test_rerank_only_picks_supported_candidates():
    candidates = rerank.Candidates([["a"], ["b"], ["c"]], np.array([0.0, -2.0, -50.0]))
    assert rerank.choose(candidates, np.array([-9.0, -1.0, 0.0]), weight=1.0, margin=8.0) == ["b"]


def test_sentences_split_at_heard_enter_and_long_pauses():
    probabilities = np.full((4, len(LABEL_SET)), 0.001)
    for row, key in enumerate(("a", "enter", "b", "c")):
        probabilities[row, LABEL_SET.index(key)] = 0.9
    assert rerank.split_sentences(probabilities, np.array([0.0, 0.2, 0.4, 5.0])) == [[0, 1], [2], [3]]


def test_replay_page_is_self_contained():
    from typing_by_ear.replay import render_page, word_diff

    page = render_page({"note": "</script>", "diff": word_diff(["a", "b"], ["a", "c"])})
    assert "/*DATA*/null" not in page and '"</script>"' not in page
    assert "http://" not in page and "https://" not in page


def test_feature_stream_equals_offline_features():
    audio = 0.01 * np.random.default_rng(1).standard_normal(48_000 * 6).astype(np.float32)
    audio[100_000:101_000] *= 40
    stream = detector.FeatureStream(keep_frames=10_000)
    for start in range(0, len(audio), 1440):
        stream.push(audio[start:start + 1440])
    np.testing.assert_allclose(stream.features, detector.frame_features(audio), atol=1e-4)


def test_enter_and_long_pauses_start_new_lines():
    from typing_by_ear.beam import BeamDecoder

    decoder = BeamDecoder(WORDS)
    for key in ["the", "enter", "cat"]:
        for label in ([key] if key == "enter" else key):
            probabilities = np.full(len(LABEL_SET), 1e-4)
            probabilities[LABEL_SET.index(label)] = 1.0
            decoder.push(probabilities)
    decoder.new_line()
    for label in "the":
        probabilities = np.full(len(LABEL_SET), 1e-4)
        probabilities[LABEL_SET.index(label)] = 1.0
        decoder.push(probabilities)
    assert decoder.lines() == [["the"], ["cat"], ["the"]]
    assert decoder.words() == ["the", "cat", "the"]


def test_unlikely_backspace_cannot_delete_a_letter():
    from typing_by_ear.beam import BeamDecoder, DecoderSettings

    doubtful = np.full(len(LABEL_SET), 1e-4)
    doubtful[LABEL_SET.index("q")] = 0.02
    doubtful[LABEL_SET.index("backspace")] = 0.1
    sure = np.full(len(LABEL_SET), 1e-4)
    sure[LABEL_SET.index("t")] = 1.0
    for minimum, expected_length in ((0.0, 0), (0.2, 2)):
        decoder = BeamDecoder(WORDS, DecoderSettings(min_backspace=minimum))
        decoder.push(sure)
        decoder.push(doubtful)
        assert len("".join(decoder.words())) == expected_length


def test_sentence_positions_for_diagnosis():
    from typing_by_ear.diagnose import POSITIONS, press_positions, sentence_words

    keys = ["h", "i", "space", "u", "enter", "o", "k"]
    first, rest, later, enter = POSITIONS
    assert press_positions(keys) == [first, rest, rest, later, enter, first, rest]
    assert sentence_words(keys) == (["hi", "u", "ok"], [True, False, True])
