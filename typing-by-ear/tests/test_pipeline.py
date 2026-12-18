import numpy as np
import pytest

from typing_by_ear.audio_features import detect_onsets, log_mel_spectrogram, mfcc_features
from typing_by_ear.baseline import train_baseline
from typing_by_ear.dataset import load_dataset, split_indices, top_k_accuracy
from typing_by_ear.keys import LABEL_SET, normalize_key_name, text_to_labels
from typing_by_ear.segment import build_dataset, segment_session, stream_times_to_samples
from typing_by_ear.session_io import load_session
from typing_by_ear.synthetic import write_synthetic_session

SAMPLE_RATE_HZ = 48_000


class FakePynputKey:
    def __init__(self, char=None, name=None):
        self.char, self.name = char, name


def test_key_names_normalise():
    assert normalize_key_name(FakePynputKey(char="A")) == "a"
    assert normalize_key_name(FakePynputKey(name="space")) == "space"
    assert text_to_labels("Hi 42!") == ["h", "i", "space", "4", "2"]
    assert len(LABEL_SET) == 39


def test_detect_onsets_finds_isolated_clicks():
    audio = 0.001 * np.random.default_rng(0).standard_normal(SAMPLE_RATE_HZ)
    click_positions = [4800, 19200, 33600]
    for position in click_positions:
        audio[position:position + 200] += 0.5 * np.hanning(200)
    onsets = detect_onsets(audio, SAMPLE_RATE_HZ)
    assert len(onsets) == 3
    assert np.all(np.abs(onsets - np.array(click_positions)) < 0.003 * SAMPLE_RATE_HZ)


def test_clock_fit_maps_stream_time_to_samples():
    clock_pairs = np.array([[0, 100.0], [48_000, 101.0], [96_000, 102.0]])
    assert stream_times_to_samples([100.5], clock_pairs, SAMPLE_RATE_HZ)[0] == pytest.approx(24_000)


def test_features_have_stable_shapes():
    clip = np.random.default_rng(1).standard_normal(int(0.15 * SAMPLE_RATE_HZ)).astype(np.float32)
    assert log_mel_spectrogram(clip, SAMPLE_RATE_HZ).shape == (64, 25)
    assert mfcc_features(clip, SAMPLE_RATE_HZ).shape == (20 * 25,)


def test_segmentation_recovers_delay_and_matches_keys(tmp_path):
    session_directory = write_synthetic_session(tmp_path / "s0", prompt_count=8, click_delay_sec=0.03, seed=3)
    clips, labels, report = segment_session(load_session(session_directory))
    assert report.delay_ms == pytest.approx(30, abs=3)
    assert report.matched_count >= 0.95 * report.labelled_key_count
    assert clips.shape == (len(labels), int(0.15 * SAMPLE_RATE_HZ))
    assert set(labels) <= set(LABEL_SET)  # enter and backspace are labelled keys now


def test_baseline_learns_synthetic_keys_across_sessions(tmp_path):
    sessions = [write_synthetic_session(tmp_path / f"s{index}", prompt_count=20, seed=index) for index in range(2)]
    build_dataset(sessions, tmp_path / "keystrokes.npz")
    dataset = load_dataset(tmp_path / "keystrokes.npz")
    train_indices, test_indices, description = split_indices(dataset)
    assert "held-out session" in description and len(test_indices) > 0
    result = train_baseline(dataset)
    assert result["top1"] > 0.9, result["top1"]


def test_top_k_accuracy():
    probabilities = np.array([[0.1, 0.7, 0.2], [0.5, 0.2, 0.3]])
    assert top_k_accuracy(probabilities, np.array([1, 2]), 1) == 0.5
    assert top_k_accuracy(probabilities, np.array([1, 2]), 2) == 1.0


def test_cnn_trains_on_synthetic_keys(tmp_path):
    pytest.importorskip("torch")
    from typing_by_ear.cnn import train_cnn

    sessions = [write_synthetic_session(tmp_path / f"s{index}", prompt_count=12, seed=index) for index in range(2)]
    build_dataset(sessions, tmp_path / "keystrokes.npz")
    result = train_cnn(load_dataset(tmp_path / "keystrokes.npz"), epoch_count=40)
    assert result["top1"] > 0.85, result["top1"]


def test_capture_prefers_built_in_mic_and_flags_bluetooth():
    from typing_by_ear.capture import is_bluetooth, resolve_device

    devices = [{"index": 0, "name": "Tyler’s AirPods"}, {"index": 2, "name": "MacBook Pro Microphone"}]
    assert resolve_device(devices, None)["index"] == 2            # built-in mic by default
    assert resolve_device(devices, "airpods")["index"] == 0       # requested by name
    assert is_bluetooth("Tyler’s AirPods") and not is_bluetooth("MacBook Pro Microphone")
    with pytest.raises(ValueError):
        resolve_device(devices, "studio mic")


def test_majority_floor():
    from typing_by_ear.dataset import KeystrokeDataset, majority_class_accuracy

    dataset = KeystrokeDataset(np.zeros((4, 10), np.float32), np.array([5, 5, 5, 1]), np.array(["s"] * 4), 48_000)
    assert majority_class_accuracy(dataset, np.array([0, 1, 3]), np.array([2, 3])) == 0.5


def test_multimic_session_loads_each_mic_and_aligns(tmp_path):
    from typing_by_ear.synthetic import write_synthetic_multimic_session
    from typing_by_ear.session_io import list_microphones

    directory = write_synthetic_multimic_session(tmp_path / "m", prompt_count=12, seed=1)
    assert sorted(list_microphones(directory)) == ["airpods", "macbook"]
    for mic, expected_delay in [("macbook", 20), ("airpods", 90)]:
        session = load_session(directory, mic)
        assert session.microphone == mic
        _, _, report = segment_session(session, 0.04)
        assert report.matched_count >= 0.9 * report.labelled_key_count, (mic, report)
        assert abs(report.delay_ms - expected_delay) < 8, (mic, report.delay_ms)


def test_v1_session_still_loads(tmp_path):
    from typing_by_ear.session_io import list_microphones

    directory = write_synthetic_session(tmp_path / "v1", prompt_count=8, seed=2)
    assert list_microphones(directory) == ["synthetic"]  # slug from input_device "synthetic"... -> "mic"? check
    session = load_session(directory)
    assert len(session.key_events) > 0


def test_import_recording_recovers_offset_and_drift(tmp_path):
    from typing_by_ear.synthetic import write_synthetic_multimic_session, write_external_recording
    from typing_by_ear.import_recording import import_recording
    from typing_by_ear.session_io import list_microphones

    directory = write_synthetic_multimic_session(tmp_path / "s", prompt_count=16, seed=4,
                                                 microphones=({"name": "MacBook Pro Microphone", "delay_sec": 0.02,
                                                               "lowpass_hz": None, "clock_offset_sec": 1000.0},))
    recording, _, _, drift_ppm = write_external_recording(tmp_path / "memo.wav", prompt_count=16, seed=4,
                                                          reference_offset_sec=1000.0, start_offset_sec=7.3, drift_ppm=120.0)
    alignment = import_recording(directory, recording, device_name="iPhone")
    # Drift and per-chunk residual are the real quality signals; the coarse correlation and the
    # absolute offset are origin-dependent and not asserted. End-to-end correctness is the match rate.
    assert abs(alignment.drift_parts_per_million - drift_ppm) < 60, alignment.drift_parts_per_million
    assert alignment.residual_ms < 5, alignment.residual_ms
    assert "iphone" in list_microphones(directory)
    _, _, report = segment_session(load_session(directory, "iphone"), 0.04)
    assert report.matched_count >= 0.85 * report.labelled_key_count, report


def test_cross_mic_transfer_runs(tmp_path):
    from typing_by_ear.synthetic import write_synthetic_multimic_session

    for index in range(2):
        write_synthetic_multimic_session(tmp_path / f"s{index}", prompt_count=14, seed=index)
    sessions = [tmp_path / f"s{index}" for index in range(2)]
    build_dataset(sessions, tmp_path / "k-macbook.npz", microphone="macbook")
    build_dataset(sessions, tmp_path / "k-airpods.npz", microphone="airpods")
    macbook = load_dataset(tmp_path / "k-macbook.npz")
    airpods = load_dataset(tmp_path / "k-airpods.npz")
    result = train_baseline(macbook, test_dataset=airpods)
    assert result["split"] == "cross-mic transfer"
    assert result["test_count"] == len(airpods.clips)
    assert result["top1"] > 1.5 / len(LABEL_SET)  # beats chance even across mics


def test_prompt_pool_is_clean_and_covers_every_key():
    from collections import Counter
    from typing_by_ear.prompts import PROMPT_SENTENCES
    counts = Counter(character for sentence in PROMPT_SENTENCES for character in sentence)
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789 ")
    assert set(counts) <= allowed
    for key in "abcdefghijklmnopqrstuvwxyz0123456789":
        assert counts[key] >= 8, key  # even j q x z and every digit appear repeatedly in the pool


def test_prompts_avoid_earlier_sessions_and_vary():
    from typing_by_ear.prompts import PROMPT_SENTENCES, prompts_for_session
    first = prompts_for_session(20, session_seed=1)
    second = prompts_for_session(20, session_seed=2, exclude=set(first))
    assert len(set(first)) == 20 and not set(first) & set(second)
    assert sum(any(c.isdigit() for c in p) for p in first) >= 6
    assert len(prompts_for_session(len(PROMPT_SENTENCES) + 5, session_seed=3)) == len(PROMPT_SENTENCES) + 5


def test_decoder_replays_backspace_and_corrects_with_dictionary():
    import numpy as np
    import pytest
    pytest.importorskip("wordfreq")
    from typing_by_ear.decode import decode, error_rates, true_words
    from typing_by_ear.keys import LABEL_TO_INDEX
    typed = ["t", "h", "x", "backspace", "e", "space", "c", "a", "t"]
    assert true_words(typed) == ["the", "cat"]
    probabilities = np.full((len(typed), len(LABEL_TO_INDEX)), 0.001)
    for row, key in enumerate(typed):
        probabilities[row, LABEL_TO_INDEX[key]] = 0.95
    probabilities[1, LABEL_TO_INDEX["h"]] = 0.2  # "h" uncertain: heard as "j" more strongly
    probabilities[1, LABEL_TO_INDEX["j"]] = 0.3
    decoded = decode(probabilities / probabilities.sum(axis=1, keepdims=True), frequency_weight=1.5)
    assert [word.raw for word in decoded] == ["tje", "cat"]
    assert [word.corrected for word in decoded] == ["the", "cat"]
    assert error_rates(["the", "cat"], ["the", "cat"]) == (0.0, 0.0)


def test_segment_always_names_datasets_by_mic(tmp_path):
    from typing_by_ear.cli import main

    write_synthetic_session(tmp_path / "sessions" / "s0", prompt_count=8)
    main(["segment", "--sessions-directory", str(tmp_path / "sessions"), "--output", str(tmp_path / "keys.npz")])
    assert [path.name for path in tmp_path.glob("*.npz")] == ["keys-synthetic.npz"]
    with pytest.raises(SystemExit, match="keys-synthetic.npz"):
        main(["train", "--dataset", str(tmp_path / "keys.npz")])


def _clicks(keys, confidence=0.9):
    probabilities = np.full((len(keys), len(LABEL_SET)), (1 - confidence) / len(LABEL_SET))
    for row, key in enumerate(keys):
        probabilities[row, LABEL_SET.index(key)] += confidence
    return probabilities


def test_beam_repairs_a_missed_space_and_replays_backspace():
    from typing_by_ear.beam import beam_decode
    from typing_by_ear.lm import LanguageModel

    model = LanguageModel({"the": 0.05, "cat": 0.01, "sat": 0.01}, {"the": {"cat": 10.0}})
    keys = ["t", "h", "e", "space", "c", "a", "x", "backspace", "t"]
    assert beam_decode(_clicks(keys), model) == ["the", "cat"]
    probabilities = _clicks(keys)
    probabilities[3] = 0.001                      # the space is heard as 'n', space a close second
    probabilities[3, LABEL_SET.index("n")] = 0.5
    probabilities[3, LABEL_SET.index("space")] = 0.3
    assert beam_decode(probabilities, model) == ["the", "cat"]
    # backspace across a space re-opens the previous word
    assert beam_decode(_clicks(["c", "a", "space", "backspace", "t"]), model) == ["cat"]
