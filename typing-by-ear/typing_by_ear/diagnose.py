"""Where does a session go wrong? Splits results by position in the sentence. Inference only, no training.

A sentence starts after Enter. Use a session the model was not trained on, or the numbers flatter it.
"""

from difflib import SequenceMatcher

import numpy as np

from . import detector
from .decode import true_words
from .keys import ENTER_LABEL, LABEL_TO_INDEX, SPACE_LABEL
from .lm import LanguageModel
from .pipeline import MATCH_TOLERANCE, LabelledAudio, TrainedBundle, clip_features, transcribe

PAUSE_SEC = 1.0
POSITIONS = ("first key of a sentence", "rest of the first word", "later words", "the Enter key")


def press_positions(keys: list[str]) -> list[str]:
    positions, at_start, in_first_word = [], True, True
    for key in keys:
        if key == ENTER_LABEL:
            positions.append(POSITIONS[3])
            at_start, in_first_word = True, True
            continue
        positions.append(POSITIONS[0] if at_start else POSITIONS[1] if in_first_word else POSITIONS[2])
        at_start = False
        if key == SPACE_LABEL:
            in_first_word = False
    return positions


def sentence_words(keys: list[str]) -> tuple[list[str], list[bool]]:
    """Typed words, each flagged if it opens a sentence."""
    words, opens, current = [], [], []
    for key in keys + [ENTER_LABEL]:
        if key != ENTER_LABEL:
            current.append(key)
            continue
        sentence = true_words([item for item in current if item in LABEL_TO_INDEX])
        words += sentence
        opens += [index == 0 for index in range(len(sentence))]
        current = []
    return words, opens


def diagnose(bundle: TrainedBundle, session: LabelledAudio, language_model: LanguageModel) -> str:
    transcript = transcribe(bundle, session.audio, language_model)
    found = np.array([press.sample for press in transcript.presses])
    found_for = dict(detector.match_events(session.presses, found, MATCH_TOLERANCE))
    guesses = bundle.press_probabilities(clip_features(session.audio, found)).argmax(axis=1)
    positions = press_positions(session.keys)
    gaps = np.diff(session.presses, prepend=-10 * detector.SAMPLE_RATE_HZ) / detector.SAMPLE_RATE_HZ
    lines = [f"{session.name}: {len(session.presses)} presses, {len(found)} detected"]
    groups = [(name, [i for i, position in enumerate(positions) if position == name]) for name in POSITIONS]
    groups.append((f"any key after a {PAUSE_SEC:.0f} s pause", [i for i in range(len(gaps)) if gaps[i] > PAUSE_SEC]))
    for name, members in groups:
        learnable = [i for i in members if session.keys[i] in LABEL_TO_INDEX]
        detected = [i for i in learnable if i in found_for]
        right = [i for i in detected if guesses[found_for[i]] == LABEL_TO_INDEX[session.keys[i]]]
        if learnable:
            lines.append(f"  {name:28s} n={len(learnable):4d}  detected {len(detected) / len(learnable):6.1%}  "
                         f"right key when detected {len(right) / max(len(detected), 1):6.1%}")
    typed, opens = sentence_words(session.keys)
    matched = {block.a + offset for block in SequenceMatcher(a=typed, b=transcript.words, autojunk=False)
               .get_matching_blocks() for offset in range(block.size)}
    for label, wanted in (("first word of a sentence", True), ("other words", False)):
        members = [i for i, flag in enumerate(opens) if flag == wanted]
        if members:
            lines.append(f"  decoded correctly, {label:26s} {sum(i in matched for i in members):3d}/{len(members)} "
                         f"= {sum(i in matched for i in members) / len(members):.1%}")
    return "\n".join(lines)
