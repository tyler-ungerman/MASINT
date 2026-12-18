"""Turn per-keystroke probabilities into text, with an optional dictionary correction.

The classifier hears one key at a time. Real attacks then use language: a word of five clicks
is far more likely to be "there" than "thrrw". This decoder:
  1. replays the predicted keys (backspace deletes, space/enter end a word),
  2. for each word, picks the dictionary word of the same length that best balances
     acoustic evidence (sum of log probabilities per key) against how common the word is.
Word boundaries come from the predicted space/enter keys, so nothing here uses the true text.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .keys import BACKSPACE_LABEL, ENTER_LABEL, LABEL_SET, LABEL_TO_INDEX, SPACE_LABEL

BOUNDARY_LABELS = (SPACE_LABEL, ENTER_LABEL)
LETTER_INDICES = {character: LABEL_TO_INDEX[character] for character in "abcdefghijklmnopqrstuvwxyz"}


@dataclass
class DecodedWord:
    raw: str        # best key per click
    corrected: str  # after dictionary correction (raw if no candidate fits)


@lru_cache(maxsize=1)
def dictionary_by_length(word_count: int = 50_000) -> dict[int, tuple[list[str], np.ndarray]]:
    """English words grouped by length, with log10 frequencies. Needs the optional `wordfreq` package."""
    from wordfreq import top_n_list, word_frequency

    grouped: dict[int, list[tuple[str, float]]] = {}
    for word in top_n_list("en", word_count):
        if word.isascii() and word.isalpha():
            grouped.setdefault(len(word), []).append((word, np.log10(word_frequency(word, "en") + 1e-12)))
    return {length: ([word for word, _ in entries], np.array([frequency for _, frequency in entries]))
            for length, entries in grouped.items()}


def split_into_words(probabilities: np.ndarray, labels: list[str] | None = None) -> list[list[int]]:
    """Group click indices into words, replaying backspaces. Uses `labels` if given (truth), else predictions."""
    keys = labels if labels is not None else [LABEL_SET[index] for index in probabilities.argmax(axis=1)]
    words, current = [], []
    for click_index, key in enumerate(keys):
        if key in BOUNDARY_LABELS:
            if current:
                words.append(current)
            current = []
        elif key == BACKSPACE_LABEL:
            if current:
                current.pop()
        else:
            current.append(click_index)
    if current:
        words.append(current)
    return words


def correct_word(word_probabilities: np.ndarray, frequency_weight: float = 1.0) -> str | None:
    """Most likely dictionary word of this length, or None if the clicks look like digits or nothing fits."""
    if word_probabilities[:, [LABEL_TO_INDEX[d] for d in "0123456789"]].sum(axis=1).mean() > 0.5:
        return None  # mostly digits: keep the raw reading
    candidates = dictionary_by_length().get(len(word_probabilities))
    if not candidates:
        return None
    words, log_frequencies = candidates
    log_probabilities = np.log(word_probabilities + 1e-6)
    letter_columns = np.array([[LETTER_INDICES[character] for character in word] for word in words])
    acoustic = log_probabilities[np.arange(len(word_probabilities)), letter_columns].sum(axis=1)
    scores = acoustic + frequency_weight * np.log(10) * log_frequencies
    return words[int(np.argmax(scores))]


def decode(probabilities: np.ndarray, frequency_weight: float = 1.0) -> list[DecodedWord]:
    decoded = []
    for clicks in split_into_words(probabilities):
        word_probabilities = probabilities[clicks]
        raw = "".join(LABEL_SET[index] for index in word_probabilities.argmax(axis=1))
        decoded.append(DecodedWord(raw, correct_word(word_probabilities, frequency_weight) or raw))
    return decoded


def true_words(labels: list[str]) -> list[str]:
    """What ended up on screen, word by word, for the same clicks (backspaces applied)."""
    return ["".join(labels[index] for index in clicks) for clicks in split_into_words(None, labels)]


def edit_distance(reference: list, hypothesis: list) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, reference_item in enumerate(reference, start=1):
        current = [i] + [0] * len(hypothesis)
        for j, hypothesis_item in enumerate(hypothesis, start=1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1,
                             previous[j - 1] + (reference_item != hypothesis_item))
        previous = current
    return previous[-1]


def error_rates(truth: list[str], words: list[str]) -> tuple[float, float]:
    """(word error rate, character error rate) of `words` against `truth`."""
    word_error = edit_distance(truth, words) / max(len(truth), 1)
    character_error = edit_distance(list(" ".join(truth)), list(" ".join(words))) / max(len(" ".join(truth)), 1)
    return word_error, character_error
