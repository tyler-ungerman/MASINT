"""Generic English language model: word unigrams + bigrams, with a character trigram for unknown words.

Nothing here is built from `prompts.py`: unigrams come from the `wordfreq` package and bigram counts
from Peter Norvig's web-corpus table (https://norvig.com/ngrams/), downloaded once into data/lm/.
All scores are natural log probabilities.
"""

import math
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

BIGRAM_URL = "https://norvig.com/ngrams/count_2w.txt"
SENTENCE_START = "<s>"
VOCABULARY_SIZE = 60_000
BIGRAM_WEIGHT = 0.7
OOV_LOG_PROBABILITY = math.log(2e-3)   # chance that a typed word is outside the vocabulary
NUMBER_LOG_PROBABILITY = math.log(5e-3)


def bigram_path() -> Path:
    return Path(os.environ.get("TYPING_BY_EAR_LM", "data/lm")) / "count_2w.txt"


def ensure_bigrams(path: Path) -> Path:
    if not path.exists():
        print(f"Downloading English bigram counts (5 MB) to {path} ...")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(BIGRAM_URL, partial)
        partial.rename(path)
    return path


class LanguageModel:
    def __init__(self, unigrams: dict[str, float], bigrams: dict[str, dict[str, float]] | None = None):
        """`unigrams`: word -> probability. `bigrams`: previous word -> {word: count}."""
        self.unigrams = unigrams
        self.bigrams = bigrams or {}
        self.context_totals = {previous: sum(following.values()) for previous, following in self.bigrams.items()}
        self.prefix_best: dict[str, float] = {}
        self._by_prefix_length: dict[int, dict[str, list[str]]] = {}
        characters: dict[str, float] = {}
        for word, probability in unigrams.items():
            log_probability = math.log(probability)
            for length in range(1, len(word) + 1):
                prefix = word[:length]
                if log_probability > self.prefix_best.get(prefix, -math.inf):
                    self.prefix_best[prefix] = log_probability
            padded = "^^" + word + "$"
            for end in range(3, len(padded) + 1):
                trigram = padded[end - 3:end]
                characters[trigram] = characters.get(trigram, 0.0) + probability
        context_mass: dict[str, float] = {}
        for trigram, mass in characters.items():
            context_mass[trigram[:2]] = context_mass.get(trigram[:2], 0.0) + mass
        self.character_log = {trigram: math.log(0.99 * mass / context_mass[trigram[:2]] + 0.01 / 27)
                              for trigram, mass in characters.items()}

    def _character_log_probability(self, text: str) -> float:
        padded = "^^" + text
        fallback = math.log(0.01 / 27)
        return sum(self.character_log.get(padded[end - 3:end], fallback) for end in range(3, len(padded) + 1))

    def word(self, word: str, previous: str = SENTENCE_START) -> float:
        """Log probability of a finished word following `previous`."""
        if any(character.isdigit() for character in word):
            return NUMBER_LOG_PROBABILITY + len(word) * math.log(0.1)
        unigram = self.unigrams.get(word)
        if unigram is None:
            return OOV_LOG_PROBABILITY + self._character_log_probability(word + "$")
        total = self.context_totals.get(previous)
        if not total:
            return math.log(unigram)
        bigram = self.bigrams[previous].get(word, 0.0) / total
        return math.log(BIGRAM_WEIGHT * bigram + (1 - BIGRAM_WEIGHT) * unigram)

    def complete(self, partial: str, previous: str = SENTENCE_START) -> str | None:
        """Most likely word starting with `partial`, for display only: it was not heard."""
        if not partial or partial not in self.prefix_best:
            return None
        if len(partial) not in self._by_prefix_length:
            table: dict[str, list[str]] = {}
            for word in self.unigrams:
                if len(word) > len(partial):
                    table.setdefault(word[:len(partial)], []).append(word)
            self._by_prefix_length[len(partial)] = table
        candidates = self._by_prefix_length[len(partial)].get(partial)
        return max(candidates, key=lambda word: self.word(word, previous)) if candidates else None

    def prefix(self, partial: str) -> float:
        """Optimistic score for an unfinished word, used only to rank hypotheses fairly."""
        if not partial:
            return 0.0
        if any(character.isdigit() for character in partial):
            return NUMBER_LOG_PROBABILITY + len(partial) * math.log(0.1)
        best = self.prefix_best.get(partial)
        return best if best is not None else OOV_LOG_PROBABILITY + self._character_log_probability(partial)


@lru_cache(maxsize=1)
def english_model() -> LanguageModel:
    """The default model. Needs `wordfreq` (the `decode` extra); fetches the bigram table on first use."""
    from wordfreq import top_n_list, word_frequency

    unigrams = {word: word_frequency(word, "en") for word in top_n_list("en", VOCABULARY_SIZE)
                if word.isascii() and word.isalpha()}
    bigrams: dict[str, dict[str, float]] = {}
    with open(ensure_bigrams(bigram_path()), encoding="utf-8") as table:
        for line in table:
            pair, count = line.rstrip("\n").split("\t")
            previous, word = pair.split(" ")
            previous, word = previous.lower(), word.lower()
            if word in unigrams:
                following = bigrams.setdefault(previous, {})
                following[word] = following.get(word, 0.0) + float(count)
    return LanguageModel(unigrams, bigrams)
