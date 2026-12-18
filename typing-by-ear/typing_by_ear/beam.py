"""Beam search over a sequence of clicks: every click may be a letter, a space, enter or backspace.

Score = acoustic log probability + lm_weight * language-model log probability + word_bonus per word.
Because space is a branch and not a decision, a missed or extra space can be repaired by the words
around it. Clicks arrive one at a time (`push`), so the same decoder runs live.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .keys import BACKSPACE_LABEL, ENTER_LABEL, LABEL_SET, LABEL_TO_INDEX, SPACE_LABEL
from .lm import SENTENCE_START, LanguageModel

CHARACTER_INDICES = [index for index, label in enumerate(LABEL_SET) if len(label) == 1]


@dataclass(frozen=True)
class DecoderSettings:
    lm_weight: float = 0.6             # these three were tuned on one session and reported on another
    word_bonus: float = 0.0
    min_backspace: float = 0.0       # backspace is only considered when this likely
    smoothing: float = 1e-4          # floor on per-key probabilities: one confident mistake is not fatal
    beam_width: int = 100
    histories_per_state: int = 1     # >1 keeps alternative earlier words, for an N-best list
    characters_per_click: int = 25
    detection_weight: float = 0.0    # >0 lets the decoder drop a doubtful detection as a false alarm


class WordNode(NamedTuple):
    previous: "WordNode | None"
    word: str
    language_score: float            # what committing this word added, so backspace can take it back
    context: str                     # the word before it, as the language model saw it


class Hypothesis(NamedTuple):
    words: WordNode | None
    partial: str
    context: str
    score: float


class BeamDecoder:
    def __init__(self, language_model: LanguageModel, settings: DecoderSettings = DecoderSettings()):
        self.language_model = language_model
        self.settings = settings
        self.beam = [Hypothesis(None, "", SENTENCE_START, 0.0)]

    def _rank(self, hypothesis: Hypothesis) -> float:
        return hypothesis.score + self.settings.lm_weight * self.language_model.prefix(hypothesis.partial)

    def _commit(self, hypothesis: Hypothesis, score: float, next_context: str | None = None) -> Hypothesis:
        """End the current word; `next_context` overrides the bigram context (enter starts a sentence)."""
        word = hypothesis.partial
        if not word:
            return Hypothesis(hypothesis.words, "", next_context or hypothesis.context, score)
        language_score = (self.settings.lm_weight * self.language_model.word(word, hypothesis.context)
                          + self.settings.word_bonus)
        node = WordNode(hypothesis.words, word, language_score, hypothesis.context)
        return Hypothesis(node, "", next_context or word, score + language_score)

    def push(self, probabilities: np.ndarray, detection_probability: float = 1.0) -> None:
        """Extend every hypothesis with one click's probabilities over LABEL_SET."""
        log_probabilities = np.log(probabilities + self.settings.smoothing)
        order = np.argsort(-probabilities[CHARACTER_INDICES])[:self.settings.characters_per_click]
        characters = [(LABEL_SET[CHARACTER_INDICES[position]], float(log_probabilities[CHARACTER_INDICES[position]]))
                      for position in order]
        space = float(log_probabilities[LABEL_TO_INDEX[SPACE_LABEL]])
        enter = float(log_probabilities[LABEL_TO_INDEX[ENTER_LABEL]])
        backspace = float(log_probabilities[LABEL_TO_INDEX[BACKSPACE_LABEL]])

        candidates: dict[tuple, list[tuple[float, Hypothesis]]] = {}
        doubt = self.settings.detection_weight
        real = doubt * float(np.log(min(detection_probability, 0.999)))
        false_alarm = doubt * float(np.log(1 - min(detection_probability, 0.999)))

        def offer(hypothesis: Hypothesis) -> None:
            key = (hypothesis.words.word if hypothesis.words else None, hypothesis.partial, hypothesis.context)
            rank = self._rank(hypothesis)
            kept = candidates.setdefault(key, [])
            for position, (other_rank, other) in enumerate(kept):
                if other.words == hypothesis.words:          # same reading, keep its better score
                    if rank > other_rank:
                        kept[position] = (rank, hypothesis)
                    return
            kept.append((rank, hypothesis))
            if len(kept) > self.settings.histories_per_state:
                kept.remove(min(kept, key=lambda item: item[0]))

        for hypothesis in self.beam:
            if doubt:
                offer(hypothesis._replace(score=hypothesis.score + false_alarm))
                hypothesis = hypothesis._replace(score=hypothesis.score + real)
            for character, value in characters:
                offer(Hypothesis(hypothesis.words, hypothesis.partial + character, hypothesis.context,
                                 hypothesis.score + value))
            offer(self._commit(hypothesis, hypothesis.score + space))
            offer(self._commit(hypothesis, hypothesis.score + enter, SENTENCE_START))
            if probabilities[LABEL_TO_INDEX[BACKSPACE_LABEL]] < self.settings.min_backspace:
                continue
            if hypothesis.partial:
                offer(hypothesis._replace(partial=hypothesis.partial[:-1], score=hypothesis.score + backspace))
            elif hypothesis.words:  # deleting the space re-opens the previous word
                node = hypothesis.words
                offer(Hypothesis(node.previous, node.word, node.context,
                                 hypothesis.score + backspace - node.language_score))
            else:
                offer(hypothesis._replace(score=hypothesis.score + backspace))
        ranked = sorted((item for kept in candidates.values() for item in kept), key=lambda item: -item[0])
        self.beam = [hypothesis for _, hypothesis in ranked[:self.settings.beam_width]]

    @staticmethod
    def _read(hypothesis: Hypothesis) -> list[str]:
        collected = [hypothesis.partial] if hypothesis.partial else []
        node = hypothesis.words
        while node:
            collected.append(node.word)
            node = node.previous
        return collected[::-1]

    def words(self) -> list[str]:
        """Best reading so far; the last entry may still be an unfinished word."""
        return self._read(max(self.beam, key=self._rank))

    def lines(self) -> list[list[str]]:
        """Best reading split where it heard Enter (or `new_line` was called)."""
        best = max(self.beam, key=self._rank)
        pairs = [(best.partial, best.context)] if best.partial else []
        node = best.words
        while node:
            pairs.append((node.word, node.context))
            node = node.previous
        lines: list[list[str]] = []
        for word, context in reversed(pairs):
            if context == SENTENCE_START or not lines:
                lines.append([])
            lines[-1].append(word)
        return lines

    def new_line(self) -> None:
        """End the sentence without a click, for a long pause where Enter may have been missed."""
        self.beam = [self._commit(hypothesis, hypothesis.score, SENTENCE_START) for hypothesis in self.beam]

    def n_best(self, count: int = 50) -> list[tuple[list[str], float]]:
        """Distinct readings with their scores, best first. Call after `finish`."""
        readings: dict[tuple[str, ...], float] = {}
        for hypothesis in sorted(self.beam, key=self._rank, reverse=True):
            readings.setdefault(tuple(self._read(hypothesis)), self._rank(hypothesis))
            if len(readings) == count:
                break
        return [(list(words), score) for words, score in readings.items()]

    def finish(self, last_word_complete: bool = False) -> list[str]:
        """Return the best reading, including a word still being typed.

        When the audio simply stopped, that word is scored as a prefix: scoring "th" as a finished
        word costs so much that explaining the "h" away as a backspace would win. Pass
        `last_word_complete` when the clicks are known to end at a word boundary.
        """
        if last_word_complete:
            self.beam = [self._commit(hypothesis, hypothesis.score) for hypothesis in self.beam]
        return self.words()


def beam_decode(probabilities: np.ndarray, language_model: LanguageModel,
                settings: DecoderSettings = DecoderSettings()) -> list[str]:
    decoder = BeamDecoder(language_model, settings)
    for click in probabilities:
        decoder.push(click)
    return decoder.finish()
