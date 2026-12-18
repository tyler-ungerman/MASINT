"""Re-rank the beam search's N-best readings, one sentence at a time, with a local GPT-2.

The re-ranker can only choose among readings the beam search produced from the audio, and only
those within `margin` of the best, so it cannot write text the clicks do not support. Needs
`transformers` and a GPT-2 checkpoint under $DATA_ROOT/models/weights/gpt2 (`dhub pm openai-community/gpt2`).
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from .beam import BeamDecoder, DecoderSettings
from .keys import ENTER_LABEL, LABEL_TO_INDEX
from .lm import LanguageModel

PAUSE_SEC = 1.5  # a gap this long also ends a sentence, in case its enter was not heard
WEIGHT = 0.3     # of GPT-2's log probability; tuned with MARGIN on one session, reported on another
MARGIN = 8.0     # candidates scoring further below the beam's best are not supported by the audio


def split_sentences(probabilities: np.ndarray, times_sec: np.ndarray) -> list[list[int]]:
    """Click indices grouped into sentences: cut after a click heard as enter, or at a long pause."""
    sentences, current = [], []
    heard_enter = probabilities.argmax(axis=1) == LABEL_TO_INDEX[ENTER_LABEL]
    for index in range(len(probabilities)):
        if current and times_sec[index] - times_sec[current[-1]] > PAUSE_SEC:
            sentences.append(current)
            current = []
        current.append(index)
        if heard_enter[index]:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


@dataclass
class Candidates:
    readings: list[list[str]]
    scores: np.ndarray  # beam-search scores, best first


def sentence_candidates(probabilities: np.ndarray, times_sec: np.ndarray, language_model: LanguageModel,
                        settings: DecoderSettings, detection_probabilities: np.ndarray | None = None,
                        count: int = 50) -> list[Candidates]:
    results = []
    for clicks in split_sentences(probabilities, times_sec):
        decoder = BeamDecoder(language_model, settings)
        for index in clicks:
            decoder.push(probabilities[index],
                         1.0 if detection_probabilities is None else float(detection_probabilities[index]))
        decoder.finish(last_word_complete=True)
        best = decoder.n_best(count)
        results.append(Candidates([words for words, _ in best], np.array([score for _, score in best])))
    return results


def choose(candidates: Candidates, language_scores: np.ndarray, weight: float, margin: float) -> list[str]:
    supported = candidates.scores >= candidates.scores[0] - margin
    totals = np.where(supported, candidates.scores + weight * language_scores, -np.inf)
    return candidates.readings[int(np.argmax(totals))]


def model_directory() -> Path:
    return Path(os.environ.get("DATA_ROOT", Path.home() / "data")) / "models" / "weights" / "gpt2"


@lru_cache(maxsize=1)
def gpt2_scorer() -> Callable[[list[str]], np.ndarray]:
    """Natural-log probability of each sentence under local GPT-2."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = model_directory()
    if not directory.exists():
        raise FileNotFoundError(f"No GPT-2 at {directory}. Run: dhub pm openai-community/gpt2")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True).eval()
    end = tokenizer.eos_token_id

    def score(sentences: list[str]) -> np.ndarray:
        encoded = [[end] + tokenizer(sentence).input_ids + [end] for sentence in sentences]
        width = max(map(len, encoded))
        inputs = torch.tensor([ids + [end] * (width - len(ids)) for ids in encoded])
        lengths = torch.tensor([len(ids) for ids in encoded])
        with torch.no_grad():
            log_probabilities = torch.log_softmax(model(inputs).logits[:, :-1], dim=-1)
        picked = log_probabilities.gather(2, inputs[:, 1:, None]).squeeze(2)
        mask = torch.arange(width - 1)[None] < (lengths - 1)[:, None]
        return (picked * mask).sum(dim=1).numpy()

    return score
