"""Baseline classifier: flattened MFCCs -> standardise -> multinomial logistic regression."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audio_features import mfcc_features
from .dataset import KeystrokeDataset, split_indices, top_k_accuracy
from .keys import LABEL_SET


def full_probabilities(model, features: np.ndarray) -> np.ndarray:
    """predict_proba only covers classes seen in training; expand to all of LABEL_SET."""
    partial = model.predict_proba(features)
    probabilities = np.zeros((len(features), len(LABEL_SET)))
    probabilities[:, model.classes_] = partial
    return probabilities


def train_baseline(dataset: KeystrokeDataset, seed: int = 0, test_dataset: KeystrokeDataset | None = None) -> dict:
    features = np.stack([mfcc_features(clip, dataset.sample_rate_hz) for clip in dataset.clips])
    if test_dataset is not None:  # cross-mic transfer: train on all of `dataset`, test on all of `test_dataset`
        train_indices = np.arange(len(dataset.clips))
        test_features = np.stack([mfcc_features(clip, test_dataset.sample_rate_hz) for clip in test_dataset.clips])
        test_true = test_dataset.label_indices
        split_description = "cross-mic transfer"
    else:
        train_indices, test_indices, split_description = split_indices(dataset, seed=seed)
        test_features = features[test_indices]
        test_true = dataset.label_indices[test_indices]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05))
    model.fit(features[train_indices], dataset.label_indices[train_indices])
    probabilities = full_probabilities(model, test_features)
    true_indices = test_true
    return {
        "model": model,
        "split": split_description,
        "train_count": len(train_indices),
        "test_count": len(true_indices),
        "top1": top_k_accuracy(probabilities, true_indices, 1),
        "top5": top_k_accuracy(probabilities, true_indices, 5),
        "most_confused": most_confused_pairs(probabilities, true_indices),
    }


def most_confused_pairs(probabilities: np.ndarray, true_indices: np.ndarray, pair_count: int = 5) -> list[tuple[str, str, int]]:
    predicted = np.argmax(probabilities, axis=1)
    mistakes: dict[tuple[str, str], int] = {}
    for true_index, predicted_index in zip(true_indices, predicted):
        if true_index != predicted_index:
            pair = (LABEL_SET[true_index], LABEL_SET[predicted_index])
            mistakes[pair] = mistakes.get(pair, 0) + 1
    return [(true, guess, count) for (true, guess), count in sorted(mistakes.items(), key=lambda item: -item[1])[:pair_count]]
