"""Loading segmented datasets, train/test splits and accuracy metrics."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .keys import LABEL_TO_INDEX


@dataclass
class KeystrokeDataset:
    clips: np.ndarray          # (n, samples) float32
    label_indices: np.ndarray  # (n,) int64 indices into LABEL_SET
    session_ids: np.ndarray    # (n,) str
    sample_rate_hz: int


def load_dataset(path: Path) -> KeystrokeDataset:
    with np.load(path, allow_pickle=False) as archive:
        labels = [str(label) for label in archive["labels"]]
        unknown = sorted(set(labels) - set(LABEL_TO_INDEX))
        if unknown:
            raise ValueError(f"{path} contains labels outside LABEL_SET: {unknown[:5]}")
        return KeystrokeDataset(archive["clips"].astype(np.float32),
                                np.array([LABEL_TO_INDEX[label] for label in labels], dtype=np.int64),
                                archive["session_ids"].astype(str), int(archive["sample_rate_hz"]))


BLOCK_GAP_CLIPS = 5  # clips dropped between train and test blocks so overlapping audio cannot leak


def split_indices(dataset: KeystrokeDataset, test_fraction: float = 0.2, seed: int = 0,
                  blocked_single_session: bool = True) -> tuple[np.ndarray, np.ndarray, str]:
    """Hold out the last session when there are several (an honest test); else a per-key stratified split."""
    sessions = list(dict.fromkeys(dataset.session_ids.tolist()))
    if len(sessions) >= 2:
        test_mask = dataset.session_ids == sessions[-1]
        return np.flatnonzero(~test_mask), np.flatnonzero(test_mask), f"held-out session '{sessions[-1]}'"
    if blocked_single_session:
        # Clips are in typing order and neighbours overlap, so a random split leaks. Train on the
        # earlier part of the session, skip a gap, and test on the final contiguous block.
        total = len(dataset.label_indices)
        test_start = int(total * (1 - test_fraction))
        return (np.arange(0, max(test_start - BLOCK_GAP_CLIPS, 0)), np.arange(test_start, total),
                f"final {test_fraction:.0%} of one session, contiguous (time-blocked)")
    generator = np.random.default_rng(seed)
    train_indices, test_indices = [], []
    for label_index in np.unique(dataset.label_indices):
        members = generator.permutation(np.flatnonzero(dataset.label_indices == label_index))
        test_count = int(round(len(members) * test_fraction)) if len(members) >= 5 else 0
        test_indices.extend(members[:test_count])
        train_indices.extend(members[test_count:])
    return np.array(sorted(train_indices)), np.array(sorted(test_indices)), f"stratified {test_fraction:.0%} split (one session)"


def top_k_accuracy(class_probabilities: np.ndarray, true_indices: np.ndarray, k: int) -> float:
    if not len(true_indices):
        return float("nan")
    top_k = np.argsort(-class_probabilities, axis=1)[:, :k]
    return float(np.mean(np.any(top_k == true_indices[:, None], axis=1)))


def majority_class_accuracy(dataset: KeystrokeDataset, train_indices: np.ndarray, test_indices: np.ndarray) -> float:
    """Top-1 accuracy of always predicting the most common training label: the floor to beat."""
    if not len(test_indices):
        return float("nan")
    most_common = np.bincount(dataset.label_indices[train_indices]).argmax()
    return float(np.mean(dataset.label_indices[test_indices] == most_common))
