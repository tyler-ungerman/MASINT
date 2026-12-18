"""Small CNN on log-mel spectrograms with augmentation. Needs the optional 'cnn' extra (PyTorch)."""

import numpy as np

from .audio_features import log_mel_spectrogram
from .dataset import KeystrokeDataset, split_indices, top_k_accuracy
from .keys import LABEL_SET


def build_model(class_count: int):
    import torch.nn as nn

    def conv_block(input_channels, output_channels):
        return nn.Sequential(nn.Conv2d(input_channels, output_channels, 3, padding=1),
                             nn.BatchNorm2d(output_channels), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(conv_block(1, 32), conv_block(32, 64), conv_block(64, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, class_count))


def augment_batch(spectrograms, generator):
    """Random time shift, one time mask and one frequency mask per example (SpecAugment-style)."""
    import torch

    augmented = spectrograms.clone()
    batch_size, _, band_count, frame_count = augmented.shape
    fill_value = augmented.min()
    for example in range(batch_size):
        shift = int(torch.randint(-2, 3, (1,), generator=generator))
        augmented[example] = torch.roll(augmented[example], shifts=shift, dims=-1)
        time_start = int(torch.randint(0, max(1, frame_count - 3), (1,), generator=generator))
        augmented[example, :, :, time_start:time_start + 3] = fill_value
        band_start = int(torch.randint(0, max(1, band_count - 8), (1,), generator=generator))
        augmented[example, :, band_start:band_start + 8, :] = fill_value
    return augmented


def pick_device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_cnn(dataset: KeystrokeDataset, epoch_count: int = 60, batch_size: int = 64, seed: int = 0,
              test_dataset: KeystrokeDataset | None = None) -> dict:
    import torch

    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    spectrograms = np.stack([log_mel_spectrogram(clip, dataset.sample_rate_hz) for clip in dataset.clips])
    if test_dataset is not None:  # cross-mic transfer
        train_indices = np.arange(len(dataset.clips))
        test_spectrograms = np.stack([log_mel_spectrogram(clip, test_dataset.sample_rate_hz) for clip in test_dataset.clips])
        test_true = test_dataset.label_indices
        split_description = "cross-mic transfer"
    else:
        train_indices, test_indices, split_description = split_indices(dataset, seed=seed)
        test_spectrograms = spectrograms[test_indices]
        test_true = dataset.label_indices[test_indices]
    feature_mean = spectrograms[train_indices].mean()
    feature_std = spectrograms[train_indices].std() + 1e-6
    inputs = torch.from_numpy((spectrograms - feature_mean) / feature_std).unsqueeze(1)
    test_inputs_all = torch.from_numpy((test_spectrograms - feature_mean) / feature_std).unsqueeze(1)
    targets = torch.from_numpy(dataset.label_indices)

    device = pick_device()
    model = build_model(len(LABEL_SET)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, total_steps=epoch_count * max(1, -(-len(train_indices) // batch_size)))
    loss_function = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    for _ in range(epoch_count):
        model.train()
        order = torch.from_numpy(train_indices)[torch.randperm(len(train_indices), generator=generator)]
        for batch_start in range(0, len(order), batch_size):
            batch = order[batch_start:batch_start + batch_size]
            batch_inputs = augment_batch(inputs[batch], generator).to(device)
            optimizer.zero_grad()
            loss = loss_function(model(batch_inputs), targets[batch].to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()

    model.eval()
    with torch.no_grad():
        probabilities = (torch.softmax(model(test_inputs_all.to(device)), dim=1).cpu().numpy()
                         if len(test_inputs_all) else np.zeros((0, len(LABEL_SET))))
    true_indices = test_true
    return {
        "model": model.cpu(),
        "normalisation": {"mean": float(feature_mean), "std": float(feature_std)},
        "split": split_description,
        "train_count": len(train_indices),
        "test_count": len(true_indices),
        "top1": top_k_accuracy(probabilities, true_indices, 1),
        "top5": top_k_accuracy(probabilities, true_indices, 5),
        "device": str(device),
    }
