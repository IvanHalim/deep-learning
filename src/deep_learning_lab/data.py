"""Offline data. Keep the digit split fixed when changing the training seed."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import Tensor

SPLIT_SEED = 31415
MAP_SEED = 27182
VOCAB = 8


@dataclass(frozen=True)
class Batch:
    x: Tensor
    y: Tensor
    ids: Tensor | None = None

    def __len__(self) -> int:
        return len(self.x)

    def take(self, index) -> "Batch":
        ids = self.ids[index] if self.ids is not None else None
        return Batch(self.x[index], self.y[index], ids)


class Splits(NamedTuple):
    train: Batch
    val: Batch
    test: Batch


def digits() -> Splits:
    """Return stratified 70/15/15 partitions, NCHW, fixed pixel scaling."""
    images, labels = load_digits(return_X_y=True)
    x = torch.as_tensor(images, dtype=torch.float32).reshape(-1, 1, 8, 8) / 16
    data = Batch(x, torch.as_tensor(labels, dtype=torch.long), torch.arange(len(x)))
    train, rest = train_test_split(
        np.arange(len(data)), stratify=labels, test_size=0.3, random_state=SPLIT_SEED
    )
    val, test = train_test_split(
        rest, stratify=labels[rest], test_size=0.5, random_state=SPLIT_SEED + 1
    )
    return Splits(*(data.take(ids) for ids in (train, val, test)))


def few_shot_indices(labels: Tensor, per_class: int, seed: int) -> Tensor:
    """Indices for a reproducible, class-balanced label budget."""
    if per_class < 1:
        raise ValueError("per_class must be positive")
    rng = torch.Generator().manual_seed(seed)
    chosen = []
    for label in labels.unique(sorted=True):
        ids = torch.where(labels == label)[0]
        if len(ids) < per_class:
            raise ValueError(f"Only {len(ids)} examples of class {int(label)}")
        chosen.append(ids[torch.randperm(len(ids), generator=rng)[:per_class]])
    return torch.cat(chosen)


def recall_data(
    length: int = 4,
    sizes: tuple[int, int, int] = (6144, 1024, 1024),
    seed: int = MAP_SEED,
) -> Splits:
    """Sample distinct key-value maps, then append a query with a blank value.

    Each record is two one-hot vectors concatenated along the feature axis.
    A canonical signature excludes the query and row order. This prevents the
    same dictionary reappearing under a different permutation in another split.
    """
    if not 4 <= length <= VOCAB:
        raise ValueError(f"length must be between 4 and {VOCAB}")
    if len(sizes) != 3 or min(sizes) < 0 or not 1 <= sum(sizes) <= 20000:
        raise ValueError("Supply three nonnegative split sizes totalling 1 to 20000")
    rng = np.random.default_rng(seed)
    count = sum(sizes)
    keys = np.empty((count, length), dtype=np.int64)
    values = np.empty_like(keys)
    seen = set()
    row = 0
    while row < count:
        # Permute without replacement, so a value identifies one unique slot.
        k = rng.permutation(VOCAB)[:length]
        v = rng.permutation(VOCAB)[:length]
        signature = tuple(sorted((k * VOCAB + v).tolist()))
        if signature in seen:
            continue
        seen.add(signature)
        keys[row], values[row] = k, v
        row += 1

    rows = np.arange(count)
    pos = rng.integers(length, size=count)
    eye = np.eye(VOCAB, dtype=np.float32)
    x = np.zeros((count, length + 1, 2 * VOCAB), dtype=np.float32)
    x[:, :-1, :VOCAB] = eye[keys]
    x[:, :-1, VOCAB:] = eye[values]
    x[:, -1, :VOCAB] = eye[keys[rows, pos]]
    y = values[rows, pos]
    a, b, _ = sizes
    data = Batch(torch.from_numpy(x), torch.from_numpy(y))
    return Splits(
        data.take(slice(a)), data.take(slice(a, a + b)), data.take(slice(a + b, None))
    )


def match_positions(x: Tensor) -> Tensor:
    """Find the true slot for analysis. No model is given these positions."""
    return (x[:, :-1, :VOCAB] * x[:, -1:, :VOCAB]).sum(-1).argmax(-1)
