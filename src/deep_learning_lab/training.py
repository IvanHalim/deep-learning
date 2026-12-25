"""One small CPU training loop. An objective returns the mean loss of a batch."""

import math
import random
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import Batch

Objective = Callable[[nn.Module, Batch], Tensor]


def seed_all(seed: int) -> None:
    """Call before constructing a model. Small tensors run well on one CPU thread."""
    if not 0 <= seed < 2**32:
        raise ValueError("seed must fit an unsigned 32-bit integer")
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass(frozen=True)
class Config:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 0.003
    optimizer: str = "adamw"
    weight_decay: float = 0.001
    patience: int | None = 6
    clip_norm: float | None = None

    def __post_init__(self):
        if self.optimizer not in ("adamw", "sgd"):
            raise ValueError("optimizer must be 'adamw' or 'sgd'")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("lr must be positive and weight_decay nonnegative")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be positive or None")
        if self.clip_norm is not None and self.clip_norm <= 0:
            raise ValueError("clip_norm must be positive or None")


@dataclass
class History:
    train: list[float]
    val: list[float]
    best_epoch: int

    @property
    def best_loss(self):
        return self.val[self.best_epoch - 1]


def classification(model: nn.Module, batch: Batch) -> Tensor:
    return F.cross_entropy(model(batch.x), batch.y)


def batches(n: int, size: int, rng: torch.Generator):
    """Merge a trailing singleton with the previous batch for contrastive losses."""
    ids = torch.randperm(n, generator=rng)
    for start in range(0, n, size):
        stop = start + size
        if stop == n - 1:
            yield ids[start:]
            break
        yield ids[start:stop]


@torch.no_grad()
def evaluate_loss(model: nn.Module, data: Batch, objective: Objective, seed: int) -> float:
    """Replay the same validation corruptions, without advancing the training RNG."""
    model.eval()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return float(objective(model, data))


def fit(
    model: nn.Module,
    train: Batch,
    val: Batch,
    config: Config,
    seed: int,
    objective: Objective = classification,
    validation: Objective | None = None,
) -> History:
    """Fit in place and restore the lowest validation loss (epochs start at 1).

    Validation uses a single batch because the datasets here are deliberately
    small. The optional validation objective lets us apply augmentation or a
    teacher only during training.
    """
    if not len(train) or not len(val):
        raise ValueError("Training and validation must both have samples")
    rng = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    if config.optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=config.lr, momentum=0.9, weight_decay=config.weight_decay
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )

    best = math.inf
    history = History([], [], 0)
    for epoch in range(1, config.epochs + 1):
        model.train()
        total = 0.0
        for ids in batches(len(train), config.batch_size, rng):
            opt.zero_grad(set_to_none=True)
            loss = objective(model, train.take(ids))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in epoch {epoch}")
            loss.backward()
            if config.clip_norm is not None:
                nn.utils.clip_grad_norm_(
                    model.parameters(), config.clip_norm, error_if_nonfinite=True
                )
            opt.step()
            total += loss.item() * len(ids)
        score = evaluate_loss(model, val, validation or objective, seed + 1)
        if not math.isfinite(score):
            raise FloatingPointError(f"Non-finite validation loss in epoch {epoch}")
        history.train.append(total / len(train))
        history.val.append(score)
        if score < best:
            best = score
            history.best_epoch = epoch
            state = deepcopy(model.state_dict())
        elif config.patience is not None and epoch - history.best_epoch >= config.patience:
            break
    model.load_state_dict(state)
    model.eval()
    return history


@torch.no_grad()
def accuracy(model: nn.Module, batch: Batch) -> float:
    model.eval()
    return (model(batch.x).argmax(-1) == batch.y).float().mean().item()


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
