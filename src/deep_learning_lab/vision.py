"""Digit classifiers and controlled interventions on their inputs and targets."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .data import Batch
from .training import Objective, classification


def mlp(width: int = 80, dropout: float = 0.0) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(), nn.Linear(64, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, 10)
    )


def cnn() -> nn.Module:
    # 8x8 -> 4x4 -> 2x2. Both convolutions preserve spatial dimensions.
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 2 * 2, 10),
    )


def translate(x: Tensor, dy: int, dx: int) -> Tensor:
    """Shift down and right by signed pixel offsets, filling with black."""
    h, w = x.shape[-2:]
    if abs(dy) >= h or abs(dx) >= w:
        return torch.zeros_like(x)
    padded = F.pad(x, (abs(dx), abs(dx), abs(dy), abs(dy)))
    top, left = abs(dy) - dy, abs(dx) - dx
    return padded[..., top : top + h, left : left + w]


def augmented(model: nn.Module, batch: Batch) -> Tensor:
    """Keep half the samples clean. Shift each remaining sample one cardinal step."""
    x = batch.x.clone()
    choices = torch.randint(8, (len(x),))
    for i, (dy, dx) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
        selected = choices == i
        x[selected] = translate(x[selected], dy, dx)
    return classification(model, Batch(x, batch.y))


def distillation(teacher: nn.Module, temperature: float = 3.0, alpha: float = 0.7) -> Objective:
    """Blend hard-label cross-entropy with KL(teacher || student) on softened logits."""
    if temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError("temperature must be positive and alpha must be in [0, 1]")
    teacher.eval()

    def objective(student: nn.Module, batch: Batch) -> Tensor:
        logits = student(batch.x)
        with torch.no_grad():
            target = (teacher(batch.x) / temperature).softmax(-1)
        divergence = F.kl_div(
            (logits / temperature).log_softmax(-1), target, reduction="batchmean"
        )
        return (1 - alpha) * F.cross_entropy(
            logits, batch.y
        ) + alpha * temperature**2 * divergence

    return objective


@torch.no_grad()
def occlusion_map(model: nn.Module, image: Tensor, label: int, patch: int = 2) -> Tensor:
    """Probability lost when a black square covers each possible patch."""
    model.eval()
    h, w = image.shape[-2:]
    if image.ndim != 3 or not 1 <= patch <= min(h, w):
        raise ValueError("Expected one CHW image and a patch that fits it")
    shape = (h - patch + 1, w - patch + 1)
    masked = image.repeat(shape[0] * shape[1], 1, 1, 1)
    for i in range(shape[0]):
        for j in range(shape[1]):
            masked[i * shape[1] + j, :, i : i + patch, j : j + patch] = 0
    before = model(image.unsqueeze(0)).softmax(-1)[0, label]
    after = model(masked).softmax(-1)[:, label]
    return (before - after).reshape(shape)
