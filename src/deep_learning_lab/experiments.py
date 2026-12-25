"""Recipes shared by the notebooks and command line.

The study functions reserve the test set for reporting. During exploration,
pass evaluation="val" or work directly with fit() and the validation partition.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from .data import Batch, Splits, digits, few_shot_indices, match_positions, recall_data
from .features import (
    LATENT,
    VAE,
    Autoencoder,
    Contrastive,
    contrastive_loss,
    noisy,
    probe,
    reconstruction,
    vae_loss,
)
from .memory import LookupAttention, Recurrent, TinyTransformer, accuracy_by_lag, query_first
from .training import Config, History, accuracy, classification, fit, parameter_count, seed_all
from .vision import augmented, cnn, distillation, mlp, translate

Evaluation = Literal["val", "test"]
VISION = Config(epochs=24, lr=0.004)
MEMORY = Config(epochs=20, batch_size=128, lr=0.008, clip_norm=1.0, patience=None)
FEATURES = Config(epochs=30, batch_size=64, lr=0.003)
FIVE_SHOT = 5


@dataclass
class Result:
    name: str
    metrics: dict[str, float]
    model: nn.Module | None = None
    history: History | None = None
    config: Config | None = None

    @property
    def parameters(self) -> int | None:
        return None if self.model is None else parameter_count(self.model)


def _evaluation(data: Splits, which: Evaluation) -> Batch:
    if which not in ("val", "test"):
        raise ValueError("evaluation must be 'val' or 'test'")
    return data.val if which == "val" else data.test


def vision_study(
    seed: int, quick: bool = False, evaluation: Evaluation = "test"
) -> Iterator[Result]:
    """Paired shift, augmentation and teacher interventions."""
    data = digits()
    target = _evaluation(data, evaluation)
    shifted = Batch(translate(target.x, 0, 1), target.y)
    config = replace(VISION, epochs=2) if quick else VISION
    teacher = None
    for name in ("linear", "mlp", "cnn", "cnn_aug", "student", "distilled"):
        seed_all(seed)
        objective = classification
        if name == "linear":
            model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
        elif name == "mlp":
            model = mlp()
        elif name in ("cnn", "cnn_aug"):
            model = cnn()
            if name == "cnn_aug":
                objective = augmented
        else:
            model = mlp(width=16)
            if name == "distilled":
                objective = distillation(teacher)
        history = fit(model, data.train, data.val, config, seed, objective, classification)
        if name == "cnn":
            teacher = model
        scores = {"clean_acc": accuracy(model, target), "right_acc": accuracy(model, shifted)}
        yield Result(name, scores, model, history, config)


def memory_study(
    seed: int, quick: bool = False, evaluation: Evaluation = "test"
) -> Iterator[Result]:
    """Fixed map splits. Evaluate both the training length and twice that length."""
    sizes = (512, 128, 128) if quick else (6144, 1024, 1024)
    data = recall_data(sizes=sizes)
    target = _evaluation(data, evaluation)
    longer = _evaluation(recall_data(8, (0, sizes[1], sizes[2])), evaluation)
    config = replace(MEMORY, epochs=2) if quick else MEMORY
    for name in ("rnn", "lstm", "gru", "gru_first", "attention", "transformer"):
        seed_all(seed)
        train, val, short, long = data.train, data.val, target, longer
        if name == "attention":
            model = LookupAttention()
        elif name == "transformer":
            model = TinyTransformer()
        elif name == "gru_first":
            model = Recurrent("gru")
            train, val, short, long = map(query_first, (train, val, short, long))
        else:
            model = Recurrent(name)
        history = fit(model, train, val, config, seed)
        scores = {"four_acc": accuracy(model, short), "eight_acc": accuracy(model, long)}
        if name != "gru_first":
            scores.update({f"lag_{k}_acc": v for k, v in accuracy_by_lag(model, short).items()})
        if name == "attention":
            with torch.no_grad():
                slots = model.weights(short.x).argmax(-1)
                scores["slot_acc"] = (slots == match_positions(short.x)).float().mean().item()
                pred = model(short.x, uniform=True).argmax(-1)
                scores["uniform_acc"] = (pred == short.y).float().mean().item()
        yield Result(name, scores, model, history, config)


def feature_study(
    seed: int, quick: bool = False, evaluation: Evaluation = "test"
) -> Iterator[Result]:
    """Pretrain on unlabelled digits, then reuse a single set of five labels per class."""
    data = digits()
    target = _evaluation(data, evaluation)
    corrupted = noisy(target.x, seed=810)
    ids = few_shot_indices(data.train.y, FIVE_SHOT, seed)
    config = replace(FEATURES, epochs=2) if quick else FEATURES

    def score(a, b):
        return {"probe_acc": probe(a, data.train.y, ids, b, target.y)}

    raw = score(data.train.x.flatten(1), target.x.flatten(1))
    raw["denoise_mse"] = F.mse_loss(corrupted, target.x).item()
    yield Result("pixels", raw)
    with threadpool_limits(limits=1):
        pca = PCA(n_components=LATENT, svd_solver="full")
        a = pca.fit_transform(data.train.x.flatten(1).numpy())
        b = pca.transform(target.x.flatten(1).numpy())
        recovered = pca.inverse_transform(pca.transform(corrupted.flatten(1).numpy()))
    scores = score(torch.from_numpy(a), torch.from_numpy(b))
    scores["denoise_mse"] = F.mse_loss(
        torch.from_numpy(recovered).clamp(0, 1).view_as(target.x), target.x
    ).item()
    yield Result("pca", scores)

    for name in ("random", "ae", "dae", "contrastive", "vae"):
        seed_all(seed)
        history = None
        if name == "contrastive":
            model, loss = Contrastive(), contrastive_loss
        elif name == "vae":
            model, loss = VAE(), vae_loss()
        else:
            model, loss = Autoencoder(), reconstruction(0.35 if name == "dae" else 0)
        if name != "random":
            history = fit(model, data.train, data.val, config, seed, loss)
        else:
            # Retain only the randomly initialized encoder as the control.
            model = model.encoder
        model.eval()
        with torch.no_grad():
            if name == "random":
                encode = model
            else:
                encode = model.encoder
            scores = score(encode(data.train.x), encode(target.x))
            if name in ("ae", "dae", "vae"):
                scores["denoise_mse"] = F.mse_loss(model(corrupted), target.x).item()
                scores["clean_mse"] = F.mse_loss(model(target.x), target.x).item()
        yield Result(name, scores, model, history, config if history else None)


STUDIES = {"vision": vision_study, "memory": memory_study, "features": feature_study}
