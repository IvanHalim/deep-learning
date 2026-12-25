"""Unlabelled pretraining, a fixed-budget linear probe and generative sampling."""

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import Tensor, nn
from torch.nn import functional as F

from .data import Batch
from .training import Objective

LATENT = 16


def encoder(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, dim))


def decoder(dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.Sigmoid(),
        nn.Unflatten(1, (1, 8, 8)),
    )


def noisy(x: Tensor, sigma: float = 0.35, seed: int | None = None) -> Tensor:
    """Use a private generator for repeatable evaluation noise."""
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")
    if not sigma:
        return x
    rng = None if seed is None else torch.Generator().manual_seed(seed)
    eps = torch.randn(x.shape, dtype=x.dtype, generator=rng)
    return (x + sigma * eps).clamp(0, 1)


class Autoencoder(nn.Module):
    def __init__(self, dim: int = LATENT):
        super().__init__()
        self.encoder = encoder(dim)
        self.decoder = decoder(dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.decoder(self.encoder(x))


def reconstruction(sigma: float = 0.0) -> Objective:
    """Both clean and denoising training use the original image as the target."""

    def loss(model: nn.Module, batch: Batch) -> Tensor:
        return F.mse_loss(model(noisy(batch.x, sigma)), batch.x)

    return loss


class Contrastive(nn.Module):
    def __init__(self, dim: int = LATENT):
        super().__init__()
        self.encoder = encoder(dim)
        self.projector = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 32))

    def forward(self, x: Tensor) -> Tensor:
        return self.projector(self.encoder(x))


def nt_xent(a: Tensor, b: Tensor, temperature: float = 0.2) -> Tensor:
    """Symmetric InfoNCE on aligned views. The self-pair is never a candidate."""
    if a.ndim != 2 or a.shape != b.shape or len(a) < 2 or temperature <= 0:
        raise ValueError("Need two aligned [N,D] batches, N >= 2 and positive temperature")
    z = F.normalize(torch.cat([a, b]), dim=1)
    scores = z @ z.T / temperature
    ids = torch.arange(len(z), device=z.device)
    scores = scores.masked_fill(
        torch.eye(len(z), device=z.device, dtype=torch.bool), -torch.inf
    )
    partners = (ids + len(a)) % len(z)
    return F.cross_entropy(scores, partners)


def contrastive_loss(model: nn.Module, batch: Batch) -> Tensor:
    def view(x):
        corrupted = noisy(x, 0.14)
        return corrupted * (torch.rand_like(x) > 0.1)

    return nt_xent(model(view(batch.x)), model(view(batch.x)))


class VAE(nn.Module):
    """Diagonal Gaussian posterior with a unit Gaussian prior."""

    def __init__(self, dim: int = 2):
        super().__init__()
        self.stats = encoder(2 * dim)
        self.decoder = decoder(dim)

    def posterior(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_var = self.stats(x).chunk(2, dim=-1)
        return mean, log_var.clamp(-12, 12)

    def encoder(self, x: Tensor) -> Tensor:
        return self.posterior(x)[0]

    def forward(self, x: Tensor) -> Tensor:
        # Deterministic reconstruction for inspecting an image.
        return self.decoder(self.encoder(x))

    def terms(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Stochastic distortion and analytic KL, in nats per example."""
        mean, log_var = self.posterior(x)
        z = mean + torch.exp(0.5 * log_var) * torch.randn_like(mean)
        decoded = self.decoder(z)
        distortion = F.binary_cross_entropy(decoded, x, reduction="sum") / len(x)
        kl = 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(-1).mean()
        return distortion, kl


def vae_loss(beta: float = 1.0) -> Objective:
    if beta < 0:
        raise ValueError("beta must be nonnegative")

    def loss(model: VAE, batch: Batch) -> Tensor:
        distortion, kl = model.terms(batch.x)
        return distortion + beta * kl

    return loss


def probe(
    train_z: Tensor, labels: Tensor, ids: Tensor, test_z: Tensor, targets: Tensor
) -> float:
    """A fixed linear readout. Only the selected examples fit the scaler and readout."""
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    with threadpool_limits(limits=1):
        pipeline.fit(train_z[ids].detach().numpy(), labels[ids].numpy())
        return float(pipeline.score(test_z.detach().numpy(), targets.numpy()))
