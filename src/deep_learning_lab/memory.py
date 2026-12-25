"""Recurrent and content-addressed models for the same lookup problem."""

import math

import torch
from torch import Tensor, nn

from .data import VOCAB, Batch, match_positions


class Recurrent(nn.Module):
    def __init__(self, kind: str, width: int = 64):
        super().__init__()
        cells = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        if kind not in cells:
            raise ValueError(f"Expected one of {list(cells)}")
        self.core = cells[kind](2 * VOCAB, width, batch_first=True)
        self.readout = nn.Linear(width, VOCAB)

    def forward(self, x: Tensor) -> Tensor:
        outputs, _ = self.core(x)
        return self.readout(outputs[:, -1])


class LookupAttention(nn.Module):
    """One query attends to the memory rows. No position encoding or key labels."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.query = nn.Linear(2 * VOCAB, width, bias=False)
        self.key = nn.Linear(2 * VOCAB, width, bias=False)
        self.value = nn.Linear(2 * VOCAB, width, bias=False)
        self.readout = nn.Linear(width, VOCAB)

    def weights(self, x: Tensor) -> Tensor:
        q = self.query(x[:, -1:])  # [batch, 1, width]
        k = self.key(x[:, :-1])  # [batch, slots, width]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(k.size(-1))
        return scores.squeeze(1).softmax(-1)

    def forward(self, x: Tensor, uniform: bool = False) -> Tensor:
        values = self.value(x[:, :-1])
        if uniform:
            context = values.mean(dim=1)
        else:
            context = (self.weights(x).unsqueeze(-1) * values).sum(dim=1)
        return self.readout(context)


@torch.no_grad()
def accuracy_by_lag(model: nn.Module, data: Batch) -> dict[int, float]:
    """Lag 0 means that the correct pair immediately preceded the query."""
    model.eval()
    lag = data.x.shape[1] - 2 - match_positions(data.x)
    correct = model(data.x).argmax(-1) == data.y
    return {int(i): correct[lag == i].float().mean().item() for i in lag.unique(sorted=True)}


def input_sensitivity(model: nn.Module, batch: Batch) -> Tensor:
    """Mean norm of the true-class logit's input gradient at each step."""
    model.eval()
    x = batch.x.detach().requires_grad_()
    targets = model(x).gather(1, batch.y[:, None])
    (grad,) = torch.autograd.grad(targets.sum(), x)
    return grad.norm(dim=-1).mean(0).detach()


class TinyTransformer(nn.Module):
    """A pre-norm encoder block. Pair order is irrelevant, so positions are omitted."""

    def __init__(self, width: int = 32, heads: int = 4):
        super().__init__()
        self.embed = nn.Linear(2 * VOCAB, width)
        self.norm1 = nn.LayerNorm(width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, VOCAB))

    def forward(self, x: Tensor) -> Tensor:
        h = self.embed(x)
        z = self.norm1(h)
        h = h + self.attend(z, z, z, need_weights=False)[0]
        h = h + self.ff(self.norm2(h))
        return self.head(h[:, -1])


def query_first(batch: Batch) -> Batch:
    """Place the query before all records, keeping targets and pair order fixed."""
    return Batch(batch.x.roll(1, dims=1), batch.y)
