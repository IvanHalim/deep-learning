"""Inspect the spatial stages and classifier of vision.cnn on paired inputs."""

import torch
from torch import Tensor, nn

from .vision import translate

# The distance between adjacent feature cells, measured in input pixels.
STRIDES = {"input": 1, "relu1": 1, "pool1": 2, "relu2": 2, "pool2": 4}


@torch.no_grad()
def cnn_trace(model: nn.Sequential, x: Tensor) -> dict[str, Tensor]:
    """Follow one forward pass, keeping post-ReLU maps, pools and logits."""
    result = {"input": x}
    stages = ("conv1", "relu1", "pool1", "conv2", "relu2", "pool2", "flatten", "logits")
    for name, layer in zip(stages, model, strict=True):
        x = layer(x)
        if name in STRIDES or name == "logits":
            result[name] = x
    return result


def alignment_error(
    original: Tensor, shifted: Tensor, dy: int, dx: int, stride: int
) -> tuple[float, float] | None:
    """Mean absolute residual across the full grid and in the overlap alone.

    Compare F(Tx) with T F(x) in shifted coordinates. Fractional feature
    offsets and pairs with no common cells have no integer-grid comparison.
    """
    if dy % stride or dx % stride:
        return None
    sy, sx = dy // stride, dx // stride
    overlap = translate(torch.ones_like(original, dtype=torch.bool), sy, sx)
    if not overlap.any():
        return None
    residual = (shifted - translate(original, sy, sx)).abs()
    return float(residual.mean()), float(residual[overlap].mean())


@torch.no_grad()
def margin_change(
    head: nn.Linear, before: Tensor, after: Tensor, target: int, rival: int
) -> tuple[float, float]:
    """Split a logit-margin change into shared and location-specific terms.

    Inputs are the last pooled CHW maps of one example. The bias cancels
    because the same two logit rows are compared in both views.
    """
    weights = (head.weight[target] - head.weight[rival]).view_as(before)
    shared = weights.mean(dim=(-2, -1), keepdim=True)
    delta = after - before
    return float((shared * delta).sum()), float(((weights - shared) * delta).sum())


def trace_plot(rows: dict[str, dict[str, Tensor]], channels: tuple[int, int]):
    """Show CHW maps on their native grids with one color scale per block."""
    import matplotlib.pyplot as plt

    titles = ["Input", "Conv 1 + ReLU", "Pool 1", "Conv 2 + ReLU", "Pool 2"]
    first, second = channels
    selected = [0, first, first, second, second]
    # Use the same scale before and after pooling and across all shown digits.
    bounds = [1.0]
    for stage, c in zip(("relu1", "relu2"), channels, strict=True):
        peak = max(float(row[stage][c].max()) for row in rows.values())
        bounds.extend([max(peak, 1e-6)] * 2)
    fig, axes = plt.subplots(
        len(rows),
        5,
        figsize=(10.2, 1.76 * len(rows) + 0.6),
        layout="constrained",
        squeeze=False,
    )
    for col, stage in enumerate(STRIDES):
        c = selected[col]
        for ax, (label, row) in zip(axes[:, col], rows.items(), strict=True):
            ax.imshow(
                row[stage][c], cmap="viridis" if col else "gray", vmin=0, vmax=bounds[col]
            )
            ax.set(xticks=[], yticks=[])
            if col == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=9)
        size = next(iter(rows.values()))[stage].shape[-1]
        suffix = f" · ch {c}" if col else ""
        axes[0, col].set_title(f"{titles[col]}\n{size} × {size}{suffix}", fontsize=10)
    for block, col in enumerate((1, 3), 1):
        fig.colorbar(
            axes[0, col].images[0],
            ax=axes[:, col : col + 2],
            orientation="horizontal",
            shrink=0.86,
            pad=0.025,
            label=f"Block {block} activation",
        )
    return fig
