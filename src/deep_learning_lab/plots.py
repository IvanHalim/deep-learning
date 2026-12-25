"""Shared plotting helpers for notebooks and saved experiment reports."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

INK = "#162e46"
BLUE = "#2565b0"
TEAL = "#007f73"
ORANGE = "#ca512f"
GOLD = "#b57b06"
VIOLET = "#7658ad"
COLORS = (BLUE, TEAL, ORANGE, VIOLET, GOLD, "#61788a")


def style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.prop_cycle": plt.cycler(color=COLORS),
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.titlepad": 11,
            "text.color": INK,
            "axes.edgecolor": "#bfccd6",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#44576a",
            "ytick.color": "#44576a",
            "grid.color": "#dce5ed",
            "axes.axisbelow": True,
            "legend.frameon": False,
            "font.size": 10,
            "image.interpolation": "nearest",
        }
    )


def history_plot(ax, history, title="Cross-entropy"):
    epochs = np.arange(1, len(history.val) + 1)
    ax.plot(epochs, history.train, label="Train")
    ax.plot(epochs, history.val, label="Validation")
    ax.scatter(
        history.best_epoch, history.best_loss, color=ORANGE, s=36, label="Restored", zorder=3
    )
    ax.set(title=title, xlabel="Epoch", ylabel="Loss")
    ax.grid(axis="y")
    ax.legend()


def image_rows(rows, columns=7):
    """Display matched examples with a fixed 0–1 grayscale mapping."""
    fig, axes = plt.subplots(
        len(rows),
        columns,
        squeeze=False,
        figsize=(1.08 * columns, 1.08 * len(rows)),
        layout="constrained",
    )
    for line, (name, images) in zip(axes, rows.items(), strict=True):
        for ax, image in zip(line, images[:columns], strict=True):
            ax.imshow(image.detach().squeeze().numpy(), cmap="gray_r", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
        line[0].set_ylabel(name, rotation=0, ha="right", va="center", labelpad=8)
    return fig


PANELS = {
    "vision": (
        "Handwritten digits",
        ("clean_acc", "right_acc"),
        ("Centered", "One pixel right"),
    ),
    "memory": ("Associative recall", ("four_acc", "eight_acc"), ("4 pairs", "8 pairs")),
    "features": ("Fifty-label readout", ("probe_acc",), ("Linear probe",)),
}
NAMES = {
    "linear": "Linear",
    "mlp": "MLP",
    "cnn": "CNN",
    "cnn_aug": "CNN + shifts",
    "student": "Small MLP",
    "distilled": "Distilled MLP",
    "rnn": "RNN",
    "lstm": "LSTM",
    "gru": "GRU",
    "gru_first": "GRU, query first",
    "attention": "Attention",
    "transformer": "Transformer",
    "pixels": "Pixels · 64",
    "pca": "PCA · 16",
    "random": "Random · 16",
    "ae": "AE · 16",
    "dae": "Denoising · 16",
    "contrastive": "Contrastive · 16",
    "vae": "VAE · 2",
}


def comparison(rows, path):
    """Horizontal paired dots, with a fixed 0–100% axis in each study."""
    style()
    studies = list(dict.fromkeys(r["study"] for r in rows))
    n_seeds = len({r["seed"] for r in rows})
    fig, panels = plt.subplots(1, len(studies), squeeze=False, figsize=(5 * len(studies), 4.9))
    for ax, study in zip(panels[0], studies, strict=True):
        title, metrics, labels = PANELS[study]
        subset = [r for r in rows if r["study"] == study]
        names = list(dict.fromkeys(r["name"] for r in subset))
        for i, name in enumerate(names):
            block = [r for r in subset if r["name"] == name]
            means = [np.mean([r["metrics"][key] for r in block]) * 100 for key in metrics]
            levels = [i - 0.14, i + 0.14] if len(means) == 2 else [i]
            ax.plot(means, levels, color="#c1d1de", lw=2, zorder=1)
            for j, x in enumerate(means):
                ax.scatter(
                    x,
                    levels[j],
                    s=60,
                    marker=["o", "D"][j],
                    color=[BLUE, ORANGE][j],
                    edgecolor="white",
                    linewidth=0.7,
                    zorder=3,
                )
        ax.set(
            yticks=range(len(names)),
            yticklabels=[NAMES[n] for n in names],
            xticks=range(0, 101, 25),
            xlim=(-3, 103),
            ylim=(len(names) - 0.5, -1.2),
            xlabel="Accuracy (%)",
        )
        ax.set_title(title, loc="left", fontsize=14)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=9)
        legend = [
            Line2D(
                [0],
                [0],
                color=[BLUE, ORANGE][j],
                ls="",
                marker=["o", "D"][j],
                label=legend_item,
            )
            for j, legend_item in enumerate(labels)
        ]
        ax.legend(
            handles=legend,
            ncol=2,
            loc="upper left",
            borderaxespad=0,
            handletextpad=0.2,
            columnspacing=0.8,
            fontsize=9,
        )
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=2)
    suffix = f"Mean across {n_seeds} seeds" if n_seeds > 1 else "One seed"
    fig.text(
        0.02, 0.03, f"{suffix}   /   Held-out examples   /   CPU", color="#56687d", fontsize=9
    )
    fig.savefig(path, dpi=155, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
