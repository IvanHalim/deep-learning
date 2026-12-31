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
    "mlp_aug": "MLP + shifts",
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


def robustness_plot(summary):
    """Compare three matched views at every offset, with a common accuracy scale."""
    from .robustness import CONDITIONS, SHIFTS, VIEWS

    style()
    data = {
        (r["subset"], r["name"], r["direction"], r["distance"], r["view"]): r for r in summary
    }
    fig, axes = plt.subplots(2, 4, figsize=(11, 7.3), sharex=True, sharey="row")
    markers = [
        ("Original", "o", BLUE),
        ("Cropped in place", "s", TEAL),
        ("Shifted", "D", ORANGE),
    ]
    for i, (subset, label) in enumerate([("all", "All digits"), ("zero_loss", "No ink lost")]):
        for ax, name in zip(axes[i], CONDITIONS, strict=True):
            if not i:
                ax.set_title(NAMES[name])
            ticks = []
            for y, (direction, distance) in enumerate(SHIFTS):
                rows = [data[subset, name, direction, distance, view] for view in VIEWS]
                n = rows[0]["n"]
                ticks.append(f"{direction.title()} {distance}   ·   {n:3d}")
                if not n:
                    ax.text(50, y, "—", ha="center", va="center", color="#8194a5")
                    continue
                xs = [100 * r["accuracy_mean"] for r in rows]
                ys = [y - 0.21, y, y + 0.21]
                ax.plot(xs, ys, color="#bacbd6", lw=1.1, zorder=1)
                for x, level, (_, marker, color) in zip(xs, ys, markers, strict=True):
                    ax.plot(x, level, marker=marker, color=color, ms=5.7, mec="white", mew=0.6)
            ax.set(
                yticks=range(len(ticks)),
                yticklabels=ticks,
                ylim=(7.6, -0.6),
                xlim=(-4, 104),
                xticks=range(0, 101, 25),
            )
            ax.grid(axis="x")
            ax.axhspan(3.5, 7.6, color="#f1f6fa", zorder=-1)
            ax.tick_params(length=0, pad=6, labelsize=9)
            if i:
                ax.set_xlabel("Accuracy (%)")
        axes[i, 0].set_ylabel(label, weight="bold", labelpad=12)
    seeds = summary[0]["seeds"]
    split = "Validation" if summary[0]["split"] == "val" else "Test"
    fig.text(
        0.018,
        0.958,
        f"{split} accuracy  ·  {seeds} training seed{'s' if seeds != 1 else ''}",
        weight="bold",
        fontsize=13,
    )
    handles = [
        Line2D([], [], ls="", marker=marker, color=color, label=label)
        for label, marker, color in markers
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.992))
    fig.text(
        0.018,
        0.016,
        "Rows show direction, pixels moved and sample count. Shading marks two-pixel shifts. A dash means no examples.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.043, 1, 0.934), h_pad=1.3)
    return fig
