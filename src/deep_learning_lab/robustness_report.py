"""Save the opt-in translation study, retaining each matched triplet in one record."""

import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path

import torch

from .robustness import (
    CONDITIONS,
    SHIFTS,
    contrasts,
    metrics,
    records,
    robustness_study,
    summarize,
)


def _estimate(row, field="accuracy", scale=100):
    value, sd = row[field + "_mean"], row[field + "_sd"]
    if value is None:
        return "—"
    result = f"{scale * value:.2f}"
    if sd is not None:
        result += f" ± {scale * sd:.2f}"
    return result


def report(settings, scores, effects):
    table = {
        (r["direction"], r["distance"], r["subset"], r["view"], r["name"]): r for r in scores
    }
    lines = [
        "# How far does translation robustness extend?",
        "",
        "Smoke test only. Two epochs per model."
        if settings["quick"]
        else "Full training budget. Clean validation cross-entropy selected each checkpoint.",
        "",
        f"Training seed(s) {', '.join(map(str, settings['seeds']))}. "
        "Values show the mean and, when defined, sample SD across seeds on the previously "
        "examined test split. Counts refer to distinct images per seed. A dash marks an "
        "undefined estimate.",
        "",
        "![Accuracy of each matched view by displacement and training condition](comparison.png)",
        "",
        "## Shifted accuracy (%)",
        "",
        "Only the one-pixel shifts appear during augmentation. The no-loss rows require exact "
        "recovery after shifting back. They can select different digits at each offset, so "
        "compare models within rows. Estimates from small subsets are sensitive to one error.",
        "",
        "| Shift | Group | Images | MLP | MLP + shifts | CNN | CNN + shifts |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for direction, distance in SHIFTS:
        for subset, label in (("all", "All"), ("zero_loss", "No loss")):
            rows = [table[direction, distance, subset, "shifted", name] for name in CONDITIONS]
            cells = [f"{direction.title()} {distance}", label, str(rows[0]["n"])]
            lines.append("| " + " | ".join(cells + [_estimate(r) for r in rows]) + " |")

    focus = ("right", 1, "zero_loss")
    effect = next(
        r
        for r in effects
        if (r["direction"], r["distance"], r["subset"]) == focus and r["view"] == "shifted"
    )
    lines += [
        "",
        f"## One pixel right with no ink lost ({effect['n']} images)",
        "",
        "The cropped image equals the original here. Counts compare the original and shifted "
        "predictions on the same images. Shifted NLL averages negative log true-class "
        "probability over all images in this row. Error confidence averages the top "
        "probability over mistakes only, then over seeds with mistakes (k).",
        "",
        "| Model | Original % | Shifted % | Correct → wrong | Wrong → correct | NLL | Error confidence % | k |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CONDITIONS:
        original = table[focus + ("original", name)]
        shifted = table[focus + ("shifted", name)]
        cells = [name, _estimate(original), _estimate(shifted)]
        cells += [
            _estimate(shifted, field, 1)
            for field in ("correct_to_wrong", "wrong_to_correct", "nll")
        ]
        cells += [
            _estimate(shifted, "error_confidence"),
            str(shifted["error_confidence_seeds"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Paired differences in shifted accuracy (percentage points)",
        "",
        "| MLP gain | CNN gain | CNN − MLP, plain | CNN − MLP, augmented | CNN gain − MLP gain |",
        "|---:|---:|---:|---:|---:|",
        "| "
        + " | ".join(
            _estimate(effect, field, 1)
            for field in (
                "mlp_gain_pp",
                "cnn_gain_pp",
                "plain_gap_pp",
                "aug_gap_pp",
                "interaction_pp",
            )
        )
        + " |",
        "",
        "See the [matched predictions](examples.jsonl), [per-seed scores](metrics.csv), "
        "[contrasts](contrasts.csv), [score summary](summary.csv), "
        "[contrast summary](contrast_summary.csv) and [settings and loss histories](results.json).",
        "",
    ]
    return "\n".join(lines)


def run_robustness(directory: Path, seeds: list[int], save_weights: bool, environment: dict):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plots import robustness_plot

    runs, examples = [], []
    for seed in seeds:
        for run in robustness_study(seed, quick=environment["quick"]):
            row = {
                "name": run.name,
                "seed": seed,
                "parameters": run.parameters,
                "epochs_run": len(run.history.train),
                "config": asdict(run.config),
                "history": asdict(run.history),
            }
            if save_weights:
                row["weights"] = f"robustness-{run.name}-{seed}.pt"
                torch.save(run.model.state_dict(), directory / row["weights"])
            runs.append(row)
            examples.extend(records(run))
            print(
                f"robustness  {seed:4}  {run.name:8}  trained {row['epochs_run']:2} epochs  "
                f"restored {run.history.best_epoch:2}",
                flush=True,
            )

    settings = {
        **environment,
        "platform": platform.system(),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "study": "robustness",
        "seeds": seeds,
        "split": "test",
        "selection": "minimum clean validation cross-entropy",
        "augmentation": {"unchanged": 0.5, "each_cardinal_one_pixel": 0.125},
        "shifts": [
            {"direction": d, "distance": k, "dy": dy, "dx": dx}
            for (d, k), (dy, dx) in SHIFTS.items()
        ],
        "padding": "zero",
        "runs": runs,
    }
    (directory / "results.json").write_text(
        json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (directory / "examples.jsonl").open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, allow_nan=False) + "\n")

    scores = metrics(examples)
    effects = contrasts(scores)
    summary, differences = summarize(scores), summarize(effects)
    for filename, rows in (
        ("metrics.csv", scores),
        ("contrasts.csv", effects),
        ("summary.csv", summary),
        ("contrast_summary.csv", differences),
    ):
        with (directory / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    fig = robustness_plot(summary)
    fig.savefig(directory / "comparison.png", dpi=155, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    (directory / "README.md").write_text(
        report(settings, summary, differences), encoding="utf-8"
    )
