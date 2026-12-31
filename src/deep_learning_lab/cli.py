"""Reproduce one study or the whole lab from the terminal."""

import argparse
import csv
import json
import platform
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

import torch

from . import __version__
from .data import MAP_SEED, SPLIT_SEED
from .experiments import STUDIES


def summary(rows: list[dict], quick: bool) -> str:
    seeds = list(dict.fromkeys(r["seed"] for r in rows))
    lines = [
        "# CPU experiment results",
        "",
        "Smoke test only. Two epochs per trained model." if quick else "Full training budgets.",
        "",
        f"Seeds used were {', '.join(map(str, seeds))}. "
        "Accuracy is a percentage. MSE is per pixel. The ± term is sample standard deviation "
        "across seeds on fixed splits. Each seed also changes the five-shot label selection.",
        "",
        "![Comparison](comparison.png)",
        "",
    ]
    for study in dict.fromkeys(r["study"] for r in rows):
        group = [r for r in rows if r["study"] == study]
        keys = list(
            dict.fromkeys(k for r in group for k in r["metrics"] if not k.startswith("lag_"))
        )
        lines += [
            f"## {study.title()}",
            "",
            "| Model | Parameters | " + " | ".join(keys) + " |",
            "|---|" + "---:|" * (len(keys) + 1),
        ]
        for name in dict.fromkeys(r["name"] for r in group):
            subset = [r for r in group if r["name"] == name]
            cells = [name, f"{subset[0]['parameters']:,}" if subset[0]["parameters"] else "—"]
            for key in keys:
                acc = key.endswith("_acc")
                values = [
                    r["metrics"][key] * (100 if acc else 1)
                    for r in subset
                    if key in r["metrics"]
                ]
                if values:
                    precision = 2 if acc else 5
                    value = f"{mean(values):.{precision}f}"
                    if len(values) > 1:
                        value += f" ± {stdev(values):.{precision}f}"
                    cells.append(value)
                else:
                    cells.append("—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "## Reading the metrics",
            "",
            "- **Vision** uses centered digits and the same digits shifted one pixel right with zero padding.",
            "- **Memory** uses four or eight distinct pairs. Slot accuracy checks the largest attention "
            "weight. Uniform accuracy replaces learned weights with equal weights at evaluation.",
            "- **Features** uses five labels per class and frozen features. Denoising compares the "
            "output for a noisy input against its clean target. The pixels row reports the input noise error.",
            "- Parameter counts describe the neural module, including any decoder or projection head. "
            "The probe and any teacher are excluded. The random encoder remains untrained.",
            "",
            "See [raw scores](metrics.csv) and [configuration and loss curves](results.json).",
            "",
        ]
    )
    return "\n".join(lines)


def environment(quick: bool) -> dict:
    return {
        "version": __version__,
        "quick": quick,
        "device": "cpu",
        "digit_split_seed": SPLIT_SEED,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "torch", "scikit-learn", "matplotlib")},
    }


def write_report(directory: Path, rows: list[dict], quick: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from .plots import comparison

    metadata = {**environment(quick), "recall_split_seed": MAP_SEED, "runs": rows}
    (directory / "results.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["study", "name", "seed", "metric", "value"])
        for row in rows:
            for metric, value in row["metrics"].items():
                out.writerow([row["study"], row["name"], row["seed"], metric, value])
    comparison(rows, directory / "comparison.png")
    (directory / "README.md").write_text(summary(rows, quick), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study",
        choices=["all", *STUDIES, "robustness"],
        default="all",
        nargs="?",
        help="'all' includes vision, memory and features. Request robustness separately.",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[7], help="Unique training seeds"
    )
    parser.add_argument("--quick", action="store_true", help="Smoke test with two epochs")
    parser.add_argument("--output", type=Path, help="New or empty folder for reports")
    parser.add_argument("--save-weights", action="store_true", help="Save neural state dicts")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Use distinct seeds in [0, 2**32)")
    directory = args.output or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        parser.error(f"{directory} is not an empty directory. Choose a new --output.")
    directory.mkdir(parents=True, exist_ok=True)
    if args.study == "robustness":
        from .robustness_report import run_robustness

        run_robustness(directory, args.seeds, args.save_weights, environment(args.quick))
        print(f"Report saved in {directory}")
        return
    rows = []
    for study in STUDIES if args.study == "all" else [args.study]:
        for seed in args.seeds:
            for result in STUDIES[study](seed, args.quick):
                row = {
                    "study": study,
                    "name": result.name,
                    "seed": seed,
                    "parameters": result.parameters,
                    "metrics": result.metrics,
                    "config": asdict(result.config) if result.config else None,
                    "history": asdict(result.history) if result.history else None,
                }
                if args.save_weights and result.model is not None:
                    row["weights"] = f"{study}-{result.name}-{seed}.pt"
                    torch.save(result.model.state_dict(), directory / row["weights"])
                rows.append(row)
                scores = "  ".join(
                    f"{k}={v:.4f}"
                    for k, v in result.metrics.items()
                    if not k.startswith("lag_")
                )
                print(f"{study:8}  {seed:4}  {result.name:12}  {scores}", flush=True)
    write_report(directory, rows, args.quick)
    print(f"Report saved in {directory}")
