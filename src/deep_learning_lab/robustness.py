"""Paired training and matched translations of the lab's fixed digit split."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from statistics import mean, stdev

import torch
from torch import Tensor, nn

from .data import Batch, digits
from .experiments import VISION, Evaluation, _evaluation
from .training import Config, History, classification, fit, parameter_count, seed_all
from .vision import augmented, cnn, mlp, translate

SHIFTS = {
    (direction, distance): (distance * dy, distance * dx)
    for distance in (1, 2)
    for direction, dy, dx in (("up", -1, 0), ("down", 1, 0), ("left", 0, -1), ("right", 0, 1))
}
CONDITIONS = {"mlp": mlp, "mlp_aug": mlp, "cnn": cnn, "cnn_aug": cnn}
VIEWS = ("original", "cropped", "shifted")


@dataclass
class Run:
    seed: int
    name: str
    model: nn.Module
    config: Config
    history: History
    split: Evaluation
    target: Batch

    @property
    def parameters(self) -> int:
        return parameter_count(self.model)


def robustness_study(
    seed: int, quick: bool = False, evaluation: Evaluation = "test"
) -> Iterator[Run]:
    """Pair the training streams, restoring each run's best clean validation epoch."""
    data = digits()
    target = _evaluation(data, evaluation)
    config = replace(VISION, epochs=2) if quick else VISION
    for name, factory in CONDITIONS.items():
        seed_all(seed)
        model = factory()
        # fit resets the CPU RNG after construction and shuffles with a separate
        # generator. Neither model draws random numbers during its forward pass.
        objective = augmented if name.endswith("_aug") else classification
        history = fit(
            model, data.train, data.val, config, seed, objective, validation=classification
        )
        yield Run(seed, name, model, config, history, evaluation, target)


@dataclass
class MatchedViews:
    shifted: Tensor
    cropped: Tensor
    lost_ink: Tensor
    zero_loss: Tensor


def matched_views(x: Tensor, dy: int, dx: int) -> MatchedViews:
    """Translate a batch, return the surviving pixels and check the outgoing border."""
    # Give all views the same memory layout. Some CPU convolution kernels
    # accumulate differently on a strided slice, even for identical pixels.
    shifted = translate(x, dy, dx).contiguous()
    cropped = translate(shifted, -dy, -dx).contiguous()
    masked = x.clone()
    if dy > 0:
        masked[..., -dy:, :] = 0
    elif dy < 0:
        masked[..., :-dy, :] = 0
    if dx > 0:
        masked[..., -dx:] = 0
    elif dx < 0:
        masked[..., :-dx] = 0
    if not torch.equal(cropped, masked):
        raise AssertionError("Round trip differs from masking the outgoing border")
    lost = (x - cropped).flatten(1).sum(1)
    return MatchedViews(shifted, cropped, lost, (x == cropped).flatten(1).all(1))


def predictions(logits: Tensor, labels: Tensor) -> dict[str, list]:
    """Per-example top class, top probability and true-class surprisal in nats."""
    log_p = logits.double().log_softmax(dim=1)
    top, pred = log_p.max(dim=1)
    return {
        "pred": pred.tolist(),
        "confidence": top.exp().tolist(),
        "nll": (-log_p.gather(1, labels[:, None]).squeeze(1)).tolist(),
    }


@torch.no_grad()
def records(run: Run) -> list[dict]:
    """One row per source digit and displacement, with the three views side by side."""
    run.model.eval()
    batch = run.target
    if batch.ids is None:
        raise ValueError("Digit records require source IDs")
    original = predictions(run.model(batch.x), batch.y)
    rows = []
    for (direction, distance), (dy, dx) in SHIFTS.items():
        views = matched_views(batch.x, dy, dx)
        scores = {
            "original": original,
            "cropped": predictions(run.model(views.cropped), batch.y),
            "shifted": predictions(run.model(views.shifted), batch.y),
        }
        columns = {
            "example_id": batch.ids.tolist(),
            "label": batch.y.tolist(),
            "lost_ink": views.lost_ink.tolist(),
            "zero_loss": views.zero_loss.tolist(),
        }
        for view, values in scores.items():
            columns.update({f"{view}_{key}": column for key, column in values.items()})
        for values in zip(*columns.values(), strict=True):
            rows.append(
                {
                    "split": run.split,
                    "name": run.name,
                    "seed": run.seed,
                    "direction": direction,
                    "distance": distance,
                    "dy": dy,
                    "dx": dx,
                    **dict(zip(columns, values, strict=True)),
                }
            )
    return rows


def _groups(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for values, group in groups.items():
        yield dict(zip(keys, values, strict=True)), group


def _scores(rows: list[dict], view: str) -> dict:
    """Transitions are counts on paired rows, relative to the original prediction."""
    n = len(rows)
    errors = [r for r in rows if r[f"{view}_pred"] != r["label"]]
    lost = sum(r["original_pred"] == r["label"] for r in errors)
    gained = sum(
        r["original_pred"] != r["label"] and r[f"{view}_pred"] == r["label"] for r in rows
    )
    return {
        "n": n,
        "accuracy": (n - len(errors)) / n if n else None,
        "errors": len(errors),
        "nll": mean(r[f"{view}_nll"] for r in rows) if n else None,
        "error_confidence": mean(r[f"{view}_confidence"] for r in errors) if errors else None,
        "correct_to_wrong": lost,
        "wrong_to_correct": gained,
        "change_pp": 100 * (gained - lost) / n if n else None,
    }


def metrics(examples: list[dict]) -> list[dict]:
    """Recompute all per-seed scores, including empty zero-loss groups."""
    scores = []
    for key, rows in _groups(examples, ("split", "seed", "name", "direction", "distance")):
        intact = [r for r in rows if r["zero_loss"]]
        for subset, selected in (("all", rows), ("zero_loss", intact)):
            for view in VIEWS:
                scores.append(
                    {**key, "subset": subset, "view": view, **_scores(selected, view)}
                )
    return scores


def contrasts(scores: list[dict]) -> list[dict]:
    """Difference the four conditions within seed before computing any means."""
    results = []
    for key, rows in _groups(
        scores, ("split", "seed", "direction", "distance", "subset", "view", "n")
    ):
        acc = {row["name"]: row["accuracy"] for row in rows}
        if acc.keys() != CONDITIONS.keys() or len(rows) != len(CONDITIONS):
            raise ValueError("Each contrast requires the four paired conditions")
        n = key["n"]
        mlp_gain = 100 * (acc["mlp_aug"] - acc["mlp"]) if n else None
        cnn_gain = 100 * (acc["cnn_aug"] - acc["cnn"]) if n else None
        results.append(
            {
                **key,
                "mlp_gain_pp": mlp_gain,
                "cnn_gain_pp": cnn_gain,
                "plain_gap_pp": 100 * (acc["cnn"] - acc["mlp"]) if n else None,
                "aug_gap_pp": 100 * (acc["cnn_aug"] - acc["mlp_aug"]) if n else None,
                "interaction_pp": cnn_gain - mlp_gain if n else None,
            }
        )
    return results


def summarize(rows: list[dict]) -> list[dict]:
    """Summarize metrics or contrasts across seeds. Leave undefined values missing."""
    keys = ("split", "direction", "distance", "subset", "view", "n")
    if rows and "name" in rows[0]:
        keys += ("name",)
    results = []
    for key, group in _groups(rows, keys):
        if len({r["seed"] for r in group}) != len(group):
            raise ValueError("Repeated training seed in summary group")
        summary = {**key, "seeds": len(group)}
        for field in group[0]:
            if field in keys or field == "seed":
                continue
            values = [r[field] for r in group if r[field] is not None]
            if field == "error_confidence":
                summary["error_confidence_seeds"] = len(values)
            summary[field + "_mean"] = mean(values) if values else None
            summary[field + "_sd"] = stdev(values) if len(values) > 1 else None
        results.append(summary)
    return results
