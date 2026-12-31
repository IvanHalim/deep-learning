import csv
import json
import math

import pytest
import torch
from sklearn.datasets import load_digits

from deep_learning_lab.cli import main
from deep_learning_lab.data import digits
from deep_learning_lab.robustness import (
    SHIFTS,
    contrasts,
    matched_views,
    metrics,
    predictions,
    summarize,
)
from deep_learning_lab.vision import cnn, mlp


def test_source_ids_survive_splitting_and_reordering():
    raw, labels = load_digits(return_X_y=True)
    parts = digits()
    assert sorted(torch.cat([b.ids for b in parts]).tolist()) == list(range(len(raw)))
    for part, again in zip(parts, digits(), strict=True):
        assert torch.equal(part.ids, again.ids)
        batch = part.take(torch.arange(len(part) - 1, -1, -1))
        assert torch.equal(batch.x.flatten(1) * 16, torch.tensor(raw[batch.ids.numpy()]))
        assert torch.equal(batch.y, torch.tensor(labels[batch.ids.numpy()]))


@pytest.mark.parametrize("direction", ["up", "down", "left", "right"])
@pytest.mark.parametrize("distance", [1, 2])
def test_translation_and_round_trip(direction, distance):
    x = torch.zeros(2, 1, 5, 6)
    x[0, 0] = torch.arange(1, 31).view(5, 6)
    x[1, 0, 2, 2] = 0.5
    dy, dx = SHIFTS[direction, distance]
    move = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
    assert (dy, dx) == tuple(v * distance for v in move[direction])
    shifted, cropped = torch.zeros_like(x), torch.zeros_like(x)
    for y in range(5):
        for col in range(6):
            if 0 <= y + dy < 5 and 0 <= col + dx < 6:
                shifted[..., y + dy, col + dx] = x[..., y, col]
                cropped[..., y, col] = x[..., y, col]
    views = matched_views(x, dy, dx)
    assert torch.equal(views.shifted, shifted)
    assert torch.equal(views.cropped, cropped)
    assert views.zero_loss.tolist() == [False, True]
    assert views.lost_ink.tolist() == [x[0].sum().item() - shifted[0].sum().item(), 0]


def test_predictions_use_log_probabilities_even_for_extreme_logits():
    scores = predictions(
        torch.tensor([[0.0, math.log(3)], [1000.0, -1000.0]]), torch.tensor([0, 1])
    )
    assert scores["pred"] == [1, 0]
    assert scores["confidence"] == pytest.approx([0.75, 1])
    assert scores["nll"] == pytest.approx([math.log(4), 2000])


def test_matched_metrics_and_undefined_cases():
    # True label zero throughout. Two losses, one recovery, one always correct.
    rows = []
    for i, (before, after) in enumerate([(0, 1), (0, 1), (1, 0), (0, 0)]):
        rows.append(
            dict(
                split="val",
                seed=7,
                name="mlp",
                direction="left",
                distance=1,
                example_id=i,
                label=0,
                zero_loss=False,
                original_pred=before,
                original_confidence=0.6,
                original_nll=1.0,
                cropped_pred=0,
                cropped_confidence=0.9,
                cropped_nll=0.1,
                shifted_pred=after,
                shifted_confidence=[0.9, 0.7, 0.6, 0.6][i],
                shifted_nll=[2.3, 1.2, 0.5, 0.5][i],
            )
        )
    full, cropped, moved, *empty = metrics(rows)
    assert full["accuracy"] == 0.75
    assert cropped["error_confidence"] is None
    assert (moved["n"], moved["errors"], moved["accuracy"]) == (4, 2, 0.5)
    assert moved["nll"] == 1.125
    assert moved["error_confidence"] == pytest.approx(0.8)
    assert (moved["correct_to_wrong"], moved["wrong_to_correct"], moved["change_pp"]) == (
        2,
        1,
        -25,
    )
    assert len(empty) == 3
    for row in empty:
        assert row["n"] == row["errors"] == 0
        assert all(row[k] is None for k in ("accuracy", "nll", "error_confidence", "change_pp"))
    assert summarize([moved])[0]["accuracy_sd"] is None
    no_errors = {**moved, "seed": 19, "error_confidence": None, "errors": 0, "accuracy": 1}
    summary = summarize([moved, no_errors])[0]
    assert summary["error_confidence_seeds"] == 1 and summary["error_confidence_sd"] is None
    assert summary["accuracy_sd"] == pytest.approx(math.sqrt(0.125))


def test_contrasts_are_paired_before_summarizing():
    rows = []
    for seed, scores in [(7, (0.4, 0.8, 0.6, 0.9)), (19, (0.3, 0.7, 0.5, 1.0))]:
        for name, acc in zip(("mlp", "mlp_aug", "cnn", "cnn_aug"), scores, strict=True):
            rows.append(
                dict(
                    name=name,
                    seed=seed,
                    direction="right",
                    distance=2,
                    split="val",
                    subset="all",
                    view="shifted",
                    n=10,
                    accuracy=acc,
                )
            )
    effects = contrasts(rows)
    a, b = effects
    assert (a["mlp_gain_pp"], a["cnn_gain_pp"]) == pytest.approx((40, 30))
    assert (a["plain_gap_pp"], a["aug_gap_pp"]) == pytest.approx((20, 10))
    assert (a["interaction_pp"], b["interaction_pp"]) == pytest.approx((-10, 10))
    result = summarize(effects)[0]
    assert result["interaction_pp_mean"] == pytest.approx(0)
    assert result["interaction_pp_sd"] == pytest.approx(math.sqrt(200))
    with pytest.raises(ValueError):
        contrasts(rows[1:])


def test_cli_checkpoints_and_tables_reproduce_from_records(tmp_path):
    args = [
        "robustness",
        "--quick",
        "--seeds",
        "7",
        "19",
        "--output",
        str(tmp_path),
        "--save-weights",
    ]
    main(args)
    config = json.loads((tmp_path / "results.json").read_text())
    assert config["quick"] and config["split"] == "test"
    assert config["seeds"] == [7, 19] and len(config["runs"]) == 8
    assert "Smoke test" in (tmp_path / "README.md").read_text(encoding="utf-8")
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")
    with (tmp_path / "examples.jsonl").open() as f:
        examples = [json.loads(line) for line in f]
    test = digits().test
    assert len(examples) == 8 * len(test) * len(SHIFTS)
    assert {r["example_id"] for r in examples} == set(test.ids.tolist())
    assert all(r["zero_loss"] == (r["lost_ink"] == 0) for r in examples)
    assert all(r["original_pred"] == r["cropped_pred"] for r in examples if r["zero_loss"])

    # Reconstruct each model from its serialized state without fitting again.
    for run in config["runs"]:
        assert run["epochs_run"] == len(run["history"]["val"]) == 2
        name, seed = run["name"], run["seed"]
        model = cnn() if name.startswith("cnn") else mlp()
        model.load_state_dict(
            torch.load(tmp_path / run["weights"], map_location="cpu", weights_only=True)
        )
        model.eval()
        with torch.no_grad():
            expected = model(test.x).argmax(1).tolist()
        subset = [r for r in examples if r["name"] == name and r["seed"] == seed]
        assert len(subset) == len(test) * len(SHIFTS)
        for direction, distance in SHIFTS:
            group = [
                r for r in subset if (r["direction"], r["distance"]) == (direction, distance)
            ]
            assert [r["example_id"] for r in group] == test.ids.tolist()
            assert [r["original_pred"] for r in group] == expected

    scores = metrics(examples)
    effects = contrasts(scores)
    for filename, recomputed in [
        ("metrics.csv", scores),
        ("summary.csv", summarize(scores)),
        ("contrasts.csv", effects),
        ("contrast_summary.csv", summarize(effects)),
    ]:
        with (tmp_path / filename).open(newline="") as f:
            stored = list(csv.DictReader(f))
        assert len(stored) == len(recomputed)
        for row, expected in zip(stored, recomputed, strict=True):
            assert row == {k: "" if v is None else str(v) for k, v in expected.items()}
    with pytest.raises(SystemExit):
        main(args)
