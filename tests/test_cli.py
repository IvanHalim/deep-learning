import csv
import json
import math

import pytest
import torch

from deep_learning_lab.cli import main
from deep_learning_lab.data import digits
from deep_learning_lab.training import accuracy
from deep_learning_lab.vision import cnn


def test_quick_benchmark_and_checkpoint_round_trip(tmp_path):
    main(["all", "--quick", "--output", str(tmp_path), "--save-weights"])
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["quick"] is True
    runs = report["runs"]
    assert len(runs) == 19
    assert {row["study"] for row in runs} == {"vision", "features", "memory"}
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")
    assert "Smoke test" in (tmp_path / "README.md").read_text(encoding="utf-8")
    with (tmp_path / "metrics.csv").open(newline="") as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == sum(len(row["metrics"]) for row in runs)
    for item in scores:
        x = float(item["value"])
        assert math.isfinite(x) and x >= 0
        if item["metric"].endswith("_acc"):
            assert x <= 1
    row = next(r for r in runs if r["name"] == "cnn_aug")
    net = cnn()
    net.load_state_dict(
        torch.load(tmp_path / row["weights"], map_location="cpu", weights_only=True)
    )
    assert accuracy(net, digits().test) == pytest.approx(row["metrics"]["clean_acc"])


@pytest.mark.parametrize("args", [["--seeds", "-1"], ["--seeds", "5", "5"], ["missing"]])
def test_invalid_cli_arguments(args):
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_never_overwrites_existing_report(tmp_path):
    saved = tmp_path / "README.md"
    saved.write_text("Original")
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path)])
    assert saved.read_text() == "Original"
