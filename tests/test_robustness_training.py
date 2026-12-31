from dataclasses import replace

import pytest
import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils import parameters_to_vector

from deep_learning_lab import robustness
from deep_learning_lab.data import digits
from deep_learning_lab.experiments import VISION
from deep_learning_lab.training import classification, fit
from deep_learning_lab.vision import translate


def expected_batches(x, config, seed):
    """Replay the independent shuffle and shift streams without calling fit or augmented."""
    order = torch.Generator().manual_seed(seed)
    draws = torch.Generator().manual_seed(seed)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    views = torch.stack([translate(x, *d) for d in directions] + [x])
    clean, shifted = [], []
    for _ in range(config.epochs):
        for ids in torch.randperm(len(x), generator=order).split(config.batch_size):
            choices = torch.randint(8, (len(ids),), generator=draws)
            clean.append(x[ids])
            # Outcomes 4 through 7 all select the unchanged image.
            shifted.append(views[choices.clamp_max(4), ids])
    return clean, shifted


def test_paired_training_and_clean_validation(monkeypatch):
    """Inspect real minibatches and validation passes, before restoring the best epoch."""
    data = digits()
    initial, inputs, losses = {}, {}, {}

    def observe(model, train, val, *args, **kwargs):
        initial[model] = parameters_to_vector(model.parameters()).detach()
        inputs[model], losses[model] = [], []

        def record(net, args, logits):
            (x,) = args
            if net.training:
                inputs[net].append(x.clone())
            else:
                assert torch.equal(x, data.val.x)
                losses[net].append(cross_entropy(logits, data.val.y).item())

        with model.register_forward_hook(record):
            return fit(model, train, val, *args, **kwargs)

    monkeypatch.setattr(robustness, "fit", observe)
    runs = {r.name: r for r in robustness.robustness_study(19, quick=True)}
    assert set(runs) == {"mlp", "mlp_aug", "cnn", "cnn_aug"}
    for arch in ("mlp", "cnn"):
        assert torch.equal(initial[runs[arch].model], initial[runs[arch + "_aug"].model])

    config = replace(VISION, epochs=2)
    clean, shifted = expected_batches(data.train.x, config, seed=19)
    for name, run in runs.items():
        assert run.config == config
        expected = shifted if name.endswith("_aug") else clean
        for actual, batch in zip(inputs[run.model], expected, strict=True):
            assert torch.equal(actual, batch)
        assert len(losses[run.model]) == config.epochs
        assert run.history.val == pytest.approx(losses[run.model])
        with torch.no_grad():
            restored = classification(run.model, data.val).item()
        assert restored == pytest.approx(min(losses[run.model]))
