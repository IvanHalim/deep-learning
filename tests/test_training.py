import pytest
import torch
from torch import nn

from deep_learning_lab.data import Batch
from deep_learning_lab.training import Config, accuracy, batches, evaluate_loss, fit, seed_all


@pytest.mark.parametrize("n,size", [(1, 16), (17, 8), (16, 8), (19, 3), (32, 128)])
def test_minibatch_coverage(n, size):
    groups = list(batches(n, size, torch.Generator().manual_seed(1)))
    assert sorted(torch.cat(groups).tolist()) == list(range(n))
    assert n == 1 or min(map(len, groups)) >= 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 0},
        {"batch_size": 0},
        {"epochs": -1},
        {"optimizer": "typo"},
        {"patience": 0},
        {"clip_norm": -2},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_patience_and_restore_best_checkpoint():
    model = nn.Linear(1, 2)
    pair = Batch(torch.ones(8, 1), torch.zeros(8, dtype=torch.long))
    snapshots = []

    def scripted_val(net, _batch):
        assert not net.training
        snapshots.append(net.weight.detach().clone())
        return torch.tensor([3.0, 1.0, 2.0, 4.0][len(snapshots) - 1])

    h = fit(model, pair, pair, Config(epochs=20, patience=2), 5, validation=scripted_val)
    assert h.best_epoch == 2 and len(h.train) == 4
    assert h.best_loss == 1
    assert not model.training
    torch.testing.assert_close(model.weight, snapshots[1])
    assert not torch.equal(model.weight, snapshots[-1])


def test_validation_replays_noise_without_perturbing_training_rng():
    data = Batch(torch.ones(4, 1), torch.zeros(4, dtype=torch.long))
    model = nn.Linear(1, 1)

    def random_loss(_model, _data):
        return torch.rand(())

    state = torch.get_rng_state()
    score = evaluate_loss(model, data, random_loss, 101)
    assert torch.equal(torch.get_rng_state(), state)
    assert evaluate_loss(model, data, random_loss, 101) == score


@pytest.mark.parametrize("opt", ["adamw", "sgd"])
def test_repeatable_training_learns_a_pattern(opt):
    x = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]])
    data = Batch(x, (x[:, 0] > 0).long())

    def run():
        seed_all(3)
        net = nn.Linear(1, 2)
        h = fit(net, data, data, Config(epochs=30, lr=0.1, optimizer=opt), 3)
        assert accuracy(net, data) == 1
        assert h.best_loss < h.val[0]
        return h

    assert run() == run()


def test_fails_loudly_on_bad_loss():
    batch = Batch(torch.ones(2, 1), torch.ones(2, dtype=torch.long))
    with pytest.raises(FloatingPointError):
        fit(
            nn.Linear(1, 2),
            batch,
            batch,
            Config(),
            0,
            objective=lambda m, b: m(b.x).mean() * torch.nan,
        )
