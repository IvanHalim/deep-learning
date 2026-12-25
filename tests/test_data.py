import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits

from deep_learning_lab.data import VOCAB, digits, few_shot_indices, match_positions, recall_data
from deep_learning_lab.memory import query_first


def test_digit_partitions_preserve_every_example_and_label():
    data = digits()
    assert [len(d) for d in data] == [1257, 270, 270]
    images, labels = load_digits(return_X_y=True)
    expected = sorted(map(tuple, np.column_stack((images, labels))))
    actual = []
    for batch in data:
        assert batch.x.shape[1:] == (1, 8, 8)
        assert 0 <= batch.x.min() <= batch.x.max() <= 1
        assert len(batch.y.unique()) == 10
        actual.extend(
            map(tuple, np.column_stack((batch.x.flatten(1).numpy() * 16, batch.y.numpy())))
        )
    assert sorted(actual) == expected


def test_few_shot_selection_is_balanced_and_nested():
    y = digits().train.y
    few = few_shot_indices(y, 5, 7)
    more = few_shot_indices(y, 10, 7)
    assert torch.equal(few, few_shot_indices(y, 5, 7))
    assert torch.equal(torch.bincount(y[few]), torch.full((10,), 5))
    assert set(few.tolist()) < set(more.tolist())
    with pytest.raises(ValueError):
        few_shot_indices(y, 900, 7)


@pytest.mark.parametrize("length", [4, 6, 8])
def test_maps_are_unique_and_targets_recoverable(length):
    data = recall_data(length, sizes=(400, 100, 100))
    seen = set()
    for part in data:
        assert part.x.shape == (len(part), length + 1, 2 * VOCAB)
        assert part.x[:, -1, VOCAB:].count_nonzero() == 0
        pos = match_positions(part.x)
        assert torch.equal(part.x[torch.arange(len(pos)), pos, VOCAB:].argmax(1), part.y)
        assert torch.equal(query_first(part).x[:, 0], part.x[:, -1])
        keys = part.x[:, :-1, :VOCAB].argmax(-1)
        vals = part.x[:, :-1, VOCAB:].argmax(-1)
        for k, v in zip(keys.tolist(), vals.tolist(), strict=True):
            assert len(set(k)) == len(set(v)) == length
            signature = tuple(sorted(zip(k, v, strict=True)))
            assert signature not in seen
            seen.add(signature)


@pytest.mark.parametrize(
    "kwargs", [{"length": 9}, {"length": 1}, {"sizes": (0, 0, 0)}, {"sizes": (5, -1, 2)}]
)
def test_impossible_recall_requests_fail_fast(kwargs):
    with pytest.raises(ValueError):
        recall_data(**kwargs)
