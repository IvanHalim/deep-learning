import pytest

from deep_learning_lab.training import seed_all


@pytest.fixture(autouse=True)
def reset_random_state():
    seed_all(7)
