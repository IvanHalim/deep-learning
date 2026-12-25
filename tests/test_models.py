import math

import pytest
import torch
from torch.nn import functional as F

from deep_learning_lab.data import Batch, recall_data
from deep_learning_lab.features import (
    VAE,
    Autoencoder,
    Contrastive,
    contrastive_loss,
    noisy,
    nt_xent,
    reconstruction,
    vae_loss,
)
from deep_learning_lab.memory import (
    LookupAttention,
    Recurrent,
    TinyTransformer,
    accuracy_by_lag,
    input_sensitivity,
)
from deep_learning_lab.training import Config, accuracy, classification, fit
from deep_learning_lab.vision import augmented, cnn, distillation, mlp, occlusion_map, translate


def test_translations_use_zero_fill_instead_of_wraparound():
    x = torch.tensor([[[[1, 2, 3], [4, 5, 6]]]])
    assert translate(x, 0, 1).flatten().tolist() == [0, 1, 2, 0, 4, 5]
    assert translate(x, -1, -1).flatten().tolist() == [5, 6, 0, 0, 0, 0]
    assert translate(x, 1, -1).flatten().tolist() == [0, 0, 0, 2, 3, 0]
    assert translate(x, 0, 3).count_nonzero() == 0
    torch.testing.assert_close(translate(x, 0, 0), x)


def test_augmentation_does_not_modify_cached_data():
    x = torch.rand(16, 1, 8, 8)
    before = x.clone()
    augmented(cnn(), Batch(x, torch.arange(16) % 10)).backward()
    assert torch.equal(x, before)


def test_occlusion_handles_one_full_image_and_empty_background():
    net = cnn()
    image = torch.rand(1, 8, 8)
    change = occlusion_map(net, image, 4, patch=8)
    probs = net(torch.stack([image, torch.zeros_like(image)])).softmax(-1)
    torch.testing.assert_close(change[0, 0], probs[0, 4] - probs[1, 4])
    assert occlusion_map(net, torch.zeros_like(image), 3).abs().max() < 1e-6


def test_distillation_kl_direction_and_frozen_teacher():
    batch = Batch(torch.rand(5, 1, 8, 8), torch.arange(5))
    teacher, student = cnn(), mlp(16)
    hard = classification(student, batch)
    torch.testing.assert_close(distillation(teacher, alpha=0)(student, batch), hard)
    loss = distillation(teacher, alpha=1, temperature=2)(student, batch)
    p, q = teacher(batch.x) / 2, student(batch.x) / 2
    expected = 4 * (p.softmax(1) * (p.log_softmax(1) - q.log_softmax(1))).sum(1).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters())


@pytest.mark.parametrize("kind", ["rnn", "lstm", "gru"])
def test_recurrent_gradients_and_lag_buckets(kind):
    data = recall_data(sizes=(256, 0, 0)).train
    model = Recurrent(kind)
    assert model(data.x).shape == (256, 8)
    grad = input_sensitivity(model, data)
    assert grad.shape == (5,) and torch.isfinite(grad).all()
    assert all(p.grad is None for p in model.parameters())
    assert set(accuracy_by_lag(model, data)) == {0, 1, 2, 3}


@pytest.mark.parametrize("model_type", [LookupAttention, TinyTransformer])
def test_memory_order_invariance(model_type):
    x = recall_data(sizes=(23, 0, 0)).train.x
    net = model_type().eval()
    shuffled = x[:, [3, 0, 2, 1, 4]]
    torch.testing.assert_close(net(x), net(shuffled), atol=1e-6, rtol=1e-5)


def test_attention_matches_scaled_dot_product_and_rows_sum_to_one():
    x = recall_data(sizes=(13, 0, 0)).train.x
    net = LookupAttention()
    q, k, v = net.query(x[:, -1:]), net.key(x[:, :-1]), net.value(x[:, :-1])
    expected = net.readout(F.scaled_dot_product_attention(q, k, v).squeeze(1))
    torch.testing.assert_close(net(x), expected)
    torch.testing.assert_close(net.weights(x).sum(1), torch.ones(len(x)))
    changed = x.clone()
    changed[:, -1] = x[:, -1].roll(1, dims=0)
    torch.testing.assert_close(net(x, uniform=True), net(changed, uniform=True))


def test_attention_learns_on_unseen_maps():
    data = recall_data(sizes=(2048, 256, 256))
    model = LookupAttention()
    fit(model, data.train, data.val, Config(epochs=10, batch_size=64, lr=0.015), 7)
    assert accuracy(model, data.test) > 0.85


def test_contrastive_loss_symmetric_and_self_excluding():
    n = 5
    a, b = torch.randn(n, 7), torch.randn(n, 7)
    torch.testing.assert_close(nt_xent(a, b), nt_xent(b, a))
    z = torch.ones(n, 3)
    assert nt_xent(z, z).item() == pytest.approx(math.log(2 * n - 1))
    eye = torch.eye(n)
    assert nt_xent(eye, eye) < nt_xent(eye, eye.roll(1, dims=0))
    with pytest.raises(ValueError):
        nt_xent(a[:1], b[:1])


def test_noise_clamps_and_uses_private_seed():
    x = torch.full((6, 1, 8, 8), 0.5)
    state = torch.get_rng_state()
    y = noisy(x, seed=19)
    assert torch.equal(y, noisy(x, seed=19))
    assert torch.equal(state, torch.get_rng_state())
    assert 0 <= y.min() <= y.max() <= 1
    assert torch.equal(x, noisy(x, 0))
    assert torch.all(x == 0.5)


@pytest.mark.parametrize(
    ("factory", "objective"),
    [(Autoencoder, reconstruction(0.35)), (Contrastive, contrastive_loss), (VAE, vae_loss())],
)
def test_pretraining_ignores_labels_and_backpropagates(factory, objective):
    x = torch.rand(10, 1, 8, 8)
    model = factory()
    torch.manual_seed(12)
    value = objective(model, Batch(x, torch.arange(10)))
    torch.manual_seed(12)
    other = objective(model, Batch(x, torch.zeros(10, dtype=torch.long)))
    torch.testing.assert_close(value, other)
    value.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_vae_matching_the_prior_has_zero_kl():
    net = VAE()
    for p in net.stats.parameters():
        torch.nn.init.zeros_(p)
    x = torch.rand(10, 1, 8, 8)
    bce, kl = net.terms(x)
    assert kl.item() == 0
    assert bce.item() > 0
    assert net(x).shape == x.shape
