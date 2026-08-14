import torch
from latent_transport_fm.models import LinearAdditiveFM, AdditiveMLPFM


def test_additive_identity_velocity_zero():
    y = torch.randn(8, 2)
    t = torch.rand(8)
    x = torch.rand(8)
    for model in [LinearAdditiveFM(), AdditiveMLPFM(hidden=16, depth=2)]:
        out = model(y, t, x, x)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def test_additive_composition_of_displacements():
    x0, x1, x2 = torch.tensor([0.3]), torch.tensor([1.2]), torch.tensor([3.1])
    for model in [LinearAdditiveFM(), AdditiveMLPFM(hidden=16, depth=2)]:
        if hasattr(model, 'embed'):
            d01 = model.embed(x1) - model.embed(x0)
            d12 = model.embed(x2) - model.embed(x1)
            d02 = model.embed(x2) - model.embed(x0)
        else:
            d01 = (x1-x0)[:,None] * model.A
            d12 = (x2-x1)[:,None] * model.A
            d02 = (x2-x0)[:,None] * model.A
        assert torch.allclose(d01 + d12, d02, atol=1e-6)


def test_bottleneck_film_shapes():
    from latent_transport_fm.models import BottleneckFiLMFM
    m = BottleneckFiLMFM(bottleneck_dim=3, hidden=16, depth=2)
    y = torch.randn(7, 2)
    t = torch.rand(7)
    x0, x1 = torch.rand(7), torch.rand(7)
    assert m(y, t, x0, x1).shape == (7, 2)
    assert m.pair_code(x0, x1).shape == (7, 3)
    # Additive conditioning code is antisymmetric.
    assert torch.allclose(m.pair_code(x0, x1), -m.pair_code(x1, x0), atol=1e-6)
