import numpy as np
import torch

from pgpcm.model import PGPCM, compute_thaw_fraction, set_seed


def make_model() -> PGPCM:
    set_seed(7)
    return PGPCM(hidden_k=(4, 4), hidden_q=(4, 4))


def test_thaw_fraction_respects_layer_geometry():
    model = make_model()
    fraction = compute_thaw_fraction(torch.tensor([[2.5]]), model.layer_bounds)
    expected = torch.tensor([[1.0, 1.0, 0.5, 0.0, 0.0]])
    assert torch.allclose(fraction, expected)


def test_model_constraints_and_carbon_conservation():
    model = make_model()
    inputs = torch.tensor(
        [
            [8, 7, 6, 5, 4, 2.5, -3, 500, 6.5],
            [6, 5, 4, 3, 2, 7.0, 1, 800, 7.0],
        ],
        dtype=torch.float32,
    )
    output = model(inputs)
    assert output.layer_emissions.shape == (2, 5)
    assert torch.all(output.k > 0)
    assert torch.all((output.q10 > 1) & (output.q10 < 5))
    assert torch.all((output.thaw_fraction >= 0) & (output.thaw_fraction <= 1))
    assert torch.allclose(output.layer_emissions + output.remaining_stocks, inputs[:, :5], atol=1e-6)
    assert torch.allclose(output.total_emission, output.layer_emissions.sum(dim=1, keepdim=True))
