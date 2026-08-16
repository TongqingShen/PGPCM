import numpy as np
import torch

from pgpcm.historical import invert_year
from pgpcm.model import PGPCM, set_seed
from pgpcm.projection import forward_year


def test_forward_then_inverse_recovers_initial_stocks():
    set_seed(11)
    model = PGPCM(hidden_k=(4, 4), hidden_q=(4, 4))
    device = torch.device("cpu")
    stocks = np.array([[8, 7, 6, 5, 4], [5, 4, 3, 2, 1]], dtype=np.float32)
    alt = np.array([2.5, 7.0], dtype=np.float32)
    mat = np.array([-3.0, 1.0], dtype=np.float32)
    ap = np.array([500.0, 800.0], dtype=np.float32)
    ph = np.array([6.0, 7.0], dtype=np.float32)
    with torch.no_grad():
        k = model.estimate_k(
            torch.tensor(stocks),
            torch.tensor(mat).reshape(-1, 1),
            torch.tensor(ap).reshape(-1, 1),
        ).numpy().reshape(-1)
    next_stocks, expected_emissions = forward_year(
        model,
        stocks,
        alt,
        mat,
        ap,
        k,
        ph,
        device=device,
        chunk_size=10,
    )
    recovered, emissions, capped = invert_year(
        model,
        next_stocks,
        alt,
        mat,
        ap,
        k,
        ph,
        device=device,
        chunk_size=10,
        lambda_cap=None,
    )
    assert capped == 0
    assert np.allclose(recovered, stocks, atol=2e-5)
    assert np.allclose(emissions, expected_emissions, atol=2e-5)


def test_lambda_cap_is_reported():
    model = PGPCM(hidden_k=(4, 4), hidden_q=(4, 4))
    next_stocks = np.ones((1, 5), dtype=np.float32)
    recovered, _, capped = invert_year(
        model,
        next_stocks,
        np.array([10], dtype=np.float32),
        np.array([10], dtype=np.float32),
        np.array([1000], dtype=np.float32),
        np.array([10], dtype=np.float32),
        np.array([6], dtype=np.float32),
        device=torch.device("cpu"),
        chunk_size=1,
        lambda_cap=0.01,
    )
    assert capped > 0
    assert np.isfinite(recovered).all()
