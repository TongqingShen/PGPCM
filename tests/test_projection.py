import numpy as np
import torch

from pgpcm.model import PGPCM, set_seed
from pgpcm.projection import forward_year


def test_recursive_projection_uses_previous_end_state():
    set_seed(5)
    model = PGPCM(hidden_k=(4, 4), hidden_q=(4, 4))
    device = torch.device("cpu")
    initial = np.full((3, 5), 5.0, dtype=np.float32)
    alt = np.full(3, 10.0, dtype=np.float32)
    mat = np.zeros(3, dtype=np.float32)
    ap = np.full(3, 500.0, dtype=np.float32)
    ph = np.full(3, 6.0, dtype=np.float32)
    with torch.no_grad():
        k = model.estimate_k(
            torch.tensor(initial), torch.tensor(mat).reshape(-1, 1), torch.tensor(ap).reshape(-1, 1)
        ).numpy().reshape(-1)
    year1, emissions1 = forward_year(
        model, initial, alt, mat, ap, k, ph, device=device, chunk_size=2
    )
    year2, emissions2 = forward_year(
        model, year1, alt, mat, ap, k, ph, device=device, chunk_size=2
    )
    assert np.all(year1 < initial)
    assert np.all(year2 < year1)
    assert np.all(emissions2 < emissions1)


def test_surface_input_only_changes_first_remaining_pool():
    model = PGPCM(hidden_k=(4, 4), hidden_q=(4, 4))
    stocks = np.full((1, 5), 5.0, dtype=np.float32)
    drivers = np.array([1.0], dtype=np.float32)
    k = np.array([0.01], dtype=np.float32)
    no_input, _ = forward_year(
        model, stocks, drivers, drivers, drivers, k, drivers,
        device=torch.device("cpu"), chunk_size=1,
    )
    with_input, _ = forward_year(
        model, stocks, drivers, drivers, drivers, k, drivers,
        device=torch.device("cpu"), chunk_size=1,
        surface_input_ratio=0.1, apply_surface_input=True,
    )
    assert np.isclose(with_input[0, 0], no_input[0, 0] * 1.1)
    assert np.allclose(with_input[0, 1:], no_input[0, 1:])
