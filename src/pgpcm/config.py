from typing import Dict, List, Tuple

X_COLS = ["C1", "C2", "C3", "C4", "C5", "ALT", "MAT", "AP", "pH"]
REQUIRED_COLS = X_COLS + ["Rh_obs"]
SEED = 42

MIN_MAX: Dict[str, Dict[str, float]] = {
    "S": {"min": 0.0, "max": 60.0},
    "MAT": {"min": -20.0, "max": 10.0},
    "AP": {"min": 0.0, "max": 1500.0},
    "pH": {"min": 3.0, "max": 9.0},
}
EPS_MINMAX = 1e-12
K_FEATURES = ["S", "MAT", "AP"]

KFOLDS = 5

HPARAM2_STAGE1_GRID = {
    "HIDDEN_K": [(32, 32)],
    "HIDDEN_Q": [(64, 64)],
    "LR": [5e-4, 7e-4, 1e-3, 1.3e-3, 1.6e-3, 2e-3],
    "WEIGHT_DECAY": [0.0, 1e-6, 1e-5, 3e-5],
    "BATCH_SIZE": [8, 16],
    "EPOCHS": [4000, 5000, 6000],
}
HPARAM2_STAGE2_HIDDEN_K = [(24, 24), (32, 32), (48, 32), (48, 48)]
HPARAM2_STAGE2_HIDDEN_Q = [(48, 48), (64, 64), (96, 64)]
HPARAM2_STAGE2_TOP_N = 5
HPARAM2_RESEED_EVAL_SEEDS = [101, 202, 303, 404, 505, 606, 707, 808, 909, 1001]

LAYER_BOUNDS: List[Tuple[float, float]] = [
    (0.0, 1.0),
    (1.0, 2.0),
    (2.0, 3.0),
    (3.0, 6.0),
    (6.0, 10.0),
]
LAYER_THICKNESS = [bottom - top for top, bottom in LAYER_BOUNDS]

