"""Temperature, precipitation and thaw attribution in PGPCM."""
import numpy as np

CASES: dict[str, tuple[bool, bool, bool]] = {
    "E000": (False, False, False),
    "E100": (True, False, False),
    "E010": (False, True, False),
    "E001": (False, False, True),
    "E110": (True, True, False),
    "E101": (True, False, True),
    "E011": (False, True, True),
    "E111": (True, True, True),
}

EFFECT_FORMULAS: dict[str, dict[str, float]] = {
    "MAT": {"E100": 1, "E000": -1},
    "AP": {"E010": 1, "E000": -1},
    "ALT": {"E001": 1, "E000": -1},
    "MAT_AP": {"E110": 1, "E100": -1, "E010": -1, "E000": 1},
    "MAT_ALT": {"E101": 1, "E100": -1, "E001": -1, "E000": 1},
    "AP_ALT": {"E011": 1, "E010": -1, "E001": -1, "E000": 1},
    "MAT_AP_ALT": {
        "E111": 1,
        "E110": -1,
        "E101": -1,
        "E011": -1,
        "E100": 1,
        "E010": 1,
        "E001": 1,
        "E000": -1,
    },
    "total_change": {"E111": 1, "E000": -1},
}


def case_drivers(case, drivers, baseline_alt):
    """Fix MAT/AP to the first modeled year and ALT to baseline where requested."""
    vary_mat, vary_ap, vary_alt = CASES[case]
    ref = None
    for year, fields in drivers:
        if ref is None:
            ref = {key: np.asarray(fields[key]).copy() for key in ("MAT", "AP")}
        yield year, {
            "MAT": fields["MAT"] if vary_mat else ref["MAT"],
            "AP": fields["AP"] if vary_ap else ref["AP"],
            "ALT": fields["ALT"] if vary_alt else baseline_alt,
            "NPP": fields["NPP"],
        }


def decompose(values):
    """Apply the eight-case contrasts to like-for-like annual or cumulative fluxes."""
    if set(values) != set(CASES):
        raise ValueError("Expected the eight E000 through E111 factorial cases.")
    return {name: sum(values[key] * coefficient for key, coefficient in terms.items())
            for name, terms in EFFECT_FORMULAS.items()}
