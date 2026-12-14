"""Validate per-run overrides without modifying module-level defaults."""

from copy import deepcopy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

from . import config


def _defaults() -> dict:
    # CLI-only options and obsolete switches do not belong in a reusable config.
    exclude = {"DATA_HEALTHY", "DATA_DAMAGE", "ENABLE_PLOTS"}
    return {k: deepcopy(v) for k, v in vars(config).items() if k.isupper() and k not in exclude}


_SMOKE = dict(
    WIDTH=8,
    DEPTH=2,
    N_PDE=12,
    PDE_LBFGS_SUBSET=12,
    BATCH_SIZE=16,
    LBFGS_MAX_ITER=2,
    GRID_SIZE=3,
    N_TIME_POINTS=4,
    SAMPLING="grid",
    PRETRAIN_SAMPLING="grid",
    S1_ADAM_EPOCHS=1,
    S1_LBFGS_EPOCHS=1,
    FINETUNE_EPOCHS=1,
    S2_EPOCHS=2,
    S3_EPOCHS=1,
    S2_EARLY_PHASE=1,
    ADAPTIVE_UPDATE_INTERVAL=1,
    F_MNTR=1,
)

_CHOICES = {
    "COLLOCATION": ("lhs", "mixed"),
    "SAMPLING": ("all", "grid"),
    "PRETRAIN_SAMPLING": ("all", "grid"),
    "ACTIVATION": ("tanh",),
    "F_SCL": ("minmax",),
    "W_INIT": ("xavier", "uniform"),
    "B_INIT": ("zeros", "uniform"),
    "F_IN": (3,),
    "F_OUT": (1,),
}


def _unique(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _finite(value) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max and math.isfinite(value)


def _validate_candidates(s: SimpleNamespace) -> None:
    for key in ("INIT_POSITIONS", "INIT_ALPHA", "INIT_RADII_MM"):
        values = getattr(s, key)
        if not isinstance(values, list) or len(values) != s.K_MAX:
            raise ValueError(f"{key} needs exactly K_MAX entries.")
    for xy in s.INIT_POSITIONS:
        if (
            not isinstance(xy, (tuple, list))
            or len(xy) != 2
            or not all(_finite(v) and 0.04 < v < 0.96 for v in xy)
        ):
            raise ValueError("INIT_POSITIONS requires pairs of coordinates in (0.04,0.96).")
    if not all(_finite(v) and 0 < v < 1 for v in s.INIT_ALPHA):
        raise ValueError("INIT_ALPHA must contain gates in (0,1).")
    if not all(_finite(v) and v > 1 for v in s.INIT_RADII_MM):
        raise ValueError("INIT_RADII_MM must contain radii greater than 1 mm.")


def _validate(settings: dict, defaults: dict) -> None:
    for key, value in settings.items():
        default = defaults[key]
        if key in _CHOICES and value not in _CHOICES[key]:
            raise ValueError(f"{key} must be one of {_CHOICES[key]}.")
        if isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f"{key} must be boolean.")
        elif type(default) is int:
            minimum = 0 if key in {"S1_LBFGS_EPOCHS", "R_SEED"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}.")
        elif isinstance(default, float) or default is None:
            if default is None and value is None:
                continue
            if not _finite(value):
                raise ValueError(f"{key} must be a finite number.")
            if key == "NU":
                if not -1 < value < 0.5:
                    raise ValueError("NU must lie in (-1,0.5).")
            elif key.startswith("W_REG_"):
                if value < 0:
                    raise ValueError(f"{key} must be non-negative.")
            elif value <= 0:
                raise ValueError(f"{key} must be positive for inversion.")
    if settings["R_SEED"] >= 2**32:
        raise ValueError("R_SEED must be below 2**32.")
    if settings["S2_EARLY_PHASE"] >= settings["S2_EPOCHS"]:
        raise ValueError("S2_EARLY_PHASE must leave at least one epoch for radius updates in S2_EPOCHS.")
    _validate_candidates(SimpleNamespace(**settings))


def resolve_settings(
    path: str | Path | None = None, *, smoke: bool = False, seed: int | None = None
) -> SimpleNamespace:
    """Load a flat JSON object. Smoke overrides the budget and CLI seed takes precedence."""
    defaults = _defaults()
    overrides = (
        {}
        if path is None
        else json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    )
    if not isinstance(overrides, dict):
        raise ValueError("Configuration must be a JSON object of uppercase settings.")
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    settings = defaults | overrides
    _validate(settings, defaults)
    if smoke:
        settings.update(_SMOKE)
    if seed is not None:
        settings["R_SEED"] = seed
    _validate(settings, defaults)
    return SimpleNamespace(**settings)


def simulation_settings(settings: SimpleNamespace) -> SimpleNamespace:
    """Resolve the spans of the simulation grid for Stage I only."""
    result = vars(settings).copy()
    for axis in ("X_PHYSICAL", "Y_PHYSICAL", "T_PHYSICAL"):
        if result[f"PRETRAIN_{axis}"] is not None:
            result[axis] = result[f"PRETRAIN_{axis}"]
    return SimpleNamespace(**result)
