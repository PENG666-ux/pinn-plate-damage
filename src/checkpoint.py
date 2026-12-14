"""Version 2 stage-transfer artifacts, shared by training and inference."""

import itertools
import math
import pickle
from pathlib import Path

import numpy as np
import torch

PHYSICS = ("E", "nu", "rho", "h", "Lx", "Ly", "T_phys", "D", "delta_sig", "beta")
RAW_PARAMETERS = ("raw_alpha", "raw_x_i", "raw_y_i", "raw_r_i")
HISTORIES = (
    "ep_log",
    "loss_log",
    "loss_pde_log",
    "loss_data_log",
    "loss_reg_r_log",
    "loss_reg_g_log",
    "beta_log",
    "damage_ep_hist",
    "alpha_hist",
    "x_i_hist",
    "y_i_hist",
    "r_i_hist",
    "lbfgs_loss_hist",
    "lbfgs_pde_hist",
    "lbfgs_data_hist",
    "lbfgs_grad_norms",
    "gradient_history",
    "gradient_epochs",
)


def _plain(value):
    """Keep weights-only loading possible even for NumPy histories."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def save_checkpoint(model, path: str | Path) -> None:
    """Save learned state, scales and traces without observations or optimizer state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": 2,
        "net": model.net.state_dict(),
        "layers": model.layers,
        "physics": {name: _plain(getattr(model, name)) for name in PHYSICS},
        "stage": model.stage,
        "global_step": model.global_step,
        "finetune_mode": model.finetune_mode,
        "radius_released": model.radius_released,
        "lb": model.lb,
        "ub": model.ub,
        "loss_weights": _plain([model.w_pde, model.w_data, model.w_reg_r, model.w_reg_g]),
    }
    state.update({name: getattr(model, name).detach() for name in RAW_PARAMETERS})
    state.update({name: _plain(getattr(model, name)) for name in HISTORIES})
    if model.smoke is not None:
        if type(model.smoke) is not bool:
            raise ValueError("Checkpoint smoke marker must be boolean or omitted.")
        state["smoke"] = model.smoke
    torch.save(state, path)


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_tensor(value, shape, name) -> None:
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.dtype != torch.float64
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"Invalid checkpoint tensor {name}, expected finite float64 with shape {shape}.")


def _validate_physics(physics) -> None:
    if (
        not isinstance(physics, dict)
        or set(physics) != set(PHYSICS)
        or not all(_finite(v) for v in physics.values())
    ):
        raise ValueError("Missing, non-finite or unknown physical metadata.")
    positive = ("E", "rho", "h", "Lx", "Ly", "T_phys", "D", "beta")
    if any(physics[k] <= 0 for k in positive) or not -1 < physics["nu"] < 0.5 or physics["delta_sig"] < 0:
        raise ValueError("Invalid material properties or normalization scales.")
    rigidity = physics["E"] * physics["h"] ** 3 / (12 * (1 - physics["nu"] ** 2))
    if not math.isclose(physics["D"], rigidity, rel_tol=1e-12):
        raise ValueError("Checkpoint bending rigidity disagrees with material properties.")


def _validate_network(layers, net) -> None:
    if (
        not isinstance(layers, list)
        or len(layers) < 3
        or layers[0] != 3
        or layers[-1] != 1
        or not all(type(n) is int and n > 0 for n in layers)
        or not isinstance(net, dict)
    ):
        raise ValueError("Invalid checkpoint network architecture.")
    laaf = "alphas.0" in net
    shapes = {}
    for i, (n_in, n_out) in enumerate(itertools.pairwise(layers)):
        shapes[f"weights.{i}"] = (n_in, n_out)
        shapes[f"biases.{i}"] = (1, n_out)
        if laaf and i < len(layers) - 2:
            shapes[f"alphas.{i}"] = (n_out,)
    if laaf:
        # Older v2 networks serialized an unused scale for the linear output.
        net.pop(f"alphas.{len(layers) - 2}", None)
    if set(shapes) != set(net):
        raise ValueError("Checkpoint parameter names disagree with architecture.")
    for name, shape in shapes.items():
        _check_tensor(net[name], shape, name)


def load_checkpoint(path: str | Path, device: str | torch.device) -> dict:
    """Read and check metadata before touching a live model or allocating another network."""
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise ValueError("Cannot read a weights-only checkpoint.") from exc
    if not isinstance(state, dict) or state.get("format_version") != 2:
        raise ValueError("Expected a version 2 checkpoint with physical metadata.")
    _validate_physics(state.get("physics"))
    _validate_network(state.get("layers"), state.get("net"))
    if "smoke" in state and type(state["smoke"]) is not bool:
        raise ValueError("Invalid checkpoint smoke marker.")
    alpha = state.get("raw_alpha")
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 1 or not len(alpha):
        raise ValueError("Invalid checkpoint candidate count.")
    for name in RAW_PARAMETERS:
        _check_tensor(state.get(name), alpha.shape, name)
    for name, expected in (("lb", 0.0), ("ub", 1.0)):
        _check_tensor(state.get(name), (3,), name)
        if not (state[name] == expected).all():
            raise ValueError("Checkpoint requires the fixed normalized domain [0,1].")
    if (
        type(state.get("stage")) is not int
        or state["stage"] not in (1, 2, 3)
        or type(state.get("global_step")) is not int
        or state["global_step"] < 0
        or type(state.get("finetune_mode")) is not bool
        or type(state.get("radius_released")) is not bool
        or not all(isinstance(state.get(name), list) for name in HISTORIES)
    ):
        raise ValueError("Invalid stage or missing checkpoint history.")
    weights = state.get("loss_weights")
    if not isinstance(weights, list) or len(weights) != 4 or not all(_finite(w) and w >= 0 for w in weights):
        raise ValueError("Invalid checkpoint loss weights.")
    return state
