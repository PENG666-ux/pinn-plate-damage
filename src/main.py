"""Fit a healthy wavefield and invert one damaged case, or reuse a fitted baseline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
import torch

if __package__ in (None, ""):  # Keep the original python src/main.py entry point.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from . import config
from .pinn import PINN
from .runtime import file_digest, make_run_dir, run_cli, seeded_run, select_device, write_json
from .sampling import generate_pde_points, lhs_points, load_csv_folder, uniform_grid_sample
from .settings import resolve_settings, simulation_settings


def parse_args(argv=None):
    """Parse training inputs, budgets and artifact options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--healthy", type=Path, help="Healthy measurements (default data/healthy)")
    parser.add_argument("--damaged", type=Path, default=Path(config.DATA_DAMAGE))
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--pretrain", type=Path, help="Healthy simulation CSV folder before transfer")
    sources.add_argument("--baseline", type=Path, help="Reuse a compatible healthy Stage I checkpoint")
    parser.add_argument("--config", type=Path, help="JSON overrides, e.g. configs/example.json")
    parser.add_argument("--output", type=Path, default=Path("results/run"), help="New or empty directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, help="Random seed, overrides R_SEED")
    parser.add_argument("--smoke", action="store_true", help="Use a tiny execution-only budget")
    parser.add_argument("--plots", action="store_true", help="Save loss, candidate and displacement figures")
    args = parser.parse_args(argv)
    if args.baseline and args.healthy:
        parser.error("--baseline replaces healthy training. Omit --healthy when reusing a checkpoint.")
    if not args.baseline and not args.healthy:
        args.healthy = Path(config.DATA_HEALTHY)
    return args


def _observations(path, settings, sampling, records, name):
    frame = load_csv_folder(path)
    rows = len(frame)
    if sampling == "grid":
        frame = uniform_grid_sample(
            frame,
            grid_size=settings.GRID_SIZE,
            num_time_points=settings.N_TIME_POINTS,
            tol=settings.SAMPLING_TOL,
        )
    # Fingerprint exactly the ordered float64 rows used, independent of file layout.
    values = np.ascontiguousarray(frame[["t", "x", "y", "u"]], dtype="<f8")
    records[name] = {
        "unique_rows": rows,
        "used_rows": len(frame),
        "used_receivers": len(frame[["x", "y"]].drop_duplicates()),
        "used_sha256": sha256(values).hexdigest(),
    }
    return frame


def build_model(df: pd.DataFrame, device, settings=None) -> PINN:
    """Build a float64 model from validated observations and independent PDE points."""
    if settings is None:
        settings = resolve_settings()
    points = (
        lhs_points(settings.N_PDE) if settings.COLLOCATION == "lhs" else generate_pde_points(settings.N_PDE)
    )
    data = (df[name].to_numpy().reshape(-1, 1) for name in ("t", "x", "y", "u"))
    return PINN(*data, *points, device=device, settings=settings)


def _fit_healthy(model, settings, *, transfer=False):
    if transfer:
        model.set_finetune_mode()
    epochs = settings.FINETUNE_EPOCHS if transfer else settings.S1_ADAM_EPOCHS
    model.train(epochs, settings.BATCH_SIZE, stage=1)
    if not transfer and settings.S1_LBFGS_EPOCHS:
        model.train_lbfgs(
            settings.S1_LBFGS_EPOCHS, subset=settings.PDE_LBFGS_SUBSET, max_iter=settings.LBFGS_MAX_ITER
        )


def _load_baseline(path, device, settings):
    model = PINN.from_checkpoint(path, device=device)
    if model.stage != 1:
        raise ValueError("--baseline must be a healthy Stage I checkpoint.")
    expected = [3] + [settings.WIDTH] * settings.DEPTH + [1]
    if model.layers != expected or model.net.laaf != settings.LAAF:
        raise ValueError("Baseline architecture differs. Use the original WIDTH, DEPTH and LAAF.")
    for name, key in (
        ("E", "E"),
        ("nu", "NU"),
        ("rho", "RHO0"),
        ("h", "H_PLATE"),
        ("Lx", "X_PHYSICAL"),
        ("Ly", "Y_PHYSICAL"),
        ("T_phys", "T_PHYSICAL"),
    ):
        if getattr(model, name) != getattr(settings, key):
            raise ValueError(f"Baseline {key} differs. Refit for the new plate or normalization.")
    return model


def _learn_baseline(args, settings, device, healthy, simulation, models):
    if simulation is not None:
        sim = simulation_settings(settings)
        pretrain = build_model(simulation, device, sim)
        pretrain.smoke = args.smoke
        _fit_healthy(pretrain, sim)
        pretrain.save_model(args.output / "pretrain_model.pth")
        models["pretrain"] = pretrain
    baseline = build_model(healthy, device, settings)
    baseline.smoke = args.smoke
    if simulation is not None:
        baseline.net.load_state_dict(pretrain.net.state_dict())
    _fit_healthy(baseline, settings, transfer=simulation is not None)
    baseline.save_model(args.output / "stage1_model.pth")
    models["stage1"] = baseline
    return baseline


def _invert(args, settings, device, baseline, damaged, models):
    # Start independently of the number of random draws used to train the baseline.
    joint = build_model(damaged, device, settings)
    joint.smoke = args.smoke
    joint.net.load_state_dict(baseline.net.state_dict())
    joint.train(settings.S2_EPOCHS, settings.BATCH_SIZE, stage=2)
    joint.save_model(args.output / "stage2_model.pth")
    models["stage2"] = joint

    final = build_model(damaged, device, settings)
    final.load_model(args.output / "stage2_model.pth")
    final.train(settings.S3_EPOCHS, settings.BATCH_SIZE, stage=3, start_epoch=settings.S2_EPOCHS)
    final.save_model(args.output / "stage3_final_model.pth")
    final.save_damage_params(args.output / "damage_params_final.npz")
    models["stage3"] = final
    return final


def _plot_run(models, final, damaged, args):
    from .plot import save_diagnostics, save_wavefield_diagnostic
    from .predict import predict_frame

    save_diagnostics(models, final, args.output, smoke=args.smoke)
    save_wavefield_diagnostic(
        predict_frame(final, damaged), args.output / "wavefield_fit.png", smoke=args.smoke
    )


def main(argv=None) -> dict:
    """Validate inputs, execute both stages, and return the final training diagnostics."""
    args = parse_args(argv)
    settings = resolve_settings(args.config, smoke=args.smoke, seed=args.seed)
    device = select_device(args.device)
    records = {}
    damaged = _observations(args.damaged, settings, settings.SAMPLING, records, "damaged")
    healthy = simulation = None
    if args.baseline:
        baseline = _load_baseline(args.baseline, device, settings)
        if baseline.smoke and not args.smoke:
            raise ValueError("A smoke checkpoint may only be reused with --smoke.")
        records["baseline"] = {"sha256": file_digest(args.baseline)}
    else:
        healthy = _observations(args.healthy, settings, settings.SAMPLING, records, "healthy")
        if args.pretrain:
            simulation = _observations(
                args.pretrain, settings, settings.PRETRAIN_SAMPLING, records, "pretrain"
            )

    identical = healthy is not None and healthy.equals(damaged)
    if identical:
        print("WARNING: identical healthy and damaged observations. No damage contrast is present.")
    if args.smoke:
        print("SMOKE RUN: execution check only. No localization accuracy is measured.")
    print(f"Device: {device}, output: {args.output}")
    output = make_run_dir(args.output)
    write_json(
        output / "config.json",
        {
            "settings": vars(settings),
            "run": {
                "device": str(device),
                "smoke": args.smoke,
                "plots": args.plots,
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pandas": pd.__version__,
                "cuda": torch.version.cuda,
                "inputs": records,
            },
            "data_convention": "Normalized t,x,y in [0,1]. Measured cases share the intact response scale.",
        },
    )
    start = time.perf_counter()
    models = {}
    if not args.baseline:
        with seeded_run(settings.R_SEED, device, smoke=args.smoke):
            baseline = _learn_baseline(args, settings, device, healthy, simulation, models)
    # A separate stream permits paired comparisons with and without baseline reuse.
    with seeded_run((settings.R_SEED + 1) % 2**32, device, smoke=args.smoke):
        final = _invert(args, settings, device, baseline, damaged, models)
    metrics = final.evaluate()
    metrics.update(
        smoke=args.smoke,
        elapsed_seconds=time.perf_counter() - start,
        evaluation_scope="training observations only",
        identical_inputs=identical if healthy is not None else None,
        transfer_pretraining_used=simulation is not None if not args.baseline else None,
        baseline_reused=args.baseline is not None,
    )
    if args.plots:
        _plot_run(models, final, damaged, args)
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics


def cli() -> None:
    """Console entry point."""
    run_cli(main)


if __name__ == "__main__":
    cli()
