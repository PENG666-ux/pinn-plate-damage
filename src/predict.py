"""Query the wavefield and equivalent areal density of one fitted plate case."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .pinn import PINN
from .runtime import file_digest, make_run_dir, run_cli, select_device, write_json
from .sampling import load_csv_file, validate_query


@torch.no_grad()
def predict_frame(model: PINN, frame: pd.DataFrame, batch_size: int = 4096) -> pd.DataFrame:
    """Evaluate normalized t,x,y rows in order. Keep u when available for comparison."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    result = validate_query(frame)
    coords = result[["t", "x", "y"]].to_numpy()
    outputs = np.empty((len(frame), 2))
    for start in range(0, len(frame), batch_size):
        rows = slice(start, start + batch_size)
        points = torch.tensor(coords[rows], device=model.device, dtype=model.dtype)
        t, x, y = points.split(1, dim=1)
        fields = torch.cat((model.forward(t, x, y), model.effective_density(x, y)), dim=1)
        outputs[rows] = fields.cpu().numpy()
    if not np.isfinite(outputs).all():
        raise FloatingPointError("Non-finite model predictions.")
    result[["u_pred", "sigma_kg_m2"]] = outputs
    return result


def main(argv=None) -> dict:
    """Run checkpoint-only prediction and report input-point fit if u is supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted version 2 .pth file")
    parser.add_argument("--input", type=Path, required=True, help="CSV with t,x,y and optional u")
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--plots", action="store_true", help="Save a fit diagnostic (requires u)")
    args = parser.parse_args(argv)
    frame = load_csv_file(args.input, require_u=False)
    if args.plots and "u" not in frame:
        raise ValueError("--plots needs observations in column u.")
    device = select_device(args.device)
    model = PINN.from_checkpoint(args.checkpoint, device=device)
    result = predict_frame(model, frame, args.batch_size)
    metrics = {
        "stage": model.stage,
        "smoke": model.smoke,
        "rows": len(result),
        "input_sha256": file_digest(args.input),
        "checkpoint_sha256": file_digest(args.checkpoint),
        "device": str(device),
        "candidates": model.candidates() if model.stage > 1 else [],
        "physical_spans": {"x_m": model.Lx, "y_m": model.Ly, "t_s": model.T_phys},
        "metric_scope": "input rows only, independence from training data unknown",
    }
    if "u" in result:
        diff = (result.u_pred - result.u).to_numpy()
        with np.errstate(over="raise", invalid="raise"):
            metrics["rmse_input"] = float(np.sqrt(np.mean(diff**2)))
            metrics["mae_input"] = float(np.mean(np.abs(diff)))
    output = make_run_dir(args.output)
    result.to_csv(output / "predictions.csv", index=False, mode="x")
    if args.plots:
        from .plot import save_wavefield_diagnostic

        save_wavefield_diagnostic(result, output / "wavefield_fit.png", smoke=bool(model.smoke))
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))
    return metrics


def cli() -> None:
    """Console entry point."""
    run_cli(main)


if __name__ == "__main__":
    cli()
