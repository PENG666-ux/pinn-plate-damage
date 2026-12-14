"""Generate a healthy analytic mode for execution checks, not damage validation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.settings import resolve_settings


def _write_demo(output: Path, csv_data: str, metadata: dict) -> None:
    """Allow identical reruns without overwriting or mixing existing datasets."""
    folders = [output / "healthy", output / "damaged"]
    csv_bytes = csv_data.encode("utf-8")
    files = {folder / "mode.csv": csv_bytes for folder in folders}
    files[output / "metadata.json"] = json.dumps(metadata, indent=2).encode("utf-8")
    files[output / "README.txt"] = (
        b"SYNTHETIC EXECUTION DEMO ONLY\n"
        b"healthy/mode.csv and damaged/mode.csv contain the SAME undamaged "
        b"analytic free-vibration mode. No damage was simulated.\n"
        b"This verifies CSV loading, derivatives, optimisation, and persistence. "
        b"It provides no evidence of damage-identification accuracy.\n"
        b"All t,x,y are normalised to [0,1] and u uses the same unit amplitude.\n"
    )

    # Check both roles before writing either one.
    for folder in folders:
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise FileExistsError(f"Choose a new demo directory. Invalid destination {folder}.")
        if folder.exists():
            for path in folder.iterdir():
                if path.suffix.lower() == ".csv" and path not in files:
                    raise FileExistsError(f"Choose a new demo directory to avoid mixing data with {path}.")
    for path, contents in files.items():
        if path.is_symlink() or (
            path.exists()
            and (not path.is_file() or path.stat().st_size != len(contents) or path.read_bytes() != contents)
        ):
            raise FileExistsError(f"Choose a new demo directory to avoid overwriting {path}.")
    for path, contents in files.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(contents)


def generate_demo(
    output: Path, spatial: int = 5, snapshots: int = 8, *, config: str | Path | None = None
) -> dict:
    """Write identical healthy/damaged inputs to exercise the entire pipeline.

    The simply supported free-vibration mode satisfies the homogeneous plate PDE.
    The mode uses the target plate properties from the supplied training JSON.
    No damage is present in either file. These files cannot validate damage
    localisation, sizing, transfer to experiments, or the paper's reported errors.
    """
    if spatial < 3 or snapshots < 3:
        raise ValueError("Use at least 3 spatial coordinates and 3 snapshots.")
    settings = resolve_settings(config)
    tt, xx, yy = np.meshgrid(
        np.linspace(0, 1, snapshots),
        np.linspace(0, 1, spatial),
        np.linspace(0, 1, spatial),
        indexing="ij",
    )
    rigidity = settings.E * settings.H_PLATE**3 / (12 * (1 - settings.NU**2))
    omega_star = (
        np.sqrt(rigidity / (settings.RHO0 * settings.H_PLATE))
        * np.pi**2
        * (settings.X_PHYSICAL**-2 + settings.Y_PHYSICAL**-2)
        * settings.T_PHYSICAL
    )
    if not np.isfinite(omega_star) or omega_star <= 0:
        raise ValueError("Plate scales must yield a finite positive angular frequency.")
    uu = np.sin(np.pi * xx) * np.sin(np.pi * yy) * np.cos(omega_star * tt)
    df = pd.DataFrame(
        {
            "t": tt.ravel(),
            "x": xx.ravel(),
            "y": yy.ravel(),
            "u": uu.ravel(),
        }
    )
    metadata = {
        "purpose": "Engineering execution smoke test only",
        "damage_present": False,
        "damaged_folder_is_identical_to_healthy": True,
        "formula": "u=sin(pi*x)*sin(pi*y)*cos(omega_star*t)",
        "boundary_condition": "Simply supported analytic mode; not a paper experiment",
        "omega_star": float(omega_star),
        "rows_per_dataset": len(df),
        "material": {
            "young_modulus_pa": settings.E,
            "poisson_ratio": settings.NU,
            "density_kg_m3": settings.RHO0,
            "thickness_m": settings.H_PLATE,
        },
        "physical_scales": {
            "x_m": settings.X_PHYSICAL,
            "y_m": settings.Y_PHYSICAL,
            "t_s": settings.T_PHYSICAL,
        },
        "shared_displacement_scale": "Arbitrary common unit amplitude for both files",
    }
    _write_demo(Path(output).resolve(), df.to_csv(index=False, lineterminator="\n"), metadata)
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    parser.add_argument("--config", type=Path, help="Training JSON defining the target plate and time span.")
    parser.add_argument("--spatial", type=int, default=5)
    parser.add_argument("--snapshots", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        metadata = generate_demo(args.output, args.spatial, args.snapshots, config=args.config)
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
