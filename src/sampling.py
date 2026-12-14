"""Reproducible collocation sampling and validated, normalised CSV data."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree
from scipy.stats import qmc

_Points = tuple[np.ndarray, np.ndarray, np.ndarray]


def _count(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("Sample count must be a non-negative integer.")
    return int(n)


def _columns(points: np.ndarray) -> _Points:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return points[:, 0:1], points[:, 1:2], points[:, 2:3]


def lhs_points(
    n: int,
    t_range: tuple[float, float] = (0.0, 1.0),
    x_range: tuple[float, float] = (0.0, 1.0),
    y_range: tuple[float, float] = (0.0, 1.0),
    seed: int | None = None,
) -> _Points:
    """Latin hypercube points; omitted seed respects ``np.random.seed``."""
    n = _count(n)
    bounds = np.asarray([t_range, x_range, y_range], dtype=float)
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Each sampling range must have finite lower < upper.")
    if n == 0:
        return _columns(np.empty((0, 3)))
    if seed is None:
        seed = int(np.random.randint(0, 2**32 - 1, dtype=np.int64))
    points = qmc.LatinHypercube(d=3, seed=seed).random(n=n)
    return _columns(qmc.scale(points, bounds[:, 0], bounds[:, 1]))


def boundary_points(n: int) -> _Points:
    """Exactly n points on spatial edges, with t uniform on [0, 1]."""
    n = _count(n)
    points = np.random.uniform(size=(n, 3))
    edge = np.arange(n) % 4
    points[edge == 0, 1] = 0.0
    points[edge == 1, 1] = 1.0
    points[edge == 2, 2] = 0.0
    points[edge == 3, 2] = 1.0
    return _columns(points)


def _site_counts(n, centres, radii, weights):
    centres = np.asarray(centres, dtype=float).reshape(-1, 2)
    radii = np.asarray(radii, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if radii.shape != (len(centres),) or weights.shape != radii.shape:
        raise ValueError("Centres, radii and weights must have equal lengths.")
    if not len(weights):
        return centres, radii, np.empty(0, dtype=int)
    if (
        not np.isfinite(centres).all()
        or not np.isfinite(radii).all()
        or not np.isfinite(weights).all()
        or np.any(radii < 0)
        or np.any(weights < 0)
    ):
        raise ValueError("Damage sites and weights must be finite and non-negative.")
    if np.any((centres < 0) | (centres > 1)):
        raise ValueError("Normalised damage centres must be in [0, 1].")
    if weights.sum() == 0:
        return centres, radii, np.empty(0, dtype=int)
    return centres, radii, np.random.multinomial(n, weights / weights.sum())


def _damage_points(n, centres, radii, weights, *, y_scale, hires=False, sigma_factor=2.0):
    n = _count(n)
    if not np.isfinite(y_scale) or y_scale <= 0 or not np.isfinite(sigma_factor) or sigma_factor <= 0:
        raise ValueError("y_scale and sigma_factor must be finite and positive.")
    if n == 0:
        return _columns(np.empty((0, 3)))
    centres, radii, counts = _site_counts(n, centres, radii, weights)
    if not len(counts):
        return lhs_points(n)
    blocks = []
    for (cx, cy), radius, count in zip(centres, radii, counts, strict=True):
        if count == 0:
            continue
        sigma = max(radius * sigma_factor, 0.03 if hires else 0.05)
        xs = np.random.normal(cx, sigma, count)
        # Distances (including the minimum spread) are in units of Lx.
        # Convert y offsets to normalised y by multiplying by Lx/Ly.
        ys = np.random.normal(cy, sigma * y_scale, count)
        if hires:
            n_inside = int(count * 0.7)
            rs = radius * np.sqrt(np.random.uniform(size=n_inside))
            angles = np.random.uniform(0.0, 2.0 * np.pi, n_inside)
            xs[:n_inside] = cx + rs * np.cos(angles)
            ys[:n_inside] = cy + rs * np.sin(angles) * y_scale
        blocks.append(np.column_stack([np.random.uniform(size=count), np.clip(xs, 0, 1), np.clip(ys, 0, 1)]))
    return _columns(np.vstack(blocks))


def damage_focused_points(
    n: int,
    centres: ArrayLike,
    radii: ArrayLike,
    weights: ArrayLike,
    sigma_factor: float = 2.0,
    *,
    y_scale: float = 1.0,
) -> _Points:
    """Draw n Gaussian samples weighted by gate, with radii in Lx units and y_scale=Lx/Ly."""
    return _damage_points(n, centres, radii, weights, sigma_factor=sigma_factor, y_scale=y_scale)


def damage_focused_points_hires(
    n: int, centres: ArrayLike, radii: ArrayLike, weights: ArrayLike, *, y_scale: float = 1.0
) -> _Points:
    """Draw n points, about 70% within discs and 30% nearby, with y_scale=Lx/Ly."""
    return _damage_points(n, centres, radii, weights, hires=True, sigma_factor=1.5, y_scale=y_scale)


def generate_pde_points(
    N: int,
    stage: int = 1,
    epoch: int = 0,
    alpha_vals: ArrayLike | None = None,
    x_vals: ArrayLike | None = None,
    y_vals: ArrayLike | None = None,
    r_vals: ArrayLike | None = None,
    stage2_switch: int = 2000,
    *,
    y_scale: float = 1.0,
) -> _Points:
    """Mix collocation points using stage-local epochs starting at one.

    Stage 2 stays global for the first stage2_switch epochs, while radii
    are frozen. Focused points use r_vals in Lx units and y_scale=Lx/Ly.
    Edge samples enforce the PDE without imposing a boundary loss.
    """
    N = _count(N)
    if stage not in (1, 2, 3):
        raise ValueError("stage must be 1, 2 or 3.")
    if stage == 1 or (stage == 2 and epoch <= stage2_switch):
        n_global = int(N * 0.8)
        groups = [lhs_points(n_global), boundary_points(N - n_global)]
    else:
        n_damage = int(N * (0.6 if stage == 2 else 0.8))
        n_global = int(N * (0.3 if stage == 2 else 0.15))
        n_boundary = N - n_damage - n_global
        alpha = np.asarray(alpha_vals if alpha_vals is not None else [], dtype=float)
        if alpha.ndim != 1 or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
            raise ValueError("Gate values must be a finite vector in [0, 1].")
        active = np.flatnonzero(alpha > 1e-3)
        if len(active):
            if any(np.shape(v) != alpha.shape for v in (x_vals, y_vals, r_vals)):
                raise ValueError("Active gates require matching x_vals, y_vals and r_vals.")
            centres = np.column_stack((x_vals, y_vals))[active]
            sampler = damage_focused_points_hires if stage == 3 else damage_focused_points
            damage = sampler(n_damage, centres, np.asarray(r_vals)[active], alpha[active], y_scale=y_scale)
        else:
            damage = lhs_points(n_damage)
        groups = [lhs_points(n_global), boundary_points(n_boundary), damage]
    return tuple(np.vstack([group[i] for group in groups]) for i in range(3))


def to_tensor(arr: ArrayLike, device: str | torch.device, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Convert an array to the training dtype and device."""
    return torch.as_tensor(arr, dtype=dtype, device=device)


def _numeric_columns(df: pd.DataFrame, source: str, *, require_u: bool) -> pd.DataFrame:
    required = ["t", "x", "y"]
    if require_u or "u" in df:
        required.append("u")
    if not df.columns.is_unique:
        raise ValueError(f"{source}: duplicate CSV columns.")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{source}: missing CSV columns {sorted(missing)}.")
    if df.empty:
        raise ValueError(f"{source}: no data rows.")
    try:
        if any(pd.api.types.is_bool_dtype(df[name]) for name in required):
            raise ValueError("Boolean measurements are ambiguous.")
        df = df.loc[:, required].astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: {','.join(required)} must all be numeric.") from exc
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"{source}: data contains NaN or infinity.")
    if ((df[["t", "x", "y"]] < 0) | (df[["t", "x", "y"]] > 1)).any().any():
        raise ValueError(f"{source}: normalised t,x,y must lie in [0,1].")
    return df


def validate_query(df: pd.DataFrame, source: str = "query") -> pd.DataFrame:
    """Check coordinates and optional observations without sorting or deduplicating."""
    return _numeric_columns(df, source, require_u=False)


def validate_dataframe(df: pd.DataFrame, source: str = "data") -> pd.DataFrame:
    """Validate, deduplicate and order normalised training observations.

    Measurements must share scales across healthy and damaged cases. Explicit
    simulation spans may differ. No scales are inferred from sensor locations.
    """
    df = _numeric_columns(df, source, require_u=True)
    df = df.drop_duplicates().sort_values(["x", "y", "t"], kind="stable")
    if df.duplicated(["t", "x", "y"]).any():
        raise ValueError(f"{source}: conflicting u values at the same t,x,y.")
    return df.reset_index(drop=True)


def load_csv_file(path: str | Path, *, require_u: bool = True) -> pd.DataFrame:
    """Read a UTF-8 CSV with normalised coordinates and optional observations.

    Training requires u and deduplicates observations. With require_u=False,
    prediction queries retain their order and multiplicity. A supplied u is
    always checked for finite values.
    """
    path = Path(path)
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            # pandas can silently interpret an extra leading field as an index
            # and rename duplicate headers, changing which values enter the PDE.
            reader = csv.reader(stream, strict=True)
            header = next((row for row in reader if row), [])
            if (
                not header
                or len(set(header)) != len(header)
                or any(not field.strip() or "\0" in field for field in header)
            ):
                raise ValueError(f"{path}: empty, invalid or duplicate CSV header.")
            for row in reader:
                if row and (len(row) != len(header) or any("\0" in field for field in row)):
                    raise ValueError(f"{path}: malformed CSV row at line {reader.line_num}.")
            stream.seek(0)
            df = pd.read_csv(stream, float_precision="round_trip")
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read CSV {path}: {exc}") from exc
    if require_u:
        return validate_dataframe(df, str(path))
    return validate_query(df, str(path))


def load_csv_folder(folder: str | Path) -> pd.DataFrame:
    """Read every CSV deterministically and fail on malformed input."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"CSV folder does not exist: {folder}")
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".csv")
    if not files:
        raise ValueError(f"No CSV files found in {folder}.")
    frames = [load_csv_file(path) for path in files]
    if len(frames) == 1:
        return frames[0]
    return validate_dataframe(pd.concat(frames, ignore_index=True), str(folder))


def uniform_grid_sample(
    df: pd.DataFrame, grid_size: int = 15, num_time_points: int = 80, tol: float = 0.01
) -> pd.DataFrame:
    """Select distinct nearest sensor locations, then ordered time snapshots.

    Tolerance is the maximum absolute coordinate difference. Nearby sensors
    remain distinct; a location selected twice is used only once.
    """
    if _count(grid_size) < 1 or _count(num_time_points) < 1 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("grid_size, num_time_points and tol must be positive.")
    df = validate_dataframe(df)
    locations = df[["x", "y"]].drop_duplicates().to_numpy()
    xs = np.linspace(locations[:, 0].min(), locations[:, 0].max(), grid_size)
    ys = np.linspace(locations[:, 1].min(), locations[:, 1].max(), grid_size)
    grid = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
    distances, indices = cKDTree(locations).query(grid, p=np.inf)
    selected = sorted(set(indices[distances <= tol].tolist()))
    if not selected:
        raise ValueError("No spatial grid locations matched within tolerance.")
    groups = df.groupby(["x", "y"], sort=False)
    pieces = []
    for index in selected:
        location = tuple(locations[index])
        rows = groups.get_group(location).sort_values("t", kind="stable")
        count = min(num_time_points, len(rows))
        positions = np.linspace(0, len(rows) - 1, count, dtype=int)
        pieces.append(rows.iloc[positions])
    result = pd.concat(pieces, ignore_index=True)
    print(f"Grid sampling: {len(selected)} distinct locations, {len(result)} rows")
    return result
