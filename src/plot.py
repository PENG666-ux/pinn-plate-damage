"""Headless, checkpoint-based diagnostics without assumed reference damage."""

from __future__ import annotations

from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from .pinn import PINN

__all__ = ["save_diagnostics", "save_wavefield_diagnostic"]

_INK = "#2d3142"
_SLATE = "#4f5d75"
_BLUE = "#2e5aa8"
_ORANGE = "#cc5420"
_COLORS = (_BLUE, _ORANGE, "#148075", "#74579b", "#986916", "#af4564")
_MARKERS = ("o", "s", "^", "D", "v", "P")
_PHASES = {
    "pretrain": "Healthy pretraining",
    "stage1": "Healthy baseline",
    "stage2": "Joint inversion",
    "stage3": "Frozen-network refinement",
}


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#e3e7ef", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#a9b5c8")
    ax.tick_params(colors=_SLATE, length=3)


def _figure(title, size, smoke):
    fig = Figure(figsize=size, layout="constrained")
    notice = "   /   SMOKE TEST ONLY" if smoke else ""
    fig.suptitle(title + notice, color=_INK, size=14, weight="bold")
    return fig


def _loss_figure(label, model, offset, smoke):
    # Adam logs epoch averages. L-BFGS logs accepted outer steps on a fixed subset.
    # The two objectives have different sample sets and should not share a curve.
    series = [("Adam epoch", model.ep_log[offset:], model.loss_log[offset:], _BLUE)]
    lbfgs = model.lbfgs_loss_hist
    if lbfgs:
        series.append(("L-BFGS outer step", range(1, len(lbfgs) + 1), lbfgs, _ORANGE))
    fig = _figure(_PHASES.get(label, label), (10 if lbfgs else 7, 4), smoke)
    panels = fig.subplots(1, len(series), squeeze=False)[0]
    for ax, (xlabel, steps, losses, color) in zip(panels, series, strict=True):
        _style(ax)
        ax.plot(steps, losses, color=color, marker="." if len(losses) > 8 else "o")
        ax.set(xlabel=xlabel, ylabel="Weighted loss")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(steps) == 1:
            ax.set_xticks(steps)
            ax.annotate(
                f"{losses[0]:.5g}",
                (steps[0], losses[0]),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=_INK,
            )
        if len(losses) and min(losses) > 0 and max(losses) / min(losses) >= 10:
            ax.set_yscale("log")
    return fig


def _plate_figure(model, smoke):
    fig = _figure("Candidate geometry", (9, 5), smoke)
    ax = fig.subplots()
    ax.grid(color="#e3e7ef")
    ax.set_axisbelow(True)
    params = (model.x_i, model.y_i, model.r_i, model.alpha)
    arrays = [param.detach().cpu().numpy() for param in params]
    for i, (x, y, radius, gate) in enumerate(zip(*arrays, strict=True)):
        center = (x * model.Lx * 1000, y * model.Ly * 1000)
        color = _COLORS[i % len(_COLORS)]
        ax.add_patch(Circle(center, radius * 1000, fill=False, color=color, linewidth=1.7))
        label = f"C{i}    gate {gate:.4f}    r {radius * 1000:.2f} mm"
        ax.plot(*center, color=color, marker=_MARKERS[i % len(_MARKERS)], ms=2.5, ls="none", label=label)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, title="All candidates")
    ax.set(
        xlim=(0, model.Lx * 1000),
        ylim=(0, model.Ly * 1000),
        xlabel="x (mm)",
        ylabel="y (mm)",
        aspect="equal",
        title="Gate values describe activation",
    )
    return fig


def _history_figure(model, boundary, smoke):
    fig = _figure("Candidate history", (10, 6), smoke)
    panels = fig.subplots(2, 2, sharex=True).ravel()
    series = (
        ("x (mm)", model.x_i_hist, model.Lx * 1000),
        ("y (mm)", model.y_i_hist, model.Ly * 1000),
        ("Radius (mm)", model.r_i_hist, 1000),
        ("Gate", model.alpha_hist, 1),
    )
    for ax, (label, history, scale) in zip(panels, series, strict=True):
        _style(ax)
        ax.set_ylabel(label)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for i, values in enumerate(np.asarray(history).T):
            ax.plot(
                model.damage_ep_hist,
                values * scale,
                color=_COLORS[i % len(_COLORS)],
                label=f"C{i}",
                marker=_MARKERS[i % len(_MARKERS)],
                ms=4,
                markevery=max(1, len(values) // 20),
            )
        if boundary is not None:
            ax.axvline(boundary + 0.5, color=_SLATE, ls="--", linewidth=1, label="Network freeze")
    panels[0].legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncols=5)
    panels[-1].set_ylim(-0.025, 1.025)
    for ax in panels[2:]:
        ax.set_xlabel("Inversion epoch")
    return fig


def save_diagnostics(
    models: Mapping[str, PINN], final_model: PINN, output: str | Path, *, smoke: bool = False
) -> list[Path]:
    """Plot phase losses, physical candidate geometry and logged parameter histories.

    Pass separate stage2 and stage3 models to exclude inherited stage2 losses
    from the refinement plot. Candidate histories show the entire inversion.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        path = output / name
        fig.savefig(path, dpi=160, bbox_inches="tight")
        paths.append(path)

    joint = models.get("stage2")
    offset, boundary = 0, None
    if joint is not None and joint.ep_log:
        n = len(joint.ep_log)
        if final_model.ep_log[:n] == joint.ep_log and final_model.loss_log[:n] == joint.loss_log:
            offset, boundary = n, joint.ep_log[-1]
    for label, model in models.items():
        if Path(label).name != label:
            raise ValueError("Use a phase name without directory components.")
        start = offset if label == "stage3" else 0
        save(_loss_figure(label, model, start, smoke), f"{label}_loss.png")
    save(_plate_figure(final_model, smoke), "damage_estimate.png")
    if final_model.damage_ep_hist:
        save(_history_figure(final_model, boundary, smoke), "candidate_history.png")
    return paths


def _wavefield_samples(frame):
    columns = ["t", "x", "y", "u", "u_pred"]
    if frame.empty or not frame.columns.is_unique or not set(columns).issubset(frame.columns):
        raise ValueError("Wavefield diagnostics require t, x, y, u and u_pred observations.")
    samples = frame[columns].astype(float)
    if not np.isfinite(samples.to_numpy()).all():
        raise ValueError("All wavefield values must be finite.")
    coordinates = samples[["t", "x", "y"]].to_numpy()
    if np.any((coordinates < 0) | (coordinates > 1)):
        raise ValueError("Normalized coordinates must be in [0, 1].")
    return samples.sort_values(columns)


def save_wavefield_diagnostic(frame: pd.DataFrame, path: str | Path, *, smoke: bool = False) -> Path:
    """Compare supplied displacement and prediction at the same normalized coordinates.

    Pick the receiver with the most distinct times, breaking ties by proximity
    to the normalized domain center, then by (x, y). Never select by fit quality.
    The parity plot includes every input row without spatial interpolation.
    """
    data = _wavefield_samples(frame)
    groups = data.groupby(["x", "y"])
    counts = groups["t"].nunique()
    sites = counts[counts == counts.max()].index
    x, y = min(sites, key=lambda xy: (xy[0] - 0.5) ** 2 + (xy[1] - 0.5) ** 2)
    trace = groups.get_group((x, y))
    fig = Figure(figsize=(11, 5.8))
    fig.text(0.08, 0.89, "Wavefield fit", color=_INK, fontsize=21, weight="bold")
    scope = "SMOKE TEST   /   EXECUTION ONLY" if smoke else "INPUT COORDINATES"
    fig.text(0.94, 0.90, scope, ha="right", color=_ORANGE, fontsize=11, weight="bold")
    left, right = fig.subplots(1, 2, width_ratios=[1.4, 1])
    fig.subplots_adjust(left=0.09, right=0.95, bottom=0.22, top=0.74, wspace=0.32)
    for ax in (left, right):
        _style(ax)
        ax.ticklabel_format(useOffset=False)
    left.set_title(f"Receiver at ({x:.4g}, {y:.4g})", loc="left", pad=14, color=_INK, weight="bold")
    marker = 7 if len(trace) <= 50 else 3
    if len(trace) <= 32:
        left.vlines(trace.t, trace.u, trace.u_pred, colors="#a9b5c8", linewidth=1.2)
    left.plot(trace.t, trace.u, "o", color=_BLUE, ms=marker, mfc="none", mew=1.5, label="Input")
    left.plot(trace.t, trace.u_pred, "x", color=_ORANGE, ms=marker, mew=1.5, label="Prediction")
    left.set(xlabel="Normalized time", ylabel="Normalized displacement")
    left.legend(loc="best", ncols=2, frameon=True, edgecolor="none")
    right.set_title(f"All input points  /  n = {len(data):,}", loc="left", pad=14, color=_INK, weight="bold")
    right.scatter(data.u, data.u_pred, s=23, c=_BLUE, alpha=0.60, linewidths=0)
    xlim, ylim = right.get_xlim(), right.get_ylim()
    limits = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
    right.plot(limits, limits, "--", color=_ORANGE, lw=1.5, label="Parity")
    for axis in (right.xaxis, right.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
    right.set(
        xlim=limits, ylim=limits, xlabel="Input displacement", ylabel="Predicted displacement", aspect="equal"
    )
    right.legend(loc="best", frameon=True, edgecolor="none")
    fig.text(
        0.08,
        0.06,
        "Displacement at supplied points only. No damage localization accuracy is measured.",
        color=_SLATE,
        fontsize=11,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".svg":
        fig.savefig(path, dpi=160)
        return path

    # Keep documentation SVGs editable, reproducible and free of trailing spaces.
    buffer = StringIO()
    metadata = {
        "Date": None,
        "Title": f"Wavefield fit / {scope}",
        "Description": "Displacement at one receiver and predictions against supplied observations.",
    }
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "plate-wavefield"}):
        fig.savefig(buffer, format="svg", metadata=metadata)
    svg = "\n".join(line.rstrip() for line in buffer.getvalue().splitlines())
    path.write_text(svg + "\n", encoding="utf-8", newline="\n")
    return path
