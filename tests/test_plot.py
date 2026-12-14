"""Verify that figures use the checkpoint timeline and observed coordinates."""

from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.plot import save_diagnostics, save_wavefield_diagnostic


def test_stage_losses_and_geometry(model_factory, tmp_path, monkeypatch):
    model = model_factory()
    model.Lx, model.Ly = 0.30, 0.15
    model.train(epochs=1, batch=12, stage=2)
    joint = SimpleNamespace(ep_log=list(model.ep_log), loss_log=list(model.loss_log), lbfgs_loss_hist=[])
    model.train(epochs=1, batch=12, stage=3, start_epoch=1)
    healthy = SimpleNamespace(ep_log=[1], loss_log=[5.0], lbfgs_loss_hist=[4.0, 2.0])
    figures = {}
    save = Figure.savefig

    def capture(self, path, **kwargs):
        figures[path.name] = self
        save(self, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    paths = save_diagnostics(
        {"stage1": healthy, "stage2": joint, "stage3": model}, model, tmp_path, smoke=True
    )
    assert len(paths) == 5
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in paths)
    adam, lbfgs = figures["stage1_loss.png"].axes
    np.testing.assert_allclose(adam.lines[0].get_ydata(), healthy.loss_log)
    np.testing.assert_allclose(lbfgs.lines[0].get_ydata(), healthy.lbfgs_loss_hist)
    refinement = figures["stage3_loss.png"].axes[0]
    np.testing.assert_array_equal(refinement.lines[0].get_xdata(), [2])
    np.testing.assert_allclose(refinement.lines[0].get_ydata(), model.loss_log[1:])
    plate = figures["damage_estimate.png"].axes[0]
    assert plate.get_aspect() == 1
    circle = plate.patches[0]
    assert circle.center == pytest.approx((300 * model.x_i.item(), 150 * model.y_i.item()))
    assert circle.radius == pytest.approx(1000 * model.r_i.item())
    history = figures["candidate_history.png"].axes
    assert len(history) == 4
    for ax, values, scale in zip(
        history,
        [model.x_i_hist, model.y_i_hist, model.r_i_hist, model.alpha_hist],
        [300, 150, 1000, 1],
        strict=True,
    ):
        np.testing.assert_allclose(ax.lines[0].get_ydata(), np.array(values).ravel() * scale)


@pytest.fixture
def observations():
    return pd.DataFrame(
        {
            "t": [0.25, 0.10, 0.0],
            "x": [0.25, 0.5, 0.25],
            "y": [0.75, 0.5, 0.75],
            "u": [0.5, -0.1, 0.2],
            "u_pred": [0.43, -0.2, 0.2],
        }
    )


def test_wavefield_trace_and_scope(observations, tmp_path):
    path = tmp_path / "nested" / "trace.svg"
    assert save_wavefield_diagnostic(observations, path, smoke=True) == path
    text = " ".join(ElementTree.parse(path).getroot().itertext())
    assert "SMOKE" in text
    assert "Receiver at (0.25, 0.75)" in text
    assert "n = 3" in text
    assert "localization" in text
    first = path.read_bytes()
    assert all(line == line.rstrip() for line in first.splitlines())
    save_wavefield_diagnostic(observations.iloc[::-1], path, smoke=True)
    assert path.read_bytes() == first


@pytest.mark.parametrize("case", ["empty", "missing", "nan", "bounds"])
def test_invalid_wavefield_inputs(case, observations, tmp_path):
    frame = {
        "empty": observations.iloc[:0],
        "missing": observations.drop(columns="u"),
        "nan": observations.assign(u_pred=np.nan),
        "bounds": observations.assign(y=1.1),
    }[case]
    path = tmp_path / "invalid.svg"
    with pytest.raises(ValueError):
        save_wavefield_diagnostic(frame, path)
    assert not path.exists()
