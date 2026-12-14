"""Integration tests use the analytic undamaged control and tiny CPU schedules."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.generate_demo import generate_demo
from src import config
from src.main import main as train
from src.pinn import PINN
from src.predict import main as predict
from src.predict import predict_frame
from src.settings import resolve_settings


@pytest.mark.parametrize(
    "raw, message",
    [
        ('{"WIDTH": 8, "WIDTH": 16}', "Duplicate"),
        ('{"LR_DAMGE": 0.01}', "Unknown"),
        ('{"BETA": NaN}', "BETA"),
        ('{"WIDTH": true}', "WIDTH"),
        ('{"T_PHYSICAL": 0}', "T_PHYSICAL"),
        ('{"NU": 0.5}', "NU"),
        ('{"K_MAX": 1}', "INIT_POSITIONS"),
        ('{"INIT_ALPHA": [0, 0.5, 1]}', "INIT_ALPHA"),
        ('{"S2_EPOCHS": 10, "S2_EARLY_PHASE": 10}', "S2_EARLY_PHASE"),
        ('{"W_REG_R_S3": -1}', "W_REG_R_S3"),
        ('{"R_SEED": 4294967296}', "R_SEED"),
        ('{"COLLOCATION": "uniform"}', "COLLOCATION"),
        ('{"PRETRAIN_X_PHYSICAL": -1}', "PRETRAIN_X_PHYSICAL"),
    ],
)
def test_invalid_configuration_is_rejected_before_smoke_overrides(tmp_path, raw, message):
    path = tmp_path / "input.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        resolve_settings(path, smoke=True)


def test_settings_are_isolated_and_seed_wins(tmp_path):
    path = tmp_path / "input.json"
    path.write_text('{"WIDTH": 15, "R_SEED": 43}', encoding="utf-8")
    small = resolve_settings(path, smoke=True, seed=8)
    assert (small.WIDTH, small.R_SEED) == (8, 8)
    small.INIT_RADII_MM[0] = 11
    assert resolve_settings(path).WIDTH == 15
    assert resolve_settings(path).R_SEED == 43
    assert config.INIT_RADII_MM[0] == 3
    assert config.WIDTH == 50


@pytest.fixture
def example(tmp_path):
    data = tmp_path / "fixture"
    generate_demo(data)
    return data


def _options(example: Path, output: Path) -> list[str]:
    return ["--damaged", str(example / "damaged"), "--device", "cpu", "--smoke", "--output", str(output)]


def test_reuse_healthy_baseline_preserves_inversion_and_global_state(tmp_path, example):
    first = tmp_path / "first"
    second = tmp_path / "second"
    rng = torch.random.get_rng_state()
    np_state = np.random.get_state()
    threads = torch.get_num_threads()
    run = train(_options(example, first) + ["--healthy", str(example / "healthy")])
    assert run["identical_inputs"] is True
    assert run["metric_scope"] == "training_observations"
    assert torch.equal(rng, torch.random.get_rng_state())
    np.testing.assert_array_equal(np_state[1], np.random.get_state()[1])
    assert torch.get_num_threads() == threads
    assert resolve_settings().WIDTH == 50
    replay = train(_options(example, second) + ["--baseline", str(first / "stage1_model.pth")])
    assert replay["baseline_reused"] and replay["identical_inputs"] is None
    assert replay["rmse_data"] == pytest.approx(run["rmse_data"])
    assert replay["candidates"] == run["candidates"]
    assert not (second / "stage1_model.pth").exists()
    with pytest.raises(ValueError, match="healthy Stage I"):
        train(_options(example, tmp_path / "bad") + ["--baseline", str(first / "stage3_final_model.pth")])
    with pytest.raises(FileExistsError):
        train(_options(example, first) + ["--healthy", str(example / "healthy")])


def test_pretraining_span_does_not_leak_into_measurements(tmp_path, example):
    settings = tmp_path / "options.json"
    settings.write_text('{"PRETRAIN_T_PHYSICAL": 0.002, "COLLOCATION": "lhs"}', encoding="utf-8")
    run = tmp_path / "transfer"
    healthy = str(example / "healthy")
    train(_options(example, run) + ["--healthy", healthy, "--pretrain", healthy, "--config", str(settings)])
    pre = PINN.from_checkpoint(run / "pretrain_model.pth")
    target = PINN.from_checkpoint(run / "stage1_model.pth")
    assert pre.T_phys == 0.002 and target.T_phys == config.T_PHYSICAL
    assert pre.pde_coeff / target.pde_coeff == pytest.approx((pre.T_phys / target.T_phys) ** 2)
    manifest = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert manifest["run"]["inputs"]["healthy"]["used_rows"] == 36
    assert str(tmp_path) not in json.dumps(manifest)
    mismatch = tmp_path / "different.json"
    mismatch.write_text('{"Y_PHYSICAL": 0.12}', encoding="utf-8")
    with pytest.raises(ValueError, match="Y_PHYSICAL"):
        train(
            _options(example, tmp_path / "bad")
            + ["--baseline", str(run / "stage1_model.pth"), "--config", str(mismatch)]
        )


@pytest.mark.parametrize("stage, with_u", [(1, False), (3, True)])
def test_predict_preserves_queries_and_reports_only_available_evidence(
    tmp_path, model_factory, stage, with_u
):
    model = model_factory()
    model.set_stage(stage)
    model.smoke = True
    checkpoint = tmp_path / "weights.pt"
    model.save_model(checkpoint)
    frame = pd.DataFrame({"t": [0.7, 0.3, 0.7], "x": [0.4, 0.1, 0.4], "y": [0.9, 0.2, 0.9]})
    if with_u:
        frame["u"] = [0.5, 0.1, 0.5]
    path, out = tmp_path / "query.csv", tmp_path / "predicted"
    frame.to_csv(path, index=False)
    meta = predict(
        [
            "--checkpoint",
            str(checkpoint),
            "--input",
            str(path),
            "--output",
            str(out),
            "--batch-size",
            "2",
            "--device",
            "cpu",
        ]
    )
    rows = pd.read_csv(out / "predictions.csv")
    pd.testing.assert_frame_equal(rows[list(frame)], frame)
    expected = predict_frame(model, frame, 1)
    np.testing.assert_allclose(rows.u_pred, expected.u_pred, atol=1e-13)
    assert meta["smoke"] is True
    if stage == 1:
        np.testing.assert_allclose(rows.sigma_kg_m2, model.rho * model.h)
        assert meta["candidates"] == [] and "rmse_input" not in meta
    else:
        assert len(meta["candidates"]) == model.n_max
        assert meta["rmse_input"] == pytest.approx(np.sqrt(np.mean((rows.u_pred - rows.u) ** 2)))
