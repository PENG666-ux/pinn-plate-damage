"""Verify the analytic demo and guard against mixing it with observations."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.generate_demo import generate_demo, main
from src.sampling import load_csv_folder


def test_demo_is_a_repeatable_healthy_mode(tmp_path):
    metadata = generate_demo(tmp_path, spatial=3, snapshots=5)
    assert metadata == generate_demo(tmp_path, spatial=3, snapshots=5)
    assert metadata == json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["damage_present"] is False
    healthy = load_csv_folder(tmp_path / "healthy")
    damaged = load_csv_folder(tmp_path / "damaged")
    pd.testing.assert_frame_equal(healthy, damaged)
    assert len(healthy) == metadata["rows_per_dataset"] == 45
    centre = healthy[(healthy.x == 0.5) & (healthy.y == 0.5)]
    np.testing.assert_allclose(centre.u, np.cos(metadata["omega_star"] * centre.t))
    np.testing.assert_allclose(healthy.loc[healthy.x == 0, "u"], 0)


@pytest.mark.parametrize("name", ["mode.csv", "measurements.CSV"])
def test_demo_refuses_to_overwrite_or_mix_inputs(tmp_path, name):
    folder = tmp_path / "damaged"
    folder.mkdir()
    existing = folder / name
    existing.write_text("original data", encoding="utf-8")
    with pytest.raises(FileExistsError):
        generate_demo(tmp_path)
    assert existing.read_text(encoding="utf-8") == "original data"
    assert not (tmp_path / "healthy").exists()
    assert not (tmp_path / "metadata.json").exists()


def test_demo_rejects_different_settings_in_same_directory(tmp_path):
    generate_demo(tmp_path)
    original = (tmp_path / "healthy" / "mode.csv").read_bytes()
    with pytest.raises(FileExistsError):
        generate_demo(tmp_path, spatial=7)
    assert (tmp_path / "healthy" / "mode.csv").read_bytes() == original


def test_demo_reads_target_physics_from_training_config(tmp_path):
    config = tmp_path / "plate.json"
    config.write_text(
        json.dumps(
            {
                "E": 64e9,
                "NU": 0.28,
                "H_PLATE": 0.002,
                "RHO0": 2650,
                "X_PHYSICAL": 0.5,
                "Y_PHYSICAL": 0.2,
                "T_PHYSICAL": 1e-3,
                "PRETRAIN_X_PHYSICAL": 0.7,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "demo"
    main(["--config", str(config), "--output", str(output)])
    meta = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert meta["physical_scales"] == {"x_m": 0.5, "y_m": 0.2, "t_s": 1e-3}
    assert meta["material"] == {
        "young_modulus_pa": 64e9,
        "poisson_ratio": 0.28,
        "thickness_m": 0.002,
        "density_kg_m3": 2650,
    }
    frequency = np.pi**2 * (0.5**-2 + 0.2**-2) * 0.002 * np.sqrt(64e9 / (12 * 2650 * (1 - 0.28**2)))
    assert meta["omega_star"] == pytest.approx(frequency * 1e-3)
    df = load_csv_folder(output / "healthy")
    final_centre = df[(df.x == 0.5) & (df.y == 0.5) & (df.t == 1)]
    assert final_centre.u.item() == pytest.approx(np.cos(frequency * 1e-3))
