"""Transfer and prediction checkpoints retain the original physical model."""

import pytest
import torch

from src import config as C
from src.pinn import PINN


def test_single_candidate_cannot_silently_broadcast_to_many(model_factory, monkeypatch, tmp_path):
    path = tmp_path / "one.pt"
    model = model_factory()
    model.set_stage(3)
    model.save_model(path)
    monkeypatch.setattr(C, "K_MAX", 3)
    other = model_factory()
    with pytest.raises(ValueError, match="candidate"):
        other.load_model(path)


@pytest.mark.parametrize("laaf", [True, False])
def test_prediction_requires_only_checkpoint(model_factory, tmp_path, monkeypatch, laaf):
    path = tmp_path / "custom.pt"
    monkeypatch.setattr(C, "LAAF", laaf)
    model = model_factory()
    model.set_stage(3)
    model.save_model(path)
    coords = model.t_data, model.x_data, model.y_data
    expected = model.forward(*coords)
    monkeypatch.setattr(C, "WIDTH", 27)
    monkeypatch.setattr(C, "K_MAX", 4)
    monkeypatch.setattr(C, "X_PHYSICAL", 0.01)
    monkeypatch.setattr(C, "LAAF", not laaf)
    state = torch.random.get_rng_state()
    restored = PINN.from_checkpoint(path)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    torch.testing.assert_close(restored.forward(*coords), expected)
    assert model.candidates() == restored.candidates()
    assert restored.pde_coeff == model.pde_coeff
    with pytest.raises(ValueError, match="observations"):
        restored.evaluate()


@pytest.mark.parametrize(
    "change",
    [
        lambda state: state["physics"].update(E=float("nan")),
        lambda state: state["physics"].update(D=9999),
        lambda state: state["physics"].update(forward=None),
        lambda state: state["lb"].fill_(1),
        lambda state: state["raw_alpha"].fill_(float("nan")),
        lambda state: state["net"]["weights.0"].fill_(float("inf")),
        lambda state: state.update(stage=4),
        lambda state: state.update(smoke="False"),
    ],
)
def test_invalid_checkpoint_fails_before_mutation(model_factory, tmp_path, change):
    path = tmp_path / "bad.pt"
    source = model_factory()
    source.save_model(path)
    state = torch.load(path, weights_only=True)
    change(state)
    torch.save(state, path)
    model = model_factory()
    before = next(model.net.parameters()).detach().clone()
    with pytest.raises(ValueError):
        model.load_model(path)
    torch.testing.assert_close(next(model.net.parameters()), before)
    with pytest.raises(ValueError):
        PINN.from_checkpoint(path)


def test_legacy_v2_unused_scale_preserves_predictions(model_factory, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "LAAF", True)
    model = model_factory()
    path = tmp_path / "legacy.pt"
    model.save_model(path)
    state = torch.load(path, weights_only=True)
    state["net"][f"alphas.{C.DEPTH}"] = torch.tensor([10.0], dtype=torch.float64)
    torch.save(state, path)
    restored = PINN.from_checkpoint(path)
    coordinates = model.t_data, model.x_data, model.y_data
    torch.testing.assert_close(restored.forward(*coordinates), model.forward(*coordinates), rtol=0, atol=0)


def test_checkpoint_restores_joint_phase_and_continues_history(model_factory, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "S2_EARLY_PHASE", 1)
    model = model_factory()
    model.train(epochs=2, batch=12, stage=2)
    path = tmp_path / "joint.pt"
    model.save_model(path)
    restored = model_factory()
    restored.load_model(path)
    assert restored.raw_r_i.requires_grad
    assert restored.optimizer.param_groups[-1]["lr"] == C.LR_DAMAGE_FINE
    restored.train(epochs=1, batch=12, stage=3, start_epoch=2)
    assert restored.ep_log == [2, 3]
    assert restored.damage_ep_hist == [2, 3]
    assert restored.global_step == 3
    assert restored.loss_log[0] == model.loss_log[-1]
    assert restored.r_i_hist[0] == model.r_i_hist[-1].tolist()


@pytest.mark.parametrize("smoke", [True, False, None])
def test_smoke_label_survives_transfer_and_prediction(model_factory, tmp_path, smoke):
    model = model_factory()
    path = tmp_path / "model.pt"
    model.smoke = smoke
    model.save_model(path)
    if smoke is None:
        state = torch.load(path, weights_only=True)
        state.pop("smoke", None)
        torch.save(state, path)
    assert PINN.from_checkpoint(path).smoke is smoke
    transfer = model_factory()
    transfer.smoke = True
    transfer.load_model(path)
    assert transfer.smoke is smoke
