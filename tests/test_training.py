"""Check the actual trainable sets and the manuscript's regularization policy."""

import numpy as np
import pytest
import torch

from src import config as C
from src import pinn as pinn_module


def _assert_tail_trainable(model):
    for parameter in list(model.net.weights[:-2]) + list(model.net.biases[:-2]):
        assert not parameter.requires_grad
    for parameter in list(model.net.weights[-2:]) + list(model.net.biases[-2:]):
        assert parameter.requires_grad


def test_depth_counts_hidden_layers(model_factory, monkeypatch):
    monkeypatch.setattr(C, "DEPTH", 5)
    model = model_factory()
    assert len(model.net.weights) == 6
    assert [tuple(weight.shape) for weight in model.net.weights] == [
        (3, 8),
        (8, 8),
        (8, 8),
        (8, 8),
        (8, 8),
        (8, 1),
    ]


def test_experimental_calibration_updates_only_network_tail(model_factory):
    model = model_factory()
    model.set_stage(1)
    assert all(parameter.requires_grad for parameter in model.net.parameters())
    model.set_finetune_mode()
    _assert_tail_trainable(model)
    assert not any(
        parameter.requires_grad
        for parameter in [model.raw_alpha, model.raw_x_i, model.raw_y_i, model.raw_r_i]
    )
    before = {name: parameter.detach().clone() for name, parameter in model.net.named_parameters()}
    model.train(epochs=1, batch=12, stage=1)
    _assert_tail_trainable(model)
    changed = []
    for name, parameter in model.net.named_parameters():
        if not parameter.requires_grad:
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        else:
            changed.append(not torch.equal(parameter, before[name]))
    assert any(changed)
    torch.testing.assert_close(model.alpha, torch.zeros_like(model.alpha))


def test_inverse_training_freezes_radius_then_releases_it(model_factory, monkeypatch):
    monkeypatch.setattr(C, "S2_EARLY_PHASE", 1)
    monkeypatch.setattr(C, "ADAPTIVE_UPDATE_INTERVAL", 100_000)
    model = model_factory()
    model.init_damage_params(positions=[(0.4, 0.5)], radii_mm=[12.0], alphas=[0.7])
    observations = []
    original_loss = model.compute_loss

    def record_loss(*args, **kwargs):
        _assert_tail_trainable(model)
        observations.append(
            (
                model.raw_r_i.requires_grad,
                model.raw_r_i.detach().clone(),
                model.optimizer.param_groups[-1]["lr"],
            )
        )
        return original_loss(*args, **kwargs)

    monkeypatch.setattr(model, "compute_loss", record_loss)
    frozen_head = model.net.weights[0].detach().clone()
    model.train(epochs=3, batch=12, stage=2)
    assert [entry[0] for entry in observations] == [False, True, True]
    torch.testing.assert_close(observations[0][1], observations[1][1], rtol=0, atol=0)
    assert not torch.equal(observations[1][1], observations[2][1])
    assert observations[0][2] == C.LR_DAMAGE
    assert observations[1][2] == C.LR_DAMAGE_FINE
    torch.testing.assert_close(model.net.weights[0], frozen_head, rtol=0, atol=0)


def test_binary_gate_penalty_does_not_select_a_single_defect(model_factory, monkeypatch):
    monkeypatch.setattr(C, "K_MAX", 3)
    model = model_factory()
    model.set_stage(3)
    model.init_damage_params(alphas=[0.99, 0.01, 0.01])
    one_active = model._sparsity_loss(0).detach()
    model.init_damage_params(alphas=[0.99, 0.99, 0.01])
    two_active = model._sparsity_loss(5000)
    torch.testing.assert_close(one_active, two_active)
    expected = model.w_reg_g * torch.sum(model.alpha * (1 - model.alpha))
    torch.testing.assert_close(two_active, expected)


def test_radius_regularizer_shrinks_inactive_candidates_without_target_radius(model_factory, monkeypatch):
    monkeypatch.setattr(C, "K_MAX", 3)
    model = model_factory()
    model.set_stage(3)
    model.init_damage_params(radii_mm=[3.0, 7.0, 11.0], alphas=[0.9, 0.8, 0.1])
    loss = model._radius_loss()
    expected = model.w_reg_r * torch.sum((1 - model.alpha) * model.r_i_norm**2)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert bool(torch.all(model.raw_r_i.grad > 0))


def test_lbfgs_line_search_reuses_one_objective(model_factory, monkeypatch):
    """Repeated Wolfe evaluations at unchanged weights must be identical."""
    values = []

    class RepeatedClosureOptimizer:
        def __init__(self, parameters, **kwargs):
            self.parameters = list(parameters)

        def zero_grad(self):
            for parameter in self.parameters:
                parameter.grad = None

        def step(self, closure):
            values.extend([closure().item(), closure().item()])

    model = model_factory()
    model.set_stage(1)
    monkeypatch.setattr(torch.optim, "LBFGS", RepeatedClosureOptimizer)
    model.train_lbfgs(epochs=1, subset=4, max_iter=2)
    assert len(values) == 2
    assert values[0] == values[1]


def test_stage_api_applies_settings_and_reports_epoch_averages(model_factory, monkeypatch):
    monkeypatch.setattr(C, "W_DATA_S3", 4.0)
    monkeypatch.setattr(C, "W_REG_R_S3", 0.2)
    model = model_factory()
    model.train(epochs=1, batch=12, stage=3)
    assert model.w_data == 4.0
    assert model.w_reg_r == 0.2
    result = model.evaluate()
    assert result["last_adam_epoch_mean_total_loss"] == model.loss_log[-1]
    assert result["candidates"] == model.candidates()


def test_refresh_at_radius_release_and_final_refinement(model_factory, monkeypatch):
    monkeypatch.setattr(C, "S2_EARLY_PHASE", 1)
    monkeypatch.setattr(C, "ADAPTIVE_UPDATE_INTERVAL", 100)
    monkeypatch.setattr(C, "Y_PHYSICAL", 0.15)
    model = model_factory()
    original = pinn_module.generate_pde_points
    calls = []

    def record_points(*args, **kwargs):
        calls.append((kwargs["stage"], kwargs["epoch"], kwargs["y_scale"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(pinn_module, "generate_pde_points", record_points)
    model.train(epochs=2, batch=12, stage=2)
    model.train(epochs=1, batch=12, stage=3, start_epoch=2)
    assert calls == [(2, 2, 2.0), (3, 1, 2.0)]


def test_lbfgs_rejects_nonfinite_gradient_before_weight_update(model_factory):
    model = model_factory()
    first = next(model.net.parameters())
    before = first.detach().clone()
    first.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    with pytest.raises(FloatingPointError, match="gradient"):
        model.train_lbfgs(epochs=1, max_iter=1, subset=4)
    torch.testing.assert_close(first, before)


def test_adaptive_hidden_scales_stop_at_final_hidden_layer(model_factory, monkeypatch):
    monkeypatch.setattr(C, "LAAF", True)
    model = model_factory()
    model.set_finetune_mode()
    assert len(model.net.alphas) == len(model.net.weights) - 1
    assert sum(p.requires_grad for p in model.net.alphas) == 1
    model.forward(model.t_data, model.x_data, model.y_data).sum().backward()
    assert model.net.alphas[-1].grad is not None


def test_lhs_mode_keeps_initial_collocation_during_inversion(model_factory, monkeypatch):
    monkeypatch.setattr(C, "COLLOCATION", "lhs")
    monkeypatch.setattr(C, "S2_EARLY_PHASE", 1)
    monkeypatch.setattr(C, "ADAPTIVE_UPDATE_INTERVAL", 1)
    model = model_factory()
    initial = torch.cat((model.t_pde, model.x_pde, model.y_pde), dim=1)
    model.train(epochs=2, batch=12, stage=2)
    model.train(epochs=1, batch=12, stage=3, start_epoch=2)
    actual = torch.cat((model.t_pde, model.x_pde, model.y_pde), dim=1)
    torch.testing.assert_close(initial, actual, rtol=0, atol=0)


def test_full_batch_reports_the_exact_pre_update_objective(model_factory):
    model = model_factory()
    expected = model.compute_loss(
        model.t_pde, model.x_pde, model.y_pde, model.t_data, model.x_data, model.y_data, model.u_data
    )[0].item()
    assert model.train(epochs=1, batch=len(model.t_data)) == pytest.approx(expected)


def test_model_creation_does_not_reseed_pytorch_or_numpy(model_factory, monkeypatch):
    monkeypatch.setattr(np.random, "seed", lambda _seed: pytest.fail("unexpected NumPy reseed"))
    first = model_factory()
    second = model_factory()
    assert not torch.equal(first.net.weights[0], second.net.weights[0])


def test_evaluate_weights_an_incomplete_batch_by_row_count(model_factory, monkeypatch):
    model = model_factory()
    original = model.forward
    expected = (original(model.t_data, model.x_data, model.y_data) - model.u_data).square().mean().sqrt()
    sizes = []

    def record_size(t, x, y):
        sizes.append(len(t))
        return original(t, x, y)

    monkeypatch.setattr(model, "forward", record_size)
    assert model.evaluate(batch_size=5)["rmse_data"] == pytest.approx(expected.item())
    assert sizes == [5, 5, 2]
    with pytest.raises(ValueError, match="batch_size"):
        model.evaluate(batch_size=0)
