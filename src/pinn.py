"""Two-stage PINN for Kirchhoff-Love plate damage identification."""

import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import config as C
from .checkpoint import (
    HISTORIES,
    PHYSICS,
    RAW_PARAMETERS,
    load_checkpoint,
    save_checkpoint,
)
from .network import DNN
from .sampling import generate_pde_points


def adaptive_points(n, stage, epoch, xc, yc, rc, alpha, early_phase, *, y_scale=1.0):
    """Use the shared sampler with all mask radii normalized by Lx."""
    return generate_pde_points(
        n,
        stage=stage,
        epoch=epoch,
        alpha_vals=alpha,
        x_vals=xc,
        y_vals=yc,
        r_vals=rc,
        stage2_switch=early_phase,
        y_scale=y_scale,
    )


class PINN:
    """Fit normalized (t, x, y) observations, then invert equivalent mass perturbations."""

    def __init__(
        self,
        t_data,
        x_data,
        y_data,
        u_data,
        t_pde,
        x_pde,
        y_pde,
        device="cpu",
        *,
        settings=None,
    ):
        self.settings = C if settings is None else settings
        self.smoke: bool | None = None
        self.device = device
        self.dtype = torch.float64
        self.E = self.settings.E
        self.nu = self.settings.NU
        self.rho = self.settings.RHO0
        self.h = self.settings.H_PLATE
        self.Lx = self.settings.X_PHYSICAL
        self.Ly = self.settings.Y_PHYSICAL
        self.T_phys = self.settings.T_PHYSICAL
        scales = (self.E, self.rho, self.h, self.Lx, self.Ly, self.T_phys)
        if not all(math.isfinite(v) and v > 0 for v in scales) or not -1 < self.nu < 0.5:
            raise ValueError("Require positive material/scales and Poisson ratio in (-1,0.5).")
        if (
            self.settings.F_IN != 3
            or self.settings.F_OUT != 1
            or self.settings.DEPTH < 1
            or self.settings.WIDTH < 1
        ):
            raise ValueError("Require three inputs, one output and positive network dimensions.")
        self.D = self.E * self.h**3 / (12.0 * (1.0 - self.nu**2))
        self.delta_sig = self.settings.DELTA_SIGMA
        self.beta = self.settings.BETA
        self.n_max = self.settings.K_MAX
        if (
            self.n_max < 1
            or not math.isfinite(self.delta_sig)
            or self.delta_sig < 0
            or not math.isfinite(self.beta)
            or self.beta <= 0
        ):
            raise ValueError("Require K_MAX >= 1, DELTA_SIGMA >= 0, BETA > 0.")

        def _t(arr):
            if arr is None:
                return None
            value = torch.as_tensor(arr, dtype=self.dtype, device=device).detach()
            if value.ndim != 2 or value.shape[1] != 1 or len(value) == 0:
                raise ValueError("Each input tensor must have shape (N,1), N > 0.")
            if not torch.isfinite(value).all():
                raise ValueError("Input tensors must be finite.")
            return value

        self.t_data, self.x_data, self.y_data, self.u_data = (
            _t(t_data),
            _t(x_data),
            _t(y_data),
            _t(u_data),
        )
        self.t_pde, self.x_pde, self.y_pde = _t(t_pde), _t(x_pde), _t(y_pde)

        for group in (
            (self.t_data, self.x_data, self.y_data, self.u_data),
            (self.t_pde, self.x_pde, self.y_pde),
        ):
            if any(v is None for v in group) and not all(v is None for v in group):
                raise ValueError("Provide all or none of each data/PDE tensor group.")
            if group[0] is not None and len({len(v) for v in group}) != 1:
                raise ValueError("Lengths within each tensor group must match.")
        if self.t_data is None and self.t_pde is None:
            raise ValueError("Provide observations or PDE points.")
        for value in (
            self.t_data,
            self.x_data,
            self.y_data,
            self.t_pde,
            self.x_pde,
            self.y_pde,
        ):
            if value is not None and ((value < 0).any() or (value > 1).any()):
                raise ValueError("Normalize t,x,y to [0,1] before constructing the model.")
        self._update_feature_bounds()

        layers = [self.settings.F_IN] + self.settings.DEPTH * [self.settings.WIDTH] + [self.settings.F_OUT]
        self.layers = layers
        self.net = DNN(
            layers,
            self.settings.W_INIT,
            self.settings.B_INIT,
            self.settings.ACTIVATION,
            self.settings.LAAF,
            self.dtype,
        ).to(device)

        for name in RAW_PARAMETERS:
            setattr(
                self,
                name,
                nn.Parameter(torch.zeros(self.n_max, dtype=self.dtype, device=device)),
            )

        self.stage = 0
        self.global_step = 0
        self.finetune_mode = False
        self.init_damage_params()
        for name in HISTORIES:
            setattr(self, name, [])
        self.set_stage(1)
        print(
            f"PINN net {layers} | observations {len(self.t_data) if self.t_data is not None else 0}"
            f" | PDE {len(self.t_pde) if self.t_pde is not None else 0} | device {device}"
        )
        print(f"  D = {self.D:.4e} N m, x^4 coefficient = {self.pde_coeff:.4e}")

    @property
    def pde_coeff(self) -> float:
        """Dimensionless coefficient of the fourth x derivative."""
        return self.D * self.T_phys**2 / (self.rho * self.h * self.Lx**4)

    def _update_feature_bounds(self):
        """Keep normalized-domain bounds independent of observations/sampling."""
        self.lb = torch.zeros(3, dtype=self.dtype, device=self.device)
        self.ub = torch.ones(3, dtype=self.dtype, device=self.device)

    @property
    def alpha(self):
        if self.stage == 1:
            return torch.zeros(self.n_max, dtype=self.dtype, device=self.device)
        return torch.sigmoid(self.raw_alpha)

    @property
    def r_i(self):
        """Physical radius (m), greater than 1 mm, with no upper bound."""
        return torch.nn.functional.softplus(self.raw_r_i) * 0.014 + 0.001

    @property
    def r_i_norm(self):
        """Normalised radius."""
        return self.r_i / self.Lx

    @property
    def x_i(self):
        m = 0.04
        return torch.sigmoid(self.raw_x_i) * (1.0 - 2 * m) + m

    @property
    def y_i(self):
        m = 0.04
        return torch.sigmoid(self.raw_y_i) * (1.0 - 2 * m) + m

    def _build_optimizer(self):
        for p in self.net.parameters():
            p.requires_grad_(False)
            p.grad = None
        damage = [self.raw_alpha, self.raw_x_i, self.raw_y_i, self.raw_r_i]
        for p in damage:
            p.requires_grad_(self.stage >= 2)
            p.grad = None
        groups = []
        if self.stage == 1 and not self.finetune_mode:
            for p in self.net.parameters():
                p.requires_grad_(True)
            groups.append({"params": list(self.net.parameters()), "lr": self.settings.LR_NET})
        elif self.stage in (1, 2):
            tail = list(self.net.weights[-2:]) + list(self.net.biases[-2:])
            if self.net.laaf:
                tail.append(self.net.alphas[-1])
            for p in tail:
                p.requires_grad_(True)
            groups.append(
                {
                    "params": tail,
                    "lr": (self.settings.LR_TRANSFER if self.stage == 1 else self.settings.LR_INVERSE_NET),
                }
            )
        if self.stage >= 2:
            self.raw_r_i.requires_grad_(self.stage == 3 or self.radius_released)
            damage_lr = self.settings.LR_DAMAGE
            if self.stage == 3:
                damage_lr = self.settings.LR_DAMAGE_REFINE
            elif self.radius_released:
                damage_lr = self.settings.LR_DAMAGE_FINE
            groups.append({"params": damage, "lr": damage_lr})
        self.optimizer = torch.optim.Adam(groups)

    def _require_training_model(self) -> None:
        if self.settings is None:
            raise ValueError("Prediction-only model. Load weights into a model with training data.")

    def set_stage(self, stage: int) -> None:
        """Configure trainable parameters, loss weights and collocation policy."""
        self._require_training_model()
        if stage not in (1, 2, 3):
            raise ValueError("Stage must be 1, 2 or 3.")
        self.stage = stage
        self.radius_released = stage == 3
        self.w_pde = self.settings.W_PDE
        self.w_data = (
            self.settings.W_DATA_S1,
            self.settings.W_DATA_S2,
            self.settings.W_DATA_S3,
        )[stage - 1]
        self.w_reg_r = self.settings.W_REG_R_S3 if stage == 3 else self.settings.W_REG_R_S2
        self.w_reg_g = self.settings.W_REG_G_S3 if stage == 3 else self.settings.W_REG_G_S2
        self._build_optimizer()
        self.adaptive_on = stage >= 2 and self.settings.COLLOCATION == "mixed"
        self.last_adapt = 0

    def set_finetune_mode(self) -> None:
        """Restrict Stage I transfer updates to the final hidden and output layers."""
        self._require_training_model()
        self.finetune_mode = True
        self.set_stage(1)

    def init_damage_params(self, positions=None, radii_mm=None, alphas=None) -> None:
        """Set damage parameters to the given initial guesses."""
        self._require_training_model()
        positions = self.settings.INIT_POSITIONS if positions is None else positions
        radii_mm = self.settings.INIT_RADII_MM if radii_mm is None else radii_mm
        alphas = self.settings.INIT_ALPHA if alphas is None else alphas
        if min(len(positions), len(radii_mm), len(alphas)) < self.n_max:
            raise ValueError("Provide an initial center, radius and gate per candidate.")
        pos = np.asarray(positions[: self.n_max], dtype=float)
        rad = np.asarray(radii_mm[: self.n_max], dtype=float)
        gates = np.asarray(alphas[: self.n_max], dtype=float)
        if (
            pos.shape != (self.n_max, 2)
            or not np.isfinite(pos).all()
            or rad.shape != (self.n_max,)
            or gates.shape != (self.n_max,)
            or not np.isfinite(rad).all()
            or not np.isfinite(gates).all()
            or (pos <= 0.04).any()
            or (pos >= 0.96).any()
            or (rad <= 1).any()
            or (gates <= 0).any()
            or (gates >= 1).any()
        ):
            raise ValueError("Initial centers must be in (0.04,0.96), radius > 1 mm, and gates in (0,1).")

        def logit(values):
            return np.log(values) - np.log1p(-values)

        # Stable inverse softplus for positive radii even when exp(v) would overflow.
        v = (rad - 1.0) / 14.0
        raw_r = v + np.log(-np.expm1(-v))
        raw_xy = np.log(pos - 0.04) - np.log(0.96 - pos)
        values = (logit(gates), raw_xy[:, 0], raw_xy[:, 1], raw_r)
        with torch.no_grad():
            for name, value in zip(RAW_PARAMETERS, values, strict=True):
                getattr(self, name).copy_(torch.as_tensor(value, dtype=self.dtype, device=self.device))

    def _refresh_pde_points(self, epoch):
        if not self.adaptive_on:
            return
        release = self.stage == 2 and epoch == self.settings.S2_EARLY_PHASE + 1
        refine = self.stage == 3 and epoch == 1
        if not (release or refine) and epoch - self.last_adapt < self.settings.ADAPTIVE_UPDATE_INTERVAL:
            return

        a, xc, yc, rc = (v.detach().cpu().numpy() for v in (self.alpha, self.x_i, self.y_i, self.r_i_norm))
        points = adaptive_points(
            self.settings.N_PDE,
            self.stage,
            epoch,
            xc,
            yc,
            rc,
            a,
            early_phase=self.settings.S2_EARLY_PHASE,
            y_scale=self.Lx / self.Ly,
        )
        self.t_pde, self.x_pde, self.y_pde = (
            torch.as_tensor(arr, dtype=self.dtype, device=self.device) for arr in points
        )
        self.last_adapt = epoch

    def _scale(self, X):
        return 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0

    def forward(self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Predict normalized displacement for three (N, 1) tensors."""
        return self.net(self._scale(torch.cat([t, x, y], dim=1)))

    def pde_residual(self, t: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return dimensionless Kirchhoff-Love residuals at independent coordinates."""
        t, x, y = (v.detach().clone().requires_grad_(True) for v in (t, x, y))
        u = self.forward(t, x, y)

        def _g(f, v):
            return torch.autograd.grad(f, v, grad_outputs=torch.ones_like(f), create_graph=True)[0]

        u_t = _g(u, t)
        u_x = _g(u, x)
        u_y = _g(u, y)
        u_tt = _g(u_t, t)
        u_xx = _g(u_x, x)
        u_yy = _g(u_y, y)
        u_xxx = _g(u_xx, x)
        u_xxy = _g(u_xx, y)
        u_yyy = _g(u_yy, y)
        u_xxxx = _g(u_xxx, x)
        u_xxyy = _g(u_xxy, y)
        u_yyyy = _g(u_yyy, y)

        # Divide physical residuals by sigma0 * displacement_scale / Lt**2.
        factor = self.D * self.T_phys**2 / (self.rho * self.h)
        bending = factor * (
            u_xxxx / self.Lx**4 + 2.0 * u_xxyy / (self.Lx**2 * self.Ly**2) + u_yyyy / self.Ly**4
        )
        if self.stage == 3:
            # Frozen wavefield derivatives are constants for damage-only updates.
            u_tt, bending = u_tt.detach(), bending.detach()
        return self.effective_density(x.detach(), y.detach()) / (self.rho * self.h) * u_tt + bending

    def effective_density(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return areal density in kg/m² with distance and radius in units of Lx."""
        density = torch.ones_like(x) * self.rho * self.h
        if self.stage == 1:
            return density
        xi, yi, radii, gates = self.x_i, self.y_i, self.r_i_norm, self.alpha
        for k in range(self.n_max):
            distance = torch.sqrt((x - xi[k]) ** 2 + ((y - yi[k]) * self.Ly / self.Lx) ** 2 + 1e-24)
            mask = torch.sigmoid(self.beta * (radii[k] - distance))
            density = density + gates[k] * self.delta_sig * mask
        return density

    def _sparsity_loss(self, epoch=0):
        """Encourage binary gates while allowing multiple active candidates."""
        return self.w_reg_g * torch.sum(self.alpha * (1 - self.alpha))

    def _radius_loss(self):
        """Penalize radii of inactive candidates without a target radius.

        Radius is dimensionless in the same Lx units as the damage mask.
        """
        return self.w_reg_r * torch.sum((1 - self.alpha) * self.r_i_norm**2)

    def compute_loss(self, t_p, x_p, y_p, t_d, x_d, y_d, u_d, epoch=0):
        """Return total loss, PDE and data MSEs and the two weighted penalties."""
        loss_pde = (
            torch.mean(self.pde_residual(t_p, x_p, y_p) ** 2)
            if t_p is not None
            else torch.zeros((), dtype=self.dtype, device=self.device)
        )

        loss_data = (
            torch.mean((u_d - self.forward(t_d, x_d, y_d)) ** 2)
            if t_d is not None
            else torch.zeros((), dtype=self.dtype, device=self.device)
        )

        if self.stage >= 2:
            loss_reg_g = self._sparsity_loss(epoch)
            loss_reg_r = self._radius_loss()
        else:
            loss_reg_g = torch.zeros((), dtype=self.dtype, device=self.device)
            loss_reg_r = torch.zeros((), dtype=self.dtype, device=self.device)

        total = self.w_pde * loss_pde + self.w_data * loss_data + loss_reg_r + loss_reg_g
        return total, loss_pde, loss_data, loss_reg_r, loss_reg_g

    def _record_gradients(self, epoch):
        if self.stage < 2:
            return
        if not (epoch < 100 or epoch % 500 == 0):
            return
        info = {}
        for name, p in self.net.named_parameters():
            if p.grad is not None:
                info[f"net_{name}"] = p.grad.norm(2).item()
        for name in RAW_PARAMETERS:
            p = getattr(self, name)
            if p.grad is not None:
                info[f"dmg_{name}"] = p.grad.norm(2).item()
        self.gradient_history.append(info)
        self.gradient_epochs.append(epoch)

    def _batch(self, batch: int, *columns):
        """Use full data when it fits; draw a stochastic minibatch otherwise."""
        first = columns[0]
        if first is None or len(first) <= batch:
            return columns
        idx = torch.randint(len(first), (batch,), device=self.device)
        return tuple(column[idx] for column in columns)

    def _adam_epoch(self, batch: int, epoch: int) -> list[float]:
        pde = (self.t_pde, self.x_pde, self.y_pde)
        data = (self.t_data, self.x_data, self.y_data, self.u_data)
        n = max(len(t) for t in (self.t_pde, self.t_data) if t is not None)
        steps = math.ceil(n / batch)
        totals = torch.zeros(5, device=self.device, dtype=self.dtype)
        for _ in range(steps):
            self.optimizer.zero_grad()
            losses = self.compute_loss(*self._batch(batch, *pde), *self._batch(batch, *data), epoch)
            loss = losses[0]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in stage {self.stage}, epoch {epoch}.")
            loss.backward()
            finite = [
                torch.isfinite(p.grad).all()
                for g in self.optimizer.param_groups
                for p in g["params"]
                if p.grad is not None
            ]
            if not finite or not torch.stack(finite).all():
                raise FloatingPointError(f"Missing or non-finite gradient in stage {self.stage}.")
            self._record_gradients(epoch)
            self.optimizer.step()
            totals += torch.stack([v.detach() for v in losses])
        return (totals / steps).tolist()

    def _log_epoch(self, epoch: int, losses: list[float], elapsed: float) -> None:
        total, pde, data, radius, gate = losses
        self.ep_log.append(epoch)
        self.loss_log.append(total)
        self.loss_pde_log.append(pde)
        self.loss_data_log.append(data)
        self.loss_reg_r_log.append(radius)
        self.loss_reg_g_log.append(gate)
        self.beta_log.append(self.beta)
        message = f"S{self.stage} | ep {epoch:5d} | loss {total:.3e} | pde {pde:.3e} | data {data:.3e}"
        if self.stage >= 2:
            self.damage_ep_hist.append(epoch)
            self.alpha_hist.append(self.alpha.detach().cpu().numpy())
            self.x_i_hist.append(self.x_i.detach().cpu().numpy())
            self.y_i_hist.append(self.y_i.detach().cpu().numpy())
            self.r_i_hist.append(self.r_i.detach().cpu().numpy())
            k = int(np.argmax(self.alpha_hist[-1]))
            message += (
                f" | alpha_max={self.alpha_hist[-1][k]:.3f} r={self.r_i_hist[-1][k] * 1e3:.1f}mm "
                f"x={self.x_i_hist[-1][k]:.3f} y={self.y_i_hist[-1][k]:.3f}"
            )
        print(f"{message} | {elapsed:.1f}s")

    def train(
        self,
        epochs: int,
        batch: int,
        lr: float | None = None,
        stage: int = 1,
        start_epoch: int = 0,
        joint_training: bool = False,
    ) -> float:
        """Run Adam and return the mean pre-update objective over the last epoch.

        The stage determines the trainable subset. The legacy joint_training
        argument is accepted for compatibility.
        """
        if epochs < 1 or batch < 1:
            raise ValueError("epochs and batch must be positive.")
        if lr is not None and (not math.isfinite(lr) or lr <= 0):
            raise ValueError("Learning rate must be finite and positive.")
        if stage >= 2 and self.t_pde is None:
            raise ValueError("Damage inversion requires PDE points.")
        if self.stage != stage or self.settings is None or (stage == 2 and self.radius_released):
            self.set_stage(stage)
        if lr is not None:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            self.global_step += 1
            epoch = start_epoch + ep
            if stage == 2 and ep > self.settings.S2_EARLY_PHASE and not self.radius_released:
                self.radius_released = True
                self.raw_r_i.requires_grad_(True)
                if lr is None:
                    self.optimizer.param_groups[-1]["lr"] = self.settings.LR_DAMAGE_FINE
            self._refresh_pde_points(ep)
            losses = self._adam_epoch(batch, epoch)
            if epoch % self.settings.F_MNTR == 0 or ep == epochs:
                self._log_epoch(epoch, losses, time.perf_counter() - t0)
                t0 = time.perf_counter()
        return losses[0]

    def train_lbfgs(
        self,
        epochs: int = 1000,
        tol: float = 1e-8,
        max_iter: int = 50,
        subset: int | None = None,
        lr: float = 0.1,
    ) -> float:
        """Refine healthy weights with one fixed objective and Wolfe line search."""
        if self.stage != 1:
            raise ValueError("L-BFGS is only used in Stage 1.")
        if epochs < 1 or max_iter < 1 or self.t_pde is None:
            raise ValueError("L-BFGS requires positive iteration counts and PDE points.")
        if not math.isfinite(lr) or lr <= 0 or not math.isfinite(tol) or tol < 0:
            raise ValueError("L-BFGS requires finite lr > 0 and tol >= 0.")
        params = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.LBFGS(
            params,
            lr=lr,
            max_iter=max_iter,
            tolerance_grad=tol,
            tolerance_change=tol,
            history_size=100,
            line_search_fn="strong_wolfe",
        )
        N_pde = len(self.t_pde)
        use_sub = min(self.settings.PDE_LBFGS_SUBSET if subset is None else subset, N_pde)
        if use_sub < 1:
            raise ValueError("PDE subset must be positive.")
        # Keep a single deterministic objective throughout Wolfe line search.
        idx = torch.randperm(N_pde, device=self.device)[:use_sub]
        losses, pde_l, data_l, gnorms = [], [], [], []
        best_loss, best_params = float("inf"), None

        def closure():
            opt.zero_grad()
            loss, lpde, ldata, _, _ = self.compute_loss(
                self.t_pde[idx],
                self.x_pde[idx],
                self.y_pde[idx],
                self.t_data,
                self.x_data,
                self.y_data,
                self.u_data,
                self.global_step,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite L-BFGS loss.")
            loss.backward()
            norms = torch.stack([p.grad.norm(2) for p in params if p.grad is not None])
            g = norms.norm(2).item()
            if not math.isfinite(g):
                raise FloatingPointError("Non-finite L-BFGS gradient.")
            closure.vals = (loss.item(), lpde.item(), ldata.item(), g)
            return loss

        t0 = time.time()
        for ep in range(1, epochs + 1):
            self.global_step += 1
            opt.step(closure)
            # Reevaluate the accepted weights, rather than a rejected line-search trial.
            closure()
            lv, pv, dv, gv = closure.vals
            losses.append(lv)
            pde_l.append(pv)
            data_l.append(dv)
            gnorms.append(gv)
            if lv < best_loss:
                best_loss = lv
                best_params = [p.clone().detach() for p in params]
            if ep % 10 == 0:
                print(
                    f"L-BFGS {ep:4d}/{epochs} | loss {lv:.3e} | pde {pv:.3e} | "
                    f"data {dv:.3e} | gnorm {gv:.3e} | {time.time() - t0:.1f}s"
                )
            if ep > 10 and abs(losses[-1] - losses[-2]) < tol * max(1.0, losses[-2]):
                break

        if best_params:
            with torch.no_grad():
                for p, bp in zip(params, best_params, strict=True):
                    p.copy_(bp)
        self.lbfgs_loss_hist = losses
        self.lbfgs_pde_hist = pde_l
        self.lbfgs_data_hist = data_l
        self.lbfgs_grad_norms = gnorms
        print(f"L-BFGS done | best loss {best_loss:.6e} | {len(losses)} iters")
        return best_loss

    def save_model(self, path: str | Path) -> None:
        """Write a stage-transfer checkpoint without optimizer or RNG state."""
        save_checkpoint(self, path)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "PINN":
        """Load a frozen predictor, independent of current settings and observation files."""
        state = load_checkpoint(path, device)
        # Bypass the training constructor: no observations, optimizer or random guesses.
        model = cls.__new__(cls)
        model.settings = None
        model.device = device
        model.dtype = torch.float64
        model.t_data = model.x_data = model.y_data = model.u_data = None
        model.t_pde = model.x_pde = model.y_pde = None
        model.layers = state["layers"]
        model.n_max = len(state["raw_alpha"])
        with torch.random.fork_rng(devices=[]):
            model.net = DNN(model.layers, laaf="alphas.0" in state["net"]).to(device)
        model.net.requires_grad_(False)
        model.net.eval()
        for name in RAW_PARAMETERS:
            setattr(model, name, nn.Parameter(state[name], requires_grad=False))
        model._restore(state)
        return model

    def load_model(self, path: str | Path) -> None:
        """Load a compatible model for transfer, keeping the current observation tensors."""
        state = load_checkpoint(path, self.device)
        if len(state["raw_alpha"]) != self.n_max:
            raise ValueError("Checkpoint candidate count differs from the current model.")
        if state["layers"] != self.layers or ("alphas.0" in state["net"]) != self.net.laaf:
            raise ValueError("Architecture differs. Use the checkpoint run configuration.")
        with torch.no_grad():
            for name in RAW_PARAMETERS:
                getattr(self, name).copy_(state[name])
        self._restore(state)

    def _restore(self, state: dict) -> None:
        self.net.load_state_dict(state["net"])
        self.smoke = state.get("smoke")
        for name in PHYSICS:
            setattr(self, name, state["physics"][name])
        self.lb, self.ub = state["lb"], state["ub"]
        self.finetune_mode = state["finetune_mode"]
        self.stage = state["stage"]
        self.radius_released = state["radius_released"]
        self.last_adapt = 0
        self.adaptive_on = (
            self.settings is not None and self.stage >= 2 and self.settings.COLLOCATION == "mixed"
        )
        if self.settings is not None:
            self._build_optimizer()
        self.global_step = state["global_step"]
        self.w_pde, self.w_data, self.w_reg_r, self.w_reg_g = state["loss_weights"]
        for name in HISTORIES:
            setattr(self, name, state[name])

    def save_damage_params(self, path: str | Path) -> None:
        """Export the transformed candidate geometry and raw parameters as an NPZ."""
        np.savez(
            path,
            raw_alpha=self.raw_alpha.detach().cpu().numpy(),
            raw_x_i=self.raw_x_i.detach().cpu().numpy(),
            raw_y_i=self.raw_y_i.detach().cpu().numpy(),
            raw_r_i=self.raw_r_i.detach().cpu().numpy(),
            alpha=self.alpha.detach().cpu().numpy(),
            x_i=self.x_i.detach().cpu().numpy(),
            y_i=self.y_i.detach().cpu().numpy(),
            r_i=self.r_i.detach().cpu().numpy(),
            r_i_norm=self.r_i_norm.detach().cpu().numpy(),
        )
        print(f"Damage params saved to {path}")

    def spatial_gradient(self, t, x, y):
        """Differentiate normalized displacement without modifying the caller's tensors."""
        x, y = (v.detach().requires_grad_(True) for v in (x, y))
        u = self.forward(t.detach(), x, y)
        return torch.autograd.grad(u, (x, y), grad_outputs=torch.ones_like(u))

    @torch.no_grad()
    def candidates(self) -> list[dict[str, float]]:
        """Return every gate, normalized center and geometry relative to the plate origin."""
        values = torch.stack([self.alpha, self.x_i, self.y_i, self.r_i], dim=1).tolist()
        return [
            {
                "alpha": a,
                "x": x,
                "y": y,
                "x_mm": x * self.Lx * 1000,
                "y_mm": y * self.Ly * 1000,
                "radius_mm": r * 1000,
            }
            for a, x, y, r in values
        ]

    @torch.no_grad()
    def evaluate(self, batch_size: int = 4096) -> dict:
        """Return post-training observation RMSE, candidates and recent Adam diagnostics."""
        if self.t_data is None:
            raise ValueError("Evaluation requires training observations.")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        squared_error = torch.zeros((), dtype=self.dtype, device=self.device)
        for start in range(0, len(self.t_data), batch_size):
            rows = slice(start, start + batch_size)
            prediction = self.forward(self.t_data[rows], self.x_data[rows], self.y_data[rows])
            squared_error += (self.u_data[rows] - prediction).square().sum()
        rmse = (squared_error / len(self.t_data)).sqrt().item()
        candidates = self.candidates()
        main = max(candidates, key=lambda entry: entry["alpha"])
        results = {
            "rmse_data": rmse,
            "candidates": candidates,
            "metric_scope": "training_observations",
            "main_alpha": main["alpha"],
            "main_x": main["x"],
            "main_y": main["y"],
            "main_r_mm": main["radius_mm"],
        }
        if self.loss_log:
            results["last_adam_epoch_mean_total_loss"] = self.loss_log[-1]
            results["last_adam_epoch_mean_pde_loss"] = self.loss_pde_log[-1]
            results["last_adam_epoch_mean_data_loss"] = self.loss_data_log[-1]
        return results
