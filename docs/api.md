# Python API

Install with `python -m pip install -e .`. The installed namespace is `pinn_plate_damage`. Source-checkout imports use `src`. Choose one namespace within a program.

## Query a fitted model

```python
from pinn_plate_damage.pinn import PINN
from pinn_plate_damage.predict import predict_frame
from pinn_plate_damage.sampling import load_csv_file

model = PINN.from_checkpoint("results/demo/stage3_final_model.pth", device="cpu")
query = load_csv_file("data/demo/damaged/mode.csv", require_u=False)
predictions = predict_frame(model, query, batch_size=128)
print(predictions[["t", "x", "y", "u_pred", "sigma_kg_m2"]].head())
print(model.candidates())
```

`from_checkpoint` returns a frozen predictor. It reconstructs layers, candidate count, scales and learned parameters without observations. `predict_frame` keeps query order, repeats and optional `u`. It returns a new DataFrame. Use the same physical reference system as the fit.

## Inspect a residual

```python
import torch

points = torch.tensor([[0.25, 0.40, 0.60], [0.75, 0.30, 0.50]], dtype=torch.float64)
t, x, y = points.split(1, dim=1)
residual = model.pde_residual(t, x, y)
print(residual.detach().cpu())
```

Supply finite normalized columns with shape `(N, 1)` on the model device. Keep autograd enabled when computing residuals, including with frozen weights. `forward(t,x,y)` returns normalized displacement. `effective_density(x,y)` returns kg/m². The per-point residual is dimensionless. Its mean square is the unweighted PDE term.

## Train from Python

```python
from pinn_plate_damage.main import main as train

metrics = train([
    "--healthy", "data/demo/healthy",
    "--damaged", "data/demo/damaged",
    "--device", "cpu", "--smoke",
    "--output", "results/api-demo",
])
print(metrics["rmse_data"])
```

The callable returns the same dictionary it writes to `metrics.json`. It raises exceptions for invalid data, settings, artifacts and numerical failures. Console commands translate expected failures into exit status 2. CLI argument errors use argparse.

| Module | API and contract |
|---|---|
| [settings](../src/settings.py) | `resolve_settings(path=None, *, smoke=False, seed=None)` builds isolated settings. `simulation_settings(settings)` applies only the requested simulation spans. |
| [sampling](../src/sampling.py) | `load_csv_folder(folder)` returns sorted unique observations. `lhs_points(n, seed=…)` returns three float64 arrays. `generate_pde_points` builds the mixed sampler. |
| [main](../src/main.py) | `build_model(df, device, settings=None)` constructs a training model from validated observations. The caller seeds low-level workflows. |
| [pinn](../src/pinn.py) | `train(epochs, batch, stage=…)` runs Adam. `set_finetune_mode()` restricts healthy transfer to the network tail. `train_lbfgs` uses a fixed collocation subset in Stage I. |
| [pinn](../src/pinn.py) | `compute_loss` returns total loss, unweighted PDE MSE, unweighted data MSE, weighted radius penalty and weighted gate penalty, in this order. |
| [pinn](../src/pinn.py) | `evaluate(batch_size=4096)` recomputes RMSE on the training observations. `last_adam_epoch_mean_*` fields summarize pre-update batch losses during the last logged epoch. |
| [checkpoint](../src/checkpoint.py) | `model.save_model(path)` stores a version 2 checkpoint. `model.load_model(path)` restores compatible learned state and physics into a training model while retaining its data. |
| [plot](../src/plot.py) | `save_diagnostics(models, final_model, output, smoke=False)` takes separate stage models. `save_wavefield_diagnostic(frame, path, smoke=False)` compares observed and predicted samples at matching coordinates. |

### State and transfer

- Stage 1 fits the healthy network. Stage 2 fits the tail and candidate parameters jointly with a fixed-radius prefix. Stage 3 freezes the network. A Stage 1 candidate vector contains initial values with zero gates and has no damage interpretation.
- The CLI initializes an independent Stage II random stream with `(R_SEED + 1) % 2**32` so that baseline training duration does not change inversion draws. Keep software, hardware and seed records for comparisons. Process-wide random state is restored after sequential runs. Use separate processes for concurrent experiments.
- Loading a full checkpoint restores its physical metadata. To transfer between simulation and measurements, the training pipeline explicitly copies only `net.state_dict()` and constructs a new physical model. `--baseline` checks compatibility before initializing another inverse problem.
- Version 2 stores no raw observations, exact optimizer state or RNG snapshot. Older v2 checkpoints may lack the optional smoke marker. Checkpoint loading uses `weights_only=True` and validates the model schema. Only load files of known origin.
