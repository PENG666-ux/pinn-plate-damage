# Installation and experiments

[Overview](../README.md) · [中文指南](zh.md) · [API](api.md) · [Equations](method.md)

## Installation

Run these commands from a checkout of the revision you want to use. Python 3.10 and 3.12 are the CI targets.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash. Install a [PyTorch wheel](https://pytorch.org/get-started/locally/) suited to the machine first if you need a specific GPU build. A CPU environment can use the following commands.

```bash
python -m pip install --upgrade pip
python -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
plate-train --help
plate-predict --help
```

The package exposes `pinn_plate_damage`. The original source commands `python -m src.main`, `python src/main.py` and `python -m src.predict` work from the repository root with `python -m pip install -r requirements.txt`. Select `--device cpu`, `cuda` or `auto`. An explicit CUDA request fails if unavailable. Auto selects CUDA when available and otherwise uses CPU.

## First run

```bash
python scripts/generate_demo.py --output data/demo
plate-train --healthy data/demo/healthy --damaged data/demo/damaged --output results/demo --device cpu --smoke --plots
plate-predict --checkpoint results/demo/stage3_final_model.pth --input data/demo/damaged/mode.csv --output results/query --device cpu --plots
```

The generator writes an analytic simply supported **healthy** plate mode to both folders. The identical-data warning is expected here. Its metadata includes the physical scales, material constants and dimensionless frequency. Generate into an empty folder when changing demo settings. With `--smoke` the default 200 rows per role reduce to 36 training rows, while the prediction example queries all 200 rows. The two RMSE values therefore have different scopes.

For a longer analytic example with an archived figure, see [the modal control](examples/mode/README.md). For a small custom schedule without smoke overrides, use [tiny.json](../configs/tiny.json). Both budgets serve software evaluation.

## Data contract

Supply a folder of UTF-8 CSV files per role. Only direct children with a `.csv` extension are read. The following rows illustrate the schema.

```csv
t,x,y,u
0.0,0.1,0.2,0.012
0.5,0.1,0.2,-0.008
```

| Column | Input | Physical reconstruction |
|---|---|---|
| `t` | Normalized time in [0,1] | $t_0 + L_t t$ in seconds |
| `x`, `y` | Normalized coordinates in [0,1] | $x_0 + L_x x$, $y_0 + L_y y$ in meters |
| `u` | Normalized transverse displacement | $Uu$ in the original displacement unit |

Keep the plate origin, trigger, time window and displacement scale fixed across healthy and damaged measurements. A practical $U$ is the maximum absolute displacement in the healthy training data. Require $U>0$. A damaged trace may exceed one in magnitude. Independent per-trace scaling would remove relative amplitude information. Never infer the plate dimensions from the outermost sparse receivers.

Align traces, document filtering and window selection, and retain origins and $U$ with the dataset. The loader performs no filtering or physical unit inference. It checks row structure, unique headers, numeric finite values and coordinate ranges. Extra named columns are ignored. Exact duplicate observations collapse. Conflicting values at one `t,x,y` raise an error, so aggregate aligned repeats deliberately or keep scans in separate cases.

By default **all unique rows** are used. `SAMPLING="grid"` selects nearby observed receivers for a regular target grid, then at most `N_TIME_POINTS` ordered times per selected receiver. This can omit sensors. The manifest gives the retained counts. `PRETRAIN_SAMPLING` handles the simulation separately. The default smoke budget uses grid reduction for both.

## Configure a study

Copy [configs/example.json](../configs/example.json) to `configs/plate.local.json` and edit the copy. The file is a flat object containing a subset of the uppercase settings. The loader rejects unknown and duplicate keys. [Defaults](../src/config.py) apply first, followed by the JSON, then the smoke budget if requested. `--seed` overrides `R_SEED`.

| Parameters | Interpretation |
|---|---|
| `E`, `NU`, `RHO0`, `H_PLATE` | Young's modulus (Pa), Poisson ratio, bulk density (kg/m³) and thickness (m) |
| `X_PHYSICAL`, `Y_PHYSICAL`, `T_PHYSICAL` | Physical spans of the measurement coordinates in m, m and s |
| `PRETRAIN_X_PHYSICAL`, `PRETRAIN_Y_PHYSICAL`, `PRETRAIN_T_PHYSICAL` | Optional spans for healthy simulation data. Each null value inherits its target counterpart |
| `DELTA_SIGMA`, `BETA` | Prescribed positive areal-density increment (kg/m²) shared by candidates and dimensionless sharpness for distances divided by $L_x$ |
| `K_MAX`, `INIT_POSITIONS`, `INIT_RADII_MM`, `INIT_ALPHA` | One normalized center, physical radius and gate per candidate. Coordinates must lie in (0.04,0.96), radii above 1 mm and gates in (0,1) |
| `WIDTH`, `DEPTH`, `LAAF` | Hidden width, number of hidden layers and optional trainable hidden activation scales |
| `COLLOCATION`, `N_PDE`, `BATCH_SIZE` | `lhs` for fixed Latin hypercube samples per model or `mixed` for edge and adaptive samples, point count, and Adam batch size |
| `S1_ADAM_EPOCHS`, `S1_LBFGS_EPOCHS`, `FINETUNE_EPOCHS` | Direct fitting or pretraining, optional healthy L-BFGS refinement (0 disables), and transfer duration |
| `S2_EARLY_PHASE`, `S2_EPOCHS`, `S3_EPOCHS` | Fixed-radius epochs, total joint epochs including that prefix, and damage-only epochs. Leave at least one joint epoch after releasing radii |
| `LR_*`, `W_*`, `F_MNTR` | Learning rates, objective weights and history logging interval |

Calibrate the mass increment independently. Its scale interacts with the gates and mask width. The example values are assumptions. Never substitute the archived table of experimental results for a calibration dataset.

## Training with measurements

For direct fitting, use the full healthy dataset followed by the damaged case.

```bash
plate-train --config configs/plate.local.json --healthy data/healthy --damaged data/case-a --output results/direct --plots
```

For simulation transfer, fit a simulated healthy field first, then adapt the final hidden layer and output layer on healthy measurements.

```bash
plate-train --config configs/plate.local.json --pretrain data/simulation --healthy data/healthy --damaged data/case-a --output results/transfer --plots
```

The simulation can use its own recorded normalization spans. Only network parameters are copied. The material model remains common. Recheck the suitability of transfer when changing the simulated time window or geometry.

For a new case on the same plate, reuse the **healthy measurement** checkpoint. Keep the network, material, dimensions, time span, origins, preprocessing and healthy amplitude scale compatible. The last three are external dataset records. A checkpoint alone cannot verify them.

```bash
plate-train --config configs/plate.local.json --baseline results/transfer/stage1_model.pth --damaged data/case-b --output results/case-b --plots
```

This skips Stage I. Avoid using a simulation-only checkpoint as a calibrated measurement baseline. A saved smoke baseline can only be reused in smoke mode.

## Outputs

Use a **new or empty** `--output` directory. Existing runs are never merged. A failed run may leave intermediate checkpoints. The CLI writes `metrics.json` last. For a repeated study, save the `settings` object from `config.json` as a flat JSON file and pass that file to `--config`. Always record the code revision and the external preprocessing details.

| Training file | Contents |
|---|---|
| `config.json` | Resolved settings, runtime versions, data counts and SHA-256 of ordered training rows in little-endian float64 `t,x,y,u` order |
| `pretrain_model.pth` | Optional simulation checkpoint |
| `stage1_model.pth` | Healthy measured baseline, omitted on reuse |
| `stage2_model.pth` | End of joint inversion with released radii |
| `stage3_final_model.pth` | End of network-frozen refinement |
| `damage_params_final.npz` | Raw parameters and transformed `alpha`, normalized `x_i,y_i`, radius `r_i` in m and `r_i_norm` divided by $L_x$ |
| `metrics.json` | Training displacement RMSE, last Adam epoch means and every candidate, including relative coordinates and radii in mm |
| `*_loss.png`, `candidate_history.png`, `damage_estimate.png`, `wavefield_fit.png` | Optional diagnostics for available phases, geometry and fit |

Scientific Stage II spans the files numbered 2 and 3. `main_*` denotes the largest gate for backward compatibility. Inspect every candidate. Coordinates in mm are relative to the domain origin.

## Checkpoint queries

```bash
plate-predict --checkpoint results/case-b/stage3_final_model.pth --input data/queries.csv --output results/queries --batch-size 4096 --device cpu
```

The query CSV requires `t,x,y`. Optional `u` enables input-point MAE, RMSE and `--plots`. Row order and repeats are preserved in `predictions.csv`. The columns `u_pred` and `sigma_kg_m2` give normalized displacement and effective areal density. Stage I yields a constant healthy density and an empty candidate list. No training data or settings file is needed. Use only trusted checkpoints.

## Troubleshooting

- **Out of memory** — Reduce `BATCH_SIZE` for Adam or `PDE_LBFGS_SUBSET` for L-BFGS. L-BFGS still uses all retained observations. Disable it with `S1_LBFGS_EPOCHS=0` if needed.
- **Non-finite loss or gradients** — Check units, scales, data quality and learning rates. Keep double precision for fourth derivatives.
- **Identical inputs** — Expected for the demo. For measurements, verify that the folders and preprocessing really represent distinct cases.
- **Legacy checkpoint rejected** — Use a trusted version 2 artifact with physical metadata. The optimizer and RNG state are absent, so exact training resumption is unavailable.
