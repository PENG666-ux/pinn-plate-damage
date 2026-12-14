# U-PINN for thin-plate damage inference

**Where on a thin plate could an added mass explain a change in the measured wavefield?** U-PINN fits a healthy displacement field to sparse ultrasonic guided-wave measurements, then estimates the center, equivalent radius and activation of each candidate mass from a second set of traces.

[中文指南](docs/zh.md) · [Installation and data](docs/quickstart.md) · [Physics](docs/method.md) · [Python API](docs/api.md) · [Evidence and limitations](docs/paper_alignment.md)

![U-PINN architecture. A shared network fits displacement and supplies the time and space derivatives used in the plate residual. Circular masks modify the inertia term.](docs/figures/architecture.svg)

The model uses **PyTorch in double precision** and the Kirchhoff–Love flexural plate equation. A new damage case requires its own optimization. A saved checkpoint can answer new coordinate queries for the **same** fitted case.

> The repository includes code, a synthetic control and selected manuscript figures. The original simulation files, measured signals and experimental weights are unavailable here. The software examples cannot establish experimental localization accuracy.

## Try the workflow

From the repository root in a Python 3.10+ environment, install the package and generate a small analytic control.

```bash
python -m pip install -e .
python scripts/generate_demo.py --output data/demo
plate-train --healthy data/demo/healthy --damaged data/demo/damaged --output results/demo --device cpu --smoke --plots
plate-predict --checkpoint results/demo/stage3_final_model.pth --input data/demo/damaged/mode.csv --output results/query --device cpu --plots
```

Both folders contain the **same undamaged mode**. The short run checks the workflow. Use a fresh output directory for each invocation. With only [requirements.txt](requirements.txt) installed, the source equivalents are `python -m src.main` and `python -m src.predict`.

| Goal | Entry point | What to inspect |
|---|---|---|
| Fit a baseline and invert a case | `plate-train --healthy … --damaged …` | `metrics.json` and all candidates |
| Add simulation pretraining | Add `--pretrain …` | Simulation and measurement time spans |
| Invert another case on the same plate | `plate-train --baseline … --damaged …` | Stage I compatibility and shared amplitude scale |
| Query a fitted case | `plate-predict --checkpoint … --input … --output …` | `predictions.csv` with displacement and areal density |

For measured data, supply normalized `t,x,y,u` CSV files. Configure the plate dimensions, observation window and density increment before training. The [data contract](docs/quickstart.md#data-contract) explains how scaling affects the residual. Start from [example.json](configs/example.json) and keep local calibration settings private.

## How the inversion works

The displacement network predicts $u(t,x,y)$. Automatic differentiation supplies the acceleration and fourth-order spatial derivatives. Candidate masks add local inertia to the background areal density $\sigma_0=\rho h$.

$$
\sigma^*(x,y)u_{tt} + D(u_{xxxx}+2u_{xxyy}+u_{yyyy})=0,
\qquad D=\frac{Eh^3}{12(1-\nu^2)}.
$$

$$
\sigma^*=\sigma_0+\Delta\sigma\sum_{i=1}^{K_{\max}}\alpha_i
\operatorname{sigmoid}\!\left[\beta\,(r_i-d_i)/L_x\right].
$$

Here $d_i$ and $r_i$ are physical distances and $\beta$ uses the normalized length convention. The model keeps bending rigidity fixed. A fitted radius describes an equivalent mass footprint. A gate describes activation, with no calibrated probability interpretation.

![Training workflow. Pretrain and transfer, fit directly, or reuse healthy weights. Optimize centers and gates, release radii, then freeze the wavefield network.](docs/figures/workflow.svg)

The standard network has five hidden layers of 50 `tanh` units. Stage I can reuse a healthy baseline across compatible cases. Stage II first adapts the last hidden and output layers alongside candidate centers and gates, then releases radii. Once the network is frozen, the physics residual and penalties drive the remaining updates. See the [normalized equations and training assumptions](docs/method.md).

## What the outputs show

### Analytic control generated with this code

![Observed and predicted normalized displacement at the plate center and a parity plot for 425 synthetic training samples.](docs/figures/mode-fit.png)

The [modal example](docs/examples/mode/README.md) uses 25 positions and 17 times on an undamaged plate. The center trace follows the analytic oscillation, with visible differences near its extrema. The gates remain near their starting values even though the waveforms fit closely. **A small displacement error alone cannot establish damage identification.** This example uses a longer schedule and a different time span from `--smoke`.

### Manuscript results

The [archived manuscript tables](docs/paper_alignment.md#reported-results) report a **7.52 mm** mean localization error over four reference sites in three attached-mass cases and **5.8–18.4%** relative radius errors. These values come from the manuscript. No independent reproduction is claimed.

![Manuscript Figure 7. Candidate evolution and center trajectories in three attached-mass cases.](damage.png)

*Figure 7 shows the reported candidate paths. The trajectory panels preserve the original reference geometry.*

<details>
<summary>Figure 8 · Reported parameter histories</summary>

![Manuscript Figure 8. Center, nominal radius and gate histories for the three cases.](result_1.png)

</details>

<details>
<summary>Figures 2 and 3 · Original method diagrams</summary>

![Manuscript Figure 2. Healthy simulation pretraining and transfer to measurements.](docs/figures/figure-02-stage-i.jpg)

![Manuscript Figure 3. Stage II trainable parameters and losses.](docs/figures/figure-03-inversion.jpg)

</details>

[Figure sources and hashes](docs/figure_sources.md) · [Experimental scope and version notes](docs/paper_alignment.md)

The candidate pool bounds the number of modeled sites. Binary gate regularization allows multiple active sites and does not determine a unique defect count. Validation on added masses leaves performance on cracks, holes and stiffness loss open.

## Develop and cite

```bash
python -m pip install -e ".[dev]"
ruff check src scripts tests
python -m pytest -q
```

[Contributing](CONTRIBUTING.md) covers regression tests, private data and the [CPU workflow](.github/workflows/tests.yml). The [API guide](docs/api.md) maps commands to source modules and documents checkpoint compatibility.

Cite the software using [CITATION.cff](CITATION.cff) and record the commit you used. The [MIT license](LICENSE) covers the code. Manuscript figures retain their original attribution and publication rights.
