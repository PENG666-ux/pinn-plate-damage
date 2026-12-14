# An undamaged modal control

[Input metadata](metadata.json) · [Resolved configuration](config.json) · [Training diagnostics](metrics.json) · [Short configuration](../../../configs/mode.json)

![Fitted center trace and training-point parity for the simply supported mode](../../figures/mode-fit.png)

This figure came from a CPU run with 25 spatial positions and 17 snapshots. Both roles receive the same analytic, simply supported flexural mode. The time span is 9 ms, chosen to show approximately half a cycle of the fundamental mode of the example plate.

$$
u=\sin(\pi\bar x)\sin(\pi\bar y)\cos(\omega_* \bar t),
\quad \omega_* = L_t\sqrt{D/(\rho h)}\,\pi^2(L_x^{-2}+L_y^{-2}).
$$

The left panel compares the center samples and predictions. At each time, the short vertical line shows their difference. The right panel includes **all 425 training rows**. Equal predictions and observations fall on the dashed line.

| Quantity | Recorded value | Interpretation |
|---|---:|---|
| Normalized displacement RMSE | 0.02077 | Fit to the same 425 observations used for training |
| Final gate range | 0.498828–0.498830, rounded | All three stayed close to initialization at 0.5 |
| Last Adam epoch mean PDE MSE | 172.566 | Large residual during the brief frozen-network phase |

The same healthy wavefield appears in both roles, with identical training-row hashes. There is no reference defect. The example uses a small PDE weight of 0.001 for this fit and only eight inversion epochs. The displacement fit coexists with a large residual and unresolved gates. It demonstrates neither false-positive rejection nor localization accuracy. These settings are unsuitable as a calibrated experimental protocol.

## Generate the same type of figure

Run in a clean output directory from the repository root. For the recorded example, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` were both set to 1.

```bash
python scripts/generate_demo.py --output data/modal --config configs/mode.json --snapshots 17
plate-train --healthy data/modal/healthy --damaged data/modal/damaged --config configs/mode.json --device cpu --output results/modal --plots
```

The plotted file is `results/modal/wavefield_fit.png`. The recorded run used Python 3.10.19, PyTorch 2.6.0+cu124 on CPU, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3 and Matplotlib 3.10.7. Exact floating-point outputs and wall time can vary. This record predates final documentation and packaging edits. The accompanying JSON files are snapshots from that run.
