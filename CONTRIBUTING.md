# Contributing to U-PINN

For a change to the inverse problem, describe the physical assumption, unit convention and observable consequence. For a software bug, provide a minimal analytic or synthetic example and a regression check.

## Local development

```bash
python -m pip install -e ".[dev]"
ruff format src scripts tests
ruff check src scripts tests
python -m pytest -q
```

The [CPU workflow](.github/workflows/tests.yml) covers Python 3.10 and 3.12, builds the package, checks dependencies, runs pytest and exercises installed commands with the analytic control. No laboratory files, CUDA device or repository secrets are required.

| Area | Useful regression evidence |
|---|---|
| Plate residual | Exact rectangular modes and mixed derivatives of a polynomial |
| Damage field | Equal physical offsets in both axes and a zero-gate limit |
| Optimization | Trainable parameters and gradients at each freeze transition |
| Checkpoints | Prediction equality, distinct candidate counts and malformed metadata |
| Data and CLI | Retained rows, repeated queries, reproducible seeds and baseline reuse |

## Research artifacts

- Supply normalized data only when you have permission. Keep raw sensor exports, simulation projects, manuscripts and checkpoints outside the tracked tree. `data/`, `private/`, `results/` and `configs/*.local.json` are ignored by default.
- Review the exact staged diff and file list. Ignore patterns cannot prevent deliberate staging or protect already tracked files. Avoid sharing screenshots or logs with private paths.
- Preserve the hashes of the four [archived manuscript figures](docs/figure_sources.md). Changes to them require a fresh provenance and rights review.
- For new results, state the evaluation split, coordinate and amplitude scales, physical assumptions, random seeds and matching policy. Distinguish measured inputs from analytic controls. Give each experiment a new output directory and keep its configuration and input hashes.
- Record the commit used. When revising the numerical method, report changes to default behavior and checkpoint compatibility.
