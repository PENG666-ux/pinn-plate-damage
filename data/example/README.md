# Input CSV files

Use UTF-8 with one header row. These values illustrate the layout only.

```csv
t,x,y,u
0.0,0.1,0.2,0.012
0.5,0.1,0.2,-0.008
```

Keep normalized coordinates in [0,1]. Apply a common healthy reference amplitude scale to measured cases. Supply the corresponding physical spans in a local JSON file. Simulation spans may be set separately. Prediction queries can omit `u`.

See the [data contract](../../docs/quickstart.md#data-contract). To create an analytic undamaged fixture in a separate directory, run `python scripts/generate_demo.py --output data/demo` from the repository root.
