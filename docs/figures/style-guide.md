# U-PINN figure style

Apply this local guide to the [model architecture](architecture.svg) and [training workflow](workflow.svg).
Both figures describe the public implementation. Geometry and network symbols are schematic.

## Publication palette

The palette follows the publication figure design reference in Engineering Figure Agent.
The repository figures use the light treatment. Standalone dark previews use the alternate column.

| Role | Light | Dark |
| --- | --- | --- |
| Paper | #FFFFFF | #152333 |
| Secondary surface | #F6F8FB | #1C3044 |
| Text | #4D4D4D | #F1F5F9 |
| Supporting text and arrows | #465C70 | #C0D1E4 |
| Method and trainable state | #0F4D92 | #9CCBFF |
| Secondary blue | #3775BA | #84BAF0 |
| Method background | #EDF5FD | #203E60 |
| Borders | #8A9CAD | #8CA1B5 |
| Separators | #CCD7E2 | #496078 |

## Editing

- Use Arial with Helvetica and generic sans-serif fallbacks. All fonts are local.
- Keep the 960 × 600 view box, 40-unit outer margin and 4-unit grid. Reserve the bottom strip for the legend.
- Use 28-unit titles, 16-unit group names and equations, and 12-unit supporting labels. Use bold for hierarchy.
- Keep the SVG title and description paired with the root accessibility attributes. Preserve unique ID prefixes.
- Draw connectors before nodes. Use 8-unit elbows, distinct ports and at least 8 units between connector labels and strokes.
- Label parameter states with filled and open circles to preserve meaning in grayscale.
- Keep optimizer settings, schedules and physical constants in the configuration and method documentation.
