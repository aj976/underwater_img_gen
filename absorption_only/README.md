# Absorption-only workflow

The current turtle comparison uses the fitted sampler for Type II and the saved pilot draws for Type III. [Open the 1–10 m comparison PDF](outputs/turtle_surface_depth/fitted_sampler_comparison/turtle_pilot_vs_fitted_1-10m.pdf).

The `models/` directory holds the checkpoints and fitted sampler parameters. The `outputs/` directory holds the spectra, measurements, and renders. The source photograph and optics data live in the project root and `data/`.

From the `underwater_project` directory in PowerShell, generate any missing original depth renders and then build the fitted comparison using the saved models and spectra.

```powershell
.\.venv\Scripts\python.exe .\absorption_only\render_turtle_metre_series.py
.\.venv\Scripts\python.exe .\absorption_only\render_turtle_fitted_comparison.py
```

The render scripts reuse existing render files when present. [Pilot notes](PILOT_STATUS.md) describe the earlier experiments. The [teacher presentation](turtle_teacher_presentation.html) contains the earlier comparisons.
