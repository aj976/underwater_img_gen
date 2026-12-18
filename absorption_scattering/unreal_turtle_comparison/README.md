# Matched turtle comparison

The experiment uses the flat turtle photo at 5 m and 10 m water depth with the camera 1 m from the target. `results/matched_water_draws.json` freezes five absorption and total-scattering draws for each of Jerlov Types II and III. Compare the same draw at both depths and across all renderers.

- `run_mitsuba.py` renders the full spectra. Metrics and panels are saved under `results`.
- `run_rgb_control.py` keeps the Mitsuba path tracer and uses the same three-channel coefficients and sky RGB as the Unreal shader.
- `unreal/` contains the Unreal project template and its GPU shader. `D:\UnrealTurtle\TurtleOptics` contains the template, the turtle image and the draw manifest. The shader renders the geometry of this flat scene analytically into a linear render target and integrates single scattering. Mitsuba also traces higher-order scattering.
- After installing Unreal Engine on D:, use `D:\UnrealTurtle\TurtleOptics\Run-Unreal.ps1` with the actual installation directory as `-EngineRoot`. The script checks the expected output buffers. The Unreal bridge must be verified in the installed Editor.
- Run `compare.py` after all three sets exist. Check `unattenuated_check.png` for framing and exposure before interpreting the attenuated frames, then inspect `paired_metrics.csv` and the four paired panels.

The engine comparison is pending until the Unreal editor render and calibration complete. The spectral and RGB Mitsuba frames can be examined independently of that installation.

[Post-install rendering and validation plan](POST_INSTALL_RENDER_PLAN.md)
