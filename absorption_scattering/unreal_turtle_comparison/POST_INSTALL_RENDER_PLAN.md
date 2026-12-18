# Unreal implementation plan for the matched turtle renders

## Objective and scope

Render the existing flat turtle image in Unreal at 5 m and 10 m water depth for Jerlov Types II and III. Compare the results with the corresponding Mitsuba frames using the same saved CVAE outputs. The comparison covers this scene and these water conditions.

## 1. Verify the installation and freeze the inputs

- Locate `UnrealEditor-Cmd.exe` under the installed engine on D:. Record the engine version and test that the staged project at `D:\UnrealTurtle\TurtleOptics` opens with Python scripting and GPU rendering enabled.
- Verify that `matched_water_draws.json` beside the D: project matches the workspace manifest by SHA-256. Read all optical values directly from this file. It stores five draws per type, the latent values and model hashes, the full absorption and total-scattering spectra, and the derived RGB coefficients in inverse metres. The render run requires zero CVAE inference or training.
- Match files by water type, draw ID and depth. Reuse the same saved draw at both depths. This gives 20 Unreal frames with exactly 20 corresponding spectral and 20 corresponding RGB Mitsuba frames already on disk.
- Confirm the turtle image, target size, orientation and square-pixel framing. Keep the original flat target about 0.80 m × 0.506 m, horizontal field of view at 44°, and resolution at 224 × 142. Move the target and camera together to the selected water depth, with a fixed 1 m horizontal camera-to-target distance. Use the flat illuminated water surface at 0 m and hold the illumination and display exposure fixed across all cases.

## 2. Bring up the staged Unreal shader

- Run the staged project through `Run-Unreal.ps1` with the installed engine directory. Start with a calibration and pilot pass before running the full batch. Add a pilot-only switch to the existing driver after engine bring-up so that diagnostics can be rerun quickly. Save the Editor log and check for a real material compile and GPU render-target readback.
- Use the custom Unreal material on a full-frame quad. Each pixel computes a camera ray, intersects the flat turtle target, and samples the existing photo at that point. It calculates light arriving from the surface, transmission from the target to the camera, and single scattering into the view ray. Use the saved RGB absorption and scattering and the same Henyey–Greenstein anisotropy parameter \(g=0.9\) as Mitsuba.
- In each RGB channel, use extinction \(\sigma_t=a+b\) and transmission \(T(L)=\exp(-\sigma_t L)\). The ray equations use metres. The staged shader starts with 12 zenith samples, 24 azimuth samples and 48 steps along the camera ray. Record those settings and export the linear RGB buffers before any display transform.

## 3. Calibrate and check the pilot frames

| Check | Verification |
| --- | --- |
| Direct transmission | Use absorption-only test inputs at 1 m, 5 m and 10 m. Compare the GPU output with \(\exp(-aL)\) in all three channels. |
| Scattering integral | Integrate a unit source over the same path lengths. Compare with \((1-\exp(-\sigma_t L))/\sigma_t\). This checks ray integration and readback. Inspect the phase-function direction and blocked light separately on the pilot. |
| Unattenuated turtle | Set absorption and scattering to zero in both RGB renderers. Check target edges, texture orientation, framing and linear brightness. Correct setup mismatches before interpreting the underwater frames. Use one shared exposure throughout. |
| Four pilot cases | Render draw 0 for each type at both depths. Check that shader output is finite and the expected size. Repeat with finer ray and angular sampling. Check representative Mitsuba RGB frames with another seed if grain could change the comparison. |

The staged analytic tests use a 0.4% maximum relative error threshold. Treat that as a numerical implementation check. The pilot determines whether finer sampling is needed for stable brightness and shell contrast. If calibration fails, resolve the issue and rerun the pilot before generating the final batch.

## 4. Render all 20 cases and assemble the comparison

- Render two types × two depths × five saved draws in Unreal. Save linear RGB buffers and the calibration record under `D:\UnrealTurtle\TurtleOptics\results`. Check every buffer against its expected dimensions and case ID.
- Run `compare.py` to create four panels, one per type and depth. Use the five draws as columns. Each column shows full-spectrum Mitsuba, RGB Mitsuba, and RGB Unreal with a common display transform. Keep the raw linear data for measurements.
- Report mean linear luminance, shell and sand luminance, shell contrast \(C=1-L_\mathrm{shell}/L_\mathrm{sand}\), and the change in these metrics from 5 m to 10 m. Calculate image differences from the linear buffers. Save a per-draw CSV, the unattenuated reference panel, and the four comparison panels in the workspace `results` directory.

## 5. Interpret the differences

- **Unreal RGB versus Mitsuba RGB** uses the same saved RGB water coefficients. After the dry-scene checks, the remaining differences show how the staged Unreal single-scattering implementation compares with Mitsuba's volumetric path tracing for this setup. Use the pilot checks to judge how much could come from sampling or numerical integration.
- **Mitsuba RGB versus Mitsuba spectral** shows what changes when rendering with the RGB approximation in this scene, including reduction of the water spectra, illumination and surface-color treatment. Use the saved water-only transmission checks to quantify the extinction approximation on its own.
- The result should tell us whether Unreal preserves the brightness, shell contrast and changes with depth produced by the saved CVAE draws, and whether any differences matter for this visualization. Mitsuba is the simulation reference. Assessing real-world accuracy would require matched photographs and water measurements.
