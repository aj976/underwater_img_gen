# Stage 5 · Turtle renders with the selected scattering models

[Full comparison PDF with the original 0 m photo and each depth from 1 to 10 m](results/turtle_old_vs_new_0-10m.pdf)

[Two-depth comparison PDF](results/turtle_scattering_comparison.pdf) · [5 m panel](results/comparison_05m.png) · [10 m panel](results/comparison_10m.png)

![5 m comparison](results/comparison_05m.png)

![10 m comparison](results/comparison_10m.png)

Each column uses the same saved absorption curve in the old and new render at both depths. The old rows use the shared fixed scattering curve. The new Type II rows use the frozen Stage 3 scattering decoder on the same fitted latent draws that produced the absorption curves. The new Type III rows use the pilot absorption draws and the arithmetic mean of six development campaign scattering curves. The mean uses linear interpolation within the common donor wavelength range and constant endpoint values beyond it. The render settings match the old series, with diffuse surface light, 1 m camera range, the same phase function and exposure, 512 samples per pixel, and the same render seed.

## Shell contrast

Contrast is one minus the ratio of mean linear shell luminance to mean linear sand luminance. Measurements reuse the Stage 1 regions. Changes are computed per draw before averaging.

| Type | Depth | Old mean | New mean | Mean change | Range of individual changes |
|---|---:|---:|---:|---:|---:|
| II | 5 m | 89.58% | 88.56% | −1.02 pp | −7.65 to +3.45 pp |
| II | 10 m | 89.87% | 88.63% | −1.24 pp | −7.47 to +3.46 pp |
| III | 5 m | 89.45% | 84.90% | −4.55 pp | −4.93 to −3.92 pp |
| III | 10 m | 89.20% | 85.07% | −4.13 pp | −4.78 to −3.64 pp |

Type II learned scattering varied from 0.092 to 0.376 per metre at 550 nm. The largest contrast reduction came from draw 4, which had the strongest scattering at that wavelength. The Type III mean was 0.292 per metre at 550 nm, and all five draws had lower contrast at both depths. Individual renders have Monte Carlo noise, so small differences close to zero should be read cautiously. These panels show what changes when the selected scattering is substituted into the turtle simulation. They do not compare against a real photograph with matched optical conditions.

[Measurements per draw](results/contrast.csv) · [Exact spectra, settings and campaign IDs](results/conditions.json) · [Render script](render_stage5.py)

