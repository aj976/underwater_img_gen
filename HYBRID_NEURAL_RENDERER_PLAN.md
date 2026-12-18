# Hybrid neural renderer implementation plan

Status — proposed work, December 17, 2026. This document defines the experiment and implementation sequence.

The first milestone is a 16-case Mitsuba verification pilot. The pilot establishes whether the reference labels, spectral representation and cost justify scaling to the provisional dataset.

## Objective

Train our own deterministic neural renderer to map a clean target texture, CVAE-generated water properties, geometry and lighting to underwater radiance. At generation time, a neural network and differentiable tensor calculations produce the image. Mitsuba provides training references and independent evaluation.

The first experiment uses homogeneous water, a flat diffuse target, a fixed camera family, a flat illuminated surface, and elastic scattering. Start with Jerlov II and III and their existing saved CVAE draws. Retain Jerlov labels as dataset metadata and sample continuous variation within the classes. The renderer consumes the actual optical coefficients. Its validity for additional Jerlov classes must be measured after expanding training coverage.

## Input contract

Use metres, inverse metres and linear radiance consistently.

| Input | Shape | Meaning |
| --- | --- | --- |
| Target spectral reflectance | B × 26 × H × W | Derived from the clean texture using a fixed documented spectral convention, or supplied directly for calibration targets |
| Absorption and total scattering | B × 26 × 2 | Physical coefficients evaluated on the same 26-band grid. The saved absorption has 26 knots and the saved scattering has 279 samples. Preserve both native grids in the manifest. |
| Anisotropy | B × 1 | Henyey–Greenstein g |
| Target mask and geometry | B × Cg × H × W | Camera-ray range, target depth below surface, normal and viewing-direction components |
| Boundary light spectrum | B × 26 × M | Intensities for M supported angular lighting patterns |

Start at 224 × 142 pixels. Use actual ray lengths and depths across the target. Rays outside the target receive their actual water-boundary conditions. The photograph is a diffuse texture under this scene convention. A natural RGB photograph already contains illumination, so physical reflectance fidelity requires known spectral targets or additional measurements.

Preserve the CVAE and its selected Type II/III samplers as upstream components. Verify the provenance of total scattering before rendering. NOMAD bbr is measured backscattering and requires an explicitly supported conversion or model to supply total scattering.

## Network and physics

Use one wavelength-shared, three-scale U-Net with initial widths 32, 64 and 128, a global pooled feature, and two nonnegative output heads. Feed per-band reflectance and geometry maps to the network. Condition features with a small FiLM MLP using scaled absorption, scattering, albedo, g, and scalar optical thicknesses. Supply spatial optical-depth maps explicitly. Training on subsets of bands per update reduces memory cost.

The outputs are indirect irradiance at the target E_ind and effective path-averaged in-scattered radiance J_bar, each B × 26 × H × W after evaluating all bands. Spatial context lets the network learn adjacency effects such as bright sand contributing light near a dark shell.

Compute sigma_t = a + b and T(z) = exp(-sigma_t z) directly. Calculate direct target irradiance E_dir with differentiable angular quadrature and visibility for the supported geometry. Compose the prediction as

L_hat = T(z) rho/pi [E_dir + E_ind_hat] + q J_bar_hat,

where q = b/(a+b) [1-exp(-(a+b)z)]. Evaluate q with a numerically stable continuous zero-extinction limit. For a homogeneous medium this factor leaves a transmittance-weighted average of the angular in-scattering source for the network to learn. Constrain indirect water illumination to vanish at b = 0 for this single-target, black-boundary scene.

Apply the target term only where a camera ray hits the target. On a miss, integrate to the first scene boundary and add its unscattered radiance multiplied by transmission when that boundary emits light. Keep a camera-ray endpoint map and target mask as separate inputs. Align the teacher and student pixel footprints, including target silhouettes and texture sampling.

Integrate spectral radiance with a fixed declared sensor response to obtain RGB. Use a common display conversion for presentation. For known lighting patterns, train responses to unit lights and combine them linearly with requested light intensities. Add a direct-output FiLM U-Net of comparable capacity as the main learned baseline.

## Mitsuba data generation

### Teacher verification

Reproduce the four saved turtle pilots for regression checks. For the 16-case reference pilot, use four optical and geometry settings crossed with white, black, sharp-edge and natural textures. Include clear and optically thick cases, the Type III 10 m setup, and at least one different camera range or g. Run separate analytic checks for absorption-only transmission, zero and doubled illumination, and unattenuated target appearance. The existing scene builder fixes the center range at 1 m, g at 0.9 and maximum path depth at 8. Expose those settings in the teacher and check convergence over independent seeds, samples per pixel and path depth before choosing production settings.

Start the pilot at three representative wavelengths and keep the renderer interface compatible with 26 channels. Prefer monochromatic references at the selected knots for the first calibration. If using Mitsuba spectral film, record every response function and treat each result as a response-weighted band measurement. Verify it with a known-radiance emitter and against selected monochromatic runs before converting bands to RGB. Measure the error from reducing the 279-point scattering curve to 26 knots on a few matched renders. [Mitsuba spectral film documentation](https://mitsuba.readthedocs.io/en/v3.7.0/src/generated/plugins_films.html#spectral-film-specfilm)

### Records to save

For every case save the source image ID, water source and draw ID, spectra and valid-band masks, Jerlov metadata, geometry, lighting, camera, wavelength responses, seed, spp, path-depth cap, renderer version and file hashes. Save floating-point linear outputs.

Save final spectral radiance, sensor RGB, E_dir, E_ind and camera-path radiance V. Record uncertainty from independent seeds on high-quality anchors. Compute target irradiance using probes or instrumented light-path accumulation. Classify camera contributions so directly transmitted target radiance includes illumination scattered before hitting the target, while V contains light scattered between the target contribution and camera. Confirm that the components sum to the beauty render.

Instrument and validate this decomposition before claiming meaningful intermediate supervision. If component collection is unavailable, restrict the interim model claim to final-image prediction because two hidden heads can trade off against one another.

Prototype path labels on one textured case. Sum camera contributions with at least one water scatter before the first target hit or boundary exit into V. Put unscattered first-hit target contributions in a separate channel and keep directly visible boundary emission explicit. For irradiance labels, use target-surface probes or equivalent scoring that estimates incident irradiance independently of reflectance. Dividing by near-zero target reflectance makes irradiance unstable. A black-target rerender is a useful control, but it changes the light field by removing reflected light that could scatter into the view.

If labels prove too costly for broad coverage, keep verified component labels on a smaller anchor set and use a single learned radiance residual above the analytic direct term for the first supervised comparison. Promote the two-head model when the component labels are available and independently verified.

### Initial coverage and budget

After the 16-case gate, expand toward 256 training configurations, each paired with four textures, for up to 1,024 scene-water cases. Generate separate validation and test configurations and disjoint image sources before rendering variants. Include white, black, color-chart, checkerboard and sharp-edge targets alongside natural textures.

Provisional training ranges are 1–10 m depth, 0.5–2 m central camera range and g from 0.7 to 0.95. These are experimental design choices, to be revised after checking optical thickness and teacher convergence. Reserve selected combinations within those ranges for interpolation tests. Use depths of 12–15 m, camera ranges of 2.5–3 m and g around 0.97 as separately reported extrapolation tests.

Mix measured and CVAE spectra with controlled perturbations of spectral amplitude and shape. Use scrambled Sobol sampling of these lower-dimensional controls and geometry. Preserve realistic cross-wavelength correlations. Include equal-extinction/different-albedo pairs and spectra with similar RGB averages.

Start broad references at 32–64 spp and allocate 512–2,048 spp or more to 32–64 independent calibration and evaluation anchors. Use measured noise to revise budgets. Measure seconds per case, band and component pass to estimate the full batch cost. Treat the already inspected turtle pilots as regression examples. Use additional unseen natural textures for the locked test set.

When evaluating generalization from measured optics, split cruises before selecting samples or fitting a CVAE sampler. Existing CVAE draws support renderer experiments but cannot establish unseen-cruise generalization if their generator was fitted using those cruises.

## Training sequence and losses

1. Implement and verify the differentiable direct calculation and spectral sensor conversion.
2. Train the matched-capacity direct-output FiLM baseline.
3. Train the two-head hybrid on identical pairs and splits.
4. Run ablations removing intermediate supervision and spatial context, and compare with the baseline and existing analytical renderer.

Use squared error on linear radiance for unbiased noisy teacher targets. Add intermediate irradiance and V losses where recorded. Supervise V = q J_bar directly when q is small, avoiding unstable division to obtain a J_bar label. Add log-radiance loss on converged anchors with a declared noise floor. Normalize terms using training statistics and select weights on validation data.

Enforce nonnegativity by output parameterization and validate optical input bounds. Test the exact zero-scattering and light-scaling limits. Use spectral finite-difference losses against reference differences rather than forcing every spectrum smooth. Never enforce monotonic darkening of total pixels with range; in-scattered light can brighten dark targets.

The image-level heads support transport-integral constraints. A local RTE residual requires an additional directional radiance field queryable at interior positions and directions, with angular quadrature and boundary supervision. Consider that extension after the supervised surrogate is validated.

For later inverse use, compare surrogate derivatives against teacher finite differences at several perturbation sizes with shared random seeds. Evaluate absorption, scattering, depth, range and lighting separately before fitting several parameters together.

## Evaluation and acceptance

Freeze a test set spanning new textures, new water samples, unseen parameter combinations, and explicit extrapolation. Report these categories separately. Keep all variants of each parent scene and measured campaign in their assigned split.

| Metric | Purpose |
| --- | --- |
| Linear RGB and per-band MAE/RMSE | Pixel and radiometric accuracy |
| PSNR and SSIM | Image fidelity with fixed, declared data ranges |
| Spectral angle on sufficiently bright pixels | Spectral-shape accuracy |
| Relative mean luminance error | Overall brightness agreement |
| Shell-to-sand contrast error | Continuity with our turtle evaluation |
| Edge-spread width | Spatial blur and adjacency accuracy |
| E_ind and V error | Physical meaning of intermediate outputs |
| Direct-transmission and light-scaling error | Physical-limit checks |
| Parameter derivative error | Suitability for inverse tasks |
| Forward/backward time and peak memory | Practical speed and training cost |

Report medians, 95th percentiles, worst cases, and error against optical thickness and albedo. Compare reference renders with independent references to quantify Monte Carlo noise. Choose thresholds after this noise study and before inspecting the locked test set. Record an absolute error alongside relative luminance error near darkness. Predeclare mean linear RGB MAE and edge-spread error as primary final-image measures, with intermediate error and runtime as additional acceptance checks. Evaluate the baseline and hybrid on identical inputs and matched output bands.

The hybrid earns selection if it improves held-out errors over the comparable FiLM baseline, reproduces intermediate quantities and limiting cases, and offers a measured speed benefit at matched resolution and output bands. Claims of reliable extrapolation apply only to the tested range.

After forward and derivative validation, compare DepthCue training using equal synthetic dataset sizes and equal data-generation budgets. Use full-reference restoration metrics where targets exist and complete independent real test sets. Use FID as a secondary distribution metric on sufficiently large image sets.

## Proposed storage

Use underwater_project/hybrid_neural_renderer for future implementation. Organize manifests, teacher data, splits, model configurations, checkpoints, validation results and demonstration images in named subdirectories. Track renderer settings and hashes so every output can be reproduced from a saved water draw. Reference existing checkpoints and pilot outputs through their manifests.

## Stage gates

The first gate is a verified reference pilot with a noise budget and a decision on component-label feasibility. The second is a trained baseline. The third is measured improvement from the hybrid on held-out images and water conditions, including new textures in Type III at 10 m. The fourth is verified derivative quality. The fifth is downstream restoration evaluation. Expand to depth-varying media, general geometry or a directional neural operator after identifying the limitations of the first domain.
