# Underwater image generation — project handover

## 1. Project & chat context

**Workspace:** C:\Users\Lenovo\Documents\ChatGPT\research, called **R** below. **P** is R\underwater_project. Paths beginning with a directory such as data/ or absorption_only/ inside the P inventory are relative to P. On another machine, remap R, the Unreal working copy, and files in Downloads before running anything.

**Goal.** Extend RSUIGM's one prescribed optical condition per Jerlov class to many physically plausible conditions **within the same ten Jerlov classes**. The project does not introduce new classes. The current learning and rendering experiments use II and III. A conditional variational autoencoder (CVAE) supplies wavelength-dependent absorption a(λ), with separate, joint, and source-aware experiments for total scattering b(λ). The original turtle work renders the resulting water with Mitsuba. Unreal is an additional evaluated renderer and a planned second training teacher. The next phase trains our own fast, differentiable physics-guided renderer to take a clean scene, optics, geometry and lights and output underwater radiance.

**Optics and baseline.** Here c(λ) = a(λ) + b(λ) is beam extinction (β in the RSUIGM notation). Kd is diffuse downwelling attenuation and depends on water and the light field. RSUIGM's direct term contains exp[−Kd(λ)d − c(λ)z]; its veil term contains 1 − exp[−c(λ)z]. The Fig. 6(d) patch recreation used our own scripts and the published formulation. Depth d is depth below the surface; z is camera-to-target distance. In the later turtle series d varies from 1 to 10 m and the central z stays at 1 m. The 0 m panel is the original photograph. The early moving-lamp experiment is a separate lighting setup and its labels cannot be interpreted as actual water depth.

**What was completed.**

1. Curated, combined, screened for overlap, and masked NOMAD and Williamson & Hollins optics. Verified the later export against the original NOMAD workbooks/text and source optics. Kept both the original assigned-scattering export and the later original-bbr export.
2. Recreated RSUIGM-style Type II/III white patches using absorption, Kd and scattering. The earlier unified table supplied NOMAD renderer anchors from Solonenko–Mobley and W&H campaign scattering. The pooled output chose a representative *whole* trajectory per type from the combined source pool. The 1,300 rows are depth/record patch combinations from 65 trajectories, not 1,300 independent optics records. Figure comparisons and range outputs are in R\white_patch_experiment\rsuigm.
3. Trained and evaluated absorption CVAEs on grouped cruises. Compared measured-spectrum reconstruction, hidden-band recovery, and free generation separately. For turtle synthesis, kept five Type II fitted draws and five Type III pilot draws. Each draw is a single coherent water spectrum reused across depths.
4. Completed scattering stages 1–8, including fixed/campaign baselines, a frozen-absorption decoder, joint training, weak modeled NOMAD supervision, original bbr pooling, and source-aware alternatives. Stage 5 actual renders use Type II fitted absorption + Stage 3 learned total scattering and Type III pilot absorption + W&H development type-mean total scattering. Later experimental scores do not change those saved images.
5. Completed the four draw-0 Unreal RGB pilots at 5/10 m and the four multiple-scattering updates, with spectral Mitsuba and RGB Mitsuba controls. Verified a separate spectral comparison workflow and saved turtle, sea stars, and amphora panels. The RGB pilot multiple-scattering launcher explicitly restricts that mode to the four pilots. A full 20-case multiple-scattering run through that launcher is not a completed artifact.

**Current state.** The latest hybrid plan is P\HYBRID_NEURAL_RENDERER_PLAN.md. It includes paired Unreal/Mitsuba supervision and patch-based CIEDE2000 (ΔE₀₀). There is no P\hybrid_neural_renderer implementation directory, paired training corpus, or hybrid checkpoint in the inspected workspace. No process was launched as part of this handover. Any process running outside this handover is [NEEDS VERIFICATION]. The practical next dependency is a shared scene/color contract and verified Mitsuba spectral/component labels. Applying the solution to all ten classes, arbitrary lighting/geometry, or real water beyond tested conditions remains open.

### How the CVAE and scattering decisions evolved

The initial absorption network reads the 26 normalized log absorption values, their 26 masks, and a two-value II/III one-hot class condition. A fully connected encoder produces latent mean and log variance. Training samples via u = μ + exp(0.5·logvar)ε. The decoder reads u and the same class condition, predicts log-spectrum values, and the inverse scaling and exponential produce positive absorption. The objective uses masked reconstruction plus weighted Gaussian KL divergence. For synthesis, the encoder is unnecessary: draw a latent and pass it with the type to the decoder. The turtle pixels are a separate renderer input. Reconstruction quality does not determine the quality of random draws.

NOMAD's fitted bb and original bbr both describe backscattering, with bbr denoting the original coefficient in this archive. W&H campaign b is total scattering and may be computed from c − a. NOMAD supplied no usable corresponding beam extinction in this workflow, so station-specific total b cannot be recovered by subtraction. Omitting forward blur in an image model does not make physical b equal to bbr. The project nevertheless tested a shared experimental s column using exact original NOMAD bbr for native NOMAD bands and W&H total b for W&H rows, with source and quantity preserved. Never pass an unconverted NOMAD bbr prediction to the physical renderer as calibrated total b.

Naively pooling these quantities mixed very different magnitudes, producing poorly calibrated draws. Stage 6 bounded outputs through development-donor 5th–95th percentile bounds on the fitted log power-law coefficients, including magnitude at 550 nm and spectral slope. Separate source decoders gave each quantity its own donor support. Stage 7 instead used the source as a condition in a shared CVAE. Stage 8 also conditioned on source but froze the absorption model and updated only the scattering decoder. Bounding reduces extreme draws. The separate targets and benchmark results determine whether those draws are credible for a given source.

| W&H held-out random-draw method | II joint energy ↓ | III joint energy ↓ |
| --- | ---: | ---: |
| Existing absorption + shared fixed scattering | 0.39773 | 0.31438 |
| Existing absorption + W&H development type mean | 0.39329 | 0.08995 |
| Resampled measured campaign pairs | 0.34978 | 0.17564 |
| Stage 3 frozen absorption + W&H scattering decoder | 0.32898 | 0.16159 |
| Stage 4 fine-tuned model with absorption-only encoder | 0.34473 | 0.15910 |
| Stage 4b CVAE absorbing both a and b as encoder inputs where available | 0.35335 | 0.12203 |
| Stage 4c two inputs + 1% assigned NOMAD loss | 0.35988 | 0.11664 |
| Stage 4c two inputs + 5% assigned NOMAD loss | 0.37432 | 0.10792 |
| Stage 6 original-bbr pooling, both inputs, bounded | 0.35011 | 0.35822 |
| Stage 6 source-specific frozen decoders, bounded | 0.33122 | 0.09638 |
| Stage 7 shared source-conditioned CVAE, without/with NOMAD bbr supervision | 0.35994 / 0.35770 | 0.08832 / 0.08538 |
| Stage 8 frozen absorption, source-conditioned decoder, W&H / both | 0.32326 / 0.32450 | 0.10569 / 0.11904 |

These are joint energy scores on normalized paired spectra. They are separate from physical MAE, scattering-only energy, and NOMAD's normalized benchmark. Stage 3 Type II conditional scattering MAE was 0.00762 m⁻¹ on rb-01-02 versus 0.05971 for type mean. On Type III cruises pb102 and pb117 the type mean scored 0.02420/0.01434 m⁻¹, against 0.04744/0.03051 for Stage 3. Stage 7 with bbr is the lowest listed Type III W&H joint score and was an exploratory candidate, not the saved Stage 5 render setting. It beat the type mean on pb102 and trailed it on pb117. Stage 8 W&H-only is the lowest listed Type II joint score. Including NOMAD in Stage 8 reduced II scattering-only energy from 0.04003 to 0.03792 m⁻¹ while increasing II joint energy. Type II has only one W&H test cruise and III has two. Those cruises were repeatedly inspected. Freeze new independent tests before promoting a candidate.

The W&H benchmark has two test campaigns per type. Stage 4b/4c used 10 II and 5 III training campaign pairs. Stage 4c additionally used 83 II and 57 III NOMAD rows with 1% or 5% loss relative to the campaign scattering loss. Stage 7 added 10 II and 16 III native NOMAD bbr training rows to its matched control. Stage 8 used 16 W&H development campaigns, with 33 additional NOMAD records in the combined run. These stage-specific counts differ from dataset availability.

### Verified absorption scores

| Task | Result | File under P/absorption_only/outputs |
| --- | --- | --- |
| Pilot observed-band test reconstruction, best epoch 157 | 0.05314371 normalized log MSE (unitless). Type-mean baseline 0.47433797 | absorption_cvae_pilot_metrics.json |
| Lower-MAE checkpoint test reconstruction | MAE 0.00309811 m⁻¹, RMSE 0.00737168 m⁻¹ | absorption_sampler_evaluation.json |
| Five-model reconstruction ensemble | Test MAE 0.00191245 m⁻¹, RMSE 0.00553094 m⁻¹. Validation MAE 0.00152044 m⁻¹ | absorption_cvae_reconstruction_followup.json |
| Hidden-band test, observed bands supplied, validation-selected ridge_0.1 | On 765 held-out values, MAE 0.000605205 m⁻¹, RMSE 0.00113312 m⁻¹, 84.05% below 0.001 m⁻¹. Uncorrected CVAE MAE 0.00319221 m⁻¹ | absorption_hidden_band_correction.json |
| Free draws | Type II uses fitted_within_1_shrink_0.5 with the frozen lower-MAE decoder. Type III retains the pilot draws. Read per-type validation/test energy score, band CRPS, median MAE and interval coverage from the file | absorption_sampler_evaluation.json |

The hidden-band correction uses available measurements of the same spectrum. It does not transfer that MAE to free generated draws. The ensemble and correction are reconstruction experiments. Keep the selected render draws frozen for controlled comparisons.

### Verified rendering results

Stage 5 old rows used shared fixed scattering. New Type II applied the Stage 3 decoder on the identical latent draw used by fitted absorption. New Type III applied the arithmetic mean of six development W&H scattering spectra to the identical pilot absorption curve. Mean shell-to-sand contrast at 5/10 m went from 89.58/89.87% to 88.56/88.63% for II, and from 89.45/89.20% to 84.90/85.07% for III. Compare individual draws in stage_05_turtle/results/contrast.csv. This is a controlled sensitivity comparison, not a real-photo accuracy result.

Unreal's original custom shader integrated single scattering for a flat target. The update samples water paths across repeated scattering events using the same prescribed coefficients, HG directionality, and a finite bounce cap. The shader loops over 128 paths per batch and bounce indices 0–7. The Editor bridge combines batches to 2,048 paths per pixel per channel for these four pilots. The shader uses three-channel water coefficients and lighting in the RGB pilot. Mitsuba RGB holds that representation fixed for the closest comparison, while Mitsuba spectral is a separate control.

| Type, depth, draw 0 | Linear RGB MAE old → updated vs Mitsuba RGB | Mean luminance error old → updated | Absolute shell contrast error old → updated (pp) |
| --- | ---: | ---: | ---: |
| II, 5 m | 0.096792 → 0.016778 | −72.67% → −0.66% | 1.160 → 0.620 |
| II, 10 m | 0.055713 → 0.013811 | −88.10% → −0.86% | 1.126 → 0.752 |
| III, 5 m | 0.060854 → 0.009467 | −94.10% → −0.48% | 3.160 → 0.075 |
| III, 10 m | 0.015088 → 0.005233 | −98.83% → −0.34% | 2.687 → 0.086 |

For III at 10 m, mean linear luminance was 0.00026355 original Unreal, 0.02250702 updated Unreal, 0.02258396 Mitsuba RGB, and 0.02766894 Mitsuba spectral. The multiple-scattering change closed the RGB pilot's brightness deficit. The comparison held the CVAE draw fixed and therefore isolates a rendering change, not a CVAE accuracy gain. Source: unreal_turtle_comparison/results/pilot_multiple/{image_metrics.csv,brightness.csv}.

## 2. Codebase navigation & architecture

### Directory map

| Path | Role |
| --- | --- |
| R\curate_nomad.py | Parse original text, reconcile the versions, filter station records and score Kd against Jerlov references. |
| R\combine_optics.py | Merge NOMAD and W&H, link cruises, exclude possible overlaps and export audits. |
| R\augment_scattering.py | Build the legacy modeled/campaign RGB scattering anchors. |
| R\prepare_masked_optics.py | Export absorption masks and example_N4199.json. |
| R\datasets\combined_optics\prepare_unified_masked.js | Build the original 776-row multi-family masked table. |
| R\white_patch_experiment\render_patches.py, render_rsuigm.py | Early patch simulation and RSUIGM-style reconstruction. |
| R\white_patch_experiment\rsuigm\compare_all_samples.py, render_with_solonenko.py | Fig. 6(d) sample-range checks and scattering-augmented patches. |
| R\white_patch_experiment\rsuigm\render_from_unified_masked.js, render_pooled_comparison.js, render_pooled_comparison.py | Masked patch generation and pooled trajectory comparison. |
| P\README.md, INITIAL_PLAN.md, HYBRID_NEURAL_RENDERER_PLAN.md | Original project orientation, first CVAE plan and current renderer plan. Some historical README status text predates actual runs. |
| P\data\make_initial_split.js, initial_cvae_split.csv, initial_cvae_split_summary.json | Rebuild and inspect the grouped II/III split. |
| P\absorption_only\train_absorption_cvae.py | Masked pilot train/evaluate/draw export. |
| P\absorption_only\compare_absorption_cvae_errors.py, try_lower_reconstruction_error.py | Reconstruction improvements and ensemble evaluation. |
| P\absorption_only\fit_absorption_samplers.py, compare_hidden_band_corrections.py | Free latent sampling and separate masked-band tests. |
| P\absorption_only\render_turtle_pilot.py, compare_turtle_sampling.py, compare_turtle_absorption.py | Early previews, grain/light sampling and fixed-vs-CVAE comparisons. |
| P\absorption_only\compare_turtle_rsuigm.py, compare_matched_haze.py | RSUIGM equation comparison and optical/lighting controls. |
| P\absorption_only\compare_turtle_full_spectrum.py, compare_turtle_water_depth.py | Spectral scene builder and actual water-depth comparison. |
| P\absorption_only\render_turtle_metre_series.py, render_turtle_fitted_comparison.py | Metre series and old/new sampler presentation outputs. |
| P\absorption_only\compare_tank_chart.py | Exploratory fixed/CVAE comparison with TankImage-I reference chart photos. |
| P\absorption_scattering\build_nomad_bb_dataset.py, audit_nomad_bb_dataset.py | Original-bbr export and value/mask verification. |
| P\absorption_scattering\IMPLEMENTATION_PLAN.md, NOMAD_BACKSCATTER_DATASET_PLAN.md | Scattering experiment rationale and design. |
| P\absorption_scattering\stage_01_scattering\render.py | Fixed, type-reference and low/mid/high campaign scattering sensitivity. |
| P\absorption_scattering\stage_02_baselines\evaluate.py | Fixed, type mean and campaign resampling benchmark; builds paired_campaign_manifest.json. |
| P\absorption_scattering\stage_03_frozen_decoder\train.py | Train W&H scattering decoder with absorption frozen. |
| P\absorption_scattering\stage_04_joint_generation\train_joint.py | Fine-tune and compare the absorption-only encoder variant. |
| P\absorption_scattering\stage_04b_two_input_cvae\train.py | True two-input masked encoder. |
| P\absorption_scattering\stage_04c_nomad_weak_scattering\evaluate_weak.py | Two-input experiments with 1%/5% assigned NOMAD targets. |
| P\absorption_scattering\stage_05_turtle\render_stage5.py, render_metre_comparison.py | Save two-depth and 0–10 m comparisons using the selected Stage 3/type-mean pipeline. |
| P\absorption_scattering\stage_06_verified_bbr\train_verified.py | Pooling, bounding and separate source decoders using verified bbr. |
| P\absorption_scattering\stage_07_shared_source_cvae\train_shared.py | Train shared source-conditioned CVAE with/without bbr loss. |
| P\absorption_scattering\stage_08_frozen_source_decoder\train_decoder.py | Train source-conditioned scattering decoder while checking unchanged absorption weights. |
| P\absorption_scattering\unreal_turtle_comparison\run_mitsuba.py, run_rgb_control.py | Freeze the matching draw manifest, render spectral and RGB Mitsuba controls. |
| Same directory: compare.py, diagnose_pilot_scattering.py, compare_multiple_pilot.py | Original comparisons, Type III 10 m diagnostic, and original/updated Unreal metrics. |
| Same directory: unreal\TurtleOptics.uproject, Run-Unreal.ps1, render_in_editor.py, turtle_optics.hlsl | Unreal editor project, launcher, image export, and custom volume shader. Execution was staged at D:\UnrealTurtle\TurtleOptics. |
| Same directory: spectral_subjects\render.py, render_unreal.py, editor\SpectralSubjects.uproject, editor\transport.hlsl, output\ | Spectral three-subject comparison. Uses 30 midpoint wavelengths on 405–683 nm, 1,024 Unreal paths per wavelength per pixel and Mitsuba cuda_ad_spectral at 1,024 spp. Python integrates spectra using CIE 1931 matching functions. |
| P\build_mitsuba_explanation_pdf.py, outputs\Mitsuba_underwater_rendering_explained.pdf | Generates and stores the explanatory PDF. |

Each scattering stage has a README and results directory. For batch payloads, use the parent manifest and the exact output naming in the producer. To list all files, including individual images and arrays, run the following from R.

~~~powershell
rg --files datasets white_patch_experiment underwater_project -g '!**/.venv/**' -g '!**/__pycache__/**' -g '!**/Intermediate/**' -g '!**/DerivedDataCache/**'
~~~

### Execution and commands

Raw optics → curated NOMAD → merged station/campaign table → legacy or original-bbr masked view → cruise split → masked absorption CVAE and sampler → optional scattering model → saved optics/draw manifest → flat diffuse turtle and volume → Mitsuba/Unreal render → linear metrics and display/PDF panels. The legacy masking branch is the source of the saved absorption split. Use the verified bbr export only for the stages designed for it. Stage 5 and the Unreal comparison rely on earlier candidates for reproducibility.

**Windows environment confirmed from local metadata.** P\.venv uses Python 3.11.9 with installed metadata for torch 2.15.0+cpu, Mitsuba 3.9.1 and Dr.Jit 1.5.0. UnrealEditor-Cmd.exe exists under D:\epic games\UE_5.9\Engine\Binaries\Win64. The .venv points at a Microsoft Store Python installation. It may fail under a restrictive shell or on a new machine. Recreate the environment with accessible Python if needed. Availability of the CUDA variant/driver should be checked before running the separate spectral-subject path. No universal GPU or VRAM requirement has been measured for the unbuilt hybrid. Node is needed for the JS exporters. The workspace root was not recognized as a Git repository by git status.

**Preprocessing from R.** These commands rebuild derived tables. Back up existing results if retaining the original run is important. Project copies under P\data\combined_optics are separate from R\datasets\combined_optics. Refresh the project copies deliberately and compare with P\data\combined_optics\SHA256.csv and downstream run manifests before refitting.

~~~powershell
Set-Location 'C:\Users\Lenovo\Documents\ChatGPT\research'
$opticsPython = '.\underwater_project\.venv\Scripts\python.exe'
& $opticsPython .\curate_nomad.py
& $opticsPython .\combine_optics.py
& $opticsPython .\augment_scattering.py
& $opticsPython .\prepare_masked_optics.py
node .\datasets\combined_optics\prepare_unified_masked.js
node .\white_patch_experiment\rsuigm\render_from_unified_masked.js
node .\white_patch_experiment\rsuigm\render_pooled_comparison.js
~~~

**Train and render from P.** These are source entry points reconstructed from the current scripts and README files. The handover did not rerun them. Existing outputs can be read without running these commands. Render scripts can reuse cached files, so isolate outputs when changing scene settings.

~~~powershell
Set-Location 'C:\Users\Lenovo\Documents\ChatGPT\research\underwater_project'
$opticsPython = '.\.venv\Scripts\python.exe'
node .\data\make_initial_split.js
& $opticsPython .\absorption_scattering\build_nomad_bb_dataset.py
& $opticsPython .\absorption_scattering\audit_nomad_bb_dataset.py
& $opticsPython .\absorption_only\train_absorption_cvae.py
& $opticsPython .\absorption_only\compare_absorption_cvae_errors.py
& $opticsPython .\absorption_only\try_lower_reconstruction_error.py
& $opticsPython .\absorption_only\fit_absorption_samplers.py
& $opticsPython .\absorption_only\compare_hidden_band_corrections.py
& $opticsPython .\absorption_only\render_turtle_metre_series.py
& $opticsPython .\absorption_only\render_turtle_fitted_comparison.py
& $opticsPython .\absorption_scattering\stage_01_scattering\render.py
& $opticsPython .\absorption_scattering\stage_02_baselines\evaluate.py
& $opticsPython .\absorption_scattering\stage_03_frozen_decoder\train.py
& $opticsPython .\absorption_scattering\stage_04_joint_generation\train_joint.py
& $opticsPython .\absorption_scattering\stage_04b_two_input_cvae\train.py
& $opticsPython .\absorption_scattering\stage_04c_nomad_weak_scattering\evaluate_weak.py
& $opticsPython .\absorption_scattering\stage_05_turtle\render_stage5.py
& $opticsPython .\absorption_scattering\stage_05_turtle\render_metre_comparison.py
& $opticsPython .\absorption_scattering\stage_06_verified_bbr\train_verified.py
& $opticsPython .\absorption_scattering\stage_07_shared_source_cvae\train_shared.py
& $opticsPython .\absorption_scattering\stage_08_frozen_source_decoder\train_decoder.py
~~~

**Matched engine comparisons from P.** The D: project copy and its local input image/manifest must match the workspace template and saved case IDs. The --export-only flag writes the matched manifest without running spectral rendering. The compare_multiple_pilot script reads both D: pilot folders and the existing Mitsuba reference arrays.

~~~powershell
$opticsPython = '.\.venv\Scripts\python.exe'
$paired = '.\absorption_scattering\unreal_turtle_comparison'
& $opticsPython "$paired\run_mitsuba.py" --export-only
& $opticsPython "$paired\run_mitsuba.py"
& $opticsPython "$paired\run_rgb_control.py"
& 'D:\UnrealTurtle\TurtleOptics\Run-Unreal.ps1' -EngineRoot 'D:\epic games\UE_5.9' -Pilot
& 'D:\UnrealTurtle\TurtleOptics\Run-Unreal.ps1' -EngineRoot 'D:\epic games\UE_5.9' -Pilot -MultipleScattering
& $opticsPython "$paired\compare.py" --pilot --unreal-results 'D:\UnrealTurtle\TurtleOptics\pilot_results'
& $opticsPython "$paired\compare_multiple_pilot.py"
~~~

**Separate spectral comparison from P.** Prepare wavelength textures and the editor scene, render with the custom Unreal spectral shader and the Mitsuba CUDA variant, and assemble the existing presentation format.

~~~powershell
$opticsPython = '.\.venv\Scripts\python.exe'
$spectralComparison = (Resolve-Path '.\absorption_scattering\unreal_turtle_comparison\spectral_subjects').Path
& $opticsPython "$spectralComparison\render.py" prepare
& 'D:\epic games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe' "$spectralComparison\editor\SpectralSubjects.uproject" "-ExecutePythonScript=$spectralComparison\render_unreal.py" -AllowCommandletRendering -D3D11 -Unattended
& $opticsPython "$spectralComparison\render.py" mitsuba
& $opticsPython "$spectralComparison\render.py" panel
~~~

**Gotchas.** a, b, and Kd use m⁻¹. Wavelength suffixes are in nm. Preserve native knot arrays, source provenance and target masks. An input mask controls which values the encoder sees, and a supervision mask controls which values contribute to the loss. Zeros with mask 0 are placeholders. Apply spectral interpolation only using valid knots. Existing scattering renders use endpoint holds where necessary. Evaluate the error of such holds and of reducing the 279-sample scattering grid to 26 bands. The ordinary turtle Mitsuba spectral path uses scalar_spectral, volpath, max_depth=8, 224×142 and 512 spp. Parameters belong to that path, and earlier noise or other render studies use different settings. HG g=0.9 is a prescribed phase assumption and does not come from the CVAE. Avoid comparing display PNG values as linear radiance. Natural RGB photos are mapped to diffuse reflectance under an assumption and lack true per-wavelength reflectance and 3D geometry.

## 3. All files, models, and datasets

| Dataset and exact location | Schema, count and purpose |
| --- | --- |
| R\datasets\nomad\nomad_seawifs_v1.3_2005262.txt and nomad_seabass_v2.a_2008200.txt, plus same-named .xlsx files | v1.3 has 292 rows and 169 fields, all station IDs also in v2.a. v2.a has 4,459 rows and 217 fields, reducing to 4,420 IDs after exact repeat removal. Includes a, Kd, fitted bb, original bbr, cruise metadata and ap/ad/ag. [NASA NOMAD](https://seabass.gsfc.nasa.gov/wiki/NOMAD). |
| R\datasets\nomad_curated\nomad_curated_samples.csv, .xlsx, .json and nomad_audit.json | Require ≥5 positive a bands (1,127 stations), ≥3 positive Kd bands spanning ≥100 nm (725 joint pass), then Jerlov Kd MAPE ≤25% (651 retained). Strict match requires ≤20%, runner-up ≥5 percentage points farther and stable class on dropping any single Kd band (488 strict). These are project screening rules. a and fitted bb span 405–683 nm, original bbr 420–870 nm. 86 curated stations contain backscattering. |
| R\datasets\williamson_hollins_2022\ip_jerlov.csv, op_STEP_5_a.csv, op_STEP_5_b.csv, op_STEP_5_k.csv, op_STEP_6_a.csv, op_STEP_6_b.csv, op_STEP_7_kab.csv, 20221121-Dstl_MIOP_code_v3.py, README.txt | Campaign optics and ten-class Kd reference. Step 5 drives the merge. 204 campaign IDs accounted for, 125 retained with comparable screening. Native bands are in CSV headers and masked metadata. [W&H archive](https://doi.org/10.6084/m9.figshare.20290782). |
| R\datasets\combined_optics\samples.csv, strict_with_cruise.csv, campaign_audit.csv, overlap_review.csv, counts.csv | 776 = 651 NOMAD + 125 W&H. Withhold W&H if a curated NOMAD station is within 12 h and 25 km of a linked constituent or anchor. Flag tight matches within 30 min and 2 km, collapse exact repeated W&H survivors, normalize cruise names. Counts are operational records and grouped cruises, not guaranteed independent casts. |
| R\datasets\combined_optics\samples_with_scattering.csv and solonenko_scattering_rgb.csv, with copies under P\data\combined_optics | Legacy extension. NOMAD receives modeled 450/550/650 nm b anchors by type. W&H receives native b and in-support interpolation to those anchors. [Solonenko and Mobley](https://doi.org/10.1364/AO.54.005392). |
| R\datasets\combined_optics\masked\absorption_masked.csv, metadata.json, example_N4199.json | Earlier absorption-only masked export and example. |
| P\data\combined_optics\masked\optics_masked.csv and optics_masked_metadata.json | Legacy 776-row unified export. Family fields a, kd, bb, bbr, ap/ad/ag, native W&H b and harmonized s; per-value masks, source and target flags. The 28 absorption bands span 405–715 nm. The pilot excludes 532 and 715 nm and uses 26 bands. |
| P\data\combined_optics\masked\nomad_bb_scattering\optics_masked.csv, optics_masked_metadata.json, verification.json, README.md | Verified bbr experiment view. 776 rows × 462 columns, 20 combined scattering wavelengths. Original NOMAD bbr occupies 14 possible native bands, usually 5–6 per available record. The export preserves scattering_quantity and s_origin. Interpolated values do not supervise native targets. Audit logged 148,992 mask checks, 133,472 native-source checks and zero errors. Native target cells: NOMAD 455, W&H 1,040. Coverage with scattering targets before split: II 32 NOMAD/22 W&H, III 38/44. This view removes calendar/time and coordinates but keeps IDs and cruise. |
| P\data\initial_cvae_split.csv and initial_cvae_split_summary.json | Seed 20261214. 230 strict II/III records with cruise IDs. Development 184 / 49 cruises (II 107, III 77), test 46 / 12 (II 27, III 19). Pilot splits development into 155 train / 39 cruises and 29 validation / 10. Test cruises: apr03atl, cal0001, i8si9n, lmg0402, pb102, pb108, pb110, pb117, pb130, pb132, pb140, rb-01-02. |
| P\input_image.jpg and P\data\new_source_images\{sea_stars_on_sand.jpg,amphora.jpg,coral_skeleton.jpg,SOURCES.md} | Original turtle photo for 0 m. SOURCES.md records license and source for the other targets. Spectral engine panels exist for turtle, sea stars and amphora. |
| P\data\TankImage-I\readme.txt and ColorChart_325_{50,60,70,80,90,100,110,120}_led.bmp | Eight local photos in the selected LED sequence. P\absorption_only\outputs\tank_chart\{errors.csv,patch_measurements.csv,calibration.json,absorption_used.csv} hold earlier RGB chart evaluation. Jerlov equivalence and absolute radiometric calibration [NEEDS VERIFICATION]. |
| RSUIGM, SUID and RUIG | Published image-formation and synthesis comparisons. SUID supplies clean images in published comparisons. Local original code/data copies, exact releases and splits [NEEDS VERIFICATION]. [RSUIGM](https://doi.org/10.1145/3656473) · [Published dataset usage](https://openaccess.thecvf.com/content/ICCV2025W/CDEL/papers/Varur_DISC-GAN_Disentangling_Style_and_Content_for_Cluster-Specific_Synthetic_Underwater_Image_Generation_ICCVW_2025_paper.pdf). |
| UIEB/UIEBD, HICRD, EUVP, UFO-120 | External restoration or realism benchmarks. UIEB offers paired reference and challenging images, EUVP perceptual enhancement data, and UFO-120 enhancement/super-resolution tasks. Local copies, release-specific manifests, HICRD download and exact evaluation splits [NEEDS VERIFICATION]. [UIEB](https://li-chongyi.github.io/proj_benchmark.html) · [EUVP](https://irvlab.cs.umn.edu/resources/euvp-dataset) · [UFO-120](https://irvlab.cs.umn.edu/resources/ufo-120-dataset). |

| Jerlov label | All records | Known cruises | Strict records | Strict known cruises |
| --- | ---: | ---: | ---: | ---: |
| I | 19 | 19 | 8 | 8 |
| IA | 55 | 46 | 31 | 26 |
| IB | 99 | 52 | 76 | 45 |
| II | 175 | 46 | 140 | 44 |
| III | 160 | 50 | 123 | 46 |
| 1C | 60 | 19 | 35 | 13 |
| 3C | 40 | 15 | 27 | 11 |
| 5C | 18 | 10 | 13 | 8 |
| 7C | 58 | 25 | 46 | 22 |
| 9C | 92 | 28 | 76 | 27 |
| Total | 776 | 177 | 575 | 141 |

Cruises recur across classes. Totals are unique groups, and unknown cruise IDs are excluded from cruise counts.

| Exact path or grouped sibling paths | Contents |
| --- | --- |
| P\absorption_only\models\{absorption_cvae_pilot.pt,absorption_cvae_low_mae.pt,absorption_cvae_reconstruction_followup.pt,absorption_cvae_low_mae_samplers.json} | Pilot, lower-MAE frozen checkpoint, reconstruction follow-up and fitted latent sampler. |
| P\absorption_only\outputs\absorption_generated_spectra.csv and turtle_surface_depth\fitted_sampler_comparison\type_II_fitted_spectra.csv | Pilot and fitted Type II draw spectra. |
| P\absorption_only\outputs\{absorption_cvae_error_experiments.json,absorption_sampler_band_comparison.csv,absorption_hidden_band_predictions.csv} | Trial settings and detailed scoring alongside the metrics files in Section 1. |
| P\absorption_only\outputs\turtle_surface_depth\metre_series\Turtle_0-10m_Type_II_and_III.pdf and P\absorption_only\outputs\turtle_surface_depth\fitted_sampler_comparison\turtle_pilot_vs_fitted_1-10m.pdf | Teacher-facing absorption-only series. See also P\absorption_only\turtle_teacher_presentation.html. |
| P\absorption_scattering\stage_01_scattering\results\{conditions.json,contrast.csv} and stage_02_baselines\results\{paired_campaign_manifest.json,summary.csv,per_campaign.csv,band_predictions.csv} | Sensitivity conditions and reference scattering benchmark. |
| P\absorption_scattering\stage_03_frozen_decoder\results\{scattering_decoder.json,summary.csv,by_cruise.csv,per_campaign.csv,band_predictions.csv,validation_trials.csv} | Original Type II decoder and results. |
| P\absorption_scattering\stage_04_joint_generation\results\joint_candidate.pt, stage_04b_two_input_cvae\results\two_input_cvae.pt, stage_04c_nomad_weak_scattering\results\{nomad_weak_1pct.pt,nomad_weak_5pct.pt} | Joint experiment checkpoints, paired with each stage's summary.csv. |
| P\absorption_scattering\stage_05_turtle\results\{conditions.json,contrast.csv,comparison_05m.png,comparison_10m.png,turtle_scattering_comparison.pdf,turtle_old_vs_new_0-10m.pdf} | Spectral conditions, contrasts, panels and 0–10 m teacher PDF. |
| P\absorption_scattering\stage_06_verified_bbr\results\{joint_two_inputs.pt,joint_absorption_input.pt,runs.json,summary.csv} | Pooled joint checkpoints, development bounds and serialized source-specific decoder parameters in runs.json. |
| P\absorption_scattering\stage_07_shared_source_cvae\results\{shared_with_nomad.pt,shared_without_nomad.pt,runs.json,summary.csv,by_cruise.csv} | Shared CVAE experiments and scores. |
| P\absorption_scattering\stage_08_frozen_source_decoder\results\{frozen_source_with_nomad.pt,frozen_source_without_nomad.pt,runs.json,summary.csv,by_cruise.csv,conditional_scattering.csv} | Frozen-absorption decoder alternatives and scores. |
| P\absorption_scattering\unreal_turtle_comparison\results\{matched_water_draws.json,mitsuba_metrics.csv,mitsuba_rgb_control_metrics.csv,pilot\paired_metrics.csv,pilot_multiple\image_metrics.csv,pilot_multiple\brightness.csv} | Saved five draws per type, spectral/RGB controls and old/new Unreal metrics. The manifest has 26 absorption knots and 279 scattering samples in 405–683 nm. Raw Unreal buffers under D:\UnrealTurtle\TurtleOptics\{pilot_results,pilot_multiple_results}. |
| P\absorption_scattering\unreal_turtle_comparison\spectral_subjects\output\{turtle_spectral_comparison.png,sea_stars_spectral_comparison.png,amphora_spectral_comparison.png} | Separate spectral engine comparisons using the procedure in spectral_subjects\README.md. |
| R\white_patch_experiment\rsuigm\{paper_vs_combined_pooled.svg,paper_range_comparison.csv,combined_pooled_patch_summary.csv,unified_masked_patch_values.csv} | Paper-versus-pooled patches and range comparisons. |
| C:\Users\Lenovo\Downloads\{3656473_compressed.pdf,3656473.pdf,rsuigmpaper.pdf,2611.41864v1.pdf,RSUIGM absorption CVAE - research context.docx} | RSUIGM PDFs, semantic-aware decoding paper and historical context. Content equivalence between RSUIGM copies [NEEDS VERIFICATION]. The semantic paper informed explicit conditioning while keeping the upstream generator fixed. Its image semantic projector is not part of this plan. [Semantic-aware decoding](https://arxiv.org/abs/2611.41864). |
| P\outputs\Mitsuba_underwater_rendering_explained.pdf and P\HYBRID_NEURAL_RENDERER_PLAN.md | Renderer explanation and authoritative next-phase plan. [Mitsuba spectral film](https://mitsuba.readthedocs.io/en/v3.7.0/src/generated/plugins_films.html#spectral-film-specfilm). |

## 4. Current approaches & next plans

1. **Verify a shared case format.** Reproduce four saved draw-0 turtle pilots and fix scene ID, spectrum handling, linear HDR output, color conversion, lighting, geometry and units. Verify calibration on no-water, black-target, absorption-only, zero-light and doubled-light controls. Record known engine differences and keep display PNGs separate.
2. **Run the 16-case paired pilot.** Four optical/geometry settings × four textures (white, black, sharp edge, natural), including Type III at 10 m. Start with three representative wavelengths for transport calibration and verify spectral regridding. Compare independent seeds, spp and path-depth caps. Verify that instrumented light-path components sum to the beauty render. A black target changes reflected light and cannot be used as an exact decomposition by subtraction. If component labels are costly, start with one learned scattering residual and a small component-labeled anchor set.
3. **Scale only after the pilot.** Provisional maximum 256 configurations × four textures = 1,024 scene-water cases, with both engine targets wherever comparable. Sample measured and CVAE optics and correlated spectral perturbations with scrambled Sobol sampling across optics and geometry. Include equal-extinction/different-albedo pairs, similar RGB averages and thick water. Initial training envelope d=1–10 m, z=0.5–2 m, g=0.7–0.95. Explicit extrapolation checks d=12–15 m, z=2.5–3 m and g≈0.97. Use 32–64 spp for broad Mitsuba coverage and 512–2,048+ spp on 32–64 high-quality anchors subject to measured convergence. Keep both engine images and all derivatives from a source in the same split. Use unseen scenes, optics, cruises where applicable and parameter combinations separately.
4. **Train and compare.** Analytic-only renderer, matched-capacity FiLM direct-output U-Net, Mitsuba-only hybrid and shared hybrid with paired Unreal supervision. Predeclare allowed reference error and practical speed targets using calibration/validation cases before unlocking tests. Check whether Unreal supervision harms or helps the physics output.
5. **Evaluate then extend.** Check gradients against teacher finite differences with common seeds and several step sizes before attempting inversion. Compare DepthCue on matched dataset sizes and rendering budgets, complete independent real sets and full-reference scores where available. No trained hybrid or completed downstream DepthCue experiment is verified.

### Planned model

The physics computes σₜ=a+b, T(z)=exp(−σₜz) and E_dir via angular quadrature. The wavelength-shared FiLM U-Net (32/64/128 channels) uses spectral reflectance B×26×H×W, a/b B×26×2, g B×1, geometry/masks B×Cg×H×W and light B×26×M. It predicts target indirect irradiance E_ind and effective path source J̄, each B×26×H×W after evaluating all bands:

    L̂ = T(z) · ρ/π · (E_dir + Ê_ind) + q · J̄
    q = [b/(a+b)] · [1 − exp(−(a+b)z)]

Use a stable zero-extinction limit. On misses use the first boundary and transmitted boundary emission where applicable. Convert spectral radiance to calibrated RGB. The default physics mode learns from Mitsuba spectra/components. A separate RGB correction head fed by shared features learns Unreal appearance. Each mode has its own target. Both engines serve as training references and evaluation teachers. The deployed model runs its own tensor physics and network forward pass.

Use linear-radiance squared error, verified component losses and a log-radiance loss on converged anchors with a noise floor. Supervise V=qJ̄ to avoid dividing by small q. Enforce nonnegativity and valid a, b and albedo, compare spectral finite differences, and test zero scattering and brightness scaling. Monotonicity applies to direct transmission, since scattering can brighten total pixels. A full pointwise RTE residual would need directional interior radiance, boundary supervision and angular quadrature. Salinity and turbidity enter via measured or justified changes to optics and phase; generalization is limited to tested conditions.

### Validation and presentation

- **Patch-based ΔE₀₀.** Use a matched chart with known reflectances, shared registered interior masks, median linear patch colors and fixed XYZ/Lab conversion, white point and exposure. Score each model mode against its corresponding engine and report engine disagreement separately. Report patch-level, mean and 95th percentile errors by depth, condition and reflectance. Use reference repeat noise and absolute error on dark patches. Quantify visible-tail truncation before claiming standard color accuracy. Three monochromatic pilot wavelengths are a calibration tool.
- **Image and physics.** Report linear RGB and per-band MAE/RMSE, fixed-range PSNR/SSIM, spectral angle above a brightness floor, absolute and relative luminance, shell-to-sand contrast, edge-spread width, light-transport components, optical limits and derivative errors. Report median, tails and worst cases by optical thickness and test category. FID is secondary on sufficiently large independent sets. Time forward/backward passes and measure memory on matched outputs.
- **Professor presentation.** Open the Stage 5 0–10 m PDF, explain the four rows and why Stage 5 selected different scattering policies by type. Show Unreal's 5/10 m brightness and contrast change with Mitsuba RGB control, then describe the learned spectrum versus renderer experiment. Use independent real charts only where camera and water conditions support the claim.

## 5. Rules for this handover

- Treat [NEEDS VERIFICATION] entries as pending evidence. Use experiment manifests and saved results as source of truth for prior runs.
- Retain the ten Jerlov labels. Keep optical quantities, provenance and evaluation protocols explicit. Preserve saved draws when isolating a rendering change.
- Read P\HYBRID_NEURAL_RENDERER_PLAN.md before implementing. The handover records prior work and the current design. Planned tests and targets are not completed results.
