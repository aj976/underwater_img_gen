# Initial plan for underwater patch generation

Use `input_image.jpg`, the supplied photograph of a turtle on sand, as the first clean image. The first milestone is a side-by-side preview of the same turtle and sand through Jerlov Type II and III water at specified depths. Keep all ten Jerlov labels in the dataset. Use II and III for the pilot because they have more campaign data. Keep all future project code, prepared inputs, model weights, figures and run records under `underwater_project/`.

## 1. Prepare the optical data and the evaluation split

Use the project snapshot in `data/combined_optics/masked/optics_masked.csv`. Its companion `optics_masked_metadata.json` documents the wavelengths and mask rules. The snapshot hashes are in `data/combined_optics/SHA256.csv`. The archive contains 776 records. The first CVAE pool contains 230 strict Type II/III records with cruise IDs across 61 distinct cruise groups. `data/initial_cvae_split.csv` reserves 46 records from 12 complete cruises for testing. The remaining 184 records from 49 cruises form the training and development pool. Use grouped cross-validation within that pool for model selection, keeping each cruise intact. Fit scaling on the training cruises of each fold only. The split counts and held-out cruise names are in `data/initial_cvae_split_summary.json`.

## 2. Train the absorption CVAE

- **Training input.** One water sample supplies 28 absorption values in inverse metres, 28 availability flags and a Jerlov type. A zero paired with mask zero is a placeholder.
- **Encoder.** A small fully connected network reads these inputs and predicts a latent mean and log variance. Sample one latent vector from this distribution for the whole spectrum.
- **Decoder.** A second small network takes that vector and the Jerlov type and produces 28 positive absorption values. Use a positive output transformation in physical units.
- **Loss.** For each sample, average the squared reconstruction errors over its observed bands. Add a weighted KL-divergence term that encourages the latent distribution to stay close to a standard normal. Tune the latent size and KL weight on development cruises. Check that changing the latent draw changes the spectrum within a type.
- **Generation and evaluation.** Select II or III, draw a latent vector and decode one spectrum. Save the spectrum, type and seed. On withheld cruises, assess reconstruction at observed bands and separately compare generated medians, spread and cross-band relationships against the observed distributions. Compare with a fixed class curve and resampling complete training records over common bands. Flag wavelengths with little support. Keep generated curves paired across depth comparisons by reusing the same draw.

## 3. Generate the first patches on the supplied photograph

Use the original JPEG as a texture on a flat target facing the camera in an independent volumetric light simulator such as Mitsuba 3. This is a controlled approximation because the photograph already contains lighting and supplies neither metric geometry nor spectral reflectance. Document the RGB conversion, use a neutral clean reference render and check that it preserves the photograph before adding water.

1. Start with a controlled scene using a camera-to-target distance of 1 m. Place the target and camera at the same depth, with a fixed surface light. Render at example depths of 1, 5 and 10 m. Record the lighting, exposure, white balance and scattering direction model.
2. Make the first reference pair with a dataset absorption spectrum that covers the rendering bands. Interpolate only inside supported coverage. Fix one documented scattering spectrum for the absorption experiment. Use the simulator's absorption and scattering inputs or their equivalent extinction and albedo parameters. Let the simulator propagate the light through the scene.
3. Repeat with CVAE-generated absorption. Use identical geometry, lighting, scattering and display settings when comparing draws so the differences are attributable to absorption. Label the columns as absorption examples conditioned on II or III. Holding scattering fixed across types limits interpretation as a complete Jerlov water simulation.
4. Deliver the clean image beside the underwater previews, plus matched crops of the bright sand and dark shell. Include a separate neutral white target for numerical comparison because the beach sand has its own color. Record linear patch intensities before display conversion. Check repeatability by seed and investigate any clipping or simulator noise large enough to obscure differences between runs.

## 4. Train the neural renderer once reference pairs exist

Create additional scenes with varied textures, colors, shapes and known camera distances. For each scene, save aligned clean and underwater renders, the distance map, target depth, lighting and the exact absorption spectrum used. Reserve the turtle photograph for the demonstration and hold out other scene identities and optical conditions for evaluation. Many crops from one photograph would primarily test recall of that photograph.

Train a small image-to-image network to take clean RGB, metric distance, depth, lighting and the absorption spectrum and predict underwater RGB. Start with mean absolute pixel error on linear RGB. Evaluate patch color and contrast at known distances on held-out pairs. Then pass the original turtle image, the declared planar distance and a CVAE-generated spectrum through the trained network and compare its output with the independent simulator under identical conditions.

## 5. Evaluate improvements and add other optical properties

Use RSUIGM as a comparison method on matched images and geometry. Report simulator agreement separately from real-water accuracy. A claim of improved realism needs an independent check, ideally photographs of a calibrated target with known distances, lighting and water measurements. The turtle image provides a visual demonstration.

Add total scattering next. Vary campaign-specific scattering while holding absorption and geometry fixed, then supply scattering to the neural renderer. Use the origin flags to distinguish native Williamson & Hollins bands, interpolated values and modeled NOMAD values. For a future joint CVAE, score scattering primarily at native campaign bands and evaluate on held-out cruises. Add directional scattering or backscattering only when suitable observations and training pairs are available.

## Planned outputs

Store dataset snapshots and cruise split manifests in `data/`, CVAE and renderer checkpoints in `models/`, and spectra, scene settings, paired renders and comparison figures in `outputs/`. The implementation order is optical split, absorption CVAE, simulator reference pairs and turtle previews, then neural renderer training and independent evaluation.
