# Implementation plan for joint absorption and scattering

## 1. Define one generated water sample

The user chooses Jerlov II or III and a random seed. One draw returns a positive absorption curve and a positive total scattering curve in inverse metres. Both belong to the same simulated water sample and are reused across scenes and depths. Save the type, draw ID, seed, model and sampler versions, wavelengths, optical coefficients and spectral interpolation rule. Keep models, evaluations and renders in this workflow. The absorption-only folder supplies the baseline.

## 2. Build the training manifest

Read the [masked optics table](../data/combined_optics/masked/optics_masked.csv) and [cruise split](../data/initial_cvae_split.csv). Each row represents a station or campaign. Preserve sample ID, source, cruise, type, type-match quality, band masks and scattering provenance.

| Inventory | Type II | Type III |
|---|---:|---:|
| Curated rows | 175 | 160 |
| W&H campaigns with native total scattering | 22 | 44 |
| Campaigns with usable scattering at 450, 550 and 650 nm | 20 | 39 |
| Strict paired records in current development pool | 10 | 6 |
| Strict paired records in current test pool | 2 | 2 |

The development pool contains 184 absorption records, of which 16 also supply campaign scattering. Nine of the ten paired Type II development records share cruise jes9906. The four paired test records cover three cruises. Use the established outer split for comparability. Before training, tabulate paired records and native bands by cruise, type and fold. Assess additional records only after resolving cruise identity and overlap. Report provisional labels separately.

Use the existing 26 absorption bands from 405 to 683 nm with mask_a. For scattering, use positive native campaign b values and their masks as training targets. The harmonized s fields and origin tags are useful for checking native, interpolated and type-modeled values. Interpolated points reuse native information and must not add independent loss terms. NOMAD's three modeled scattering coefficients can supply a fixed reference. Its bb observations describe backscattering and require their own observation model to inform total scattering. Keep NOMAD records in the absorption loss.

## 3. Establish how much scattering can change the turtle

At 5 m and 10 m, compare the existing shared scattering curve, a fixed scattering curve specific to the Jerlov type, and campaign scattering curves chosen from development data. Hold one saved absorption draw per type fixed across these runs. Use the same homogeneous Mitsuba water, surface illumination, 1 m camera range, phase function, exposure and common rendering seeds. Choose low, median and high scattering examples by a declared development-set statistic such as scattering at 550 nm. Measure changes against variation between repeated render seeds. This experiment measures sensitivity and establishes the fixed baselines.

## 4. Train a compact model in two stages

**First candidate.** Copy the lower-error absorption checkpoint into the experiment as a frozen starting model. Its encoder takes absorption values, masks and type and produces a distribution over six latent coordinates. Its decoder produces 26 absorption values. Attach a small scattering decoder that takes the same coordinates and type. Begin with two outputs, scattering amplitude at 550 nm and a spectral slope. Evaluate the proposed curve at every observed native wavelength:

    s(lambda) = exp(u) * (lambda / 550 nm)^(-v)

The formula is a compact approximation to test with campaign data. Fit a simple amplitude-and-slope curve directly to each development campaign first. Inspect residuals by wavelength. If this representation misses repeatable structure across cruises, compare a three-anchor positive scattering curve with log-space interpolation. Document the edge rule over the full rendering interval.

Train the added head using log scattering error on observed native bands. Average over the bands of each campaign, then report cruise-balanced performance. During generation one latent draw drives both decoders. During conditional evaluation, use the absorption encoder alone to predict scattering for an unseen campaign. This tests whether absorption and type carry useful information about scattering. If the measured residual scatter exceeds what this decoder generates, test a small independent residual draw with its scale fitted only on development data.

**Joint fine-tuning candidate.** Once the frozen model has a score, allow limited updates to the shared decoder or encoder at a lower learning rate. Start with the frozen checkpoint each time. Use the original masked absorption reconstruction objective, its physical-unit MAE term, the latent KL term and a separately weighted masked scattering loss. Average absorption over samples and scattering over paired campaigns before combining them. Draw separate absorption and paired batches so a batch without scattering cannot silently eliminate that objective. Tune the scattering weight and early stopping on development cruises. Compare against the frozen candidate to detect absorption degradation. Only consider an encoder that also reads scattering values and masks if paired coverage grows; such an encoder must be scored with all scattering targets hidden for conditional prediction.

## 5. Evaluate generation as well as reconstruction

- Use cruise-grouped validation within development. Keep both types of a shared cruise in the same fold. For each fold report paired training and validation counts by type. When a dominant cruise is held out, report the small remaining support explicitly. For an honest cross-validation estimate, refit preprocessing and any absorption initialization on that fold's training cruises, or use the original checkpoint only with its original split. Keep outer test cruises out of fitting, sampler selection and early stopping.
- Compare with a fixed type curve, a development type-mean curve, and resampling paired development campaign spectra. On held-out pairs, predict scattering using only visible absorption and type. Report scattering MAE, RMSE and signed bias in inverse metres at native bands, both by campaign and by cruise. Report absorption reconstruction MAE alongside the frozen reference of 0.003098 per metre on the established test set. The previous 0.000605 result applies to a separate single-hidden-band correction.
- Generate thousands of random pairs per type. Fit any latent sampler using training records only. Compare against the deployed Type II fitted and Type III pilot absorption generators. Track absorption and scattering medians, interval widths and 80% coverage on observed bands. Compare within-sample absorption–scattering dependence at overlapping wavelengths and a joint energy score with each property scaled using training statistics. Present the four paired test cases individually. Prior use of these cruises for absorption evaluation limits their independence as final confirmation.
- Select the joint candidate only if it improves held-out-cruise scattering prediction or joint draw quality over simple references, and preserves absorption performance within a margin fixed from development cruise variability before examining test results. If methods trade places when one cruise is removed, report that uncertainty and keep the model experimental.

## 6. Render the controlled comparison and decide what it establishes

For each held-out campaign, use the same campaign absorption curve in three renders: current fixed scattering, scattering predicted from that absorption, and campaign scattering. Use identical spectral support and interpolation rules for all three. Score predicted and fixed renders against the campaign-optics render using linear-RGB error, mean luminance and shell-to-sand contrast in the same two predefined regions. Repeat at 5 m and 10 m. Lower error here means closer agreement with a simulation driven by recorded optics. A claim about real photographic accuracy requires matched images and water measurements.

For the generation demo, preselect five seeds per type. Render each generated absorption curve twice, once with fixed scattering and once with its jointly generated scattering. Include the deployed absorption-only images as a separate visual reference. Expand to 1–10 m after reviewing the optical scores and the two-depth comparison. Archive spectra, model and sampler settings, masks, splits, metrics, ROI coordinates and side-by-side renders so each draw can be regenerated.

## Milestone order

1. Verify independent paired coverage and run the scattering sensitivity test.
2. Establish the fixed, type-mean and measured-pair baselines.
3. Train and validate the compact scattering decoder with frozen absorption.
4. Test joint fine-tuning and evaluate free draws by type.
5. Render paired 5 m and 10 m comparisons, then the metre series if supported.
