# Stage 2 · Scattering baselines

These scores benchmark total scattering for the joint CVAE. The target is the native Williamson & Hollins campaign coefficient at each available wavelength.

| Type | Baseline | Held-out MAE (m⁻¹) | Held-out RMSE (m⁻¹) | Held-out energy score (m⁻¹) | Development MAE (m⁻¹) |
|---|---|---:|---:|---:|---:|
| II | Original shared fixed | 0.06136 | 0.06340 | 0.06178 | 0.03631 |
| II | Jerlov type fixed | 0.27347 | 0.28436 | 0.28402 | 0.20051 |
| II | Development type mean | 0.05971 | 0.06244 | 0.06079 | 0.05135 |
| II | Campaign resampling | 0.05463 | 0.05775 | 0.04183 | 0.05345 |
| III | Original shared fixed | 0.10032 | 0.10129 | 0.10127 | 0.10218 |
| III | Jerlov type fixed | 0.77447 | 0.80921 | 0.80921 | 0.78585 |
| III | Development type mean | 0.01927 | 0.02290 | 0.02228 | 0.04659 |
| III | Campaign resampling | 0.02587 | 0.02994 | 0.02149 | 0.04933 |

## Scoring protocol

- Use the strict cruise split. The donor library has 10 Type II and 6 Type III development campaigns. Held-out scoring uses two Type II campaigns on one cruise and two Type III campaigns on two cruises. Development scoring leaves out each target cruise and scores each campaign using the remaining same-type donors.
- Use the same native target bands for all methods for a given campaign. Include only wavelengths within every eligible donor's spectral range, then interpolate donor curves linearly within that support. The fixed curves use the Stage 1 anchors and hold the endpoint value beyond the end anchors. The held-out score covers 16 native band observations per type.
- Type mean averages same-type donor curves equally. Campaign resampling gives each donor campaign equal probability and draws the entire curve together. The manifest records the donor absorption and scattering pairs. For point MAE, RMSE and bias, use the median curve for resampling. The energy score compares the full resampling distribution with each measured curve. For a single fixed curve it reduces to that campaign's spectral RMSE. The summary averages campaigns within cruises and weights cruises equally.
- Lower scores are better. The strongest fixed point baselines on development are shared fixed for II and type mean for III. On the small held-out set the resampled median leads for II and the type mean leads for III. The resampled distribution has the lowest held-out energy score for both types. Its central 80% interval covers 6.2% of Type II bands and 100% of Type III bands. Those extremes describe four particular campaigns. Type II's nine development campaigns on one cruise leave just one donor when that cruise is held out.
- For Stage 3, report prediction MAE and random-draw energy on the same campaigns and bands. Use the development folds for model selection. Report held-out performance by cruise and per campaign.

[Summary CSV](results/summary.csv) · [Per-campaign scores](results/per_campaign.csv) · [Band predictions](results/band_predictions.csv) · [Optical pair manifest](results/paired_campaign_manifest.json) · [Evaluation script](evaluate.py)
