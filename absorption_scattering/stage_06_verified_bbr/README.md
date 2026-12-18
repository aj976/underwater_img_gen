# Retraining with original NOMAD backscattering

Training used the verified dataset. NOMAD original bbr supervised the experiment's scattering target and Williamson & Hollins supplied campaign total scattering. The new fits used native target bands. The same cruise split and latent sampling setup were used for the comparison with prior experiments.

| Source | Type | Paired development | Paired joint training | Paired test |
|---|---|---:|---:|---:|
| NOMAD | II | 10 | 10 | 13 |
| NOMAD | III | 23 | 16 | 8 |
| Williamson & Hollins | II | 10 | 10 | 2 |
| Williamson & Hollins | III | 6 | 5 | 2 |

The frozen scattering fits used the development pool. The joint candidates used 41 paired training records and kept the original absorption validation cruises apart. Both saved joint candidates came from epoch 80. Absorption-only reconstruction MAE on the original 46 test spectra was 0.003098 per metre for the original CVAE, 0.003049 for the model with an absorption-only encoder, and 0.003075 for the encoder with both inputs.

## Same Williamson & Hollins benchmark

The joint energy scores compare 4,096 draws per type with the same four test campaigns, wavelengths and scales used in Stage 4. Lower is better. Pointwise reconstruction and draw calibration are separate.

| Method | II | III |
|---|---:|---:|
| Previous frozen absorption and trained scattering | **0.32898** | 0.16159 |
| Previous pilot or fitted absorption with W&H type-mean scattering | 0.39329 | **0.08995** |
| Previous two-input CVAE using W&H scattering | 0.35335 | 0.12203 |
| Previous two-input CVAE with assigned NOMAD at 5% | 0.37432 | 0.10792 |
| New pooled frozen scattering decoder, bounded draws | 0.34914 | 0.34850 |
| New pooled joint CVAE with absorption-only encoder, bounded draws | 0.34967 | 0.35725 |
| New pooled joint CVAE with both inputs, bounded draws | 0.35011 | 0.35822 |
| New source-specific frozen decoder, bounded draws | 0.33122 | 0.09638 |

The unrestricted pooled models produced extreme scattering draws, with joint scores above 280 in the matched-sampler comparisons. The exploratory bounded runs used the 5th to 95th percentile ranges of fitted log amplitude and slope from development records per water type. Source-specific heads were fitted and bounded separately using each source. The original source checkpoint was verified by checksum. This is a repeated held-out benchmark on two W&H campaigns per type. Type II is represented by a single cruise.

## Held-out NOMAD benchmark

This benchmark scores original NOMAD bbr on native bands in common donor support and averages cruise scores equally. Type II has 13 test records on two cruises. Type III has eight test records on four cruises. Its normalization differs from the Williamson & Hollins benchmark. Compare scores within a benchmark.

| Method | II joint energy | III joint energy | II scattering energy (per metre) | III scattering energy (per metre) |
|---|---:|---:|---:|---:|
| NOMAD developmental bbr type mean | 0.19986 | 0.30549 | 0.00049 | 0.00150 |
| Previous W&H frozen scattering decoder | 49.17892 | 36.01230 | 0.12688 | 0.17178 |
| Pooled two-input CVAE, bounded draws | 11.59715 | 9.63396 | 0.02979 | 0.04584 |
| Source-specific frozen decoder, bounded draws | **0.18555** | **0.27872** | **0.00034** | **0.00114** |

The source-specific model gave the best NOMAD result among these trials. The older preferred methods kept the strongest scores on the previous Williamson & Hollins benchmark. The imported paired labels follow the project's shared scattering convention and retain their source provenance. The source-specific results describe a model that receives a source choice at generation.

[Summary CSV](results/summary.csv) · [By cruise](results/by_cruise.csv) · [By campaign](results/by_campaign.csv) · [Training settings and source-specific decoder parameters](results/runs.json) · [Retraining script](train_verified.py)
