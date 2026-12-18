# Shared CVAE with a source label

Both trials start from the same absorption checkpoint and use the same architecture, seed, records, and cruise split. Both encoders read absorption, masks, water type, and source. On paired training examples, the encoder also reads masked scattering expressed relative to a source and type reference. The scattering decoder generates bounded residuals around that power-law reference. The references are estimated only on training cruises. Each variant trained for 80 epochs and selected the last epoch within a five-percent absorption validation margin.

The control uses 10 Type II and 5 Type III Williamson & Hollins campaigns for scattering. The combined trial uses the same campaigns and adds 10 Type II and 16 Type III NOMAD stations with original backscattering. The active source and type groups have equal total weight in the scattering objective. Both trials use NOMAD absorption.

## Previous Williamson & Hollins benchmark

The evaluation uses 4,096 random draws per type and the same scored wavelengths, distributions of latent inputs, campaigns, and normalization as the earlier tests. All comparisons in this table use the Williamson & Hollins source label.

| Method | Type II joint score | Type III joint score |
|---|---:|---:|
| Previous frozen absorption CVAE with scattering decoder | **0.32898** | 0.16159 |
| Previous absorption with campaign type mean | 0.39329 | 0.08995 |
| Source-aware CVAE without NOMAD scattering supervision | 0.35994 | 0.08832 |
| Source-aware CVAE with NOMAD scattering supervision | 0.35770 | **0.08538** |

Lower is better. Adding NOMAD lowered the Type II average by 0.6% and the Type III average by 3.3% relative to the matched control. For Type III, it lowered the joint score relative to the control on both cruises. Against the previous type mean, it won on pb102 and lost on pb117. The Type II previous frozen decoder still led on its single test cruise. These repeatedly evaluated cruises support an exploratory comparison.

The test absorption MAE with scattering hidden was 0.003073 per metre for the control and 0.003063 for the combined trial. Both were close to the original 0.003098.

## Held-out NOMAD benchmark

The combined trial scored 0.21294 for Type II and 0.30021 for Type III. The previously fitted NOMAD-specific decoder scored 0.18555 and 0.27872. The no-supervision control uses the Williamson & Hollins scattering reference as a fallback for NOMAD, where it was deliberately given no source-specific scattering calibration. These scores use NOMAD scaling and are comparable only within this benchmark.

[Summary](results/summary.csv) · [By cruise](results/by_cruise.csv) · [By campaign](results/by_campaign.csv) · [Run settings](results/runs.json) · [Combined checkpoint](results/shared_with_nomad.pt) · [Control checkpoint](results/shared_without_nomad.pt)
