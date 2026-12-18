# Stage 3 · Frozen absorption CVAE with a scattering decoder

A regularized linear decoder maps the frozen six-coordinate encoder mean and Jerlov type to log scattering at 550 nm and a wavelength slope. The two outputs define s(lambda) = exp(u) * (lambda / 550 nm)^(-v). The decoder fits log scattering at native campaign bands, with equal weight per type and cruise, then per campaign and band. It uses 10 Type II and 6 Type III development campaigns. The absorption checkpoint checksum was unchanged after training.

## Held-out MAE by cruise

All values are in inverse metres, with lower values indicating closer scattering predictions. Scoring uses the exact same target bands as Stage 2.

| Type | Cruise | Campaigns | Frozen decoder | Shared fixed | Jerlov fixed | Type mean | Resampled median | Type-only power law |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| II | rb-01-02 | 2 | 0.00762 | 0.06136 | 0.27347 | 0.05971 | 0.05463 | 0.07468 |
| III | pb102 | 1 | 0.04744 | 0.09738 | 0.77740 | 0.02420 | 0.03084 | 0.02004 |
| III | pb117 | 1 | 0.03051 | 0.10325 | 0.77153 | 0.01434 | 0.02090 | 0.01508 |

The frozen decoder scored 0.03092 for Type II and 0.03305 for Type III in the development cruise folds. The best Stage 2 baselines on those folds scored 0.03631 and 0.04659 respectively. Those folds selected the regularization strength and held cruises out of scattering training. The absorption encoder was trained or selected using the original development pool, so the fold results are exploratory. The outer test cruises were excluded from both absorption and scattering fitting and selection.

Type II led every baseline on its sole held-out cruise. Type III lost to the type mean and type-only power law on both held-out cruises. This is conditional scattering prediction from observed absorption. Free generation of joint absorption and scattering pairs is a separate test.

[Train and evaluate script](train.py) · [Decoder parameters](results/scattering_decoder.json) · [Cruise scores](results/by_cruise.csv) · [Per-campaign scores](results/per_campaign.csv) · [Summary](results/summary.csv) · [Band predictions](results/band_predictions.csv) · [Regularization trials](results/validation_trials.csv)
