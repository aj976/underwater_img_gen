# Stage 4c · Assigned NOMAD scattering as weak supervision

Both trials reuse the two-input CVAE, cruise split, initialization seed, and epoch selection rule from Stage 4b. The added target is the assigned NOMAD total scattering at 450, 550 and 650 nm. It contributes only for training rows flagged as type-modeled. Scattering remains masked in the encoder for these rows. The measured campaign objective uses native Williamson & Hollins scattering bands. The added log scattering loss is averaged over the eligible examples and bands in each batch.

The assigned loss coefficients were 0.0025 and 0.0125, or 1% and 5% of the campaign scattering coefficient of 0.25. Both trials used 83 Type II and 57 Type III NOMAD rows, plus 10 Type II and 5 Type III campaign pairs. Both selected epoch 80. Absorption validation MAE was 0.002400 per metre at 1% and 0.002384 at 5%. The Stage 4b no-assigned-scattering reference was 0.002387.

| Method | Type II joint energy | Type III joint energy |
|---|---:|---:|
| Frozen absorption CVAE with Stage 3 scattering decoder | **0.32898** | 0.16159 |
| Existing absorption with type-mean scattering | 0.39329 | **0.08995** |
| Two-input CVAE with campaign scattering targets | 0.35335 | 0.12203 |
| Two-input CVAE with 1% assigned NOMAD loss | 0.35988 | 0.11664 |
| Two-input CVAE with 5% assigned NOMAD loss | 0.37432 | 0.10792 |

Lower is better. Each matched-sampler trial generated 4,096 pairs per type and used the same target bands and cruise weights as Stage 4b. Type II standard-normal results are also in the CSV. At 5%, Type III improved on both held-out cruises relative to the two-input model trained with campaign scattering targets alone. The type-mean baseline still led on both. Type II had two test campaigns from one cruise. Type III had one campaign on each of two cruises.

[Summary](results/summary.csv) · [Campaign results](results/by_campaign.csv) · [Run settings](results/runs.json) · [Training history](results/training.csv) · [Evaluation script](evaluate_weak.py)
