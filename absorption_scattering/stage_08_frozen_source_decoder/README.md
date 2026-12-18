# Shared scattering decoder with a frozen absorption CVAE

The encoder and absorption decoder are the existing frozen absorption CVAE. Only the shared scattering head is trained. It takes a latent vector, water type, and source label and predicts a bounded deviation from a training-only source and type reference. At generation time the same latent vector supplies both the absorption and scattering decoders.

Both variants train for 200 full-batch steps on the development cruises. The matched control uses 16 Williamson & Hollins campaigns. The combined decoder adds 33 NOMAD records with original bbr. The added records act as scattering targets only for the NOMAD source. Existing interpolation is excluded from the training loss. The checkpoint checksum and every copied absorption tensor were verified.

## Held-out Williamson & Hollins random draws

Each method was scored with the same latent draws, bands and scaling as the previous benchmark. The same four test campaigns were used. Both Type II campaigns are from one cruise. Lower is better.

| Method | II joint energy | III joint energy | II scattering energy (m⁻¹) | III scattering energy (m⁻¹) |
|---|---:|---:|---:|---:|
| Previous frozen absorption and scattering decoder | 0.32898 | 0.16159 | 0.03690 | 0.04177 |
| Previous absorption and fixed type-mean scattering | 0.39329 | 0.08995 | 0.06079 | 0.02228 |
| Stage 7 shared CVAE with NOMAD, including absorption updates | 0.35770 | 0.08538 | 0.04673 | 0.01785 |
| New frozen model, decoder trained on Williamson & Hollins | 0.32326 | 0.10569 | 0.04003 | 0.02296 |
| New frozen model, decoder trained on both sources | 0.32450 | 0.11904 | 0.03792 | 0.02894 |

The combined decoder beats the original frozen decoder on joint energy for both types. The matched control scores better on joint energy for both types. For Type II, adding NOMAD improves scattering energy relative to the matched control and slightly worsens joint energy. Type III still favors Stage 7 or the fixed type mean on this benchmark.

## Conditional scattering and NOMAD test

With measured absorption given to the frozen encoder, the new combined decoder scored 0.01382 and 0.03486 m⁻¹ MAE for Type II and III, respectively. The original decoder scored 0.00762 and 0.03898. Use joint energy to assess free turtle draws.

On held-out NOMAD, the combined decoder scored 0.20544 and 0.26461 in joint energy. The Stage 6 NOMAD-specific decoder scored 0.18555 and 0.27872. The new combined decoder improves Type III on this benchmark and trails the source-specific decoder for Type II.

[Summary CSV](results/summary.csv) · [Cruise results](results/by_cruise.csv) · [Conditional errors](results/conditional_scattering.csv) · [Combined decoder checkpoint](results/frozen_source_with_nomad.pt) · [Control checkpoint](results/frozen_source_without_nomad.pt) · [Settings](results/runs.json)
