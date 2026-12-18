# Stage 4b · CVAE with absorption and scattering inputs

The encoder receives a masked absorption spectrum, a masked total scattering spectrum, and a Jerlov type. A scattering branch adds features before the shared latent mean and variance. Training uses six latent coordinates, an absorption decoder and a scattering decoder that predicts strength and slope. The encoder starts from the saved absorption model. The scattering decoder starts from a fit restricted to the paired training campaigns. Training updates the scattering branch, latent projections, final absorption layer and scattering decoder. The source checkpoint is verified by checksum.

The model used 10 paired Type II and 5 paired Type III training campaigns. The scattering input was deliberately hidden on 25% of paired training passes, and the absorption objective also used the larger set of available absorption records. The run selected the last of 80 epochs within a 5% absorption validation margin. Validation absorption MAE with hidden scattering was 0.002387 per metre, below the 0.002470 margin. Both optical inputs are available during paired training. The decoder receives only the sampled latent vector and the water type at generation.

## Held-out random draws

The run generated 4,096 pairs per type and sampler. It used the same four held-out campaigns, target bands, development scaling and cruise weighting as Stage 4. The matched comparison uses the Stage 4 Type II fitted sampler and Type III standard normal sampler. Type II was also evaluated using a standard normal sampler, which is the training prior.

| Method | Type II joint energy | Type III joint energy |
|---|---:|---:|
| Deployed absorption with shared fixed scattering | 0.39773 | 0.31438 |
| Deployed absorption with type-mean scattering | 0.39329 | **0.08995** |
| Empirical paired campaign resampling | 0.34978 | 0.17564 |
| Frozen CVAE with Stage 3 scattering decoder | **0.32898** | 0.16159 |
| Stage 4 fine-tuned model with absorption-only encoder | 0.34473 | 0.15910 |
| Two-input encoder with matched sampler | 0.35335 | 0.12203 |
| Two-input encoder with Type II standard normal sampler | 0.43161 | 0.12203 |

Lower energy is better. The Type II frozen model scored better on both campaigns from its single held-out cruise. The Type III two-input model improved over the frozen model on both held-out cruises. The type-mean baseline still led on both. These results reflect the available campaigns and the tested architectures and samplers.

[Summary](results/summary.csv) · [Campaign results](results/by_campaign.csv) · [Training history](results/training.csv) · [Checkpoint](results/two_input_cvae.pt) · [Training and evaluation script](train.py)
