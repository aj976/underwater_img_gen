# Stage 4 · Joint generation evaluation

The fine-tuned candidate starts with the lower-error absorption CVAE. It trains the scattering head, the shared latent mean projection and the final absorption layer for up to 80 epochs. The source checkpoint is retained and verified by checksum. The candidate used 15 paired training campaigns, 10 for Type II and 5 for Type III. Epoch selection minimized paired training scattering loss among epochs whose absorption validation MAE increased by at most 5%. The paired training loss is an optimization measure. Performance on unseen cruises is reported below.

## Held-out random draws

Each model generated 4,096 paired spectra per type. Type II uses the fitted latent sampler. The revised models use standard normal draws for Type III. Deployed Type III uses the original pilot CVAE. Empirical pair resampling assigns equal probability to the available same-type development campaign pairs. Scored absorption bands are observed bands within common donor and model support. Scattering bands are the Stage 2 test bands. The joint energy score uses development median scales to balance the two curves. Lower is better. Cruise means receive equal weight.

| Sampler | Type II joint energy | Type III joint energy |
|---|---:|---:|
| Deployed absorption with shared fixed scattering | 0.39773 | 0.31438 |
| Deployed absorption with type-mean scattering | 0.39329 | 0.08995 |
| Empirical pair resampling | 0.34978 | 0.17564 |
| Frozen CVAE + Stage 3 scattering decoder | **0.32898** | 0.16159 |
| Fine-tuned joint candidate | 0.34473 | 0.15910 |

The frozen combination led Type II on the one held-out cruise. The fine-tuned candidate trailed that combination in both absorption and scattering energy for Type II. For Type III, the deployed absorption plus type-mean scattering combination led the joint score. The joint models' central 80% scattering intervals covered 94–100% of observations across these sparse cases. The Type II and III groups have just two campaigns each.

## Conditional prediction and absorption check

Absorption reconstruction MAE moved from 0.003098 to 0.003043 m⁻¹. Absorption RMSE moved from 0.007372 to 0.007402 m⁻¹. Conditional scattering MAE moved from 0.00762 to 0.00972 m⁻¹ on Type II and from 0.03898 to 0.03948 m⁻¹ on Type III. Conditional predictions receive measured absorption and the water-type label. Free draws receive the type and a sampled latent vector.

The fine-tuned candidate is archived for comparison. The frozen Type II combination is the leading candidate for an exploratory render. Its evidence comes from one independent test cruise. Type III favors the simple type-mean benchmark in this evaluation.

[Random-draw summary](results/summary.csv) · [By campaign](results/by_campaign.csv) · [Conditional scattering](results/conditional_scattering.csv) · [Training history](results/training.csv) · [Run settings](results/run.json) · [Joint checkpoint](results/joint_candidate.pt)
