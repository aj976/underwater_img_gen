# Plan for using NOMAD backscattering in the final dataset

## Define the experimental quantity

Physical total scattering is b = b_f + b_b, and physical beam attenuation is c = a + b. In a model that explicitly sets b_f = 0, define b_eff = b_b and c_eff = a + b_eff. The effective coefficient describes the simplified model. NOMAD supplies the observed b_b values where available.

The current Mitsuba turtle scene uses a Henyey–Greenstein phase function with g = 0.9. It favors forward scattering. Substituting b_b into that scene tests sensitivity to a smaller scattering coefficient while keeping the angular distribution fixed. A literal backward-only renderer requires a normalized phase function with support only in the backward hemisphere. Record the phase function alongside the coefficient so the two experiments can be interpreted correctly.

## Build a separately named dataset version

1. Derive an experimental masked table from the current final dataset. Preserve sample IDs, cruise groups, Jerlov labels, absorption, native NOMAD backscattering, Williamson & Hollins total scattering, and the legacy Solonenko–Mobley references.
2. Add per-wavelength effective scattering values, masks and origin tags. Populate the combined dataset from positive valid original NOMAD bbr bands and label their origin nomad_bbr_native. Retain the source fitted bb fields. Both fields are in inverse metres.
3. Use the available native wavelength values directly. For a requested renderer band, interpolate only between valid bracketing wavelengths and tag the result as interpolated. Keep unsupported wavelengths and records without backscattering masked. Keep any fallback to the old reference explicit in renderer configuration.
4. Keep the effective scattering target separate from the Williamson & Hollins physical total-scattering target. The same model can use separate outputs or losses if both are needed. Preserve the existing total-scattering target masks and keep the modeled Jerlov reference identifiable as a reference. Export a wavelength and record coverage report with the new table.

## Coverage in the current data

| NOMAD water type | Curated rows | Rows with original bbr | Current development pool with bbr | Current test pool with bbr |
|---|---:|---:|---:|---:|
| II | 153 | 32 | 10 | 13 |
| III | 116 | 38 | 23 | 8 |

Development includes the existing validation cruises. Recount the fit, validation and test groups by wavelength and cruise before training. Some curated records sit outside the existing strict split.

## Verify the export and the experiment

- Check that each populated native effective value equals its source bbr value and carries the correct mask and units. Compare the legacy and new columns by wavelength, and check that sample identifiers, splits, absorption and physical total scattering agree with the source table.
- On the same held-out NOMAD cruises, compare predictions with the observed backscattering targets at native bands. Compare the original shared-reference renders with the experimental lower-scattering renders using the same saved absorption draws, depths, lighting and shell/sand measurement regions.
- If testing a backward-only phase function, document its angular shape and run it as a separate renderer condition. Paired field backscattering or matched photographs are the appropriate references for that condition.

- [Current data documentation](../data/combined_optics/README.md)
- [Current Mitsuba scene](../absorption_only/compare_turtle_full_spectrum.py)
- [Mobley, Oceanic Optics, Chapter 3](https://ioccg.org/wp-content/uploads/2022/01/mobley-oceanicopticsbook.pdf#page=146)

