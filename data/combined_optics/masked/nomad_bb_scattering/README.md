# Cleaned combined optical dataset

1. The dataset has 776 unique records from two sources. There are 651 NOMAD station records and 125 Williamson & Hollins campaign records. Each row retains its sample ID, source, Jerlov water type, and available cruise group.
2. Absorption a and scattering s are wavelength-dependent coefficients in inverse metres. The scattering columns use original NOMAD backscattering bbr as total scattering for the experiment, and retain the reported campaign total scattering b for Williamson & Hollins. The scattering_quantity and s_origin fields record the distinction.
3. The scattering grid has 20 wavelengths across the combined dataset. Individual rows cover the wavelengths available from their source. NOMAD bbr occupies 14 published bands from 420 to 870 nm. The fitted bb columns remain available as source data. A zero with mask 0 is a missing-value placeholder. For the CVAE loss, mask_s_target identifies usable supervision. NOMAD interpolation at the rendering anchors of 450, 550 and 650 nm is flagged and excluded from its training target mask.
4. For the current Type II and III focus, there are usable scattering targets on 32 NOMAD and 22 Williamson & Hollins Type II rows, and 38 NOMAD and 44 Williamson & Hollins Type III rows. These are dataset coverage counts. Use sample IDs and cruise groups with the saved split to determine training and test eligibility.
5. The cleaned export omits year, month, day, hour, minute, second, campaign timestamp, latitude and longitude. The parent dataset preserves the original source metadata and the assigned-scattering baseline.

[Cleaned CSV](optics_masked.csv) · [Column metadata and coverage](optics_masked_metadata.json) · [Cruise split](../../../initial_cvae_split.csv)

