# Absorption CVAE and turtle preview

See the [absorption workflow](README.md) for commands. The saved cruise split is [shared project data](../data/initial_cvae_split.csv). The generated spectra, model checkpoint, metrics and image are in `outputs/` and `models/`.

The first CVAE used strict Jerlov II/III records. Training used 155 samples from 39 cruises, validation used 29 samples from 10 cruises, and the held-out test used 46 samples from 12 cruises. The decoder covers 26 absorption bands. Bands 532 and 715 nm were excluded because development support was too sparse. Training used masked reconstruction error plus KL divergence. Validation reconstruction selected the saved epoch.

The held-out reconstruction metric measures recovery of observed bands when the encoder receives a measured spectrum. It does not establish that free CVAE draws match the distribution of real water samples. That needs a separate check on held-out cruises.

The first Mitsuba image treats `input_image.jpg` as a textured flat target 1 m from the camera. It uses a fixed scattering spectrum, approximate RGB coefficients at 650/550/450 nm, and one saved CVAE draw per type. The point light moves with depth and its intensity is adjusted for geometric spreading. This preview is an image-generation demonstration rather than a calibrated Jerlov or surface-light experiment. Sampling noise remains visible. Exact settings are in `outputs/turtle_absorption_pilot_settings.json`.
