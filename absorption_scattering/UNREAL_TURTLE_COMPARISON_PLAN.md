# Unreal and Mitsuba turtle comparison at 5 m and 10 m

This experiment is limited to the current turtle scene at 5 m and 10 m. The question is which rendering approach better reproduces the optical effects of our CVAE-generated water under controlled conditions.

## 1. Export the water samples once

- **Type II.** Use the frozen low-error absorption CVAE and the Stage 8 Williamson & Hollins-only scattering decoder. Use the fitted Type II latent sampler and the Williamson & Hollins source label.
- **Type III.** Use the Stage 7 shared CVAE trained with NOMAD bbr and Williamson & Hollins, and request the Williamson & Hollins output at generation. Sample its standard normal latent distribution, as in the held-out evaluation.
- Draw five latent vectors per type with fixed, recorded seeds. Generate each pair of absorption and total scattering spectra once. Store the latent vector, checkpoint identity, source label, wavelengths, optical coefficients in inverse metres and interpolation rule in a single manifest consumed by both renderers. Reuse each draw at both depths.
- Render these exact pairs in Mitsuba as well. The archived Stage 5 images illustrate an earlier model choice and provide historical context. The direct comparison uses 20 matched cases, covering two types, five draws and two depths.

## 2. Match the scene geometry and exposure

Use the original turtle photo on a vertical, diffuse rectangle about 0.80 m by 0.506 m, with the same crop and orientation as the Mitsuba target. Match the perspective camera and verify framing by comparing target corners. Use a 1 m horizontal camera-to-target separation. Move both down together so their centers are either 5 m or 10 m below a fixed sea surface. With Unreal's default units, these are 100 cm camera range and 500 or 1,000 cm water depth.

Start with the same flat transmitting surface and constant diffuse illumination used by Mitsuba. Lock the exposure and omit waves, refraction, caustics and artistic color effects in this matched scene. Use a single unattenuated reference check to align the linear color space and lighting scale. Avoid per-depth or per-image exposure fitting. Keep the Mitsuba reference settings at 224 by 142 pixels, a 44-degree perspective field of view with matching framing, 512 samples per pixel, and the existing phase function with g = 0.9.

## 3. Implement the submerged view in Unreal

Use a custom linear-HDR material for the submerged view, with access to the camera position, world position or reconstructed depth, sea-surface height, and optical coefficients. A stock surface material alone is insufficient for this fully submerged comparison. Use Unreal's scene-color and depth inputs before tone mapping. Export linear EXR where supported, and use a common display transform for presentation.

Keep two optical paths explicit.

- **Surface to scene.** Compute the light reaching the target from the flat surface. Start with fixed angular quadrature for the diffuse illumination. At angle theta from the vertical, the water segment is d/cos(theta). Weight sky directions by the cosine relative to the target normal and use their attenuated contributions to light the target.
- **Scene to camera.** Use distance along the actual view ray from camera to target. Apply Beer–Lambert to the target contribution and add an estimate of light scattered into that ray. For each color channel use extinction sigma_t = a + b and transmittance T(l) = exp(-sigma_t*l). Approximate in-scattering by stepping along the view ray and integrating b times the incident angular light, weighted by the phase function and the transmittance from that point to the camera. Use the same Henyey–Greenstein phase formula and physical angle convention as Mitsuba. This first Unreal material is a single-scattering approximation. The Mitsuba reference allows multiple scattering.

The custom optical pass should apply depth attenuation exactly once. Use a diffuse calibration target to verify direct transmission at known distances with scattering disabled. Verify the 100 cm camera range and the 500/1,000 cm depths separately. When feeding coefficients into a shader that uses centimetres, convert inverse metres to inverse centimetres by dividing by 100, or convert path length to metres before multiplying.

## 4. Compare spectra, images and numbers

Mitsuba uses the full supported spectra from 405 to 683 nm. For Unreal, precompute three RGB channel averages per spectrum using fixed documented spectral weights over the same interval. Use the same channel weights for all types and draws. For channel c, compute a_c = sum(w_c*a)/sum(w_c) and b_c = sum(w_c*b)/sum(w_c). These averages approximate spectral transport. Check the resulting channel transmission curves at 1, 5 and 10 m against the weighted full-spectrum transmission, since averaging coefficients and exponentiating them do not generally commute. Record that approximation error.

### Independent equation checks

1. Match the unattenuated reference image, camera framing, and linear exposure. In a separate absorption-only calibration, compare both renderers with Beer–Lambert transmission T = exp(-a*l) for known water path lengths. Check surface-to-target attenuation separately from the 1 m target-to-camera leg.
2. Check the single-scattering calculation on a homogeneous segment with a known, constant in-scattering source S and a black background. Its analytic result is L = S*(1-exp(-sigma_t*l))/sigma_t. Compare first-order scattering where it can be isolated, or check convergence toward the first-order result as the medium becomes optically thin. This probes the haze term independently of the turtle texture.
3. Run the turtle comparison once with the same RGB coefficients in both engines. Use a channel-by-channel Mitsuba control if needed to preserve the intended coefficients. Then compare those results with the full spectral Mitsuba render. The shared RGB comparison isolates differences in the rendering model, and the Mitsuba RGB-to-spectral comparison quantifies the cost of reducing the CVAE curves to RGB.

### Decide which approach better serves the current renders

For each draw and depth, save matched image panels and calculate mean linear luminance and mean linear RGB in the existing shell and sand regions. Compare shell contrast using C = 1 - L_shell/L_sand, the 5-to-10 m luminance ratio, and the change in contrast. Check representative cases with extra Mitsuba seeds and finer Unreal integration steps so that sampling error and numerical integration error are visible in the comparison.

A renderer must pass the optical calibration before its turtle images are used to compare models. For the current turtle use case, report which approach preserves the size and direction of the predicted color and contrast changes across both types and depths. Use spectral Mitsuba as the comparison reference for the full scene while reporting the independent equation checks separately. If the two approaches disagree beyond numerical uncertainty and the analytic cases do not resolve the difference, report the discrepancy as unresolved. Real-photograph accuracy would require matched water and lighting measurements.

## Deliverables for the implementation

Save the paired spectral and RGB inputs, the Unreal material settings, the calibration record, linear outputs, comparison panels and per-draw metrics together. Preserve the 20-case manifest for exact reproducibility. This stage is planned only.

- [Existing Mitsuba scene](../absorption_only/compare_turtle_full_spectrum.py)
- [Stage 7 Type III model evaluation](stage_07_shared_source_cvae/README.md)
- [Stage 8 Type II decoder evaluation](stage_08_frozen_source_decoder/README.md)
- [Epic post-process materials](https://dev.epicgames.com/documentation/unreal-engine/post-process-materials-in-unreal-engine)
- [Epic Single Layer Water](https://dev.epicgames.com/documentation/unreal-engine/single-layer-water-shading-model-in-unreal-engine)
- [Epic measurement units](https://dev.epicgames.com/documentation/unreal-engine/units-of-measurement-in-unreal-engine)

