# Spectral underwater comparison

Both engines use draw 0 for each Jerlov type from the existing matched-water manifest. The camera sits 1 m from a flat photo target at 5 m or 10 m below the water surface. The models share the absorption and total scattering spectra, the Henyey–Greenstein phase parameter (0.9), a flat spectrum of illumination from above, and a common display transform. The sea stars and amphora are cropped to the shared frame. The amphora retains its museum background.

Unreal Editor runs the custom multiple scattering material at 30 midpoint wavelengths between 405 and 683 nm. Each pass computes three independent wavelength samples, using the three render channels as storage. It uses 1,024 paths per pixel per wavelength. Python integrates the wavelength renders with the CIE 1931 color matching functions and converts the result to linear sRGB. The wavelength textures use Mitsuba's sRGB reflectance reconstruction, quantized to 8 bits per wavelength.

Mitsuba uses `cuda_ad_spectral` with `volpath` and 1,024 samples per pixel. Its spectral integrator samples wavelengths during path tracing, so it will have a different noise pattern. Both simulations infer surface reflectance from ordinary RGB photographs and use a flat scene. The comparison shows differences between renderers under matched inputs.

Run `render.py prepare`, launch the generated `editor/SpectralSubjects.uproject` in Unreal Editor with `-ExecutePythonScript=<absolute path to render_unreal.py> -AllowCommandletRendering -D3D11 -Unattended`, and run `render.py mitsuba`. Then run `render.py panel` to assemble the PNGs.
