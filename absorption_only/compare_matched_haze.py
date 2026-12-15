"""Compare the RSUIGM veil and Mitsuba under matched optical inputs."""
import csv
import json

import numpy as np
from PIL import Image, ImageDraw

from render_turtle_pilot import OUT, interpolate, render, to_display


def main():
    with (OUT / "absorption_generated_spectra.csv").open(newline="") as file:
        spectra = {row["type"]: row for row in csv.DictReader(file) if row["draw"] == "0"}
    scattering = np.array([0.153, 0.173, 0.183])
    samples_per_calibration = 512
    measurements = {}
    for depth in (5, 10):
        figure = Image.new("RGB", (920, 658), "#f4f5f7")
        labels = ImageDraw.Draw(figure)
        color = "#17232e"
        labels.text((10, 10), f"{depth} m | Shared absorption, scattering and calibrated direct illumination", fill=color)
        for index, water_type in enumerate(("II", "III")):
            row = spectra[water_type]
            beta = scattering + [interpolate(row, w) for w in (650, 550, 450)]
            options = dict(area_light=True, extinction_only=True, linear=True)
            direct = render(row, depth, samples_per_calibration,
                            output_tag="haze_direct", **options)
            white = render(row, depth, samples_per_calibration,
                           output_tag="haze_white_direct", white_target=True, **options)
            full = np.load(OUT / f"linear_{water_type}_0_{depth}m_1024spp_area.npy")
            height, width = direct.shape[:2]
            # Camera uses a 44 degree horizontal field of view and a flat
            # target at z=1. Use pixel-center distances for the analytic veil.
            scale = 2 * np.tan(np.deg2rad(44 / 2)) / width
            x = (np.arange(width) + 0.5 - width / 2) * scale
            y = (np.arange(height) + 0.5 - height / 2) * scale
            distance = np.sqrt(1 + x[None, :]**2 + y[:, None]**2)[..., None]
            # White direct render gives E(d)*exp(-beta*z) in normalized
            # white-target units. Undo that LOS loss in RSUIGM Eq. 18.
            veil = white * (scattering / beta) * np.expm1(beta * distance)
            matched = direct + veil
            np.save(OUT / f"linear_rsuigm_matched_{water_type}_{depth}m.npy", matched)
            # Use a flat sand region, away from the target's frame edges.
            roi = np.s_[210:240, 365:410]
            measurements[f"{water_type}_{depth}m"] = {
                "direct_rgb_mean": direct[roi].mean(axis=(0, 1)).tolist(),
                "equation_veil_rgb_mean": veil[roi].mean(axis=(0, 1)).tolist(),
                "mitsuba_minus_direct_rgb_mean": (full - direct)[roi].mean(axis=(0, 1)).tolist(),
            }
            top = 32 + index * 310
            for left, label, panel in (
                (10, "RSUIGM veil with matched direct light", matched),
                (464, "CVAE + Mitsuba volume scattering", full),
            ):
                labels.text((left, top), f"Type {water_type} | {label}", fill=color)
                figure.paste(to_display(panel), (left, top + 18))
            print(f"Completed {water_type} at {depth} m", flush=True)
        figure.save(OUT / f"turtle_matched_haze_{depth}m.png")
    settings = {
        "shared_scattering_rgb_per_m": scattering.tolist(),
        "absorption": "Saved CVAE draw 0 for each type, evaluated at 650/550/450 nm",
        "lighting": "Same 4 m by 4 m Mitsuba panel and geometry for direct calibration and full renders",
        "calibration_samples_per_pixel": samples_per_calibration,
        "full_mitsuba_samples_per_pixel": 1024,
        "equation_variant": "Equation 18/19 veil using white-target calibrated E(d) and Mitsuba direct component",
        "roi_xy_bounds": [365, 210, 410, 240],
        "roi_linear_rgb": measurements,
    }
    (OUT / "turtle_matched_haze_settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
