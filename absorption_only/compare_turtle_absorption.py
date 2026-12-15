"""Compare reference absorption and CVAE absorption in the same Mitsuba scene."""
import csv

import numpy as np
from PIL import Image, ImageDraw

from render_turtle_pilot import OUT, interpolate, render, to_display

# Solonenko & Mobley (2015), Tables 5 and 6, doi:10.1364/AO.54.005392.
REFERENCE = {
    "II": {"a450": 0.0241, "a550": 0.0622, "a650": 0.334},
    "III": {"a450": 0.0388, "a550": 0.0646, "a650": 0.336},
}


def main():
    with (OUT / "absorption_generated_spectra.csv").open(newline="") as file:
        generated = {row["type"]: row for row in csv.DictReader(file) if row["draw"] == "0"}

    for depth in (5, 10):
        canvas = Image.new("RGB", (920, 658), "#f4f5f7")
        labels = ImageDraw.Draw(canvas)
        color = "#17232e"
        labels.text((10, 10), f"{depth} m | Same Mitsuba scene, area light and 1,024 samples per pixel", fill=color)
        for index, water_type in enumerate(("II", "III")):
            reference = dict(REFERENCE[water_type], type=water_type, draw="0")
            fixed = render(reference, depth, samples_per_pixel=1024, area_light=True,
                           output_tag="fixed")
            cvae = to_display(np.load(OUT / f"linear_{water_type}_0_{depth}m_1024spp_area.npy"))
            y = 32 + index * 310
            labels.text((10, y), f"Type {water_type} | Fixed Solonenko–Mobley absorption", fill=color)
            labels.text((464, y), f"Type {water_type} | CVAE absorption, draw 0", fill=color)
            canvas.paste(fixed, (10, y + 18))
            canvas.paste(cvae, (464, y + 18))
            values = [interpolate(generated[water_type], wave) for wave in (450, 550, 650)]
            print(f"{depth} m, Type {water_type}, CVAE absorption (450/550/650): {values}",
                  flush=True)
        canvas.save(OUT / f"turtle_fixed_vs_cvae_{depth}m.png")


if __name__ == "__main__":
    main()
