"""Compare saved 128-sample previews with new 512-sample renders."""
import csv
import argparse

import numpy as np
from PIL import Image, ImageDraw

from render_turtle_pilot import OUT, render, to_display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area-light", action="store_true",
                        help="Compare saved point-light 512 spp with area-light 1024 spp")
    parser.add_argument("--depth", type=int, choices=(5, 10))
    args = parser.parse_args()
    before_spp, after_spp = (512, 1024) if args.area_light else (128, 512)
    before_suffix = "_512spp" if args.area_light else ""
    name = "turtle_lighting_comparison" if args.area_light else "turtle_sampling_comparison"
    with (OUT / "absorption_generated_spectra.csv").open(newline="") as file:
        spectra = {(row["type"], row["draw"]): row for row in csv.DictReader(file)}
    for depth in ((args.depth,) if args.depth else (5, 10)):
        comparison = Image.new("RGB", (920, 658), "#f4f5f7")
        draw = ImageDraw.Draw(comparison)
        draw.text((10, 10), f"Turtle at {depth} m", fill="#17232e")
        for row_index, water_type in enumerate(("II", "III")):
            baseline = np.load(OUT / f"linear_{water_type}_0_{depth}m{before_suffix}.npy")
            before = to_display(baseline)
            after = render(spectra[water_type, "0"], depth, samples_per_pixel=after_spp,
                           area_light=args.area_light)
            y = 32 + row_index * 310
            before_label = f"Point light, {before_spp} samples per pixel"
            after_light = "Area light" if args.area_light else "Point light"
            after_label = f"{after_light}, {after_spp} samples per pixel"
            for x, label, panel in ((10, before_label, before), (464, after_label, after)):
                draw.text((x, y), f"Type {water_type}  |  {label}", fill="#17232e")
                comparison.paste(panel, (x, y + 18))
            print(f"Rendered Type {water_type} at {depth} m", flush=True)
        comparison.save(OUT / f"{name}_{depth}m.png")


if __name__ == "__main__":
    main()
