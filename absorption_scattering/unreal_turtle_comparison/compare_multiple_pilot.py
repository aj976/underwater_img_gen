"""Compare the four original, multiple-scattered, and reference turtle pilots."""
import csv
import json
from pathlib import Path
from statistics import stdev
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare import LUMINANCE, OUT, SAND, SHELL, image


UNREAL = Path("D:/UnrealTurtle/TurtleOptics")
OLD = UNREAL / "pilot_results"
NEW = UNREAL / "pilot_multiple_results"


def main():
    manifest = json.loads((OUT / "matched_water_draws.json").read_text(encoding="utf-8"))
    width, height = manifest["width"], manifest["height"]
    output = OUT / "pilot_multiple"
    output.mkdir(exist_ok=True)
    calibration = json.loads((NEW / "unreal_calibration.json").read_text(encoding="utf-8"))
    if len(calibration) != 6 or any(not row["max_relative_error"] <= 0.004 for row in calibration):
        raise RuntimeError("Unreal calibration failed")

    def read_unreal(directory, stem):
        return np.fromfile(directory / f"{stem}.rgb32", dtype="<f4").reshape(height, width, 3)

    names = ("Unreal original", "Unreal multiple scattering", "Mitsuba RGB", "Mitsuba spectral")
    panel = Image.new("RGB", (145 + 4 * (width + 6), 32 + 4 * (height + 8)), "white")
    pen = ImageDraw.Draw(panel)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    for i, name in enumerate(names):
        pen.text((145 + i * (width + 6), 7), name, font=font, fill="black")
    rows = []
    image_metrics = []
    for depth in manifest["depths_m"]:
        for water_type in ("II", "III"):
            stem = f"Type_{water_type}_{depth:02d}m_draw0"
            frames = (
                read_unreal(OLD, stem), read_unreal(NEW, stem),
                np.load(OUT / f"mitsuba_rgb/{stem}.npy"), np.load(OUT / f"mitsuba/{stem}.npy"),
            )
            metadata = json.loads((NEW / f"{stem}.json").read_text(encoding="utf-8"))
            batch_means = metadata["batch_mean_luminances"]
            for frame in frames:
                if frame.shape != (height, width, 3) or not np.isfinite(frame).all():
                    raise RuntimeError(f"Invalid image for {stem}")
            old, new, rgb, spectral = [float((frame @ LUMINANCE).mean()) for frame in frames]
            reference = frames[2]
            reference_y = reference @ LUMINANCE
            reference_contrast = 1 - reference_y[SHELL].mean() / reference_y[SAND].mean()
            for method, frame, mean_y in zip(("Original Unreal", "Updated Unreal"), frames[:2], (old, new)):
                y = frame @ LUMINANCE
                contrast = 1 - y[SHELL].mean() / y[SAND].mean()
                image_metrics.append({
                    "type": water_type, "depth_m": depth, "draw": 0, "method": method,
                    "linear_rgb_mae": float(np.abs(frame - reference).mean()),
                    "mean_luminance_error_percent": 100 * (mean_y / rgb - 1),
                    "shell_contrast": contrast,
                    "mitsuba_rgb_shell_contrast": reference_contrast,
                    "absolute_shell_contrast_error_pp": 100 * abs(contrast - reference_contrast),
                })
            if not np.isclose(new, np.mean(batch_means), rtol=1e-6):
                raise RuntimeError(f"Batch metadata does not match the output for {stem}")
            rows.append({
                "type": water_type, "depth_m": depth, "draw": 0,
                "original_unreal_luminance": old, "multiple_unreal_luminance": new,
                "mitsuba_rgb_luminance": rgb, "mitsuba_spectral_luminance": spectral,
                "new_vs_mitsuba_rgb_percent": 100 * (new / rgb - 1),
                "brightness_gap_closed_percent": 100 * (new - old) / (rgb - old),
                "new_luminance_standard_error": stdev(batch_means) / np.sqrt(len(batch_means)),
                "paths_per_pixel_per_channel": metadata["paths_per_pixel_per_channel"],
            })
            y = 32 + (len(rows) - 1) * (height + 8)
            pen.text((8, y + height // 2 - 9), f"Type {water_type} | {depth} m", font=font, fill="black")
            for i, frame in enumerate(frames):
                panel.paste(image(frame), (145 + i * (width + 6), y))

    panel.save(output / "turtle_multiple_scattering_pilots.png")
    with (output / "brightness.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "image_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(image_metrics[0]))
        writer.writeheader()
        writer.writerows(image_metrics)
    shutil.copyfile(NEW / "unreal_calibration.json", output / "unreal_calibration.json")
    dry_old, dry_new = (read_unreal(d, "Unreal_unattenuated") for d in (OLD, NEW))
    dry_stats = {
        "original_unreal_luminance": float((dry_old @ LUMINANCE).mean()),
        "multiple_unreal_luminance": float((dry_new @ LUMINANCE).mean()),
    }
    (output / "unattenuated_check.json").write_text(json.dumps(dry_stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
