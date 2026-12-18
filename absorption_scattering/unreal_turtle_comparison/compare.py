"""Assemble only complete paired comparisons from the renderers' linear output."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUT = Path(__file__).resolve().parent / "results"
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])
SHELL = np.s_[52:69, 65:97]
SAND = np.s_[105:121, 183:206]


def image(linear):
    linear = np.clip(linear, 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear**(1 / 2.4) - 0.055)
    return Image.fromarray(np.rint(srgb * 255).astype("uint8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unreal-results", type=Path, default=Path("D:/UnrealTurtle/TurtleOptics/results"))
    parser.add_argument("--pilot", action="store_true", help="Compare draw zero for the four type/depth cases")
    args = parser.parse_args()
    output = OUT / "pilot" if args.pilot else OUT
    output.mkdir(exist_ok=True)
    manifest = json.loads((OUT / "matched_water_draws.json").read_text(encoding="utf-8"))
    calibration = json.loads((args.unreal_results / "unreal_calibration.json").read_text(encoding="utf-8"))
    if len(calibration) != 6 or any(not row["max_relative_error"] <= 0.004 for row in calibration):
        raise RuntimeError("Unreal calibration must pass before building a paired comparison")
    width, height = manifest["width"], manifest["height"]
    dry_mitsuba = np.load(OUT / "mitsuba_rgb/Mitsuba_unattenuated.npy")
    dry_unreal = np.fromfile(args.unreal_results / "Unreal_unattenuated.rgb32", dtype="<f4").reshape(height, width, 3)
    dry_difference = np.abs(dry_mitsuba - dry_unreal)
    dry_stats = dict(linear_rgb_mae=float(dry_difference.mean()),
                     reference_luminance=float((dry_mitsuba @ LUMINANCE).mean()),
                     unreal_luminance=float((dry_unreal @ LUMINANCE).mean()))
    (output / "unattenuated_check.json").write_text(json.dumps(dry_stats, indent=2), encoding="utf-8")
    dry_panel = Image.new("RGB", (width * 2 + 6, height + 2))
    dry_panel.paste(image(dry_mitsuba), (0, 0))
    dry_panel.paste(image(dry_unreal), (width + 6, 0))
    dry_panel.save(output / "unattenuated_check.png")
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    metrics = []
    if args.pilot:
        montage = Image.new("RGB", (152 + 3 * (width + 6), 33 + 4 * (height + 8)), "white")
        montage_pen = ImageDraw.Draw(montage)
        for i, method in enumerate(("Unreal RGB", "Mitsuba RGB", "Mitsuba spectral")):
            montage_pen.text((152 + i * (width + 6), 7), method, font=font, fill="black")
    for depth in manifest["depths_m"]:
        for kind in ("II", "III"):
            methods = ("Mitsuba spectral", "Mitsuba RGB", "Unreal RGB")
            panel = Image.new("RGB", (152 + 5 * (width + 6), 46 + 3 * (height + 8)), "white")
            pen = ImageDraw.Draw(panel)
            pen.text((8, 7), f"Type {kind} | {depth} m water depth | 1 m camera range", font=font, fill="black")
            for entry in manifest["draws"]:
                if entry["type"] != kind or (args.pilot and entry["draw"] != 0):
                    continue
                draw = entry["draw"]
                stem = f"Type_{kind}_{depth:02d}m_draw{draw}"
                spectral = np.load(OUT / f"mitsuba/{stem}.npy")
                rgb = np.load(OUT / f"mitsuba_rgb/{stem}.npy")
                unreal = np.fromfile(args.unreal_results / f"{stem}.rgb32", dtype="<f4").reshape(height, width, 3)
                for method, linear in zip(methods, (spectral, rgb, unreal)):
                    if linear.shape != (height, width, 3) or not np.isfinite(linear).all():
                        raise RuntimeError(f"Invalid {method} input for {stem}")
                    luminance = linear @ LUMINANCE
                    shell, sand = luminance[SHELL].mean(), luminance[SAND].mean()
                    metrics.append(dict(type=kind, depth_m=depth, draw=draw, renderer=method,
                                        linear_luminance=float(luminance.mean()),
                                        shell_luminance=float(shell), sand_luminance=float(sand),
                                        shell_contrast=float(1 - shell / sand),
                                        linear_rgb_mae_vs_mitsuba_rgb=float(np.abs(linear - rgb).mean()),
                                        linear_rgb_mae_vs_mitsuba_spectral=float(np.abs(linear - spectral).mean())))
                if args.pilot:
                    row = list(manifest["depths_m"]).index(depth) * 2 + (kind == "III")
                    y = 33 + row * (height + 8)
                    montage_pen.text((8, y + height // 2 - 8), f"Type {kind} | {depth} m", font=font, fill="black")
                    for i, linear in enumerate((unreal, rgb, spectral)):
                        montage.paste(image(linear), (152 + i * (width + 6), y))
                    continue
                x = 152 + draw * (width + 6)
                pen.text((x, 27), f"Draw {draw}", font=font, fill="black")
                for i, (method, linear) in enumerate(zip(methods, (spectral, rgb, unreal))):
                    y = 46 + i * (height + 8)
                    if draw == 0:
                        pen.text((8, y + height // 2 - 8), method, font=font, fill="black")
                    panel.paste(image(linear), (x, y))
            if not args.pilot:
                panel.save(output / f"paired_{kind}_{depth:02d}m.png")
    if args.pilot:
        montage.save(output / "pilot_comparison.png")
        (output / "unreal_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    with (output / "paired_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


if __name__ == "__main__":
    main()
