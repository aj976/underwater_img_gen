"""Render the Mitsuba control with Unreal's shared three-channel water and illumination."""
import csv
import json
from pathlib import Path
import sys

import mitsuba as mi
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "absorption_only"))
from compare_turtle_full_spectrum import scene


def rgb(values):
    return {"type": "rgb", "value": list(values)}


def render(record, depth, manifest):
    a = np.asarray(record["absorption_rgb_per_m"], dtype=float)
    b = np.asarray(record["scattering_rgb_per_m"], dtype=float)
    desc = scene(record["absorption_nm"], record["absorption_per_m"], depth,
                 surface_depth=True, describe_only=True)
    desc["water"]["sigma_t"] = rgb(a + b)
    desc["water"]["albedo"] = rgb(np.divide(b, a + b, out=np.zeros_like(b), where=a + b > 0))
    desc["sky"]["radiance"] = rgb([2.378, 1.898, 1.816])
    return np.asarray(mi.render(mi.load_dict(desc), spp=manifest["mitsuba_spp"],
                                seed=manifest["mitsuba_seed"]))


def main():
    mi.set_variant("scalar_rgb")
    manifest = json.loads((HERE / "results/matched_water_draws.json").read_text(encoding="utf-8"))
    out = HERE / "results/mitsuba_rgb"
    out.mkdir(exist_ok=True)
    empty = manifest["draws"][0] | {"absorption_rgb_per_m": [0, 0, 0], "scattering_rgb_per_m": [0, 0, 0]}
    work = [("Mitsuba_unattenuated", 5, empty)]
    for depth in manifest["depths_m"]:
        for entry in manifest["draws"]:
            stem = f"Type_{entry['type']}_{depth:02d}m_draw{entry['draw']}"
            work.append((stem, depth, entry))
    for stem, depth, entry in work:
        dest = out / f"{stem}.npy"
        if dest.exists():
            continue
        values = render(entry, depth, manifest)
        if not np.isfinite(values).all() or values.max() <= 0:
            raise RuntimeError(f"Invalid render for {stem}")
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.save(f, values)
        temp.replace(dest)
        print(f"RGB control ready: {stem}", flush=True)

    metrics = []
    expected_shape = (manifest["height"], manifest["width"], 3)
    for stem, depth, entry in work[1:]:
        row = dict(type=entry["type"], depth_m=depth, draw=entry["draw"])
        for label, directory in (("spectral", out.parent / "mitsuba"), ("rgb", out)):
            frame = np.load(directory / f"{stem}.npy")
            if frame.shape != expected_shape or not np.isfinite(frame).all():
                raise RuntimeError(f"Invalid {label} frame for {stem}")
            luminance = frame @ [0.2126, 0.7152, 0.0722]
            row[f"{label}_luminance"] = float(luminance.mean())
            row[f"{label}_shell_contrast"] = float(1 - luminance[52:69, 65:97].mean() / luminance[105:121, 183:206].mean())
        metrics.append(row)
    with (out.parent / "mitsuba_rgb_control_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Verified {len(metrics)} matched spectral and RGB frames", flush=True)


if __name__ == "__main__":
    main()
