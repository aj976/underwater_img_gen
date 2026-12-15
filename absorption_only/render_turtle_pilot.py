"""Render the supplied image as a flat underwater target using Mitsuba."""
import csv
import json
from pathlib import Path

import mitsuba as mi
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
mi.set_variant("scalar_rgb")
TEXTURE = OUT / "input_texture_oriented.png"
ImageOps.flip(Image.open(ROOT.parent / "input_image.jpg").convert("RGB")).save(TEXTURE)


def interpolate(row, wave):
    points = sorted((int(name[1:]), float(value)) for name, value in row.items()
                    if name.startswith("a") and name[1:].isdigit())
    return float(np.interp(wave, [point[0] for point in points],
                           [point[1] for point in points]))


def render(row, depth, samples_per_pixel=128, *, area_light=False, output_tag="",
           extinction_only=False, white_target=False, linear=False):
    # RGB coefficient samples are an explicit approximation to spectral rendering.
    a = [interpolate(row, wave) for wave in (650, 550, 450)]
    s = [0.153, 0.173, 0.183]  # fixed W&H Type II example at RGB bands
    extinction = [x + y for x, y in zip(a, s)]
    albedo = [y / x for x, y in zip(extinction, s)]
    if extinction_only:
        albedo = [0.0, 0.0, 0.0]
    medium = {"type": "homogeneous", "sigma_t": {"type": "rgb", "value": extinction},
              "albedo": {"type": "rgb", "value": albedo},
              "phase": {"type": "hg", "g": 0.9}}
    transform = mi.ScalarTransform4f()
    if area_light:
        # Fixed source size and radiance across depths. Face the target.
        light = {
            "type": "rectangle",
            "to_world": transform.look_at(origin=[0, depth, 2], target=[0, 0, 0],
                                          up=[0, 0, 1]) @ transform.scale([2, 2, 1]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": 30.0}},
        }
    else:
        light = {"type": "point", "position": [0, depth, 2],
                 "intensity": {"type": "rgb", "value": 8.0 * (depth * depth + 4)}}
    reflectance = 1.0 if white_target else {"type": "bitmap", "filename": str(TEXTURE)}
    scene = mi.load_dict({
        "type": "scene",
        "integrator": {"type": "volpath", "max_depth": 8},
        "water": medium,
        "sensor": {"type": "perspective", "fov": 44,
                   "to_world": mi.ScalarTransform4f().look_at(origin=[0, 0, 1],
                        target=[0, 0, 0], up=[0, 1, 0]),
                   "medium": {"type": "ref", "id": "water"},
                   "film": {"type": "hdrfilm", "width": 446, "height": 283,
                            "rfilter": {"type": "box"}},
                   "sampler": {"type": "independent", "sample_count": samples_per_pixel}},
        "target": {"type": "rectangle", "to_world": mi.ScalarTransform4f().scale([0.4, 0.253, 1]),
                   "bsdf": {"type": "diffuse", "reflectance": reflectance}},
        "sunlight": light,
    })
    image = np.asarray(mi.render(scene, seed=20261214))
    # Common exposure across all depths. Preserve linear values for review.
    suffix = "" if samples_per_pixel == 128 else f"_{samples_per_pixel}spp"
    if area_light:
        suffix += "_area"
    if output_tag:
        suffix += f"_{output_tag}"
    np.save(OUT / f"linear_{row['type']}_{row['draw']}_{depth}m{suffix}.npy", image)
    return image if linear else to_display(image)


def to_display(image):
    srgb = np.where(image <= .0031308, 12.92 * image,
                    1.055 * np.maximum(image, 0) ** (1 / 2.4) - .055)
    return Image.fromarray(np.uint8(np.clip(srgb, 0, 1) * 255))


def main():
    with (OUT / "absorption_generated_spectra.csv").open(newline="") as file:
        generated = list(csv.DictReader(file))
    chosen = [next(row for row in generated if row["type"] == water_type and row["draw"] == "0")
              for water_type in ("II", "III")]
    comparison = Image.new("RGB", (446 * 3, 283 * 2 + 80), "white")
    draw = ImageDraw.Draw(comparison)
    settings = {"camera_target_distance_m": 1, "depths_m": [1, 5, 10],
                "scattering_rgb_m_inverse": [0.153, 0.173, 0.183],
                "phase_g": 0.9, "light": "point at (0, depth, 2), intensity 8*(depth^2+4) to compensate geometric spreading",
                "latent_draw": 0, "spectral_approximation": "RGB wavelengths 650, 550, 450 nm"}
    for row_index, row in enumerate(chosen):
        for col, depth in enumerate((1, 5, 10)):
            patch = render(row, depth)
            comparison.paste(patch, (446 * col, 40 + 283 * row_index))
            draw.text((446 * col + 8, 12 + 283 * row_index),
                      f"Type {row['type']} at {depth} m", fill="black")
    comparison.save(OUT / "turtle_absorption_pilot.png")
    (OUT / "turtle_absorption_pilot_settings.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    main()
