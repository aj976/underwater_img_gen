"""Prepare matched spectral inputs, render Mitsuba, and assemble the panels."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import mitsuba as mi
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUT = HERE / "output"
UE = HERE / "editor"
sys.path.insert(0, str(PROJECT / "absorption_only"))
from compare_turtle_full_spectrum import scene

MANIFEST = json.loads((HERE.parent / "results/matched_water_draws.json").read_text())
W, H = MANIFEST["width"], MANIFEST["height"]
SUBJECTS = {
    "turtle": ("Turtle", PROJECT / "input_image.jpg"),
    "sea_stars": ("Sea stars on sand", PROJECT / "data/new_source_images/sea_stars_on_sand.jpg"),
    "amphora": ("Shipwreck amphora", PROJECT / "data/new_source_images/amphora.jpg"),
}
ROWS = [(t, d) for d in (5, 10) for t in ("II", "III")]
DRAWS = {draw["type"]: draw for draw in MANIFEST["draws"] if draw["draw"] == 0}


def stem(subject, kind, depth):
    return f"{subject}_{kind}_{depth:02d}m"


def prepare():
    mi.set_variant("scalar_spectral")
    UE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    shutil.copyfile(HERE.parent / "unreal/TurtleOptics.uproject", UE / "SpectralSubjects.uproject")
    shader = (HERE.parent / "unreal/turtle_optics.hlsl").read_text()
    shader = shader.replace("sky[channel] * sum / 128.0", "2.0 * sum / 128.0")
    (UE / "transport.hlsl").write_text(shader)
    edges = np.linspace(405, 683, 31)
    wavelengths = (edges[:-1] + edges[1:]) * .5
    xyz = np.array([mi.cie1931_xyz(float(w)) for w in wavelengths])
    rgb_matrix = np.array([mi.xyz_to_srgb(mi.Color3f(*v)) for v in np.eye(3)])
    full_y = np.array([mi.cie1931_y(w) for w in range(360, 831)])
    weights = (xyz @ rgb_matrix) * np.diff(edges)[:, None] / np.trapezoid(full_y)
    for key, (_, path) in SUBJECTS.items():
        source = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        source = ImageOps.fit(source, (W * 2, H * 2), method=Image.Resampling.LANCZOS) if key != "turtle" else source
        source.save(OUT / f"{key}_source.png")
        ImageOps.flip(source).save(OUT / f"{key}_mitsuba_texture.png")
        pixels = np.asarray(source)
        # Match Mitsuba's sRGB reflectance reconstruction for the photo.
        srgb, inverse = np.unique(pixels.reshape(-1, 3), axis=0, return_inverse=True)
        v = srgb / 255.
        linear = np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
        coefficients = np.array([mi.srgb_model_fetch(mi.Color3f(*rgb)) for rgb in linear])
        coefficients = coefficients[inverse].reshape(source.height, source.width, 3)
        for group, triplet in enumerate(wavelengths.reshape(-1, 3)):
            a, b, c = (coefficients[..., i, None] for i in range(3))
            with np.errstate(invalid="ignore"):
                value = (a * triplet + b) * triplet + c
                reflectance = .5 + .5 * value / np.hypot(value, 1)
            reflectance = np.where(np.isposinf(value), 1, np.where(np.isneginf(value), 0, reflectance))
            Image.fromarray(np.uint8(np.round(reflectance * 255))).save(UE / f"{key}_{group:02d}.png")
    settings = dict(width=W, height=H, g=MANIFEST["g"], subjects=list(SUBJECTS), rows=ROWS,
                    wavelengths=wavelengths.tolist(), rgb_weights=weights.tolist(), batches=8,
                    optics={kind: {
                        key: np.interp(wavelengths, draw[axis], draw[values]).tolist()
                        for key, axis, values in (
                            ("absorption", "absorption_nm", "absorption_per_m"),
                            ("scattering", "scattering_nm", "scattering_per_m"))
                    } for kind, draw in DRAWS.items()})
    (UE / "settings.json").write_text(json.dumps(settings, indent=2))


def mitsuba():
    mi.set_variant("cuda_ad_spectral")
    for key in SUBJECTS:
        for kind, depth in ROWS:
            path = OUT / f"{stem(key, kind, depth)}_mitsuba.npy"
            if path.exists():
                continue
            record = DRAWS[kind]
            desc = scene(record["absorption_nm"], record["absorption_per_m"], depth, surface_depth=True,
                         scattering=(record["scattering_nm"], record["scattering_per_m"]), describe_only=True)
            desc["target"]["bsdf"]["reflectance"]["filename"] = str(OUT / f"{key}_mitsuba_texture.png")
            desc["integrator"]["rr_depth"] = 8
            frames = [np.asarray(mi.render(mi.load_dict(desc), spp=256, seed=20261214 + batch)).copy()
                      for batch in range(4)]
            frame = np.mean(frames, axis=0)
            if frame.shape != (H, W, 3) or not np.isfinite(frame).all() or frame.max() <= 0:
                raise RuntimeError(path.name)
            np.save(path, frame)
            print(f"Saved {path.name}", flush=True)


def panel():
    settings = json.loads((UE / "settings.json").read_text())
    weights = np.asarray(settings["rgb_weights"])
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 20)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 26)
    combined = Image.new("RGB", (860 * 3, 960), "white")
    for index, (key, (name, _)) in enumerate(SUBJECTS.items()):
        card = Image.new("RGB", (860, 960), "white")
        ink = ImageDraw.Draw(card)
        ink.text((16, 12), name, font=title, fill="black")
        for x, label in ((124, "Unreal spectral bands"), (490, "Mitsuba spectral")):
            ink.text((x, 51), label, font=font, fill="black")
        for i, (kind, depth) in enumerate(ROWS):
            prefix = stem(key, kind, depth)
            y = 82 + i * 219
            ink.text((16, y + 81), f"Type {kind}\n{depth} m", font=font, fill="black")
            cache = UE / "frames_bound" / f"{prefix}.rgb32"
            spectral = np.fromfile(cache, dtype="<f4").reshape(10, H, W, 3).transpose(1, 2, 0, 3)
            unreal = spectral.reshape(H, W, -1) @ weights
            for x, method, linear in (
                (124, "unreal", unreal), (490, "mitsuba", np.load(OUT / f"{prefix}_mitsuba.npy"))
            ):
                if not np.isfinite(linear).all() or linear.max() <= 0:
                    raise RuntimeError(f"Invalid {prefix} {method}")
                v = np.clip(linear, 0, 1)
                rgb = np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)
                image = Image.fromarray(np.uint8(np.round(rgb * 255)))
                image.save(OUT / f"{prefix}_{method}.png")
                card.paste(image.resize((336, 213), Image.Resampling.LANCZOS), (x, y))
        card.save(OUT / f"{key}_spectral_comparison.png")
        combined.paste(card, (860 * index, 0))
    combined.save(OUT / "all_subjects_spectral_comparison.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("prepare", "mitsuba", "panel"))
    globals()[cli.parse_args().step]()
