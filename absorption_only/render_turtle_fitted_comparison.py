"""Render fitted Type II draws and compare them with the original turtle series."""
import csv
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import compare_turtle_full_spectrum as scene
from compare_turtle_water_depth import OUT as DEPTH_DIR
from fit_absorption_samplers import draw, load_model

OUTPUT = DEPTH_DIR / "fitted_sampler_comparison"
DEPTHS = range(1, 11)


def old_image(kind, depth, label):
    directory = DEPTH_DIR if depth in (5, 10) else DEPTH_DIR / "metre_series"
    with Image.open(directory / f"{kind}_{depth}m_{label}.png") as image:
        assert image.size == (scene.W, scene.H)
        return image.convert("RGB")


def fitted_curves():
    project = scene.ROOT
    model, checkpoint = load_model(project / "models/absorption_cvae_low_mae.pt")
    params = json.loads((project / "models/absorption_cvae_low_mae_samplers.json").read_text())["II"]
    generator = torch.Generator().manual_seed(scene.SEED)
    mean = torch.tensor(params["mean"])
    chol = torch.tensor(params["cholesky"])
    noise = torch.randn(5, len(mean), generator=generator)
    with torch.inference_mode():
        curves = draw(model, checkpoint, 0, mean + noise @ chol.T)
    return checkpoint["waves"], curves.numpy()


def render_new(waves, curve, depth, index):
    output = OUTPUT / f"II_{depth:02}m_fitted_draw_{index}.png"
    key = OUTPUT / f"II_{depth:02}m_fitted_draw_{index}.npy"
    if not key.exists():
        medium_scene = scene.scene(waves, curve, depth, surface_depth=True)
        linear = np.asarray(scene.mi.render(medium_scene, seed=scene.SEED, spp=scene.SPP)).copy()
        assert np.isfinite(linear).all() and linear.max() > 0
        temp = key.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.save(file, linear)
        temp.replace(key)
    linear = np.load(key)
    bitmap = scene.mi.Bitmap(linear).convert(scene.mi.Bitmap.PixelFormat.RGB, scene.mi.Struct.Type.UInt8, True)
    image = Image.fromarray(np.asarray(bitmap))
    image.save(output)
    return image, float((linear @ [.2126, .7152, .0722]).mean())


def main():
    OUTPUT.mkdir(exist_ok=True)
    waves, curves = fitted_curves()
    with (OUTPUT / "type_II_fitted_spectra.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["type", "draw", *[f"a{wave}" for wave in waves]])
        writer.writerows(["II", i, *curve.tolist()] for i, curve in enumerate(curves))
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 17)
    step_x, step_y = scene.W + 6, scene.H + 6
    paired = {}
    luminance = []
    for depth in (5, 10, *(d for d in DEPTHS if d not in (5, 10))):
        canvas = Image.new("RGB", (90 + 6 * step_x, 36 + 4 * step_y), "white")
        pen = ImageDraw.Draw(canvas)
        for index, heading in enumerate(("Fixed reference", *(f"Draw {i}" for i in range(5)))):
            pen.text((90 + index * step_x, 8), heading, font=font, fill="black")
        for row, label in enumerate(("II pilot", "II fitted", "III pilot", "III reused")):
            pen.text((6, 36 + row * step_y + 53), label, font=font, fill="black")
        for col, label in enumerate(("Fixed", *(f"Draw{i}" for i in range(5)))):
            before = old_image("II", depth, label)
            type_iii = old_image("III", depth, label)
            if col:
                after, brightness = render_new(waves, curves[col-1], depth, col-1)
                luminance.append([depth, col-1, brightness])
            else:
                after = before
            for row, picture in enumerate((before, after, type_iii, type_iii)):
                canvas.paste(picture, (90 + col * step_x, 36 + row * step_y))
        path = OUTPUT / f"paired_{depth:02}m.png"
        canvas.save(path)
        paired[depth] = path
        print(f"Finished {depth} m", flush=True)
    pages = []
    for depth in DEPTHS:
        with Image.open(paired[depth]) as panel:
            page = Image.new("RGB", (panel.width, panel.height + 45), "white")
            ImageDraw.Draw(page).text((8, 8), f"Turtle at {depth} m water depth", font=font, fill="black")
            page.paste(panel, (0, 45))
            pages.append(page)
    pdf = OUTPUT / "turtle_pilot_vs_fitted_1-10m.pdf"
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:], resolution=150, quality=95)
    assert b"/Count 10" in pdf.read_bytes()
    with (OUTPUT / "type_II_fitted_luminance.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["depth_m", "draw", "mean_linear_luminance"])
        writer.writerows(sorted(luminance))
    assert len(luminance) == 50


if __name__ == "__main__":
    main()
