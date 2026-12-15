"""Render and package the actual-depth turtle series, including the existing 5/10 m runs."""
import csv
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import compare_turtle_full_spectrum as pilot
from compare_turtle_water_depth import OUT

def absorption_curves(kind, rows):
    w = np.r_[405, np.arange(425, 676, 25), 683]
    fixed = np.interp(w, np.arange(400, 701, 25), pilot.REFERENCE[kind])
    yield "Fixed", w, fixed
    for row in sorted((r for r in rows if r["type"] == kind), key=lambda r: int(r["draw"])):
        bands = sorted(int(k[1:]) for k in row if k.startswith("a"))
        yield "Draw" + row["draw"], bands, [float(row[f"a{k}"]) for k in bands]

def main():
    with (pilot.ROOT / "outputs/absorption_generated_spectra.csv").open() as f:
        samples = list(csv.DictReader(f))
    series = OUT / "metre_series"
    series.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    files = []
    for kind in ("II", "III"):
        curves = list(absorption_curves(kind, samples))
        assert [c[0] for c in curves] == ["Fixed"] + [f"Draw{i}" for i in range(5)]
        panel = Image.new("RGB", (76+6*(pilot.W+5), 75+10*(pilot.H+5)), "white")
        pen = ImageDraw.Draw(panel)
        pen.text((10, 4), f"Jerlov Type {kind} | Water depth | Camera range 1 m", font=font, fill="black")
        for col, (label, _, _) in enumerate(curves):
            pen.text((76+col*(pilot.W+5), 42), label.replace("Draw","CVAE draw "), font=font, fill="black")
        for depth in range(1, 11):
            y = 75+(depth-1)*(pilot.H+5)
            pen.text((12,y+60), f"{depth} m", font=font, fill="black")
            for col, (label, bands, values) in enumerate(curves):
                name = f"{kind}_{depth}m_{label}.png"
                path = (OUT if depth in (5,10) else series) / name
                if not path.exists():
                    scene = pilot.scene(bands, values, depth, surface_depth=True)
                    linear = np.asarray(pilot.mi.render(scene, seed=pilot.SEED, spp=pilot.SPP))
                    assert np.isfinite(linear).all() and linear.max() > 0
                    bitmap = pilot.mi.Bitmap(linear).convert(pilot.mi.Bitmap.PixelFormat.RGB, pilot.mi.Struct.Type.UInt8, True)
                    temp = path.with_suffix(".tmp")
                    Image.fromarray(np.asarray(bitmap)).save(temp, format="PNG")
                    temp.replace(path)
                with Image.open(path) as image:
                    assert image.size == (pilot.W,pilot.H)
                    panel.paste(image, (76+col*(pilot.W+5),y))
                files.append((path, f"Type_{kind}/{name}"))
            print(f"Verified Type {kind}, {depth} m", flush=True)
        panel.save(series / f"Type_{kind}_1-10m.png")
    with ZipFile(series / "turtle_1-10m.zip","w") as archive:
        for path, name in files:
            archive.write(path, name)
        assert len(archive.namelist()) == 120
    with ZipFile(series / "turtle_1-10m.zip") as archive:
        assert archive.testzip() is None
if __name__ == "__main__":
    main()
