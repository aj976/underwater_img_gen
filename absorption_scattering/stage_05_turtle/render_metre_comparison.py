"""Extend the saved Stage 5 comparisons to every metre and package them as a PDF."""
import json
import csv

import numpy as np

from PIL import Image, ImageDraw, ImageFont, ImageOps

from render_stage5 import FITTED, OLD, OUT, STAGES, render, renderer


def depth_panel(depth, conditions, font):
    column, row = renderer.W + 6, renderer.H + 7
    panel = Image.new("RGB", (138 + 5 * column, 64 + 4 * row), "white")
    label = ImageDraw.Draw(panel)
    label.text((8, 6), f"Turtle at {depth} m  |  Same absorption in each old/new image pair",
               font=font, fill="black")
    for index in range(5):
        label.text((138 + index * column, 36), f"Draw {index}", font=font, fill="black")
    for index, title in enumerate(("II old fixed", "II learned", "III old fixed", "III type mean")):
        label.text((8, 64 + index * row + 60), title, font=font, fill="black")
    for condition in conditions:
        kind, index = condition["type"], condition["draw"]
        before = (FITTED / f"II_{depth:02d}m_fitted_draw_{index}.png" if kind == "II"
                  else OLD / "metre_series" / f"III_{depth}m_Draw{index}.png")
        linear = render(condition, depth)
        assert linear.shape == (renderer.H, renderer.W, 3)
        bitmap = renderer.mi.Bitmap(linear).convert(
            renderer.mi.Bitmap.PixelFormat.RGB, renderer.mi.Struct.Type.UInt8, True
        )
        after = Image.fromarray(np.asarray(bitmap))
        after.save(OUT / f"type_{kind}_{depth:02d}m_draw{index}.png")
        x, y = 138 + index * column, 64 + (0 if kind == "II" else 2) * row
        with Image.open(before) as original:
            assert original.size == after.size
            panel.paste(original, (x, y))
        panel.paste(after, (x, y + row))
        print(f"{depth} m Type {kind} draw {index}", flush=True)
    return panel


def summary_page(size, font_path):
    page = Image.new("RGB", size, "white")
    pen = ImageDraw.Draw(page)
    ink, muted, teal = "#142c37", "#41606a", "#006b70"
    bold = str(ImageFont.truetype(font_path, 20).path).replace("segoeui.ttf", "segoeuib.ttf")
    title = ImageFont.truetype(bold, 37)
    section = ImageFont.truetype(bold, 23)
    body = ImageFont.truetype(font_path, 19)
    strong = ImageFont.truetype(bold, 19)
    small = ImageFont.truetype(font_path, 17)

    scores_path = STAGES / "stage_04c_nomad_weak_scattering/results/summary.csv"
    with scores_path.open(newline="", encoding="utf-8-sig") as file:
        scores = {(r["type"],r["method"]): float(r["joint_energy"]) for r in csv.DictReader(file)}
    methods = (
        ("deployed_fixed", "Existing absorption + shared fixed scattering"),
        ("deployed_type_mean", "Existing absorption + type-mean scattering"),
        ("empirical_pairs", "Resampled measured campaign pairs"),
        ("frozen_joint", "Frozen absorption + trained scattering decoder"),
        ("fine_tuned_joint", "Fine-tuned model with absorption-only encoder"),
        ("two_input_matched_sampler", "CVAE with absorption and scattering inputs"),
        ("nomad_weak_1pct", "Two-input CVAE + assigned NOMAD values at 1%"),
        ("nomad_weak_5pct", "Two-input CVAE + assigned NOMAD values at 5%"),
    )

    pen.text((34,24),"Why the turtle looks different",font=title,fill=ink)
    pen.text((36,78),"Jerlov Types II and III   |   Old versus new scattering   |   1–10 m water depth",
             font=body,fill=muted)
    pen.line((36,112,1250,112),fill="#b7d4d5",width=2)
    pen.text((36,130),"How we chose the scattering method",font=section,fill=teal)
    pen.text((36,166),"Joint energy score on held-out campaigns. Lower is better.",font=body,fill=ink)
    pen.text((36,205),"Method",font=strong,fill=ink)
    for kind,x in (("II",530),("III",620)):
        pen.text((x,205),f"Type {kind}",font=strong,fill=ink)
    for idx,(method,label) in enumerate(methods):
        y = 239+29*idx
        if idx%2==0:
            pen.rectangle((36,y-2,694,y+24),fill="#eef5f5")
        pen.text((43,y),label,font=small,fill=ink)
        for kind,x in (("II",535),("III",625)):
            chosen = (kind,method) in {("II","frozen_joint"),("III","deployed_type_mean")}
            pen.text((x,y),f"{scores[kind,method]:.3f}",font=strong if chosen else small,
                     fill=teal if chosen else ink)
    pen.multiline_text((36,482),"Two test campaigns per type. Both Type II campaigns came\n"
                       "from one cruise, so the scores support a pilot choice.",font=small,fill=muted,spacing=4)

    pen.text((725,130),"What the four rows show",font=section,fill=teal)
    rows = (
        ("1   II old fixed", "Five Type II absorption draws with the original shared\nscattering curve."),
        ("2   II learned", "The same draws, each with its own curve from the separately\ntrained scattering decoder. This scored best for Type II."),
        ("3   III old fixed", "Five Type III absorption draws with the same original\nshared scattering curve."),
        ("4   III type mean", "The same draws with one curve averaged from six Type III\ncampaigns. This scored best for Type III."),
    )
    for idx,(name,explanation) in enumerate(rows):
        y = 171+87*idx
        pen.text((725,y),name,font=strong,fill=ink)
        pen.multiline_text((725,y+26),explanation,font=small,fill=muted,spacing=3)

    pen.rectangle((36,548,1250,628),fill="#e3f2ef")
    pen.text((48,556),"What changed at 10 m",font=strong,fill=teal)
    pen.text((48,584),"Only scattering changed within each pair. Type II draw 4 lost 7.5 percentage points of shell-to-sand contrast.",
             font=body,fill=ink)
    pen.text((48,607),"Type III lost contrast in all five draws, by about 4 percentage points on average.",
             font=body,fill=ink)
    return page


def main():
    settings = json.loads((OUT / "conditions.json").read_text(encoding="utf-8"))
    assert settings["samples_per_pixel"] == renderer.SPP and settings["seed"] == renderer.SEED
    conditions = settings["conditions"]
    assert {(r["type"], r["draw"]) for r in conditions} == {
        (kind, draw) for kind in ("II", "III") for draw in range(5)
    }
    font_path = "C:/Windows/Fonts/segoeui.ttf"
    label_font = ImageFont.truetype(font_path, 17)
    panels = []
    for depth in range(1, 11):
        path = OUT / f"comparison_{depth:02d}m.png"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            depth_panel(depth, conditions, label_font).save(temporary, format="PNG")
            temporary.replace(path)
        with Image.open(path) as image:
            panels.append(image.convert("RGB"))
        print(f"Panel ready for {depth} m", flush=True)

    cover = Image.new("RGB", panels[0].size, "white")
    with Image.open(renderer.ROOT.parent / "input_image.jpg") as image:
        original = ImageOps.exif_transpose(image).convert("RGB")
        original = ImageOps.contain(original, (cover.width-64, cover.height-100),
                                    method=Image.Resampling.LANCZOS)
    top = 72 + (cover.height - 72 - original.height)//2
    ImageDraw.Draw(cover).text((cover.width//2, 30), "0 m | Original turtle photo",
                               font=ImageFont.truetype(font_path, 30), anchor="mt", fill="black")
    cover.paste(original, ((cover.width-original.width)//2, top))
    pdf = OUT / "turtle_old_vs_new_0-10m.pdf"
    temp = pdf.with_suffix(".tmp")
    cover.save(temp, "PDF", save_all=True, append_images=[summary_page(cover.size, font_path), *panels], resolution=150, quality=95)
    assert b"/Count 12" in temp.read_bytes()
    temp.replace(pdf)


if __name__ == "__main__":
    main()
