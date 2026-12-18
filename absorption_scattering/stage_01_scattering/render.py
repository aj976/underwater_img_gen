"""Stage 1. Compare scattering curves with all other scene inputs fixed."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / "absorption_only"))
import compare_turtle_full_spectrum as renderer

DATA = PROJECT / "data"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SHELL = (65, 52, 97, 69)
SAND = (183, 105, 206, 121)
SEEDS = (renderer.SEED, renderer.SEED + 1)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def roi_mean(image, box):
    x0, y0, x1, y1 = box
    return float(image[y0:y1, x0:x1].mean())


def contrast(linear):
    y = linear @ [0.2126, 0.7152, 0.0722]
    shell, sand = roi_mean(y, SHELL), roi_mean(y, SAND)
    return shell, sand, 1 - shell / sand


def main():
    dev = {r["sample_id"] for r in rows(DATA/"initial_cvae_split.csv") if r["split"] == "train_dev"}
    campaigns = [r for r in rows(DATA/"combined_optics/masked/optics_masked.csv")
                 if r["sample_id"] in dev and r["mask_s_target550"] == "1"]
    reference = {r["jerlov_type"]: r for r in rows(DATA/"combined_optics/solonenko_scattering_rgb.csv")}
    metric_rows, conditions = [], []
    inputs = renderer.ROOT/"outputs"
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
    panels = {}
    for depth in (5,10):
        panel = Image.new("RGB",(5*232+12,408),"white")
        panels[depth] = panel
        ImageDraw.Draw(panel).text((8,4),f"Water depth {depth} m   |   Camera range 1 m   |   C = 1 - shell / sand luminance",font=font,fill="black")
    for ti, kind in enumerate(("II","III")):
        path = inputs/"absorption_generated_spectra.csv"
        if kind == "II":
            path = inputs/"turtle_surface_depth/fitted_sampler_comparison/type_II_fitted_spectra.csv"
        record = next(r for r in rows(path) if r["type"] == kind and r["draw"] == "0")
        waves = sorted(int(k[1:]) for k in record if k.startswith("a"))
        absorption = [float(record[f"a{w}"]) for w in waves]
        eligible = sorted((r for r in campaigns if r["jerlov_type"] == kind),
                          key=lambda r:(float(r["s550"]),r["sample_id"]))
        curves = [("Shared fixed","baseline","",[450,550,650],[.183,.173,.153]),
                  ("Type fixed","reference","",[450,550,650],[float(reference[kind][f"s{w}"]) for w in (450,550,650)])]
        for label, idx in [("Low",0),("Middle",(len(eligible)-1)//2),("High",-1)]:
            r = eligible[idx]
            sw = sorted(int(k[1:]) for k in r if k.startswith("b") and k[1:].isdigit() and r["mask_"+k]=="1")
            curves.append((label,r["sample_id"],r["cruise_group"],sw,[float(r[f"b{w}"]) for w in sw]))
        for col,(label,source,cruise,sw,sv) in enumerate(curves):
            conditions.append(dict(type=kind,label=label,source=source,cruise=cruise,eligible=len(eligible),
                                   scattering_nm=sw,scattering_per_m=sv,absorption_nm=waves,absorption_per_m=absorption))
            for depth in (5,10):
                name=f"{kind}_{depth}m_{label.replace(' ','_')}"
                print(name,flush=True)
                scene=renderer.scene(waves,absorption,depth,surface_depth=True,scattering=(sw,sv))
                replicates=[np.array(renderer.mi.render(scene,spp=256,seed=s)) for s in SEEDS]
                linear=np.mean(replicates,axis=0)
                assert np.isfinite(linear).all()
                shell,sand,c=contrast(linear)
                seed_contrasts=[contrast(im)[2] for im in replicates]
                metric_rows.append(dict(type=kind,depth_m=depth,condition=label,campaign=source,cruise=cruise,
                                        s550=float(np.interp(550,sw,sv)),shell=shell,sand=sand,contrast=c,
                                        seed1=seed_contrasts[0],seed2=seed_contrasts[1]))
                bitmap=renderer.mi.Bitmap(linear).convert(renderer.mi.Bitmap.PixelFormat.RGB,renderer.mi.Struct.Type.UInt8,True)
                image=Image.fromarray(np.asarray(bitmap))
                image.save(OUT/(name+".png"))
                if col==0 and ti==0 and depth==5:
                    overlay=image.copy()
                    draw=ImageDraw.Draw(overlay)
                    for box,color in ((SHELL,"yellow"),(SAND,"red")):
                        draw.rectangle(box,outline=color,width=2)
                    overlay.resize((448,284)).save(OUT/"measurement_regions.png")
                panel=panels[depth]
                pen=ImageDraw.Draw(panel)
                x,y=8+col*232,30+ti*188
                pen.text((x,y),f"{kind}   {label}   {source if col>=2 else ''}",font=font,fill="black")
                panel.paste(image,(x,y+25))
                pen.text((x,y+165),f"C {c:.3f}    s550 {np.interp(550,sw,sv):.3f}",font=font,fill="black")
    for d,panel in panels.items():
        panel.save(OUT/f"comparison_{d}m.png")
    (OUT/"conditions.json").write_text(json.dumps(dict(shell_xyxy=SHELL,sand_xyxy=SAND,seeds=SEEDS,
        samples_per_seed=256,conditions=conditions),indent=2))
    with (OUT/"contrast.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=metric_rows[0])
        writer.writeheader()
        writer.writerows(metric_rows)


if __name__=="__main__":
    main()
