"""Render the selected scattering methods using the saved absorption draws."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
PROJECT = HERE.parents[1]
for path in (PROJECT/"absorption_only", STAGES/"stage_02_baselines",
             STAGES/"stage_03_frozen_decoder", STAGES/"stage_01_scattering"):
    sys.path.insert(0, str(path))
from evaluate import read_csv, write_csv
from train import predict
from render import contrast, SHELL, SAND
from fit_absorption_samplers import draw, load_model
import compare_turtle_full_spectrum as renderer

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

OUT = HERE / "results"
OLD = renderer.ROOT / "outputs/turtle_surface_depth"
FITTED = OLD / "fitted_sampler_comparison"


def build_conditions():
    model_path = renderer.ROOT/"models/absorption_cvae_low_mae.pt"
    model, checkpoint = load_model(model_path)
    sampler = json.loads((model_path.parent/"absorption_cvae_low_mae_samplers.json").read_text())["II"]
    head = json.loads((STAGES/"stage_03_frozen_decoder/results/scattering_decoder.json").read_text())
    assert head["absorption_checkpoint_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    trained = tuple(np.asarray(head[k]) for k in ("center", "scale", "weights"))
    mean, cholesky = (torch.tensor(sampler[k]) for k in ("mean","cholesky"))
    rng = torch.Generator().manual_seed(renderer.SEED)
    z = mean + torch.randn(5,len(mean),generator=rng) @ cholesky.T
    waves = checkpoint["waves"]
    with torch.inference_mode():
        regenerated = draw(model,checkpoint,0,z).numpy()

    manifest = json.loads((STAGES/"stage_02_baselines/results/paired_campaign_manifest.json").read_text())
    donors = [r for r in manifest if r["type"]=="III" and r["split"]=="train_dev"]
    assert len(donors)==6
    lower = max(r["b_nm"][0] for r in donors)
    upper = min(r["b_nm"][-1] for r in donors)
    mean_waves = sorted({w for r in donors for w in r["b_nm"] if lower <= w <= upper})
    mean_curve = np.mean([np.interp(mean_waves,r["b_nm"],r["b_per_m"]) for r in donors],axis=0)
    # Confirm the interpolated development mean reproduces the scored Stage 2 target bands.
    for row in read_csv(STAGES/"stage_02_baselines/results/band_predictions.csv"):
        if row["type"]=="III" and row["protocol"]=="held_out_test" and row["method"]=="type_mean":
            np.testing.assert_allclose(np.interp(float(row["wavelength_nm"]),mean_waves,mean_curve),
                                       float(row["median"]),rtol=1e-7)
    conditions = []
    for kind,path in (("II",FITTED/"type_II_fitted_spectra.csv"),
                      ("III",renderer.ROOT/"outputs/absorption_generated_spectra.csv")):
        records = {int(row["draw"]):row for row in read_csv(path) if row["type"]==kind}
        assert sorted(records)==list(range(5))
        for i,row in sorted(records.items()):
            absorption = [float(row[f"a{w}"]) for w in waves]
            if kind == "II":
                np.testing.assert_allclose(absorption,regenerated[i],rtol=1e-6)
                b_waves = list(range(405,684))
                b = predict(trained,b_waves,kind,z[i].numpy())
            else:
                b_waves,b = mean_waves,mean_curve
            assert (b>0).all() and np.isfinite(b).all()
            conditions.append(dict(type=kind,draw=i,absorption_nm=waves,absorption_per_m=absorption,
                                   scattering_nm=b_waves,scattering_per_m=b.tolist()))
    return dict(samples_per_pixel=renderer.SPP, seed=renderer.SEED, shell_xyxy=SHELL, sand_xyxy=SAND,
                type_III_donor_ids=[r["sample_id"] for r in donors], type_III_support_nm=[lower,upper],
                old_scattering_nm=[450,550,650],old_scattering_per_m=[.183,.173,.153],
                conditions=conditions)


def render(condition, depth):
    kind,index = condition["type"],condition["draw"]
    dest = OUT/f"type_{kind}_{depth:02d}m_draw{index}.npy"
    if not dest.exists():
        scene = renderer.scene(condition["absorption_nm"],condition["absorption_per_m"],depth,
                               surface_depth=True,scattering=(condition["scattering_nm"],condition["scattering_per_m"]))
        rgb = np.array(renderer.mi.render(scene,spp=renderer.SPP,seed=renderer.SEED))
        assert np.isfinite(rgb).all() and rgb.max()>0
        temp = dest.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.save(file,rgb)
        temp.replace(dest)
    return np.load(dest)


def main():
    OUT.mkdir(exist_ok=True)
    settings = build_conditions()
    settings_path = OUT/"conditions.json"
    text = json.dumps(settings,indent=2)
    if settings_path.exists() and settings_path.read_text(encoding="utf-8") != text:
        raise ValueError("Saved render inputs differ from the current conditions")
    settings_path.write_text(text,encoding="utf-8")
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",17)
    metrics = []
    panels = []
    for depth in (5,10):
        width,height = renderer.W+6,renderer.H+7
        panel = Image.new("RGB",(138+5*width,64+4*height),"white")
        pen = ImageDraw.Draw(panel)
        pen.text((8,6),f"Turtle at {depth} m  |  Same absorption in each old/new image pair",font=font,fill="black")
        for i in range(5):
            pen.text((138+i*width,36),f"Draw {i}",font=font,fill="black")
        for j,label in enumerate(("II old fixed","II learned","III old fixed","III type mean")):
            pen.text((8,64+j*height+60),label,font=font,fill="black")
        for condition in settings["conditions"]:
            kind,i = condition["type"],condition["draw"]
            stem = (FITTED/f"II_{depth:02d}m_fitted_draw_{i}" if kind=="II" else OLD/f"III_{depth}m_Draw{i}")
            old = np.load(stem.with_suffix(".npy"))
            new = render(condition,depth)
            assert old.shape == new.shape == (renderer.H,renderer.W,3)
            so,ao,co = contrast(old)
            sn,an,cn = contrast(new)
            bitmap = renderer.mi.Bitmap(new).convert(renderer.mi.Bitmap.PixelFormat.RGB,renderer.mi.Struct.Type.UInt8,True)
            image = Image.fromarray(np.asarray(bitmap))
            image.save(OUT/f"type_{kind}_{depth:02d}m_draw{i}.png")
            row = 0 if kind=="II" else 2
            with Image.open(stem.with_suffix(".png")) as before:
                panel.paste(before,(138+i*width,64+row*height))
            panel.paste(image,(138+i*width,64+(row+1)*height))
            b550 = float(np.interp(550,condition["scattering_nm"],condition["scattering_per_m"]))
            metrics.append(dict(type=kind,depth_m=depth,draw=i,old_b550=.173,new_b550=b550,
                                old_shell=so,new_shell=sn,old_sand=ao,new_sand=an,old_contrast=co,
                                new_contrast=cn,contrast_change_pp=100*(cn-co)))
            print(f"{depth} m Type {kind} draw {i}: contrast delta {100*(cn-co):+.2f} pp",flush=True)
        panel.save(OUT/f"comparison_{depth:02d}m.png")
        panels.append(panel)
        write_csv(OUT/"contrast.csv",metrics)
    panels[0].save(OUT/"turtle_scattering_comparison.pdf",save_all=True,append_images=panels[1:],resolution=150,quality=95)
    assert len(metrics)==20


if __name__=="__main__":
    main()
