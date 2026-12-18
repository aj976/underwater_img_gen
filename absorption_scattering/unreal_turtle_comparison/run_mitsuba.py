"""Export matched water conditions and render the Mitsuba comparison reference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
STAGES = HERE.parent
sys.path.insert(0, str(STAGES/"stage_05_turtle"))
from render_stage5 import contrast, renderer, write_csv
sys.path.insert(0, str(STAGES/"stage_07_shared_source_cvae"))
from train_shared import CHECKPOINT, SEED, SharedCVAE, load_model, physical

OUT = HERE/"results"
TYPE_II = STAGES/"stage_08_frozen_source_decoder/results/frozen_source_without_nomad.pt"
TYPE_III = STAGES/"stage_07_shared_source_cvae/results/shared_with_nomad.pt"
DEEP = (5,10)


@torch.inference_mode()
def export():
    original, ckpt = load_model(CHECKPOINT)
    ii = torch.load(TYPE_II,weights_only=True,map_location="cpu")
    iii = torch.load(TYPE_III,weights_only=True,map_location="cpu")
    assert ii["absorption_source_sha256"] == hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    heads = [SharedCVAE(original,0,ii["reference"]),
             SharedCVAE(original,len(iii["scattering_waves"]),iii["model"]["reference"])]
    heads[0].scattering_residual.load_state_dict(ii["head"])
    heads[1].load_state_dict(iii["model"])
    sampler = json.loads((CHECKPOINT.parent/"absorption_cvae_low_mae_samplers.json").read_text())["II"]
    w = np.arange(405,684)
    # Documented triangular linear RGB approximation, R/G/B in that order.
    center = np.array([650,550,450])
    width = np.array([75,65,65])
    rgb_weights = np.maximum(0,1-np.abs(w[:,None]-center)/width)
    rgb_weights /= rgb_weights.sum(0)
    draws = []
    for i,(kind,model) in enumerate(zip(("II","III"),heads)):
        model.eval()
        rng = torch.Generator().manual_seed(SEED+i)
        z = torch.randn(5,ckpt["latent"],generator=rng)
        if kind=="II":
            z = torch.tensor(sampler["mean"]) + z @ torch.tensor(sampler["cholesky"]).T
        types = torch.eye(2)[i].expand(len(z),2)
        source = torch.tensor([[1.,0.]]).expand(len(z),2)
        absorption = physical(model.absorption.generate(z,types),ckpt["center"],ckpt["scale"]).numpy()
        strength,slope = model.scatter_parameters(z,types,source).numpy().T
        scattering = np.exp(strength[:,None]-slope[:,None]*np.log(w/550))
        assert np.isfinite(scattering).all() and (scattering>0).all()
        for j in range(len(z)):
            dense_a = np.interp(w,ckpt["waves"],absorption[j])
            b = scattering[j]
            rgb_a,rgb_b = dense_a@rgb_weights,b@rgb_weights
            transmission = {}
            for length in (1,5,10):
                exact = np.exp(-(dense_a+b)*length)@rgb_weights
                approximation = np.exp(-(rgb_a+rgb_b)*length)
                transmission[str(length)] = dict(spectral_rgb=exact.tolist(), averaged_rgb=approximation.tolist(),
                                                  absolute_difference=np.abs(exact-approximation).tolist())
            draws.append(dict(type=kind,draw=j,seed=SEED+i,latent=z[j].tolist(),source="Williamson-Hollins",
                absorption_nm=ckpt["waves"],absorption_per_m=absorption[j].tolist(),
                scattering_nm=w.tolist(),scattering_per_m=b.tolist(),
                absorption_rgb_per_m=rgb_a.tolist(),scattering_rgb_per_m=rgb_b.tolist(),
                transmission_check=transmission))
    manifest = dict(depths_m=DEEP,camera_range_m=1,g=.9,width=renderer.W,height=renderer.H,
        mitsuba_spp=renderer.SPP,mitsuba_seed=renderer.SEED,field_of_view_degrees=44,
        rgb_centers_nm=center.tolist(),rgb_half_widths_nm=width.tolist(),
        checkpoint_hashes={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (CHECKPOINT,TYPE_II,TYPE_III)},draws=draws)
    text = json.dumps(manifest,indent=2)
    path = OUT/"matched_water_draws.json"
    if path.exists() and path.read_text(encoding="utf-8")!=text:
        raise RuntimeError("Saved optics differ from regenerated draws")
    path.write_text(text,encoding="utf-8")
    return manifest


def mitsuba(manifest):
    image_dir = OUT/"mitsuba"
    image_dir.mkdir(exist_ok=True)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
    metrics = []
    for depth in DEEP:
        panel = Image.new("RGB",(82+5*(renderer.W+6),45+2*(renderer.H+7)),"white")
        pen = ImageDraw.Draw(panel)
        pen.text((8,7),f"Mitsuba spectral reference | {depth} m water depth | 1 m camera range",font=font,fill="black")
        for record in manifest["draws"]:
            kind,j = record["type"],record["draw"]
            stem = image_dir/f"Type_{kind}_{depth:02d}m_draw{j}"
            if not stem.with_suffix(".npy").exists():
                medium = renderer.scene(record["absorption_nm"],record["absorption_per_m"],depth,
                                       scattering=(record["scattering_nm"],record["scattering_per_m"]),surface_depth=True)
                linear = np.array(renderer.mi.render(medium,spp=renderer.SPP,seed=renderer.SEED))
                assert np.isfinite(linear).all() and linear.max()>0
                pending = stem.with_suffix(".tmp")
                with pending.open("wb") as f:
                    np.save(f,linear)
                pending.replace(stem.with_suffix(".npy"))
            linear = np.load(stem.with_suffix(".npy"))
            bitmap = renderer.mi.Bitmap(linear).convert(
                renderer.mi.Bitmap.PixelFormat.RGB,renderer.mi.Struct.Type.UInt8,True)
            image = Image.fromarray(np.asarray(bitmap))
            image.save(stem.with_suffix(".png"))
            x = 82+j*(renderer.W+6)
            y = 45+(kind=="III")*(renderer.H+7)
            if kind=="II":
                pen.text((x,26),f"Draw {j}",font=font,fill="black")
            if j==0:
                pen.text((8,y+58),f"Type {kind}",font=font,fill="black")
            panel.paste(image,(x,y))
            shell,sand,c = contrast(linear)
            metrics.append(dict(renderer="Mitsuba spectral",type=kind,depth_m=depth,draw=j,
                                shell_luminance=shell,sand_luminance=sand,contrast=c,
                                mean_luminance=float((linear@[.2126,.7152,.0722]).mean())))
            print(f"{depth} m Type {kind} draw {j} ready",flush=True)
        panel.save(OUT/f"mitsuba_{depth:02d}m.png")
        write_csv(OUT/"mitsuba_metrics.csv",metrics)
    assert len(metrics)==20


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only",action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    manifest = export()
    if not args.export_only:
        mitsuba(manifest)
