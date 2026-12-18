"""Spectral version of the existing flat-turtle Mitsuba comparison."""
import csv
from pathlib import Path

import mitsuba as mi
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

mi.set_variant("scalar_spectral")
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "turtle_full_spectrum"
OUT.mkdir(exist_ok=True)
# Solonenko & Mobley (2015), tables 5 and 6. Coefficients at 25 nm from 400 to 700.
REFERENCE = {
    "II": [.0355,.0257,.0241,.0228,.0288,.0469,.0622,.0821,.228,.296,.334,.436,.582],
    "III": [.0615,.0449,.0388,.0335,.0358,.0507,.0646,.0838,.229,.297,.336,.439,.583],
}
SEED = 20261214
SPP = 512
W, H = 224, 142

def spectral(w, v):
    return {"type":"irregular", "wavelengths":",".join(map(str,w)),
            "values":",".join(map(str,v))}

def scene(w, absorption, depth, *, surface_depth=False, scattering=None, describe_only=False):
    texture = OUT / "texture.png"
    if not texture.is_file():
        with Image.open(ROOT.parent / "input_image.jpg") as photo:
            ImageOps.flip(photo.convert("RGB")).save(texture)
    # Pad outside the illuminated interval to keep the medium well defined.
    sw, sv = scattering if scattering is not None else ([450,550,650],[.183,.173,.153])
    knots=np.unique(np.r_[360, w, sw, 830])
    a=np.interp(knots,w,absorption)
    s=np.interp(knots,sw,sv)
    # Dense samples ensure the interpolated albedo reproduces s/(a+s).
    dense=np.union1d(knots,np.arange(360,831))
    a=np.interp(dense,knots,a)
    s=np.interp(dense,knots,s)
    T=mi.ScalarTransform4f()
    description = {
        "type":"scene","integrator":{"type":"volpath","max_depth":8},
        "water":{"type":"homogeneous","sigma_t":spectral(dense,a+s),
                 "albedo":spectral(dense,s/(a+s)),"phase":{"type":"hg","g":.9}},
        "sensor":{"type":"perspective","fov":44,"to_world":T.look_at(origin=[0,0,1],target=[0,0,0],up=[0,1,0]),
                  "medium":{"type":"ref","id":"water"},"film":{"type":"hdrfilm","width":W,"height":H,"rfilter":{"type":"box"}}},
        "target":{"type":"rectangle","to_world":T.scale([.4,.253,1]),"bsdf":{"type":"diffuse","reflectance":
                  {"type":"bitmap","filename":str(texture)}}},
        "lamp":{"type":"rectangle","to_world":T.look_at(origin=[0,depth,2],target=[0,0,0],up=[0,0,1]) @ T.scale([2,2,1]),
                "emitter":{"type":"area","radiance":spectral([404.999,405,683,683.001],[0,30,30,0])}}}
    if surface_depth:
        del description["lamp"]
        description["sensor"]["to_world"]=T.look_at(origin=[0,-depth,1],target=[0,-depth,0],up=[0,1,0])
        description["target"]["to_world"]=T.translate([0,-depth,0]) @ description["target"]["to_world"]
        # Prescribe the underwater sky at a flat, transmitting surface. Black remote
        # boundaries prevent illumination from entering the sides or the bottom.
        description["sky"]={"type":"constant","radiance":spectral([404.999,405,683,683.001],[0,2,2,0])}
        description["surface"]={"type":"rectangle","to_world":T.rotate([1,0,0],-90) @ T.scale([100,100,1]),
                                "bsdf":{"type":"null"},"interior":{"type":"ref","id":"water"}}
        for idx,(center,rotation,extent) in enumerate([
                ([0,-100,0],T.rotate([1,0,0],90),[100,100,1]),
                ([0,-50,100],T.rotate([0,1,0],180),[100,50,1]),
                ([0,-50,-100],T.scale(1),[100,50,1]),
                ([100,-50,0],T.rotate([0,1,0],-90),[100,50,1]),
                ([-100,-50,0],T.rotate([0,1,0],90),[100,50,1])]):
            description[f"wall_{idx}"]={"type":"rectangle","to_world":T.translate(center) @ rotation @ T.scale(extent),
                                        "bsdf":{"type":"diffuse","reflectance":0}}
    return description if describe_only else mi.load_dict(description)

def main():
    with (ROOT/"outputs/absorption_generated_spectra.csv").open() as f:
        rows=list(csv.DictReader(f))
    waves=np.array(sorted(int(k[1:]) for k in rows[0] if k.startswith("a")))
    assert (len(waves),waves[0],waves[-1])==(26,405,683)
    stats=[]
    for depth in (5,10):
        panel=Image.new("RGB",(6*(W+5)+72,2*(H+22)+38),"white")
        pen=ImageDraw.Draw(panel)
        font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
        for i,typ in enumerate(("II","III")):
            fixed_waves=np.unique(np.r_[405,np.arange(425,676,25),683])
            curves=[("Fixed",fixed_waves,np.interp(fixed_waves,np.arange(400,701,25),REFERENCE[typ]))]
            for row in rows:
                if row["type"]==typ:
                    curves.append(("Draw "+row["draw"],waves,[float(row[f"a{l}"]) for l in waves]))
            assert [c[0] for c in curves[1:]]==[f"Draw {n}" for n in range(5)]
            y=36+i*(H+22)
            pen.text((4,y+H//2),f"Type {typ}",fill="black",font=font)
            for j,(label,w,a) in enumerate(curves):
                stem=OUT/f"{typ}_{depth}m_{label.replace(' ','')}"
                cache=stem.with_suffix(".npy")
                if not cache.exists():
                    print("Rendering",stem.name,flush=True)
                    linear=np.asarray(mi.render(scene(w,a,depth),spp=SPP,seed=SEED)).copy()
                    assert np.isfinite(linear).all() and linear.max()>0
                    np.save(cache,linear)
                linear=np.load(cache)
                lum=float((linear @ [.2126,.7152,.0722]).mean())
                if j==0: fixed_lum=lum
                stats.append([depth,typ,label,lum,100*(lum/fixed_lum-1)])
                bitmap=mi.Bitmap(linear).convert(mi.Bitmap.PixelFormat.RGB,mi.Struct.Type.UInt8,True)
                img=Image.fromarray(np.asarray(bitmap))
                img.save(stem.with_suffix(".png"))
                x=70+j*(W+5)
                if i==0:pen.text((x,9),label,fill="black",font=font)
                panel.paste(img,(x,y))
        panel.save(OUT/f"comparison_{depth}m.png")
    with (OUT/"brightness.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["lamp_height_m","type","absorption","mean_linear_luminance","percent_vs_fixed"]);writer.writerows(stats)
if __name__=="__main__":
    main()

