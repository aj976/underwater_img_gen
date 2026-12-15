"""Actual-depth runs and paired comparison against the saved lamp-height renders."""
import csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import compare_turtle_full_spectrum as pilot

OUT=pilot.ROOT/"outputs"/"turtle_surface_depth"
OUT.mkdir(exist_ok=True)
def luminance(im):
    return float((im @ [.2126,.7152,.0722]).mean())

def main():
    with (pilot.ROOT/"outputs/absorption_generated_spectra.csv").open() as f:
        rows=list(csv.DictReader(f))
    bands=sorted(int(k[1:]) for k in rows[0] if k.startswith("a"))
    measures=[]
    for d in (5,10):
        panel=Image.new("RGB",(1500,724),"white")
        pen=ImageDraw.Draw(panel)
        font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",17)
        for ix,typ in enumerate(("II","III")):
            w=np.r_[405,np.arange(425,676,25),683]
            curves=[("Fixed",w,np.interp(w,np.arange(400,701,25),pilot.REFERENCE[typ]))]
            curves += [("Draw"+r["draw"],bands,[float(r[f"a{k}"]) for k in bands]) for r in rows if r["type"]==typ]
            assert [c[0] for c in curves]==["Fixed","Draw0","Draw1","Draw2","Draw3","Draw4"]
            for j,(label,w,a) in enumerate(curves):
                name=f"{typ}_{d}m_{label}"
                print(name,flush=True)
                cache=OUT/(name+".npy")
                if not cache.exists():
                    img=np.array(pilot.mi.render(pilot.scene(w,a,d,surface_depth=True),seed=pilot.SEED,spp=pilot.SPP))
                    assert np.isfinite(img).all() and luminance(img)>0
                    np.save(cache,img)
                img=np.load(cache)
                old=np.load(pilot.OUT/(name+".npy"))
                levels=[luminance(arr) for arr in (old,img)]
                if j==0: baseline=levels
                measures.append([typ,d,label,*levels,*(100*(v/b-1) for v,b in zip(levels,baseline))])
                bmp=pilot.mi.Bitmap(img).convert(pilot.mi.Bitmap.PixelFormat.RGB,pilot.mi.Struct.Type.UInt8,True)
                new=Image.fromarray(np.asarray(bmp))
                new.save(OUT/(name+".png"))
                x=125+j*228
                if ix==0:pen.text((x,12),label.replace("Draw","CVAE draw "),font=font,fill="black")
                for row,pic in enumerate([Image.open(pilot.OUT/(name+".png")),new]):
                    y=42+ix*335+row*158
                    panel.paste(pic,(x,y))
                    if j==0:pen.multiline_text((9,y+45),f"Type {typ}\n"+["Lamp height","Water depth"][row],font=font,fill="black")
        panel.save(OUT/f"paired_{d}m.png")
    with (OUT/"paired_brightness.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["type","metres","spectrum","lamp_luminance","depth_luminance","lamp_percent_vs_fixed","depth_percent_vs_fixed"])
        writer.writerows(measures)
if __name__=="__main__":main()
